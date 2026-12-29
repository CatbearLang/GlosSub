/* create.mjs — 3-step creation workflow (File & languages → Translate → Watch & learn),
 * Zero-Copy Local File Browser modal, upload streaming, embedded track picker,
 * dynamic reading/layout cards, and live 5-stage SSE progress checklist. */

import {
  browseLocal,
  uploadFile,
  getTracks,
  preparePreview,
  getSubtitles,
  createJob,
  getJob,
  cancelJob,
  retryJob,
  subscribeJobEvents,
  withAdvice,
} from "./api.mjs";
import { languageName } from "./cues.mjs";

const STAGE_ORDER = ["extract", "transcribe", "bible", "translate", "render"];

const STAGE_LABELS = {
  queued: "Queued — starting pipeline…",
  extract: "Extracting audio & detecting speech (VAD)…",
  transcribe: "Transcribing locally with Whisper…",
  bible: "Building Episode Show Bible (glossary & registers)…",
  translate: "Translating & color-matching phrases…",
  render: "Exporting bilingual subtitle files…",
  done: "Subtitles ready — opening player…",
  error: "Could not complete subtitle generation",
  cancelled: "Job cancelled",
};

const READING_SAMPLES = {
  ja: {
    legend: "How do you want to read Japanese?",
    reading: "konnichiwa",
    readingSub: "Romaji (Latin)",
    script: "こんにちは",
    scriptSub: "Japanese script",
    lang: "ja",
  },
  zh: {
    legend: "How do you want to read Chinese?",
    reading: "nǐ hǎo",
    readingSub: "Pinyin with tones",
    script: "你好",
    scriptSub: "Chinese characters",
    lang: "zh",
  },
  ko: {
    legend: "How do you want to read Korean?",
    reading: "annyeong",
    readingSub: "Revised Romanization",
    script: "안녕하세요",
    scriptSub: "Hangul script",
    lang: "ko",
  },
  auto: {
    legend: "Pronunciation display (for Japanese / Chinese / Korean)",
    reading: "konnichiwa",
    readingSub: "Romaji / Pinyin",
    script: "こんにちは",
    scriptSub: "Native script",
    lang: "ja",
  },
};

function fileKind(name) {
  if (/\.(srt|vtt|ass|ssa)$/i.test(name || "")) return "subtitle";
  if (/\.(wav|mp3|m4a|flac|ogg|opus|aac)$/i.test(name || "")) return "audio";
  if (/\.(mp4|mkv|webm|mov|avi|m4v|ts|flv|wmv|mpg|mpeg)$/i.test(name || "")) return "video";
  return null;
}

function fmtSize(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "";
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

function estimateRemaining(sample, now, progress) {
  if (!sample || !(progress > 0) || progress >= 1) return null;
  const spent = (now - sample.at) / 1000;
  const gained = progress - sample.progress;
  if (spent < 6 || gained < 0.03) return null;
  return Math.max(0, (spent * (1 - progress)) / gained);
}

function fmtEta(seconds) {
  if (seconds == null) return "Estimating remaining time…";
  if (seconds < 45) return "Less than a minute left";
  const mins = Math.round(seconds / 60);
  return mins <= 1 ? "~1 minute left" : `~${mins} minutes left`;
}

export function bindCreate(bus) {
  const { state } = bus;
  const $ = (id) => document.getElementById(id);

  let phase = "select"; // select | uploading | processing | ready | error
  let activeCloseSse = null;
  let pollFallbackTimer = null;
  let clockTimer = null;
  let startedAt = null;
  let etaSample = null;
  let smoothedEta = null;
  let sseOnline = true;
  let currentRunningJob = null;
  let sourceLoadSeq = 0;
  let uploadBusy = false;
  let inspecting = false;
  let audioIssue = "";
  let submitting = false;
  let previousDefaults = null;
  const changed = new Set();
  for (const id of ["source-lang", "target-lang"]) {
    $(id).addEventListener("change", () => changed.add(id));
  }
  for (const radio of document.querySelectorAll('input[name="layout"]')) {
    radio.addEventListener("change", () => changed.add("layout"));
  }
  let browseDirCache = { current: "", parent: null, dirs: [], files: [] };

  /* ---------- Stepper & Phase Rendering ---------- */
  function setPhase(nextPhase) {
    phase = nextPhase;
    const busy = phase === "uploading" || phase === "processing";
    state.workflowBusy = busy;
    if (phase === "select") syncRunButton();

    $("main-content").dataset.phase = phase;
    $("setup-panel").hidden = !(phase === "select" || phase === "uploading");
    $("setup-controls").disabled = phase === "processing";
    $("processing-panel").hidden = !(phase === "processing" || phase === "error");
    $("results-panel").hidden = phase !== "ready";

    const stepNum = phase === "ready" ? 3 : (phase === "processing" || phase === "error") ? 2 : 1;
    for (let i = 1; i <= 3; i++) {
      const li = $(`flow-step-${i}`);
      if (!li) continue;
      li.dataset.state = i < stepNum ? "complete" : i === stepNum ? "current" : "locked";
      if (i === stepNum) li.setAttribute("aria-current", "step");
      else li.removeAttribute("aria-current");
    }

    $("flow-cancel").hidden = phase !== "processing";
    $("flow-retry").hidden = phase !== "error" || !currentRunningJob?.id;
    $("flow-new-file").hidden = phase !== "error";

    if (phase === "processing" && !clockTimer) {
      clockTimer = setInterval(tickTimers, 1000);
    } else if (phase !== "processing" && clockTimer) {
      clearInterval(clockTimer);
      clockTimer = null;
    }
    tickTimers();
    bus.syncNav?.();
    bus.library?.syncResumeBanner?.(phase);
  }

  function tickTimers() {
    if (phase === "processing" && startedAt) {
      const secs = Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
      $("processing-elapsed").textContent = `Elapsed ${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
      const etaSecs = smoothedEta ? Math.max(0, smoothedEta.seconds - (Date.now() - smoothedEta.at) / 1000) : null;
      $("processing-eta").textContent = fmtEta(etaSecs);
      $("processing-connection").textContent = sseOnline ? "Live SSE connected" : "Reconnecting…";
      const pct = $("processing-progress").value;
      document.title = `(${Math.round(pct)}%) glosSub`;
    } else {
      $("processing-elapsed").textContent = "";
      $("processing-eta").textContent = "";
      $("processing-connection").textContent = "";
      document.title = phase === "ready" ? "✓ glosSub" : "glosSub — Local Bilingual Subtitles";
    }
  }

  function paintStageChecklist(stage, failed = false, skipAsr = false) {
    const activeIdx = stage === "done" ? STAGE_ORDER.length : STAGE_ORDER.indexOf(stage);
    for (const li of document.querySelectorAll("#stage-list li[data-stage]")) {
      const key = li.dataset.stage;
      li.hidden = skipAsr && (key === "extract" || key === "transcribe");
      const idx = STAGE_ORDER.indexOf(key);
      if (idx < activeIdx) li.dataset.state = "done";
      else if (idx === activeIdx) li.dataset.state = failed ? "failed" : "active";
      else li.dataset.state = "waiting";
    }
  }

  function stopStreaming() {
    if (activeCloseSse) {
      activeCloseSse();
      activeCloseSse = null;
    }
    if (pollFallbackTimer) {
      clearInterval(pollFallbackTimer);
      pollFallbackTimer = null;
    }
  }

  /* ---------- Reading cards & source modes ---------- */
  function syncReadingChoice() {
    const src = $("source-lang").value;
    const box = $("romaji-fieldset");
    const sample = READING_SAMPLES[src];
    if (!sample) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    $("romaji-legend").textContent = sample.legend;
    $("sample-reading-only").textContent = sample.reading;
    $("label-reading-only").textContent = sample.readingSub;
    $("sample-script-only").textContent = sample.script;
    $("sample-script-only").lang = sample.lang;
    $("label-script-only").textContent = sample.scriptSub;
    $("sample-both-script").textContent = sample.script;
    $("sample-both-script").lang = sample.lang;
    $("sample-both-reading").textContent = sample.reading;
  }

  function activeSourceMode() {
    return document.querySelector('input[name="source-mode"]:checked')?.value || "audio";
  }

  function syncSourceMode() {
    const mode = activeSourceMode();
    const isSubOnly = state.chosenKind === "subtitle";
    for (const r of document.querySelectorAll('input[name="source-mode"]')) {
      r.disabled = isSubOnly;
    }
    $("source-audio-field").hidden = isSubOnly || mode !== "audio";
    $("source-sidecar-field").hidden = isSubOnly || mode !== "sidecar";
    $("source-track-field").hidden = isSubOnly || mode !== "track";
    syncRunButton();
  }

  function setFileCard(fileState, label, nameText = "", detail = "") {
    $("setup-file").dataset.fileState = fileState;
    $("file-status-label").textContent = label;
    if (nameText) $("chosen").textContent = nameText;
    $("upload-status").textContent = detail;
    syncRunButton();
  }

  function syncRunButton() {
    const problem = state.chosenKind !== "subtitle" && activeSourceMode() === "audio" && audioIssue;
    $("btn-run").disabled = !state.chosenPath || inspecting || uploadBusy || submitting || Boolean(problem);
    $("run-note").textContent = uploadBusy
      ? "Uploading file to local workspace…"
      : inspecting
      ? "Checking available tracks…"
      : problem
      ? audioIssue
      : state.chosenPath
      ? "Whisper runs locally. Your AI provider receives text and context for translation and glosses. Auto may choose a cloud service."
      : "Select a video, audio, or subtitle file to begin.";
  }

  function fillSelect(sel, items, emptyLabel) {
    sel.textContent = "";
    const def = document.createElement("option");
    def.value = "";
    def.textContent = emptyLabel;
    sel.appendChild(def);
    for (const it of items) {
      const opt = document.createElement("option");
      opt.value = it.value;
      opt.textContent = it.label;
      if (it.disabled) opt.disabled = true;
      sel.appendChild(opt);
    }
  }

  async function inspectSelectedMedia(path) {
    const seq = ++sourceLoadSeq;
    audioIssue = "";
    $("audio-track").textContent = "";
    if (state.chosenKind === "subtitle") {
      inspecting = false;
      syncSourceMode();
      return;
    }
    inspecting = true;
    syncRunButton();
    const [subs, audio] = await Promise.allSettled([getSubtitles(path), getTracks(path)]);
    if (seq !== sourceLoadSeq) return;
    inspecting = false;

    const sidecars = subs.value?.sidecars || [];
    fillSelect(
      $("subtitle-source"),
      sidecars.map((s) => ({ value: s.path, label: `${s.name}${s.size_bytes ? ` (${fmtSize(s.size_bytes)})` : ""}` })),
      "Select a sibling subtitle file",
    );
    $("sidecar-hint").textContent = sidecars.length
      ? `${sidecars.length} sibling subtitle file(s) found beside this video.`
      : "No sibling .srt/.vtt/.ass files found in this folder.";

    const subTracks = subs.value?.tracks || [];
    fillSelect(
      $("subtitle-track"),
      subTracks.map((tr) => ({
        value: String(tr.index),
        label: tr.image
          ? `Track ${tr.index + 1} · ${tr.codec} (image bitmap — unsupported)`
          : `Track ${tr.index + 1}${tr.language ? ` · ${languageName(tr.language)}` : ""}${tr.title ? ` (${tr.title})` : ""}`,
        disabled: !tr.selectable,
      })),
      "Select embedded subtitle track",
    );
    const usable = subTracks.filter((t) => t.selectable).length;
    $("subtrack-hint").textContent = usable
      ? `${usable} embedded text subtitle track(s) available — skips Whisper completely!`
      : "No embedded text subtitle tracks found in this file.";

    const audioSel = $("audio-track");
    audioSel.textContent = "";
    const aTracks = audio.value?.tracks || [];
    audioSel.disabled = !aTracks.length;
    $("audio-preview-hint").hidden = aTracks.length < 2;
    if (!aTracks.length) {
      audioIssue = audio.status === "rejected"
        ? withAdvice(audio.reason)
        : "No audio tracks found. Choose a file with speech or import subtitles under More options.";
      fillSelect(audioSel, [], audio.status === "rejected" ? "Could not inspect audio" : "No audio tracks");
    } else {
      // FFmpeg 0:a:N uses an audio-only ordinal, not ffprobe's global stream index.
      for (const [ordinal, tr] of aTracks.entries()) {
        const o = document.createElement("option");
        o.value = String(ordinal);
        o.textContent = `Audio ${ordinal + 1}${tr.language ? ` · ${languageName(tr.language)}` : ""}${tr.codec ? ` (${tr.codec})` : ""}`;
        audioSel.appendChild(o);
      }
    }
    syncSourceMode();
  }

  async function selectLocalPath(path, { name = "", detail = "Zero-copy local link — ready", localFile = null } = {}) {
    if (uploadBusy || submitting || state.workflowBusy) return;
    const baseName = name || String(path).split(/[\\/]/).pop() || path;
    const kind = fileKind(baseName);
    if (!kind) {
      showRunMessage("err", "Unsupported file type. Choose MP4/MKV/MOV/WebM, WAV/MP3/M4A, or SRT/VTT/ASS.");
      return;
    }
    showRunMessage(null, "");
    state.chosenPath = path;
    state.chosenName = baseName;
    state.chosenKind = kind;
    state.chosenLocalFile = localFile;

    setFileCard("ready", kind === "subtitle" ? "Subtitle file ready" : "File ready", baseName, detail);
    if (kind === "subtitle" && $("source-lang").value === "auto") {
      $("source-lang").focus();
    }
    await inspectSelectedMedia(path);
  }

  async function handleDroppedOrPickedFiles(fileList) {
    if (uploadBusy || submitting || state.workflowBusy) return;
    const files = [...(fileList || [])];
    if (!files.length) return;
    const primary = files[0];
    const kind = fileKind(primary.name);
    if (!kind) {
      showRunMessage("err", "Unsupported format. Use MP4, MKV, MOV, WebM, WAV, MP3, M4A, SRT, VTT, or ASS.");
      return;
    }
    if (primary.size <= 0) {
      showRunMessage("err", "The selected file is empty.");
      return;
    }

    uploadBusy = true;
    setPhase("uploading");
    showRunMessage(null, "");
    $("upload-progress").hidden = false;
    $("upload-progress").value = 0;
    setFileCard("uploading", "Copying to local workspace…", primary.name, `${fmtSize(primary.size)} · 0%`);

    try {
      const uploaded = await uploadFile(primary, {
        onProgress: (frac) => {
          const pct = Math.round(frac * 100);
          $("upload-progress").value = pct;
          $("upload-status").textContent = `${fmtSize(primary.size)} · ${pct}%`;
        },
      });
      uploadBusy = false;
      $("upload-progress").hidden = true;
      setPhase("select");
      await selectLocalPath(uploaded.path, {
        name: primary.name,
        detail: `${fmtSize(primary.size)} · saved locally and ready`,
        localFile: kind !== "subtitle" ? primary : null,
      });
      bus.notify?.(`Loaded “${primary.name}”.`);
    } catch (err) {
      uploadBusy = false;
      $("upload-progress").hidden = true;
      setPhase("select");
      setFileCard(state.chosenPath ? "ready" : "empty", "File ready", state.chosenName || "");
      showRunMessage("err", `Upload failed: ${withAdvice(err)}`);
    } finally {
      $("upload-files").value = "";
    }
  }

  function showRunMessage(kind, msg) {
    $("run-err").hidden = true;
    $("run-ok").hidden = true;
    if (!msg) return;
    const el = kind === "ok" ? $("run-ok") : $("run-err");
    el.hidden = false;
    el.textContent = msg;
  }

  /* ---------- Start Job & Live SSE Progress ---------- */
  function selectedFormats() {
    const vals = [...document.querySelectorAll('#opt-formats input[type="checkbox"]:checked')].map((c) => c.value);
    return vals.length ? vals : ["ass", "srt"];
  }

  function currentRomajiSetting() {
    const src = $("source-lang").value;
    if (!READING_SAMPLES[src]) return "off";
    return document.querySelector('input[name="romaji"]:checked')?.value || "extra";
  }

  async function submitJob() {
    if ($("btn-run").disabled || state.workflowBusy) return;
    showRunMessage(null, "");

    const sourceLang = $("source-lang").value;
    const targetLang = $("target-lang").value;
    if (sourceLang !== "auto" && sourceLang === targetLang) {
      showRunMessage("err", "Choose a translation language different from the episode language.");
      return;
    }

    const mode = activeSourceMode();
    const isSubOnly = state.chosenKind === "subtitle";
    const subtitlePath = isSubOnly ? state.chosenPath : (mode === "sidecar" ? $("subtitle-source").value || null : null);
    const subtitleTrackRaw = !isSubOnly && mode === "track" ? $("subtitle-track").value : "";
    const subtitleTrack = subtitleTrackRaw !== "" ? Number.parseInt(subtitleTrackRaw, 10) : null;

    if (!isSubOnly && mode === "sidecar" && !subtitlePath) {
      showRunMessage("err", "Select a sibling subtitle file, or switch back to Whisper audio transcription.");
      return;
    }
    if (!isSubOnly && mode === "track" && subtitleTrack === null) {
      showRunMessage("err", "Select an embedded text subtitle track, or switch back to Whisper transcription.");
      return;
    }
    if ((isSubOnly || subtitlePath || subtitleTrack !== null) && sourceLang === "auto") {
      showRunMessage("err", "Select the original language of the subtitle file so we can translate it accurately.");
      $("source-lang").focus();
      return;
    }

    const providerChoice = $("opt-provider").value;
    const whisperChoice = $("opt-whisper-model").value;
    const layout = document.querySelector('input[name="layout"]:checked')?.value || "aligned";

    const body = {
      path: state.chosenPath,
      source_lang: sourceLang === "auto" ? null : sourceLang,
      target_lang: targetLang,
      layout,
      romaji: currentRomajiSetting(),
      align: Boolean($("opt-align").checked),
      study_notes: Boolean($("opt-study-notes").checked),
      formats: selectedFormats(),
      title: $("opt-title").value.trim(),
      audio_track: !isSubOnly && mode === "audio" ? Number($("audio-track").value) : 0,
      subtitle_path: subtitlePath,
      subtitle_track: subtitleTrack,
      llm_provider: providerChoice && providerChoice !== "auto" ? providerChoice : null,
      llm_model: $("opt-model")?.value?.trim() || null,
      whisper_model: whisperChoice || null,
      force: Boolean($("opt-force").checked),
    };

    submitting = true;
    syncRunButton();
    try {
      const { job_id, reused, job } = await bus.setup.withModel(
        id => createJob(id ? { ...body, whisper_model: id } : body),
        message => showRunMessage("ok", message)
      );
      showRunMessage("ok", "");
      $("opt-force").checked = false;
      if (reused && job?.status === "completed") {
        bus.notify?.("Reused cached bilingual subtitles instantaneously.");
        await openCompletedJob(job_id, job);
      } else {
        watchJobProgress(job || { id: job_id, media_name: state.chosenName, status: "running", stage: "queued", progress: 0 });
      }
      void bus.library?.refresh?.();
    } catch (err) {
      showRunMessage("err", withAdvice(err));
    } finally {
      submitting = false;
      syncRunButton();
    }
  }

  function applyProgressUpdate(update) {
    if (!update) return;
    const skipAsr = Boolean(currentRunningJob?.subtitle_path) || currentRunningJob?.subtitle_track != null || currentRunningJob?.media_kind === "subtitle";
    const stage = update.stage || "queued";
    paintStageChecklist(stage, false, skipAsr);

    const pct = update.progress !== null && update.progress !== undefined
      ? Math.max(0, Math.min(100, Math.round(update.progress * 100)))
      : $("processing-progress").value;

    $("processing-progress").value = pct;
    $("processing-percent").textContent = `${pct}%`;
    $("processing-stage").textContent = update.message || STAGE_LABELS[stage] || "Processing…";

    if (update.total_batches > 0) {
      $("processing-batches").textContent = `Batch ${update.completed_batches || 0} / ${update.total_batches}`;
    } else if (update.cues_count > 0) {
      $("processing-batches").textContent = `${update.cues_count} cues`;
    }

    if (update.progress > 0 && update.progress < 1) {
      const now = Date.now();
      if (!etaSample || update.progress < etaSample.progress) {
        etaSample = { at: now, progress: update.progress };
      }
      const rawRem = estimateRemaining(etaSample, now, update.progress);
      if (rawRem !== null) {
        const blended = smoothedEta
          ? 0.6 * rawRem + 0.4 * Math.max(0, smoothedEta.seconds - (now - smoothedEta.at) / 1000)
          : rawRem;
        smoothedEta = { at: now, seconds: blended };
      }
    }
    tickTimers();
  }

  function failProcessing(message, hint = "") {
    stopStreaming();
    const skipAsr = Boolean(currentRunningJob?.subtitle_path) || currentRunningJob?.subtitle_track != null || currentRunningJob?.media_kind === "subtitle";
    paintStageChecklist(currentRunningJob?.stage || "translate", true, skipAsr);
    $("processing-title").textContent = "Could not finish subtitles";
    $("processing-stage").textContent = message || "Processing failed.";
    $("processing-detail").textContent = hint || "You can select another file or retry from the last saved step.";
    setPhase("error");
    void bus.library?.refresh?.();
  }

  function watchJobProgress(job) {
    stopStreaming();
    currentRunningJob = job;
    state.jobId = job.id;
    state.activeJob = job;
    startedAt = job.created_at && Number.isFinite(Date.parse(job.created_at)) ? Date.parse(job.created_at) : Date.now();
    etaSample = null;
    smoothedEta = null;
    sseOnline = true;

    $("processing-title").textContent = "Preparing your bilingual subtitles";
    $("processing-file").textContent = job.title || job.media_name || state.chosenName || job.id;
    const chip = $("processing-engine-chip");
    const engineText = [job.whisper_model, job.provider_id || job.model].filter(Boolean).join(" · ");
    chip.textContent = engineText;
    chip.hidden = !engineText;
    $("processing-batches").textContent = "";
    $("processing-detail").textContent = "Your AI provider translates the subtitles. The player opens when they are ready.";

    setPhase("processing");
    applyProgressUpdate({ stage: job.stage || "queued", progress: job.progress || 0, message: job.message || "" });

    activeCloseSse = subscribeJobEvents(job.id, {
      onConnection: (ok) => {
        sseOnline = ok;
        tickTimers();
        if (!ok && !pollFallbackTimer) {
          pollFallbackTimer = setInterval(async () => {
            try {
              const latest = await getJob(job.id);
              currentRunningJob = latest;
              if (latest.status === "completed") {
                stopStreaming();
                await openCompletedJob(latest.id, latest);
              } else if (latest.status === "failed") {
                failProcessing(latest.error, latest.hint);
              } else if (latest.status === "cancelled") {
                stopStreaming();
                setPhase("select");
                bus.notify?.("Job cancelled.");
              } else {
                applyProgressUpdate(latest);
              }
            } catch { /* retry next tick */ }
          }, 3000);
        } else if (ok && pollFallbackTimer) {
          clearInterval(pollFallbackTimer);
          pollFallbackTimer = null;
        }
      },
      onUpdate: (upd) => {
        currentRunningJob = { ...currentRunningJob, ...upd };
        applyProgressUpdate(upd);
      },
      onBible: (bible) => {
        state.showBible = bible;
        bus.notify?.("Episode Show Bible built — consistent character names & registers active.");
      },
      onDone: async () => {
        stopStreaming();
        const latest = await getJob(job.id).catch(() => currentRunningJob);
        await openCompletedJob(job.id, latest);
        void bus.library?.refresh?.();
      },
      onError: (data) => {
        failProcessing(data?.error || "Subtitle pipeline encountered an error.", data?.hint || "");
      },
      onCancelled: () => {
        stopStreaming();
        setPhase("select");
        bus.notify?.("Job cancelled.");
        void bus.library?.refresh?.();
      },
    });
  }

  async function openCompletedJob(jobId, knownJob = null, { seekToSec = null } = {}) {
    stopStreaming();
    const job = knownJob || await getJob(jobId);
    state.jobId = job.id;
    state.activeJob = job;
    try { localStorage.setItem("glosSub.lastReadyJob", job.id); } catch { /* ignore */ }

    const ok = await bus.editor.load(job.id, { job });
    if (state.jobId !== job.id) return;
    if (!ok) {
      failProcessing("Subtitles finished, but cues could not be loaded.");
      return;
    }

    const isSubOnly = job.media_kind === "subtitle" || !job.media_path;
    let playbackPath = job.media_path;
    // Chrome may play only the first/default audio stream. Use a seekable, single-track
    // preview when the requested dub differs. Single-track links stay zero-copy.
    if (job.media_kind === "video" && !job.subtitle_path && job.subtitle_track == null) {
      try {
        const { tracks } = await getTracks(job.media_path);
        if (state.jobId !== job.id) return;
        if (job.audio_track > 0 || tracks.slice(1).some((tr) => tr.is_default)) {
          $("processing-detail").textContent = "Preparing the selected audio for playback…";
          playbackPath = (await preparePreview(job.id)).path;
        }
      } catch (err) {
        bus.notify?.(`Using original media. Playback audio may differ. ${withAdvice(err)}`, "err");
      }
      if (state.jobId !== job.id) return;
    }
    if (state.chosenLocalFile && state.chosenPath === playbackPath && !isSubOnly) {
      bus.player.attachLocalBlob(state.chosenLocalFile);
    } else {
      bus.player.attach(playbackPath, { name: job.title || job.media_name, isSubtitleOnly: isSubOnly });
    }

    bus.showView("create");
    setPhase("ready");
    if (Number.isFinite(seekToSec) && seekToSec >= 0) {
      const v = bus.player.getVideo();
      const applySeek = () => bus.player.seekAndPlay(seekToSec);
      if (v && v.readyState >= 1) applySeek();
      else v?.addEventListener("loadedmetadata", applySeek, { once: true });
    }
    $("results-panel")?.scrollIntoView?.({ block: "start", behavior: "smooth" });
  }

  function resetToCreate() {
    if (state.workflowBusy) return;
    if (bus.editor && !bus.editor.confirmDiscard("new-video")) return;
    stopStreaming();
    bus.player?.clear?.();
    $("editor-panel")?.removeAttribute("open");
    setPhase("select");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  /* ---------- Zero-Copy Local File Browser Modal ---------- */
  async function loadBrowseDir(dirPath = "") {
    if ($("browse-search")) $("browse-search").value = "";
    $("browse-state").textContent = "Reading local folder…";
    $("browse-listing").textContent = "";
    try {
      const data = await browseLocal(dirPath);
      browseDirCache = {
        current: data.current || "",
        parent: data.parent || null,
        dirs: data.dirs || [],
        files: data.files || [],
      };
      $("browse-crumb").textContent = browseDirCache.current || "Home";
      $("btn-browse-up").hidden = !browseDirCache.parent;
      renderBrowseList();
    } catch (err) {
      $("browse-state").textContent = `Could not browse folder: ${withAdvice(err)}`;
    }
  }

  function renderBrowseList() {
    const q = $("browse-search").value.trim().toLowerCase();
    const ul = $("browse-listing");
    ul.textContent = "";
    const dirs = browseDirCache.dirs.filter((d) => d.name.toLowerCase().includes(q));
    const files = browseDirCache.files.filter((f) => f.name.toLowerCase().includes(q));

    if (!dirs.length && !files.length) {
      $("browse-state").textContent = q ? "No matching files or folders." : "No supported video, audio, or subtitle files here.";
      return;
    }
    $("browse-state").textContent = "";

    for (const d of dirs) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.kind = "dir";
      btn.dataset.path = d.path;
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = "▱";
      const nm = document.createElement("span");
      nm.className = "nm";
      nm.textContent = d.name;
      btn.append(tag, nm);
      li.appendChild(btn);
      ul.appendChild(li);
    }
    for (const f of files) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.kind = "file";
      btn.dataset.path = f.path;
      btn.dataset.name = f.name;
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = fileKind(f.name) === "subtitle" ? "≡" : "▷";
      const nm = document.createElement("span");
      nm.className = "nm";
      nm.textContent = f.name;
      const sz = document.createElement("span");
      sz.className = "sz";
      sz.textContent = f.size_bytes ? fmtSize(f.size_bytes) : (f.size_mb ? `${f.size_mb} MB` : "");
      btn.append(tag, nm, sz);
      li.appendChild(btn);
      ul.appendChild(li);
    }
  }

  /* ---------- Event Wiring ---------- */
  $("upload-files").addEventListener("change", (ev) => handleDroppedOrPickedFiles(ev.target.files));
  $("btn-change-file").addEventListener("click", () => $("upload-files").click());

  const dropzone = $("upload-zone");
  for (const evName of ["dragenter", "dragover"]) {
    dropzone.addEventListener(evName, (ev) => {
      ev.preventDefault();
      if (!uploadBusy) dropzone.classList.add("is-dragging");
    });
  }
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragging"));
  dropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dropzone.classList.remove("is-dragging");
    if (!uploadBusy) void handleDroppedOrPickedFiles(ev.dataTransfer.files);
  });

  $("btn-open-browser").addEventListener("click", () => {
    $("browse-search").value = "";
    bus.openModal("modal-browse");
    void loadBrowseDir(browseDirCache.current || "");
  });
  $("btn-browse-up").addEventListener("click", () => {
    if (browseDirCache.parent) void loadBrowseDir(browseDirCache.parent);
  });
  $("browse-search").addEventListener("input", renderBrowseList);
  $("browse-listing").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-kind]");
    if (!btn) return;
    if (btn.dataset.kind === "dir") {
      void loadBrowseDir(btn.dataset.path);
    } else {
      bus.closeModal("modal-browse");
      void selectLocalPath(btn.dataset.path, { name: btn.dataset.name });
    }
  });

  $("btn-use-path").addEventListener("click", () => {
    const val = $("quick-path-input").value.trim();
    if (!val) return;
    void selectLocalPath(val);
  });
  $("quick-path-input").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") { ev.preventDefault(); $("btn-use-path").click(); }
  });

  $("source-lang").addEventListener("change", syncReadingChoice);
  $("opt-provider")?.addEventListener("change", () => syncModelDropdown(state.config, state.doctor));
  for (const r of document.querySelectorAll('input[name="source-mode"]')) {
    r.addEventListener("change", syncSourceMode);
  }
  syncReadingChoice();
  syncSourceMode();

  $("btn-run").addEventListener("click", submitJob);
  $("btn-new-video").addEventListener("click", resetToCreate);
  $("flow-new-file").addEventListener("click", resetToCreate);

  $("flow-cancel").addEventListener("click", async () => {
    if (!currentRunningJob?.id) return;
    $("flow-cancel").disabled = true;
    try {
      await cancelJob(currentRunningJob.id);
      stopStreaming();
      setPhase("select");
      bus.notify?.("Job cancelled.");
      void bus.library?.refresh?.();
    } catch (err) {
      bus.notify?.(`Cancel failed: ${withAdvice(err)}`, "err");
    } finally {
      $("flow-cancel").disabled = false;
    }
  });

  $("flow-retry").addEventListener("click", async () => {
    if (!currentRunningJob?.id) return;
    $("flow-retry").disabled = true;
    try {
      const id = currentRunningJob.id;
      const { job } = await bus.setup.withModel(() => retryJob(id));
      watchJobProgress(job);
    } catch (err) {
      failProcessing(withAdvice(err));
    } finally {
      $("flow-retry").disabled = false;
    }
  });

  function syncModelDropdown(config, doctor) {
    const mSel = $("opt-model");
    if (!mSel) return;
    const prev = mSel.value;
    const chosenProv = $("opt-provider")?.value;
    const activeId = (chosenProv && chosenProv !== "auto")
      ? chosenProv
      : (config?.translation?.default_provider_id || "auto");
    const provCfg = (config?.providers || []).find((p) => p.id === activeId);
    const provHealth = (doctor?.providers || []).find((p) => p.id === activeId);
    const modelsList = Array.isArray(provHealth?.models) ? provHealth.models : [];

    mSel.textContent = "";
    const def = document.createElement("option");
    def.value = "";
    def.textContent = provCfg?.model ? `Default (${provCfg.model})` : "Default for provider";
    mSel.appendChild(def);
    for (const m of modelsList) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      mSel.appendChild(opt);
    }
    if (prev && [...mSel.options].some((o) => o.value === prev)) {
      mSel.value = prev;
    }
  }

  bus.create = {
    openCompletedJob,
    watchJobProgress,
    resetToCreate,
    phase: () => phase,
    syncDropdowns: (config, doctor, models) => {
      // Apply saved defaults on first load and when changed in Settings.
      // A background health refresh must preserve choices for the current job.
      const defaults = config?.translation;
      if (defaults) {
        for (const [id, key] of [["source-lang", "default_source_lang"], ["target-lang", "default_target_lang"]]) {
          const value = defaults[key];
          if (!changed.has(id) && value !== previousDefaults?.[key] && [...$(id).options].some(o => o.value === value)) {
            $(id).value = value;
          }
        }
        if (!changed.has("layout") && defaults.default_layout !== previousDefaults?.default_layout) {
          for (const radio of document.querySelectorAll('input[name="layout"]')) {
            if (radio.value === defaults.default_layout) radio.checked = true;
          }
        }
        previousDefaults = defaults;
        syncReadingChoice();
      }

      const pSel = $("opt-provider");
      if (pSel && Array.isArray(config?.providers)) {
        const prev = pSel.value;
        pSel.textContent = "";
        const auto = document.createElement("option");
        auto.value = "auto";
        auto.textContent = `Default (${config.translation?.default_provider_id || "auto"})`;
        pSel.appendChild(auto);
        const healthMap = new Map((doctor?.providers || []).map((p) => [p.id, p]));
        for (const p of config.providers) {
          const h = healthMap.get(p.id);
          const opt = document.createElement("option");
          opt.value = p.id;
          opt.textContent = `${p.display_name}${h?.authenticated ? " ✓" : ""}`;
          pSel.appendChild(opt);
        }
        if (prev) pSel.value = prev;
      }
      syncModelDropdown(config, doctor);

      const mSel = $("opt-whisper-model");
      if (mSel && Array.isArray(models)) {
        const prev = mSel.value;
        mSel.textContent = "";
        const def = document.createElement("option");
        def.value = "";
        const status = m => m?.downloading ? "downloading" : m?.bundled ? "bundled" :
          m?.installed ? "installed" : m?.corrupt ? "repair" : m?.partial_bytes ? "interrupted" : "not downloaded";
        const id = config?.whisper?.default_model || "large-v3-turbo-q5_0";
        const chosen = models.find(m => m.id === id);
        def.textContent = `Default (${id}${chosen ? " · " + status(chosen) : ""})`;
        mSel.appendChild(def);
        for (const m of models) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = `${m.display_name || m.id} (${status(m)})`;
          mSel.appendChild(opt);
        }
        if (prev) mSel.value = prev;
      }
    },
  };
}
