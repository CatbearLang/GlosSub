/* editor.mjs — Collapsible Cue Editor (undo/redo stacks, revision-safe save,
 * 409 conflict bar, search + needs-review filter) and live Export Bar
 * (.ass, .srt, .vtt, .json, and Burn-in MP4). */

import { getCues, putCues, exportUrl, burnInMp4, withAdvice } from "./api.mjs";
import { filterCues, cueLabel, validateCueEdits } from "./cues.mjs";

function toRow(c) {
  return {
    id: c.id,
    start: Number(c.start),
    end: Number(c.end),
    text: c.text || "",
    translation: c.translation === undefined || c.translation === null ? "" : String(c.translation),
    flags: Array.isArray(c.flags) ? [...c.flags] : [],
  };
}

function snapshot(rows) {
  return rows.map((r) => ({ ...r }));
}

export function createDraft(cues) {
  return { rows: (cues || []).map(toRow), past: [], future: [] };
}

export function updateDraft(draft, id, field, value) {
  const row = draft.rows.find((r) => String(r.id) === String(id));
  if (!row) return false;
  draft.past.push(snapshot(draft.rows));
  draft.future.length = 0;
  if (field === "start" || field === "end") {
    row[field] = value === "" || value === null ? NaN : Number(value);
  } else {
    row[field] = String(value);
  }
  return true;
}

export function undoDraft(draft) {
  const prev = draft.past.pop();
  if (!prev) return false;
  draft.future.push(snapshot(draft.rows));
  draft.rows = prev;
  return true;
}

export function redoDraft(draft) {
  const next = draft.future.pop();
  if (!next) return false;
  draft.past.push(snapshot(draft.rows));
  draft.rows = next;
  return true;
}

export function isDirty(draft) {
  return Boolean(draft && draft.past.length > 0);
}

function romajiParamFromMode(mode) {
  if (mode === "original") return "off";
  if (mode === "reading") return "replace";
  return "extra";
}

function buildCueRow(cue, flags, langs) {
  const li = document.createElement("li");
  li.className = "cue-row";
  li.id = `cue-${cue.id}`;

  const head = document.createElement("div");
  head.className = "cue-row-head";
  const idEl = document.createElement("span");
  idEl.className = "cue-id";
  idEl.textContent = cueLabel(cue);

  const flEl = document.createElement("span");
  flEl.className = "cue-flags";
  const labels = {
    low_confidence: "Needs review",
    music: "Music",
    overlap_fixed: "Adjusted timing",
    split_long: "Split sentence",
    edited: "Edited",
  };
  flEl.textContent = (flags || []).map((f) => labels[f]).filter(Boolean).join(" · ");
  head.append(idEl, flEl);

  const times = document.createElement("div");
  times.className = "cue-times";
  for (const [field, label] of [["start", "Start (s)"], ["end", "End (s)"]]) {
    const lab = document.createElement("label");
    lab.textContent = label;
    const input = document.createElement("input");
    input.type = "number";
    input.step = "0.01";
    input.min = "0";
    input.value = Number.isFinite(cue[field]) ? String(cue[field]) : "";
    input.dataset.field = field;
    input.dataset.id = String(cue.id);
    input.setAttribute("aria-label", `${label} for line ${cue.id + 1}`);
    lab.appendChild(input);
    times.appendChild(lab);
  }

  const texts = document.createElement("div");
  texts.className = "cue-texts";
  for (const [field, label, cls, lang] of [
    ["text", "Original", "cue-src-input", langs.source || ""],
    ["translation", "Translation", "cue-tgt-input", langs.target || ""],
  ]) {
    const lab = document.createElement("label");
    lab.textContent = label;
    const input = document.createElement("input");
    input.type = "text";
    input.className = cls;
    if (lang && lang !== "auto") input.lang = lang;
    input.value = cue[field] ?? "";
    input.dataset.field = field;
    input.dataset.id = String(cue.id);
    input.setAttribute("aria-label", `${label} for line ${cue.id + 1}`);
    lab.appendChild(input);
    texts.appendChild(lab);
  }

  const seek = document.createElement("button");
  seek.type = "button";
  seek.className = "ghost compact cue-seek";
  seek.dataset.seek = String(cue.start);
  seek.textContent = "▷ Jump to this moment";

  li.append(head, times, texts, seek);
  return li;
}

export function bindEditor(bus) {
  const { state } = bus;
  const $ = (id) => document.getElementById(id);

  let loadSeq = 0;
  let stickyStatus = false;

  function disarmReload() {
    const btn = $("btn-reload-cues");
    if (!btn) return;
    delete btn.dataset.armed;
    btn.textContent = "Reload server version";
  }

  function syncDirtyUI() {
    const dirty = isDirty(state.draft);
    const lock = Boolean(state.saveBusy);
    for (const el of document.querySelectorAll("#cue-list input, #cue-list button")) {
      el.disabled = lock;
    }
    $("btn-reload-cues").disabled = lock;
    $("cue-save").disabled = lock || !state.jobId || !dirty;
    $("btn-undo").disabled = lock || !state.draft || state.draft.past.length === 0;
    $("btn-redo").disabled = lock || !state.draft || state.draft.future.length === 0;

    if (stickyStatus) return;
    if (dirty) $("save-status").textContent = "You have unsaved edits.";
    else if ($("save-status").textContent === "You have unsaved edits.") $("save-status").textContent = "";
  }

  function render() {
    const list = $("cue-list");
    list.textContent = "";
    const rows = state.draft
      ? filterCues(snapshot(state.draft.rows), $("cue-search").value, $("filter-warnings").checked)
      : [];

    const total = (state.cues || []).length;
    const flagged = (state.cues || []).filter((c) => c.flags?.includes("low_confidence")).length;
    $("cue-meta").textContent = `${total} ${total === 1 ? "line" : "lines"} · revision ${state.revision}.`;
    $("cue-warn").hidden = !flagged;
    if (flagged) {
      $("cue-warn").textContent = `${flagged} ${flagged === 1 ? "line needs" : "lines need"} review (low ASR confidence or edited alignment).`;
    }

    if (!rows.length) {
      const li = document.createElement("li");
      li.className = "state";
      li.textContent = $("cue-search").value || $("filter-warnings").checked
        ? "No lines match your search."
        : "No editable lines loaded yet.";
      list.appendChild(li);
    } else {
      for (const r of rows) {
        list.appendChild(buildCueRow(r, state.cueFlags.get(r.id) || r.flags || [], state.cueLangs));
      }
    }
    syncDirtyUI();
  }

  function refreshDownloads() {
    const ul = $("downloads");
    ul.textContent = "";
    if (!state.jobId) return;

    const opts = {
      layout: state.layoutMode || state.activeJob?.layout || "aligned",
      romaji: romajiParamFromMode(state.readingMode),
      speakers: Boolean(state.speakerColors),
    };

    const items = [
      { fmt: "ass", label: "Color-styled · ASS" },
      { fmt: "srt", label: "Universal · SRT" },
      { fmt: "vtt", label: "WebVTT · VTT" },
      { fmt: "json", label: "Editable data · JSON" },
    ];

    for (const item of items) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = exportUrl(state.jobId, item.fmt, opts);
      a.download = "";
      a.textContent = item.label;
      li.appendChild(a);
      ul.appendChild(li);
    }

    const burnRow = $("burnin-row");
    burnRow.hidden = state.activeJob?.media_kind !== "video" || !state.activeJob?.media_path;
    $("burnin-status").textContent = "";
  }

  async function load(jobId, { job = null } = {}) {
    const seq = ++loadSeq;
    state.jobId = jobId;
    if (job) state.activeJob = job;

    $("cue-err").hidden = true;
    $("conflict-bar").hidden = true;
    $("save-status").textContent = "";
    stickyStatus = false;
    disarmReload();

    try {
      const data = await getCues(jobId);
      if (seq !== loadSeq) return false;
      state.cues = data.cues;
      state.cueFlags = new Map(data.cues.map((c) => [c.id, c.flags || []]));
      state.cueLangs = { source: data.source_lang, target: data.target_lang };
      state.revision = data.revision;
      if (data.show_bible) state.showBible = data.show_bible;
      else state.showBible = state.activeJob?.show_bible || null;
      state.draft = createDraft(data.cues);

      $("btn-view-bible").hidden = !state.showBible;
      render();
      refreshDownloads();
      bus.player?.applyJobOptions?.(state.activeJob);
      return true;
    } catch (err) {
      if (seq !== loadSeq) return false;
      $("cue-err").hidden = false;
      $("cue-err").textContent = `Could not load cues: ${withAdvice(err)}`;
      return false;
    }
  }

  function confirmDiscard(nextLabel = "switch jobs") {
    if (state.saveBusy) {
      bus.notify?.("Saving edits — please wait a second before switching.", "err");
      return false;
    }
    if (!isDirty(state.draft)) return true;
    if (state.pendingDiscardAction === nextLabel) {
      state.pendingDiscardAction = null;
      return true;
    }
    state.pendingDiscardAction = nextLabel;
    bus.notify?.("You have unsaved cue edits. Click again to discard them, or save first.", "err");
    return false;
  }

  async function save() {
    if (!state.jobId || !state.draft || state.saveBusy) return;
    const edits = snapshot(state.draft.rows);
    const problems = validateCueEdits(edits);
    if (problems.length) {
      $("cue-err").hidden = false;
      $("cue-err").textContent = problems[0];
      return;
    }

    const capJobId = state.jobId;
    const capRev = state.revision;
    const btn = $("cue-save");
    state.saveBusy = true;
    btn.disabled = true;
    btn.textContent = "Saving…";
    $("cue-err").hidden = true;
    syncDirtyUI();

    try {
      const res = await putCues(capJobId, capRev, edits);
      if (state.jobId !== capJobId) return;
      state.revision = res.revision;
      if (Array.isArray(res.cues)) {
        state.cues = res.cues;
        state.cueFlags = new Map(res.cues.map((c) => [c.id, c.flags || []]));
        state.draft = createDraft(res.cues);
      } else {
        await load(capJobId);
      }
      $("conflict-bar").hidden = true;
      state.pendingDiscardAction = null;
      stickyStatus = true;
      $("save-status").textContent = "Saved! All subtitle exports updated instantly.";
      render();
      refreshDownloads();
      bus.player?.updatePreview?.();
      bus.player?.renderTranscript?.();
      bus.notify?.("Subtitle edits saved and exports updated.");
    } catch (err) {
      if (state.jobId !== capJobId) return;
      if (err.status === 409) {
        $("conflict-bar").hidden = false;
      }
      $("cue-err").hidden = false;
      $("cue-err").textContent = withAdvice(err);
    } finally {
      state.saveBusy = false;
      btn.textContent = "Save changes";
      syncDirtyUI();
    }
  }

  async function triggerBurnIn() {
    if (!state.jobId) return;
    const btn = $("btn-burn-mp4");
    const status = $("burnin-status");
    const opts = {
      layout: state.layoutMode || "aligned",
      romaji: romajiParamFromMode(state.readingMode),
      speakers: Boolean(state.speakerColors),
    };
    btn.disabled = true;
    status.textContent = "Rendering burned-in MP4 via local FFmpeg…";
    try {
      const res = await burnInMp4(state.jobId, opts);
      if (res?.download_url) {
        status.textContent = "Ready!";
        const a = document.createElement("a");
        a.href = res.download_url;
        a.download = res.filename || "glossub-burnin.mp4";
        a.click();
      } else if (res?.output_path) {
        status.textContent = `Saved to ${res.output_path}`;
      } else {
        status.textContent = "Burn-in complete.";
      }
      bus.notify?.("Burned-in MP4 is ready.");
    } catch (err) {
      status.textContent = `Burn-in failed: ${withAdvice(err)}`;
    } finally {
      btn.disabled = false;
    }
  }

  /* ---------- Event listeners ---------- */
  $("cue-search").addEventListener("input", () => { stickyStatus = false; render(); });
  $("filter-warnings").addEventListener("change", () => { stickyStatus = false; render(); });

  $("cue-list").addEventListener("input", (ev) => {
    const input = ev.target.closest("input[data-field]");
    if (!input || !state.draft) return;
    stickyStatus = false;
    state.pendingDiscardAction = null;
    updateDraft(state.draft, input.dataset.id, input.dataset.field, input.value);
    syncDirtyUI();
  });

  $("cue-list").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-seek]");
    if (!btn) return;
    bus.player?.seekAndPlay?.(Number(btn.dataset.seek));
  });

  $("btn-undo").addEventListener("click", () => {
    stickyStatus = false;
    if (state.draft && undoDraft(state.draft)) render();
  });

  $("btn-redo").addEventListener("click", () => {
    stickyStatus = false;
    if (state.draft && redoDraft(state.draft)) render();
  });

  $("cue-save").addEventListener("click", save);

  $("btn-reload-cues").addEventListener("click", () => {
    const btn = $("btn-reload-cues");
    if (isDirty(state.draft) && !btn.dataset.armed) {
      btn.dataset.armed = "1";
      btn.textContent = "Confirm: discard edits & reload";
      stickyStatus = false;
      $("save-status").textContent = "Click again to discard unsaved edits and reload from disk.";
      return;
    }
    if (state.jobId) void load(state.jobId);
  });

  $("btn-burn-mp4").addEventListener("click", triggerBurnIn);

  window.addEventListener("beforeunload", (ev) => {
    if (isDirty(state.draft)) {
      ev.preventDefault();
      ev.returnValue = "";
    }
  });

  bus.editor = {
    load,
    render,
    save,
    refreshDownloads,
    confirmDiscard,
    isDirty: () => isDirty(state.draft),
  };
}
