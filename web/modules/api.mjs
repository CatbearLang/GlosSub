/* api.mjs — Local REST + SSE client with defensive Rust/Spec model normalization.
 * 100% local loopback HTTP + EventSource; zero auth/cloud paths. */

export class ApiError extends Error {
  constructor(message, status = 0, hint = "") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.hint = hint;
  }
}

export function withAdvice(error) {
  if (!error) return "Unexpected error.";
  const msg = error.message || String(error);
  if (error.hint) return `${msg} ${error.hint}`;
  if (error.status === 409) return `${msg} Reload before saving to avoid overwriting newer edits.`;
  if (error.status === 0) return "Cannot reach the local glosSub server. Make sure `glossub serve` is running.";
  return msg;
}

export async function request(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, opts);
  } catch {
    throw new ApiError("Cannot reach the local glosSub server.", 0);
  }
  let body = null;
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    try { body = await res.json(); } catch { body = null; }
  } else {
    try {
      const txt = await res.text();
      if (txt) {
        try { body = JSON.parse(txt); } catch { body = { error: txt.slice(0, 260) }; }
      }
    } catch { body = null; }
  }
  if (!res.ok) {
    const detail = (body && (body.error || body.message || body.detail)) || `HTTP ${res.status}`;
    const hint = (body && body.hint) || "";
    const error = new ApiError(String(detail), res.status, String(hint));
    if (body?.code === "model_required") error.requiredModel = body.model_id;
    throw error;
  }
  return body;
}

/* ---------- Normalization helpers (accepts both Rust src/models.rs & Spec aliases) ---------- */

export function normalizeStatus(raw) {
  const s = String(raw || "pending").toLowerCase();
  if (s === "done" || s === "completed") return "completed";
  if (s === "error" || s === "failed") return "failed";
  if (s === "cancelled" || s === "canceled") return "cancelled";
  if (s === "running") return "running";
  if (s === "interrupted") return "failed";
  return "pending";
}

export function normalizeStage(raw) {
  const s = String(raw || "queued").toLowerCase();
  const map = {
    probing: "extract",
    extracting_audio: "extract",
    extract: "extract",
    transcribing: "transcribe",
    transcribe: "transcribe",
    cleaning_asr: "transcribe",
    segmenting: "transcribe",
    segment: "transcribe",
    romanizing: "transcribe",
    building_bible: "bible",
    bible: "bible",
    translating: "translate",
    translate: "translate",
    aligning: "translate",
    align: "translate",
    rendering: "render",
    render: "render",
    completed: "done",
    done: "done",
    failed: "error",
    error: "error",
    cancelled: "cancelled",
  };
  return map[s] || "queued";
}

export function parseSpeakerIndex(speaker) {
  if (Number.isInteger(speaker) && speaker >= 0) return speaker;
  if (typeof speaker === "string" && speaker.trim()) {
    const m = speaker.match(/(\d+)/);
    if (m) return Number.parseInt(m[1], 10);
  }
  return null;
}

export function normalizeJob(raw) {
  if (!raw || typeof raw !== "object") return null;
  const mediaPath = raw.media_path ?? raw.video ?? raw.request?.path ?? "";
  const mediaName = raw.media_name ?? raw.title ?? (mediaPath ? String(mediaPath).split(/[\\/]/).pop() : "Untitled");
  const status = normalizeStatus(raw.status);
  const stage = normalizeStage(raw.stage || (status === "completed" ? "done" : status));
  const rawProgress = Number(raw.progress);
  const progress = Number.isFinite(rawProgress)
    ? (rawProgress > 1 ? Math.min(1, rawProgress / 100) : Math.max(0, rawProgress))
    : (status === "completed" ? 1 : 0);

  return {
    id: String(raw.id || raw.job_id || ""),
    title: raw.title || mediaName,
    media_path: mediaPath,
    media_name: mediaName,
    media_kind: raw.media_kind || (raw.subtitle_import_path && !mediaPath ? "subtitle" : "video"),
    audio_track: raw.audio_track ?? raw.request?.audio_track ?? 0,
    subtitle_track: raw.subtitle_track ?? raw.request?.subtitle_track ?? null,
    subtitle_path: raw.subtitle_path ?? raw.subtitle_import_path ?? raw.request?.subtitle_path ?? null,
    media_duration_sec: raw.media_duration_sec ?? raw.duration ?? null,
    source_lang: raw.source_lang || raw.request?.source_lang || "auto",
    target_lang: raw.target_lang || raw.request?.target_lang || "en",
    provider_id: raw.provider_id || raw.llm_provider || raw.request?.llm_provider || "",
    model: raw.model || raw.llm_model || raw.request?.llm_model || "",
    whisper_model: raw.whisper_model || raw.request?.whisper_model || "",
    layout: raw.layout || raw.render_layout || raw.request?.layout || "aligned",
    romaji: raw.romaji || raw.request?.romaji || "extra",
    align: raw.align !== undefined ? Boolean(raw.align) : (raw.request?.align !== false),
    study_notes: raw.study_notes !== undefined ? Boolean(raw.study_notes) : true,
    status,
    stage,
    raw_stage: raw.stage || stage,
    progress,
    message: raw.message || "",
    error: raw.error || null,
    hint: raw.hint || null,
    cues_count: Number(raw.cues_count || 0),
    completed_batches: Number(raw.completed_batches ?? raw.batch_done ?? 0),
    total_batches: Number(raw.total_batches ?? raw.batch_total ?? 0),
    outputs: Array.isArray(raw.outputs) ? raw.outputs : [],
    show_bible: raw.show_bible || null,
    revision: Number(raw.revision || 0),
    created_at: raw.created_at || "",
    updated_at: raw.updated_at || "",
    request: raw.request || {
      path: mediaPath,
      source_lang: raw.source_lang || null,
      target_lang: raw.target_lang || "en",
      layout: raw.layout || raw.render_layout || "aligned",
      romaji: raw.romaji || "extra",
      align: raw.align !== false,
      title: raw.title || "",
    },
  };
}

export function normalizeCue(raw, fallbackIdx = 0) {
  const id = Number.isInteger(raw.id) ? raw.id : Number.isInteger(raw.index) ? raw.index : fallbackIdx;
  const text = String(raw.text ?? raw.source_text ?? "");
  const translation = raw.translation !== undefined
    ? (raw.translation === null ? "" : String(raw.translation))
    : String(raw.target_text ?? "");

  const words = Array.isArray(raw.words)
    ? raw.words.map((w) => ({
        text: String(w.text ?? ""),
        start: Number(w.start ?? 0),
        end: Number(w.end ?? 0),
        prob: w.prob !== undefined ? w.prob : (w.confidence !== undefined ? w.confidence : null),
      }))
    : [];

  const lexicalTokens = Array.isArray(raw.lexical_tokens)
    ? raw.lexical_tokens.map((t) => String(t))
    : [];

  const rawGroups = Array.isArray(raw.groups) ? raw.groups : Array.isArray(raw.alignments) ? raw.alignments : [];
  const groups = rawGroups.map((g, idx) => ({
    src_word_idx: Array.isArray(g.src_word_idx) ? g.src_word_idx
      : Array.isArray(g.src_indices) ? g.src_indices
      : Array.isArray(g.s) ? g.s : [],
    tgt_text: String(g.tgt_text ?? g.t ?? ""),
    color: Number.isInteger(g.color) ? g.color : Number.isInteger(g.color_idx) ? g.color_idx : idx,
    src_text: g.src_text ? String(g.src_text) : null,
    reading: g.reading ? String(g.reading) : null,
    gloss: g.gloss ? String(g.gloss) : null,
  }));

  const rawReadingSpans = Array.isArray(raw.reading_spans)
    ? raw.reading_spans
    : Array.isArray(raw.romanization_spans) ? raw.romanization_spans : [];
  const readingSpans = rawReadingSpans.map((sp) => ({
    text: String(sp.text ?? sp.reading ?? ""),
    start: Number.isInteger(sp.start) ? sp.start : Number.isInteger(sp.char_start) ? sp.char_start : 0,
    end: Number.isInteger(sp.end) ? sp.end : Number.isInteger(sp.char_end) ? sp.char_end : 0,
    space: sp.space !== undefined ? Boolean(sp.space) : true,
    uncertain: Boolean(sp.uncertain),
    surface: sp.surface ? String(sp.surface) : "",
    token_idx: Number.isInteger(sp.token_idx) ? sp.token_idx : null,
  }));

  const flags = new Set(Array.isArray(raw.flags) ? raw.flags : []);
  if (raw.low_confidence) flags.add("low_confidence");
  if (raw.music) flags.add("music");
  if (raw.edited) flags.add("edited");

  return {
    id,
    start: Number(raw.start ?? 0),
    end: Number(raw.end ?? 0),
    text,
    translation,
    reading: String(raw.reading ?? raw.romanization ?? ""),
    reading_spans: readingSpans,
    words,
    lexical_tokens: lexicalTokens,
    groups,
    note: raw.note && typeof raw.note === "object" ? {
      phrase: String(raw.note.phrase || ""),
      kind: String(raw.note.kind || "nuance"),
      explanation: String(raw.note.explanation || raw.note.text || ""),
    } : null,
    flags: [...flags],
    speaker: parseSpeakerIndex(raw.speaker),
    speaker_raw: raw.speaker ?? null,
    edited: Boolean(raw.edited),
  };
}

export function normalizeCueList(data) {
  const list = Array.isArray(data?.cues) ? data.cues.map((c, idx) => normalizeCue(c, idx)) : [];
  return {
    source_lang: data?.source_lang || "auto",
    target_lang: data?.target_lang || "en",
    revision: Number(data?.revision ?? 0),
    show_bible: data?.show_bible || null,
    cues: list,
  };
}

export function normalizeDoctor(raw) {
  if (!raw || typeof raw !== "object") return null;
  const providers = Array.isArray(raw.providers)
    ? raw.providers
    : Array.isArray(raw.detected_clis) ? raw.detected_clis : [];
  const installedModels = Array.isArray(raw.installed_whisper_models)
    ? raw.installed_whisper_models
    : Array.isArray(raw.whisper_models_downloaded) ? raw.whisper_models_downloaded : [];
  return {
    version: raw.version || "0.2.0",
    os: raw.os || "",
    arch: raw.arch || "",
    cpu_brand: raw.cpu_brand || "",
    cpu_cores: Number(raw.cpu_cores || 0),
    ram_gb: Number(raw.total_ram_gb ?? raw.ram_gb ?? 0),
    gpu_backend: raw.gpu_backend || raw.gpu_accel || "CPU",
    ffmpeg_ok: raw.ffmpeg ? Boolean(raw.ffmpeg.available) : Boolean(raw.ffmpeg_ok),
    ffmpeg_version: raw.ffmpeg?.version || raw.ffmpeg_version || "",
    ffprobe_ok: raw.ffprobe ? Boolean(raw.ffprobe.available) : Boolean(raw.ffprobe_ok),
    whisper_backend: raw.whisper_backend || "builtin",
    installed_whisper_models: installedModels,
    selected_model_ready: Boolean(raw.selected_model_ready),
    recommended_whisper_model: raw.recommended_whisper_model || "large-v3-turbo-q5_0",
    providers: providers.map((p) => ({
      id: p.id,
      kind: p.kind || "",
      display_name: p.display_name || p.name || p.id,
      available: Boolean(p.available ?? p.installed),
      authenticated: Boolean(p.authenticated),
      detail: p.detail || "",
      models: Array.isArray(p.models) ? p.models : [],
    })),
    data_dir: raw.data_dir || "",
    ready: Boolean(raw.ready),
    warnings: Array.isArray(raw.warnings) ? raw.warnings : [],
  };
}

export function normalizeVocabEntry(raw) {
  return {
    id: String(raw.id ?? ""),
    job_id: raw.job_id ? String(raw.job_id) : null,
    cue_id: raw.cue_id ?? raw.cue_index ?? null,
    surface: String(raw.surface ?? raw.term ?? ""),
    lemma: String(raw.lemma ?? raw.term ?? raw.surface ?? ""),
    reading: String(raw.reading ?? ""),
    pos: String(raw.pos ?? ""),
    contextual_meaning: String(raw.contextual_meaning ?? raw.translation ?? ""),
    literal_meaning: String(raw.literal_meaning ?? ""),
    register: String(raw.register ?? "neutral"),
    grammar_note: String(raw.grammar_note ?? raw.notes ?? ""),
    source_lang: String(raw.source_lang ?? ""),
    target_lang: String(raw.target_lang ?? ""),
    context_src: String(raw.context_src ?? raw.context_sentence ?? ""),
    context_tgt: String(raw.context_tgt ?? raw.context_translation ?? ""),
    source_title: String(raw.source_title ?? ""),
    timestamp_sec: raw.timestamp_sec !== undefined && raw.timestamp_sec !== null ? Number(raw.timestamp_sec) : null,
    tags: Array.isArray(raw.tags) ? raw.tags : [],
    created_at: raw.created_at || "",
  };
}

/* ---------- Doctor, Config & Whisper Models ---------- */

export const getDoctor = async () => normalizeDoctor(await request("/api/doctor"));

export const getConfig = () => request("/api/config");

export const putConfig = (patch) => request("/api/config", {
  method: "PUT",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(patch),
});

export const testLlm = (body) => request("/api/config/test-llm", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const getModels = () => request("/api/models");

export const startModelDownload = (id) => request(`/api/models/${encodeURIComponent(id)}/download`, {
  method: "POST",
});

export const deleteModel = (id) => request(`/api/models/${encodeURIComponent(id)}`, {
  method: "DELETE",
});

export function subscribeModelDownload(modelId, { onProgress, onDone, onError } = {}) {
  const url = `/api/models/${encodeURIComponent(modelId)}/download/events`;
  const es = new EventSource(url);
  const safeParse = (ev) => {
    try { return JSON.parse(ev.data); } catch { return null; }
  };
  const handle = (payload) => {
    if (!payload) return;
    const pct = payload.pct !== undefined
      ? Number(payload.pct)
      : payload.progress !== undefined ? Number(payload.progress) * 100
      : payload.total_bytes ? (Number(payload.downloaded_bytes || 0) / Number(payload.total_bytes)) * 100 : 0;
    if (payload.done || payload.status === "done") {
      es.close();
      onDone?.(payload);
    } else if (payload.error) {
      es.close();
      onError?.(payload.error);
    } else {
      onProgress?.({ ...payload, pct: Math.max(0, Math.min(100, pct)) });
    }
  };
  es.addEventListener("progress", (ev) => handle(safeParse(ev)));
  es.addEventListener("model_download_progress", (ev) => handle(safeParse(ev)));
  es.addEventListener("done", (ev) => { es.close(); onDone?.(safeParse(ev)); });
  es.addEventListener("error", (ev) => {
    const data = ev.data ? safeParse(ev) : null;
    if (data?.error) { es.close(); onError?.(data.error); }
    else if (es.readyState === EventSource.CLOSED) { onError?.("Download stream closed."); }
  });
  es.onmessage = (ev) => handle(safeParse(ev));
  return () => es.close();
}

/* ---------- Media, Browse & Upload ---------- */

export const browseLocal = (path = "") => request(`/api/browse?path=${encodeURIComponent(path)}`);

export const preparePreview = (id) => request(`/api/jobs/${encodeURIComponent(id)}/preview`, { method: "POST" });

export const getTracks = (path) => request(`/api/tracks?path=${encodeURIComponent(path)}`);

export const getSubtitles = (path) => request(`/api/subtitles?path=${encodeURIComponent(path)}`);

export const mediaUrl = (path) => `/api/media?path=${encodeURIComponent(path)}`;

export function uploadFile(file, { onProgress, signal } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const abort = () => xhr.abort();
    if (signal?.aborted) { reject(new ApiError("Upload canceled.", 0)); return; }
    xhr.open("POST", `/api/uploads?filename=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0) {
        onProgress?.(Math.min(1, ev.loaded / ev.total));
      }
    };
    xhr.onerror = () => reject(new ApiError("Upload failed. Check that the local server is running.", 0));
    xhr.onabort = () => reject(new ApiError("Upload canceled.", 0));
    xhr.onload = () => {
      signal?.removeEventListener("abort", abort);
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch { body = null; }
      if (xhr.status >= 200 && xhr.status < 300 && body?.path) {
        resolve(body);
        return;
      }
      reject(new ApiError(body?.error || body?.detail || `Upload failed (HTTP ${xhr.status}).`, xhr.status, body?.hint || ""));
    };
    signal?.addEventListener("abort", abort, { once: true });
    xhr.send(file);
  });
}

/* ---------- Jobs & SSE Live Streaming ---------- */

export async function createJob(body) {
  const res = await request("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return {
    job_id: String(res.job_id || res.id || res.job?.id || ""),
    reused: Boolean(res.reused),
    job: res.job ? normalizeJob(res.job) : normalizeJob(res),
  };
}

export async function listJobs() {
  const res = await request("/api/jobs");
  const arr = Array.isArray(res) ? res : Array.isArray(res?.jobs) ? res.jobs : [];
  return arr.map(normalizeJob).filter(Boolean);
}

export async function getJob(id) {
  return normalizeJob(await request(`/api/jobs/${encodeURIComponent(id)}`));
}

export const cancelJob = (id) => request(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });

export async function retryJob(id) {
  const res = await request(`/api/jobs/${encodeURIComponent(id)}/retry`, { method: "POST" });
  return {
    job_id: String(res.job_id || res.id || res.job?.id || id),
    job: res.job ? normalizeJob(res.job) : normalizeJob(res),
  };
}

export const deleteJob = (id) => request(`/api/jobs/${encodeURIComponent(id)}`, { method: "DELETE" });

export function subscribeJobEvents(jobId, { onUpdate, onBible, onDone, onError, onCancelled, onConnection } = {}) {
  const url = `/api/jobs/${encodeURIComponent(jobId)}/events`;
  const es = new EventSource(url);
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    es.close();
  };
  const safeParse = (ev) => {
    try { return JSON.parse(ev.data); } catch { return null; }
  };
  const dispatch = (kind, data) => {
    if (!data || closed) return;
    const type = kind || data.type || "";
    if (type === "bible" && data.show_bible) {
      onBible?.(data.show_bible);
      return;
    }
    if (type === "done" || type === "completed" || normalizeStatus(data.status) === "completed") {
      close();
      onDone?.(data);
      return;
    }
    if (type === "cancelled" || normalizeStatus(data.status) === "cancelled") {
      close();
      onCancelled?.(data);
      return;
    }
    // A late subscriber receives a snapshot followed by a terminal event.
    // Only that second event carries the provider diagnostic and recovery hint.
    if (type === "error" || type === "failed" ||
        (type !== "snapshot" && normalizeStatus(data.status) === "failed")) {
      close();
      onError?.(data);
      return;
    }
    onUpdate?.({
      stage: normalizeStage(data.stage),
      raw_stage: data.stage || "",
      progress: Number.isFinite(Number(data.progress))
        ? (Number(data.progress) > 1 ? Number(data.progress) / 100 : Number(data.progress))
        : null,
      message: data.message || "",
      completed_batches: data.batch_done ?? data.completed_batches ?? null,
      total_batches: data.batch_total ?? data.total_batches ?? null,
      cues_count: data.cues_count ?? data.cues_done ?? null,
      status: data.status ? normalizeStatus(data.status) : "running",
    });
  };

  es.onopen = () => onConnection?.(true);
  for (const name of ["snapshot", "progress", "stage_changed", "batch_completed", "log", "bible", "done", "completed", "error", "failed", "cancelled"]) {
    es.addEventListener(name, (ev) => {
      if (name === "error" && !ev.data) {
        onConnection?.(false);
        return;
      }
      dispatch(name, safeParse(ev));
    });
  }
  es.onmessage = (ev) => dispatch("", safeParse(ev));
  es.onerror = () => {
    if (!closed) onConnection?.(false);
  };
  return close;
}

/* ---------- Cues, Editor, Gloss & Export ---------- */

export async function getCues(jobId) {
  return normalizeCueList(await request(`/api/jobs/${encodeURIComponent(jobId)}/cues`));
}

export async function putCues(jobId, revision, cues) {
  const payload = cues.map((c) => ({
    id: c.id,
    index: c.id,
    start: Number(c.start),
    end: Number(c.end),
    text: c.text,
    source_text: c.text,
    translation: c.translation ?? "",
    target_text: c.translation ?? "",
  }));
  const res = await request(`/api/jobs/${encodeURIComponent(jobId)}/cues`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ revision, cues: payload }),
  });
  return {
    job_id: String(res.job_id || jobId),
    revision: Number(res.revision ?? revision + 1),
    outputs: Array.isArray(res.outputs) ? res.outputs : [],
    cues: Array.isArray(res.cues) ? res.cues.map((c, idx) => normalizeCue(c, idx)) : null,
  };
}

export function requestGloss(jobId, { cue_id, surface, token_indices = [] }) {
  return request(`/api/jobs/${encodeURIComponent(jobId)}/gloss`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      cue_id,
      surface,
      token_indices,
    }),
  });
}

export function exportUrl(jobId, fmt, { layout, romaji, speakers } = {}) {
  const params = new URLSearchParams();
  if (layout) params.set("layout", layout);
  if (romaji) params.set("romaji", romaji);
  if (speakers) params.set("speakers", "true");
  const qs = params.toString();
  return `/api/jobs/${encodeURIComponent(jobId)}/export/${encodeURIComponent(fmt)}${qs ? `?${qs}` : ""}`;
}

export function burnInMp4(jobId, { layout = "aligned", romaji = "extra", speakers = false } = {}) {
  return request(`/api/jobs/${encodeURIComponent(jobId)}/burn-in`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ layout, romaji, speakers }),
  });
}

/* ---------- Vocabulary Deck & Anki TSV ---------- */

export async function listVocab({ q = "", lang = "" } = {}) {
  const params = new URLSearchParams();
  if (q.trim()) params.set("q", q.trim());
  if (lang) params.set("lang", lang);
  const qs = params.toString();
  const res = await request(`/api/vocab${qs ? `?${qs}` : ""}`);
  const arr = Array.isArray(res) ? res : Array.isArray(res?.entries) ? res.entries : [];
  return {
    entries: arr.map(normalizeVocabEntry),
    total: Number(res?.total ?? arr.length),
  };
}

export async function saveVocab(entry) {
  const res = await request("/api/vocab", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(entry),
  });
  return normalizeVocabEntry(res?.entry || res);
}

export const deleteVocab = (id) => request(`/api/vocab/${encodeURIComponent(id)}`, { method: "DELETE" });

export function vocabExportUrl(lang = "") {
  return lang ? `/api/vocab/export.tsv?lang=${encodeURIComponent(lang)}` : "/api/vocab/export.tsv";
}
