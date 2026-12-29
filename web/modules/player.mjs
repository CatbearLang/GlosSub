/* player.mjs — Cinema video player, exact `.subtitle-pairs` interlinear overlay
 * (72% --fit shrink, 36% viewport cap, 8-way dark outline), practice transport,
 * speed control, keyboard shortcuts, and Synced Interactive Transcript Sidebar. */

import { mediaUrl } from "./api.mjs";
import {
  activeCueIndex,
  previewSegments,
  previewPairs,
  DEFAULT_PREVIEW_PALETTE,
  fmtClock,
  speakerPalette,
  readingSegments,
  hasSpeakers,
  hasReadings,
  filterCues,
} from "./cues.mjs";

const SPEEDS = [0.5, 0.75, 0.85, 1.0, 1.25, 1.5];
const SIZES = [0.75, 0.85, 1.0, 1.15, 1.3, 1.5];

export function readingModeFor(romaji) {
  if (romaji === "off") return "original";
  if (romaji === "replace") return "reading";
  return "both";
}

export function isEditableTarget(el) {
  if (!el || el === document.body) return false;
  if (typeof el.closest === "function" && el.closest("textarea, input, select, [contenteditable]")) {
    return true;
  }
  const tag = String(el.tagName || "").toLowerCase();
  return tag === "textarea" || tag === "input" || tag === "select" || el.isContentEditable === true;
}

export function adjacentCue(cues, seconds, direction) {
  const t = Number.isFinite(Number(seconds)) ? Number(seconds) : 0;
  const ordered = [...cues].sort((a, b) => a.start - b.start);
  if (direction > 0) return ordered.find((c) => c.start > t + 0.05) || null;
  const current = ordered.findIndex((c) => t >= c.start - 0.02 && t < c.end);
  if (current >= 0) return ordered[Math.max(0, current - 1)];
  return ordered.filter((c) => c.start < t).at(-1) || null;
}

export function seekTo(video, seconds) {
  const t = Number(seconds);
  if (!video || !Number.isFinite(t) || t < 0) return;
  try { video.currentTime = t; } catch { /* metadata not ready yet */ }
}

export function playSafe(video) {
  if (!video) return;
  try {
    const p = video.play();
    if (p && typeof p.catch === "function") p.catch(() => {});
  } catch { /* autoplay policy */ }
}

export function repeatSeek(anchor, seconds) {
  const t = Number(seconds);
  if (!anchor || !Number.isFinite(t)) return null;
  const s = Number(anchor.start);
  const e = Number(anchor.end);
  if (!Number.isFinite(s) || !Number.isFinite(e) || !(e > s)) return null;
  if (t < s - 0.05 || t > e + 0.5) return null;
  if (t >= e) return s;
  return null;
}

export function repeatLost(anchor, seconds) {
  const t = Number(seconds);
  if (!anchor || !Number.isFinite(t)) return true;
  const s = Number(anchor.start);
  const e = Number(anchor.end);
  if (!Number.isFinite(s) || !Number.isFinite(e)) return true;
  return t < s - 0.05 || t > e + 0.5;
}

export function shouldPauseAfter(cue, seconds, pausedId) {
  const t = Number(seconds);
  return Boolean(cue) && Number.isFinite(t) && cue.id !== pausedId
    && t >= Number(cue.end) - 0.06 && t < Number(cue.end) + 1.5;
}

async function probeMediaStatus(url) {
  try {
    const res = await fetch(url, { headers: { Range: "bytes=0-0" } });
    if (res.body && typeof res.body.cancel === "function") res.body.cancel().catch(() => {});
    return res.status;
  } catch {
    return 0;
  }
}

export function bindPlayer(bus) {
  const { state } = bus;
  const $ = (id) => document.getElementById(id);

  const video = $("preview");
  const preview = $("cue-preview");
  const pairsEl = $("cue-preview-pairs");
  const srcEl = $("cue-preview-src");
  const readingEl = $("cue-preview-reading");
  const tgtEl = $("cue-preview-tgt");

  let painted = null;
  let fitFrame = null;
  let currentPath = null;
  let sourceGeneration = 0;
  let localBlobUrl = null;
  let pausedId = null;
  let armedCue = null;
  let pauseFrame = null;
  let ownSeek = false;
  let activeTranscriptCueId = null;
  let showStudyNotes = true;

  /* ---------- Preferences persisted in localStorage ---------- */
  const readPref = (key, fallback) => {
    try {
      const val = localStorage.getItem(key);
      return val === null ? fallback : val;
    } catch { return fallback; }
  };
  const writePref = (key, val) => {
    try { localStorage.setItem(key, String(val)); } catch { /* ignore */ }
  };

  state.subtitleSize = Number(readPref("glosSub.subtitleSize", "1")) || 1;
  if (!SIZES.includes(state.subtitleSize)) state.subtitleSize = 1;
  state.subtitleBox = readPref("glosSub.subtitleBox", "0") === "1";
  state.playbackSpeed = Number(readPref("glosSub.speed", "1")) || 1;
  if (!SPEEDS.includes(state.playbackSpeed)) state.playbackSpeed = 1;
  state.sidebarOpen = readPref("glosSub.sidebar", "1") !== "0";

  function palette(speaker = null) {
    if (speaker) return speaker.shades;
    return Array.isArray(state.palette) && state.palette.length ? state.palette : DEFAULT_PREVIEW_PALETTE;
  }

  function srcJoiner() {
    const lang = String(state.cueLangs?.source || "").toLowerCase().slice(0, 2);
    return ["ja", "zh", "yu"].includes(lang) ? "" : " ";
  }

  function canUseCues() {
    return Array.isArray(state.cues) && state.cues.length > 0;
  }

  function currentIndex() {
    if (!canUseCues()) return -1;
    return activeCueIndex(state.cues, video.currentTime);
  }

  /* ---------- Reading switch dynamic labels ---------- */
  function syncReadingLabels() {
    const lang = String(state.cueLangs?.source || "").toLowerCase().slice(0, 2);
    const readBtn = $("tab-reading-mode");
    const origBtn = $("tab-original-mode");
    if (!readBtn || !origBtn) return;
    if (lang === "zh") {
      readBtn.textContent = "Pinyin";
      origBtn.textContent = "中文";
      origBtn.lang = "zh";
    } else if (lang === "ko") {
      readBtn.textContent = "Romanized";
      origBtn.textContent = "한국어";
      origBtn.lang = "ko";
    } else {
      readBtn.textContent = "Romaji";
      origBtn.textContent = "日本語";
      origBtn.lang = "ja";
    }
  }

  function syncViewingControls() {
    const ready = canUseCues();
    for (const id of ["btn-prev-cue", "btn-next-cue", "btn-repeat-cue", "btn-auto-pause"]) {
      if ($(id)) $(id).disabled = !ready;
    }

    const readings = hasReadings(state.cues);
    const speakers = hasSpeakers(state.cues);
    const mode = state.readingMode || "both";
    const readingSwitch = $("reading-switch");
    if (readingSwitch) {
      readingSwitch.hidden = !readings;
      syncReadingLabels();
      for (const btn of readingSwitch.querySelectorAll("button[data-reading]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.reading === mode));
      }
    }

    const layoutSwitch = $("layout-switch");
    if (layoutSwitch) {
      const hasGroups = state.cues.some((c) => Array.isArray(c.groups) && c.groups.length > 0);
      layoutSwitch.hidden = !hasGroups;
      for (const btn of layoutSwitch.querySelectorAll("button[data-layout]")) {
        btn.setAttribute("aria-pressed", String(btn.dataset.layout === (state.layoutMode || "aligned")));
      }
    }

    const spToggle = $("toggle-speakers");
    if (spToggle) {
      spToggle.hidden = !speakers;
      spToggle.setAttribute("aria-pressed", String(Boolean(state.speakerColors)));
      $("speaker-toggle-label").textContent = `Color per speaker: ${state.speakerColors ? "on" : "off"}`;
    }
  }

  /* ---------- Interactive clickable subtitle token builders ---------- */
  function renderClickableSegments(el, segs, cue) {
    el.textContent = "";
    for (const seg of segs) {
      if (!seg.text) continue;
      if (!seg.surface) {
        el.appendChild(document.createTextNode(seg.text));
        continue;
      }
      const sp = document.createElement("span");
      sp.className = seg.uncertain ? "gloss-token reading-uncertain" : "gloss-token";
      sp.textContent = seg.text;
      if (seg.color) sp.style.color = seg.color;
      sp.title = seg.uncertain
        ? "Dictionary reading of proper name (may vary by person) · Click for contextual gloss"
        : "Click for contextual gloss";
      sp.addEventListener("click", (ev) => {
        ev.stopPropagation();
        bus.gloss?.open({
          anchorEl: sp,
          cue,
          surface: seg.surface,
          tokenIndices: seg.tokenIndices || [],
        });
      });
      el.appendChild(sp);
    }
  }

  function renderPlainSegments(el, segs) {
    el.textContent = "";
    for (const seg of segs) {
      if (!seg.text) continue;
      if (!seg.color) {
        el.appendChild(document.createTextNode(seg.text));
        continue;
      }
      const sp = document.createElement("span");
      sp.textContent = seg.text;
      sp.style.color = seg.color;
      el.appendChild(sp);
    }
  }

  function renderPairs(pairs, cue) {
    pairsEl.textContent = "";
    const srcLang = state.cueLangs?.source || "";
    const tgtLang = state.cueLangs?.target || "";
    for (const pair of pairs) {
      const col = document.createElement("div");
      col.className = "subtitle-pair";
      if (pair.color) col.style.color = pair.color;
      if (pair.surface) {
        col.classList.add("gloss-token");
        col.title = "Click for contextual gloss";
        col.addEventListener("click", (ev) => {
          ev.stopPropagation();
          bus.gloss?.open({
            anchorEl: col,
            cue,
            surface: pair.surface,
            tokenIndices: pair.tokenIndices || [],
          });
        });
      }
      const original = document.createElement("span");
      original.className = "subtitle-pair-src";
      original.lang = srcLang;
      original.textContent = pair.src;

      const translation = document.createElement("span");
      translation.className = "subtitle-pair-tgt";
      translation.lang = tgtLang;
      translation.textContent = pair.tgt;

      col.append(original, translation);
      pairsEl.appendChild(col);
    }
  }

  /* Exact ink-width measurement for 72% source shrink parity with position.py */
  function inkWidth(el) {
    const range = document.createRange?.();
    if (!range) return 0;
    range.selectNodeContents(el);
    return range.getBoundingClientRect().width;
  }

  function fitPairColumns() {
    for (const pair of pairsEl.querySelectorAll(".subtitle-pair")) {
      const s = pair.querySelector(".subtitle-pair-src");
      const t = pair.querySelector(".subtitle-pair-tgt");
      if (!s || !t) continue;
      s.style.removeProperty("--fit");
      const targetW = t.textContent.trim() ? inkWidth(t) : 0;
      const sourceW = inkWidth(s);
      if (targetW > 0 && sourceW > targetW) {
        s.style.setProperty("--fit", String(Math.max(0.72, targetW / sourceW)));
      }
    }
  }

  /* Exact 36% player-shell height cap & aligned source baseline band */
  function fitPreview() {
    fitFrame = null;
    if (preview.clientWidth <= 0) return;
    let scale = Math.max(0.8, Math.min(1, preview.clientWidth / 560)) * (state.subtitleSize || 1);
    const shellHeight = preview.parentElement?.getBoundingClientRect?.().height || 0;
    for (let attempt = 0; attempt < 4; attempt++) {
      preview.style.setProperty("--subtitle-scale", String(scale));
      pairsEl.style.removeProperty("--pair-source-height");
      if (!pairsEl.hidden) {
        fitPairColumns();
        const heights = [...pairsEl.querySelectorAll(".subtitle-pair-src")]
          .map((el) => el.getBoundingClientRect().height);
        const maxH = heights.length ? Math.max(...heights) : 0;
        pairsEl.style.setProperty("--pair-source-height", `${Math.ceil(maxH)}px`);
      }
      const used = preview.getBoundingClientRect().height;
      const limit = shellHeight * 0.36;
      if (!shellHeight || !used || used <= limit || scale <= 0.55) break;
      scale = Math.max(0.55, scale * Math.max(0.7, limit / used));
    }
  }

  function queueFit() {
    if (fitFrame !== null) return;
    fitFrame = requestAnimationFrame(fitPreview);
  }

  if (typeof ResizeObserver === "function" && preview.parentElement) {
    new ResizeObserver(queueFit).observe(preview.parentElement);
  } else {
    window.addEventListener("resize", queueFit);
  }

  /* ---------- Study note bar & active row highlighting ---------- */
  function syncStudyNote(cue) {
    const noteBtn = $("btn-note-toggle");
    const noteBar = $("cue-note-bar");
    const note = cue?.note;
    if (!note || !note.explanation) {
      noteBtn.hidden = true;
      noteBar.hidden = true;
      return;
    }
    noteBtn.hidden = false;
    noteBtn.setAttribute("aria-pressed", String(showStudyNotes));
    noteBar.hidden = !showStudyNotes;
    $("cue-note-kind").textContent = note.kind || "Note";
    $("cue-note-phrase").textContent = note.phrase || "";
    $("cue-note-text").textContent = note.explanation;
  }

  function syncActiveHighlights(cue) {
    const cueId = cue ? cue.id : null;
    if (cueId === activeTranscriptCueId) return;
    activeTranscriptCueId = cueId;
    for (const row of document.querySelectorAll("#cue-list .cue-row")) {
      row.classList.toggle("active", cueId !== null && row.id === `cue-${cueId}`);
    }
    for (const item of document.querySelectorAll("#transcript-list .transcript-item")) {
      const match = cueId !== null && item.dataset.cueId === String(cueId);
      item.classList.toggle("is-active", match);
      if (match && state.sidebarOpen) {
        item.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    }
  }

  function updatePreview() {
    syncViewingControls();
    const idx = currentIndex();
    const cue = idx >= 0 ? state.cues[idx] : null;

    syncStudyNote(cue);
    syncActiveHighlights(cue);

    const layout = state.layoutMode || "aligned";
    const mode = hasReadings(state.cues) ? (state.readingMode || "both") : "original";
    const key = [
      state.cues.length, state.showSrc, state.showTgt, layout,
      state.cueLangs?.source, state.cueLangs?.target, mode, state.speakerColors,
    ].join("/");

    if (painted?.cue === cue && painted?.key === key && painted?.palette === state.palette) return;
    painted = { cue, key, palette: state.palette };

    srcEl.lang = state.cueLangs?.source || "";
    tgtEl.lang = state.cueLangs?.target || "";
    srcEl.style.display = state.showSrc ? "" : "none";
    tgtEl.style.display = state.showTgt ? "" : "none";
    pairsEl.hidden = true;
    pairsEl.textContent = "";
    readingEl.hidden = true;
    readingEl.textContent = "";

    const speaker = cue ? speakerPalette(cue, state.speakerColors) : null;
    const grouped = Boolean(speaker) && Array.isArray(cue?.groups) && cue.groups.length > 0;
    if (speaker) preview.style.setProperty("--speaker-color", grouped ? speaker.pale : speaker.base);
    else preview.style.removeProperty("--speaker-color");

    if (!cue) {
      srcEl.textContent = "";
      tgtEl.textContent = "";
      return;
    }

    const pal = palette(speaker);
    const segs = previewSegments(cue, pal);
    const hasReading = mode !== "original" && typeof cue.reading === "string" && cue.reading.trim().length > 0;
    const paired = layout === "aligned" && state.showSrc && state.showTgt && segs.grouped;

    if (paired) {
      renderPairs(previewPairs(cue, pal, srcJoiner(), { reading: hasReading && mode === "reading" }), cue);
      pairsEl.hidden = false;
      srcEl.style.display = "none";
      tgtEl.style.display = "none";
      srcEl.textContent = "";
      tgtEl.textContent = "";
      if (hasReading && mode === "both") {
        renderClickableSegments(readingEl, readingSegments(cue, pal), cue);
        readingEl.hidden = false;
      }
    } else {
      if (!state.showSrc) {
        srcEl.textContent = "";
      } else if (hasReading && mode === "reading") {
        renderClickableSegments(srcEl, readingSegments(cue, pal), cue);
        srcEl.lang = `${state.cueLangs?.source || "ja"}-Latn`;
      } else {
        renderClickableSegments(srcEl, segs.src, cue);
        if (hasReading && mode === "both") {
          renderClickableSegments(readingEl, readingSegments(cue, pal), cue);
          readingEl.hidden = false;
        }
      }
      if (state.showTgt) renderPlainSegments(tgtEl, segs.tgt);
      else tgtEl.textContent = "";
    }
    queueFit();
  }

  /* ---------- Synced Interactive Transcript Sidebar ---------- */
  function renderTranscript() {
    const list = $("transcript-list");
    if (!list) return;
    list.textContent = "";
    const q = $("transcript-search")?.value || "";
    const reviewOnly = Boolean($("transcript-review-only")?.checked);
    const rows = filterCues(state.cues || [], q, reviewOnly);
    $("transcript-count").textContent = `${rows.length} / ${(state.cues || []).length} lines`;

    if (!rows.length) {
      const empty = document.createElement("li");
      empty.className = "state";
      empty.textContent = q || reviewOnly ? "No lines match your filter." : "No subtitle lines loaded.";
      list.appendChild(empty);
      return;
    }

    const srcLang = state.cueLangs?.source || "";
    const tgtLang = state.cueLangs?.target || "";
    for (const cue of rows) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "transcript-item";
      btn.dataset.cueId = String(cue.id);
      btn.dataset.start = String(cue.start);
      if (cue.id === activeTranscriptCueId) btn.classList.add("is-active");

      const meta = document.createElement("div");
      meta.className = "ti-meta";
      const ts = document.createElement("span");
      ts.textContent = `#${cue.id + 1} · ${fmtClock(cue.start)}`;
      const badges = document.createElement("span");
      badges.className = "ti-badges";
      if (cue.flags?.includes("low_confidence")) {
        const w = document.createElement("span");
        w.textContent = "⚠";
        w.title = "Needs review";
        badges.appendChild(w);
      }
      if (cue.note) {
        const n = document.createElement("span");
        n.textContent = "💡";
        n.title = `${cue.note.kind}: ${cue.note.phrase}`;
        badges.appendChild(n);
      }
      meta.append(ts, badges);

      const src = document.createElement("span");
      src.className = "ti-src";
      src.lang = srcLang;
      src.textContent = cue.text;
      btn.append(meta, src);

      if (cue.reading) {
        const rd = document.createElement("span");
        rd.className = "ti-read";
        rd.textContent = cue.reading;
        btn.appendChild(rd);
      }
      if (cue.translation) {
        const tg = document.createElement("span");
        tg.className = "ti-tgt";
        tg.lang = tgtLang;
        tg.textContent = cue.translation;
        btn.appendChild(tg);
      }
      li.appendChild(btn);
      list.appendChild(li);
    }
  }

  /* ---------- Media attach / clear / playback ---------- */
  function attach(path, { name = "", isSubtitleOnly = false } = {}) {
    sourceGeneration += 1;
    currentPath = path || null;
    state.repeatAnchor = null;
    state.repeat = false;
    $("btn-repeat-cue").setAttribute("aria-pressed", "false");
    $("btn-repeat-cue").textContent = "Repeat line: off";
    $("codec-warn").hidden = true;
    bus.gloss?.close?.({ resume: false });

    const label = name || (path ? String(path).split(/[\\/]/).pop() : "Selected media");
    $("preview-name").textContent = label;
    $("preview-name").title = path || label;

    const localCtrl = $("local-preview-controls");
    if (isSubtitleOnly || !path) {
      video.pause();
      video.removeAttribute("src");
      video.load();
      localCtrl.hidden = false;
    } else {
      localCtrl.hidden = true;
      video.removeAttribute("src");
      video.load();
      video.src = mediaUrl(path);
      video.playbackRate = state.playbackSpeed;
    }
    painted = null;
    updatePreview();
  }

  function attachLocalBlob(file) {
    if (localBlobUrl) URL.revokeObjectURL(localBlobUrl);
    localBlobUrl = URL.createObjectURL(file);
    sourceGeneration += 1;
    video.removeAttribute("src");
    video.load();
    video.src = localBlobUrl;
    video.playbackRate = state.playbackSpeed;
    $("preview-name").textContent = file.name;
    $("codec-warn").hidden = true;
    $("local-preview-controls").hidden = true;
    painted = null;
    updatePreview();
  }

  function clear() {
    sourceGeneration += 1;
    currentPath = null;
    video.pause();
    video.removeAttribute("src");
    video.load();
    state.repeat = false;
    state.repeatAnchor = null;
    bus.gloss?.close?.({ resume: false });
    painted = null;
    updatePreview();
  }

  function step(dir) {
    if (!canUseCues()) return;
    const target = adjacentCue(state.cues, video.currentTime, dir);
    if (!target) return;
    bus.gloss?.close?.({ resume: false });
    seekTo(video, target.start);
    playSafe(video);
  }

  function seekAndPlay(seconds) {
    bus.gloss?.close?.({ resume: false });
    seekTo(video, seconds);
    playSafe(video);
  }

  /* ---------- Auto-pause + repeat loop ---------- */
  function checkAutoPause() {
    if (!state.autoPause || state.repeat || video.paused || !canUseCues()) return false;
    const i = currentIndex();
    if (!shouldPauseAfter(armedCue, video.currentTime, pausedId)) {
      if (i >= 0) armedCue = state.cues[i];
      return false;
    }
    pausedId = armedCue.id;
    video.pause();
    if (video.currentTime >= armedCue.end - 0.02) {
      ownSeek = true;
      seekTo(video, Math.max(armedCue.start, armedCue.end - 0.05));
    }
    return true;
  }

  function watchAutoPause() {
    pauseFrame = null;
    if (!state.autoPause || video.paused || checkAutoPause()) return;
    pauseFrame = requestAnimationFrame(watchAutoPause);
  }

  video.addEventListener("play", () => {
    video.playbackRate = state.playbackSpeed;
    if (pauseFrame === null) pauseFrame = requestAnimationFrame(watchAutoPause);
  });

  video.addEventListener("seeking", () => {
    if (ownSeek) { ownSeek = false; return; }
    pausedId = null;
    armedCue = null;
  });

  video.addEventListener("timeupdate", () => {
    checkAutoPause();
    if (state.repeat && canUseCues()) {
      const t = video.currentTime;
      const i = currentIndex();
      if (i >= 0) state.repeatAnchor = { start: state.cues[i].start, end: state.cues[i].end };
      else if (repeatLost(state.repeatAnchor, t)) state.repeatAnchor = null;
      const target = repeatSeek(state.repeatAnchor, t);
      if (target !== null) { seekTo(video, target); playSafe(video); }
    }
    updatePreview();
  });

  video.addEventListener("error", async () => {
    const w = $("codec-warn");
    if (!video.getAttribute("src")) return;
    const gen = sourceGeneration;
    w.hidden = false;
    const status = await probeMediaStatus(video.currentSrc || video.src);
    if (gen !== sourceGeneration) return;
    if (status === 404) {
      w.textContent = "The source video file was moved or deleted on disk. Use “Open local video” above to attach it again.";
      $("local-preview-controls").hidden = false;
    } else if (status === 403) {
      w.textContent = "This path is outside allowed local media roots. Open it directly with “Open local video”.";
      $("local-preview-controls").hidden = false;
    } else {
      w.textContent = "Your browser cannot decode this video codec (e.g. HEVC/MKV). Download the color-styled .ass file to watch in VLC or mpv.";
    }
  });

  /* ---------- UI Button Bindings ---------- */
  $("btn-prev-cue").addEventListener("click", () => step(-1));
  $("btn-next-cue").addEventListener("click", () => step(1));

  $("btn-repeat-cue").addEventListener("click", () => {
    if (!canUseCues()) return;
    state.repeat = !state.repeat;
    state.repeatAnchor = null;
    $("btn-repeat-cue").setAttribute("aria-pressed", String(state.repeat));
    $("btn-repeat-cue").textContent = `Repeat line: ${state.repeat ? "on" : "off"}`;
  });

  $("btn-auto-pause").addEventListener("click", () => {
    state.autoPause = !state.autoPause;
    $("btn-auto-pause").setAttribute("aria-pressed", String(state.autoPause));
    $("btn-auto-pause").textContent = `Pause each line: ${state.autoPause ? "on" : "off"}`;
    pausedId = null;
    if (state.autoPause && !video.paused && pauseFrame === null) {
      pauseFrame = requestAnimationFrame(watchAutoPause);
    }
  });

  /* Playback speed */
  function syncSpeed() {
    const idx = SPEEDS.indexOf(state.playbackSpeed);
    $("speed-value").textContent = `${state.playbackSpeed.toFixed(state.playbackSpeed % 0.5 === 0 ? 1 : 2)}×`;
    $("speed-down").disabled = idx <= 0;
    $("speed-up").disabled = idx >= SPEEDS.length - 1;
    if (video) video.playbackRate = state.playbackSpeed;
  }
  function stepSpeed(delta) {
    const idx = Math.max(0, Math.min(SPEEDS.length - 1, SPEEDS.indexOf(state.playbackSpeed) + delta));
    state.playbackSpeed = SPEEDS[idx];
    writePref("glosSub.speed", state.playbackSpeed);
    syncSpeed();
  }
  $("speed-down").addEventListener("click", () => stepSpeed(-1));
  $("speed-up").addEventListener("click", () => stepSpeed(1));
  syncSpeed();

  /* Subtitle size */
  function syncSize() {
    const idx = SIZES.indexOf(state.subtitleSize);
    $("size-value").textContent = `${Math.round(state.subtitleSize * 100)}%`;
    $("size-down").disabled = idx <= 0;
    $("size-up").disabled = idx >= SIZES.length - 1;
  }
  function stepSize(delta) {
    const idx = Math.max(0, Math.min(SIZES.length - 1, SIZES.indexOf(state.subtitleSize) + delta));
    state.subtitleSize = SIZES[idx];
    writePref("glosSub.subtitleSize", state.subtitleSize);
    syncSize();
    queueFit();
  }
  $("size-down").addEventListener("click", () => stepSize(-1));
  $("size-up").addEventListener("click", () => stepSize(1));
  syncSize();

  /* Background box */
  function syncBox() {
    preview.classList.toggle("boxed", state.subtitleBox);
    $("toggle-box").setAttribute("aria-pressed", String(state.subtitleBox));
    $("toggle-box").textContent = `Text background: ${state.subtitleBox ? "on" : "off"}`;
  }
  $("toggle-box").addEventListener("click", () => {
    state.subtitleBox = !state.subtitleBox;
    writePref("glosSub.subtitleBox", state.subtitleBox ? "1" : "0");
    syncBox();
    queueFit();
  });
  syncBox();

  /* Sidebar toggle */
  function syncSidebar() {
    $("watch-grid").classList.toggle("sidebar-collapsed", !state.sidebarOpen);
    $("btn-toggle-transcript").setAttribute("aria-pressed", String(state.sidebarOpen));
    queueFit();
  }
  $("btn-toggle-transcript").addEventListener("click", () => {
    state.sidebarOpen = !state.sidebarOpen;
    writePref("glosSub.sidebar", state.sidebarOpen ? "1" : "0");
    syncSidebar();
  });
  syncSidebar();

  /* Study note toggle */
  $("btn-note-toggle").addEventListener("click", () => {
    showStudyNotes = !showStudyNotes;
    const idx = currentIndex();
    syncStudyNote(idx >= 0 ? state.cues[idx] : null);
  });

  /* Original / Translation / Reading / Layout / Speaker toggles */
  $("toggle-src").addEventListener("click", () => {
    state.showSrc = !state.showSrc;
    $("toggle-src").setAttribute("aria-pressed", String(state.showSrc));
    $("toggle-src").textContent = `Original: ${state.showSrc ? "on" : "off"}`;
    updatePreview();
  });

  $("toggle-tgt").addEventListener("click", () => {
    state.showTgt = !state.showTgt;
    $("toggle-tgt").setAttribute("aria-pressed", String(state.showTgt));
    $("toggle-tgt").textContent = `Translation: ${state.showTgt ? "on" : "off"}`;
    updatePreview();
  });

  $("reading-switch").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-reading]");
    if (!btn) return;
    state.readingMode = btn.dataset.reading;
    updatePreview();
    bus.editor?.refreshDownloads?.();
  });

  $("layout-switch").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-layout]");
    if (!btn) return;
    state.layoutMode = btn.dataset.layout;
    updatePreview();
    bus.editor?.refreshDownloads?.();
  });

  $("toggle-speakers").addEventListener("click", () => {
    state.speakerColors = !state.speakerColors;
    updatePreview();
    bus.editor?.refreshDownloads?.();
  });

  /* Fullscreen */
  const stage = $("player-stage");
  const fsBtn = $("btn-fullscreen");
  const enterFs = stage.requestFullscreen || stage.webkitRequestFullscreen;
  fsBtn.hidden = typeof enterFs !== "function";
  fsBtn.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement || document.webkitFullscreenElement) {
        const exitFs = document.exitFullscreen || document.webkitExitFullscreen;
        if (exitFs) await exitFs.call(document);
      } else if (enterFs) {
        await enterFs.call(stage);
      }
    } catch { /* denied */ }
  });
  const onFsChange = () => {
    const active = document.fullscreenElement === stage || document.webkitFullscreenElement === stage;
    fsBtn.textContent = active ? "Exit full screen" : "Full screen";
    fsBtn.setAttribute("aria-pressed", String(active));
    queueFit();
  };
  document.addEventListener("fullscreenchange", onFsChange);
  document.addEventListener("webkitfullscreenchange", onFsChange);

  /* Local video attach button */
  $("btn-local-preview").addEventListener("click", () => $("preview-local-file").click());
  $("preview-local-file").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) attachLocalBlob(file);
    ev.target.value = "";
  });

  /* Transcript sidebar interactions */
  $("transcript-search").addEventListener("input", renderTranscript);
  $("transcript-review-only").addEventListener("change", renderTranscript);
  $("transcript-list").addEventListener("click", (ev) => {
    const item = ev.target.closest("button.transcript-item");
    if (!item) return;
    seekAndPlay(Number(item.dataset.start));
  });

  /* Complete keyboard shortcuts — strictly safe inside editable controls */
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (bus.gloss?.isOpen?.()) { ev.preventDefault(); bus.gloss.close({ resume: true }); return; }
      bus.closeAllModals?.();
      return;
    }
    if (isEditableTarget(ev.target)) return;
    if (bus.hasOpenModal?.()) return;
    const watching = !$("view-create").hidden && !$("results-panel").hidden;
    if (!watching) return;

    const k = ev.key.toLowerCase();
    if (ev.altKey) {
      if (ev.key === "ArrowLeft") { ev.preventDefault(); step(-1); }
      else if (ev.key === "ArrowRight") { ev.preventDefault(); step(1); }
      else if (k === "r") { ev.preventDefault(); $("btn-repeat-cue").click(); }
      return;
    }
    if (ev.metaKey || ev.ctrlKey) return;

    if (ev.key === " " && ev.target !== video) {
      ev.preventDefault();
      if (video.paused) playSafe(video); else video.pause();
    } else if (k === "j" || ev.key === "ArrowLeft") {
      ev.preventDefault(); step(-1);
    } else if (k === "k" || ev.key === "ArrowRight") {
      ev.preventDefault(); step(1);
    } else if (k === "r") {
      ev.preventDefault(); $("btn-repeat-cue").click();
    } else if (k === "p") {
      ev.preventDefault(); $("btn-auto-pause").click();
    } else if (k === "t") {
      ev.preventDefault(); $("toggle-tgt").click();
    } else if (k === "o") {
      ev.preventDefault(); $("toggle-src").click();
    } else if (ev.key === "[") {
      ev.preventDefault(); stepSpeed(-1);
    } else if (ev.key === "]") {
      ev.preventDefault(); stepSpeed(1);
    } else if (k === "f") {
      ev.preventDefault(); fsBtn.click();
    }
  });

  function applyJobOptions(job) {
    if (!job) return;
    state.layoutMode = job.layout === "stacked" ? "stacked" : "aligned";
    state.readingMode = readingModeFor(job.romaji);
    painted = null;
    updatePreview();
    renderTranscript();
  }

  bus.player = {
    attach,
    attachLocalBlob,
    clear,
    updatePreview,
    renderTranscript,
    step,
    seekAndPlay,
    applyJobOptions,
    getVideo: () => video,
  };
}
