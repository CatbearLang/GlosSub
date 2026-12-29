/* app.js — GlosSub v2 embedded frontend composition root.
 * Zero-build native ES modules, 100% local, strict CSP. */

import { bindSetup } from "./modules/setup.mjs";
import { bindGloss } from "./modules/gloss.mjs";
import { bindPlayer } from "./modules/player.mjs";
import { bindEditor } from "./modules/editor.mjs";
import { bindCreate } from "./modules/create.mjs";
import { bindLibrary } from "./modules/library.mjs";
import { bindVocab } from "./modules/vocab.mjs";

const $ = (id) => document.getElementById(id);

const state = {
  chosenPath: null,
  chosenName: "",
  chosenKind: null,
  chosenLocalFile: null,
  jobId: null,
  activeJob: null,
  showBible: null,
  jobs: [],
  cues: [],
  cueFlags: new Map(),
  cueLangs: { source: "auto", target: "en" },
  revision: 0,
  draft: null,
  saveBusy: false,
  workflowBusy: false,
  pendingDiscardAction: null,
  repeat: false,
  repeatAnchor: null,
  autoPause: false,
  showSrc: true,
  showTgt: true,
  readingMode: "both",
  layoutMode: "aligned",
  speakerColors: false,
  subtitleSize: 1,
  subtitleBox: false,
  playbackSpeed: 1,
  sidebarOpen: true,
  palette: null,
  doctor: null,
  config: null,
};

let toastTimer = null;

const bus = {
  state,
  setup: null,
  gloss: null,
  player: null,
  editor: null,
  create: null,
  library: null,
  vocab: null,

  notify(message, kind = "ok") {
    const el = $("toast");
    if (!el || !message) return;
    el.textContent = message;
    el.dataset.kind = kind;
    el.setAttribute("role", kind === "err" ? "alert" : "status");
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, kind === "err" ? 7500 : 4200);
  },

  setOffline(offline) {
    $("offline-banner").hidden = !offline;
  },

  showView(which) {
    if (which !== "create" && state.workflowBusy) {
      bus.notify("Wait for the active job to finish or cancel it before leaving.", "err");
      return;
    }
    if (which !== "create") {
      bus.gloss?.close?.({ resume: false });
      bus.player?.getVideo()?.pause();
    }
    $("view-create").hidden = which !== "create";
    $("view-library").hidden = which !== "library";
    $("view-vocab").hidden = which !== "vocab";
    bus.syncNav();
    if (which === "library") void bus.library?.refresh?.();
    if (which === "vocab") void bus.vocab?.refresh?.();
  },

  syncNav() {
    const inLibrary = !$("view-library").hidden;
    const inVocab = !$("view-vocab").hidden;
    const watching = !inLibrary && !inVocab && bus.create?.phase?.() === "ready";
    const active = inLibrary ? "nav-library"
      : inVocab ? "nav-vocab"
      : watching ? "nav-watch"
      : "nav-create";

    for (const id of ["nav-create", "nav-watch", "nav-library", "nav-vocab"]) {
      const tab = $(id);
      if (!tab) continue;
      tab.classList.toggle("is-active", id === active);
      if (id === active) tab.setAttribute("aria-current", "page");
      else tab.removeAttribute("aria-current");
    }
  },

  openModal(id) {
    const el = $(id);
    if (!el) return;
    el.hidden = false;
    el.querySelector("button, input, select")?.focus?.();
  },

  closeModal(id) {
    const el = $(id);
    if (el) el.hidden = true;
  },

  closeAllModals() {
    for (const el of document.querySelectorAll(".modal-backdrop")) el.hidden = true;
  },

  hasOpenModal() {
    return [...document.querySelectorAll(".modal-backdrop")].some((el) => !el.hidden);
  },
};

/* ---------- Theme Persistence (Light Parity + Midnight-Indigo Dark) ---------- */
function applyTheme(theme) {
  const value = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = value;
  $("theme-icon").textContent = value === "dark" ? "☀" : "☾";
  $("btn-theme-toggle").setAttribute("aria-label", value === "dark" ? "Switch to light theme" : "Switch to dark theme");
  const meta = $("meta-theme-color");
  if (meta) meta.content = value === "dark" ? "#0f0f17" : "#f6f5fb";
  try { localStorage.setItem("glosSub.theme", value); } catch { /* ignore */ }
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("glosSub.theme"); } catch { /* ignore */ }
  if (saved === "dark" || saved === "light") {
    applyTheme(saved);
  } else {
    const prefersDark = window.matchMedia?.("(prefers-color-scheme: dark)")?.matches;
    applyTheme(prefersDark ? "dark" : "light");
  }
  $("btn-theme-toggle").addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
}

/* ---------- Show Bible Modal Renderer ---------- */
function renderShowBibleModal() {
  const bible = state.showBible;
  const body = $("bible-body");
  body.textContent = "";
  if (!bible) {
    const p = document.createElement("p");
    p.className = "state";
    p.textContent = "No Show Bible was generated for this clip.";
    body.appendChild(p);
    return;
  }

  const addSection = (title, items) => {
    if (!items.length) return;
    const sec = document.createElement("div");
    sec.className = "bible-section";
    const h = document.createElement("h3");
    h.textContent = title;
    const ul = document.createElement("ul");
    ul.className = "bible-list";
    for (const text of items) {
      const li = document.createElement("li");
      li.textContent = text;
      ul.appendChild(li);
    }
    sec.append(h, ul);
    body.appendChild(sec);
  };

  if (bible.genre_tone || bible.tone) {
    addSection("Tone & Style", [bible.genre_tone || bible.tone, bible.style_notes].filter(Boolean));
  }
  if (Array.isArray(bible.characters) && bible.characters.length) {
    addSection("Characters & Registers", bible.characters.map((c) => {
      const name = c.name_src ? `${c.name_src} → ${c.name_tgt}` : `${c.name}${c.target_name ? ` → ${c.target_name}` : ""}`;
      const reg = c.register || c.speech_style || c.role || "";
      return reg ? `${name} — ${reg}` : name;
    }));
  }
  if (Array.isArray(bible.glossary) && bible.glossary.length) {
    addSection("Glossary", bible.glossary.map((g) => {
      const pair = `${g.src || g.source} → ${g.tgt || g.target}`;
      const note = g.note || g.context || "";
      return note ? `${pair} (${note})` : pair;
    }));
  }
  if (Array.isArray(bible.translation_notes) && bible.translation_notes.length) {
    addSection("Localization Notes", bible.translation_notes);
  }
}

/* ---------- Modal Close & Navigation Wiring ---------- */
function bindGlobalControls() {
  for (const btn of document.querySelectorAll("[data-close-modal]")) {
    btn.addEventListener("click", () => bus.closeModal(btn.dataset.closeModal));
  }
  for (const backdrop of document.querySelectorAll(".modal-backdrop")) {
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) backdrop.hidden = true;
    });
  }

  $("brand-home").addEventListener("click", (ev) => {
    ev.preventDefault();
    bus.showView("create");
  });

  $("nav-create").addEventListener("click", () => {
    if (bus.create.phase() === "ready" && !$("view-create").hidden) {
      bus.create.resetToCreate();
    } else {
      bus.showView("create");
    }
  });
  $("nav-library").addEventListener("click", () => bus.showView("library"));
  $("nav-vocab").addEventListener("click", () => bus.showView("vocab"));

  $("btn-view-bible").addEventListener("click", () => {
    renderShowBibleModal();
    bus.openModal("modal-bible");
  });
}

/* ---------- Boot ---------- */
async function boot() {
  initTheme();
  bindGlobalControls();
  bindSetup(bus);
  bindGloss(bus);
  bindPlayer(bus);
  bindEditor(bus);
  bindCreate(bus);
  bindLibrary(bus);
  bindVocab(bus);

  await Promise.all([
    bus.setup.refresh(),
    bus.library.refresh(),
    bus.vocab.refresh(),
  ]);

  if (location.hash === "#library") bus.showView("library");
  else if (location.hash === "#vocab") bus.showView("vocab");
}

void boot();
