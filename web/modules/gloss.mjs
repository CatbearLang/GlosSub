/* gloss.mjs — Floating Contextual Word/Phrase Gloss Popover.
 * Anchored cleanly inside `.player-shell`, pauses video while studying,
 * caches results in backend SQLite, and supports 1-click Save to Vocabulary. */

import { requestGloss, saveVocab, withAdvice } from "./api.mjs";

export function bindGloss(bus) {
  const { state } = bus;
  const $ = (id) => document.getElementById(id);

  const popover = $("gloss-popover");
  const shell = $("player-shell");
  const video = $("preview");

  let requestSeq = 0;
  let activeContext = null;
  let activeExplanation = null;
  let selectedEl = null;
  let wasPlayingBeforeOpen = false;

  function clearSelection() {
    if (selectedEl) {
      selectedEl.classList.remove("is-selected");
      selectedEl = null;
    }
  }

  function positionPopover(anchorEl) {
    if (!popover || !shell || !anchorEl) return;
    const shellRect = shell.getBoundingClientRect();
    const anchorRect = anchorEl.getBoundingClientRect();
    const popWidth = popover.offsetWidth;
    const popHeight = popover.offsetHeight;
    const centerX = (anchorRect.left + anchorRect.right) / 2 - shellRect.left;
    const left = Math.max(12, Math.min(shellRect.width - popWidth - 12, centerX - popWidth / 2));
    const above = anchorRect.top - shellRect.top - popHeight - 10;
    const below = anchorRect.bottom - shellRect.top + 10;
    // Full explanations can be taller than the space above a subtitle.
    const maxTop = shellRect.height - popHeight - 12;
    const top = above >= 12 ? above : below <= maxTop ? below : 12;
    popover.style.left = `${Math.round(left)}px`;
    popover.style.top = `${Math.round(top)}px`;
  }

  new ResizeObserver(() => {
    if (!popover.hidden && selectedEl) positionPopover(selectedEl);
  }).observe(shell);

  function close({ resume = true } = {}) {
    if (!popover || popover.hidden) return;
    requestSeq += 1;
    popover.hidden = true;
    clearSelection();
    activeContext = null;
    activeExplanation = null;
    if (resume && wasPlayingBeforeOpen && video && video.paused) {
      video.play().catch(() => {});
    }
    wasPlayingBeforeOpen = false;
  }

  function renderExplanation(gloss) {
    $("gloss-loading").hidden = true;
    $("gloss-error").hidden = true;
    $("gloss-body").hidden = false;

    $("gloss-surface").textContent = gloss.surface || activeContext?.surface || "";
    $("gloss-reading").textContent = gloss.reading || "";
    $("gloss-reading").hidden = !gloss.reading;

    const posEl = $("gloss-pos");
    posEl.textContent = gloss.pos || "";
    posEl.hidden = !gloss.pos;

    const regEl = $("gloss-register");
    regEl.textContent = gloss.register || "";
    regEl.hidden = !gloss.register;

    $("gloss-cached").hidden = !gloss.cached;
    $("gloss-meaning").textContent = gloss.contextual_meaning || "";

    const litEl = $("gloss-literal");
    litEl.textContent = gloss.literal_meaning ? `Literal: ${gloss.literal_meaning}` : "";
    litEl.hidden = !gloss.literal_meaning;

    const lemmaEl = $("gloss-lemma");
    const showLemma = gloss.lemma && gloss.lemma !== gloss.surface;
    lemmaEl.textContent = showLemma ? `Dictionary form: ${gloss.lemma}` : "";
    lemmaEl.hidden = !showLemma;

    const gramEl = $("gloss-grammar");
    gramEl.textContent = gloss.grammar_note || "";
    gramEl.hidden = !gloss.grammar_note;

    const exWrap = $("gloss-example");
    if (gloss.example_src) {
      exWrap.hidden = false;
      $("gloss-ex-src").textContent = gloss.example_src;
      $("gloss-ex-tgt").textContent = gloss.example_tgt || "";
    } else {
      exWrap.hidden = true;
    }

    const saveBtn = $("btn-gloss-save");
    saveBtn.disabled = false;
    saveBtn.textContent = "★ Save to Vocabulary";
  }

  async function open({ anchorEl, cue, surface, tokenIndices = [] }) {
    const cleanSurface = String(surface || "").trim();
    if (!cleanSurface || !state.jobId || !cue) return;

    // Clicking the same token again toggles it closed.
    if (!popover.hidden && selectedEl === anchorEl) {
      close();
      return;
    }

    const seq = ++requestSeq;
    if (popover.hidden && video) {
      wasPlayingBeforeOpen = !video.paused;
      if (!video.paused) video.pause();
    }
    clearSelection();
    selectedEl = anchorEl;
    selectedEl.classList.add("is-selected");

    activeContext = {
      jobId: state.jobId,
      cue,
      surface: cleanSurface,
      tokenIndices,
    };
    activeExplanation = null;

    $("gloss-surface").textContent = cleanSurface;
    $("gloss-reading").textContent = "";
    $("gloss-reading").hidden = true;
    $("gloss-pos").hidden = true;
    $("gloss-register").hidden = true;
    $("gloss-cached").hidden = true;
    $("gloss-error").hidden = true;
    $("gloss-body").hidden = true;
    $("gloss-loading").hidden = false;

    popover.hidden = false;
    popover.scrollTop = 0;
    positionPopover(anchorEl);

    try {
      const res = await requestGloss(state.jobId, {
        cue_id: cue.id,
        surface: cleanSurface,
        token_indices: tokenIndices,
      });
      if (seq !== requestSeq) return;
      const gloss = res?.gloss ? { ...res.gloss, cached: Boolean(res.cached ?? res.gloss.cached) } : res;
      activeExplanation = gloss;
      renderExplanation(gloss);
      positionPopover(anchorEl);
    } catch (err) {
      if (seq !== requestSeq) return;
      $("gloss-loading").hidden = true;
      $("gloss-body").hidden = true;
      const errEl = $("gloss-error");
      errEl.hidden = false;
      errEl.textContent = `Could not fetch gloss: ${withAdvice(err)}`;
      positionPopover(anchorEl);
    }
  }

  async function saveCurrent() {
    if (!activeContext || !activeExplanation) return;
    const btn = $("btn-gloss-save");
    const seq = requestSeq;
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      const { cue, jobId } = activeContext;
      const g = activeExplanation;
      await saveVocab({
        job_id: jobId,
        cue_id: cue.id,
        source_lang: state.cueLangs?.source || "auto",
        target_lang: state.cueLangs?.target || "en",
        context_src: cue.text || "",
        context_tgt: cue.translation || "",
        source_title: state.activeJob?.title || state.activeJob?.media_name || "",
        timestamp_sec: cue.start,
        gloss: g,
      });
      if (seq === requestSeq) btn.textContent = "✓ Saved to Vocabulary";
      bus.notify?.(`Saved “${g.surface}” to your vocabulary deck.`);
      await bus.vocab?.refresh?.();
    } catch (err) {
      if (seq === requestSeq) {
        btn.disabled = false;
        btn.textContent = "★ Save to Vocabulary";
      }
      bus.notify?.(`Could not save vocabulary: ${withAdvice(err)}`, "err");
    }
  }

  $("btn-gloss-close")?.addEventListener("click", () => close({ resume: true }));
  $("btn-gloss-save")?.addEventListener("click", saveCurrent);

  // Close when clicking outside popover and outside gloss tokens.
  document.addEventListener("pointerdown", (ev) => {
    if (popover.hidden) return;
    if (popover.contains(ev.target)) return;
    if (ev.target.closest?.(".gloss-token")) return;
    close({ resume: false });
  });

  bus.gloss = {
    open,
    close,
    isOpen: () => !popover.hidden,
  };
}
