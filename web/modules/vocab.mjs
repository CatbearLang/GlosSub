/* vocab.mjs — Saved Vocabulary Deck with FTS5 search, language filter,
 * interactive Flashcard study mode, scene jump, and 1-click Anki (.tsv) export. */

import { listVocab, deleteVocab, vocabExportUrl, withAdvice } from "./api.mjs";
import { languageName, fmtClock } from "./cues.mjs";
import { isEditableTarget } from "./player.mjs";

export function bindVocab(bus) {
  const $ = (id) => document.getElementById(id);

  let entries = [];
  let studyMode = false;
  let cardIdx = 0;
  let flipped = false;
  let searchTimer = null;

  function updateBadge(total) {
    const badge = $("vocab-count-badge");
    badge.textContent = String(total);
    badge.hidden = total <= 0;
  }

  function renderFlashcard() {
    if (!entries.length) {
      studyMode = false;
      syncStudyMode();
      return;
    }
    cardIdx = ((cardIdx % entries.length) + entries.length) % entries.length;
    const item = entries[cardIdx];
    $("flashcard-counter").textContent = `${cardIdx + 1} / ${entries.length}`;
    $("fc-lang").textContent = `${languageName(item.source_lang)} → ${languageName(item.target_lang)}`;
    $("fc-term").textContent = item.surface || item.lemma;
    $("fc-term").lang = item.source_lang || "";
    $("fc-reading").textContent = item.reading || "";
    $("fc-reading").hidden = !item.reading;
    $("fc-ctx-src").textContent = item.context_src || "";
    $("fc-ctx-src").lang = item.source_lang || "";

    $("fc-back").hidden = !flipped;
    $("fc-meaning").textContent = item.contextual_meaning || "";
    $("fc-literal").textContent = item.literal_meaning ? `Literal: ${item.literal_meaning}` : "";
    $("fc-literal").hidden = !item.literal_meaning;
    $("fc-ctx-tgt").textContent = item.context_tgt || "";
    $("fc-note").textContent = item.grammar_note || "";
    $("fc-note").hidden = !item.grammar_note;

    const jumpBtn = $("btn-fc-jump");
    jumpBtn.hidden = !item.job_id;
  }

  function syncStudyMode() {
    $("flashcard-stage").hidden = !studyMode || !entries.length;
    $("vocab-list-card").hidden = studyMode && entries.length > 0;
    $("btn-vocab-study").hidden = !entries.length;
    $("btn-vocab-study").setAttribute("aria-pressed", String(studyMode));
    $("btn-vocab-study").textContent = studyMode ? "Exit flashcards" : "Flashcard mode";
    if (studyMode) renderFlashcard();
  }

  function jumpToScene(item) {
    if (!item.job_id) return;
    const known = bus.library?.findById?.(item.job_id);
    if (known) {
      bus.library.openJob(known, { seekToSec: item.timestamp_sec });
    } else {
      bus.showView("create");
      void bus.create?.openCompletedJob?.(item.job_id, null, { seekToSec: item.timestamp_sec });
    }
  }

  function buildVocabCard(item) {
    const li = document.createElement("li");
    li.className = "vocab-card";

    const head = document.createElement("div");
    head.className = "vocab-card-head";
    const termWrap = document.createElement("div");
    const term = document.createElement("strong");
    term.className = "vocab-term";
    term.lang = item.source_lang || "";
    term.textContent = item.surface || item.lemma;
    termWrap.appendChild(term);
    if (item.reading) {
      const rd = document.createElement("div");
      rd.className = "vocab-reading";
      rd.textContent = item.reading;
      termWrap.appendChild(rd);
    }

    const langTag = document.createElement("span");
    langTag.className = "pill-badge";
    langTag.textContent = `${item.source_lang || "?"}→${item.target_lang || "?"}`;
    head.append(termWrap, langTag);

    const meaning = document.createElement("p");
    meaning.className = "vocab-meaning";
    meaning.textContent = item.contextual_meaning;
    li.append(head, meaning);

    if (item.context_src) {
      const ctx = document.createElement("p");
      ctx.className = "vocab-context";
      ctx.lang = item.source_lang || "";
      ctx.textContent = item.context_src;
      if (item.context_tgt) {
        const tgt = document.createElement("span");
        tgt.lang = item.target_lang || "";
        tgt.textContent = item.context_tgt;
        ctx.appendChild(tgt);
      }
      li.appendChild(ctx);
    }

    if (item.grammar_note || item.literal_meaning) {
      const note = document.createElement("p");
      note.className = "vocab-notes";
      note.textContent = [item.literal_meaning ? `Literal: ${item.literal_meaning}` : "", item.grammar_note]
        .filter(Boolean).join(" · ");
      li.appendChild(note);
    }

    const foot = document.createElement("div");
    foot.className = "vocab-card-foot";
    const srcInfo = document.createElement("span");
    srcInfo.textContent = [
      item.source_title,
      item.timestamp_sec !== null ? fmtClock(item.timestamp_sec) : "",
    ].filter(Boolean).join(" · ");

    const btns = document.createElement("div");
    btns.className = "provider-actions";

    if (item.job_id) {
      const jump = document.createElement("button");
      jump.type = "button";
      jump.className = "ghost compact";
      jump.textContent = "▷ Scene";
      jump.addEventListener("click", () => jumpToScene(item));
      btns.appendChild(jump);
    }

    const del = document.createElement("button");
    del.type = "button";
    del.className = "ghost compact danger-ghost";
    del.textContent = "Remove";
    del.addEventListener("click", async () => {
      if (!del.dataset.armed) {
        del.dataset.armed = "1";
        del.textContent = "Confirm?";
        setTimeout(() => { delete del.dataset.armed; del.textContent = "Remove"; }, 3500);
        return;
      }
      del.disabled = true;
      try {
        await deleteVocab(item.id);
        bus.notify?.(`Removed “${item.surface}”.`);
        await refresh();
      } catch (err) {
        bus.notify?.(`Could not delete: ${withAdvice(err)}`, "err");
        del.disabled = false;
      }
    });
    btns.appendChild(del);
    foot.append(srcInfo, btns);
    li.appendChild(foot);
    return li;
  }

  function renderList() {
    const ul = $("vocab-list");
    ul.textContent = "";
    const lang = $("vocab-lang-filter").value;
    $("btn-vocab-export").href = vocabExportUrl(lang);

    if (!entries.length) {
      $("vocab-state").textContent = "";
      const empty = document.createElement("li");
      empty.className = "empty";
      empty.textContent = $("vocab-search").value.trim() || lang
        ? "No vocabulary cards match your search."
        : "No saved vocabulary yet. Click any word in the video player to view its gloss and save it here.";
      ul.appendChild(empty);
      syncStudyMode();
      return;
    }

    $("vocab-state").textContent = `${entries.length} saved ${entries.length === 1 ? "expression" : "expressions"}`;
    for (const item of entries) ul.appendChild(buildVocabCard(item));
    syncStudyMode();
  }

  async function refresh() {
    const q = $("vocab-search").value.trim();
    const lang = $("vocab-lang-filter").value;
    try {
      const res = await listVocab({ q, lang });
      entries = res.entries;
      if (!q && !lang) updateBadge(res.total);
      renderList();
    } catch (err) {
      $("vocab-state").textContent = `Could not load vocabulary: ${withAdvice(err)}`;
    }
  }

  /* ---------- Event Wiring ---------- */
  $("vocab-search").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(refresh, 180);
  });
  $("vocab-lang-filter").addEventListener("change", refresh);

  $("btn-vocab-study").addEventListener("click", () => {
    studyMode = !studyMode;
    flipped = false;
    syncStudyMode();
  });
  $("btn-flashcard-exit").addEventListener("click", () => {
    studyMode = false;
    syncStudyMode();
  });

  const flipCard = () => { flipped = !flipped; renderFlashcard(); };
  $("flashcard").addEventListener("click", flipCard);
  $("btn-fc-flip").addEventListener("click", flipCard);
  $("btn-fc-prev").addEventListener("click", () => { cardIdx -= 1; flipped = false; renderFlashcard(); });
  $("btn-fc-next").addEventListener("click", () => { cardIdx += 1; flipped = false; renderFlashcard(); });
  $("btn-fc-jump").addEventListener("click", () => {
    if (entries[cardIdx]) jumpToScene(entries[cardIdx]);
  });

  document.addEventListener("keydown", (ev) => {
    if (!studyMode || $("view-vocab").hidden || isEditableTarget(ev.target)) return;
    if (ev.key === " ") { ev.preventDefault(); flipCard(); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); cardIdx += 1; flipped = false; renderFlashcard(); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); cardIdx -= 1; flipped = false; renderFlashcard(); }
  });

  bus.vocab = { refresh };
}
