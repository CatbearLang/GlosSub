/* cues.mjs — Pure bilingual cue math, color palettes, interlinear pairs,
 * romanization span color inheritance, and validation. Zero DOM / zero network. */

export const DEFAULT_PREVIEW_PALETTE = [
  "#FFAA55", // 0 Orange
  "#60D060", // 1 Green
  "#FF80E0", // 2 Pink
  "#FFC850", // 3 Amber
  "#6090FF", // 4 Blue
  "#E0E080", // 5 Yellow-Green
  "#FFA0A0", // 6 Salmon
  "#80FFC0", // 7 Mint
];

/* Exact 1:1 mirror of Rust SPEAKER_PALETTES & legacy glossub/utils/speaker_colors.py */
export const SPEAKER_PALETTES = [
  { base: "#FFC94D", pale: "#FFF0CD", shades: ["#FFC133", "#FFFB7A", "#FF730A", "#E0FF52", "#FF8766", "#FFD000", "#FFCB85", "#F2FF1F"] },
  { base: "#5CC8FF", pale: "#D1F0FF", shades: ["#33BAFF", "#7AAEFF", "#0AEEFF", "#7A93FF", "#66FFE9", "#33A2FF", "#85E4FF", "#709BFF"] },
  { base: "#FF7AB8", pale: "#FFDAEB", shades: ["#FF66AD", "#FF7A94", "#FF5CD4", "#FF6866", "#FF66F7", "#FF669B", "#FF85CC", "#FF6676"] },
  { base: "#6EE08A", pale: "#D6F6DE", shades: ["#57DB77", "#92E8BE", "#39D435", "#70E0C2", "#98E481", "#2DD269", "#9AE9A4", "#46D79E"] },
  { base: "#B596FF", pale: "#EAE2FF", shades: ["#A985FF", "#C57AFF", "#928FFF", "#DD66FF", "#7A93FF", "#B785FF", "#A28FFF", "#D17AFF"] },
  { base: "#FF8F57", pale: "#FFE0D0", shades: ["#FF7733", "#FFCA7A", "#FF7066", "#FFDF52", "#FF667C", "#FF7400", "#FF9F85", "#FFBA1F"] },
];

export const LANGUAGE_LABELS = {
  auto: "Auto-detect",
  ja: "Japanese",
  ko: "Korean",
  zh: "Chinese",
  es: "Spanish",
  en: "English",
  fr: "French",
  de: "German",
  pt: "Portuguese",
  it: "Italian",
  ru: "Russian",
};

export function languageName(code) {
  // Container metadata commonly uses ISO 639-2 instead of two-letter UI codes.
  const iso3 = { jpn: "ja", kor: "ko", zho: "zh", chi: "zh", spa: "es", eng: "en", fra: "fr", fre: "fr", deu: "de", ger: "de", por: "pt", ita: "it", rus: "ru" };
  const key = String(code || "").toLowerCase().split(/[-_]/)[0];
  return LANGUAGE_LABELS[iso3[key] || key] || String(code || "?");
}

export function activeCueIndex(cues, seconds) {
  const t = Number(seconds);
  if (!Array.isArray(cues) || !Number.isFinite(t)) return -1;
  let best = -1;
  for (let i = 0; i < cues.length; i++) {
    const c = cues[i];
    const s = Number(c.start);
    const e = Number(c.end);
    if (!Number.isFinite(s) || !Number.isFinite(e)) continue;
    if (t >= s && t < e) {
      if (best === -1 || s > Number(cues[best].start)) best = i;
    }
  }
  return best;
}

export function filterCues(cues, query, warningsOnly) {
  if (!Array.isArray(cues)) return [];
  const q = String(query || "").trim().toLowerCase();
  return cues.filter((c) => {
    if (warningsOnly && !((c.flags || []).includes("low_confidence"))) return false;
    if (!q) return true;
    const hay = `${c.text || ""}\n${c.reading || ""}\n${c.translation || ""}`.toLowerCase();
    return hay.includes(q);
  });
}

export function fmtTime(s) {
  const v = Number(s);
  if (!Number.isFinite(v) || v < 0) return "0:00:00.00";
  const h = Math.floor(v / 3600);
  const m = Math.floor((v % 3600) / 60);
  const sec = v % 60;
  return `${h}:${String(m).padStart(2, "0")}:${sec.toFixed(2).padStart(5, "0")}`;
}

export function fmtClock(s) {
  const v = Number(s);
  if (!Number.isFinite(v) || v < 0) return "0:00";
  const total = Math.floor(v);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const sec = total % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`
    : `${m}:${String(sec).padStart(2, "0")}`;
}

export function cueLabel(cue) {
  return `Line ${cue.id + 1} · ${fmtTime(cue.start)} → ${fmtTime(cue.end)}`;
}

export function speakerPalette(cue, enabled) {
  const speaker = cue?.speaker;
  if (!enabled || !Number.isInteger(speaker) || speaker < 0) return null;
  return SPEAKER_PALETTES[speaker % SPEAKER_PALETTES.length];
}

export function hasSpeakers(cues) {
  return Array.isArray(cues) && cues.some((cue) => Number.isInteger(cue?.speaker));
}

export function hasReadings(cues) {
  return Array.isArray(cues) && cues.some((cue) => typeof cue?.reading === "string" && cue.reading.trim().length > 0);
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/* Whitespace-flexible, case-insensitive substring locate from startAt, else 0. */
export function findPreviewFragment(haystack, needle, startAt = 0) {
  if (typeof haystack !== "string" || typeof needle !== "string") return null;
  if (!needle.trim()) return null;
  const tokens = needle.split(/\s+/).filter(Boolean).map(escapeRegExp);
  if (!tokens.length) return null;
  const re = new RegExp(tokens.join("\\s+"), "i");
  const pos = Math.max(0, Number(startAt) || 0);
  let m = re.exec(haystack.slice(pos));
  if (m) return [pos + m.index, pos + m.index + m[0].length];
  m = re.exec(haystack);
  return m ? [m.index, m.index + m[0].length] : null;
}

/* Allocates distinct occurrences for repeated phrases; skips overlaps. */
export function findUnclaimedPreviewSpan(text, fragment, claimed) {
  let cursor = 0;
  while (cursor <= text.length) {
    const span = findPreviewFragment(text, fragment, cursor);
    if (!span || span[0] < cursor) return null;
    if (!claimed.some(([s, e]) => span[0] < e && s < span[1])) return span;
    cursor = span[1];
  }
  return null;
}

export function includePreviewPunctuation(text, spans) {
  const result = spans.map(([s, e]) => [s, e]);
  const order = spans.map((_, i) => i).sort((a, b) => spans[a][0] - spans[b][0]);
  const punctuationOnly = (s) => !!s.trim() && /^[\p{P}\s]+$/u.test(s);
  order.forEach((index, pos) => {
    let [s, e] = result[index];
    if (pos === 0 && punctuationOnly(text.slice(0, s))) s = 0;
    const next = pos + 1 < order.length ? spans[order[pos + 1]][0] : text.length;
    const gap = text.slice(e, next);
    if (punctuationOnly(gap)) e += gap.trimEnd().length;
    result[index] = [s, e];
  });
  return result;
}

export function previewTokens(cue) {
  if (Array.isArray(cue?.words) && cue.words.length) return cue.words.map((w) => String(w?.text || ""));
  if (Array.isArray(cue?.lexical_tokens) && cue.lexical_tokens.length) return cue.lexical_tokens.map((t) => String(t || ""));
  return [];
}

function sourceWordSpans(cue) {
  const words = previewTokens(cue);
  const text = String(cue?.text || "");
  const spans = [];
  let cursor = 0;
  for (const word of words) {
    const span = findPreviewFragment(text, word, cursor);
    if (!span || span[0] < cursor) return [];
    spans.push(span);
    cursor = span[1];
  }
  return includePreviewPunctuation(text, spans);
}

function previewAlignment(cue, palette) {
  const pal = Array.isArray(palette) && palette.length ? palette : DEFAULT_PREVIEW_PALETTE;
  const wraps = (i) => pal[((Number(i) % pal.length) + pal.length) % pal.length] ?? null;
  const words = previewTokens(cue);
  const translation = String(cue?.translation || "");
  const groups = Array.isArray(cue?.groups) ? cue.groups : [];
  const wordSpans = sourceWordSpans(cue);
  const claimed = new Set();
  const spans = [];

  if (words.length && wordSpans.length === words.length && translation) {
    for (const g of groups) {
      const raw = Array.isArray(g.src_word_idx) ? g.src_word_idx : [];
      const idx = [...new Set(
        raw.filter((i) => typeof i === "number" && Number.isInteger(i) && i >= 0 && i < words.length),
      )].sort((a, b) => a - b);
      if (!idx.length || idx.some((i) => claimed.has(i))) continue;
      if (typeof g.color !== "number" || !Number.isFinite(g.color)) continue;
      const frag = typeof g.tgt_text === "string" ? g.tgt_text : "";
      if (!frag.trim()) continue;
      const span = findUnclaimedPreviewSpan(translation, frag, spans.map((item) => item.span));
      if (!span) continue;
      const css = wraps(g.color);
      if (!css) continue;
      idx.forEach((i) => claimed.add(i));
      spans.push({ idx, span, color: css });
    }
  }
  spans.sort((a, b) => a.span[0] - b.span[0]);
  const expanded = includePreviewPunctuation(translation, spans.map((g) => g.span));
  spans.forEach((g, i) => { g.span = expanded[i]; });
  return { spans, wordSpans, claimed };
}

/* Builds glossable segments for stacked mode. Adjacent source words belonging
 * to the same color group merge into one clickable gloss unit so learners can
 * click a full phrasal verb or compound expression naturally. */
export function previewSegments(cue, palette) {
  if (!cue) return { src: [], tgt: [], grouped: false };
  const text = String(cue.text || "");
  const translation = String(cue.translation || "");
  const { spans, wordSpans } = previewAlignment(cue, palette);

  const indexToGroup = new Map();
  spans.forEach((group, gIdx) => {
    group.idx.forEach((i) => indexToGroup.set(i, { color: group.color, idx: group.idx, gIdx }));
  });

  const src = [];
  if (wordSpans.length) {
    let pos = 0;
    for (let i = 0; i < wordSpans.length; i++) {
      const [s, e] = wordSpans[i];
      if (s > pos) src.push({ text: text.slice(pos, s), color: null, tokenIndices: [], surface: "" });
      const info = indexToGroup.get(i);
      const last = src[src.length - 1];
      if (info && last && last.gIdx === info.gIdx && last.gIdx !== undefined) {
        // Merge contiguous tokens in the same color group (keep gap text inside).
        last.text += text.slice(pos, e);
        last.surface = last.text.trim();
      } else {
        const piece = text.slice(s, e);
        src.push({
          text: piece,
          color: info?.color || null,
          tokenIndices: info ? info.idx : [i],
          surface: piece.trim(),
          gIdx: info?.gIdx,
        });
      }
      pos = e;
    }
    if (pos < text.length) src.push({ text: text.slice(pos), color: null, tokenIndices: [], surface: "" });
  } else if (text) {
    // Fallback clickable tokenization when cue has neither words nor lexical_tokens.
    for (const m of text.matchAll(/(\S+|\s+)/g)) {
      const piece = m[0];
      src.push({ text: piece, color: null, tokenIndices: [], surface: piece.trim() });
    }
  }

  const tgt = [];
  if (spans.length) {
    let pos = 0;
    for (const group of spans) {
      const [s, e] = group.span;
      if (s > pos) tgt.push({ text: translation.slice(pos, s), color: null });
      tgt.push({ text: translation.slice(s, e), color: group.color });
      pos = e;
    }
    if (pos < translation.length) tgt.push({ text: translation.slice(pos), color: null });
  } else if (translation) {
    tgt.push({ text: translation, color: null });
  }

  return { src, tgt, grouped: spans.length > 0 };
}

/* Builds aligned word-by-word interlinear columns in translation order,
 * preserving exact source spacing, leftover tokens, and clickable gloss metadata. */
export function previewPairs(cue, palette, srcJoin = "", { reading = false } = {}) {
  if (!cue) return [];
  const text = String(cue.text || "");
  const translation = String(cue.translation || "");
  const { spans, wordSpans, claimed } = previewAlignment(cue, palette);
  const useReading = reading && typeof cue.reading === "string" && cue.reading.trim().length > 0;

  if (!spans.length) {
    return [{
      src: useReading ? cue.reading : text,
      surface: text.trim(),
      tgt: translation,
      color: null,
      tokenIndices: [],
    }];
  }
  if (useReading && !validReadingSpans(cue).length) {
    return [{
      src: cue.reading,
      surface: text.trim(),
      tgt: translation,
      color: null,
      tokenIndices: [],
    }];
  }

  const pairs = [];
  let pos = 0;
  for (const group of spans) {
    const [s, e] = group.span;
    if (translation.slice(pos, s).trim()) {
      pairs.push({ src: "", surface: "", tgt: translation.slice(pos, s).trim(), color: null, tokenIndices: [] });
    }
    const rawSource = group.idx.map((i, k) => {
      const [ws, we] = wordSpans[i];
      const prev = k > 0 ? group.idx[k - 1] : -2;
      const sep = k === 0 ? "" : prev + 1 === i ? text.slice(wordSpans[prev][1], ws) : srcJoin;
      return sep + text.slice(ws, we);
    }).join("");
    const displaySrc = useReading ? readingFor(cue, group.idx.map((i) => wordSpans[i])) || rawSource : rawSource;
    pairs.push({
      src: displaySrc,
      surface: rawSource.trim(),
      tgt: translation.slice(s, e),
      color: group.color,
      tokenIndices: group.idx,
    });
    pos = e;
  }
  if (translation.slice(pos).trim()) {
    pairs.push({ src: "", surface: "", tgt: translation.slice(pos).trim(), color: null, tokenIndices: [] });
  }

  if (useReading) {
    const claimedRanges = wordSpans.filter((_, i) => claimed.has(i));
    const rest = validReadingSpans(cue).filter(
      (sp) => !claimedRanges.some(([s, e]) => sp.utf16Start < e && s < sp.utf16End),
    );
    if (rest.length) {
      pairs.push({
        src: joinReading(rest),
        surface: rest.map((r) => r.surface || r.text).join("").trim(),
        tgt: "",
        color: null,
        tokenIndices: [],
      });
    }
    return pairs;
  }

  const sourceSpans = wordSpans.filter((_, i) => claimed.has(i));
  let cursor = 0;
  const leftover = [];
  for (const [s, e] of sourceSpans) {
    if (text.slice(cursor, s).trim()) leftover.push(text.slice(cursor, s).trim());
    cursor = e;
  }
  if (text.slice(cursor).trim()) leftover.push(text.slice(cursor).trim());
  if (leftover.length) {
    const joined = leftover.join(srcJoin);
    pairs.push({ src: joined, surface: joined.trim(), tgt: "", color: null, tokenIndices: [] });
  }
  return pairs;
}

/* Convert Unicode scalar char offsets (from Rust `char_start..char_end`) into
 * JS UTF-16 code unit indices so color inheritance never drifts on surrogate pairs. */
function scalarToUtf16Map(str) {
  const map = [];
  let u16 = 0;
  for (const ch of str) {
    map.push(u16);
    u16 += ch.length;
  }
  map.push(u16);
  return map;
}

function validReadingSpans(cue) {
  const text = String(cue?.text || "");
  const spans = Array.isArray(cue?.reading_spans) ? cue.reading_spans : [];
  if (!spans.length) return [];
  const u16Map = scalarToUtf16Map(text);
  const maxScalar = u16Map.length - 1;
  const normalized = [];
  for (const sp of spans) {
    if (!sp || typeof sp.text !== "string" || !sp.text) continue;
    const s = Number(sp.start);
    const e = Number(sp.end);
    if (!Number.isInteger(s) || !Number.isInteger(e) || s < 0 || e <= s || e > maxScalar) {
      return [];
    }
    normalized.push({
      ...sp,
      utf16Start: u16Map[s],
      utf16End: u16Map[e],
    });
  }
  return normalized;
}

function charColors(cue, palette) {
  const colors = [];
  for (const seg of previewSegments(cue, palette).src) {
    for (let i = 0; i < seg.text.length; i++) colors.push(seg.color || null);
  }
  return colors;
}

function joinReading(spans) {
  return spans.map((sp, i) => (i > 0 && spans[i - 1].space ? " " : "") + sp.text).join("");
}

export function readingSegments(cue, palette) {
  const reading = typeof cue?.reading === "string" ? cue.reading : "";
  if (!reading) return [];
  const spans = validReadingSpans(cue);
  if (!spans.length) return [{ text: reading, color: null, surface: String(cue.text || "").trim(), tokenIndices: [] }];
  const colors = charColors(cue, palette);
  const text = String(cue?.text || "");
  const segments = [];
  spans.forEach((sp, i) => {
    const color = colors.slice(sp.utf16Start, sp.utf16End).find(Boolean) || null;
    const uncertain = Boolean(sp.uncertain);
    const glue = i > 0 && spans[i - 1].space ? " " : "";
    const surf = sp.surface || text.slice(sp.utf16Start, sp.utf16End);
    const last = segments[segments.length - 1];
    if (last && last.color === color && color !== null && Boolean(last.uncertain) === uncertain) {
      last.text += glue + sp.text;
      last.surface += surf;
    } else {
      segments.push({
        text: glue + sp.text,
        color,
        uncertain,
        surface: surf.trim(),
        tokenIndices: Number.isInteger(sp.token_idx) ? [sp.token_idx] : [],
      });
    }
  });
  return segments;
}

export function readingFor(cue, ranges) {
  const spans = validReadingSpans(cue);
  const inside = (sp) => ranges.some(([s, e]) => sp.utf16Start < e && s < sp.utf16End);
  return joinReading(spans.filter(inside));
}

const MAX_END = 24 * 3600;

export function validateCueEdits(edits) {
  const problems = [];
  if (!Array.isArray(edits)) return ["Invalid cue list."];
  const starts = [];
  for (let pos = 0; pos < edits.length; pos++) {
    const c = edits[pos];
    const cid = c && typeof c.id === "number" ? c.id + 1 : pos + 1;
    const s = c ? Number(c.start) : NaN;
    const e = c ? Number(c.end) : NaN;
    if (!Number.isFinite(s) || !Number.isFinite(e)) {
      problems.push(`Line ${cid} needs valid start and end times.`);
      continue;
    }
    if (s < 0 || e > MAX_END) problems.push(`Line ${cid} has timestamps outside 0–24h.`);
    if (!(e > s)) problems.push(`Line ${cid} must end after its start time.`);
    if (!c.text || !String(c.text).trim()) problems.push(`Line ${cid} needs original text.`);
    starts.push(s);
  }
  for (let i = 1; i < starts.length; i++) {
    if (starts[i] < starts[i - 1]) {
      problems.push("Lines must be sorted chronologically by start time.");
      break;
    }
  }
  return problems;
}
