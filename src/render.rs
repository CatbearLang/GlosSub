//! Complete multi-format bilingual subtitle exporter — pixel-matched to the browser UI (Spec §2.7).
//!
//! Supported formats:
//! - `.ass` (Advanced SubStation Alpha): both `stacked` and `aligned` (word-by-word interlinear
//!   with explicit `\an8\pos(x,y)\fs`, 72% source shrink, 36% viewport cap, exact palette + speaker shades).
//! - `.srt` (SubRip): clean bilingual lines with italic original, optional reading, and translation.
//! - `.vtt` (WebVTT): valid `WEBVTT` with `STYLE` block defining `.c0`..`.c7` and colored `<c.cN>` spans.
//! - `.json`: full `CueList` document serialization.
//! - `.tsv`: Anki 2.1.54+ UTF-8 tab-separated flashcard deck with tab/newline escaping.

use crate::error::Result;
use crate::models::{
    ALIGNMENT_PALETTE_ASS, ALIGNMENT_PALETTE_HEX, Cue, CueList, ExportFormat, ReadingSpan,
    RenderLayout, RomajiMode, SPEAKER_PALETTES, VocabEntry, hex_to_ass_bgr,
};
use crate::pipeline::align::{
    find_fragment, find_unclaimed_fragment, include_adjacent_punctuation,
};
use crate::pipeline::segment::{is_cjk, is_wide_char, join_words};
use crate::romanize::{
    available as romaji_available, canonical_lang, reading_spans as compute_reading_spans,
    to_reading,
};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;
use unicode_normalization::char::canonical_combining_class;

const STYLE_FORMAT: &str = "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, \
    OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, \
    Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding";
const EVENT_FORMAT: &str =
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text";

/// ASS / typography style parameters matching Spec §2.7 and legacy `RenderStyle`.
#[derive(Debug, Clone)]
pub struct RenderStyle {
    pub font: String,
    pub mono_font: String,
    pub cjk_font_ja: String,
    pub cjk_font_zh: String,
    pub cjk_font_ko: String,
    pub size_original: f64,
    pub size_romaji: f64,
    pub size_translation: f64,
    pub color_original: String,
    pub color_romaji: String,
    pub color_translation: String,
    pub outline_color: String,
    pub outline: f64,
    pub margin_v: i32,
    pub gap: f64,
    pub play_res_x: u32,
    pub play_res_y: u32,
    pub palette: Vec<String>,
}

impl Default for RenderStyle {
    fn default() -> Self {
        let is_macos = cfg!(target_os = "macos");
        let is_windows = cfg!(target_os = "windows");
        Self {
            font: if is_macos {
                "Arial".to_string()
            } else if is_windows {
                "Segoe UI".to_string()
            } else {
                "DejaVu Sans".to_string()
            },
            mono_font: if is_macos {
                "Menlo".to_string()
            } else if is_windows {
                "Consolas".to_string()
            } else {
                "DejaVu Sans Mono".to_string()
            },
            cjk_font_ja: if is_macos {
                "Hiragino Sans".to_string()
            } else {
                "Noto Sans CJK JP".to_string()
            },
            cjk_font_zh: if is_macos {
                "PingFang SC".to_string()
            } else {
                "Noto Sans CJK SC".to_string()
            },
            cjk_font_ko: if is_macos {
                "Apple SD Gothic Neo".to_string()
            } else {
                "Noto Sans CJK KR".to_string()
            },
            size_original: 38.0,
            size_romaji: 32.0,
            size_translation: 50.0,
            color_original: "&H00DDDDDD".to_string(),
            color_romaji: "&H00AAD4FF".to_string(),
            color_translation: "&H00FFFFFF".to_string(),
            outline_color: "&H00120E0D".to_string(),
            outline: 2.0,
            margin_v: 40,
            gap: 12.0,
            play_res_x: 1920,
            play_res_y: 1080,
            palette: ALIGNMENT_PALETTE_ASS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }
}

/// High-level export options shared across renderers.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub title: String,
    pub source_lang: String,
    pub target_lang: String,
    pub layout: RenderLayout,
    pub romaji: RomajiMode,
    pub speakers: bool,
    pub style: RenderStyle,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            title: "GlosSub".to_string(),
            source_lang: "ja".to_string(),
            target_lang: "en".to_string(),
            layout: RenderLayout::Stacked,
            romaji: RomajiMode::Off,
            speakers: false,
            style: RenderStyle::default(),
        }
    }
}

// ===========================================================================
// Timecodes
// ===========================================================================

fn split_hms(seconds: f64) -> (u64, u64, u64, f64) {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let total_sec = clamped.floor() as u64;
    let h = total_sec / 3600;
    let m = (total_sec % 3600) / 60;
    let s = total_sec % 60;
    let frac = clamped - total_sec as f64;
    (h, m, s, frac)
}

/// Formats seconds as ASS `h:mm:ss.cc` (rounded centiseconds with carry).
pub fn format_ass_time(seconds: f64) -> String {
    let (mut h, mut m, mut s, frac) = split_hms(seconds);
    let mut cs = (frac * 100.0).round() as u64;
    if cs >= 100 {
        cs = 0;
        s += 1;
        if s >= 60 {
            s = 0;
            m += 1;
            if m >= 60 {
                m = 0;
                h += 1;
            }
        }
    }
    format!("{h}:{m:02}:{s:02}.{cs:02}")
}

/// Formats seconds as SRT `hh:mm:ss,mmm` (rounded milliseconds with carry).
pub fn format_srt_time(seconds: f64) -> String {
    let (mut h, mut m, mut s, frac) = split_hms(seconds);
    let mut ms = (frac * 1000.0).round() as u64;
    if ms >= 1000 {
        ms = 0;
        s += 1;
        if s >= 60 {
            s = 0;
            m += 1;
            if m >= 60 {
                m = 0;
                h += 1;
            }
        }
    }
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

/// Formats seconds as WebVTT `hh:mm:ss.mmm`.
pub fn format_vtt_time(seconds: f64) -> String {
    format_srt_time(seconds).replace(',', ".")
}

// ===========================================================================
// Shared Coloring & Layout Helpers
// ===========================================================================

fn escape_ass(text: &str) -> String {
    text.replace("\r\n", " ")
        .replace(['\r', '\n'], " ")
        .replace('{', r"\{")
        .replace('}', r"\}")
}

fn clean_single_line(text: &str) -> String {
    text.replace("\r\n", " ")
        .replace(['\r', '\n'], " ")
        .trim()
        .to_string()
}

fn escape_vtt(text: &str) -> String {
    clean_single_line(text)
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn ass_color_body(color: &str) -> String {
    let mut body = color.trim();
    if body.len() >= 2 && body[..2].eq_ignore_ascii_case("&H") {
        body = &body[2..];
    }
    body.trim_end_matches('&').to_uppercase()
}

fn color_tags(color: &str, outline_color: &str) -> (String, String) {
    let fill = ass_color_body(color);
    let border = ass_color_body(outline_color);
    (
        format!(r"{{\1c&H{fill}&\3c&H{border}&\bord3}}"),
        r"{\r}".to_string(),
    )
}

fn speaker_style(base: &RenderStyle, cue: &Cue, speakers: bool) -> (RenderStyle, Option<String>) {
    let Some(spk) = cue.speaker.filter(|_| speakers) else {
        return (base.clone(), None);
    };
    let pal = &SPEAKER_PALETTES[spk % SPEAKER_PALETTES.len()];
    let mut cloned = base.clone();
    cloned.palette = pal.shades.iter().map(|h| hex_to_ass_bgr(h)).collect();
    let neutral_hex = if cue.groups.is_empty() {
        pal.base
    } else {
        pal.pale
    };
    (cloned, Some(hex_to_ass_bgr(neutral_hex)))
}

fn tint_ass(text: &str, speaker_base: Option<&str>) -> String {
    let Some(base) = speaker_base.filter(|_| !text.is_empty()) else {
        return text.to_string();
    };
    let body = ass_color_body(base);
    let tag = format!(r"\1c&H{body}&");
    format!("{{{tag}}}{}", text.replace(r"{\r", &format!(r"{{\r{tag}")))
}

fn group_ass_color(style: &RenderStyle, color_idx: u8) -> Option<&str> {
    if style.palette.is_empty() {
        return None;
    }
    Some(style.palette[color_idx as usize % style.palette.len()].as_str())
}

fn language_font<'a>(style: &'a RenderStyle, lang: &str, fallback: &'a str) -> &'a str {
    match canonical_lang(lang).as_str() {
        "ja" => &style.cjk_font_ja,
        "zh" | "yue" => &style.cjk_font_zh,
        "ko" => &style.cjk_font_ko,
        _ => fallback,
    }
}

fn style_line(
    name: &str,
    font: &str,
    size: f64,
    primary: &str,
    outline_color: &str,
    outline: f64,
    margin_v: i32,
) -> String {
    format!(
        "Style: {name},{font},{size:.0},{primary},&H000000FF,{outline_color},\
         &H00000000,0,0,0,0,100,100,0,0,1,{outline:.0},0,2,10,10,{margin_v},1"
    )
}

/// Locates each token in `cue.text` sequentially and absorbs adjacent punctuation.
fn locate_source_token_spans(cue: &Cue) -> Option<Vec<(usize, usize)>> {
    let tokens = cue.token_texts();
    if tokens.is_empty() {
        return None;
    }
    let mut spans = Vec::with_capacity(tokens.len());
    let mut cursor = 0usize;
    for token in tokens {
        let found = find_fragment(&cue.text, token, cursor)?;
        if found.0 < cursor {
            return None;
        }
        spans.push(found);
        cursor = found.1;
    }
    Some(include_adjacent_punctuation(&cue.text, &spans))
}

/// Returns a per-Unicode-scalar color index (`Option<u8>`) for every character in `cue.text`.
fn source_char_color_indices(cue: &Cue) -> Option<Vec<Option<u8>>> {
    if cue.groups.is_empty() {
        return None;
    }
    let tokens = cue.token_texts();
    let mut index_to_color: HashMap<usize, u8> = HashMap::new();
    for g in &cue.groups {
        for &idx in &g.src {
            if idx < tokens.len() {
                index_to_color.entry(idx).or_insert(g.color % 8);
            }
        }
    }
    if index_to_color.is_empty() {
        return None;
    }
    let byte_spans = locate_source_token_spans(cue)?;
    let char_count = cue.text.chars().count();
    let mut colors = vec![None; char_count];

    // Map byte offset -> char offset
    let byte_to_char = |b: usize| cue.text[..b.min(cue.text.len())].chars().count();
    for (tok_idx, (sb, eb)) in byte_spans.into_iter().enumerate() {
        if let Some(&col) = index_to_color.get(&tok_idx) {
            let cs = byte_to_char(sb);
            let ce = byte_to_char(eb).min(char_count);
            for slot in &mut colors[cs..ce] {
                *slot = Some(col);
            }
        }
    }
    Some(colors)
}

/// Returns valid [`ReadingSpan`]s for `cue`, preferring pre-populated spans and falling back to
/// live romanization when `cue.reading_spans` is empty.
fn effective_reading_spans(cue: &Cue, source_lang: &str) -> Vec<ReadingSpan> {
    let char_len = cue.text.chars().count();
    if !cue.reading_spans.is_empty()
        && cue
            .reading_spans
            .iter()
            .all(|sp| sp.start < sp.end && sp.end <= char_len && !sp.text.is_empty())
    {
        return cue.reading_spans.clone();
    }
    compute_reading_spans(&cue.text, source_lang)
}

fn effective_reading_text(cue: &Cue, source_lang: &str) -> String {
    if let Some(r) = cue.reading.as_deref().filter(|r| !r.trim().is_empty()) {
        return r.to_string();
    }
    to_reading(&cue.text, source_lang, true)
}

/// Segments of `(text, Option<color_idx>)` for the original source line.
fn source_colored_runs(cue: &Cue) -> Vec<(String, Option<u8>)> {
    let tokens = cue.token_texts();
    if cue.groups.is_empty() || tokens.is_empty() {
        return vec![(cue.text.clone(), None)];
    }
    let mut index_to_color: HashMap<usize, u8> = HashMap::new();
    for g in &cue.groups {
        for &idx in &g.src {
            if idx < tokens.len() {
                index_to_color.entry(idx).or_insert(g.color % 8);
            }
        }
    }
    if index_to_color.is_empty() {
        return vec![(cue.text.clone(), None)];
    }
    let Some(spans) = locate_source_token_spans(cue) else {
        return vec![(cue.text.clone(), None)];
    };

    let mut colored_indices: Vec<usize> = index_to_color.keys().copied().collect();
    colored_indices.sort_unstable();

    let mut merged: Vec<(usize, usize, u8)> = Vec::new();
    let mut prev_idx: Option<usize> = None;
    for idx in colored_indices {
        let (s, e) = spans[idx];
        let col = index_to_color[&idx];
        if let Some(last) = merged.last_mut()
            && prev_idx.is_some_and(|p| p + 1 == idx)
            && last.2 == col
        {
            last.1 = e;
        } else {
            merged.push((s, e, col));
        }
        prev_idx = Some(idx);
    }

    let mut out = Vec::new();
    let mut pos = 0usize;
    for (s, e, col) in merged {
        if s > pos {
            out.push((cue.text[pos..s].to_string(), None));
        }
        out.push((cue.text[s..e].to_string(), Some(col)));
        pos = e;
    }
    if pos < cue.text.len() {
        out.push((cue.text[pos..].to_string(), None));
    }
    out
}

/// Segments of `(text, Option<color_idx>)` for the reading (Romaji/Pinyin/Korean-RR) line.
fn reading_colored_runs(cue: &Cue, source_lang: &str) -> Vec<(String, Option<u8>)> {
    if !romaji_available(source_lang) {
        return source_colored_runs(cue);
    }
    let spans = effective_reading_spans(cue, source_lang);
    if spans.is_empty() {
        return vec![(effective_reading_text(cue, source_lang), None)];
    }
    let char_colors = source_char_color_indices(cue);
    let mut runs: Vec<(String, Option<u8>)> = Vec::new();
    for (idx, sp) in spans.iter().enumerate() {
        let color = char_colors.as_ref().and_then(|cc| {
            cc[sp.start..sp.end.min(cc.len())]
                .iter()
                .flatten()
                .copied()
                .next()
        });
        let glue = if idx > 0 && spans[idx - 1].space {
            " "
        } else {
            ""
        };
        if let Some(last) = runs.last_mut()
            && last.1 == color
        {
            last.0.push_str(glue);
            last.0.push_str(&sp.text);
        } else {
            runs.push((format!("{glue}{}", sp.text), color));
        }
    }
    runs
}

/// Segments of `(text, Option<color_idx>)` for the target translation line.
fn translation_colored_runs(cue: &Cue) -> Vec<(String, Option<u8>)> {
    let translation = cue.translation.as_str();
    if translation.trim().is_empty() {
        return Vec::new();
    }
    if cue.groups.is_empty() {
        return vec![(translation.to_string(), None)];
    }

    let mut raw_spans: Vec<(usize, usize, u8)> = Vec::new();
    for g in &cue.groups {
        let claimed: Vec<(usize, usize)> = raw_spans.iter().map(|&(s, e, _)| (s, e)).collect();
        if let Some((s, e)) = find_unclaimed_fragment(translation, &g.tgt, &claimed)
            && e > s
            && e <= translation.len()
        {
            raw_spans.push((s, e, g.color % 8));
        }
    }
    raw_spans.sort_by_key(|&(s, _, _)| s);

    let mut kept: Vec<(usize, usize, u8)> = Vec::new();
    let mut last_end = 0usize;
    for (s, e, col) in raw_spans {
        if s < last_end {
            continue;
        }
        kept.push((s, e, col));
        last_end = e;
    }
    if kept.is_empty() {
        return vec![(translation.to_string(), None)];
    }

    let raw_pairs: Vec<(usize, usize)> = kept.iter().map(|&(s, e, _)| (s, e)).collect();
    let expanded = include_adjacent_punctuation(translation, &raw_pairs);

    let mut out = Vec::new();
    let mut pos = 0usize;
    for ((s, e), &(_, _, col)) in expanded.into_iter().zip(kept.iter()) {
        if s > pos {
            out.push((translation[pos..s].to_string(), None));
        }
        out.push((translation[s..e].to_string(), Some(col)));
        pos = e;
    }
    if pos < translation.len() {
        out.push((translation[pos..].to_string(), None));
    }
    out
}

fn paint_runs_ass(runs: &[(String, Option<u8>)], style: &RenderStyle) -> String {
    let mut out = String::new();
    for (raw, color_idx) in runs {
        let lead = if raw.starts_with(' ') && color_idx.is_some() {
            " "
        } else {
            ""
        };
        let body_src = if !lead.is_empty() {
            &raw[1..]
        } else {
            raw.as_str()
        };
        let escaped = escape_ass(body_src);
        if let Some(cidx) = color_idx
            && let Some(ass_col) = group_ass_color(style, *cidx)
        {
            let (open, close) = color_tags(ass_col, &style.outline_color);
            out.push_str(lead);
            out.push_str(&open);
            out.push_str(&escaped);
            out.push_str(&close);
        } else {
            out.push_str(lead);
            out.push_str(&escaped);
        }
    }
    out
}

// ===========================================================================
// Screen-Space Width Estimation, ASS Wrapping, and Interlinear Positioning
// ===========================================================================

/// Conservative glyph advance estimate (Spec §2.7 / legacy `position.py`).
pub fn text_width(text: &str, size: f64, monospace: bool) -> f64 {
    let units: f64 = text
        .chars()
        .map(|c| {
            if canonical_combining_class(c) != 0 {
                0.0
            } else if is_wide_char(c) {
                1.1
            } else if monospace {
                0.65
            } else {
                1.0
            }
        })
        .sum();
    size * units
}

fn ass_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\{[^}]*\}|\\[{}h]|[^\s{}\\]+|\s+|.").expect("valid regex"))
}

fn plain_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\S+|\s+").expect("valid regex"))
}

/// Wraps ASS text (tagged or untagged) within `width` px without counting override tags.
pub fn wrap_ass(text: &str, size: f64, width: f64, monospace: bool, tagged: bool) -> Vec<String> {
    let re = if tagged {
        ass_token_re()
    } else {
        plain_token_re()
    };
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    let mut used = 0.0f64;

    for m in re.find_iter(text) {
        let token = m.as_str();
        if tagged && token.starts_with('{') && token.ends_with('}') {
            line.push_str(token);
            continue;
        }
        let is_escaped = tagged && matches!(token, r"\{" | r"\}" | r"\h");
        let is_space = !is_escaped && token.chars().all(char::is_whitespace);
        let measure_str = if is_escaped {
            &token[token.len() - 1..]
        } else {
            token
        };
        let advance = text_width(measure_str, size, monospace);

        if used > 0.0 && used + advance > width && !is_space {
            lines.push(line.trim_end().to_string());
            line.clear();
            used = 0.0;
        }
        if used == 0.0 && is_space {
            continue;
        }

        if is_escaped {
            if used > 0.0 && used + advance > width {
                lines.push(line.trim_end().to_string());
                line.clear();
                used = 0.0;
            }
            line.push_str(token);
            used += advance;
        } else {
            for ch in token.chars() {
                let mut buf = [0u8; 4];
                let cs = ch.encode_utf8(&mut buf);
                let cw = text_width(cs, size, monospace);
                if used > 0.0 && used + cw > width {
                    lines.push(line.trim_end().to_string());
                    line.clear();
                    used = 0.0;
                }
                if used == 0.0 && ch.is_whitespace() {
                    continue;
                }
                line.push(ch);
                used += cw;
            }
        }
    }

    if !line.is_empty() {
        lines.push(line.trim_end().to_string());
    }
    if lines.is_empty() {
        vec![String::new()]
    } else {
        lines
    }
}

/// One aligned interlinear column (source words + optional reading + translation fragment).
#[derive(Debug, Clone)]
pub struct AlignedChunk {
    pub source: String,
    pub reading: String,
    pub target: String,
    pub color: Option<u8>,
}

/// Splits `cue` into interlinear chunks ordered by appearance in the translation (Spec §2.7).
pub fn build_chunks(cue: &Cue, source_lang: &str, romaji: RomajiMode) -> Vec<AlignedChunk> {
    let translation = cue.translation.as_str();
    let tokens = cue.token_texts();
    let can_romaji = romaji_available(source_lang);
    let reading_spans = if can_romaji && romaji != RomajiMode::Off {
        effective_reading_spans(cue, source_lang)
    } else {
        Vec::new()
    };

    let chunk_reading = |raw_src: &str, char_ranges: &[(usize, usize)]| -> String {
        if !can_romaji || raw_src.trim().is_empty() {
            return String::new();
        }
        if !reading_spans.is_empty() && !char_ranges.is_empty() {
            let matched: Vec<&ReadingSpan> = reading_spans
                .iter()
                .filter(|sp| {
                    char_ranges
                        .iter()
                        .any(|&(cs, ce)| sp.start < ce && cs < sp.end)
                })
                .collect();
            if !matched.is_empty() {
                let mut out = String::new();
                for (i, sp) in matched.iter().enumerate() {
                    if i > 0 && matched[i - 1].space && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(&sp.text);
                }
                let trimmed = out.trim().to_string();
                if !trimmed.is_empty() {
                    return trimmed;
                }
            }
        }
        to_reading(raw_src, source_lang, false)
    };

    if cue.groups.is_empty() || translation.trim().is_empty() || tokens.is_empty() {
        let r = if can_romaji && romaji != RomajiMode::Off {
            effective_reading_text(cue, source_lang)
        } else {
            String::new()
        };
        let (src, extra_r) = match romaji {
            RomajiMode::Replace if can_romaji && !r.is_empty() => (r, String::new()),
            RomajiMode::Extra if can_romaji => (cue.text.clone(), r),
            _ => (cue.text.clone(), String::new()),
        };
        return vec![AlignedChunk {
            source: src,
            reading: extra_r,
            target: translation.to_string(),
            color: None,
        }];
    }

    let token_byte_spans = locate_source_token_spans(cue);
    let byte_to_char = |b: usize| cue.text[..b.min(cue.text.len())].chars().count();

    let mut located: Vec<(usize, usize, Vec<usize>, String, String, u8)> = Vec::new();
    let mut claimed_src: HashSet<usize> = HashSet::new();

    for g in &cue.groups {
        let mut idx: Vec<usize> = g
            .src
            .iter()
            .copied()
            .filter(|&i| i < tokens.len())
            .collect();
        idx.sort_unstable();
        idx.dedup();
        if idx.is_empty() || idx.iter().any(|i| claimed_src.contains(i)) {
            continue;
        }
        let claimed_tgt: Vec<(usize, usize)> = located.iter().map(|&(s, e, ..)| (s, e)).collect();
        let Some((start, end)) = find_unclaimed_fragment(translation, &g.tgt, &claimed_tgt) else {
            continue;
        };
        if located.iter().any(|&(s, e, ..)| start < e && s < end) {
            continue;
        }
        for &i in &idx {
            claimed_src.insert(i);
        }

        let refs: Vec<&str> = idx.iter().map(|&i| tokens[i]).collect();
        let raw_src = join_words(&refs, source_lang);
        let char_ranges: Vec<(usize, usize)> = token_byte_spans
            .as_ref()
            .map(|spans| {
                idx.iter()
                    .map(|&i| (byte_to_char(spans[i].0), byte_to_char(spans[i].1)))
                    .collect()
            })
            .unwrap_or_default();
        let read_str = chunk_reading(&raw_src, &char_ranges);

        located.push((start, end, idx, raw_src, read_str, g.color % 8));
    }

    if located.is_empty() {
        let r = if can_romaji && romaji != RomajiMode::Off {
            effective_reading_text(cue, source_lang)
        } else {
            String::new()
        };
        let (src, extra_r) = match romaji {
            RomajiMode::Replace if can_romaji && !r.is_empty() => (r, String::new()),
            RomajiMode::Extra if can_romaji => (cue.text.clone(), r),
            _ => (cue.text.clone(), String::new()),
        };
        return vec![AlignedChunk {
            source: src,
            reading: extra_r,
            target: translation.to_string(),
            color: None,
        }];
    }

    located.sort_by_key(|&(s, ..)| s);
    let raw_pairs: Vec<(usize, usize)> = located.iter().map(|&(s, e, ..)| (s, e)).collect();
    let expanded = include_adjacent_punctuation(translation, &raw_pairs);

    let mut chunks = Vec::new();
    let mut pos = 0usize;
    for ((s, e), (_, _, _idx, raw_src, read_str, col)) in expanded.into_iter().zip(located) {
        let gap = translation[pos..s].trim();
        if !gap.is_empty() {
            chunks.push(AlignedChunk {
                source: String::new(),
                reading: String::new(),
                target: gap.to_string(),
                color: None,
            });
        }
        let (src, extra_r) = match romaji {
            RomajiMode::Replace if can_romaji && !read_str.is_empty() => (read_str, String::new()),
            RomajiMode::Extra if can_romaji => (raw_src, read_str),
            _ => (raw_src, String::new()),
        };
        chunks.push(AlignedChunk {
            source: src,
            reading: extra_r,
            target: translation[s..e].to_string(),
            color: Some(col),
        });
        pos = e;
    }

    let tail = translation[pos..].trim();
    if !tail.is_empty() {
        chunks.push(AlignedChunk {
            source: String::new(),
            reading: String::new(),
            target: tail.to_string(),
            color: None,
        });
    }

    let leftover_indices: Vec<usize> = (0..tokens.len())
        .filter(|i| !claimed_src.contains(i))
        .collect();
    if !leftover_indices.is_empty() {
        let refs: Vec<&str> = leftover_indices.iter().map(|&i| tokens[i]).collect();
        let raw_left = join_words(&refs, source_lang);
        let char_ranges: Vec<(usize, usize)> = token_byte_spans
            .as_ref()
            .map(|spans| {
                leftover_indices
                    .iter()
                    .map(|&i| (byte_to_char(spans[i].0), byte_to_char(spans[i].1)))
                    .collect()
            })
            .unwrap_or_default();
        let read_left = chunk_reading(&raw_left, &char_ranges);
        let (src, extra_r) = match romaji {
            RomajiMode::Replace if can_romaji && !read_left.is_empty() => {
                (read_left, String::new())
            }
            RomajiMode::Extra if can_romaji => (raw_left, read_left),
            _ => (raw_left, String::new()),
        };
        if !src.trim().is_empty() {
            chunks.push(AlignedChunk {
                source: src,
                reading: extra_r,
                target: String::new(),
                color: None,
            });
        }
    }

    chunks
}

#[derive(Debug, Clone)]
pub struct PositionedText {
    pub text: String,
    pub style: &'static str,
    pub color: Option<u8>,
    pub x: f64,
    pub y: f64,
    pub size: f64,
    pub width: f64,
    pub height: f64,
}

struct RowItem<'a> {
    chunk: &'a AlignedChunk,
    wrapped: [Vec<String>; 3],
    width: f64,
    chunk_sizes: [f64; 3],
}

/// Computes explicit `(x, y, fs)` screen coordinates for aligned interlinear columns.
///
/// Enforces:
/// - 72% minimum shrink on wider source/reading chunks above a narrower translation column.
/// - 36% maximum frame height cap (iteratively scaling down up to 16 steps).
/// - Horizontal row centering inside safe 4% side margins.
pub fn position_chunks(
    chunks: &[AlignedChunk],
    style: &RenderStyle,
    extra_romaji: bool,
) -> Vec<PositionedText> {
    let play_x = style.play_res_x as f64;
    let play_y = style.play_res_y as f64;
    let margin = play_x * 0.04;
    let available = play_x - 2.0 * margin;
    let max_height = (play_y * 0.36).min(play_y - 2.0 * style.margin_v as f64);
    let mono = matches!(
        style.mono_font.to_lowercase().as_str(),
        "menlo" | "courier" | "courier new" | "dejavu sans mono" | "consolas"
    );

    let mut scale = 1.0f64;
    let mut final_rows: Vec<Vec<RowItem<'_>>> = Vec::new();
    let mut final_heights: Vec<[f64; 3]> = Vec::new();
    let mut final_row_heights: Vec<f64> = Vec::new();
    let mut final_gap = style.gap;
    let mut final_total = 0.0f64;

    for _ in 0..16 {
        let gap = style.gap.max(style.size_translation * 0.3) * scale;
        let sizes = [
            style.size_original * scale,
            style.size_romaji * scale,
            style.size_translation * scale,
        ];

        let mut rows: Vec<Vec<RowItem<'_>>> = Vec::new();
        let mut row: Vec<RowItem<'_>> = Vec::new();
        let mut row_width = 0.0f64;

        for chunk in chunks {
            let texts = [
                chunk.source.as_str(),
                if extra_romaji {
                    chunk.reading.as_str()
                } else {
                    ""
                },
                chunk.target.as_str(),
            ];
            let faces = [
                mono && !texts[0].chars().any(is_wide_char),
                mono,
                mono && !texts[2].chars().any(is_wide_char),
            ];
            let mut chunk_sizes = sizes;

            let target_width = if !texts[2].is_empty() {
                wrap_ass(texts[2], sizes[2], available - 8.0, faces[2], false)
                    .iter()
                    .map(|l| text_width(l, sizes[2], faces[2]))
                    .fold(0.0f64, f64::max)
            } else {
                0.0
            };

            // Shrink wider source / romaji columns down to 72% instead of opening gaps in translation
            for i in 0..2 {
                if !texts[i].is_empty() && target_width > 0.0 {
                    let natural = text_width(texts[i], sizes[i], faces[i]);
                    if natural > target_width {
                        chunk_sizes[i] = sizes[i] * (target_width / natural).max(0.72);
                    }
                }
            }

            let wrapped: [Vec<String>; 3] = [
                if !texts[0].is_empty() {
                    wrap_ass(texts[0], chunk_sizes[0], available - 8.0, faces[0], false)
                } else {
                    Vec::new()
                },
                if !texts[1].is_empty() {
                    wrap_ass(texts[1], chunk_sizes[1], available - 8.0, faces[1], false)
                } else {
                    Vec::new()
                },
                if !texts[2].is_empty() {
                    wrap_ass(texts[2], chunk_sizes[2], available - 8.0, faces[2], false)
                } else {
                    Vec::new()
                },
            ];

            let mut max_w = 0.0f64;
            for i in 0..3 {
                for line in &wrapped[i] {
                    let w = text_width(line, chunk_sizes[i], faces[i]) + 8.0;
                    if w > max_w {
                        max_w = w;
                    }
                }
            }
            let width = max_w.min(available);

            if !row.is_empty() && row_width + gap + width > available {
                rows.push(row);
                row = Vec::new();
                row_width = 0.0;
            }
            if !row.is_empty() {
                row_width += gap;
            }
            row_width += width;
            row.push(RowItem {
                chunk,
                wrapped,
                width,
                chunk_sizes,
            });
        }
        if !row.is_empty() {
            rows.push(row);
        }

        let heights: Vec<[f64; 3]> = rows
            .iter()
            .map(|r| {
                let mut band_h = [0.0f64; 3];
                for i in 0..3 {
                    band_h[i] = r
                        .iter()
                        .map(|item| item.wrapped[i].len() as f64 * item.chunk_sizes[i])
                        .fold(0.0f64, f64::max)
                        * 1.25;
                }
                band_h
            })
            .collect();

        let row_heights: Vec<f64> = heights
            .iter()
            .map(|h| {
                let active_bands = h.iter().filter(|&&v| v > 0.0).count();
                h.iter().sum::<f64>() + gap * active_bands.saturating_sub(1) as f64
            })
            .collect();

        let total =
            row_heights.iter().sum::<f64>() + gap * 1.5 * rows.len().saturating_sub(1) as f64;

        final_rows = rows;
        final_heights = heights;
        final_row_heights = row_heights;
        final_gap = gap;
        final_total = total;

        if total <= max_height || total == 0.0 {
            break;
        }
        scale *= (max_height / total).min(0.9);
    }

    let mut y = play_y - style.margin_v as f64 - final_total;
    let band_names = ["Original", "Romaji", "Traduccion"];
    let mut result = Vec::new();

    for ((row, &row_h), bands) in final_rows
        .iter()
        .zip(final_row_heights.iter())
        .zip(final_heights.iter())
    {
        let total_row_w: f64 = row.iter().map(|item| item.width).sum::<f64>()
            + final_gap * row.len().saturating_sub(1) as f64;
        let mut x = (play_x - total_row_w) / 2.0;

        for item in row {
            let mut band_y = y;
            for i in 0..3 {
                if !item.wrapped[i].is_empty() {
                    result.push(PositionedText {
                        text: item.wrapped[i].join("\n"),
                        style: band_names[i],
                        color: item.chunk.color,
                        x: x + item.width / 2.0,
                        y: band_y,
                        size: item.chunk_sizes[i],
                        width: item.width,
                        height: bands[i],
                    });
                }
                if bands[i] > 0.0 {
                    band_y += bands[i] + final_gap;
                }
            }
            x += item.width + final_gap;
        }
        y += row_h + final_gap * 1.5;
    }

    result
}

// ===========================================================================
// 1. ASS Renderer (Stacked & Aligned)
// ===========================================================================

/// Renders cues as Advanced SubStation Alpha (`.ass`) supporting both `Stacked` and `Aligned` layouts.
pub fn render_ass(cues: &[Cue], options: &RenderOptions) -> String {
    let base_style = &options.style;
    let aligned = options.layout == RenderLayout::Aligned;
    let face = if aligned {
        base_style.mono_font.as_str()
    } else {
        base_style.font.as_str()
    };
    let can_romaji = romaji_available(&options.source_lang);
    let romanized = options.romaji == RomajiMode::Replace && can_romaji;
    let want_romaji = options.romaji == RomajiMode::Extra && can_romaji;

    let original_face = if romanized {
        face
    } else {
        language_font(base_style, &options.source_lang, face)
    };
    let translation_face = language_font(base_style, &options.target_lang, face);

    let mut lines = vec![
        "[Script Info]".to_string(),
        format!("Title: {}", clean_single_line(&options.title)),
        "ScriptType: v4.00+".to_string(),
        "WrapStyle: 2".to_string(),
        "ScaledBorderAndShadow: yes".to_string(),
        format!("PlayResX: {}", base_style.play_res_x),
        format!("PlayResY: {}", base_style.play_res_y),
        String::new(),
        "[V4+ Styles]".to_string(),
        STYLE_FORMAT.to_string(),
        style_line(
            "Original",
            original_face,
            base_style.size_original,
            &base_style.color_original,
            &base_style.outline_color,
            base_style.outline,
            base_style.margin_v,
        ),
        style_line(
            "Traduccion",
            translation_face,
            base_style.size_translation,
            &base_style.color_translation,
            &base_style.outline_color,
            base_style.outline,
            base_style.margin_v,
        ),
        style_line(
            "Romaji",
            face,
            base_style.size_romaji,
            &base_style.color_romaji,
            &base_style.outline_color,
            base_style.outline,
            base_style.margin_v,
        ),
        String::new(),
        "[Events]".to_string(),
        EVENT_FORMAT.to_string(),
    ];

    for cue in cues.iter().filter(|c| !c.is_music()) {
        let start = format_ass_time(cue.start);
        let end = format_ass_time(cue.end);
        let (cue_style, speaker_base) = speaker_style(base_style, cue, options.speakers);

        if aligned {
            let chunks = build_chunks(cue, &options.source_lang, options.romaji);
            for item in position_chunks(&chunks, &cue_style, want_romaji) {
                let control = format!(
                    r"{{\an8\pos({:.2},{:.2})\fs{:.2}\q2}}",
                    item.x, item.y, item.size
                );
                let color_opt = item
                    .color
                    .and_then(|c| group_ass_color(&cue_style, c))
                    .or(speaker_base.as_deref());
                let paint = color_opt
                    .map(|c| color_tags(c, &cue_style.outline_color).0)
                    .unwrap_or_default();
                let text = item
                    .text
                    .split('\n')
                    .map(escape_ass)
                    .collect::<Vec<_>>()
                    .join(r"\N");
                lines.push(format!(
                    "Dialogue: 0,{start},{end},{},,0,0,0,,{control}{paint}{text}",
                    item.style
                ));
            }
            continue;
        }

        // Stacked layout
        let orig_runs = if romanized {
            reading_colored_runs(cue, &options.source_lang)
        } else {
            source_colored_runs(cue)
        };
        let original_raw = paint_runs_ass(&orig_runs, &cue_style);

        let romaji_raw = if want_romaji && is_cjk(&options.source_lang) {
            paint_runs_ass(&reading_colored_runs(cue, &options.source_lang), &cue_style)
        } else {
            String::new()
        };

        let translation_raw = if !cue.translation.trim().is_empty() {
            paint_runs_ass(&translation_colored_runs(cue), &cue_style)
        } else {
            String::new()
        };

        let available = cue_style.play_res_x as f64 * 0.92;
        let max_height = (cue_style.play_res_y as f64 * 0.36)
            .min(cue_style.play_res_y as f64 - 2.0 * cue_style.margin_v as f64);
        let raw_texts = [&original_raw, &romaji_raw, &translation_raw];
        let base_sizes = [
            cue_style.size_original,
            cue_style.size_romaji,
            cue_style.size_translation,
        ];

        let mut scale = 1.0f64;
        let mut final_sizes = base_sizes;
        let mut final_wrapped: [Vec<String>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut final_heights = [0.0f64; 3];
        let mut final_gap = cue_style.gap;

        for _ in 0..32 {
            let sizes = [
                base_sizes[0] * scale,
                base_sizes[1] * scale,
                base_sizes[2] * scale,
            ];
            let wrapped: [Vec<String>; 3] = [
                if !raw_texts[0].is_empty() {
                    wrap_ass(raw_texts[0], sizes[0], available, false, true)
                } else {
                    Vec::new()
                },
                if !raw_texts[1].is_empty() {
                    wrap_ass(raw_texts[1], sizes[1], available, false, true)
                } else {
                    Vec::new()
                },
                if !raw_texts[2].is_empty() {
                    wrap_ass(raw_texts[2], sizes[2], available, false, true)
                } else {
                    Vec::new()
                },
            ];
            let mut heights = [0.0f64; 3];
            for i in 0..3 {
                if !wrapped[i].is_empty() {
                    heights[i] = sizes[i] * (1.0 + 1.25 * (wrapped[i].len() - 1) as f64);
                }
            }
            let gap = cue_style.gap * scale;
            let active = heights.iter().filter(|&&h| h > 0.0).count();
            let total_h: f64 = heights.iter().sum::<f64>() + gap * active.saturating_sub(1) as f64;

            final_sizes = sizes;
            final_wrapped = wrapped;
            final_heights = heights;
            final_gap = gap;

            if total_h <= max_height || total_h == 0.0 {
                break;
            }
            scale *= (max_height / total_h).min(0.9);
        }

        let finalize_line = |parts: &[String], sz: f64| -> String {
            if parts.is_empty() {
                return String::new();
            }
            let joined = parts.join(r"\N");
            let scaled = if scale < 1.0 {
                format!(
                    r"{{\fs{sz:.2}}}{}",
                    joined.replace(r"{\r}", &format!(r"{{\r\fs{sz:.2}}}"))
                )
            } else {
                joined
            };
            tint_ass(&scaled, speaker_base.as_deref())
        };

        let original_text = finalize_line(&final_wrapped[0], final_sizes[0]);
        let romaji_text = finalize_line(&final_wrapped[1], final_sizes[1]);
        let translation_text = finalize_line(&final_wrapped[2], final_sizes[2]);

        let margin_translation = cue_style.margin_v;
        let margin_romaji = if !translation_text.is_empty() {
            (margin_translation as f64 + final_heights[2] + final_gap).round() as i32
        } else {
            margin_translation
        };
        let margin_original = if want_romaji && !romaji_text.is_empty() {
            (margin_romaji as f64 + final_heights[1] + final_gap).round() as i32
        } else {
            margin_romaji
        };

        if !original_text.trim().is_empty() {
            lines.push(format!(
                "Dialogue: 0,{start},{end},Original,,0,0,{margin_original},,{original_text}"
            ));
        }
        if want_romaji && !romaji_text.trim().is_empty() {
            lines.push(format!(
                "Dialogue: 0,{start},{end},Romaji,,0,0,{margin_romaji},,{romaji_text}"
            ));
        }
        if !translation_text.trim().is_empty() {
            lines.push(format!(
                "Dialogue: 0,{start},{end},Traduccion,,0,0,{margin_translation},,{translation_text}"
            ));
        }
    }

    let mut out = lines.join("\n");
    out.push('\n');
    out
}

// ===========================================================================
// 2. SRT Renderer
// ===========================================================================

/// Renders cues as clean bilingual SubRip (`.srt`).
pub fn render_srt(cues: &[Cue], source_lang: &str, romaji: RomajiMode) -> String {
    let mut blocks = Vec::new();
    let can_romaji = romaji_available(source_lang);

    for (idx, cue) in cues.iter().filter(|c| !c.is_music()).enumerate() {
        let number = idx + 1;
        let reading = if can_romaji && romaji != RomajiMode::Off {
            effective_reading_text(cue, source_lang)
        } else {
            String::new()
        };

        let primary_src = if romaji == RomajiMode::Replace && !reading.is_empty() {
            reading.as_str()
        } else {
            cue.text.as_str()
        };
        let original_line = format!("<i>{}</i>", clean_single_line(primary_src));

        let mut block = vec![
            number.to_string(),
            format!(
                "{} --> {}",
                format_srt_time(cue.start),
                format_srt_time(cue.end)
            ),
            original_line,
        ];

        if romaji == RomajiMode::Extra
            && !reading.is_empty()
            && clean_single_line(&reading) != clean_single_line(&cue.text)
        {
            block.push(clean_single_line(&reading));
        }

        if !cue.translation.trim().is_empty() {
            block.push(clean_single_line(&cue.translation));
        }
        blocks.push(block.join("\n"));
    }

    if blocks.is_empty() {
        String::new()
    } else {
        format!("{}\n", blocks.join("\n\n"))
    }
}

// ===========================================================================
// 3. WebVTT Renderer (with STYLE block `.c0`..`.c7` & `<c.cN>` colored spans)
// ===========================================================================

fn paint_runs_vtt(runs: &[(String, Option<u8>)]) -> String {
    let mut out = String::new();
    for (raw, color_idx) in runs {
        let lead = if raw.starts_with(' ') && color_idx.is_some() {
            " "
        } else {
            ""
        };
        let body_src = if !lead.is_empty() {
            &raw[1..]
        } else {
            raw.as_str()
        };
        let escaped = escape_vtt(body_src);
        if escaped.is_empty() && lead.is_empty() {
            continue;
        }
        if let Some(cidx) = color_idx {
            out.push_str(lead);
            out.push_str(&format!("<c.c{}>{escaped}</c>", cidx % 8));
        } else {
            out.push_str(lead);
            out.push_str(&escaped);
        }
    }
    out
}

/// Renders cues as spec-valid `WEBVTT` with a `STYLE` block for `.c0`..`.c7` and `<c.cN>` spans.
pub fn render_vtt(cues: &[Cue], source_lang: &str, romaji: RomajiMode) -> String {
    let mut out = String::from("WEBVTT\n\nSTYLE\n");
    for (idx, hex) in ALIGNMENT_PALETTE_HEX.iter().enumerate() {
        out.push_str(&format!("::cue(.c{idx}) {{ color: {hex}; }}\n"));
    }

    let can_romaji = romaji_available(source_lang);
    let mut blocks = Vec::new();

    for (idx, cue) in cues.iter().filter(|c| !c.is_music()).enumerate() {
        let number = idx + 1;
        let src_painted = if romaji == RomajiMode::Replace && can_romaji {
            paint_runs_vtt(&reading_colored_runs(cue, source_lang))
        } else {
            paint_runs_vtt(&source_colored_runs(cue))
        };

        let mut block = vec![
            number.to_string(),
            format!(
                "{} --> {}",
                format_vtt_time(cue.start),
                format_vtt_time(cue.end)
            ),
            format!("<i>{src_painted}</i>"),
        ];

        if romaji == RomajiMode::Extra && can_romaji && is_cjk(source_lang) {
            let reading_painted = paint_runs_vtt(&reading_colored_runs(cue, source_lang));
            if !reading_painted.is_empty() {
                block.push(reading_painted);
            }
        }

        if !cue.translation.trim().is_empty() {
            block.push(paint_runs_vtt(&translation_colored_runs(cue)));
        }

        blocks.push(block.join("\n"));
    }

    if !blocks.is_empty() {
        out.push('\n');
        out.push_str(&blocks.join("\n\n"));
        out.push('\n');
    }
    out
}

// ===========================================================================
// 4. JSON Renderer
// ===========================================================================

/// Renders the authoritative [`CueList`] document as pretty-printed JSON.
pub fn render_json(cue_list: &CueList) -> Result<String> {
    let mut s = serde_json::to_string_pretty(cue_list)?;
    s.push('\n');
    Ok(s)
}

// ===========================================================================
// 5. Anki TSV Renderer
// ===========================================================================

fn sanitize_tsv_cell(value: &str) -> String {
    value
        .replace(['\t', '\r', '\n'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn slug_tag(value: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in value.chars() {
        if ch.is_alphanumeric() {
            for low in ch.to_lowercase() {
                out.push(low);
            }
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

/// Renders saved vocabulary entries as an Anki 2.1.54+ UTF-8 tab-separated deck (`.tsv`).
///
/// Columns: `Term\tReading\tMeaning\tLiteral\tGrammarNote\tContextSentence\tContextTranslation\tTags`.
pub fn render_anki_tsv(entries: &[VocabEntry]) -> String {
    let mut out = String::from(
        "#separator:tab\n\
         #html:false\n\
         #notetype:Basic\n\
         #columns:Term\tReading\tMeaning\tLiteral\tGrammarNote\tContextSentence\tContextTranslation\tTags\n",
    );

    for entry in entries {
        let term = if !entry.surface.trim().is_empty() {
            &entry.surface
        } else {
            &entry.lemma
        };

        let mut tags = vec![
            "glossub".to_string(),
            format!(
                "lang::{}-{}",
                canonical_lang(&entry.source_lang),
                canonical_lang(&entry.target_lang)
            ),
        ];
        let pos_slug = slug_tag(&entry.pos);
        if !pos_slug.is_empty() {
            tags.push(format!("pos::{pos_slug}"));
        }
        let title_slug = slug_tag(&entry.source_title);
        if !title_slug.is_empty() {
            tags.push(title_slug);
        }

        let row = [
            sanitize_tsv_cell(term),
            sanitize_tsv_cell(&entry.reading),
            sanitize_tsv_cell(&entry.contextual_meaning),
            sanitize_tsv_cell(&entry.literal_meaning),
            sanitize_tsv_cell(&entry.grammar_note),
            sanitize_tsv_cell(&entry.context_src),
            sanitize_tsv_cell(&entry.context_tgt),
            tags.join(" "),
        ];
        out.push_str(&row.join("\t"));
        out.push('\n');
    }

    out
}

/// Dispatches rendering for a subtitle [`ExportFormat`] from a [`CueList`].
pub fn render_format(
    cue_list: &CueList,
    format: ExportFormat,
    options: &RenderOptions,
) -> Result<String> {
    match format {
        ExportFormat::Ass => Ok(render_ass(&cue_list.cues, options)),
        ExportFormat::Srt => Ok(render_srt(
            &cue_list.cues,
            &options.source_lang,
            options.romaji,
        )),
        ExportFormat::Vtt => Ok(render_vtt(
            &cue_list.cues,
            &options.source_lang,
            options.romaji,
        )),
        ExportFormat::Json => render_json(cue_list),
        ExportFormat::AnkiTsv => Ok(render_anki_tsv(&[])),
    }
}

/// Atomically writes `content` to `path` via a temp file in the same directory + rename.
pub fn write_atomic(path: &Path, content: &str) -> Result<u64> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp",
        path.extension().and_then(|e| e.to_str()).unwrap_or("out")
    ));
    std::fs::write(&tmp, content.as_bytes())?;
    std::fs::rename(&tmp, path)?;
    Ok(content.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::AlignmentGroup;
    use chrono::Utc;

    fn sample_ja_cue() -> Cue {
        let mut cue = Cue {
            id: 0,
            start: 2.91,
            end: 9.45,
            text: "地面に並んだデコボコ板の意味知っていますか".to_string(),
            translation: "Do you know what these bumpy paving tiles on the ground are for?"
                .to_string(),
            reading: None,
            reading_spans: vec![],
            words: vec![],
            lexical_tokens: vec![
                "地面に並んだ".into(),
                "デコボコ板".into(),
                "の意味".into(),
                "知っていますか".into(),
            ],
            groups: vec![
                AlignmentGroup {
                    color: 0,
                    src: vec![3],
                    tgt: "Do you know".into(),
                    tgt_start: Some(0),
                    tgt_end: Some(11),
                },
                AlignmentGroup {
                    color: 1,
                    src: vec![2],
                    tgt: "what".into(),
                    tgt_start: Some(12),
                    tgt_end: Some(16),
                },
                AlignmentGroup {
                    color: 2,
                    src: vec![1],
                    tgt: "these bumpy paving tiles".into(),
                    tgt_start: Some(17),
                    tgt_end: Some(41),
                },
                AlignmentGroup {
                    color: 3,
                    src: vec![0],
                    tgt: "on the ground".into(),
                    tgt_start: Some(42),
                    tgt_end: Some(55),
                },
            ],
            alignment_coverage: Some(0.95),
            note: None,
            speaker: Some(0),
            sentence_id: Some(0),
            flags: vec![],
        };
        crate::romanize::populate_readings(std::slice::from_mut(&mut cue), "ja");
        cue
    }

    #[test]
    fn timecode_formatting_handles_carry_and_clamping() {
        assert_eq!(format_ass_time(-1.0), "0:00:00.00");
        assert_eq!(format_ass_time(2.91), "0:00:02.91");
        assert_eq!(format_ass_time(59.999), "0:01:00.00");
        assert_eq!(format_srt_time(2.91), "00:00:02,910");
        assert_eq!(format_srt_time(3661.9999), "01:01:02,000");
        assert_eq!(format_vtt_time(2.91), "00:00:02.910");
    }

    #[test]
    fn ass_stacked_and_aligned_layouts_include_palette_outline_and_positions() {
        let cue = sample_ja_cue();
        let stacked_opts = RenderOptions {
            title: "Sample".into(),
            source_lang: "ja".into(),
            target_lang: "en".into(),
            layout: RenderLayout::Stacked,
            romaji: RomajiMode::Extra,
            speakers: false,
            style: RenderStyle::default(),
        };
        let stacked = render_ass(std::slice::from_ref(&cue), &stacked_opts);
        assert!(stacked.contains("[Script Info]"));
        assert!(stacked.contains("PlayResX: 1920"));
        assert!(stacked.contains(r"\3c&H00120E0D&\bord3"));
        assert!(stacked.contains("&H0055AAFF")); // color 0
        assert!(stacked.contains("Dialogue: 0,0:00:02.91,0:00:09.45,Original"));
        assert!(stacked.contains("Dialogue: 0,0:00:02.91,0:00:09.45,Traduccion"));
        #[cfg(feature = "japanese-dict")]
        assert!(stacked.contains("Dialogue: 0,0:00:02.91,0:00:09.45,Romaji"));

        let aligned_opts = RenderOptions {
            layout: RenderLayout::Aligned,
            speakers: true,
            ..stacked_opts
        };
        let aligned = render_ass(&[cue], &aligned_opts);
        assert!(aligned.contains(r"\an8\pos("));
        assert!(aligned.contains(r"\fs"));
        // Speaker 0 shade 0 (#FFC133 -> &H0033C1FF)
        assert!(aligned.contains("&H0033C1FF"));
    }

    #[test]
    fn aligned_layout_shrinks_wider_source_to_72_percent_floor() {
        let chunks = vec![AlignedChunk {
            source: "Supercalifragilisticexpialidocious".into(),
            reading: String::new(),
            target: "hi".into(),
            color: Some(0),
        }];
        let style = RenderStyle::default();
        let positioned = position_chunks(&chunks, &style, false);
        let orig = positioned.iter().find(|p| p.style == "Original").unwrap();
        assert!(
            orig.size < style.size_original && orig.size >= style.size_original * 0.72 - 0.1,
            "expected 72% floor shrink, got {}",
            orig.size
        );
    }

    #[test]
    fn srt_vtt_json_and_anki_tsv_exports_are_valid() {
        let cue = sample_ja_cue();
        let srt = render_srt(std::slice::from_ref(&cue), "ja", RomajiMode::Extra);
        assert!(srt.starts_with("1\n00:00:02,910 --> 00:00:09,450\n<i>地面に並んだ"));
        assert!(srt.contains("Do you know what these bumpy paving tiles"));

        let vtt = render_vtt(std::slice::from_ref(&cue), "ja", RomajiMode::Off);
        assert!(vtt.starts_with("WEBVTT\n\nSTYLE\n"));
        assert!(vtt.contains("::cue(.c0) { color: #FFAA55; }"));
        assert!(vtt.contains("::cue(.c7) { color: #80FFC0; }"));
        assert!(vtt.contains("<c.c0>Do you know</c>"));

        let list = CueList::new("ja", "en", vec![cue]);
        let json_str = render_json(&list).unwrap();
        let parsed: CueList = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed.cues.len(), 1);

        let entries = vec![VocabEntry {
            id: 1,
            job_id: Some("job1".into()),
            cue_id: Some(0),
            source_lang: "ja".into(),
            target_lang: "en".into(),
            surface: "デコボコ\t板".into(),
            lemma: "デコボコ板".into(),
            reading: "dekoboko ita".into(),
            pos: "noun".into(),
            contextual_meaning: "bumpy\npaving tile".into(),
            literal_meaning: "uneven board".into(),
            register: "neutral".into(),
            grammar_note: "onomatopoeia\tcompound".into(),
            context_src: "地面に並んだデコボコ板".into(),
            context_tgt: "bumpy tiles on the ground".into(),
            source_title: "Sample JP Demo!".into(),
            timestamp_sec: Some(2.91),
            created_at: Utc::now(),
        }];
        let tsv = render_anki_tsv(&entries);
        assert!(tsv.starts_with("#separator:tab\n#html:false\n"));
        let data_line = tsv.lines().last().unwrap();
        let cols: Vec<&str> = data_line.split('\t').collect();
        assert_eq!(cols.len(), 8, "expected 8 TSV columns: {cols:?}");
        assert_eq!(cols[0], "デコボコ 板");
        assert_eq!(cols[2], "bumpy paving tile");
        assert!(cols[7].contains("glossub lang::ja-en pos::noun sample-jp-demo"));
    }

    #[test]
    fn vtt_escapes_html_entities_and_music_cues_excluded_from_subtitle_exports() {
        let mut music_cue = sample_ja_cue();
        music_cue.add_flag("music");
        let mut html_cue = sample_ja_cue();
        html_cue.text = "A < B & C > D".into();
        html_cue.lexical_tokens = vec![
            "A".into(),
            "<".into(),
            "B".into(),
            "&".into(),
            "C".into(),
            ">".into(),
            "D".into(),
        ];
        html_cue.translation = "X < Y & Z".into();
        html_cue.groups.clear();

        let vtt = render_vtt(
            &[music_cue.clone(), html_cue.clone()],
            "en",
            RomajiMode::Off,
        );
        assert!(vtt.contains("<i>A &lt; B &amp; C &gt; D</i>"));
        assert!(vtt.contains("X &lt; Y &amp; Z"));
        // Music cue must be omitted (only 1 cue numbered "1")
        assert!(!vtt.contains("\n2\n"));

        let srt = render_srt(&[music_cue, html_cue], "en", RomajiMode::Off);
        assert!(!srt.contains("\n2\n"));
    }

    #[test]
    fn stacked_and_aligned_ass_respect_36_percent_height_cap_on_very_long_lines() {
        let mut long_cue = sample_ja_cue();
        long_cue.text = "非常に長い日本語の字幕テキストが画面の高さを超えないように自動縮小されることを検証するテスト文です。".repeat(4);
        long_cue.translation = "This is an extraordinarily long English subtitle translation that must wrap cleanly and scale down automatically so it never exceeds thirty-six percent of the video frame height. ".repeat(4);
        long_cue.groups.clear();

        let opts = RenderOptions {
            title: "Stress".into(),
            source_lang: "ja".into(),
            target_lang: "en".into(),
            layout: RenderLayout::Stacked,
            romaji: RomajiMode::Off,
            speakers: false,
            style: RenderStyle::default(),
        };
        let ass = render_ass(&[long_cue.clone()], &opts);
        // Should have scaled down font size with {\fs...}
        assert!(
            ass.contains(r"{\fs"),
            "expected font scaling in stacked ASS"
        );

        let chunks = build_chunks(&long_cue, "ja", RomajiMode::Off);
        let positioned = position_chunks(&chunks, &opts.style, false);
        assert!(!positioned.is_empty());
        let min_y = positioned.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        // Top of block must remain below ~60% of frame (36% max height + 40px margin)
        assert!(
            min_y >= 1080.0 * 0.55,
            "block overflowed 36% cap: min_y={min_y}"
        );
    }
}
