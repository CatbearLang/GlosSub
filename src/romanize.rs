//! Pure-Rust multi-script romanization and source tokenization with Unicode scalar char-offset spans.
//!
//! Supported scripts:
//! - Japanese (`ja`): Lindera IPADIC morphological segmentation + WanaKana Hepburn romaji,
//!   with particle pronunciation fixes (`は→wa`, `へ→e`, `を→o`), `私→watashi` override,
//!   and cross-token sokuon (`っ`/`ッ`) gemination.
//! - Chinese (`zh` / `yue`): Tone-marked Pinyin via `pinyin` crate with char-offset spans.
//! - Korean (`ko`): Hangul syllable Jamo decomposition (`0xAC00..=0xD7A3`) into official
//!   Revised Romanization with intervocalic liaison, nasalization, liquid assimilation, and aspiration.

use crate::models::{Cue, ReadingSpan, ShowBible};
use pinyin::ToPinyin;
use unicode_normalization::char::canonical_combining_class;

#[cfg(feature = "japanese-dict")]
use lindera::{dictionary::load_dictionary, mode::Mode, segmenter::Segmenter};
#[cfg(feature = "japanese-dict")]
use std::{borrow::Cow, sync::OnceLock};
#[cfg(feature = "japanese-dict")]
use wana_kana::ConvertJapanese;

/// Normalizes a BCP-47 / locale language tag to its 2-or-3-letter base code (e.g. `"ja-JP"` -> `"ja"`).
pub fn canonical_lang(lang: &str) -> String {
    lang.trim()
        .to_lowercase()
        .replace('_', "-")
        .split('-')
        .next()
        .unwrap_or("")
        .to_string()
}

/// True if the source language uses a non-Latin script supported for phonetic reading lines.
pub fn is_supported(lang: &str) -> bool {
    matches!(canonical_lang(lang).as_str(), "ja" | "zh" | "yue" | "ko")
}

/// True if a romanization backend is compiled and ready for `lang`.
pub fn available(lang: &str) -> bool {
    match canonical_lang(lang).as_str() {
        "ja" => {
            #[cfg(feature = "japanese-dict")]
            {
                ja_segmenter().is_some()
            }
            #[cfg(not(feature = "japanese-dict"))]
            {
                false
            }
        }
        "zh" | "yue" | "ko" => true,
        _ => false,
    }
}

#[cfg(feature = "japanese-dict")]
fn ja_segmenter() -> Option<&'static Segmenter> {
    static SEGMENTER: OnceLock<Option<Segmenter>> = OnceLock::new();
    SEGMENTER
        .get_or_init(|| match load_dictionary("embedded://ipadic") {
            Ok(dict) => Some(Segmenter::new(Mode::Normal, dict, None)),
            Err(err) => {
                tracing::warn!(error = %err, "failed to load embedded IPADIC dictionary");
                None
            }
        })
        .as_ref()
}

/// Joins a slice of [`ReadingSpan`]s respecting each span's `space` flag.
pub fn join_reading_spans(spans: &[ReadingSpan]) -> String {
    let mut out = String::new();
    for (idx, span) in spans.iter().enumerate() {
        if idx > 0 && spans[idx - 1].space && !out.ends_with(' ') && !span.text.starts_with(' ') {
            out.push(' ');
        }
        out.push_str(&span.text);
    }
    out.trim().to_string()
}

/// Capitalizes the first alphabetic character in a reading string if requested.
fn capitalize_first(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut done = false;
    for ch in text.chars() {
        if !done && ch.is_alphabetic() {
            for up in ch.to_uppercase() {
                out.push(up);
            }
            done = true;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Converts `text` into a phonetic reading string (`romaji`, `pinyin`, or Korean RR).
///
/// Never returns an empty string for non-empty input; returns `text` unchanged when `lang`
/// is unsupported or no backend is available.
pub fn to_reading(text: &str, lang: &str, capitalize: bool) -> String {
    if text.trim().is_empty() || !available(lang) {
        return text.to_string();
    }
    let spans = reading_spans(text, lang);
    if spans.is_empty() {
        return text.to_string();
    }
    let joined = join_reading_spans(&spans);
    if joined.is_empty() {
        return text.to_string();
    }
    if capitalize {
        capitalize_first(&joined)
    } else {
        joined
    }
}

/// Convenience wrapper for sentence-cased phonetic reading.
pub fn to_romaji(text: &str, lang: &str) -> String {
    to_reading(text, lang, true)
}

/// Produces phonetic [`ReadingSpan`]s keyed by **Unicode scalar character offsets** into `text`.
///
/// Guaranteed invariants for every returned span:
/// - `span.start < span.end <= text.chars().count()`
/// - Spans are strictly non-overlapping and ordered ascending by `start`.
/// - `!span.text.is_empty()`
pub fn reading_spans(text: &str, lang: &str) -> Vec<ReadingSpan> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    match canonical_lang(lang).as_str() {
        "ja" => ja_reading_spans(text),
        "zh" | "yue" => zh_reading_spans(text),
        "ko" => ko_reading_spans(text),
        _ => Vec::new(),
    }
}

/// Populates `cue.reading` and `cue.reading_spans` for all cues in-place.
pub fn populate_readings(cues: &mut [Cue], source_lang: &str) {
    let can_romanize = available(source_lang);
    for cue in cues.iter_mut() {
        if !can_romanize || cue.text.trim().is_empty() {
            cue.reading = None;
            cue.reading_spans.clear();
            continue;
        }
        let spans = reading_spans(&cue.text, source_lang);
        if !spans.is_empty() {
            let joined = capitalize_first(&join_reading_spans(&spans));
            cue.reading = if joined.is_empty() {
                None
            } else {
                Some(joined)
            };
            cue.reading_spans = spans;
        } else {
            let fallback = to_reading(&cue.text, source_lang, true);
            cue.reading = if !fallback.is_empty() && fallback != cue.text {
                Some(fallback)
            } else {
                None
            };
            cue.reading_spans.clear();
        }
    }
}

/// Tokenizes source text into alignment-ready address units (each token occurs verbatim in `text`).
///
/// - Japanese (`ja`): Lindera IPADIC morphological tokenization (whole words/morphemes, NOT per-char).
/// - Chinese (`zh` / `yue`): Embedded Latin/digit runs intact + individual Hanzi/punctuation units
///   (combining marks merged onto their base).
/// - Korean (`ko`) & all spaced languages (`en, es, fr, de, pt, it, ru`): whitespace-separated units
///   (preserving Korean eojeol boundaries).
pub fn tokenize_source(text: &str, lang: &str) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    match canonical_lang(lang).as_str() {
        "ja" => tokenize_japanese(text),
        "zh" | "yue" => tokenize_dense_fallback(text),
        _ => text.split_whitespace().map(ToString::to_string).collect(),
    }
}

fn tokenize_japanese(text: &str) -> Vec<String> {
    #[cfg(feature = "japanese-dict")]
    if let Some(segmenter) = ja_segmenter()
        && let Ok(tokens) = segmenter.segment(Cow::Borrowed(text))
    {
        let mut out: Vec<String> = Vec::with_capacity(tokens.len());
        for tok in tokens {
            let surface = tok.surface.as_ref().trim();
            if surface.is_empty() {
                continue;
            }
            if let Some(first) = surface.chars().next()
                && !out.is_empty()
                && (canonical_combining_class(first) != 0
                    || matches!(first, '\u{FE0E}' | '\u{FE0F}'))
            {
                if let Some(last) = out.last_mut() {
                    last.push_str(surface);
                }
            } else {
                out.push(surface.to_string());
            }
        }
        if !out.is_empty() {
            return out;
        }
    }
    tokenize_dense_fallback(text)
}

fn tokenize_dense_fallback(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < chars.len() {
                let c = chars[i];
                let is_contraction = matches!(c, '\'' | '’')
                    && i + 1 < chars.len()
                    && chars[i + 1].is_ascii_alphanumeric();
                if c.is_ascii_alphanumeric() || is_contraction {
                    i += 1;
                } else {
                    break;
                }
            }
            tokens.push(chars[start..i].iter().collect());
            continue;
        }
        if !tokens.is_empty()
            && (canonical_combining_class(ch) != 0 || matches!(ch, '\u{FE0E}' | '\u{FE0F}'))
        {
            if let Some(last) = tokens.last_mut() {
                last.push(ch);
            }
        } else {
            tokens.push(ch.to_string());
        }
        i += 1;
    }
    tokens
}

// ===========================================================================
// Japanese Romanization (Lindera IPADIC + WanaKana)
// ===========================================================================

fn map_cjk_punctuation(ch: char) -> Option<&'static str> {
    match ch {
        '。' | '．' => Some("."),
        '、' | '，' => Some(","),
        '！' => Some("!"),
        '？' => Some("?"),
        '：' => Some(":"),
        '；' => Some(";"),
        '（' | '【' | '［' => Some("("),
        '）' | '】' | '］' => Some(")"),
        '「' | '『' | '“' => Some("\""),
        '」' | '』' | '”' => Some("\""),
        '…' => Some("..."),
        '・' => Some(" "),
        '〜' | '～' => Some("~"),
        _ => None,
    }
}

fn is_closing_punct(s: &str) -> bool {
    matches!(
        s,
        "." | ","
            | "!"
            | "?"
            | ":"
            | ";"
            | ")"
            | "]"
            | "}"
            | "..."
            | "~"
            | "。"
            | "、"
            | "！"
            | "？"
            | "」"
            | "』"
            | "）"
            | "】"
            | "”"
            | "’"
    )
}

fn is_opening_punct(s: &str) -> bool {
    matches!(s, "(" | "[" | "{" | "「" | "『" | "（" | "【" | "“" | "‘")
}

#[cfg(feature = "japanese-dict")]
struct JaRawToken {
    surface: String,
    pos: String,
    pos_sub: String,
    romaji: String,
    start: usize,
    end: usize,
    is_punct: bool,
    ends_sokuon: bool,
    uncertain: bool,
}

#[cfg(feature = "japanese-dict")]
fn contains_kanji(s: &str) -> bool {
    s.chars().any(|c| {
        let u = c as u32;
        (0x4E00..=0x9FFF).contains(&u) || (0x3400..=0x4DBF).contains(&u)
    })
}

#[cfg(feature = "japanese-dict")]
fn katakana_to_hepburn(kana: &str) -> String {
    // Handle Katakana prolonged sound mark `ー` cleanly by elongating the previous vowel
    // instead of emitting literal dashes like `ko-hi-`.
    let raw = kana.to_romaji();
    let mut out = String::with_capacity(raw.len());
    let mut prev_vowel: Option<char> = None;
    for ch in raw.chars() {
        if ch == '-' {
            if let Some(v) = prev_vowel {
                out.push(v);
            } else {
                out.push('-');
            }
        } else {
            out.push(ch);
            let low = ch.to_ascii_lowercase();
            if matches!(low, 'a' | 'e' | 'i' | 'o' | 'u') {
                prev_vowel = Some(low);
            } else if !ch.is_ascii_alphabetic() {
                prev_vowel = None;
            }
        }
    }
    out
}

#[cfg(feature = "japanese-dict")]
fn ja_reading_spans(text: &str) -> Vec<ReadingSpan> {
    let Some(segmenter) = ja_segmenter() else {
        return Vec::new();
    };
    let Ok(mut tokens) = segmenter.segment(Cow::Borrowed(text)) else {
        return Vec::new();
    };

    // Build byte-offset -> char-offset table so Lindera's byte offsets map 1:1 to Unicode scalars.
    let mut byte_to_char: Vec<(usize, usize)> = text
        .char_indices()
        .enumerate()
        .map(|(ci, (bi, _))| (bi, ci))
        .collect();
    let total_chars = byte_to_char.len();
    byte_to_char.push((text.len(), total_chars));

    let lookup_char = |byte_idx: usize| -> Option<usize> {
        byte_to_char
            .binary_search_by_key(&byte_idx, |&(b, _)| b)
            .ok()
            .map(|pos| byte_to_char[pos].1)
    };

    let mut raw_tokens: Vec<JaRawToken> = Vec::with_capacity(tokens.len());

    for tok in tokens.iter_mut() {
        let surface = tok.surface.as_ref().to_string();
        let Some(start) = lookup_char(tok.byte_start) else {
            continue;
        };
        let Some(end) = lookup_char(tok.byte_end) else {
            continue;
        };
        if start >= end || surface.trim().is_empty() {
            continue;
        }

        let pos = tok.get_detail(0).unwrap_or("").to_string();
        let pos_sub = tok.get_detail(1).unwrap_or("").to_string();
        let pos_sub2 = tok.get_detail(2).unwrap_or("").to_string();
        let detail_reading = tok.get_detail(7).unwrap_or("").to_string();
        let detail_pron = tok.get_detail(8).unwrap_or("").to_string();
        // Japanese kanji personal names have notoriously ambiguous nanori readings in static
        // dictionaries. Flag them as uncertain unless later confirmed by context.
        let uncertain = pos == "名詞"
            && pos_sub == "固有名詞"
            && pos_sub2 == "人名"
            && contains_kanji(&surface);

        let is_punct = pos == "記号"
            || surface.chars().all(|c| {
                map_cjk_punctuation(c).is_some()
                    || c.is_ascii_punctuation()
                    || matches!(c, '「' | '」' | '『' | '』' | '（' | '）' | '【' | '】')
            });

        // Determine romanized text with exact particle and dialogue overrides.
        let (reading_kana, mut romaji) = if is_punct {
            let mapped: String = surface
                .chars()
                .map(|c| {
                    map_cjk_punctuation(c)
                        .map(ToString::to_string)
                        .unwrap_or_else(|| c.to_string())
                })
                .collect();
            (String::new(), mapped.trim().to_string())
        } else if surface == "私" {
            // IPADIC citation reading is formal "ワタクシ"; spoken Japanese overwhelmingly says "watashi".
            ("ワタシ".to_string(), "watashi".to_string())
        } else if pos == "助詞" && surface == "は" {
            ("ワ".to_string(), "wa".to_string())
        } else if pos == "助詞" && surface == "へ" {
            ("エ".to_string(), "e".to_string())
        } else if pos == "助詞" && surface == "を" {
            ("オ".to_string(), "o".to_string())
        } else if surface == "こんにちは" || surface == "今日は" && pos == "感動詞" {
            ("コンニチワ".to_string(), "konnichiwa".to_string())
        } else if surface == "こんばんは" || surface == "今晩は" && pos == "感動詞" {
            ("コンバンワ".to_string(), "konbanwa".to_string())
        } else if surface.is_ascii() {
            (String::new(), surface.clone())
        } else {
            // Prefer IPADIC reading (index 7); for greetings/interjections where pron (index 8)
            // handles final `は→ワ`, use detail_pron if it only differs in final ワ.
            let kana = if !detail_reading.is_empty() && detail_reading != "*" {
                if detail_reading.ends_with('ハ') && detail_pron.ends_with('ワ') {
                    detail_pron.clone()
                } else {
                    detail_reading.clone()
                }
            } else {
                surface.clone()
            };
            let trimmed_kana = kana.trim_end_matches(['ッ', 'っ']);
            let rom = katakana_to_hepburn(trimmed_kana);
            (kana, rom)
        };

        let ends_sokuon =
            !is_punct && (reading_kana.ends_with('ッ') || surface.ends_with(['っ', 'ッ']));
        if romaji.is_empty() && !ends_sokuon {
            // Fallback for any unknown symbol/word
            romaji = surface.clone();
        }

        raw_tokens.push(JaRawToken {
            surface,
            pos,
            pos_sub,
            romaji,
            start,
            end,
            is_punct,
            ends_sokuon,
            uncertain,
        });
    }

    // Cross-token sokuon gemination (`知っ` + `て` -> `shit` + `te`, `行っ` + `た` -> `it` + `ta`)
    // and natural inter-morpheme spacing.
    let len = raw_tokens.len();
    let mut spans: Vec<ReadingSpan> = Vec::with_capacity(len);

    for i in 0..len {
        let mut text_out = raw_tokens[i].romaji.clone();
        let mut space_after = true;

        if raw_tokens[i].ends_sokuon {
            if let Some(next) = raw_tokens.get(i + 1) {
                let next_low = next.romaji.to_ascii_lowercase();
                if next_low.starts_with("ch") {
                    text_out.push('t');
                    space_after = false;
                } else if let Some(first) = next_low.chars().next()
                    && first.is_ascii_alphabetic()
                    && !matches!(first, 'a' | 'e' | 'i' | 'o' | 'u')
                {
                    text_out.push(first);
                    space_after = false;
                } else {
                    text_out.push('\'');
                }
            } else {
                text_out.push('\'');
            }
        }

        if raw_tokens[i].is_punct {
            if is_opening_punct(&raw_tokens[i].surface) || is_opening_punct(&text_out) {
                space_after = false;
            }
            if (is_closing_punct(&raw_tokens[i].surface) || is_closing_punct(&text_out))
                && let Some(prev) = spans.last_mut()
            {
                prev.space = false;
            }
        }

        // Attach verb/adjective inflectional connectors (`て`/`で`, `た`/`だ`, `ない`, `ます`, `接尾`)
        // seamlessly to the preceding stem when appropriate.
        if let Some(next) = raw_tokens.get(i + 1) {
            let attach_next = (next.is_punct
                && (is_closing_punct(&next.surface) || is_closing_punct(&next.romaji)))
                || (next.pos_sub == "接続助詞" && matches!(next.surface.as_str(), "て" | "で"))
                || (next.pos == "助動詞"
                    && !matches!(
                        next.surface.as_str(),
                        "です" | "だ" | "だろ" | "だろう" | "でしょ" | "でしょう"
                    ))
                || (next.pos_sub == "接尾"
                    && !matches!(
                        next.surface.as_str(),
                        "さん" | "ちゃん" | "くん" | "様" | "さま"
                    ))
                || raw_tokens[i].pos == "接頭詞";
            if attach_next {
                space_after = false;
            }
        }

        if i + 1 == len {
            space_after = false;
        }

        if text_out.is_empty() {
            continue;
        }

        spans.push(ReadingSpan {
            text: text_out,
            start: raw_tokens[i].start,
            end: raw_tokens[i].end,
            space: space_after,
            uncertain: raw_tokens[i].uncertain,
        });
    }

    spans
}

#[cfg(not(feature = "japanese-dict"))]
fn ja_reading_spans(_text: &str) -> Vec<ReadingSpan> {
    Vec::new()
}

// ===========================================================================
// Chinese Pinyin (pinyin 0.11 crate)
// ===========================================================================

fn zh_reading_spans(text: &str) -> Vec<ReadingSpan> {
    let chars: Vec<char> = text.chars().collect();
    let mut spans: Vec<ReadingSpan> = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            if let Some(prev) = spans.last_mut() {
                prev.space = true;
            }
            i += 1;
            continue;
        }

        if let Some(py) = ch.to_pinyin() {
            spans.push(ReadingSpan {
                text: py.with_tone().to_string(),
                start: i,
                end: i + 1,
                space: true,
                uncertain: false,
            });
            i += 1;
            continue;
        }

        if ch.is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i].is_ascii_alphanumeric() {
                i += 1;
            }
            spans.push(ReadingSpan {
                text: chars[start..i].iter().collect(),
                start,
                end: i,
                space: true,
                uncertain: false,
            });
            continue;
        }

        let mapped = map_cjk_punctuation(ch)
            .map(ToString::to_string)
            .unwrap_or_else(|| ch.to_string());
        let trimmed = mapped.trim().to_string();
        if !trimmed.is_empty() {
            let closing = is_closing_punct(&ch.to_string()) || is_closing_punct(&trimmed);
            let opening = is_opening_punct(&ch.to_string()) || is_opening_punct(&trimmed);
            if closing && let Some(prev) = spans.last_mut() {
                prev.space = false;
            }
            spans.push(ReadingSpan {
                text: trimmed,
                start: i,
                end: i + 1,
                space: !opening,
                uncertain: false,
            });
        }
        i += 1;
    }

    if let Some(last) = spans.last_mut() {
        last.space = false;
    }
    spans
}

// ===========================================================================
// Korean Revised Romanization (Pure-Rust Hangul Jamo Decomposition)
// ===========================================================================

const HANGUL_BASE: u32 = 0xAC00;
const HANGUL_END: u32 = 0xD7A3;

const KO_INITIALS: [&str; 19] = [
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p",
    "h",
];

const KO_MEDIALS: [&str; 21] = [
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we",
    "wi", "yu", "eu", "ui", "i",
];

const KO_FINALS: [&str; 28] = [
    "", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "p", "l", "l", "p", "l", "m", "p", "p",
    "t", "t", "ng", "t", "t", "k", "t", "p", "t",
];

#[derive(Clone, Copy)]
struct HangulSyllable {
    initial: usize,
    medial: usize,
    final_c: usize,
}

fn decompose_hangul(ch: char) -> Option<HangulSyllable> {
    let cp = ch as u32;
    if !(HANGUL_BASE..=HANGUL_END).contains(&cp) {
        return None;
    }
    let idx = cp - HANGUL_BASE;
    Some(HangulSyllable {
        initial: (idx / 588) as usize,
        medial: ((idx % 588) / 28) as usize,
        final_c: (idx % 28) as usize,
    })
}

/// Romanizes a contiguous run of Hangul syllables (an eojeol or Hangul word) using
/// official Revised Romanization with intervocalic liaison, nasalization, liquid
/// assimilation, palatalization, and aspiration.
fn romanize_hangul_run(syllables: &[HangulSyllable]) -> String {
    let mut out = String::new();
    let n = syllables.len();
    let mut carry_onset: Option<&'static str> = None;

    for i in 0..n {
        let cur = syllables[i];
        let next = syllables.get(i + 1).copied();

        // 1. Onset
        let onset = if let Some(carried) = carry_onset.take() {
            carried
        } else {
            KO_INITIALS[cur.initial]
        };
        out.push_str(onset);

        // 2. Vowel
        out.push_str(KO_MEDIALS[cur.medial]);

        // 3. Coda + phonological interactions with following syllable inside the same run
        if cur.final_c == 0 {
            continue;
        }

        let Some(nxt) = next else {
            out.push_str(KO_FINALS[cur.final_c]);
            continue;
        };

        // Case A: Liaison before vowel-initial syllable (ㅇ = index 11)
        if nxt.initial == 11 {
            let next_is_i_or_y = matches!(nxt.medial, 2 | 3 | 6 | 7 | 12 | 17 | 20);
            match cur.final_c {
                1 => carry_onset = Some("g"),
                2 => carry_onset = Some("kk"),
                3 => {
                    out.push('k');
                    carry_onset = Some("s");
                }
                4 => carry_onset = Some("n"),
                5 => {
                    out.push('n');
                    carry_onset = Some("j");
                }
                6 => carry_onset = Some("n"),
                7 => carry_onset = Some(if next_is_i_or_y { "j" } else { "d" }),
                8 => carry_onset = Some("r"),
                9 => {
                    out.push('l');
                    carry_onset = Some("g");
                }
                10 => {
                    out.push('l');
                    carry_onset = Some("m");
                }
                11 => {
                    out.push('l');
                    carry_onset = Some("b");
                }
                12 => {
                    out.push('l');
                    carry_onset = Some("s");
                }
                13 => {
                    out.push('l');
                    carry_onset = Some("t");
                }
                14 => {
                    out.push('l');
                    carry_onset = Some("p");
                }
                15 => carry_onset = Some("r"),
                16 => carry_onset = Some("m"),
                17 => carry_onset = Some("b"),
                18 => {
                    out.push('p');
                    carry_onset = Some("s");
                }
                19 => carry_onset = Some("s"),
                20 => carry_onset = Some("ss"),
                21 => {
                    // ㅇ coda stays `ng`, does not liaise
                    out.push_str("ng");
                }
                22 => carry_onset = Some("j"),
                23 => carry_onset = Some("ch"),
                24 => carry_onset = Some("k"),
                25 => carry_onset = Some(if next_is_i_or_y { "ch" } else { "t" }),
                26 => carry_onset = Some("p"),
                27 => {
                    // ㅎ silent before vowel (`좋아` -> `joa`)
                }
                _ => out.push_str(KO_FINALS[cur.final_c]),
            }
            continue;
        }

        // Case B: Nasalization before ㄴ(2) or ㅁ(6) (`합니다` -> `hamnida`, `한국말` -> `hangungmal`)
        if matches!(nxt.initial, 2 | 6) {
            match cur.final_c {
                1 | 2 | 3 | 9 | 24 => {
                    out.push_str("ng");
                    continue;
                }
                7 | 19 | 20 | 22 | 23 | 25 | 27 => {
                    out.push('n');
                    continue;
                }
                11 | 14 | 17 | 18 | 26 => {
                    out.push('m');
                    continue;
                }
                8 if nxt.initial == 2 => {
                    // ㄹ + ㄴ -> l + l (`설날` -> `seollal`)
                    out.push('l');
                    carry_onset = Some("l");
                    continue;
                }
                _ => {}
            }
        }

        // Case C: Liquid assimilation with ㄹ(5)
        if nxt.initial == 5 {
            match cur.final_c {
                4 | 8 => {
                    // ㄴ+ㄹ or ㄹ+ㄹ -> l + l (`신라` -> `silla`)
                    out.push('l');
                    carry_onset = Some("l");
                    continue;
                }
                16 | 21 => {
                    // ㅁ/ㅇ + ㄹ -> m/ng + n (`종로` -> `jongno`)
                    out.push_str(KO_FINALS[cur.final_c]);
                    carry_onset = Some("n");
                    continue;
                }
                _ => {}
            }
        }

        // Case D: Aspiration with ㅎ(18) in coda or onset
        if cur.final_c == 27 || cur.final_c == 6 || cur.final_c == 15 {
            let prefix = match cur.final_c {
                6 => "n",
                15 => "l",
                _ => "",
            };
            match nxt.initial {
                0 => {
                    out.push_str(prefix);
                    carry_onset = Some("k");
                    continue;
                }
                3 => {
                    out.push_str(prefix);
                    carry_onset = Some("t");
                    continue;
                }
                7 => {
                    out.push_str(prefix);
                    carry_onset = Some("p");
                    continue;
                }
                12 => {
                    out.push_str(prefix);
                    carry_onset = Some("ch");
                    continue;
                }
                _ => {}
            }
        }
        if nxt.initial == 18 {
            match cur.final_c {
                1 | 24 => {
                    carry_onset = Some("k");
                    continue;
                }
                7 | 25 => {
                    carry_onset = Some("t");
                    continue;
                }
                17 | 26 => {
                    carry_onset = Some("p");
                    continue;
                }
                22 | 23 => {
                    carry_onset = Some("ch");
                    continue;
                }
                _ => {}
            }
        }

        // Default coda
        out.push_str(KO_FINALS[cur.final_c]);
    }

    out
}

fn ko_reading_spans(text: &str) -> Vec<ReadingSpan> {
    let chars: Vec<char> = text.chars().collect();
    let mut spans: Vec<ReadingSpan> = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            if let Some(prev) = spans.last_mut() {
                prev.space = true;
            }
            i += 1;
            continue;
        }

        if decompose_hangul(ch).is_some() {
            let start = i;
            let mut syls = Vec::new();
            while i < chars.len() {
                if let Some(s) = decompose_hangul(chars[i]) {
                    syls.push(s);
                    i += 1;
                } else {
                    break;
                }
            }
            let rom = romanize_hangul_run(&syls);
            let space_after = i < chars.len() && chars[i].is_whitespace();
            spans.push(ReadingSpan {
                text: rom,
                start,
                end: i,
                space: space_after,
                uncertain: false,
            });
            continue;
        }

        if ch.is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let space_after = i < chars.len() && chars[i].is_whitespace();
            spans.push(ReadingSpan {
                text: chars[start..i].iter().collect(),
                start,
                end: i,
                space: space_after,
                uncertain: false,
            });
            continue;
        }

        let mapped = map_cjk_punctuation(ch)
            .map(ToString::to_string)
            .unwrap_or_else(|| ch.to_string());
        let trimmed = mapped.trim().to_string();
        if !trimmed.is_empty() {
            let closing = is_closing_punct(&ch.to_string()) || is_closing_punct(&trimmed);
            let opening = is_opening_punct(&ch.to_string()) || is_opening_punct(&trimmed);
            if closing && let Some(prev) = spans.last_mut() {
                prev.space = false;
            }
            let space_after = !opening && i + 1 < chars.len() && chars[i + 1].is_whitespace();
            spans.push(ReadingSpan {
                text: trimmed,
                start: i,
                end: i + 1,
                space: space_after,
                uncertain: false,
            });
        }
        i += 1;
    }

    if let Some(last) = spans.last_mut() {
        last.space = false;
    }
    spans
}

/// Refines ambiguous Japanese kanji personal-name readings using contextual Latin spellings
/// from the episode's `ShowBible` (characters/glossary) or aligned translation fragments,
/// without hardcoding any specific person's name.
pub fn refine_readings_from_context(
    cues: &mut [Cue],
    source_lang: &str,
    bible: Option<&ShowBible>,
) {
    if canonical_lang(source_lang) != "ja" {
        return;
    }

    let mut name_pairs: Vec<(String, String)> = Vec::new();
    if let Some(b) = bible {
        for ch in &b.characters {
            push_contextual_name_pair(&mut name_pairs, &ch.name_src, &ch.name_tgt);
        }
        for term in &b.glossary {
            push_contextual_name_pair(&mut name_pairs, &term.src, &term.tgt);
        }
    }
    name_pairs.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));

    for cue in cues.iter_mut() {
        if cue.reading_spans.is_empty() || cue.text.trim().is_empty() {
            continue;
        }
        let mut modified = false;

        for (src_name, tgt_latin) in &name_pairs {
            if apply_contextual_name_to_cue(cue, src_name, tgt_latin) {
                modified = true;
            }
        }

        let aligned_candidates = extract_aligned_name_candidates(cue);
        for (src_slice, tgt_latin) in aligned_candidates {
            if apply_contextual_name_to_cue(cue, &src_slice, &tgt_latin) {
                modified = true;
            }
        }

        if modified {
            let joined = capitalize_first(&join_reading_spans(&cue.reading_spans));
            if !joined.is_empty() {
                cue.reading = Some(joined);
            }
        }

        if cue.reading_spans.iter().any(|sp| sp.uncertain) {
            cue.add_flag("uncertain_reading");
        } else {
            cue.flags.retain(|f| f != "uncertain_reading");
        }
    }
}

fn push_contextual_name_pair(out: &mut Vec<(String, String)>, src: &str, tgt: &str) {
    let s = src.trim();
    let t = tgt.trim();
    if s.is_empty() || t.is_empty() {
        return;
    }
    let has_cjk = s
        .chars()
        .any(|c| matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x9FFF));
    let latin_words = extract_latin_name_words(t);
    if has_cjk && !latin_words.is_empty() {
        let normalized = latin_words.join(" ");
        if !out.iter().any(|(es, _)| es == s) {
            out.push((s.to_string(), normalized));
        }
    }
}

fn extract_latin_name_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for raw in text.split_whitespace() {
        let cleaned = raw.trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'');
        if cleaned.is_empty() {
            continue;
        }
        if cleaned.chars().all(|c| {
            c.is_ascii_alphabetic()
                || matches!(
                    c,
                    '-' | '\'' | 'ā' | 'ī' | 'ū' | 'ē' | 'ō' | 'Ā' | 'Ī' | 'Ū' | 'Ē' | 'Ō'
                )
        }) {
            words.push(cleaned.to_string());
        }
    }
    words
}

fn extract_aligned_name_candidates(cue: &Cue) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if !cue.reading_spans.iter().any(|sp| sp.uncertain) || cue.groups.is_empty() {
        return out;
    }
    // Contiguous runs of uncertain personal-name spans, as (start, end, span count).
    // Only these may take the aligned spelling: any capitalized target word can open a
    // sentence (`ようこそ` -> "Bienvenido"), so it says nothing about the rest of the line.
    let chars: Vec<char> = cue.text.chars().collect();
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for sp in cue.reading_spans.iter().filter(|sp| sp.uncertain) {
        match runs.last_mut() {
            Some(run) if run.1 == sp.start => {
                run.1 = sp.end;
                run.2 += 1;
            }
            _ => runs.push((sp.start, sp.end, 1)),
        }
    }
    let tokens = cue.token_texts();
    for g in &cue.groups {
        let joined_src: String = g
            .src
            .iter()
            .filter_map(|&idx| tokens.get(idx).copied())
            .collect();
        let words = extract_latin_name_words(&g.tgt);
        if words.is_empty()
            || !words
                .iter()
                .all(|w| w.chars().next().is_some_and(|c| c.is_uppercase()))
        {
            continue;
        }
        for &(start, end, count) in &runs {
            let Some(name) = chars.get(start..end) else {
                continue;
            };
            let name: String = name.iter().collect();
            if count == words.len() && joined_src.contains(&name) {
                out.push((name, words.join(" ")));
            }
        }
    }
    out
}

fn apply_contextual_name_to_cue(cue: &mut Cue, src_name: &str, tgt_latin: &str) -> bool {
    let chars: Vec<char> = cue.text.chars().collect();
    let needle: Vec<char> = src_name.chars().collect();
    if needle.is_empty() || needle.len() > chars.len() {
        return false;
    }
    let latin_words: Vec<String> = extract_latin_name_words(tgt_latin)
        .into_iter()
        .map(|w| w.to_ascii_lowercase())
        .collect();
    if latin_words.is_empty() {
        return false;
    }

    let mut changed = false;
    let mut pos = 0usize;
    while pos + needle.len() <= chars.len() {
        if chars[pos..pos + needle.len()] == needle[..] {
            let match_start = pos;
            let match_end = pos + needle.len();
            let covered: Vec<usize> = cue
                .reading_spans
                .iter()
                .enumerate()
                .filter(|(_, sp)| sp.start >= match_start && sp.end <= match_end)
                .map(|(i, _)| i)
                .collect();

            if !covered.is_empty()
                && cue.reading_spans[covered[0]].start == match_start
                && cue.reading_spans[*covered.last().unwrap()].end == match_end
            {
                if covered.len() == latin_words.len() {
                    let direct_matches = covered
                        .iter()
                        .zip(latin_words.iter())
                        .filter(|&(&si, lw)| cue.reading_spans[si].text.eq_ignore_ascii_case(lw))
                        .count();
                    let rev_matches = covered
                        .iter()
                        .zip(latin_words.iter().rev())
                        .filter(|&(&si, lw)| cue.reading_spans[si].text.eq_ignore_ascii_case(lw))
                        .count();

                    let ordered: Vec<String> = if covered.len() == 2 && rev_matches > direct_matches
                    {
                        latin_words.iter().rev().cloned().collect()
                    } else {
                        latin_words.clone()
                    };

                    for (&si, replacement) in covered.iter().zip(ordered.iter()) {
                        if !cue.reading_spans[si].text.eq_ignore_ascii_case(replacement)
                            || cue.reading_spans[si].uncertain
                        {
                            cue.reading_spans[si].text = replacement.clone();
                            cue.reading_spans[si].uncertain = false;
                            changed = true;
                        }
                    }
                } else {
                    let first = covered[0];
                    let last = *covered.last().unwrap();
                    let space_after = cue.reading_spans[last].space;
                    let replacement = ReadingSpan {
                        text: latin_words.join(" "),
                        start: match_start,
                        end: match_end,
                        space: space_after,
                        uncertain: false,
                    };
                    cue.reading_spans.splice(first..=last, [replacement]);
                    changed = true;
                }
            }
            pos = match_end;
        } else {
            pos += 1;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Cue;

    fn sample_cue(text: &str) -> Cue {
        Cue {
            id: 0,
            start: 0.0,
            end: 2.0,
            text: text.to_string(),
            translation: String::new(),
            reading: None,
            reading_spans: Vec::new(),
            words: Vec::new(),
            lexical_tokens: Vec::new(),
            groups: Vec::new(),
            alignment_coverage: None,
            note: None,
            speaker: None,
            sentence_id: None,
            flags: Vec::new(),
        }
    }

    #[cfg(feature = "japanese-dict")]
    #[test]
    fn ja_particles_watashi_and_char_offsets() {
        let text = "私は学校へ本を読む。";
        let spans = reading_spans(text, "ja");
        assert!(!spans.is_empty());
        let chars: Vec<char> = text.chars().collect();
        let mut prev_end = 0;
        for sp in &spans {
            assert!(
                sp.start >= prev_end && sp.start < sp.end && sp.end <= chars.len(),
                "invalid span: {sp:?}"
            );
            prev_end = sp.end;
        }
        let joined = to_reading(text, "ja", false);
        assert!(joined.contains("watashi"), "expected watashi in {joined:?}");
        assert!(
            joined.contains(" wa "),
            "expected particle wa in {joined:?}"
        );
        assert!(joined.contains(" e "), "expected particle e in {joined:?}");
        assert!(joined.contains(" o "), "expected particle o in {joined:?}");
        assert!(joined.ends_with('.'), "expected period in {joined:?}");

        // Non-particle は stays `ha`, greeting こんにちは reads `konnichiwa`
        let flower = to_reading("花は綺麗", "ja", false);
        assert!(flower.starts_with("hana wa"), "got {flower:?}");
        let greet = to_reading("こんにちは", "ja", false);
        assert_eq!(greet, "konnichiwa");
    }

    #[test]
    fn tokenize_source_handles_all_scripts() {
        let zh = tokenize_source("2026年AI模型", "zh");
        assert_eq!(zh, vec!["2026", "年", "AI", "模", "型"]);

        let ko = tokenize_source("저는 한국어를 배워요", "ko");
        assert_eq!(ko, vec!["저는", "한국어를", "배워요"]);

        let es = tokenize_source("¡Hola, mundo!", "es");
        assert_eq!(es, vec!["¡Hola,", "mundo!"]);
    }

    #[cfg(feature = "japanese-dict")]
    #[test]
    fn ja_sokuon_gemination_and_morphological_tokenize() {
        let text = "地面に並んだデコボコ板の意味知っていますか";
        let tokens = tokenize_source(text, "ja");
        // Must be morphological tokens (far fewer than the 21 individual characters)
        assert!(tokens.len() < text.chars().count(), "tokens={tokens:?}");
        assert!(tokens.contains(&"地面".to_string()), "tokens={tokens:?}");
        assert!(tokens.contains(&"意味".to_string()), "tokens={tokens:?}");

        let rom = to_reading(text, "ja", false);
        assert!(
            rom.contains("shitte"),
            "expected geminated 'shitte' in {rom:?}"
        );
    }

    #[test]
    fn zh_pinyin_tone_marks_and_offsets() {
        let text = "你好，世界！";
        let spans = reading_spans(text, "zh");
        assert_eq!(spans[0].text, "nǐ");
        assert_eq!((spans[0].start, spans[0].end), (0, 1));
        assert_eq!(spans[1].text, "hǎo");
        assert_eq!((spans[1].start, spans[1].end), (1, 2));
        assert_eq!(spans[2].text, ",");
        assert!(!spans[1].space, "comma attaches without leading space");

        let joined = to_reading(text, "zh", false);
        assert_eq!(joined, "nǐ hǎo, shì jiè!");
    }

    #[test]
    fn ko_revised_romanization_liaison_and_nasalization() {
        assert_eq!(to_reading("안녕하세요", "ko", false), "annyeonghaseyo");
        assert_eq!(to_reading("감사합니다", "ko", false), "gamsahamnida");
        assert_eq!(to_reading("한국어", "ko", false), "hangugeo");
        assert_eq!(to_reading("좋아", "ko", false), "joa");
        assert_eq!(to_reading("설날", "ko", false), "seollal");

        let text = "한국어 공부";
        let spans = reading_spans(text, "ko");
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].start, spans[0].end, spans[0].space), (0, 3, true));
        assert_eq!(
            (spans[1].start, spans[1].end, spans[1].space),
            (4, 6, false)
        );
        assert_eq!(to_reading(text, "ko", true), "Hangugeo gongbu");
    }

    #[test]
    fn populate_readings_handles_cjk_and_latin() {
        let mut ko_cues = vec![sample_cue("안녕하세요!")];
        populate_readings(&mut ko_cues, "ko");
        assert_eq!(ko_cues[0].reading.as_deref(), Some("Annyeonghaseyo!"));
        assert!(!ko_cues[0].reading_spans.is_empty());

        let mut es_cues = vec![sample_cue("Hola mundo")];
        populate_readings(&mut es_cues, "es");
        assert!(es_cues[0].reading.is_none());
        assert!(es_cues[0].reading_spans.is_empty());
    }

    #[cfg(feature = "japanese-dict")]
    #[test]
    fn ja_personal_name_kanji_marked_uncertain_and_refined_from_context() {
        use crate::models::{BibleCharacter, ShowBible};

        let mut unconfirmed = vec![sample_cue("こんにちは田中翔です")];
        populate_readings(&mut unconfirmed, "ja");
        refine_readings_from_context(&mut unconfirmed, "ja", None);
        assert!(
            unconfirmed[0].reading_spans.iter().any(|sp| sp.uncertain),
            "expected kanji personal-name span to be flagged uncertain: {:?}",
            unconfirmed[0].reading_spans
        );
        assert!(unconfirmed[0].has_flag("uncertain_reading"));

        let bible = ShowBible {
            tone: "Casual".into(),
            characters: vec![BibleCharacter {
                speaker_id: None,
                name_src: "田中翔".into(),
                name_tgt: "Kakeru Tanaka".into(),
                register: "Casual".into(),
            }],
            glossary: vec![],
            style_notes: String::new(),
        };
        let mut confirmed = vec![sample_cue("こんにちは田中翔です")];
        populate_readings(&mut confirmed, "ja");
        refine_readings_from_context(&mut confirmed, "ja", Some(&bible));
        let reading = confirmed[0].reading.as_deref().unwrap_or("");
        assert!(
            reading.to_ascii_lowercase().contains("tanaka kakeru"),
            "expected contextually refined reading, got: {reading}"
        );
        assert!(
            confirmed[0].reading_spans.iter().all(|sp| !sp.uncertain),
            "expected uncertain cleared after contextual confirmation: {:?}",
            confirmed[0].reading_spans
        );
        assert!(!confirmed[0].has_flag("uncertain_reading"));
    }

    #[cfg(feature = "japanese-dict")]
    #[test]
    fn ja_aligned_sentence_openers_never_replace_readings() {
        use crate::models::AlignmentGroup;

        let mut cue = sample_cue("ようこそ、田中さん。");
        cue.lexical_tokens = ["ようこそ", "、", "田中", "さん", "。"]
            .map(String::from)
            .to_vec();
        cue.translation = "Bienvenido, Tanaka.".into();
        cue.groups = [(vec![0, 1], "Bienvenido"), (vec![2, 3], "Tanaka")]
            .into_iter()
            .enumerate()
            .map(|(i, (src, tgt))| AlignmentGroup {
                color: i as u8,
                src,
                tgt: tgt.into(),
                tgt_start: None,
                tgt_end: None,
            })
            .collect();
        let mut cues = vec![cue];
        populate_readings(&mut cues, "ja");
        refine_readings_from_context(&mut cues, "ja", None);
        let reading = cues[0].reading.as_deref().unwrap_or("");
        assert!(reading.starts_with("Youkoso"), "got {reading}");
        assert!(reading.contains("tanaka san"), "got {reading}");
        assert!(!cues[0].has_flag("uncertain_reading"));
    }
}
