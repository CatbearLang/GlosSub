//! Deterministic subtitle segmentation, speech-region fitting, and learner reading-time extension.
//!
//! Preserves 100% parity with Spec §2.3 & §2.4:
//! - Hard/soft punctuation, 10-language conjunction tables, 0.6s soft pause boundaries
//! - 42-char Latin / 24-char CJK line length bounds and 1.0–7.0s duration bounds
//! - Japanese kanji-to-kana cut protection (prevents splitting stems from inflections)
//! - Korean eojeol spacing preservation
//! - Overlap resolution (`min_gap = 0.08s`) with `overlap_fixed`, `low_confidence`, `split_long` flags
//! - VAD speech-region fitting & dual-line learner reading-time extension.

use crate::models::{Cue, CueList, Transcript, WordTiming};
use crate::pipeline::cleanup::clean_transcript;
use crate::romanize::{canonical_lang, tokenize_source};
use std::collections::{HashMap, HashSet};

const PAUSE_SOFT_CUT: f64 = 0.6;
const NO_SPEECH_LOW_CONF: f32 = 0.6;
const LOGPROB_LOW_CONF: f32 = -1.0;
const WORD_PROB_LOW_CONF: f32 = 0.2;

const TRAILING_CLOSERS: &[char] = &['"', '\'', '»', '”', '’', ')', ']', '}', '】', '」', '』'];
const CONJ_STRIP: &[char] = &[
    '"', '\'', '“', '”', '‘', '’', '«', '»', '(', ')', '[', ']', '{', '}', '【', '】', '「', '」',
    '『', '』', '.', ',', ';', ':', '—', '–', '-', '、', '，', '；', '：', '!', '?', '…', '。',
    '！', '？', '؟', '।',
];

const HARD_STOPS: &[char] = &['.', '!', '?', '…', '。', '！', '？', '؟', '।'];
const SOFT_STOPS: &[char] = &[',', ';', ':', '—', '、', '，', '；', '：'];

/// Configurable subtitle segmentation limits (Spec §2.3 defaults).
#[derive(Debug, Clone)]
pub struct SegmentRules {
    pub max_chars_per_line: usize,
    pub max_chars_cjk: usize,
    pub min_duration: f64,
    pub max_duration: f64,
    pub min_gap: f64,
    pub max_chars_per_second: f64,
    pub lead_in: f64,
    pub lead_out: f64,
}

impl Default for SegmentRules {
    fn default() -> Self {
        Self {
            max_chars_per_line: 42,
            max_chars_cjk: 24,
            min_duration: 1.0,
            max_duration: 7.0,
            min_gap: 0.08,
            max_chars_per_second: 20.0,
            lead_in: 0.05,
            lead_out: 0.15,
        }
    }
}

/// True for CJK scripts (`ja`, `zh`, `ko`, `yue`).
pub fn is_cjk(lang: &str) -> bool {
    matches!(canonical_lang(lang).as_str(), "ja" | "zh" | "ko" | "yue")
}

/// True if `ch` occupies ~2 Latin columns (East Asian Wide / Fullwidth).
pub fn is_wide_char(ch: char) -> bool {
    let o = ch as u32;
    (0x1100..=0x115F).contains(&o)
        || (0x2E80..=0xA4CF).contains(&o)
        || (0xAC00..=0xD7A3).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
        || (0xFE30..=0xFE6F).contains(&o)
        || (0xFF00..=0xFF60).contains(&o)
        || (0xFFE0..=0xFFE6).contains(&o)
}

/// Visual display width: wide CJK glyphs count as 2 columns for CJK languages, 1 otherwise.
pub fn display_width(text: &str, lang: &str) -> usize {
    if !is_cjk(lang) {
        return text.chars().count();
    }
    text.chars()
        .map(|c| if is_wide_char(c) { 2 } else { 1 })
        .sum()
}

/// Joins source word tokens using language-appropriate spacing.
///
/// Japanese and Chinese join without spaces; Korean preserves eojeol spaces just like Latin/Cyrillic.
pub fn join_words(tokens: &[&str], lang: &str) -> String {
    if matches!(canonical_lang(lang).as_str(), "ja" | "zh" | "yue") {
        tokens.concat()
    } else {
        tokens
            .iter()
            .copied()
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Alphanumeric/ideographic character count (excludes whitespace and punctuation).
pub fn content_weight(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// True if `token` ends with sentence-closing punctuation (ignoring trailing quotes/brackets).
pub fn ends_sentence(token: &str) -> bool {
    let trimmed = token.trim_end_matches(TRAILING_CLOSERS);
    trimmed
        .chars()
        .last()
        .is_some_and(|c| HARD_STOPS.contains(&c))
}

/// True if `token` ends with clause-separating punctuation (ignoring trailing quotes/brackets).
pub fn ends_clause(token: &str) -> bool {
    let trimmed = token.trim_end_matches(TRAILING_CLOSERS);
    trimmed
        .chars()
        .last()
        .is_some_and(|c| SOFT_STOPS.contains(&c))
}

/// Conjunctions suitable for a soft break *before* the token across all 10 supported languages.
pub fn conjunctions_for(lang: &str) -> &'static [&'static str] {
    match canonical_lang(lang).as_str() {
        "en" => &[
            "and", "but", "or", "so", "because", "although", "though", "while", "when", "if",
            "unless", "until", "whereas", "that", "which", "who",
        ],
        "es" => &[
            "y", "pero", "o", "porque", "aunque", "mientras", "cuando", "si", "que", "quien",
            "cual", "pues", "sino",
        ],
        "pt" => &["e", "mas", "ou", "porque", "embora", "quando", "se", "que"],
        "fr" => &["et", "mais", "ou", "parce", "quand", "si", "que", "qui"],
        "de" => &[
            "und", "aber", "oder", "weil", "obwohl", "wenn", "dass", "als",
        ],
        "it" => &[
            "e", "ma", "o", "perche", "perché", "quando", "se", "che", "mentre",
        ],
        "ru" => &[
            "и",
            "но",
            "а",
            "или",
            "потому",
            "хотя",
            "когда",
            "если",
            "что",
            "который",
            "чтобы",
            "пока",
        ],
        // ja, zh, ko rely on punctuation and pause boundaries
        _ => &[],
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptClass {
    Hiragana,
    Katakana,
    Cjk,
    Latin,
    Other,
}

fn script_class(ch: char) -> ScriptClass {
    let o = ch as u32;
    if (0x3040..=0x309F).contains(&o) {
        ScriptClass::Hiragana
    } else if (0x30A0..=0x30FF).contains(&o)
        || (0x31F0..=0x31FF).contains(&o)
        || (0xFF65..=0xFF9F).contains(&o)
    {
        ScriptClass::Katakana
    } else if (0x4E00..=0x9FFF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0xF900..=0xFAFF).contains(&o)
        || (0x20000..=0x2A6DF).contains(&o)
    {
        ScriptClass::Cjk
    } else if ch.is_ascii_alphabetic()
        || (0x00C0..=0x024F).contains(&o)
        || (0x1E00..=0x1EFF).contains(&o)
    {
        ScriptClass::Latin
    } else {
        ScriptClass::Other
    }
}

/// Conservative Japanese cut guard preventing splits inside a script run or kanji-to-hiragana inflection.
pub fn legal_cut(words: &[WordTiming], index: usize, lang: &str) -> bool {
    if canonical_lang(lang) != "ja" || index + 1 >= words.len() {
        return true;
    }
    let left_raw = &words[index].text;
    let right_raw = &words[index + 1].text;
    if ends_sentence(left_raw) || ends_clause(left_raw) {
        return true;
    }
    let left = left_raw.trim_end_matches(CONJ_STRIP);
    let right = right_raw.trim_start_matches(CONJ_STRIP);
    let Some(next_ch) = right.chars().next() else {
        return false;
    };
    let Some(prev_ch) = left.chars().last() else {
        return true;
    };
    let prev = script_class(prev_ch);
    let next = script_class(next_ch);
    // Never isolate a single-character Japanese honorific prefix (`ご`, `お`) from the word it modifies.
    if matches!(left, "ご" | "お") && next != ScriptClass::Other {
        return false;
    }
    if prev == next && prev != ScriptClass::Other {
        return false;
    }
    !(prev == ScriptClass::Cjk && next == ScriptClass::Hiragana)
}

fn conjunction_key(token: &str) -> String {
    token.to_lowercase().trim_matches(CONJ_STRIP).to_string()
}

fn soft_after(words: &[WordTiming], index: usize, conjunctions: &[&str]) -> bool {
    if ends_clause(&words[index].text) {
        return true;
    }
    let nxt = &words[index + 1];
    if !conjunctions.is_empty() {
        let key = conjunction_key(&nxt.text);
        if conjunctions.contains(&key.as_str()) {
            return true;
        }
    }
    nxt.start - words[index].end >= PAUSE_SOFT_CUT
}

fn max_width_for_lang(rules: &SegmentRules, lang: &str) -> usize {
    if is_cjk(lang) {
        rules.max_chars_cjk * 2
    } else {
        rules.max_chars_per_line
    }
}

fn slice_exceeds(
    words: &[WordTiming],
    start: usize,
    last: usize,
    rules: &SegmentRules,
    lang: &str,
) -> bool {
    let chunk = &words[start..=last];
    let refs: Vec<&str> = chunk.iter().map(|w| w.text.as_str()).collect();
    let text = join_words(&refs, lang);
    if display_width(&text, lang) > max_width_for_lang(rules, lang) {
        return true;
    }
    let on_screen = (chunk[chunk.len() - 1].end - chunk[0].start) + rules.lead_in + rules.lead_out;
    on_screen > rules.max_duration
}

fn cut_at_largest_pause(
    words: &[WordTiming],
    start: usize,
    overflow: usize,
    lang: &str,
) -> Option<usize> {
    let mut best_end: Option<usize> = None;
    let mut best_pause = f64::NEG_INFINITY;
    let mut fallback_single: Option<usize> = None;
    for k in (start + 1)..=overflow {
        if !legal_cut(words, k - 1, lang) {
            continue;
        }
        // Avoid stranding a single-character leading token if a better cut exists later.
        if k - 1 == start && words[start].text.trim().chars().count() <= 1 && overflow > start + 1 {
            fallback_single = Some(k - 1);
            continue;
        }
        let pause = words[k].start - words[k - 1].end;
        if pause >= best_pause {
            best_pause = pause;
            best_end = Some(k - 1);
        }
    }
    best_end.or(fallback_single)
}

fn split_ranges(
    words: &[WordTiming],
    rules: &SegmentRules,
    lang: &str,
    phrase_ends: &HashSet<usize>,
) -> Vec<(usize, usize)> {
    let n = words.len();
    let conjunctions = conjunctions_for(lang);
    let mut ranges = Vec::new();
    let mut i = 0;

    while i < n {
        let mut last_soft: Option<usize> = None;
        let mut j = i;
        while j < n {
            if j > i && slice_exceeds(words, i, j, rules, lang) {
                let cut = last_soft.or_else(|| cut_at_largest_pause(words, i, j, lang));
                if let Some(c) = cut {
                    ranges.push((i, c + 1));
                    i = c + 1;
                    break;
                }
            }
            if j + 1 == n {
                ranges.push((i, n));
                i = n;
                break;
            }
            if phrase_ends.contains(&j) || ends_sentence(&words[j].text) {
                ranges.push((i, j + 1));
                i = j + 1;
                break;
            }
            if legal_cut(words, j, lang) && soft_after(words, j, conjunctions) {
                last_soft = Some(j);
            }
            j += 1;
        }
    }

    ranges
}

fn span_duration(words: &[WordTiming], start: usize, end: usize) -> f64 {
    words[end - 1].end - words[start].start
}

fn merge_short(
    words: &[WordTiming],
    mut ranges: Vec<(usize, usize)>,
    rules: &SegmentRules,
    lang: &str,
    phrase_ends: &HashSet<usize>,
) -> Vec<(usize, usize)> {
    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..ranges.len() {
            let (start, end) = ranges[i];
            if span_duration(words, start, end) >= rules.min_duration {
                continue;
            }
            let mut neighbors = Vec::with_capacity(2);
            if i > 0 {
                neighbors.push(i - 1);
            }
            if i + 1 < ranges.len() {
                neighbors.push(i + 1);
            }
            if neighbors.is_empty() {
                continue;
            }
            neighbors.sort_by(|&a, &b| {
                let da = span_duration(words, ranges[a].0, ranges[a].1);
                let db = span_duration(words, ranges[b].0, ranges[b].1);
                da.total_cmp(&db).then_with(|| a.cmp(&b))
            });
            for j in neighbors {
                let (left, right) = if i < j { (i, j) } else { (j, i) };
                if right != left + 1 {
                    continue;
                }
                if phrase_ends.contains(&(ranges[left].1 - 1)) {
                    continue;
                }
                let merged_start = ranges[left].0;
                let merged_end = ranges[right].1;
                if slice_exceeds(words, merged_start, merged_end - 1, rules, lang) {
                    continue;
                }
                ranges.splice(left..=right, [(merged_start, merged_end)]);
                changed = true;
                break;
            }
            if changed {
                break;
            }
        }
    }
    ranges
}

fn split_long_indices(ranges: &[(usize, usize)], sentence_ids: &[usize]) -> HashSet<usize> {
    let mut by_sentence: HashMap<usize, HashSet<usize>> = HashMap::new();
    for (idx, &(start, end)) in ranges.iter().enumerate() {
        for &sid in &sentence_ids[start..end] {
            by_sentence.entry(sid).or_default().insert(idx);
        }
    }
    let mut split_cues = HashSet::new();
    for cue_ids in by_sentence.values() {
        if cue_ids.len() > 1 {
            split_cues.extend(cue_ids.iter().copied());
        }
    }
    split_cues
}

fn apply_timing(starts: &mut [f64], ends: &mut [f64], min_gap: f64) -> Vec<bool> {
    let mut overlap_fixed = vec![false; starts.len()];
    if starts.len() < 2 {
        return overlap_fixed;
    }
    for i in 0..(starts.len() - 1) {
        let limit = starts[i + 1] - min_gap;
        if ends[i] <= limit {
            continue;
        }
        ends[i] = limit;
        overlap_fixed[i] = true;
        if ends[i] < starts[i] {
            ends[i] = starts[i];
            if ends[i] + min_gap > starts[i + 1] {
                starts[i + 1] = ends[i] + min_gap;
                if starts[i + 1] > ends[i + 1] {
                    ends[i + 1] = starts[i + 1];
                }
            }
        }
    }
    overlap_fixed
}

fn flatten_transcript(
    transcript: &Transcript,
) -> (Vec<WordTiming>, Vec<bool>, Vec<usize>, HashSet<usize>) {
    let mut words = Vec::new();
    let mut low_conf = Vec::new();
    let mut sentence_ids = Vec::new();
    let mut phrase_ends = HashSet::new();
    let mut sid = 0usize;

    for seg in &transcript.segments {
        let noisy = seg.no_speech_prob.is_some_and(|p| p > NO_SPEECH_LOW_CONF)
            || seg.avg_logprob.is_some_and(|lp| lp < LOGPROB_LOW_CONF);
        for w in &seg.words {
            let mut word = w.clone();
            if word.speaker.is_none() {
                word.speaker = seg.speaker;
            }
            let word_low =
                noisy || word.prob.is_none() || word.prob.is_some_and(|p| p < WORD_PROB_LOW_CONF);
            words.push(word);
            low_conf.push(word_low);
            sentence_ids.push(sid);
            if ends_sentence(&w.text) {
                sid += 1;
            }
        }
        if !seg.words.is_empty() {
            phrase_ends.insert(words.len() - 1);
            sid += 1;
        }
    }

    (words, low_conf, sentence_ids, phrase_ends)
}

/// Deterministically segments a cleaned ASR [`Transcript`] into subtitle [`CueList`].
pub fn segment_transcript(
    transcript: &Transcript,
    rules: &SegmentRules,
    source_lang_override: Option<&str>,
    target_lang: &str,
) -> CueList {
    let lang = source_lang_override
        .filter(|l| !l.trim().is_empty() && !l.eq_ignore_ascii_case("auto"))
        .unwrap_or(transcript.language.as_str())
        .to_string();
    let cleaned = clean_transcript(transcript);

    let has_any_words = cleaned.segments.iter().any(|s| !s.words.is_empty());
    if !has_any_words {
        // Segment-only transcript (no word timestamps): preserve segment boundaries verbatim.
        let mut starts: Vec<f64> = cleaned.segments.iter().map(|s| s.start.max(0.0)).collect();
        let mut ends: Vec<f64> = cleaned
            .segments
            .iter()
            .map(|s| s.end.max(s.start))
            .collect();
        let overlap_fixed = apply_timing(&mut starts, &mut ends, rules.min_gap);

        let cues: Vec<Cue> = cleaned
            .segments
            .iter()
            .enumerate()
            .map(|(idx, seg)| {
                let mut flags = Vec::new();
                if seg.no_speech_prob.is_some_and(|p| p > NO_SPEECH_LOW_CONF)
                    || seg.avg_logprob.is_some_and(|lp| lp < LOGPROB_LOW_CONF)
                {
                    flags.push("low_confidence".to_string());
                }
                if overlap_fixed[idx] {
                    flags.push("overlap_fixed".to_string());
                }
                Cue {
                    id: idx,
                    start: round3(starts[idx]),
                    end: round3(ends[idx]),
                    text: seg.text.trim().to_string(),
                    translation: String::new(),
                    reading: None,
                    reading_spans: Vec::new(),
                    words: Vec::new(),
                    lexical_tokens: tokenize_source(seg.text.trim(), &lang),
                    groups: Vec::new(),
                    alignment_coverage: None,
                    note: None,
                    speaker: seg.speaker,
                    sentence_id: Some(idx),
                    flags,
                }
            })
            .collect();
        let mut list = CueList::new(lang, target_lang, cues);
        list.media_duration_sec = if cleaned.duration > 0.0 {
            Some(cleaned.duration)
        } else {
            None
        };
        return list;
    }

    let (words, low_conf, sentence_ids, phrase_ends) = flatten_transcript(&cleaned);
    if words.is_empty() {
        return CueList::new(lang, target_lang, Vec::new());
    }

    let ranges = split_ranges(&words, rules, &lang, &phrase_ends);
    let ranges = merge_short(&words, ranges, rules, &lang, &phrase_ends);

    let split_long = split_long_indices(&ranges, &sentence_ids);
    let mut starts = Vec::with_capacity(ranges.len());
    let mut ends = Vec::with_capacity(ranges.len());
    let mut flag_sets: Vec<Vec<String>> = Vec::with_capacity(ranges.len());

    for (idx, &(start, end)) in ranges.iter().enumerate() {
        let chunk = &words[start..end];
        starts.push((chunk[0].start - rules.lead_in).max(0.0));
        ends.push(chunk[chunk.len() - 1].end + rules.lead_out);

        let mut flags = Vec::new();
        if low_conf[start..end].iter().any(|&lc| lc)
            || slice_exceeds(&words, start, end - 1, rules, &lang)
        {
            flags.push("low_confidence".to_string());
        }
        if split_long.contains(&idx) {
            flags.push("split_long".to_string());
        }
        flag_sets.push(flags);
    }

    let overlap_fixed = apply_timing(&mut starts, &mut ends, rules.min_gap);

    let cues: Vec<Cue> = ranges
        .iter()
        .enumerate()
        .map(|(i, &(start, end))| {
            let chunk = words[start..end].to_vec();
            let refs: Vec<&str> = chunk.iter().map(|w| w.text.as_str()).collect();
            let mut flags = std::mem::take(&mut flag_sets[i]);
            if overlap_fixed[i] && !flags.iter().any(|f| f == "overlap_fixed") {
                flags.push("overlap_fixed".to_string());
            }
            let speaker = chunk.iter().find_map(|w| w.speaker);
            Cue {
                id: i,
                start: round3(starts[i]),
                end: round3(ends[i]),
                text: join_words(&refs, &lang),
                translation: String::new(),
                reading: None,
                reading_spans: Vec::new(),
                words: chunk,
                lexical_tokens: Vec::new(),
                groups: Vec::new(),
                alignment_coverage: None,
                note: None,
                speaker,
                sentence_id: Some(sentence_ids[start]),
                flags,
            }
        })
        .collect();

    let mut list = CueList::new(lang, target_lang, cues);
    list.media_duration_sec = if cleaned.duration > 0.0 {
        Some(cleaned.duration)
    } else {
        None
    };
    list
}

/// Re-groups Japanese Whisper BPE sub-word tokens onto Lindera morphological word boundaries
/// while preserving exact Whisper start/end timestamps, conservative minimum probabilities,
/// and speaker labels.
///
/// Whisper's BPE tokenizer frequently splits Japanese words mid-word (e.g. `こだ` + `わり`,
/// `ヌ` + `ー` + `マ` + `ン`, `単` + `純`), which inflates alignment token counts and causes
/// mid-word color breaks. When the `japanese-dict` feature is enabled and the morphological
/// tokenization reproduces the exact non-whitespace character sequence of `cue.words`, this
/// merges the constituent timings cleanly into whole morphemes.
pub fn realign_japanese_words(cues: &mut [Cue], source_lang: &str) {
    if canonical_lang(source_lang) != "ja" {
        return;
    }
    #[cfg(not(feature = "japanese-dict"))]
    {
        let _ = cues;
        return;
    }
    #[cfg(feature = "japanese-dict")]
    {
        for cue in cues.iter_mut() {
            if cue.words.len() <= 1 || cue.text.trim().is_empty() {
                continue;
            }
            let morphs = tokenize_source(&cue.text, "ja");
            if morphs.is_empty() {
                continue;
            }
            let orig_compact: String = cue
                .words
                .iter()
                .flat_map(|w| w.text.chars().filter(|c| !c.is_whitespace()))
                .collect();
            let morph_compact: String = morphs
                .iter()
                .flat_map(|m| m.chars().filter(|c| !c.is_whitespace()))
                .collect();
            if orig_compact.is_empty() || orig_compact != morph_compact {
                continue;
            }

            // Build per-non-whitespace-char mapping back to the originating Whisper word index.
            let mut char_to_word: Vec<usize> = Vec::with_capacity(orig_compact.chars().count());
            for (wi, w) in cue.words.iter().enumerate() {
                for ch in w.text.chars() {
                    if !ch.is_whitespace() {
                        char_to_word.push(wi);
                    }
                }
            }

            let mut merged: Vec<WordTiming> = Vec::with_capacity(morphs.len());
            let mut cursor = 0usize;
            for morph in morphs {
                let len = morph.chars().filter(|c| !c.is_whitespace()).count();
                if len == 0 || cursor + len > char_to_word.len() {
                    continue;
                }
                let slice = &char_to_word[cursor..cursor + len];
                cursor += len;

                let mut start = f64::INFINITY;
                let mut end = f64::NEG_INFINITY;
                let mut min_prob: Option<f32> = None;
                let mut speaker: Option<usize> = None;
                for &wi in slice {
                    let w = &cue.words[wi];
                    start = start.min(w.start);
                    end = end.max(w.end);
                    if let Some(p) = w.prob {
                        min_prob = Some(match min_prob {
                            Some(prev) => prev.min(p),
                            None => p,
                        });
                    }
                    if speaker.is_none() {
                        speaker = w.speaker;
                    }
                }
                if start.is_finite() && end.is_finite() {
                    merged.push(WordTiming {
                        text: morph,
                        start: round3(start),
                        end: round3(end.max(start)),
                        prob: min_prob,
                        speaker,
                    });
                }
            }

            if !merged.is_empty() && cursor == char_to_word.len() {
                cue.words = merged;
            }
        }
    }
}

/// Ensures imported/wordless cues have valid `lexical_tokens` aligned with `cue.text`.
pub fn prepare_lexical_tokens(cues: &mut [Cue], source_lang: &str) {
    for cue in cues.iter_mut() {
        if !cue.words.is_empty() {
            continue;
        }
        let compact: String = cue.text.split_whitespace().collect();
        let existing_compact: String = cue
            .lexical_tokens
            .iter()
            .flat_map(|t| t.split_whitespace())
            .collect();
        if !cue.lexical_tokens.is_empty() && existing_compact == compact {
            continue;
        }
        if !cue.lexical_tokens.is_empty() {
            // Edited text invalidates previous index addresses.
            cue.groups.clear();
            cue.alignment_coverage = None;
        }
        cue.lexical_tokens = tokenize_source(&cue.text, source_lang);
    }
}

// ===========================================================================
// Speech-Region Fitting & Learner Reading-Time Extension (Spec §2.4)
// ===========================================================================

const PAD_BEFORE: f64 = 0.15;
const PAD_AFTER: f64 = 0.25;
const MIN_VISIBLE: f64 = 0.8;

const TRANSLATION_CPS: f64 = 14.0;
const LATIN_SOURCE_CPS: f64 = 22.0;
const DENSE_SOURCE_CPS: f64 = 9.0;
const LINGER_SEC: f64 = 0.5;
const MIN_READING_SEC: f64 = 1.4;
const MAX_READING_SEC: f64 = 7.0;
const GAP_BEFORE_NEXT: f64 = 0.08;

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Upper bound (seconds) for how long a source line plausibly takes to be spoken.
pub fn reading_time(text: &str, lang: &str) -> f64 {
    let letters = content_weight(text) as f64;
    let per_char = if is_cjk(lang) { 0.17 } else { 0.07 };
    (0.5 + letters * per_char).clamp(MIN_VISIBLE, 6.0)
}

/// Narrows ASR cue intervals to cover only detected voiced speech regions (Spec §2.4).
///
/// Never moves a cue outside its recognizer interval and never overlaps the following cue.
pub fn fit_cues_to_speech(
    cues: &mut [Cue],
    regions: &[(f64, f64)],
    source_lang: &str,
    duration: f64,
) {
    if cues.is_empty() || regions.is_empty() {
        return;
    }
    let originals: Vec<(f64, f64)> = cues.iter().map(|c| (c.start, c.end)).collect();
    for i in 0..cues.len() {
        let (start, end) = originals[i];
        let voiced: Vec<(f64, f64)> = regions
            .iter()
            .copied()
            .filter(|&(a, b)| b > start && a < end)
            .collect();
        let (mut new_start, mut new_end) =
            if let (Some(first), Some(last)) = (voiced.first(), voiced.last()) {
                (start.max(first.0 - PAD_BEFORE), end.min(last.1 + PAD_AFTER))
            } else {
                let ns = start.max(end - reading_time(&cues[i].text, source_lang));
                (ns, end)
            };
        if new_end - new_start < MIN_VISIBLE {
            let next_limit = originals.get(i + 1).map(|&(ns, _)| ns).unwrap_or(duration);
            new_end = new_end
                .max(new_start + MIN_VISIBLE)
                .min(end.max(next_limit))
                .min(duration);
            if new_end - new_start < MIN_VISIBLE {
                new_start = start.max(new_end - MIN_VISIBLE);
            }
        }
        if new_end > new_start {
            cues[i].start = round3(new_start);
            cues[i].end = round3(new_end);
        }
    }
}

/// Seconds a language learner needs to read both original and translation lines simultaneously.
pub fn reading_duration(cue: &Cue, source_lang: &str) -> f64 {
    let source_cps = if is_cjk(source_lang) {
        DENSE_SOURCE_CPS
    } else {
        LATIN_SOURCE_CPS
    };
    let source_chars = content_weight(&cue.text) as f64;
    let target_chars = cue.translation.trim().chars().count() as f64;
    let need = 0.6 + target_chars / TRANSLATION_CPS + source_chars / source_cps;
    need.clamp(MIN_READING_SEC, MAX_READING_SEC)
}

/// Extends ASR cue end times into trailing silence using dual-line learner reading speed.
///
/// Only extends `end` later; never shortens a cue, never crosses `next.start - 0.08s`, and
/// never exceeds `duration`.
pub fn extend_for_reading(cues: &mut [Cue], source_lang: &str, duration: f64) {
    let len = cues.len();
    for i in 0..len {
        let target_end =
            (cues[i].end + LINGER_SEC).max(cues[i].start + reading_duration(&cues[i], source_lang));
        let mut limit = duration;
        if i + 1 < len {
            let following_start = cues[i + 1].start;
            if following_start <= cues[i].end {
                continue;
            }
            limit = limit.min(following_start - GAP_BEFORE_NEXT);
        }
        let new_end = target_end.min(limit);
        if new_end > cues[i].end {
            cues[i].end = round3(new_end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TranscriptSegment;

    fn w(text: &str, start: f64, end: f64, prob: f32) -> WordTiming {
        WordTiming {
            text: text.to_string(),
            start,
            end,
            prob: Some(prob),
            speaker: None,
        }
    }

    #[test]
    fn japanese_kanji_to_kana_cut_guard_blocks_stem_split() {
        let words = vec![
            w("食べ", 0.0, 0.3, 0.9),
            w("ない", 0.3, 0.6, 0.9),
            w("。", 0.6, 0.7, 0.9),
            w("行く", 0.7, 1.0, 0.9),
        ];
        // Hiragana -> Hiragana blocked
        assert!(!legal_cut(&words, 0, "ja"));
        // Kanji -> Hiragana blocked
        let k2h = vec![w("行", 0.0, 0.2, 0.9), w("かない", 0.2, 0.5, 0.9)];
        assert!(!legal_cut(&k2h, 0, "ja"));
        // Hiragana -> Kanji allowed (new stem)
        let h2k = vec![w("これは", 0.0, 0.3, 0.9), w("学校", 0.3, 0.6, 0.9)];
        assert!(legal_cut(&h2k, 0, "ja"));
        // Sentence punctuation allowed
        assert!(legal_cut(&words, 2, "ja"));
    }

    #[test]
    fn korean_preserves_eojeol_spaces() {
        let seg = TranscriptSegment {
            start: 0.0,
            end: 2.2,
            text: "저는 한국어를 공부합니다.".to_string(),
            words: vec![
                w("저는", 0.0, 0.6, 0.95),
                w("한국어를", 0.65, 1.3, 0.95),
                w("공부합니다.", 1.35, 2.2, 0.95),
            ],
            no_speech_prob: Some(0.01),
            avg_logprob: Some(-0.2),
            speaker: Some(0),
        };
        let t = Transcript {
            language: "ko".to_string(),
            duration: 3.0,
            segments: vec![seg],
            speech_regions: vec![],
        };
        let list = segment_transcript(&t, &SegmentRules::default(), None, "en");
        assert_eq!(list.cues.len(), 1);
        assert_eq!(list.cues[0].text, "저는 한국어를 공부합니다.");
        assert_eq!(list.cues[0].speaker, Some(0));
    }

    #[test]
    fn splits_long_sentence_on_conjunction_and_flags_split_long_and_low_conf() {
        // 65 chars total: left half 30 chars, right half 34 chars (both <= 42)
        let seg = TranscriptSegment {
            start: 0.0,
            end: 5.5,
            text: "We walked down the quiet road because the train left early.".to_string(),
            words: vec![
                w("We", 0.0, 0.3, 0.95),
                w("walked", 0.3, 0.7, 0.95),
                w("down", 0.7, 1.0, 0.95),
                w("the", 1.0, 1.2, 0.95),
                w("quiet", 1.2, 1.6, 0.95),
                w("road", 1.6, 2.0, 0.95),
                w("because", 2.0, 2.5, 0.95),
                w("the", 2.5, 2.7, 0.95),
                w("train", 2.7, 3.2, 0.95),
                w("left", 3.2, 3.8, 0.15), // low prob < 0.2!
                w("early.", 3.8, 4.5, 0.95),
            ],
            no_speech_prob: Some(0.05),
            avg_logprob: Some(-0.2),
            speaker: None,
        };
        let t = Transcript {
            language: "en".to_string(),
            duration: 6.0,
            segments: vec![seg],
            speech_regions: vec![],
        };
        let list = segment_transcript(&t, &SegmentRules::default(), None, "es");
        assert_eq!(list.cues.len(), 2);
        assert_eq!(list.cues[0].text, "We walked down the quiet road");
        assert_eq!(list.cues[1].text, "because the train left early.");
        assert!(list.cues[0].is_split_long());
        assert!(list.cues[1].is_split_long());
        assert!(list.cues[1].is_low_confidence());
        assert!(list.cues[0].end + 0.08 <= list.cues[1].start + 1e-6);
    }

    #[test]
    fn fit_cues_to_speech_trims_leading_silence_and_handles_unvoiced_fallback() {
        let mut cues = vec![
            Cue {
                id: 0,
                start: 10.0,
                end: 20.0,
                text: "ここですね".into(),
                translation: String::new(),
                reading: None,
                reading_spans: vec![],
                words: vec![],
                lexical_tokens: vec![],
                groups: vec![],
                alignment_coverage: None,
                note: None,
                speaker: None,
                sentence_id: None,
                flags: vec![],
            },
            Cue {
                id: 1,
                start: 22.0,
                end: 30.0,
                text: "静かな声".into(),
                translation: String::new(),
                reading: None,
                reading_spans: vec![],
                words: vec![],
                lexical_tokens: vec![],
                groups: vec![],
                alignment_coverage: None,
                note: None,
                speaker: None,
                sentence_id: None,
                flags: vec![],
            },
        ];
        // Cue 0 has voiced speech at 18.0..19.2; Cue 1 has no VAD region (quiet under music)
        fit_cues_to_speech(&mut cues, &[(18.0, 19.2)], "ja", 35.0);
        assert!(
            (cues[0].start - 17.85).abs() < 1e-3,
            "got {}",
            cues[0].start
        );
        assert!((cues[0].end - 19.45).abs() < 1e-3, "got {}", cues[0].end);
        // Unvoiced cue keeps end = 30.0 and pulls start close to end via reading_time
        assert_eq!(cues[1].end, 30.0);
        assert!(cues[1].start > 27.0 && cues[1].start < 30.0);
    }

    #[test]
    fn extend_for_reading_respects_silence_and_next_cue_gap() {
        let mut cues = vec![
            Cue {
                id: 0,
                start: 1.0,
                end: 2.0,
                text: "地面に並んだデコボコ板の意味知っていますか".to_string(),
                translation: "Do you know what these bumpy paving tiles on the ground are for?"
                    .to_string(),
                reading: None,
                reading_spans: vec![],
                words: vec![],
                lexical_tokens: vec![],
                groups: vec![],
                alignment_coverage: None,
                note: None,
                speaker: None,
                sentence_id: None,
                flags: vec![],
            },
            Cue {
                id: 1,
                start: 5.0,
                end: 6.0,
                text: "こちらはサム".to_string(),
                translation: "This is Sam".to_string(),
                reading: None,
                reading_spans: vec![],
                words: vec![],
                lexical_tokens: vec![],
                groups: vec![],
                alignment_coverage: None,
                note: None,
                speaker: None,
                sentence_id: None,
                flags: vec![],
            },
        ];

        extend_for_reading(&mut cues, "ja", 10.0);
        // Cue 0 needs >6s, clamped to next.start - 0.08 = 4.92
        assert!((cues[0].end - 4.92).abs() < 1e-3, "got {}", cues[0].end);
        // Cue 1 extends into silence up to reading_duration (>= 1.4s + start = 6.4s+)
        assert!(
            cues[1].end > 6.5 && cues[1].end <= 10.0,
            "got {}",
            cues[1].end
        );
    }

    #[test]
    fn russian_conjunctions_available() {
        let ru = conjunctions_for("ru");
        assert!(ru.contains(&"потому"));
        assert!(ru.contains(&"когда"));
    }

    #[cfg(feature = "japanese-dict")]
    #[test]
    fn realign_japanese_words_merges_bpe_fragments_into_morphemes() {
        let w = |text: &str, start: f64, end: f64, prob: Option<f32>| WordTiming {
            text: text.to_string(),
            start,
            end,
            prob,
            speaker: None,
        };
        let bpe = vec![
            w("ヌ", 3.66, 3.74, Some(0.90)),
            w("ー", 3.74, 3.80, Some(0.85)),
            w("マ", 3.80, 3.90, Some(0.92)),
            w("ン", 3.90, 4.00, Some(0.88)),
            w("を", 4.00, 4.10, Some(0.95)),
            w("ご", 4.10, 4.20, Some(0.91)),
            w("覧", 4.20, 4.35, Some(0.89)),
            w("の", 4.35, 4.45, Some(0.96)),
            w("皆", 4.45, 4.60, Some(0.93)),
            w("様", 4.60, 4.78, Some(0.94)),
        ];
        let mut cues = vec![Cue {
            id: 0,
            start: 3.66,
            end: 4.78,
            text: "ヌーマンをご覧の皆様".into(),
            translation: String::new(),
            reading: None,
            reading_spans: vec![],
            words: bpe,
            lexical_tokens: vec![],
            groups: vec![],
            alignment_coverage: None,
            note: None,
            speaker: None,
            sentence_id: Some(0),
            flags: vec![],
        }];

        realign_japanese_words(&mut cues, "ja");
        let texts: Vec<&str> = cues[0].words.iter().map(|w| w.text.as_str()).collect();
        // No longer chopped into 10 single characters; preserves exact boundary timestamps & min prob.
        assert!(texts.len() < 10, "expected merged morphemes, got {texts:?}");
        assert_eq!(texts.concat(), "ヌーマンをご覧の皆様");
        assert!((cues[0].words.first().unwrap().start - 3.66).abs() < 1e-3);
        assert!((cues[0].words.last().unwrap().end - 4.78).abs() < 1e-3);
        // Combined first token(s) preserve conservative min probability
        assert!(cues[0].words.iter().all(|w| w.prob.is_some()));
    }

    #[test]
    fn japanese_honorific_prefix_never_splits_into_isolated_cue() {
        let w = |text: &str, start: f64, end: f64, prob: Option<f32>| WordTiming {
            text: text.to_string(),
            start,
            end,
            prob,
            speaker: None,
        };
        let words = vec![
            w("ご", 1.0, 1.3, Some(0.9)),
            w("案", 1.4, 1.8, Some(0.95)),
            w("内", 1.8, 2.2, Some(0.95)),
            w("いたし", 2.3, 6.0, Some(0.95)),
            w("ます", 6.2, 9.5, Some(0.95)),
        ];
        assert!(!legal_cut(&words, 0, "ja"));
        let t = Transcript {
            language: "ja".into(),
            duration: 10.0,
            segments: vec![TranscriptSegment {
                start: 1.0,
                end: 9.5,
                text: "ご案内いたします".into(),
                words,
                no_speech_prob: None,
                avg_logprob: None,
                speaker: None,
            }],
            speech_regions: vec![],
        };
        let list = segment_transcript(&t, &SegmentRules::default(), Some("ja"), "es");
        assert!(
            !list.cues.iter().any(|c| c.text.trim() == "ご"),
            "honorific prefix should never be isolated: {:?}",
            list.cues.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
    }
}
