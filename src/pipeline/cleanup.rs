//! Deterministic ASR artifact cleanup prior to segmentation (exact §2.2 parity).
//!
//! Removes Whisper hallucinations over silence/music/credits:
//! - Caption credit markers (always dropped)
//! - Sound-only bracketed or musical symbol tags (always dropped)
//! - Weak-evidence channel outros (dropped only when acoustic evidence is weak)
//! - Empty or punctuation-only segments
//! - Runs of >3 consecutive identical segments
//! - Intra-segment repetition loops (periods 1..=12, keeping 2 trailing repetitions)
//! - Normalizes parent segment envelope to enclose all child word timestamps.

use crate::models::{Transcript, TranscriptSegment, WordTiming};
use regex::Regex;
use std::collections::HashSet;
use std::sync::OnceLock;
use unicode_normalization::{UnicodeNormalization, char::canonical_combining_class};

const CREDIT_MARKERS: &[&str] = &[
    "amara.org",
    "subtitles by",
    "subtitled by",
    "captions by",
    "captioned by",
    "transcribed by",
    "transcription by",
    "translated by the amara",
    "subtitulos por",
    "subtitulos realizados por",
    "subtitulado por",
    "subtitulos hechos por",
    "www.zeoranger",
    "字幕由",
    "字幕提供",
    "字幕志愿者",
    "中文字幕",
    "字幕組",
    "字幕作成",
    "字幕制作",
    "자막 제공",
    "자막 제작",
    "한글자막",
    "请不吝点赞",
    "订阅 转发 打赏",
];

const OUTRO_PHRASES: &[&str] = &[
    "thanks for watching",
    "thank you for watching",
    "thank you so much for watching",
    "please subscribe",
    "subscribe to my channel",
    "like and subscribe",
    "dont forget to subscribe",
    "see you in the next video",
    "gracias por ver",
    "gracias por ver el video",
    "gracias por vernos",
    "suscribete",
    "suscribete al canal",
    "nos vemos en el proximo video",
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "視聴ありがとうございました",
    "視聴ありがとうございます",
    "最後までご視聴いただきありがとうございました",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "谢谢观看",
    "感谢观看",
    "谢谢大家观看",
    "请订阅我的频道",
    "请订阅",
    "시청해주셔서 감사합니다",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "구독과 좋아요 부탁드립니다",
    "mbc 뉴스",
];

const MUSIC_NOTES: &str = "♪♫♬♩🎵🎶~〜*";

const SOUND_WORDS: &[&str] = &[
    "music", "musica", "applause", "aplausos", "laughter", "laughs", "risas", "silence",
    "silencio", "noise", "ruido", "音楽", "拍手", "笑", "音乐", "掌声", "笑声", "음악", "박수",
    "웃음",
];

const MAX_IDENTICAL_SEGMENTS: usize = 3;
const MAX_LOOP_PERIOD: usize = 12;
const KEEP_LOOP_REPEATS: usize = 2;

const OUTRO_NO_SPEECH: f32 = 0.3;
const OUTRO_LOGPROB: f32 = -0.7;
const OUTRO_WORD_PROB: f32 = 0.5;

fn is_combining_nonspacing(c: char) -> bool {
    canonical_combining_class(c) != 0
        || matches!(
            c as u32,
            0x0300..=0x036F
                | 0x1AB0..=0x1AFF
                | 0x1DC0..=0x1DFF
                | 0x20D0..=0x20FF
                | 0xFE20..=0xFE2F
        )
}

/// Case-, width-, and Latin-accent-insensitive comparison key without punctuation.
///
/// Crucially strips combining marks ONLY when preceded by an ASCII character so Japanese
/// kana dakuten/handakuten (`が`, `ぱ`) and Korean Hangul jamo remain 100% intact.
pub fn plain_key(text: &str) -> String {
    let lowered: String = text.nfkc().collect::<String>().to_lowercase();
    let mut kept: Vec<char> = Vec::with_capacity(lowered.len());
    for c in lowered.nfd() {
        let drop = is_combining_nonspacing(c) && kept.last().is_some_and(|prev| prev.is_ascii());
        if !drop {
            kept.push(c);
        }
    }
    let recomposed: String = kept.into_iter().collect::<String>().nfc().collect();
    let mut cleaned = String::with_capacity(recomposed.len());
    for c in recomposed.chars() {
        if c.is_alphanumeric() || c == '_' || c.is_whitespace() || c == '.' {
            cleaned.push(c);
        } else {
            cleaned.push(' ');
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compact_key(text: &str) -> String {
    plain_key(text).replace([' ', '.'], "")
}

fn credit_keys() -> &'static Vec<String> {
    static KEYS: OnceLock<Vec<String>> = OnceLock::new();
    KEYS.get_or_init(|| CREDIT_MARKERS.iter().map(|m| plain_key(m)).collect())
}

fn outro_keys() -> &'static HashSet<String> {
    static KEYS: OnceLock<HashSet<String>> = OnceLock::new();
    KEYS.get_or_init(|| OUTRO_PHRASES.iter().map(|p| compact_key(p)).collect())
}

fn tags_full_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(?:[\[\(（【][^\]\)）】]{1,24}[\]\)）】])+$").expect("valid regex")
    })
}

fn tag_inner_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\[\(（【]([^\]\)）】]*)[\]\)）】]").expect("valid regex"))
}

/// True when `text` contains a known subtitle/caption credit boilerplate marker.
pub fn is_credit(text: &str) -> bool {
    let plain = plain_key(text);
    if plain.is_empty() {
        return false;
    }
    let compact = plain.replace(' ', "");
    credit_keys()
        .iter()
        .any(|marker| plain.contains(marker.as_str()) || compact.contains(&marker.replace(' ', "")))
}

/// True when `text` is an exact match for a known channel outro phrase.
pub fn is_outro(text: &str) -> bool {
    let compact = compact_key(text);
    !compact.is_empty() && outro_keys().contains(&compact)
}

/// True when `text` consists exclusively of musical notes or bracketed sound descriptions.
pub fn is_sound_tag(text: &str) -> bool {
    let rest: String = text
        .chars()
        .filter(|c| !MUSIC_NOTES.contains(*c) && !c.is_whitespace())
        .collect();
    if rest.is_empty() {
        return !text.trim().is_empty();
    }
    if !tags_full_re().is_match(&rest) {
        return false;
    }
    let mut found_any = false;
    for cap in tag_inner_re().captures_iter(&rest) {
        found_any = true;
        let inner = plain_key(&cap[1]);
        if !SOUND_WORDS.iter().any(|w| inner.contains(w)) {
            return false;
        }
    }
    found_any
}

/// True when `text` contains no alphanumeric/ideographic speech content at all.
pub fn is_empty_or_punctuation_only(text: &str) -> bool {
    !text.chars().any(char::is_alphanumeric)
}

fn weak_evidence(segment: &TranscriptSegment) -> bool {
    if segment.no_speech_prob.is_some_and(|p| p >= OUTRO_NO_SPEECH) {
        return true;
    }
    if segment.avg_logprob.is_some_and(|lp| lp <= OUTRO_LOGPROB) {
        return true;
    }
    let probs: Vec<f32> = segment.words.iter().filter_map(|w| w.prob).collect();
    if !probs.is_empty() {
        let mean = probs.iter().sum::<f32>() / probs.len() as f32;
        if mean < OUTRO_WORD_PROB {
            return true;
        }
    }
    // Classic Whisper silence/BGM hallucination signature on known channel outros:
    // the phrase is stretched over many seconds (< 2.2 chars/s, total > 6.5s, or a
    // single word stretched > 3.5s, or a long outro with a very low-confidence lead token).
    let seg_dur = (segment.end - segment.start).max(0.0);
    if seg_dur > 6.5 {
        return true;
    }
    let content_chars = segment.text.chars().filter(|c| c.is_alphanumeric()).count();
    if seg_dur >= 3.0 && content_chars > 0 && (content_chars as f64 / seg_dur) < 2.2 {
        return true;
    }
    if segment.words.iter().any(|w| (w.end - w.start) > 3.5) {
        return true;
    }
    if seg_dur > 4.0 && probs.iter().copied().any(|p| p < 0.30) {
        return true;
    }
    false
}

fn min_loop_repeats(period: usize) -> usize {
    match period {
        1 => 8,
        2 => 5,
        _ => 4,
    }
}

fn rejoin_words(original: &str, words: &[WordTiming]) -> String {
    let spaced = original.trim().contains(' ');
    let sep = if spaced { " " } else { "" };
    words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(sep)
        .trim()
        .to_string()
}

fn trim_loop(segment: &TranscriptSegment) -> (TranscriptSegment, bool) {
    let tokens: Vec<String> = segment.words.iter().map(|w| plain_key(&w.text)).collect();
    let end = tokens.len();
    for period in 1..=MAX_LOOP_PERIOD {
        if end < period * min_loop_repeats(period) {
            continue;
        }
        let unit = &tokens[end - period..end];
        if !unit.iter().any(|t| !t.is_empty()) {
            continue;
        }
        let mut repeats = 1usize;
        while end >= period * (repeats + 1)
            && tokens[end - period * (repeats + 1)..end - period * repeats] == *unit
        {
            repeats += 1;
        }
        if repeats >= min_loop_repeats(period) {
            let keep = end - period * (repeats - KEEP_LOOP_REPEATS);
            let words = segment.words[..keep].to_vec();
            let text = rejoin_words(&segment.text, &words);
            let new_end = words
                .last()
                .map(|w| w.end.max(segment.start))
                .unwrap_or(segment.end);
            let mut trimmed = segment.clone();
            trimmed.words = words;
            trimmed.text = text;
            trimmed.end = new_end;
            return (trimmed, true);
        }
    }
    (segment.clone(), false)
}

fn normalize_envelope(seg: &mut TranscriptSegment) {
    if seg.words.is_empty() {
        return;
    }
    let min_start = seg
        .words
        .iter()
        .map(|w| w.start)
        .fold(f64::INFINITY, f64::min);
    let max_end = seg
        .words
        .iter()
        .map(|w| w.end)
        .fold(f64::NEG_INFINITY, f64::max);
    if min_start.is_finite() {
        seg.start = seg.start.min(min_start);
    }
    if max_end.is_finite() {
        seg.end = seg.end.max(max_end);
    }
}

/// Returns a cleaned copy of `transcript` with ASR hallucinations removed and envelopes normalized.
pub fn clean_transcript(transcript: &Transcript) -> Transcript {
    let mut kept: Vec<TranscriptSegment> = Vec::with_capacity(transcript.segments.len());
    let mut previous_key: Option<String> = None;
    let mut repeat_count: usize = 0;

    let mut dropped_credit = 0usize;
    let mut dropped_sound = 0usize;
    let mut dropped_outro = 0usize;
    let mut dropped_empty = 0usize;
    let mut dropped_repeat = 0usize;
    let mut trimmed_loops = 0usize;

    for seg in &transcript.segments {
        let text = seg.text.trim();
        if text.is_empty() {
            dropped_empty += 1;
            continue;
        }
        if is_credit(text) {
            dropped_credit += 1;
            continue;
        }
        if is_sound_tag(text) {
            dropped_sound += 1;
            continue;
        }
        if is_empty_or_punctuation_only(text) {
            dropped_empty += 1;
            continue;
        }
        if is_outro(text) && weak_evidence(seg) {
            dropped_outro += 1;
            continue;
        }

        let key = plain_key(text);
        if previous_key.as_deref() == Some(key.as_str()) {
            repeat_count += 1;
        } else {
            repeat_count = 0;
            previous_key = Some(key);
        }
        if repeat_count >= MAX_IDENTICAL_SEGMENTS {
            dropped_repeat += 1;
            continue;
        }

        let (mut clean_seg, did_trim) = trim_loop(seg);
        if did_trim {
            trimmed_loops += 1;
        }
        normalize_envelope(&mut clean_seg);
        kept.push(clean_seg);
    }

    if dropped_credit
        + dropped_sound
        + dropped_outro
        + dropped_empty
        + dropped_repeat
        + trimmed_loops
        > 0
    {
        tracing::info!(
            dropped_credit,
            dropped_sound,
            dropped_outro,
            dropped_empty,
            dropped_repeat,
            trimmed_loops,
            "ASR cleanup removed artifacts"
        );
    }

    let mut result = transcript.clone();
    result.segments = kept;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(text: &str, start: f64, end: f64) -> TranscriptSegment {
        TranscriptSegment {
            start,
            end,
            text: text.to_string(),
            words: Vec::new(),
            no_speech_prob: None,
            avg_logprob: None,
            speaker: None,
        }
    }

    fn word(text: &str, start: f64, end: f64, prob: Option<f32>) -> WordTiming {
        WordTiming {
            text: text.to_string(),
            start,
            end,
            prob,
            speaker: None,
        }
    }

    #[test]
    fn plain_key_strips_latin_accents_but_preserves_kana_dakuten_and_hangul() {
        assert_eq!(plain_key("Subtítulos realizados!"), "subtitulos realizados");
        assert_eq!(plain_key("café"), "cafe");
        // Kana dakuten MUST survive: が != か, ぱ != は
        assert_ne!(plain_key("がっこう"), plain_key("かっこう"));
        assert_ne!(plain_key("ぱん"), plain_key("はん"));
        assert_eq!(plain_key("がっこう"), "がっこう");
        // Hangul syllables MUST survive intact
        assert_eq!(plain_key("감사합니다"), "감사합니다");
    }

    #[test]
    fn credit_sound_and_outro_filters() {
        assert!(is_credit(
            "Subtítulos realizados por la comunidad de Amara.org"
        ));
        assert!(is_credit("字幕提供：テスト"));
        assert!(is_credit("자막 제공: 홍길동"));
        assert!(!is_credit("We watched a movie with subtitles yesterday."));

        assert!(is_sound_tag("[Music]"));
        assert!(is_sound_tag("(laughter) (applause)"));
        assert!(is_sound_tag("♪ ♫ ♪"));
        assert!(is_sound_tag("（音楽）"));
        assert!(!is_sound_tag("[Music] Hello everyone"));

        assert!(is_outro("Thanks for watching!"));
        assert!(is_outro("ご視聴ありがとうございました。"));
        assert!(is_outro("Don't forget to subscribe!"));
        assert!(is_outro("구독과 좋아요 부탁드립니다"));

        let transcript = Transcript {
            language: "en".to_string(),
            duration: 20.0,
            speech_regions: vec![],
            segments: vec![
                seg("Subtitles by Amara.org", 0.0, 1.0),
                seg("[Music]", 1.0, 2.0),
                seg("...", 2.0, 2.5),
                // Weak-evidence outro -> dropped
                TranscriptSegment {
                    no_speech_prob: Some(0.5),
                    ..seg("Thanks for watching!", 3.0, 4.0)
                },
                // Strong-evidence outro -> kept!
                TranscriptSegment {
                    no_speech_prob: Some(0.05),
                    avg_logprob: Some(-0.2),
                    ..seg("Thanks for watching!", 5.0, 6.0)
                },
            ],
        };
        let cleaned = clean_transcript(&transcript);
        assert_eq!(cleaned.segments.len(), 1);
        assert_eq!(cleaned.segments[0].start, 5.0);
    }

    #[test]
    fn collapses_identical_runs_and_trims_intra_segment_loops() {
        let mut loop_words = Vec::new();
        for i in 0..10 {
            loop_words.push(word(
                "hello",
                i as f64 * 0.2,
                (i + 1) as f64 * 0.2,
                Some(0.9),
            ));
        }
        let loop_seg = TranscriptSegment {
            start: 10.0,
            end: 12.0,
            text: ["hello"; 10].join(" "),
            words: loop_words,
            no_speech_prob: None,
            avg_logprob: None,
            speaker: None,
        };

        let transcript = Transcript {
            language: "en".to_string(),
            duration: 15.0,
            speech_regions: vec![],
            segments: vec![
                seg("Yeah", 0.0, 1.0),
                seg("Yeah", 1.0, 2.0),
                seg("Yeah", 2.0, 3.0),
                seg("Yeah", 3.0, 4.0), // 4th -> dropped
                seg("Yeah", 4.0, 5.0), // 5th -> dropped
                loop_seg,
            ],
        };
        let cleaned = clean_transcript(&transcript);
        assert_eq!(cleaned.segments.len(), 4);
        let trimmed = &cleaned.segments[3];
        assert_eq!(trimmed.words.len(), 2);
        assert_eq!(trimmed.text, "hello hello");
    }

    #[test]
    fn normalizes_parent_envelope_without_mutating_words() {
        let seg_with_words = TranscriptSegment {
            start: 2.0,
            end: 3.0,
            text: "hello world".to_string(),
            words: vec![
                word("hello", 1.8, 2.3, Some(0.9)),
                word("world", 2.4, 3.4, Some(0.95)),
            ],
            no_speech_prob: None,
            avg_logprob: None,
            speaker: None,
        };
        let t = Transcript {
            language: "en".to_string(),
            duration: 5.0,
            speech_regions: vec![],
            segments: vec![seg_with_words],
        };
        let cleaned = clean_transcript(&t);
        assert_eq!(cleaned.segments[0].start, 1.8);
        assert_eq!(cleaned.segments[0].end, 3.4);
        assert_eq!(cleaned.segments[0].words[0].start, 1.8);
    }

    #[test]
    fn all_credit_and_outro_tables_match_and_handle_nfkc_and_multiword_loops() {
        for marker in CREDIT_MARKERS {
            assert!(is_credit(marker), "credit marker failed: {marker}");
        }
        // Fullwidth NFKC credit should still match
        assert!(is_credit("Ａｍａｒａ．ｏｒｇ"));

        for outro in OUTRO_PHRASES {
            assert!(is_outro(outro), "outro phrase failed: {outro}");
        }

        // Period-2 intra-segment repetition loop (>= 5 repeats trimmed to 2)
        let mut p2_words = Vec::new();
        for i in 0..6 {
            let base = i as f64 * 0.4;
            p2_words.push(word("so", base, base + 0.15, Some(0.9)));
            p2_words.push(word("good", base + 0.15, base + 0.35, Some(0.9)));
        }
        let p2_seg = TranscriptSegment {
            start: 0.0,
            end: 2.4,
            text: p2_words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            words: p2_words,
            no_speech_prob: None,
            avg_logprob: None,
            speaker: None,
        };
        let t = Transcript {
            language: "en".into(),
            duration: 3.0,
            segments: vec![p2_seg],
            speech_regions: vec![],
        };
        let cleaned = clean_transcript(&t);
        assert_eq!(cleaned.segments[0].words.len(), 4);
        assert_eq!(cleaned.segments[0].text, "so good so good");
    }

    #[test]
    fn stretched_outro_hallucination_is_dropped_while_normal_spoken_outro_stays() {
        let stretched_hallucination = TranscriptSegment {
            start: 8.38,
            end: 21.81,
            text: "ご視聴ありがとうございました".into(),
            words: vec![
                word("ご", 8.38, 9.18, Some(0.24)),
                word("視", 9.28, 10.23, Some(0.98)),
                word("聴", 10.23, 11.23, Some(0.99)),
                word("ありがとうございました", 11.35, 21.81, Some(0.99)),
            ],
            no_speech_prob: Some(0.1),
            avg_logprob: Some(-0.2),
            speaker: None,
        };
        let real_spoken_outro = TranscriptSegment {
            start: 40.0,
            end: 42.1,
            text: "ご視聴ありがとうございました".into(),
            words: vec![
                word("ご", 40.0, 40.15, Some(0.92)),
                word("視聴", 40.15, 40.75, Some(0.96)),
                word("ありがとうございました", 40.75, 42.1, Some(0.97)),
            ],
            no_speech_prob: Some(0.05),
            avg_logprob: Some(-0.15),
            speaker: None,
        };
        let t = Transcript {
            language: "ja".into(),
            duration: 45.0,
            segments: vec![stretched_hallucination, real_spoken_outro],
            speech_regions: vec![],
        };
        let cleaned = clean_transcript(&t);
        assert_eq!(cleaned.segments.len(), 1);
        assert!((cleaned.segments[0].start - 40.0).abs() < 1e-3);
    }
}
