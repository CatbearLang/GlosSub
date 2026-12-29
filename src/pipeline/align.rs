//! Fail-closed deterministic lexical alignment sanitization, orphan punctuation absorption,
//! and bilateral coverage scoring (Spec §2.5).
//!
//! Every validation check fails closed on the individual GROUP, never on the cue: a malformed
//! or paraphrased group is dropped so the subtitle remains intact with clean colors.

use crate::models::{AlignmentGroup, Cue};
use crate::pipeline::languages::valid_target_boundaries;
use crate::pipeline::segment::content_weight;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Raw alignment group returned by an LLM (compact `s`/`t` or verbose `src`/`tgt` keys).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawAlignGroup {
    #[serde(default, alias = "src", alias = "src_word_idx")]
    pub s: Vec<usize>,
    #[serde(default, alias = "tgt", alias = "tgt_text")]
    pub t: String,
}

/// True for Unicode punctuation across ASCII, Latin-1, General Punctuation, CJK, and Arabic/Indic.
pub fn is_unicode_punctuation(c: char) -> bool {
    if c.is_ascii_punctuation() {
        return true;
    }
    let o = c as u32;
    matches!(
        o,
        0x00A1
            | 0x00AB
            | 0x00B7
            | 0x00BB
            | 0x00BF
            | 0x060C
            | 0x061B
            | 0x061F
            | 0x0964
            | 0x0965
            | 0x2010..=0x2027
            | 0x2030..=0x205E
            | 0x3001..=0x3003
            | 0x3008..=0x3011
            | 0x3014..=0x301F
            | 0x3030
            | 0x30FB
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE6B
            | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20
            | 0xFF3B..=0xFF40
            | 0xFF5B..=0xFF65
    )
}

fn is_punctuation_only(value: &str) -> bool {
    !value.trim().is_empty()
        && value
            .chars()
            .all(|c| c.is_whitespace() || is_unicode_punctuation(c))
}

/// Builds a case-insensitive, whitespace-flexible regex matching `needle` verbatim.
fn fragment_regex(needle: &str) -> Option<Regex> {
    let parts: Vec<String> = needle
        .split_whitespace()
        .filter(|p| !p.is_empty())
        .map(regex::escape)
        .collect();
    if parts.is_empty() {
        return None;
    }
    let pattern = format!("(?i){}", parts.join(r"\s+"));
    Regex::new(&pattern).ok()
}

/// Locates `needle` inside `haystack` starting at `start_byte` (falling back to byte 0).
///
/// Returns `(start_byte, end_byte)` into `haystack`.
pub fn find_fragment(haystack: &str, needle: &str, start_byte: usize) -> Option<(usize, usize)> {
    let re = fragment_regex(needle)?;
    let clamped = start_byte.min(haystack.len());
    let search_from = if haystack.is_char_boundary(clamped) {
        clamped
    } else {
        0
    };
    if let Some(m) = re.find(&haystack[search_from..]) {
        return Some((search_from + m.start(), search_from + m.end()));
    }
    re.find(haystack).map(|m| (m.start(), m.end()))
}

/// Locates the first occurrence of `fragment` in `text` that does NOT overlap any span in `claimed`.
///
/// Handles repeated words/phrases (e.g., `"Run, run, run"`) by advancing cleanly past already
/// claimed byte intervals so every occurrence gets its own distinct span.
pub fn find_unclaimed_fragment(
    text: &str,
    fragment: &str,
    claimed: &[(usize, usize)],
) -> Option<(usize, usize)> {
    let re = fragment_regex(fragment)?;
    let mut cursor = 0usize;
    while cursor <= text.len() {
        let m = re.find(&text[cursor..])?;
        let start = cursor + m.start();
        let end = cursor + m.end();
        if start == end {
            return None;
        }
        if let Some(&(_cs, ce)) = claimed.iter().find(|&&(s, e)| start < e && s < end) {
            // Advance past the conflicting claimed span (or at least one character past start).
            let next_char_after_start = text[start..]
                .chars()
                .next()
                .map(|c| start + c.len_utf8())
                .unwrap_or(text.len() + 1);
            cursor = ce.max(next_char_after_start);
            continue;
        }
        return Some((start, end));
    }
    None
}

/// Expands non-overlapping byte spans to absorb adjacent punctuation-only gaps so commas,
/// quotes, and periods stay attached to their phrase instead of becoming isolated columns.
pub fn include_adjacent_punctuation(text: &str, spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut result = spans.to_vec();
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by_key(|&i| spans[i].0);

    for (pos, &idx) in order.iter().enumerate() {
        let (mut start, mut end) = result[idx];
        if pos == 0 && start <= text.len() && is_punctuation_only(&text[..start]) {
            start = 0;
        }
        let next_start = if pos + 1 < order.len() {
            spans[order[pos + 1]].0
        } else {
            text.len()
        };
        if end <= next_start && next_start <= text.len() {
            let gap = &text[end..next_start];
            if is_punctuation_only(gap) {
                end += gap.trim_end().len();
            }
        }
        result[idx] = (start, end);
    }
    result
}

fn byte_to_char_index(text: &str, byte_idx: usize) -> usize {
    text[..byte_idx.min(text.len())].chars().count()
}

/// Sanitizes raw LLM alignment groups for `cue` (fail-closed per group, Spec §2.5).
///
/// Enforces in order:
/// 1. Translation and source tokens must be non-empty.
/// 2. Every `src` index is within `0..tokens.len()` and not already claimed by another group.
/// 3. `tgt` occurs verbatim (case-/whitespace-flexible) in an unclaimed span of `cue.translation`.
/// 4. Target span respects word boundaries for spaced target languages (`en, es, fr, de, pt, it, ru, ko`).
/// 5. Target spans do not overlap.
/// 6. Surviving groups are sorted by `tgt_start` ascending, truncated to `max_groups`, and assigned
///    deterministic palette colors `0, 1, 2, ...` (`color % 8` in renderers) in target appearance order.
/// 7. `tgt_start` and `tgt_end` store **Unicode scalar character offsets** into `cue.translation`.
pub fn sanitize_groups(
    cue: &Cue,
    raw_groups: &[RawAlignGroup],
    max_groups: usize,
    target_lang: Option<&str>,
) -> Vec<AlignmentGroup> {
    let tokens = cue.token_texts();
    let translation = cue.translation.as_str();
    if translation.trim().is_empty() || tokens.is_empty() || max_groups == 0 {
        return Vec::new();
    }

    let n_tokens = tokens.len();
    let mut claimed_src: HashSet<usize> = HashSet::new();
    let mut accepted: Vec<(usize, usize, Vec<usize>, String)> = Vec::new();

    for raw in raw_groups {
        if raw.s.is_empty() || raw.s.iter().any(|&i| i >= n_tokens) {
            continue;
        }
        let mut idx = raw.s.clone();
        idx.sort_unstable();
        idx.dedup();
        if idx.iter().any(|i| claimed_src.contains(i)) {
            continue;
        }

        let frag = raw.t.trim();
        if frag.is_empty() {
            continue;
        }

        let claimed_spans: Vec<(usize, usize)> =
            accepted.iter().map(|&(s, e, _, _)| (s, e)).collect();
        let Some((start, end)) = find_unclaimed_fragment(translation, frag, &claimed_spans) else {
            continue;
        };
        if !valid_target_boundaries(translation, start, end, target_lang) {
            continue;
        }
        if accepted.iter().any(|&(s, e, _, _)| start < e && s < end) {
            continue;
        }

        for &i in &idx {
            claimed_src.insert(i);
        }
        accepted.push((start, end, idx, translation[start..end].to_string()));
    }

    accepted.sort_by_key(|&(start, _, _, _)| start);
    accepted
        .into_iter()
        .take(max_groups)
        .enumerate()
        .map(|(color_idx, (start_b, end_b, src, tgt))| AlignmentGroup {
            color: (color_idx % 8) as u8,
            src,
            tgt,
            tgt_start: Some(byte_to_char_index(translation, start_b)),
            tgt_end: Some(byte_to_char_index(translation, end_b)),
        })
        .collect()
}

/// Absorbs unclaimed punctuation-only source tokens into their adjacent preceding (else following)
/// alignment group so punctuation never floats uncolored between words.
pub fn attach_orphans(cue: &mut Cue) -> usize {
    let tokens: Vec<String> = cue
        .token_texts()
        .into_iter()
        .map(ToString::to_string)
        .collect();
    if cue.groups.is_empty() || tokens.is_empty() {
        return 0;
    }

    let mut owner: HashMap<usize, usize> = HashMap::new();
    for (gi, g) in cue.groups.iter().enumerate() {
        for &idx in &g.src {
            owner.entry(idx).or_insert(gi);
        }
    }

    let mut absorbed = 0usize;
    let mut changed = true;
    while changed {
        changed = false;
        for (i, token) in tokens.iter().enumerate() {
            if owner.contains_key(&i) || !is_punctuation_only(token) {
                continue;
            }
            let target_group = i
                .checked_sub(1)
                .and_then(|prev| owner.get(&prev).copied())
                .or_else(|| owner.get(&(i + 1)).copied());
            if let Some(gi) = target_group {
                let src = &mut cue.groups[gi].src;
                src.push(i);
                src.sort_unstable();
                src.dedup();
                owner.insert(i, gi);
                absorbed += 1;
                changed = true;
            }
        }
    }

    absorbed
}

/// Bilateral content coverage `(min(src_cov, tgt_cov), src_cov + tgt_cov)` ignoring punctuation.
///
/// The first tuple element is used as the Pass 2 automatic repair threshold (`< 0.85`).
pub fn alignment_quality(cue: &Cue, groups: &[AlignmentGroup]) -> (f64, f64) {
    let tokens = cue.token_texts();
    let source_total: usize = tokens.iter().map(|t| content_weight(t)).sum();
    let owned: HashSet<usize> = groups
        .iter()
        .flat_map(|g| g.src.iter().copied())
        .filter(|&i| i < tokens.len())
        .collect();
    let source_covered: usize = owned.iter().map(|&i| content_weight(tokens[i])).sum();
    let src_cov = source_covered as f64 / source_total.max(1) as f64;

    let target = cue.translation.as_str();
    let target_total = content_weight(target);
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for g in groups {
        if let Some(found) = find_unclaimed_fragment(target, &g.tgt, &spans) {
            spans.push(found);
        }
    }
    let target_covered: usize = spans
        .iter()
        .map(|&(s, e)| content_weight(&target[s..e]))
        .sum();
    let tgt_cov = target_covered as f64 / target_total.max(1) as f64;

    (src_cov.min(tgt_cov), src_cov + tgt_cov)
}

/// Convenience helper returning the primary bilateral coverage score `min(src_cov, tgt_cov)` in `0.0..=1.0`.
pub fn cue_coverage_score(cue: &Cue) -> f64 {
    alignment_quality(cue, &cue.groups).0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cue(text: &str, tokens: &[&str], translation: &str) -> Cue {
        Cue {
            id: 0,
            start: 0.0,
            end: 3.0,
            text: text.to_string(),
            translation: translation.to_string(),
            reading: None,
            reading_spans: vec![],
            words: vec![],
            lexical_tokens: tokens.iter().map(|s| s.to_string()).collect(),
            groups: vec![],
            alignment_coverage: None,
            note: None,
            speaker: None,
            sentence_id: None,
            flags: vec![],
        }
    }

    #[test]
    fn sanitize_orders_by_target_appearance_and_assigns_deterministic_colors() {
        let cue = test_cue(
            "私は猫が好きです",
            &["私", "は", "猫", "が", "好き", "です"],
            "I love cats",
        );
        // Model returns groups in Japanese SOV order (I -> cats -> love)
        let raw = vec![
            RawAlignGroup {
                s: vec![0, 1],
                t: "I".into(),
            },
            RawAlignGroup {
                s: vec![2, 3],
                t: "cats".into(),
            },
            RawAlignGroup {
                s: vec![4, 5],
                t: "love".into(),
            },
        ];
        let groups = sanitize_groups(&cue, &raw, 8, Some("en"));
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].tgt, "I");
        assert_eq!(groups[0].color, 0);
        assert_eq!(groups[0].tgt_start, Some(0));
        assert_eq!(groups[0].tgt_end, Some(1));

        assert_eq!(groups[1].tgt, "love");
        assert_eq!(groups[1].color, 1);
        assert_eq!(groups[1].src, vec![4, 5]);

        assert_eq!(groups[2].tgt, "cats");
        assert_eq!(groups[2].color, 2);
        assert_eq!(groups[2].src, vec![2, 3]);

        let (min_cov, _) = alignment_quality(&cue, &groups);
        assert!((min_cov - 1.0).abs() < 1e-6);
    }

    #[test]
    fn sanitize_rejects_out_of_bounds_duplicates_paraphrases_and_midword_splits() {
        let cue = test_cue(
            "Hola mundo bonito",
            &["Hola", "mundo", "bonito"],
            "Hello wonderful world",
        );
        let raw = vec![
            RawAlignGroup {
                s: vec![99],
                t: "Hello".into(),
            }, // OOB
            RawAlignGroup {
                s: vec![0],
                t: "Hello".into(),
            }, // valid
            RawAlignGroup {
                s: vec![0],
                t: "world".into(),
            }, // duplicate src index
            RawAlignGroup {
                s: vec![1],
                t: "planet".into(),
            }, // paraphrased (not in translation)
            RawAlignGroup {
                s: vec![2],
                t: "wonder".into(),
            }, // mid-word split of "wonderful"
            RawAlignGroup {
                s: vec![1],
                t: "world".into(),
            }, // valid
        ];
        let groups = sanitize_groups(&cue, &raw, 8, Some("en"));
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].tgt, "Hello");
        assert_eq!(groups[1].tgt, "world");
    }

    #[test]
    fn handles_repeated_phrases_and_absorbs_punctuation_orphans() {
        let mut cue = test_cue("走れ、走れ！", &["走れ", "、", "走れ", "！"], "Run, run!");
        let raw = vec![
            RawAlignGroup {
                s: vec![0],
                t: "Run".into(),
            },
            RawAlignGroup {
                s: vec![2],
                t: "run".into(),
            },
        ];
        cue.groups = sanitize_groups(&cue, &raw, 8, Some("en"));
        assert_eq!(cue.groups.len(), 2);
        assert_eq!(cue.groups[0].tgt, "Run");
        assert_eq!(cue.groups[1].tgt, "run");
        assert_ne!(cue.groups[0].tgt_start, cue.groups[1].tgt_start);

        let absorbed = attach_orphans(&mut cue);
        assert_eq!(absorbed, 2);
        assert_eq!(cue.groups[0].src, vec![0, 1]);
        assert_eq!(cue.groups[1].src, vec![2, 3]);
    }

    #[test]
    fn unicode_scalar_char_offsets_are_exact_with_multibyte_target() {
        let cue = test_cue("おはよう", &["おはよう"], "¡Buenos días!");
        let raw = vec![RawAlignGroup {
            s: vec![0],
            t: "Buenos días".into(),
        }];
        let groups = sanitize_groups(&cue, &raw, 8, Some("es"));
        assert_eq!(groups.len(), 1);
        // '¡' is 1 Unicode scalar char (2 UTF-8 bytes), "Buenos días" is 11 chars -> 1..12
        assert_eq!(groups[0].tgt_start, Some(1));
        assert_eq!(groups[0].tgt_end, Some(12));
        let extracted: String = cue
            .translation
            .chars()
            .skip(groups[0].tgt_start.unwrap())
            .take(groups[0].tgt_end.unwrap() - groups[0].tgt_start.unwrap())
            .collect();
        assert_eq!(extracted, "Buenos días");
    }
}
