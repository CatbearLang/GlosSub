//! Language-pair linguistic paradigm guidance and boundary rules across all 10 supported languages.
//!
//! Preserves every insight from legacy `language_paradigms.py` (SOV→SVO, pro-drop, agglutinative
//! morphology, speech levels, aspect markers, natural dubbing register) expanded cleanly in crisp
//! English to cover all 10 languages equally well (`ja, ko, zh, es, en, fr, de, pt, it, ru`).

use crate::romanize::canonical_lang;

#[derive(Debug, Clone, Copy)]
pub struct LanguageParadigm {
    pub code: &'static str,
    pub name: &'static str,
    pub token_unit: &'static str,
    pub guidance: &'static str,
}

const PARADIGMS: &[LanguageParadigm] = &[
    LanguageParadigm {
        code: "ja",
        name: "Japanese",
        token_unit: "morphemes / word units (no spaces)",
        guidance: "Japanese: SOV word order and agglutinative morphology with frequent pro-drop (omitted subjects/objects inferred from context), nuanced politeness registers (plain/casual vs です・ます polite vs keigo), and expressive onomatopoeia. Group verb stems together with trailing inflections, negation (ない/ません), auxiliaries, case/topic particles (は/が/を/に/で), and sentence-final particles (ね/よ/か) when they express one meaning chunk. Reordering relative to SVO languages is completely normal—never force artificial 1-to-1 particle colorings, and always read the entire predicate before deciding tense or polarity.",
    },
    LanguageParadigm {
        code: "ko",
        name: "Korean",
        token_unit: "eojeol (space-separated grammatical units)",
        guidance: "Korean: SOV word order and agglutinative morphology with distinct speech levels (반말 casual, 해요체 polite, 합쇼체 formal). Preserve natural spaces between eojeol; a single eojeol often combines stem + case particle + tense + negation + speech-level ending. Group whole eojeol into cohesive meaning phrases matching the target expression; never split isolated syllables or color detached endings without real semantic equivalence.",
    },
    LanguageParadigm {
        code: "zh",
        name: "Chinese",
        token_unit: "characters / compounds (no spaces)",
        guidance: "Chinese: Analytic SVO language without word spaces. Group multi-character compounds, chengyu/four-character idioms, and split constructions (因为…所以…, 虽然…但是…) into complete meaning units. Keep aspect markers (了/过/着), measure words/classifiers, negation (不/没), and sentence-final modal particles (吗/吧/呢/啊) grouped with their predicate or noun phrase; do not invent tense from an isolated character.",
    },
    LanguageParadigm {
        code: "es",
        name: "Spanish",
        token_unit: "space-separated words",
        guidance: "Spanish: SVO order with frequent pro-drop subjects; verb inflection encodes person, tense, and mood directly. Choose natural spoken/dubbing register and maintain consistent tú/usted/vos pronouns per character relationship. Group object clitics (se lo, me la), contractions (al/del), reflexive pronouns, negation, articles, and verbal periphrases (ir a, acabar de, tener que) with their equivalent concept.",
    },
    LanguageParadigm {
        code: "en",
        name: "English",
        token_unit: "space-separated words",
        guidance: "English: SVO word order. Keep phrasal verbs (give up, run into, put off), auxiliaries, negation contractions (don't, wouldn't have), prepositional phrases, and idioms grouped together as single meaning chunks. One agglutinative word in another language frequently maps to several English words; match by meaning rather than surface word count.",
    },
    LanguageParadigm {
        code: "fr",
        name: "French",
        token_unit: "space-separated words",
        guidance: "French: SVO word order with distinct tu/vous register. Keep discontinuous negation (ne…pas/plus/jamais/rien), clitic pronoun clusters (je l'ai vu, il y en a), elisions (l', d', qu', n'), and compound tenses (passé composé, plus-que-parfait) grouped with their core verb or noun phrase.",
    },
    LanguageParadigm {
        code: "de",
        name: "German",
        token_unit: "space-separated words",
        guidance: "German: V2 main clauses, verb-final subordinate clauses, rich case inflection, du/Sie register, and separable verb prefixes (ruft … an, macht … auf). Use non-consecutive source indices when needed to group a separated prefix together with its verb stem when they express one meaning.",
    },
    LanguageParadigm {
        code: "pt",
        name: "Portuguese",
        token_unit: "space-separated words",
        guidance: "Portuguese: SVO order with frequent pro-drop subjects and natural você/tu register consistency. Group prepositional contractions (do/da/no/na/pelo/à), clitic pronouns (enclisis/proclisis), articles, negation, and progressive/auxiliary periphrases with their core phrase.",
    },
    LanguageParadigm {
        code: "it",
        name: "Italian",
        token_unit: "space-separated words",
        guidance: "Italian: SVO order with pro-drop subjects and tu/Lei register consistency. Group articulated prepositions (nel/dalla/sugli), combined clitics (glielo, ce ne), reflexive constructions, and compound past auxiliaries (essere/avere) with their equivalent meaning chunk.",
    },
    LanguageParadigm {
        code: "ru",
        name: "Russian",
        token_unit: "space-separated words",
        guidance: "Russian: Flexible word order driven by rich case inflection, null present-tense copula (быть), ты/вы register, and verb aspect pairs (imperfective vs perfective). Group prepositional phrases, negative concord (никто не), and aspectual predicates naturally without forcing target word order to mirror Russian syntax.",
    },
];

const FALLBACK_PARADIGM: LanguageParadigm = LanguageParadigm {
    code: "und",
    name: "Unknown",
    token_unit: "text units",
    guidance: "Group source units by cohesive meaning and translate into natural spoken target language.",
};

pub fn paradigm_for(lang: &str) -> &'static LanguageParadigm {
    let code = canonical_lang(lang);
    PARADIGMS
        .iter()
        .find(|p| p.code == code)
        .unwrap_or(&FALLBACK_PARADIGM)
}

pub fn language_name(lang: &str) -> &'static str {
    paradigm_for(lang).name
}

/// Dense scripts (CJK) pack more meaning per character and expand further into Latin/Cyrillic.
pub fn is_dense_script(lang: &str) -> bool {
    matches!(canonical_lang(lang).as_str(), "ja" | "zh" | "ko" | "yue")
}

/// Spaced scripts where a target alignment fragment must not slice inside an alphanumeric word.
pub fn is_spaced_script(lang: &str) -> bool {
    matches!(
        canonical_lang(lang).as_str(),
        "en" | "es" | "fr" | "de" | "pt" | "it" | "ru" | "ko"
    )
}

/// Checks that `[start_byte..end_byte]` in `text` does not cut through an alphanumeric word
/// in spaced target scripts (Spec §2.5 word-boundary guard).
pub fn valid_target_boundaries(
    text: &str,
    start_byte: usize,
    end_byte: usize,
    target_lang: Option<&str>,
) -> bool {
    let Some(lang) = target_lang else {
        return true;
    };
    if !is_spaced_script(lang) {
        return true;
    }
    if start_byte >= end_byte || end_byte > text.len() {
        return false;
    }
    if !text.is_char_boundary(start_byte) || !text.is_char_boundary(end_byte) {
        return false;
    }
    let slice = &text[start_byte..end_byte];
    let Some(first_ch) = slice.chars().next() else {
        return false;
    };
    let Some(last_ch) = slice.chars().last() else {
        return false;
    };

    if start_byte > 0
        && let Some(prev_ch) = text[..start_byte].chars().last()
        && prev_ch.is_alphanumeric()
        && first_ch.is_alphanumeric()
    {
        return false;
    }
    if end_byte < text.len()
        && let Some(next_ch) = text[end_byte..].chars().next()
        && last_ch.is_alphanumeric()
        && next_ch.is_alphanumeric()
    {
        return false;
    }
    true
}

/// Builds the language-pair guidance block injected into translation and alignment system prompts.
pub fn pair_guidance(source_lang: &str, target_lang: &str) -> String {
    let src = paradigm_for(source_lang);
    let tgt = paradigm_for(target_lang);
    let mut out = format!(
        "LANGUAGE PAIR GUIDANCE\nSource: {} ({}) — token unit: {}.\nTarget: {} ({}).\n{}\n",
        src.name, source_lang, src.token_unit, tgt.name, target_lang, src.guidance
    );
    if canonical_lang(source_lang) != canonical_lang(target_lang) {
        out.push_str(tgt.guidance);
        out.push('\n');
    }
    out.push_str(
        "Numbered token indices are surface addresses only. Equivalence may span multiple tokens \
         (including non-consecutive indices for split constructions) and reorder freely. Leave \
         content without a reliable counterpart ungrouped; honest neutral text beats a false match.",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ten_languages_have_dedicated_paradigms() {
        for code in crate::models::SUPPORTED_LANGUAGES {
            let p = paradigm_for(code);
            assert_eq!(p.code, code);
            assert!(!p.guidance.is_empty());
        }
    }

    #[test]
    fn target_boundary_guard_blocks_mid_word_slices_for_spaced_langs() {
        let s = "Hello world today";
        // "wor" inside "world" (bytes 6..9)
        assert!(!valid_target_boundaries(s, 6, 9, Some("en")));
        // "world" (bytes 6..11)
        assert!(valid_target_boundaries(s, 6, 11, Some("en")));
        // Works for Cyrillic/Russian too
        let ru = "Привет мир";
        let mid_end = "При".len();
        assert!(!valid_target_boundaries(ru, 0, mid_end, Some("ru")));
        assert!(valid_target_boundaries(ru, 0, "Привет".len(), Some("ru")));
        // Chinese allows character-level boundaries
        let zh = "你好世界";
        assert!(valid_target_boundaries(zh, 0, "你".len(), Some("zh")));
    }

    #[test]
    fn pair_guidance_includes_both_languages() {
        let g = pair_guidance("ja", "es");
        assert!(g.contains("Japanese"));
        assert!(g.contains("Spanish"));
        assert!(g.contains("SOV"));
        assert!(g.contains("tú/usted"));
    }
}
