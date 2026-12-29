//! Cache-friendly system prompts, compact wire payloads, and strict JSON Schemas for
//! Pass 0 (Show Bible), Pass 1 (Combined Translate + Color-Align + Study Notes),
//! Pass 2 (Alignment-Only Repair), and On-Demand Contextual Glosses (Spec §3).

use crate::models::{Cue, ShowBible};
use crate::pipeline::languages::{language_name, pair_guidance};
use serde_json::{Value, json};

pub const DEFAULT_MAX_GROUPS: usize = 8;

/// Formats a compact, deterministic Show Bible block (~150–350 tokens) to inject into
/// the static system prefix so prompt caching stays warm across every batch.
pub fn format_show_bible_block(bible: Option<&ShowBible>, title: &str) -> String {
    let mut lines = Vec::new();
    if !title.trim().is_empty() {
        lines.push(format!("Title: {}", title.trim()));
    }
    if let Some(b) = bible {
        if !b.tone.trim().is_empty() {
            lines.push(format!("Tone: {}", b.tone.trim()));
        }
        if !b.characters.is_empty() {
            lines.push("Characters & Registers:".to_string());
            for ch in &b.characters {
                let spk = ch
                    .speaker_id
                    .map(|id| format!("[S{id}] "))
                    .unwrap_or_default();
                lines.push(format!(
                    "- {spk}{} -> {} ({})",
                    ch.name_src.trim(),
                    ch.name_tgt.trim(),
                    ch.register.trim()
                ));
            }
        }
        if !b.glossary.is_empty() {
            lines.push("Glossary:".to_string());
            for term in &b.glossary {
                if let Some(note) = term.note.as_deref().filter(|n| !n.trim().is_empty()) {
                    lines.push(format!(
                        "- {} -> {} ({})",
                        term.src.trim(),
                        term.tgt.trim(),
                        note.trim()
                    ));
                } else {
                    lines.push(format!("- {} -> {}", term.src.trim(), term.tgt.trim()));
                }
            }
        }
        if !b.style_notes.trim().is_empty() {
            lines.push(format!("Style notes: {}", b.style_notes.trim()));
        }
    }
    if lines.is_empty() {
        return String::new();
    }
    format!(
        "SHOW BIBLE (follow strictly for consistency across batches)\n{}",
        lines.join("\n")
    )
}

// ===========================================================================
// Pass 0 — Episode Show Bible
// ===========================================================================

pub fn bible_system_prompt(source_lang: &str, target_lang: &str) -> String {
    let src_name = language_name(source_lang);
    let tgt_name = language_name(target_lang);
    format!(
        "You are a senior localization director preparing a compact Show Bible before subtitle \
         translation from {src_name} ({source_lang}) to {tgt_name} ({target_lang}).\n\
         Analyze the transcript lines and extract ONLY high-leverage facts that guarantee \
         consistency across independent translation batches:\n\
         1. Proper nouns (character names, places, organizations, recurring technical or fictional \
         terms) and their exact canonical rendering in {tgt_name}.\n\
         2. Speaker speech registers and pronoun choices (e.g., Speaker 0: casual/blunt, use \
         informal pronouns; Speaker 1: polite narrator).\n\
         3. Genre, overall tone, and 1–3 concise localization rules for this specific video.\n\
         Keep the entire Show Bible compact (~250–400 tokens). Never invent names or plot details \
         not grounded in the transcript or title. Return ONLY valid JSON matching the schema."
    )
}

pub fn bible_user_payload(cues: &[Cue], title: &str) -> String {
    let selected: Vec<&Cue> = if cues.len() <= 400 {
        cues.iter().collect()
    } else {
        // First 120 + evenly sampled middle 120 + last 80
        let mut picks = Vec::with_capacity(320);
        picks.extend(cues.iter().take(120));
        let mid_slice = &cues[120..(cues.len() - 80)];
        let step = (mid_slice.len() as f64 / 120.0).max(1.0);
        for k in 0..120 {
            let idx = ((k as f64) * step).floor() as usize;
            if let Some(c) = mid_slice.get(idx) {
                picks.push(c);
            }
        }
        picks.extend(cues.iter().skip(cues.len() - 80));
        picks
    };

    let mut out = String::new();
    if !title.trim().is_empty() {
        out.push_str(&format!("TITLE: {}\n", title.trim()));
    }
    out.push_str("TRANSCRIPT (format: id|speaker|text):\n");
    for cue in selected {
        if cue.text.trim().is_empty() {
            continue;
        }
        let spk = cue
            .speaker
            .map(|s| format!("S{s}"))
            .unwrap_or_else(|| "-".to_string());
        out.push_str(&format!("{}|{}|{}\n", cue.id, spk, cue.text.trim()));
    }
    out
}

pub fn bible_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["tone", "characters", "glossary", "style_notes"],
        "properties": {
            "tone": { "type": "string", "maxLength": 200 },
            "characters": {
                "type": "array",
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["speaker_id", "name_src", "name_tgt", "register"],
                    "properties": {
                        "speaker_id": { "type": ["integer", "null"] },
                        "name_src": { "type": "string" },
                        "name_tgt": { "type": "string" },
                        "register": { "type": "string", "maxLength": 120 }
                    }
                }
            },
            "glossary": {
                "type": "array",
                "maxItems": 30,
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["src", "tgt", "note"],
                    "properties": {
                        "src": { "type": "string" },
                        "tgt": { "type": "string" },
                        "note": { "type": ["string", "null"] }
                    }
                }
            },
            "style_notes": { "type": "string", "maxLength": 400 }
        }
    })
}

// ===========================================================================
// Pass 1 — Combined Translate + Color-Align (+ Optional Study Notes)
// ===========================================================================

pub fn combined_system_prompt(
    source_lang: &str,
    target_lang: &str,
    max_groups: usize,
    include_notes: bool,
    bible: Option<&ShowBible>,
    title: &str,
) -> String {
    let src_name = language_name(source_lang);
    let tgt_name = language_name(target_lang);
    let note_instruction = if include_notes {
        "- `n`: OPTIONAL high-signal learner study note (`null` for ordinary lines). Include ONLY \
         when the cue contains a genuinely non-obvious idiom, cultural reference, untranslatable \
         nuance, or notable grammar construction (at most ~20–25% of cues; NEVER spam notes on \
         routine phrases). Format: `{\"p\": \"<source phrase>\", \"cat\": \"idiom|grammar|nuance|culture\", \"text\": \"<concise explanation in target language>\"}`."
    } else {
        "- `n`: Always `null`."
    };

    let bible_block = format_show_bible_block(bible, title);
    let guidance = pair_guidance(source_lang, target_lang);

    let mut prompt = format!(
        "You are an expert subtitle translator and bilingual language-learning aligner translating \
         from {src_name} ({source_lang}) to {tgt_name} ({target_lang}).\n\n\
         For EVERY cue in TARGET_CUES, return ONE item with compact keys:\n\
         - `i`: exact integer cue id.\n\
         - `t`: natural, idiomatic subtitle translation in {tgt_name}.\n\
         - `g`: lexical color-alignment groups `[{{\"s\": [<src_token_indices>], \"t\": \"<verbatim_substring_of_t>\"}}]`.\n\
         {note_instruction}\n\n\
         TRANSLATION RULES\n\
         1. Write natural spoken {tgt_name}, never stiff dictionary glosses. Follow the SHOW BIBLE \
            strictly for names, register, pronouns, and terminology.\n\
         2. Preserve tone and register faithfully: colloquial, emotional, or vulgar dialogue stays \
            colloquial or vulgar—never censor or sanitize.\n\
         3. For `split` cues, inspect neighboring context to grasp the full sentence, then translate \
            ONLY the portion belonging to that cue so adjacent cues flow seamlessly without duplication.\n\
         4. Preserve mood, polarity, tense, and aspect accurately. Never flip an affirmative into a \
            negative or invent omitted actions. Read verb stems with all trailing inflections.\n\
         5. Keep subtitles concise and readable at normal speaking speed. Respect punctuation tone.\n\
         6. If a cue is purely non-speech noise (music/lyrics artifact/unintelligible filler), \
            return `\"t\": \"\"`, `\"g\": []`, `\"n\": null`.\n\n\
         ALIGNMENT RULES (STRICT)\n\
         7. `s` lists 0-based indices from that cue's numbered tokens. Every index must exist and \
            appear in AT MOST ONE group.\n\
         8. `t` inside each group MUST be an EXACT character-for-character verbatim substring of \
            the cue's translation `t` (same spelling, case, accents). Never paraphrase.\n\
         9. Target spans must NOT overlap. Order `g` by appearance in the translation.\n\
         10. Maximum {max_groups} groups per cue. Cover all equivalent ideas by grouping multi-word \
             expressions, phrasal verbs, auxiliaries, particles, articles, and inflections into \
             cohesive meaning chunks—never drop clauses or force 1-to-1 particle matches.\n\
         11. For repeated expressions, emit one group per occurrence in translation order.\n\
         12. Leave content without a reliable counterpart ungrouped.\n\
         13. CRITICAL — SEMANTIC REORDERING (SOV ↔ SVO): NEVER pair source indices monotonically \
             left-to-right (`0→first word, 1→second word`) when word order differs! For Japanese/Korean \
             into English/Spanish, the verb at the END of the source pairs with the verb near the \
             START of the translation, while locations/objects in the middle move to the end \
             (e.g., `0:これから 1:駅 2:まで 3:歩いて 4:行きます` ↔ `Ahora iré caminando hasta la estación` \
             → `[0]:\"Ahora\"`, `[3,4]:\"iré caminando\"`, `[1,2]:\"hasta la estación\"`; NEVER align `駅` with `caminando`).\n\n\
         {guidance}"
    );
    if !bible_block.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(&bible_block);
    }
    prompt.push_str(
        "\n\nReturn ONLY valid JSON conforming strictly to the output schema. No markdown fences or commentary.",
    );
    prompt
}

pub fn combined_schema(max_groups: usize) -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["i", "t", "g", "n"],
                    "properties": {
                        "i": { "type": "integer" },
                        "t": { "type": "string" },
                        "g": {
                            "type": "array",
                            "maxItems": max_groups,
                            "items": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["s", "t"],
                                "properties": {
                                    "s": {
                                        "type": "array",
                                        "items": { "type": "integer", "minimum": 0 }
                                    },
                                    "t": { "type": "string", "minLength": 1 }
                                }
                            }
                        },
                        "n": {
                            "anyOf": [
                                { "type": "null" },
                                {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["p", "cat", "text"],
                                    "properties": {
                                        "p": { "type": "string", "maxLength": 80 },
                                        "cat": {
                                            "type": "string",
                                            "enum": ["idiom", "grammar", "nuance", "culture"]
                                        },
                                        "text": { "type": "string", "maxLength": 220 }
                                    }
                                }
                            ]
                        }
                    }
                }
            }
        }
    })
}

// ===========================================================================
// Pass 1 (Translation-Only Variant — for `align=false` or `two_pass_mode=true`)
// ===========================================================================

pub fn translation_only_system_prompt(
    source_lang: &str,
    target_lang: &str,
    include_notes: bool,
    bible: Option<&ShowBible>,
    title: &str,
) -> String {
    let src_name = language_name(source_lang);
    let tgt_name = language_name(target_lang);
    let note_instruction = if include_notes {
        "- `n`: OPTIONAL high-signal learner study note (`null` for ordinary lines; only for \
         genuinely non-obvious idioms, cultural references, or grammar constructions, <=25% of cues)."
    } else {
        "- `n`: Always `null`."
    };
    let bible_block = format_show_bible_block(bible, title);
    let guidance = pair_guidance(source_lang, target_lang);

    let mut prompt = format!(
        "You are an expert subtitle translator translating from {src_name} ({source_lang}) \
         to {tgt_name} ({target_lang}).\n\n\
         For EVERY cue in TARGET_CUES, return ONE item:\n\
         - `i`: exact integer cue id.\n\
         - `t`: natural, idiomatic spoken subtitle translation in {tgt_name}.\n\
         {note_instruction}\n\n\
         RULES\n\
         1. Write natural spoken {tgt_name}. Follow the SHOW BIBLE for names, register, and glossary.\n\
         2. Preserve tone, emotion, polarity, tense, and aspect faithfully; never censor dialogue.\n\
         3. For `split` cues, read neighboring context for full meaning, then translate ONLY that cue's slice.\n\
         4. If a cue is purely non-speech noise/music artifact, return `\"t\": \"\"`, `\"n\": null`.\n\n\
         {guidance}"
    );
    if !bible_block.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(&bible_block);
    }
    prompt.push_str(
        "\n\nReturn ONLY valid JSON conforming strictly to the output schema. No markdown fences.",
    );
    prompt
}

pub fn translation_only_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["i", "t", "n"],
                    "properties": {
                        "i": { "type": "integer" },
                        "t": { "type": "string" },
                        "n": {
                            "anyOf": [
                                { "type": "null" },
                                {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["p", "cat", "text"],
                                    "properties": {
                                        "p": { "type": "string", "maxLength": 80 },
                                        "cat": {
                                            "type": "string",
                                            "enum": ["idiom", "grammar", "nuance", "culture"]
                                        },
                                        "text": { "type": "string", "maxLength": 220 }
                                    }
                                }
                            ]
                        }
                    }
                }
            }
        }
    })
}

/// Compact indexed wire payload for Pass 1 (cuts ~45% input tokens vs verbose JSON).
pub fn build_translate_user_payload(
    batch: &[&Cue],
    before: &[&Cue],
    after: &[&Cue],
    include_tokens: bool,
) -> String {
    let ids: Vec<String> = batch.iter().map(|c| c.id.to_string()).collect();
    let mut out = format!(
        "Translate{} ONLY these TARGET_CUES ids: [{}]\n",
        if include_tokens { " and align" } else { "" },
        ids.join(", ")
    );

    if !before.is_empty() {
        out.push_str("\nCONTEXT_BEFORE (read-only, do NOT output):\n");
        for c in before {
            let spk = c
                .speaker
                .map(|s| format!("S{s}"))
                .unwrap_or_else(|| "-".to_string());
            if !c.translation.trim().is_empty() {
                out.push_str(&format!(
                    "{}|{}|{} => {}\n",
                    c.id,
                    spk,
                    c.text.trim(),
                    c.translation.trim()
                ));
            } else {
                out.push_str(&format!("{}|{}|{}\n", c.id, spk, c.text.trim()));
            }
        }
    }

    out.push_str("\nTARGET_CUES:\n");
    for c in batch {
        let spk = c
            .speaker
            .map(|s| format!("S{s}"))
            .unwrap_or_else(|| "-".to_string());
        let split_tag = if c.is_split_long() { "|split" } else { "" };
        if include_tokens {
            let tokens = c.token_texts();
            let indexed = tokens
                .iter()
                .enumerate()
                .map(|(idx, tok)| format!("{idx}:{tok}"))
                .collect::<Vec<_>>()
                .join(" ");
            out.push_str(&format!("{}|{spk}{split_tag}|{indexed}\n", c.id));
        } else {
            out.push_str(&format!("{}|{spk}{split_tag}|{}\n", c.id, c.text.trim()));
        }
    }

    if !after.is_empty() {
        out.push_str("\nCONTEXT_AFTER (read-only, do NOT output):\n");
        for c in after {
            let spk = c
                .speaker
                .map(|s| format!("S{s}"))
                .unwrap_or_else(|| "-".to_string());
            out.push_str(&format!("{}|{}|{}\n", c.id, spk, c.text.trim()));
        }
    }

    out
}

// ===========================================================================
// Pass 2 — Alignment-Only Repair
// ===========================================================================

pub fn align_only_system_prompt(
    source_lang: &str,
    target_lang: &str,
    max_groups: usize,
    repair_note: bool,
) -> String {
    let src_name = language_name(source_lang);
    let tgt_name = language_name(target_lang);
    let guidance = pair_guidance(source_lang, target_lang);
    let extra = if repair_note {
        "\nREPAIR FOCUS: A previous alignment left meaningful units uncovered. Review the full \
         sentence and group broader meaning chunks (including auxiliaries, negation, particles, \
         and inflections when their meaning is reflected in the target fragment). Never fabricate \
         false pairings just to raise coverage.\n"
    } else {
        ""
    };

    format!(
        "You are a precise bilingual lexical aligner pairing {src_name} ({source_lang}) source \
         tokens with exact substrings in their {tgt_name} ({target_lang}) subtitle translation.\n\n\
         RULES\n\
         1. Return one entry per cue id with `g: [{{\"s\": [<0-based token indices>], \"t\": \"<exact verbatim substring of tgt>\"}}]`.\n\
         2. Every index in `s` must exist and appear in AT MOST ONE group per cue.\n\
         3. `t` MUST appear character-for-character inside `tgt` without overlapping other groups.\n\
         4. Maximum {max_groups} groups per cue, ordered by appearance in `tgt`.\n\
         5. Cover every genuinely equivalent meaning chunk; leave unmatched filler ungrouped.\n\
         6. CRITICAL — SEMANTIC REORDERING (SOV ↔ SVO): NEVER map indices monotonically left-to-right \
            when word order differs! Pair every source chunk strictly by meaning (e.g. in Japanese→Spanish, \
            a verb at the end like `歩いて行きます` aligns with `iré caminando`, and a destination like `駅まで` \
            aligns with `hasta la estación`—never align `駅` with `caminar`).\n\
         {extra}\n\
         {guidance}\n\n\
         Return ONLY valid JSON matching the schema. No markdown fences."
    )
}

pub fn align_only_schema(max_groups: usize) -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["cues"],
        "properties": {
            "cues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["i", "g"],
                    "properties": {
                        "i": { "type": "integer" },
                        "g": {
                            "type": "array",
                            "maxItems": max_groups,
                            "items": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["s", "t"],
                                "properties": {
                                    "s": {
                                        "type": "array",
                                        "items": { "type": "integer", "minimum": 0 }
                                    },
                                    "t": { "type": "string", "minLength": 1 }
                                }
                            }
                        }
                    }
                }
            }
        }
    })
}

pub fn build_align_user_payload(batch: &[&Cue]) -> String {
    let ids: Vec<String> = batch.iter().map(|c| c.id.to_string()).collect();
    let mut out = format!("Align ONLY these cue ids: [{}]\n\n", ids.join(", "));
    for c in batch {
        let tokens = c.token_texts();
        let indexed = tokens
            .iter()
            .enumerate()
            .map(|(idx, tok)| format!("{idx}:{tok}"))
            .collect::<Vec<_>>()
            .join(" ");
        out.push_str(&format!(
            "id={}\nsrc: {indexed}\ntgt: {}\n\n",
            c.id,
            c.translation.trim()
        ));
    }
    out
}

// ===========================================================================
// On-Demand Contextual Word / Phrase Gloss (Spec §3.5)
// ===========================================================================

pub fn gloss_system_prompt(
    source_lang: &str,
    target_lang: &str,
    bible: Option<&ShowBible>,
    title: &str,
) -> String {
    let src_name = language_name(source_lang);
    let tgt_name = language_name(target_lang);
    let bible_block = format_show_bible_block(bible, title);
    let mut prompt = format!(
        "You are a concise, crystal-clear language tutor explaining a {src_name} ({source_lang}) \
         expression to a {tgt_name} ({target_lang}) speaker, grounded in the exact subtitle \
         sentence where it appears.\n\
         Explain the clicked expression accurately IN CONTEXT (not just a generic dictionary entry). \
         Include its exact surface form, dictionary lemma, natural phonetic reading, part of speech, \
         contextual meaning, brief literal breakdown if idiomatic or compound, speech register, \
         concise grammar/usage note, and one fresh short example sentence with translation.\n\
         Write all explanations (`pos`, `contextual_meaning`, `literal_meaning`, `grammar_note`, \
         `example_tgt`) in {tgt_name}. Return ONLY valid JSON matching the schema."
    );
    if !bible_block.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(&bible_block);
    }
    prompt
}

pub fn gloss_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": [
            "surface",
            "lemma",
            "reading",
            "pos",
            "contextual_meaning",
            "literal_meaning",
            "register",
            "grammar_note",
            "example_src",
            "example_tgt"
        ],
        "properties": {
            "surface": { "type": "string" },
            "lemma": { "type": "string" },
            "reading": { "type": "string" },
            "pos": { "type": "string", "maxLength": 40 },
            "contextual_meaning": { "type": "string", "maxLength": 180 },
            "literal_meaning": { "type": "string", "maxLength": 160 },
            "register": {
                "type": "string",
                "enum": ["formal", "polite", "neutral", "casual", "slang", "literary"]
            },
            "grammar_note": { "type": "string", "maxLength": 320 },
            "example_src": { "type": "string", "maxLength": 160 },
            "example_tgt": { "type": "string", "maxLength": 180 }
        }
    })
}

pub fn build_gloss_user_payload(
    cue: &Cue,
    surface: &str,
    token_indices: Option<&[usize]>,
    before: Option<&Cue>,
    after: Option<&Cue>,
) -> String {
    let mut out = format!("CLICKED_EXPRESSION: {}\n", surface.trim());
    if let Some(indices) = token_indices
        && !indices.is_empty()
    {
        let tokens = cue.token_texts();
        let matched: Vec<&str> = indices
            .iter()
            .filter_map(|&idx| tokens.get(idx).copied())
            .collect();
        if !matched.is_empty() {
            out.push_str(&format!("TOKEN_SPAN: {}\n", matched.join(" ")));
        }
    }
    out.push_str(&format!("SENTENCE_SRC: {}\n", cue.text.trim()));
    if let Some(reading) = cue.reading.as_deref().filter(|r| !r.trim().is_empty()) {
        out.push_str(&format!("SENTENCE_READING: {}\n", reading.trim()));
    }
    if !cue.translation.trim().is_empty() {
        out.push_str(&format!("SENTENCE_TGT: {}\n", cue.translation.trim()));
    }
    if let Some(prev) = before {
        out.push_str(&format!("PREV_LINE: {}\n", prev.text.trim()));
    }
    if let Some(next) = after {
        out.push_str(&format!("NEXT_LINE: {}\n", next.text.trim()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{BibleCharacter, BibleGlossaryTerm};

    #[test]
    fn bible_block_and_schemas_are_well_formed() {
        let bible = ShowBible {
            tone: "Warm educational narration".to_string(),
            characters: vec![BibleCharacter {
                speaker_id: Some(0),
                name_src: "サム".to_string(),
                name_tgt: "Sam".to_string(),
                register: "Polite narrator (desu/masu)".to_string(),
            }],
            glossary: vec![BibleGlossaryTerm {
                src: "点字ブロック".to_string(),
                tgt: "tactile paving".to_string(),
                note: Some("Standard English accessibility term".to_string()),
            }],
            style_notes: "Keep explanations crisp and accessible.".to_string(),
        };

        let sys = combined_system_prompt("ja", "en", 8, true, Some(&bible), "Sample JP");
        assert!(sys.contains("SHOW BIBLE"));
        assert!(sys.contains("tactile paving"));
        assert!(sys.contains("LANGUAGE PAIR GUIDANCE"));

        assert_eq!(bible_schema()["additionalProperties"], json!(false));
        assert_eq!(combined_schema(8)["additionalProperties"], json!(false));
        assert_eq!(align_only_schema(8)["additionalProperties"], json!(false));
        assert_eq!(gloss_schema()["additionalProperties"], json!(false));
    }
}
