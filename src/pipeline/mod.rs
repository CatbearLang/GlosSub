//! Subtitle processing & LLM orchestration pipeline.
//!
//! Stages:
//! 1. [`cleanup`] — Deterministic ASR hallucination removal (credits, weak outros, sound tags, loops).
//! 2. [`segment`] — Subtitle segmentation, Japanese kanji-kana cut guard, VAD speech fitting, and
//!    learner reading-time extension.
//! 3. [`languages`] — 10-language linguistic paradigm guidance & target word-boundary guards.
//! 4. [`prompts`] — Cache-friendly system prompts, compact indexed payloads, and strict JSON Schemas.
//! 5. [`align`] — Fail-closed deterministic alignment sanitization, orphan absorption, and coverage.
//! 6. [`translate`] — Pass 0 Show Bible, Pass 1 combined translate+align, automatic Pass 2 repair.
//! 7. [`gloss`] — On-demand contextual word/phrase tutor explanations.

pub mod align;
pub mod cleanup;
pub mod gloss;
pub mod languages;
pub mod prompts;
pub mod segment;
pub mod translate;

use crate::error::Result;
use crate::models::{Cue, CueList, Transcript};
use crate::providers::LlmProvider;
use crate::romanize::{populate_readings, refine_readings_from_context};
use std::sync::Arc;

pub use align::{
    RawAlignGroup, alignment_quality, attach_orphans, cue_coverage_score, find_fragment,
    find_unclaimed_fragment, include_adjacent_punctuation, sanitize_groups,
};
pub use cleanup::{clean_transcript, is_credit, is_outro, is_sound_tag, plain_key};
pub use gloss::{GlossParams, generate_gloss};
pub use languages::{language_name, pair_guidance, paradigm_for, valid_target_boundaries};
pub use segment::{
    SegmentRules, conjunctions_for, content_weight, display_width, extend_for_reading,
    fit_cues_to_speech, is_cjk, join_words, legal_cut, prepare_lexical_tokens, reading_duration,
    reading_time, realign_japanese_words, segment_transcript,
};
pub use translate::{
    PipelineHooks, TranslationOptions, TranslationResult, clean_translation, generate_show_bible,
    length_budget, translate_and_align, translate_and_align_with_checkpoint,
};

/// Prepares a raw ASR [`Transcript`] into speech-fitted, romanized [`CueList`] ready for translation.
pub fn prepare_from_transcript(
    transcript: &Transcript,
    rules: &SegmentRules,
    source_lang_override: Option<&str>,
    target_lang: &str,
) -> CueList {
    let mut cue_list = segment_transcript(transcript, rules, source_lang_override, target_lang);
    if !transcript.speech_regions.is_empty() && transcript.duration > 0.0 {
        fit_cues_to_speech(
            &mut cue_list.cues,
            &transcript.speech_regions,
            &cue_list.source_lang,
            transcript.duration,
        );
    }
    realign_japanese_words(&mut cue_list.cues, &cue_list.source_lang);
    prepare_lexical_tokens(&mut cue_list.cues, &cue_list.source_lang);
    populate_readings(&mut cue_list.cues, &cue_list.source_lang);
    cue_list
}

/// Prepares externally imported cues (SRT/VTT/ASS) for translation without altering their timing.
pub fn prepare_imported_cues(
    cues: Vec<Cue>,
    source_lang: &str,
    target_lang: &str,
    duration_sec: Option<f64>,
) -> CueList {
    let mut list = CueList::new(source_lang, target_lang, cues);
    list.media_duration_sec = duration_sec;
    prepare_lexical_tokens(&mut list.cues, source_lang);
    populate_readings(&mut list.cues, source_lang);
    list
}

/// Executes translation, alignment, and (for ASR cues) dual-line learner reading-time extension.
pub async fn run_translation_pipeline(
    provider: Arc<dyn LlmProvider>,
    cue_list: &mut CueList,
    options: &TranslationOptions,
    hooks: &PipelineHooks,
    is_asr_source: bool,
) -> Result<TranslationResult> {
    let result = translate_and_align(provider, &mut cue_list.cues, options, hooks).await?;
    cue_list.show_bible = result.show_bible.clone();
    cue_list.target_lang = options.target_lang.clone();

    if is_asr_source {
        let duration = cue_list
            .media_duration_sec
            .unwrap_or_else(|| cue_list.cues.last().map(|c| c.end + 5.0).unwrap_or(0.0));
        if duration > 0.0 {
            extend_for_reading(&mut cue_list.cues, &cue_list.source_lang, duration);
        }
    }

    populate_readings(&mut cue_list.cues, &cue_list.source_lang);
    refine_readings_from_context(
        &mut cue_list.cues,
        &cue_list.source_lang,
        cue_list.show_bible.as_ref(),
    );
    cue_list.updated_at = chrono::Utc::now();
    Ok(result)
}
