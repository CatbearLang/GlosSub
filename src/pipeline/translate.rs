//! Next-Gen LLM Translation & Color-Alignment Engine (Spec §3).
//!
//! Orchestrates:
//! - **Pass 0 (Show Bible):** Compact consistency guide extracted once for episodes with `>= 8` cues.
//! - **Pass 1 (Combined Translate + Color-Align + Study Notes):** Bounded concurrent batching
//!   (`batch_size = 25`, `context_window = 6`, `concurrency = provider.recommended_concurrency()`),
//!   length-ratio sanity guard (`4.0×` Latin / `6.0×` CJK, floor 60 chars), confirming retry on
//!   declined noise cues, and recursive halving with full surrounding context on malformed/missing
//!   items.
//! - **Pass 2 (Alignment-Only Repair):** Automatically triggers when `two_pass_mode` or
//!   `provider.prefers_two_pass()` is true OR when a batch's bilateral alignment coverage drops
//!   below `0.85`, updating cues monotonically only when coverage improves.
//! - Cooperative cancellation via [`CancellationToken`], incremental per-batch checkpoint callbacks,
//!   and exact [`LlmUsage`] token accounting.

use crate::error::{GlossubError, Result};
use crate::models::{Cue, CueNote, JobStage, NoteCategory, ShowBible};
use crate::pipeline::align::{
    RawAlignGroup, alignment_quality, attach_orphans, cue_coverage_score, sanitize_groups,
};
use crate::pipeline::languages::is_dense_script;
use crate::pipeline::prompts::{
    DEFAULT_MAX_GROUPS, align_only_schema, align_only_system_prompt, bible_schema,
    bible_system_prompt, bible_user_payload, build_align_user_payload,
    build_translate_user_payload, combined_schema, combined_system_prompt, translation_only_schema,
    translation_only_system_prompt,
};
use crate::pipeline::segment::prepare_lexical_tokens;
use crate::providers::{LlmProvider, LlmUsage, StructuredRequest, complete_typed};
use crate::romanize::populate_readings;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

const MIN_CUES_FOR_BIBLE: usize = 8;
const PASS2_COVERAGE_THRESHOLD: f64 = 0.85;
const PASS2_BATCH_SIZE: usize = 20;

const MAX_LENGTH_RATIO_LATIN: f64 = 4.0;
const MAX_LENGTH_RATIO_DENSE: f64 = 6.0;
const MIN_LENGTH_FLOOR: f64 = 60.0;

const MAX_DECLINED_SHARE: f64 = 0.10;
const MIN_DECLINED_ALLOWED: usize = 4;

/// Configuration for running the translation + alignment pipeline.
#[derive(Debug, Clone)]
pub struct TranslationOptions {
    pub source_lang: String,
    pub target_lang: String,
    pub title: String,
    pub batch_size: usize,
    pub context_window: usize,
    pub concurrency: Option<usize>,
    pub max_groups: usize,
    pub align: bool,
    pub study_notes: bool,
    pub enable_show_bible: bool,
    pub two_pass_mode: bool,
    pub existing_bible: Option<ShowBible>,
    /// Cue IDs already restored from a previous checkpoint (also skipped within partial batches).
    pub already_translated_ids: HashSet<usize>,
    pub model: Option<String>,
    pub effort: Option<String>,
}

impl Default for TranslationOptions {
    fn default() -> Self {
        Self {
            source_lang: "ja".to_string(),
            target_lang: "en".to_string(),
            title: String::new(),
            batch_size: 25,
            context_window: 6,
            concurrency: None,
            max_groups: DEFAULT_MAX_GROUPS,
            align: true,
            study_notes: true,
            enable_show_bible: true,
            two_pass_mode: false,
            existing_bible: None,
            already_translated_ids: HashSet::new(),
            model: None,
            effort: None,
        }
    }
}

/// Callback invoked when Pass 0 completes with a newly generated Show Bible.
pub type BibleCallback = Arc<dyn Fn(&ShowBible) + Send + Sync>;
/// Callback invoked after every finished batch: `(batches_done, batches_total, all_cues_snapshot)`.
pub type CheckpointCallback = Arc<dyn Fn(usize, usize, &[Cue]) + Send + Sync>;
/// Callback invoked on stage progress updates: `(stage, stage_progress_0_to_1, message)`.
pub type ProgressCallback = Arc<dyn Fn(JobStage, f64, &str) + Send + Sync>;

type Pass1BatchJobResult = Result<(usize, (usize, usize), BatchOutcome)>;

/// Optional progress, Show Bible, checkpoint, and cancellation hooks.
#[derive(Clone, Default)]
pub struct PipelineHooks {
    pub on_bible: Option<BibleCallback>,
    /// Fired after every completed batch: `(batches_done, batches_total, all_cues_snapshot)`.
    pub on_checkpoint: Option<CheckpointCallback>,
    /// Fired with `(stage, stage_progress_0_to_1, message)`.
    pub on_progress: Option<ProgressCallback>,
    pub cancel: CancellationToken,
}

/// Summary and accounting returned when translation & alignment complete.
#[derive(Debug, Clone, Default)]
pub struct TranslationResult {
    pub show_bible: Option<ShowBible>,
    pub usage: LlmUsage,
    pub model_used: String,
    pub batches_total: usize,
    pub batches_completed: usize,
    pub pass2_repaired_cues: usize,
    pub declined_cues: usize,
}

// ===========================================================================
// Wire Deserialization Structs (Accept Compact AND Verbose Keys)
// ===========================================================================

#[derive(Debug, Clone, Deserialize)]
struct RawNote {
    #[serde(default, alias = "phrase")]
    p: String,
    #[serde(alias = "kind", alias = "c")]
    cat: NoteCategory,
    #[serde(default, alias = "explanation", alias = "e")]
    text: String,
}

impl RawNote {
    fn into_cue_note(self) -> Option<CueNote> {
        let phrase = self.p.trim().to_string();
        let explanation = self.text.trim().to_string();
        if phrase.is_empty() || explanation.is_empty() {
            return None;
        }
        Some(CueNote {
            phrase,
            kind: self.cat,
            explanation,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawCombinedItem {
    #[serde(alias = "id")]
    i: usize,
    #[serde(default, alias = "translation")]
    t: String,
    #[serde(default, alias = "groups")]
    g: Vec<RawAlignGroup>,
    #[serde(default, alias = "note")]
    n: Option<RawNote>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawCombinedResponse {
    #[serde(default, alias = "cues")]
    items: Vec<RawCombinedItem>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawAlignEntry {
    #[serde(alias = "id")]
    i: usize,
    #[serde(default, alias = "groups")]
    g: Vec<RawAlignGroup>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawAlignResponse {
    #[serde(default, alias = "items")]
    cues: Vec<RawAlignEntry>,
}

// ===========================================================================
// Translation Helpers & Sanity Guards
// ===========================================================================

/// Undoes literal JSON escape sequences LLMs occasionally leak inside text fields.
pub fn clean_translation(text: &str) -> String {
    text.replace(r#"\""#, "\"")
        .replace(r"\'", "'")
        .replace(r"\n", " ")
        .trim()
        .to_string()
}

/// Maximum plausible translation length in characters for a source line (Spec §3.4).
pub fn length_budget(source_text: &str, source_lang: &str) -> f64 {
    let ratio = if is_dense_script(source_lang) {
        MAX_LENGTH_RATIO_DENSE
    } else {
        MAX_LENGTH_RATIO_LATIN
    };
    let src_chars = source_text.chars().count() as f64;
    (src_chars * ratio).max(MIN_LENGTH_FLOOR)
}

#[derive(Debug, Clone)]
struct AcceptedCueResult {
    translation: String,
    raw_groups: Vec<RawAlignGroup>,
    note: Option<CueNote>,
    /// True if combined Pass 1 fell back to translation-only for this cue.
    needs_pass2_align: bool,
}

#[derive(Debug, Default)]
struct BatchOutcome {
    accepted: HashMap<usize, AcceptedCueResult>,
    // Keep the original error only for a spoken cue that failed even in isolation.
    failure: Option<GlossubError>,
    usage: LlmUsage,
    model_used: String,
}

impl BatchOutcome {
    fn merge(&mut self, other: Self) {
        self.usage.accumulate(&other.usage);
        if self.model_used.is_empty() {
            self.model_used = other.model_used;
        }
        self.failure = self.failure.take().or(other.failure);
        self.accepted.extend(other.accepted);
    }
}

fn check_cancelled(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        Err(GlossubError::Cancelled)
    } else {
        Ok(())
    }
}

async fn run_cancellable<F, T>(cancel: &CancellationToken, fut: F) -> Result<T>
where
    F: Future<Output = Result<T>>,
{
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(GlossubError::Cancelled),
        res = fut => res,
    }
}

fn validate_pass1_items(
    items: Vec<RawCombinedItem>,
    batch: &[Cue],
    source_lang: &str,
    include_notes: bool,
    needs_pass2_align: bool,
) -> (
    HashMap<usize, AcceptedCueResult>,
    Vec<usize>,
    HashSet<usize>,
) {
    let by_id: HashMap<usize, &Cue> = batch.iter().map(|c| (c.id, c)).collect();
    let mut good: HashMap<usize, AcceptedCueResult> = HashMap::new();
    let mut bad: Vec<usize> = Vec::new();
    let mut declined: HashSet<usize> = HashSet::new();
    let mut seen: HashSet<usize> = HashSet::new();

    for item in items {
        let Some(&cue) = by_id.get(&item.i) else {
            continue;
        };
        if !seen.insert(item.i) {
            continue;
        }
        let cleaned = clean_translation(&item.t);
        if cleaned.is_empty() {
            if cue.text.trim().is_empty() || cue.is_music() {
                good.insert(
                    item.i,
                    AcceptedCueResult {
                        translation: String::new(),
                        raw_groups: Vec::new(),
                        note: None,
                        needs_pass2_align: false,
                    },
                );
            } else {
                declined.insert(item.i);
                bad.push(item.i);
            }
            continue;
        }
        if !cue.text.trim().is_empty()
            && (cleaned.chars().count() as f64) > length_budget(&cue.text, source_lang)
        {
            tracing::debug!(
                cue_id = item.i,
                len = cleaned.chars().count(),
                budget = length_budget(&cue.text, source_lang),
                "rejected overlong translation"
            );
            bad.push(item.i);
            continue;
        }
        let note = if include_notes {
            item.n.and_then(RawNote::into_cue_note)
        } else {
            None
        };
        good.insert(
            item.i,
            AcceptedCueResult {
                translation: cleaned,
                raw_groups: item.g,
                note,
                needs_pass2_align,
            },
        );
    }

    for cue in batch {
        if !seen.contains(&cue.id) {
            bad.push(cue.id);
        }
    }
    bad.sort_unstable();
    bad.dedup();
    (good, bad, declined)
}

#[derive(Clone)]
struct Pass1Ctx {
    source_lang: String,
    combined_system: String,
    translate_only_system: String,
    combined_schema: serde_json::Value,
    translate_only_schema: serde_json::Value,
    use_combined: bool,
    include_notes: bool,
    model: Option<String>,
    effort: Option<String>,
    cancel: CancellationToken,
}

/// Splits `full_context` into `(before, after)` around `batch` while retaining ALL siblings of
/// the original batch as read-only context during recursive retries (Spec §3.4).
fn context_around<'a>(batch: &[Cue], full_context: &'a [Cue]) -> (Vec<&'a Cue>, Vec<&'a Cue>) {
    let batch_ids: HashSet<usize> = batch.iter().map(|c| c.id).collect();
    let first_id = batch.first().map(|c| c.id).unwrap_or(0);
    let mut before = Vec::new();
    let mut after = Vec::new();
    let mut passed_first = false;
    for c in full_context {
        if c.id == first_id {
            passed_first = true;
        }
        if batch_ids.contains(&c.id) {
            continue;
        }
        if !passed_first {
            before.push(c);
        } else {
            after.push(c);
        }
    }
    (before, after)
}

fn translate_batch_recursive<'a>(
    provider: &'a dyn LlmProvider,
    batch: Vec<Cue>,
    full_context: Vec<Cue>,
    ctx: &'a Pass1Ctx,
    confirming: bool,
    force_translate_only: bool,
) -> Pin<Box<dyn Future<Output = Result<BatchOutcome>> + Send + 'a>> {
    Box::pin(async move {
        check_cancelled(&ctx.cancel)?;
        if batch.is_empty() {
            return Ok(BatchOutcome::default());
        }

        let (before_refs, after_refs) = context_around(&batch, &full_context);
        let batch_refs: Vec<&Cue> = batch.iter().collect();
        let do_combined = ctx.use_combined && !force_translate_only;

        let req = StructuredRequest {
            system: if do_combined {
                ctx.combined_system.clone()
            } else {
                ctx.translate_only_system.clone()
            },
            user: build_translate_user_payload(&batch_refs, &before_refs, &after_refs, do_combined),
            schema: if do_combined {
                ctx.combined_schema.clone()
            } else {
                ctx.translate_only_schema.clone()
            },
            schema_name: if do_combined {
                "combined_subtitle_batch".to_string()
            } else {
                "translation_subtitle_batch".to_string()
            },
            model: ctx.model.clone(),
            effort: ctx.effort.clone(),
            max_tokens: None,
            timeout_secs: None,
        };

        let mut outcome = BatchOutcome::default();
        let call_res = run_cancellable(
            &ctx.cancel,
            complete_typed::<RawCombinedResponse>(provider, &req),
        )
        .await;

        let resp = match call_res {
            Ok((parsed, usage, model_used)) => {
                outcome.usage.accumulate(&usage);
                if !model_used.is_empty() {
                    outcome.model_used = model_used;
                }
                parsed
            }
            Err(GlossubError::Cancelled) => return Err(GlossubError::Cancelled),
            Err(err) if err.is_spend_limit() => return Err(err),
            Err(err) => {
                tracing::warn!(
                    batch_len = batch.len(),
                    combined = do_combined,
                    error = %err,
                    "Pass 1 batch call failed"
                );
                if batch.len() == 1 {
                    // Single cue failed in combined mode: try once in simpler translation-only mode!
                    if do_combined {
                        return translate_batch_recursive(
                            provider,
                            batch,
                            full_context,
                            ctx,
                            confirming,
                            true,
                        )
                        .await;
                    }
                    if !batch[0].is_music() && !batch[0].text.trim().is_empty() {
                        outcome.failure = Some(err);
                    }
                    return Ok(outcome);
                }
                // Recursive halving preserving full surrounding context
                let mid = batch.len() / 2;
                let left_batch = batch[..mid].to_vec();
                let right_batch = batch[mid..].to_vec();
                let left = translate_batch_recursive(
                    provider,
                    left_batch,
                    full_context.clone(),
                    ctx,
                    false,
                    force_translate_only,
                )
                .await?;
                let right = translate_batch_recursive(
                    provider,
                    right_batch,
                    full_context,
                    ctx,
                    false,
                    force_translate_only,
                )
                .await?;
                outcome.merge(left);
                outcome.merge(right);
                return Ok(outcome);
            }
        };

        let (mut good, mut bad, declined) = validate_pass1_items(
            resp.items,
            &batch,
            &ctx.source_lang,
            ctx.include_notes,
            !do_combined,
        );
        outcome.accepted.extend(good.drain());

        if bad.is_empty() {
            return Ok(outcome);
        }

        // Confirming retry for cues the model explicitly answered with empty translation
        let bad_set: HashSet<usize> = bad.iter().copied().collect();
        if confirming {
            for id in bad_set.intersection(&declined) {
                outcome.accepted.insert(
                    *id,
                    AcceptedCueResult {
                        translation: String::new(),
                        raw_groups: Vec::new(),
                        note: None,
                        needs_pass2_align: false,
                    },
                );
            }
            bad.retain(|id| !declined.contains(id));
            if bad.is_empty() {
                return Ok(outcome);
            }
        } else if !declined.is_empty() && bad_set.is_subset(&declined) {
            tracing::info!(count = bad.len(), "confirming cues returned empty by model");
            let retry_batch: Vec<Cue> = batch
                .iter()
                .filter(|c| bad_set.contains(&c.id))
                .cloned()
                .collect();
            let sub = translate_batch_recursive(
                provider,
                retry_batch,
                full_context,
                ctx,
                true,
                force_translate_only,
            )
            .await?;
            outcome.merge(sub);
            return Ok(outcome);
        }

        if batch.len() == 1 {
            // Single cue returned an invalid/overlong result in combined mode -> retry translate-only once
            if do_combined && !confirming {
                let sub = translate_batch_recursive(provider, batch, full_context, ctx, true, true)
                    .await?;
                outcome.merge(sub);
            }
            return Ok(outcome);
        }

        // Halve ONLY the bad cues while keeping full_context intact!
        let retry_cues: Vec<Cue> = batch
            .iter()
            .filter(|c| bad.contains(&c.id))
            .cloned()
            .collect();
        let mid = (retry_cues.len() / 2).max(1);
        let chunks: Vec<Vec<Cue>> = if retry_cues.len() == 1 {
            vec![retry_cues]
        } else {
            vec![retry_cues[..mid].to_vec(), retry_cues[mid..].to_vec()]
        };

        for chunk in chunks {
            if chunk.is_empty() {
                continue;
            }
            let sub = translate_batch_recursive(
                provider,
                chunk,
                full_context.clone(),
                ctx,
                false,
                force_translate_only,
            )
            .await?;
            outcome.merge(sub);
        }

        Ok(outcome)
    })
}

// ===========================================================================
// Pass 2 — Alignment-Only Repair
// ===========================================================================

#[derive(Default)]
struct AlignOutcome {
    groups_by_id: HashMap<usize, Vec<RawAlignGroup>>,
    usage: LlmUsage,
}

#[derive(Clone)]
struct AlignBatchCtx {
    system: String,
    schema: serde_json::Value,
    target_lang: String,
    max_groups: usize,
    model: Option<String>,
    effort: Option<String>,
    cancel: CancellationToken,
}

fn align_batch_recursive<'a>(
    provider: &'a dyn LlmProvider,
    batch: Vec<Cue>,
    ctx: &'a AlignBatchCtx,
) -> Pin<Box<dyn Future<Output = Result<AlignOutcome>> + Send + 'a>> {
    Box::pin(async move {
        check_cancelled(&ctx.cancel)?;
        if batch.is_empty() {
            return Ok(AlignOutcome::default());
        }

        let refs: Vec<&Cue> = batch.iter().collect();
        let req = StructuredRequest {
            system: ctx.system.clone(),
            user: build_align_user_payload(&refs),
            schema: ctx.schema.clone(),
            schema_name: "align_subtitle_batch".to_string(),
            model: ctx.model.clone(),
            effort: ctx.effort.clone(),
            max_tokens: None,
            timeout_secs: None,
        };

        let mut outcome = AlignOutcome::default();
        let call_res = run_cancellable(
            &ctx.cancel,
            complete_typed::<RawAlignResponse>(provider, &req),
        )
        .await;
        match call_res {
            Ok((resp, usage, _)) => {
                outcome.usage.accumulate(&usage);
                let by_id: HashMap<usize, &Cue> = batch.iter().map(|c| (c.id, c)).collect();
                for entry in resp.cues {
                    if let Some(&cue) = by_id.get(&entry.i) {
                        let sanitized =
                            sanitize_groups(cue, &entry.g, ctx.max_groups, Some(&ctx.target_lang));
                        if !sanitized.is_empty() {
                            outcome.groups_by_id.insert(entry.i, entry.g);
                        }
                    }
                }
                let missing: Vec<Cue> = batch
                    .iter()
                    .filter(|c| !outcome.groups_by_id.contains_key(&c.id))
                    .cloned()
                    .collect();
                if batch.len() > 1 && !missing.is_empty() && missing.len() < batch.len() {
                    let sub = align_batch_recursive(provider, missing, ctx).await?;
                    outcome.usage.accumulate(&sub.usage);
                    outcome.groups_by_id.extend(sub.groups_by_id);
                }
            }
            Err(GlossubError::Cancelled) => return Err(GlossubError::Cancelled),
            Err(err) if err.is_spend_limit() => return Err(err),
            Err(err) => {
                tracing::warn!(
                    batch_len = batch.len(),
                    error = %err,
                    "Pass 2 alignment batch failed"
                );
                if batch.len() > 1 {
                    let mid = batch.len() / 2;
                    let left = align_batch_recursive(provider, batch[..mid].to_vec(), ctx).await?;
                    let right = align_batch_recursive(provider, batch[mid..].to_vec(), ctx).await?;
                    outcome.usage.accumulate(&left.usage);
                    outcome.usage.accumulate(&right.usage);
                    outcome.groups_by_id.extend(left.groups_by_id);
                    outcome.groups_by_id.extend(right.groups_by_id);
                }
            }
        }
        Ok(outcome)
    })
}

// ===========================================================================
// Public Entry Points
// ===========================================================================

/// Runs Pass 0 Show Bible extraction for `cues`.
pub async fn generate_show_bible(
    provider: &dyn LlmProvider,
    cues: &[Cue],
    options: &TranslationOptions,
    cancel: &CancellationToken,
) -> Result<(ShowBible, LlmUsage, String)> {
    check_cancelled(cancel)?;
    let req = StructuredRequest {
        system: bible_system_prompt(&options.source_lang, &options.target_lang),
        user: bible_user_payload(cues, &options.title),
        schema: bible_schema(),
        schema_name: "show_bible".to_string(),
        model: options.model.clone(),
        effort: options.effort.clone(),
        max_tokens: Some(1200),
        timeout_secs: Some(90),
    };
    run_cancellable(cancel, complete_typed::<ShowBible>(provider, &req)).await
}

/// Runs the full Pass 0 -> Pass 1 -> automatic Pass 2 translation and color-alignment pipeline
/// in-place on `cues`.
pub async fn translate_and_align(
    provider: Arc<dyn LlmProvider>,
    cues: &mut [Cue],
    options: &TranslationOptions,
    hooks: &PipelineHooks,
) -> Result<TranslationResult> {
    check_cancelled(&hooks.cancel)?;
    if cues.is_empty() {
        return Ok(TranslationResult {
            show_bible: options.existing_bible.clone(),
            model_used: provider.default_model().to_string(),
            ..Default::default()
        });
    }

    // Ensure every wordless/imported cue has stable lexical token addresses and readings.
    prepare_lexical_tokens(cues, &options.source_lang);
    populate_readings(cues, &options.source_lang);

    let mut total_usage = LlmUsage::default();
    let mut model_used = provider.default_model().to_string();

    // -----------------------------------------------------------------------
    // Pass 0: Show Bible (automatic when cues.len() >= 8)
    // -----------------------------------------------------------------------
    let mut show_bible = options.existing_bible.clone();
    if options.enable_show_bible && show_bible.is_none() && cues.len() >= MIN_CUES_FOR_BIBLE {
        if let Some(cb) = &hooks.on_progress {
            cb(
                JobStage::Bible,
                0.0,
                "Building episode glossary and character guide",
            );
        }
        match generate_show_bible(provider.as_ref(), cues, options, &hooks.cancel).await {
            Ok((bible, usage, m)) => {
                total_usage.accumulate(&usage);
                if !m.is_empty() {
                    model_used = m;
                }
                if let Some(cb) = &hooks.on_bible {
                    cb(&bible);
                }
                show_bible = Some(bible);
            }
            Err(GlossubError::Cancelled) => return Err(GlossubError::Cancelled),
            Err(err) if err.is_spend_limit() => return Err(err),
            Err(err) => {
                tracing::warn!(error = %err, "Pass 0 Show Bible failed; continuing without bible");
            }
        }
        if let Some(cb) = &hooks.on_progress {
            cb(JobStage::Bible, 1.0, "Show Bible ready");
        }
    }

    // -----------------------------------------------------------------------
    // Pass 1: Bounded Concurrent Translation (+ Combined Alignment when enabled)
    // -----------------------------------------------------------------------
    let two_pass = options.two_pass_mode || provider.prefers_two_pass();
    let use_combined = options.align && !two_pass;
    let max_groups = options.max_groups.clamp(1, 8);
    let batch_size = options.batch_size.max(1);
    let context_window = options.context_window;
    let concurrency = options
        .concurrency
        .unwrap_or_else(|| provider.recommended_concurrency())
        .max(1);

    let pass1_ctx = Arc::new(Pass1Ctx {
        source_lang: options.source_lang.clone(),
        combined_system: combined_system_prompt(
            &options.source_lang,
            &options.target_lang,
            max_groups,
            options.study_notes,
            show_bible.as_ref(),
            &options.title,
        ),
        translate_only_system: translation_only_system_prompt(
            &options.source_lang,
            &options.target_lang,
            options.study_notes,
            show_bible.as_ref(),
            &options.title,
        ),
        combined_schema: combined_schema(max_groups),
        translate_only_schema: translation_only_schema(),
        use_combined,
        include_notes: options.study_notes,
        model: options.model.clone(),
        effort: options.effort.clone(),
        cancel: hooks.cancel.clone(),
    });

    // Build batch index ranges
    let batch_ranges: Vec<(usize, usize)> = (0..cues.len())
        .step_by(batch_size)
        .map(|s| (s, (s + batch_size).min(cues.len())))
        .collect();
    let batches_total = batch_ranges.len();
    let mut batches_completed = 0usize;

    let mut all_results: HashMap<usize, AcceptedCueResult> = HashMap::new();
    let mut batches_needing_pass2: HashSet<usize> = HashSet::new();

    // Resume successful cues individually, even inside a partially failed batch.
    // Keep them in full_context but never send them as translation targets again.
    let restored = |c: &Cue| {
        options.already_translated_ids.contains(&c.id) && !c.translation.trim().is_empty()
    };
    for (idx, c) in cues.iter().enumerate().filter(|(_, c)| restored(c)) {
        let needs_pass2_align = options.align && cue_coverage_score(c) < PASS2_COVERAGE_THRESHOLD;
        if needs_pass2_align {
            batches_needing_pass2.insert(idx / batch_size);
        }
        all_results.insert(
            c.id,
            AcceptedCueResult {
                translation: c.translation.clone(),
                raw_groups: Vec::new(),
                note: c.note.clone(),
                needs_pass2_align,
            },
        );
    }
    let pending = |batch: &[Cue]| {
        batch
            .iter()
            .filter(|c| !restored(c))
            .cloned()
            .collect::<Vec<_>>()
    };
    let mut first_failure = None;

    // Helper closure to apply one finished batch's results directly onto `cues`, evaluate
    // alignment coverage, and trigger checkpoint/progress callbacks immediately.
    let mut apply_batch_to_cues =
        |cues: &mut [Cue],
         batch_idx: usize,
         range: (usize, usize),
         outcome: BatchOutcome,
         all_results: &mut HashMap<usize, AcceptedCueResult>,
         batches_needing_pass2: &mut HashSet<usize>,
         total_usage: &mut LlmUsage,
         model_used: &mut String,
         batches_completed: &mut usize| {
            if first_failure.is_none() {
                first_failure = outcome.failure;
            }
            total_usage.accumulate(&outcome.usage);
            if !outcome.model_used.is_empty() {
                *model_used = outcome.model_used;
            }
            let mut cov_sum = 0.0f64;
            let mut cov_count = 0usize;
            let mut any_needs_pass2 = false;

            for cue in &mut cues[range.0..range.1] {
                if let Some(res) = outcome.accepted.get(&cue.id) {
                    cue.translation = res.translation.clone();
                    cue.note = res.note.clone();
                    if options.align
                        && use_combined
                        && !res.needs_pass2_align
                        && !cue.translation.is_empty()
                    {
                        cue.groups = sanitize_groups(
                            cue,
                            &res.raw_groups,
                            max_groups,
                            Some(&options.target_lang),
                        );
                        attach_orphans(cue);
                        let score = cue_coverage_score(cue);
                        cue.alignment_coverage = Some(score);
                        cov_sum += score;
                        cov_count += 1;
                    } else if options.align && !cue.translation.is_empty() {
                        any_needs_pass2 = true;
                    }
                }
            }
            if options.align
                && (any_needs_pass2
                    || (cov_count > 0 && (cov_sum / cov_count as f64) < PASS2_COVERAGE_THRESHOLD))
            {
                batches_needing_pass2.insert(batch_idx);
            }

            all_results.extend(outcome.accepted);
            *batches_completed += 1;

            if let Some(cb) = &hooks.on_checkpoint {
                cb(*batches_completed, batches_total, cues);
            }
            if let Some(cb) = &hooks.on_progress {
                let msg = format!(
                    "Processed translation batch {} of {}",
                    *batches_completed, batches_total
                );
                cb(
                    JobStage::Translate,
                    *batches_completed as f64 / batches_total.max(1) as f64,
                    &msg,
                );
            }
        };

    if concurrency == 1 || batches_total == 1 {
        // Sequential path: rolling context automatically carries previous batch translations!
        for (batch_idx, &(start, end)) in batch_ranges.iter().enumerate() {
            check_cancelled(&hooks.cancel)?;
            let batch = pending(&cues[start..end]);
            if batch.is_empty() {
                batches_completed += 1;
                continue;
            }
            let ctx_start = start.saturating_sub(context_window);
            let ctx_end = (end + context_window).min(cues.len());
            let full_context = cues[ctx_start..ctx_end].to_vec();

            let outcome = translate_batch_recursive(
                provider.as_ref(),
                batch,
                full_context,
                &pass1_ctx,
                false,
                false,
            )
            .await?;

            apply_batch_to_cues(
                cues,
                batch_idx,
                (start, end),
                outcome,
                &mut all_results,
                &mut batches_needing_pass2,
                &mut total_usage,
                &mut model_used,
                &mut batches_completed,
            );
        }
    } else {
        // Bounded concurrent path via Semaphore + JoinSet
        let sem = Arc::new(Semaphore::new(concurrency));
        let mut join_set: JoinSet<Pass1BatchJobResult> = JoinSet::new();

        for (batch_idx, &(start, end)) in batch_ranges.iter().enumerate() {
            let batch = pending(&cues[start..end]);
            if batch.is_empty() {
                batches_completed += 1;
                continue;
            }

            let ctx_start = start.saturating_sub(context_window);
            let ctx_end = (end + context_window).min(cues.len());
            let full_context = cues[ctx_start..ctx_end].to_vec();
            let sem_clone = Arc::clone(&sem);
            let provider_clone = Arc::clone(&provider);
            let ctx_clone = Arc::clone(&pass1_ctx);

            join_set.spawn(async move {
                let _permit = run_cancellable(&ctx_clone.cancel, async {
                    sem_clone
                        .acquire_owned()
                        .await
                        .map_err(|_| GlossubError::Cancelled)
                })
                .await?;
                let outcome = translate_batch_recursive(
                    provider_clone.as_ref(),
                    batch,
                    full_context,
                    &ctx_clone,
                    false,
                    false,
                )
                .await?;
                Ok((batch_idx, (start, end), outcome))
            });
        }

        while let Some(joined) = join_set.join_next().await {
            let res =
                joined.map_err(|e| GlossubError::Internal(format!("batch task panicked: {e}")))?;
            match res {
                Ok((batch_idx, range, outcome)) => {
                    apply_batch_to_cues(
                        cues,
                        batch_idx,
                        range,
                        outcome,
                        &mut all_results,
                        &mut batches_needing_pass2,
                        &mut total_usage,
                        &mut model_used,
                        &mut batches_completed,
                    );
                }
                Err(GlossubError::Cancelled) => {
                    join_set.abort_all();
                    return Err(GlossubError::Cancelled);
                }
                Err(err) => {
                    join_set.abort_all();
                    return Err(err);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Spoken Cue Completeness & Declined-Noise Verification (Spec §3.4)
    // -----------------------------------------------------------------------
    let spoken_ids: Vec<usize> = cues
        .iter()
        .filter(|c| !c.text.trim().is_empty() && !c.is_music())
        .map(|c| c.id)
        .collect();

    // Surface the provider's sanitized diagnostic and retryability, not a
    // generic "nothing translated" error after the last checkpoint.
    if let Some(err) = first_failure {
        return Err(err);
    }

    if !spoken_ids.is_empty()
        && !spoken_ids.iter().any(|id| {
            all_results
                .get(id)
                .is_some_and(|r| !r.translation.trim().is_empty())
        })
    {
        return Err(GlossubError::Provider {
            provider: provider.id().to_string(),
            message: "No cues could be translated by the AI provider.".to_string(),
            retryable: true,
        });
    }

    let missing: Vec<usize> = spoken_ids
        .iter()
        .copied()
        .filter(|id| !all_results.contains_key(id))
        .collect();
    if !missing.is_empty() {
        return Err(GlossubError::Provider {
            provider: provider.id().to_string(),
            message: format!(
                "Translation incomplete: {} spoken cue(s) missing after recursive retry.",
                missing.len()
            ),
            retryable: true,
        });
    }

    let declined_ids: HashSet<usize> = spoken_ids
        .iter()
        .copied()
        .filter(|id| {
            all_results
                .get(id)
                .is_some_and(|r| r.translation.trim().is_empty())
        })
        .collect();
    let max_declined =
        MIN_DECLINED_ALLOWED.max((spoken_ids.len() as f64 * MAX_DECLINED_SHARE).ceil() as usize);
    if declined_ids.len() > max_declined {
        return Err(GlossubError::Provider {
            provider: provider.id().to_string(),
            message: format!(
                "Provider declined {} of {} spoken cues as empty (limit {}). Check source language.",
                declined_ids.len(),
                spoken_ids.len(),
                max_declined
            ),
            retryable: false,
        });
    }

    for cue in cues.iter_mut() {
        if declined_ids.contains(&cue.id) {
            cue.translation.clear();
            cue.groups.clear();
            cue.alignment_coverage = None;
            cue.add_flag("music");
        }
    }

    // -----------------------------------------------------------------------
    // Pass 2: Automatic Alignment-Only Repair
    // -----------------------------------------------------------------------
    let mut pass2_repaired_cues = 0usize;
    let should_run_pass2 = options.align && (two_pass || !batches_needing_pass2.is_empty());

    if should_run_pass2 {
        let repair_indices: Vec<usize> = cues
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                !c.is_music()
                    && !c.translation.trim().is_empty()
                    && alignment_quality(c, &c.groups).0 < PASS2_COVERAGE_THRESHOLD
            })
            .map(|(idx, _)| idx)
            .collect();

        if !repair_indices.is_empty() {
            if let Some(cb) = &hooks.on_progress {
                cb(
                    JobStage::Align,
                    0.0,
                    &format!(
                        "Refining word-pair alignment for {} cues",
                        repair_indices.len()
                    ),
                );
            }
            let repair_mode = !two_pass;
            let align_ctx = Arc::new(AlignBatchCtx {
                system: align_only_system_prompt(
                    &options.source_lang,
                    &options.target_lang,
                    max_groups,
                    repair_mode,
                ),
                schema: align_only_schema(max_groups),
                target_lang: options.target_lang.clone(),
                max_groups,
                model: options.model.clone(),
                effort: options.effort.clone(),
                cancel: hooks.cancel.clone(),
            });

            let repair_batches: Vec<Vec<Cue>> = repair_indices
                // Respect small local providers' per-request batch limits in both passes.
                .chunks(PASS2_BATCH_SIZE.min(batch_size))
                .map(|idxs| idxs.iter().map(|&i| cues[i].clone()).collect())
                .collect();
            let total_p2 = repair_batches.len();

            let merged_groups: Arc<Mutex<HashMap<usize, Vec<RawAlignGroup>>>> =
                Arc::new(Mutex::new(HashMap::new()));
            let p2_usage: Arc<Mutex<LlmUsage>> = Arc::new(Mutex::new(LlmUsage::default()));
            let sem = Arc::new(Semaphore::new(concurrency));
            let mut join_set: JoinSet<Result<()>> = JoinSet::new();
            let done_counter = Arc::new(Mutex::new(0usize));

            for rbatch in repair_batches {
                let sem_c = Arc::clone(&sem);
                let prov_c = Arc::clone(&provider);
                let ctx_c = Arc::clone(&align_ctx);
                let merged_c = Arc::clone(&merged_groups);
                let usage_c = Arc::clone(&p2_usage);
                let done_c = Arc::clone(&done_counter);
                let prog_cb = hooks.on_progress.clone();

                join_set.spawn(async move {
                    let _permit = run_cancellable(&ctx_c.cancel, async {
                        sem_c
                            .acquire_owned()
                            .await
                            .map_err(|_| GlossubError::Cancelled)
                    })
                    .await?;
                    let outcome = align_batch_recursive(prov_c.as_ref(), rbatch, &ctx_c).await?;
                    {
                        let mut u = usage_c.lock().await;
                        u.accumulate(&outcome.usage);
                    }
                    {
                        let mut m = merged_c.lock().await;
                        m.extend(outcome.groups_by_id);
                    }
                    let done_now = {
                        let mut d = done_c.lock().await;
                        *d += 1;
                        *d
                    };
                    if let Some(cb) = prog_cb {
                        cb(
                            JobStage::Align,
                            done_now as f64 / total_p2.max(1) as f64,
                            &format!("Aligned batch {done_now} of {total_p2}"),
                        );
                    }
                    Ok(())
                });
            }

            while let Some(res) = join_set.join_next().await {
                let inner =
                    res.map_err(|e| GlossubError::Internal(format!("align task panicked: {e}")))?;
                if let Err(GlossubError::Cancelled) = inner {
                    join_set.abort_all();
                    return Err(GlossubError::Cancelled);
                }
                inner?;
            }

            total_usage.accumulate(&*p2_usage.lock().await);
            let repair_map = merged_groups.lock().await;
            for cue in cues.iter_mut() {
                if let Some(raw_groups) = repair_map.get(&cue.id) {
                    let candidate =
                        sanitize_groups(cue, raw_groups, max_groups, Some(&options.target_lang));
                    let cand_q = alignment_quality(cue, &candidate);
                    let cur_q = alignment_quality(cue, &cue.groups);
                    if cand_q >= cur_q && !candidate.is_empty() {
                        cue.groups = candidate;
                        attach_orphans(cue);
                        cue.alignment_coverage = Some(cue_coverage_score(cue));
                        pass2_repaired_cues += 1;
                    }
                }
            }
            if let Some(cb) = &hooks.on_checkpoint {
                cb(batches_completed, batches_total, cues);
            }
        }
    }

    Ok(TranslationResult {
        show_bible,
        usage: total_usage,
        model_used,
        batches_total,
        batches_completed,
        pass2_repaired_cues,
        declined_cues: declined_ids.len(),
    })
}

/// Convenience wrapper matching a simple checkpoint closure `Fn(usize, &[Cue])`.
pub async fn translate_and_align_with_checkpoint<F>(
    provider: Arc<dyn LlmProvider>,
    cues: &mut [Cue],
    options: &TranslationOptions,
    cancel: CancellationToken,
    on_checkpoint: F,
) -> Result<TranslationResult>
where
    F: Fn(usize, &[Cue]) + Send + Sync + 'static,
{
    let hooks = PipelineHooks {
        on_checkpoint: Some(Arc::new(move |done, _total, snapshot| {
            on_checkpoint(done, snapshot);
        })),
        cancel,
        ..Default::default()
    };
    translate_and_align(provider, cues, options, &hooks).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{DetectedCli, ProviderKind};
    use crate::providers::RawJsonResponse;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_cues(n: usize) -> Vec<Cue> {
        (0..n)
            .map(|i| Cue {
                id: i,
                start: i as f64 * 2.0,
                end: (i as f64 + 1.0) * 2.0,
                text: format!("私は猫{i}が好きです"),
                translation: String::new(),
                reading: None,
                reading_spans: vec![],
                words: vec![],
                lexical_tokens: vec![
                    "私".into(),
                    "は".into(),
                    format!("猫{i}"),
                    "が".into(),
                    "好き".into(),
                    "です".into(),
                ],
                groups: vec![],
                alignment_coverage: None,
                note: None,
                speaker: Some(0),
                sentence_id: Some(i),
                flags: vec![],
            })
            .collect()
    }

    struct ScriptedMockProvider {
        prefers_two_pass: bool,
        fail_first_combined_batch: bool,
        return_low_coverage_pass1: bool,
        bible_calls: AtomicUsize,
        combined_calls: AtomicUsize,
        align_calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl LlmProvider for ScriptedMockProvider {
        fn id(&self) -> &str {
            "mock-pipeline"
        }
        fn kind(&self) -> ProviderKind {
            ProviderKind::OpenAiApi
        }
        fn default_model(&self) -> &str {
            "mock-v2"
        }
        fn recommended_concurrency(&self) -> usize {
            2
        }
        fn prefers_two_pass(&self) -> bool {
            self.prefers_two_pass
        }
        async fn check_health(&self) -> DetectedCli {
            DetectedCli {
                id: "mock-pipeline".into(),
                name: "Mock".into(),
                installed: true,
                authenticated: true,
                binary_path: None,
                detail: None,
                models: vec!["mock-v2".into()],
            }
        }
        async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
            let usage = LlmUsage {
                input_tokens: 100,
                output_tokens: 50,
                thinking_tokens: 0,
                cache_read_tokens: 20,
                total_tokens: 150,
            };

            if req.schema_name == "show_bible" {
                self.bible_calls.fetch_add(1, Ordering::SeqCst);
                let val = json!({
                    "tone": "Friendly slice-of-life",
                    "characters": [{
                        "speaker_id": 0,
                        "name_src": "私",
                        "name_tgt": "Narrator",
                        "register": "Polite casual"
                    }],
                    "glossary": [{
                        "src": "猫",
                        "tgt": "cat",
                        "note": null
                    }],
                    "style_notes": "Keep natural."
                });
                return Ok(RawJsonResponse {
                    raw_text: val.to_string(),
                    value: val,
                    usage,
                    model_used: "mock-v2".into(),
                    model_verified: true,
                });
            }

            if req.schema_name == "combined_subtitle_batch"
                || req.schema_name == "translation_subtitle_batch"
            {
                let call_idx = self.combined_calls.fetch_add(1, Ordering::SeqCst);
                // Extract target ids from first line `... ids: [0, 1, 2]`
                let ids = parse_ids_from_prompt(&req.user);

                if req.model.as_deref() == Some("spend-limit") {
                    return Err(GlossubError::Provider {
                        provider: self.id().into(),
                        message: "You hit your spend cap set in your workspace.".into(),
                        retryable: true,
                    });
                }

                if req.model.as_deref() == Some("refuse-first-cue") && ids.contains(&0) {
                    return Err(GlossubError::Provider {
                        provider: self.id().into(),
                        message: "HTTP 422: rejected cue 0".into(),
                        retryable: false,
                    });
                }

                if self.fail_first_combined_batch && call_idx == 0 && ids.len() > 1 {
                    return Err(GlossubError::Provider {
                        provider: "mock-pipeline".into(),
                        message: "simulated truncated response".into(),
                        retryable: false,
                    });
                }

                let items: Vec<serde_json::Value> = ids
                    .iter()
                    .map(|&id| {
                        let groups = if req.schema_name == "translation_subtitle_batch" {
                            json!([])
                        } else if self.return_low_coverage_pass1 {
                            // Only align "I" -> coverage ~0.2 (< 0.85), triggering Pass 2 repair!
                            json!([{ "s": [0, 1], "t": "I" }])
                        } else {
                            json!([
                                { "s": [0, 1], "t": "I" },
                                { "s": [4, 5], "t": "love" },
                                { "s": [2, 3], "t": format!("cat {id}") }
                            ])
                        };
                        json!({
                            "i": id,
                            "t": format!("I love cat {id}"),
                            "g": groups,
                            "n": if id == 0 {
                                json!({"p": "好き", "cat": "grammar", "text": "Na-adjective expressing fondness."})
                            } else {
                                json!(null)
                            }
                        })
                    })
                    .collect();

                let val = json!({ "items": items });
                return Ok(RawJsonResponse {
                    raw_text: val.to_string(),
                    value: val,
                    usage,
                    model_used: "mock-v2".into(),
                    model_verified: true,
                });
            }

            if req.schema_name == "align_subtitle_batch" {
                self.align_calls.fetch_add(1, Ordering::SeqCst);
                let ids = parse_ids_from_prompt(&req.user);
                let cues_json: Vec<serde_json::Value> = ids
                    .iter()
                    .map(|&id| {
                        json!({
                            "i": id,
                            "g": [
                                { "s": [0, 1], "t": "I" },
                                { "s": [4, 5], "t": "love" },
                                { "s": [2, 3], "t": format!("cat {id}") }
                            ]
                        })
                    })
                    .collect();
                let val = json!({ "cues": cues_json });
                return Ok(RawJsonResponse {
                    raw_text: val.to_string(),
                    value: val,
                    usage,
                    model_used: "mock-v2".into(),
                    model_verified: true,
                });
            }

            panic!("unexpected schema_name: {}", req.schema_name);
        }
    }

    fn parse_ids_from_prompt(user: &str) -> Vec<usize> {
        let first_line = user.lines().next().unwrap_or("");
        let start = first_line.find('[').unwrap() + 1;
        let end = first_line.find(']').unwrap();
        first_line[start..end]
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .collect()
    }

    #[tokio::test]
    async fn pass0_bible_pass1_combined_and_pass2_low_coverage_fallback() {
        let provider = Arc::new(ScriptedMockProvider {
            prefers_two_pass: false,
            fail_first_combined_batch: false,
            return_low_coverage_pass1: true,
            bible_calls: AtomicUsize::new(0),
            combined_calls: AtomicUsize::new(0),
            align_calls: AtomicUsize::new(0),
        });
        let mut cues = make_cues(10); // >= 8 triggers Pass 0 Show Bible
        let checkpoints = Arc::new(AtomicUsize::new(0));
        let cp_clone = Arc::clone(&checkpoints);

        let options = TranslationOptions {
            source_lang: "ja".into(),
            target_lang: "en".into(),
            title: "Cat Documentary".into(),
            batch_size: 5,
            context_window: 2,
            ..Default::default()
        };
        let hooks = PipelineHooks {
            on_checkpoint: Some(Arc::new(move |_done, _total, _cues| {
                cp_clone.fetch_add(1, Ordering::SeqCst);
            })),
            ..Default::default()
        };

        let result = translate_and_align(provider.clone(), &mut cues, &options, &hooks)
            .await
            .expect("pipeline should succeed");

        assert!(result.show_bible.is_some());
        assert_eq!(provider.bible_calls.load(Ordering::SeqCst), 1);
        assert_eq!(provider.combined_calls.load(Ordering::SeqCst), 2);
        assert!(
            provider.align_calls.load(Ordering::SeqCst) >= 1,
            "Pass 2 should trigger when Pass 1 coverage < 0.85"
        );
        assert_eq!(result.pass2_repaired_cues, 10);
        assert!(checkpoints.load(Ordering::SeqCst) >= 2);
        assert!(result.usage.total_tokens > 0);
        assert_eq!(cues[0].translation, "I love cat 0");
        assert_eq!(cues[0].groups.len(), 3);
        assert!(cues[0].alignment_coverage.unwrap() > 0.95);
        assert!(cues[0].note.is_some());
        assert!(cues[1].note.is_none());
    }

    #[tokio::test]
    async fn recursive_halving_recovers_from_truncated_batch() {
        let provider = Arc::new(ScriptedMockProvider {
            prefers_two_pass: false,
            fail_first_combined_batch: true,
            return_low_coverage_pass1: false,
            bible_calls: AtomicUsize::new(0),
            combined_calls: AtomicUsize::new(0),
            align_calls: AtomicUsize::new(0),
        });
        let mut cues = make_cues(4); // < 8 skips Pass 0 Show Bible
        let options = TranslationOptions {
            source_lang: "ja".into(),
            target_lang: "en".into(),
            batch_size: 4,
            ..Default::default()
        };

        let result = translate_and_align(
            provider.clone(),
            &mut cues,
            &options,
            &PipelineHooks::default(),
        )
        .await
        .expect("halving should recover all 4 cues");

        assert!(result.show_bible.is_none());
        assert_eq!(provider.bible_calls.load(Ordering::SeqCst), 0);
        // 1 failed call of size 4 + 2 halved calls of size 2 = 3 calls
        assert_eq!(provider.combined_calls.load(Ordering::SeqCst), 3);
        assert_eq!(provider.align_calls.load(Ordering::SeqCst), 0);
        for (i, cue) in cues.iter().enumerate() {
            assert_eq!(cue.translation, format!("I love cat {i}"));
            assert_eq!(cue.groups.len(), 3);
        }
    }

    #[tokio::test]
    async fn spend_limit_stops_before_splitting_or_sending_the_next_batch() {
        let provider = Arc::new(ScriptedMockProvider {
            prefers_two_pass: false,
            fail_first_combined_batch: false,
            return_low_coverage_pass1: false,
            bible_calls: AtomicUsize::new(0),
            combined_calls: AtomicUsize::new(0),
            align_calls: AtomicUsize::new(0),
        });
        let options = TranslationOptions {
            batch_size: 3,
            concurrency: Some(1),
            enable_show_bible: false,
            model: Some("spend-limit".into()),
            ..Default::default()
        };
        let err = translate_and_align(
            provider.clone(),
            &mut make_cues(12),
            &options,
            &PipelineHooks::default(),
        )
        .await
        .unwrap_err();
        assert!(err.is_spend_limit() && !err.is_retryable());
        assert_eq!(provider.combined_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn refusal_preserves_other_cues_and_only_retries_missing_targets() {
        for concurrency in [1, 2] {
            let provider = Arc::new(ScriptedMockProvider {
                prefers_two_pass: true,
                fail_first_combined_batch: false,
                return_low_coverage_pass1: false,
                bible_calls: AtomicUsize::new(0),
                combined_calls: AtomicUsize::new(0),
                align_calls: AtomicUsize::new(0),
            });
            let mut options = TranslationOptions {
                batch_size: 3,
                concurrency: Some(concurrency),
                align: false,
                enable_show_bible: false,
                model: Some("refuse-first-cue".into()),
                ..Default::default()
            };
            let mut cues = make_cues(21);
            let hooks = PipelineHooks::default();
            let err = translate_and_align(provider.clone(), &mut cues, &options, &hooks)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("HTTP 422: rejected cue 0"));
            assert!(!err.is_retryable());
            assert!(cues[0].translation.is_empty() && !cues[0].is_music());
            assert!(cues[1..].iter().all(|c| !c.translation.is_empty()));
            cues[1].translation = "Saved translation".into();
            options.already_translated_ids = (1..21).collect();
            options.model = None;
            let before = provider.combined_calls.load(Ordering::SeqCst);
            let result = translate_and_align(provider.clone(), &mut cues, &options, &hooks)
                .await
                .unwrap();
            assert_eq!(result.batches_completed, 7);
            assert_eq!(provider.combined_calls.load(Ordering::SeqCst), before + 1);
            assert_eq!(cues[0].translation, "I love cat 0");
            assert_eq!(cues[1].translation, "Saved translation");
        }
    }

    #[tokio::test]
    async fn cancellation_stops_pipeline_cleanly() {
        let provider = Arc::new(ScriptedMockProvider {
            prefers_two_pass: false,
            fail_first_combined_batch: false,
            return_low_coverage_pass1: false,
            bible_calls: AtomicUsize::new(0),
            combined_calls: AtomicUsize::new(0),
            align_calls: AtomicUsize::new(0),
        });
        let mut cues = make_cues(4);
        let cancel = CancellationToken::new();
        cancel.cancel();

        let err = translate_and_align_with_checkpoint(
            provider,
            &mut cues,
            &TranslationOptions::default(),
            cancel,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert!(matches!(err, GlossubError::Cancelled));
    }

    #[tokio::test]
    async fn prefers_two_pass_provider_runs_translate_only_then_pass2_align() {
        let provider = Arc::new(ScriptedMockProvider {
            prefers_two_pass: true, // simulates small local Ollama model
            fail_first_combined_batch: false,
            return_low_coverage_pass1: false,
            bible_calls: AtomicUsize::new(0),
            combined_calls: AtomicUsize::new(0),
            align_calls: AtomicUsize::new(0),
        });
        let mut cues = make_cues(3);
        let options = TranslationOptions {
            source_lang: "ja".into(),
            target_lang: "en".into(),
            batch_size: 2,
            ..Default::default()
        };
        let res = translate_and_align(
            provider.clone(),
            &mut cues,
            &options,
            &PipelineHooks::default(),
        )
        .await
        .expect("two-pass mode should succeed");

        assert_eq!(provider.combined_calls.load(Ordering::SeqCst), 2);
        assert_eq!(provider.align_calls.load(Ordering::SeqCst), 2);
        assert_eq!(res.pass2_repaired_cues, 3);
        assert_eq!(cues[0].groups.len(), 3);
    }

    #[test]
    fn length_budget_and_clean_translation_guards() {
        assert_eq!(clean_translation(r#"\"Hello\"\nworld"#), "\"Hello\" world");
        assert_eq!(length_budget("はい", "ja"), 60.0); // floor 60
        assert_eq!(length_budget("あいうえおかきくけこさしすせそ", "ja"), 90.0); // 15 * 6.0
        assert_eq!(length_budget("This is a twenty char", "en"), 84.0); // 21 * 4.0
    }
}
