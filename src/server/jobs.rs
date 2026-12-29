//! Background job orchestrator, 5-stage pipeline execution, checkpoint resume, and shared `AppState`.

use crate::{
    config::AppConfig,
    db::Database,
    error::{GlossubError, Result},
    media,
    models::{
        Cue, CueList, ExportFormat, Job, JobEvent, JobOutput, JobStage, JobStatus,
        ModelDownloadEvent, RenderLayout, RomajiMode, ShowBible,
    },
    pipeline::{self, PipelineHooks, SegmentRules, TranslationOptions},
    providers,
    render::{self, RenderOptions, RenderStyle},
    whisper::{self, ModelManager, TranscribeOptions},
};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio::sync::{RwLock, Semaphore, broadcast, mpsc, oneshot};
use tokio_util::sync::CancellationToken;

/// Handle for an actively executing background job (cancellation + live SSE broadcast).
pub struct ActiveJobHandle {
    pub cancel: CancellationToken,
    pub tx: broadcast::Sender<JobEvent>,
}

/// Shared server application state.
#[derive(Clone)]
pub struct AppState {
    pub instance_id: String,
    pub config: Arc<RwLock<AppConfig>>,
    pub db: Database,
    pub model_manager: ModelManager,
    /// Hard limit of 1 concurrent Whisper inference for 8 GB unified-memory safety.
    pub whisper_sem: Arc<Semaphore>,
    /// Bounded concurrency for overall translation jobs.
    pub job_sem: Arc<Semaphore>,
    pub active_jobs: Arc<RwLock<HashMap<String, ActiveJobHandle>>>,
    pub active_model_downloads: Arc<RwLock<HashMap<String, broadcast::Sender<ModelDownloadEvent>>>>,
}

impl AppState {
    /// Initializes shared state, creates data directories, and recovers any interrupted jobs.
    pub async fn new(config: AppConfig, db: Database) -> Result<Self> {
        config.ensure_dirs()?;
        let recovered = db.recover_interrupted_jobs().await?;
        if recovered > 0 {
            tracing::info!(recovered, "marked interrupted jobs from prior session");
        }
        let model_manager = ModelManager::new(config.models_dir());
        Ok(Self {
            instance_id: uuid::Uuid::new_v4().to_string(),
            config: Arc::new(RwLock::new(config)),
            db,
            model_manager,
            whisper_sem: Arc::new(Semaphore::new(1)),
            job_sem: Arc::new(Semaphore::new(2)),
            active_jobs: Arc::new(RwLock::new(HashMap::new())),
            active_model_downloads: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    /// Subscribes to live events for an active job, if currently executing.
    pub async fn subscribe_job(&self, job_id: &str) -> Option<broadcast::Receiver<JobEvent>> {
        let guard = self.active_jobs.read().await;
        guard.get(job_id).map(|h| h.tx.subscribe())
    }

    /// Cancels an active job if running and marks it cancelled in SQLite.
    pub async fn cancel_job(&self, job_id: &str) -> Result<bool> {
        let handle = {
            let guard = self.active_jobs.read().await;
            guard.get(job_id).map(|h| (h.cancel.clone(), h.tx.clone()))
        };
        if let Some((cancel, tx)) = handle {
            cancel.cancel();
            let _ = tx.send(JobEvent::Cancelled {
                id: job_id.to_string(),
                status: JobStatus::Cancelled,
            });
        }
        self.db.cancel_job(job_id).await
    }

    /// Cancels all currently running jobs (used during graceful server shutdown).
    pub async fn cancel_all_active(&self) {
        let handles: Vec<(String, CancellationToken)> = {
            let guard = self.active_jobs.read().await;
            guard
                .iter()
                .map(|(id, h)| (id.clone(), h.cancel.clone()))
                .collect()
        };
        for (id, cancel) in handles {
            tracing::info!(job_id = %id, "cancelling active job on shutdown");
            cancel.cancel();
        }
    }

    /// Spawns background execution for `job`. If `reuse_checkpoints` is true (e.g. Retry),
    /// completed ASR, Show Bible, and translation batches are restored from SQLite.
    pub async fn spawn_job(&self, job: Job, reuse_checkpoints: bool) {
        let (tx, _rx) = broadcast::channel(128);
        let cancel = CancellationToken::new();

        {
            let mut guard = self.active_jobs.write().await;
            guard.insert(
                job.id.clone(),
                ActiveJobHandle {
                    cancel: cancel.clone(),
                    tx: tx.clone(),
                },
            );
        }

        let state = self.clone();
        let job_id = job.id.clone();

        tokio::spawn(async move {
            let result = run_job_orchestrator(
                state.clone(),
                job,
                reuse_checkpoints,
                cancel.clone(),
                tx.clone(),
            )
            .await;

            if let Err(err) = result {
                if matches!(err, GlossubError::Cancelled) || cancel.is_cancelled() {
                    let _ = state.db.cancel_job(&job_id).await;
                    let _ = tx.send(JobEvent::Cancelled {
                        id: job_id.clone(),
                        status: JobStatus::Cancelled,
                    });
                } else {
                    let (msg, hint) = classify_job_error(&err);
                    tracing::error!(job_id = %job_id, error = %msg, ?hint, "job failed");
                    let _ = state.db.fail_job(&job_id, &msg, hint.clone()).await;
                    let _ = tx.send(JobEvent::Error {
                        id: job_id.clone(),
                        status: JobStatus::Error,
                        error: msg,
                        hint,
                    });
                }
            }

            let mut guard = state.active_jobs.write().await;
            guard.remove(&job_id);
        });
    }
}

/// Validate only resources required by the current input. Imported text needs no ASR.
pub(crate) async fn preflight(
    cfg: &AppConfig,
    manager: &ModelManager,
    model: Option<&str>,
    embedded: bool,
    provider_id: Option<&str>,
    override_model: Option<&str>,
) -> Result<Arc<dyn providers::LlmProvider>> {
    if let Some(id) = model {
        let manager = manager.clone();
        let id = id.to_owned();
        tokio::task::spawn_blocking(move || manager.resolve_installed_model(&id))
            .await
            .map_err(|e| GlossubError::Whisper(e.to_string()))??;
        if (cfg.whisper.backend == crate::models::WhisperBackendKind::Cli
            || !cfg!(feature = "whisper-builtin"))
            && !cfg
                .whisper
                .cli_binary_path
                .as_deref()
                .map(media::is_executable_file)
                .unwrap_or_else(|| {
                    media::find_binary("whisper-cli").is_some()
                        || media::find_binary("whisper-cpp").is_some()
                })
        {
            return Err(GlossubError::Config(
                "Install whisper-cli or switch to the built-in Whisper backend.".into(),
            ));
        }
    }
    if model.is_some() || embedded {
        let (ffmpeg, ffprobe) = tokio::join!(
            crate::doctor::detect_ffmpeg(),
            crate::doctor::detect_ffprobe()
        );
        if !ffmpeg.0 || !ffprobe.0 {
            return Err(GlossubError::Config("FFmpeg and ffprobe are required. Install both (Windows: winget install Gyan.FFmpeg), restart GlosSub, then retry.".into()));
        }
    }
    let provider = providers::build_provider(cfg, provider_id, override_model)?;
    if cfg
        .provider_by_id(provider.id())
        .is_some_and(|p| !p.enabled)
    {
        return Err(GlossubError::Config(format!(
            "Enable {} in Models & Settings or select another provider.",
            provider.id()
        )));
    }
    let health = provider.check_health().await;
    if !health.authenticated {
        return Err(GlossubError::Config(format!(
            "{} is unavailable. {} Open Models & Settings → AI Providers, test the connection and retry.",
            provider.id(),
            health
                .detail
                .as_deref()
                .unwrap_or("Check the provider login.")
        )));
    }
    Ok(provider)
}

/// Actionable user-facing error message and hint for common local pipeline issues.
pub fn classify_job_error(err: &GlossubError) -> (String, Option<String>) {
    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();

    if let GlossubError::Ffmpeg { message, stderr } = err {
        let hint = if message.starts_with("ffmpeg not found")
            || message.starts_with("ffprobe not found")
        {
            "Install FFmpeg and ffprobe, then run `glossub doctor`."
        } else if message.contains("burn-in") {
            "Check that FFmpeg supports libass and libx264 and that the output drive has free space."
        } else if message.contains("audio") {
            "Check the selected audio track and codec, or import subtitles instead."
        } else {
            "Check that the media file is complete, readable and supported by FFmpeg."
        };
        let detail = stderr
            .as_deref()
            .and_then(|s| s.lines().find(|line| !line.trim().is_empty()));
        let msg = match detail {
            Some(line) => format!("{msg} — {}", line.chars().take(240).collect::<String>()),
            None => msg,
        };
        return (msg, Some(hint.into()));
    }

    let hint = if err.is_spend_limit() {
        Some("Your translation provider reported a spending limit. Retry from the library when access is available. Saved progress will be reused.".into())
    } else if lower.contains("whisper")
        && (lower.contains("not installed") || lower.contains("not found"))
    {
        Some(
            "Open Models & Settings → Whisper Models and install the model selected for this job."
                .to_string(),
        )
    } else if lower.contains("no spoken dialogue") || lower.contains("no speech") {
        Some("Check that the selected track contains speech. Try another audio track or import subtitles.".into())
    } else if lower.contains("api key")
        || lower.contains("no enabled ai provider")
        || lower.contains("not signed in")
    {
        Some(
            "Sign in to a local CLI (`codex`, `claude`, `agy`, `gemini`) or configure an API key / Ollama URL in Settings → AI Providers."
                .to_string(),
        )
    } else if matches!(
        err,
        GlossubError::Provider {
            retryable: true,
            ..
        }
    ) {
        Some(
            "This looks like a temporary AI provider error — click Retry to resume from the last saved batch checkpoint."
                .to_string(),
        )
    } else if matches!(err, GlossubError::Whisper(_)) {
        Some("Check the audio track and selected model. Repair a damaged model in Models & Settings, then retry.".into())
    } else if matches!(err, GlossubError::Provider { .. }) {
        Some("Test the selected provider and model in Models & Settings, then retry. Saved translation batches are retained.".into())
    } else if matches!(err, GlossubError::Io(_) | GlossubError::Database(_)) {
        Some("Check free space and folder permissions. Retry from My library after resolving the problem.".into())
    } else {
        None
    };

    (msg, hint)
}

/// Computes weighted overall progress `0.0..=1.0` per Spec §4.4.
pub fn weighted_progress(stage: JobStage, stage_progress: f64, is_asr: bool) -> f64 {
    let sp = stage_progress.clamp(0.0, 1.0);
    if is_asr {
        match stage {
            JobStage::Queued => 0.0,
            JobStage::Extract => 0.05 * sp,
            JobStage::Transcribe => 0.05 + 0.30 * sp,
            JobStage::Bible => 0.35 + 0.07 * sp,
            JobStage::Translate => 0.42 + 0.48 * sp,
            JobStage::Align => 0.90 + 0.06 * sp,
            JobStage::Render => 0.96 + 0.04 * sp,
            JobStage::Done => 1.0,
            JobStage::Error | JobStage::Cancelled => 0.0,
        }
    } else {
        match stage {
            JobStage::Queued => 0.0,
            JobStage::Extract => 0.05 * sp,
            JobStage::Transcribe => 0.05,
            JobStage::Bible => 0.05 + 0.10 * sp,
            JobStage::Translate => 0.15 + 0.72 * sp,
            JobStage::Align => 0.87 + 0.06 * sp,
            JobStage::Render => 0.93 + 0.07 * sp,
            JobStage::Done => 1.0,
            JobStage::Error | JobStage::Cancelled => 0.0,
        }
    }
}

enum DbWriteCmd {
    Progress {
        stage: JobStage,
        progress: f64,
        message: String,
        batch_done: usize,
        batch_total: usize,
    },
    Bible(ShowBible),
    Checkpoint {
        stage: String,
        payload_json: String,
    },
    /// Flushes all preceding FIFO writes, signals completion, and terminates the writer task.
    Shutdown(oneshot::Sender<()>),
}

struct MonotonicProgress {
    bits: AtomicU64,
}

impl MonotonicProgress {
    fn new(initial: f64) -> Self {
        Self {
            bits: AtomicU64::new(initial.clamp(0.0, 1.0).to_bits()),
        }
    }

    fn advance(&self, candidate: f64) -> f64 {
        let c = candidate.clamp(0.0, 1.0);
        let mut prev = f64::from_bits(self.bits.load(Ordering::Relaxed));
        while c > prev {
            match self.bits.compare_exchange_weak(
                prev.to_bits(),
                c.to_bits(),
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => return c,
                Err(actual) => prev = f64::from_bits(actual),
            }
        }
        prev
    }
}

fn check_cancelled(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        Err(GlossubError::Cancelled)
    } else {
        Ok(())
    }
}

async fn run_job_orchestrator(
    state: AppState,
    job: Job,
    reuse_checkpoints: bool,
    cancel: CancellationToken,
    tx: broadcast::Sender<JobEvent>,
) -> Result<()> {
    // Wait for a job concurrency slot (cancellable).
    let _job_permit = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(GlossubError::Cancelled),
        permit = state.job_sem.clone().acquire_owned() => {
            permit.map_err(|_| GlossubError::Cancelled)?
        }
    };
    check_cancelled(&cancel)?;

    let cfg = state.config.read().await.clone();
    let is_asr =
        job.media_kind != "subtitle" && job.subtitle_path.is_none() && job.subtitle_track.is_none();

    let progress_tracker = Arc::new(MonotonicProgress::new(0.0));

    // Sequential background DB writer preserves exact checkpoint/progress ordering.
    let (db_tx, mut db_rx) = mpsc::unbounded_channel::<DbWriteCmd>();
    let db_for_writer = state.db.clone();
    let job_id_writer = job.id.clone();
    let writer_handle = tokio::spawn(async move {
        while let Some(cmd) = db_rx.recv().await {
            match cmd {
                DbWriteCmd::Progress {
                    stage,
                    progress,
                    message,
                    batch_done,
                    batch_total,
                } => {
                    db_for_writer
                        .update_job_progress(
                            &job_id_writer,
                            JobStatus::Running,
                            stage,
                            progress,
                            message,
                            batch_done,
                            batch_total,
                        )
                        .await?;
                }
                DbWriteCmd::Bible(bible) => {
                    db_for_writer.save_job_bible(&job_id_writer, &bible).await?;
                    if let Ok(json) = serde_json::to_string(&bible) {
                        db_for_writer
                            .save_checkpoint(&job_id_writer, "show_bible", &json)
                            .await?;
                    }
                }
                DbWriteCmd::Checkpoint {
                    stage,
                    payload_json,
                } => {
                    db_for_writer
                        .save_checkpoint(&job_id_writer, &stage, &payload_json)
                        .await?;
                }
                DbWriteCmd::Shutdown(ack) => {
                    let _ = ack.send(());
                    break;
                }
            }
        }
        Ok::<(), GlossubError>(())
    });

    let stages_res = run_job_stages(
        &state,
        &job,
        &cfg,
        is_asr,
        reuse_checkpoints,
        &cancel,
        &tx,
        db_tx.clone(),
        progress_tracker,
    )
    .await;

    // Guarantee ALL queued progress/checkpoint writes finish and the writer task exits
    // cleanly BEFORE committing final `done` / `error` / `cancelled` status.
    let (ack_tx, ack_rx) = oneshot::channel();
    let _ = db_tx.send(DbWriteCmd::Shutdown(ack_tx));
    drop(db_tx);
    let _ = ack_rx.await;
    writer_handle
        .await
        .map_err(|e| GlossubError::Internal(format!("Checkpoint writer failed: {e}")))??;

    let (cue_list, outputs) = stages_res?;

    state.db.complete_job(&job.id, &cue_list, &outputs).await?;
    let _ = tx.send(JobEvent::Done {
        id: job.id.clone(),
        status: JobStatus::Done,
        progress: 1.0,
        outputs,
        cues_count: cue_list.cues.len(),
    });

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_job_stages(
    state: &AppState,
    job: &Job,
    cfg: &AppConfig,
    is_asr: bool,
    reuse_checkpoints: bool,
    cancel: &CancellationToken,
    tx: &broadcast::Sender<JobEvent>,
    db_tx: mpsc::UnboundedSender<DbWriteCmd>,
    progress_tracker: Arc<MonotonicProgress>,
) -> Result<(CueList, Vec<JobOutput>)> {
    let emit_progress = {
        let tx = tx.clone();
        let db_tx = db_tx.clone();
        let tracker = Arc::clone(&progress_tracker);
        move |stage: JobStage,
              stage_progress: f64,
              message: String,
              batch_done: Option<usize>,
              batch_total: Option<usize>| {
            let overall = tracker.advance(weighted_progress(stage, stage_progress, is_asr));
            let _ = tx.send(JobEvent::Progress {
                stage,
                stage_progress: stage_progress.clamp(0.0, 1.0),
                progress: overall,
                message: message.clone(),
                batch_done,
                batch_total,
            });
            let _ = db_tx.send(DbWriteCmd::Progress {
                stage,
                progress: overall,
                message,
                batch_done: batch_done.unwrap_or(0),
                batch_total: batch_total.unwrap_or(0),
            });
        }
    };

    emit_progress(
        JobStage::Extract,
        0.02,
        "Starting subtitle pipeline...".to_string(),
        None,
        None,
    );

    // -----------------------------------------------------------------------
    // Stage 1 (Extract) & Stage 2 (Transcribe) — or checkpoint resume
    // -----------------------------------------------------------------------
    let mut cue_list: CueList = if reuse_checkpoints
        && let Some(raw_cp) = state.db.load_checkpoint(&job.id, "cues_prepared").await?
        && let Ok(restored) = serde_json::from_str::<CueList>(&raw_cp)
        && !restored.cues.is_empty()
    {
        emit_progress(
            if is_asr {
                JobStage::Transcribe
            } else {
                JobStage::Extract
            },
            1.0,
            format!("Resumed cached transcript ({} cues)", restored.cues.len()),
            None,
            None,
        );
        restored
    } else if !is_asr {
        // Zero-ASR fast path: external subtitle file or embedded text subtitle track.
        emit_progress(
            JobStage::Extract,
            0.25,
            "Importing existing subtitles...".to_string(),
            None,
            None,
        );
        let media_path = Path::new(&job.media_path);
        let duration_opt = if job.media_kind != "subtitle" {
            media::probe_media(media_path)
                .await
                .ok()
                .map(|p| p.duration_sec)
                .filter(|&d| d > 0.0)
        } else {
            None
        };

        let raw_cues = if job.media_kind == "subtitle" {
            media::parse_subtitle_file(media_path)?
        } else if let Some(ref sp) = job.subtitle_path {
            media::parse_subtitle_file(Path::new(sp))?
        } else if let Some(track_idx) = job.subtitle_track {
            media::extract_embedded_subtitle(media_path, track_idx).await?
        } else {
            return Err(GlossubError::BadRequest(
                "no subtitle source specified".to_string(),
            ));
        };

        if raw_cues.is_empty() {
            return Err(GlossubError::SubtitleParse(
                "imported subtitle source contains no timed cues".to_string(),
            ));
        }

        let src_lang = job
            .source_lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            .unwrap_or("en");

        let mut list =
            pipeline::prepare_imported_cues(raw_cues, src_lang, &job.target_lang, duration_opt);
        list.media_path = Some(job.media_path.clone());
        let _ = state
            .db
            .update_job_source_lang(&job.id, &list.source_lang)
            .await;
        if let Ok(json) = serde_json::to_string(&list) {
            let _ = db_tx.send(DbWriteCmd::Checkpoint {
                stage: "cues_prepared".to_string(),
                payload_json: json,
            });
        }
        emit_progress(
            JobStage::Extract,
            1.0,
            format!("Imported {} subtitle cues", list.cues.len()),
            None,
            None,
        );
        list
    } else {
        // ASR path: probe -> extract 16 kHz mono PCM -> Whisper -> cleanup + segment + romanize.
        let media_path = Path::new(&job.media_path);
        emit_progress(
            JobStage::Extract,
            0.15,
            "Probing media file...".to_string(),
            None,
            None,
        );
        let probe = media::probe_media(media_path).await?;
        probe.require_audio(job.audio_track)?;
        check_cancelled(cancel)?;

        // Fail fast BEFORE extracting PCM if the Whisper model is not downloaded yet.
        let model_id = if job.whisper_model.trim().is_empty() {
            cfg.whisper.default_model.clone()
        } else {
            job.whisper_model.clone()
        };
        let model_path = state.model_manager.resolve_installed_model(&model_id)?;
        if reuse_checkpoints && media::compute_media_hash(media_path).await? != job.media_sha256 {
            return Err(GlossubError::BadRequest(
                "The original media has changed. Restore it or generate a new job.".into(),
            ));
        }

        emit_progress(
            JobStage::Extract,
            0.45,
            "Extracting 16 kHz mono audio...".to_string(),
            None,
            None,
        );
        let pcm = media::extract_pcm_16k_mono_track(media_path, job.audio_track).await?;
        check_cancelled(cancel)?;
        emit_progress(
            JobStage::Extract,
            1.0,
            format!("Audio ready ({:.1}s)", probe.duration_sec),
            None,
            None,
        );

        // Acquire Whisper semaphore (permits = 1) for 8 GB Mac RAM safety.
        emit_progress(
            JobStage::Transcribe,
            0.01,
            "Waiting for local Whisper engine...".to_string(),
            None,
            None,
        );
        let whisper_permit = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(GlossubError::Cancelled),
            permit = state.whisper_sem.clone().acquire_owned() => {
                permit.map_err(|_| GlossubError::Cancelled)?
            }
        };

        let explicit_source = job
            .source_lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            .map(str::to_string);

        let transcribe_opts = TranscribeOptions {
            model_id: model_id.clone(),
            model_path,
            backend: cfg.whisper.backend,
            cli_binary_path: cfg.whisper.cli_binary_path.clone(),
            language: explicit_source.clone(),
            threads: cfg.whisper.threads,
        };

        let emit_whisper = emit_progress.clone();
        let progress_cb: whisper::ProgressCallback = Arc::new(move |frac, msg| {
            emit_whisper(JobStage::Transcribe, frac, msg, None, None);
        });

        let transcript_res = whisper::transcribe_resumable(
            pcm,
            transcribe_opts,
            Some(cancel.clone()),
            Some(progress_cb),
            Some(whisper::WindowCache {
                db: state.db.clone(),
                job_id: job.id.clone(),
                resume: reuse_checkpoints,
            }),
        )
        .await;

        // Release Whisper semaphore immediately after inference completes!
        drop(whisper_permit);

        let transcript = transcript_res?;
        check_cancelled(cancel)?;

        let mut list = pipeline::prepare_from_transcript(
            &transcript,
            &SegmentRules::default(),
            explicit_source.as_deref(),
            &job.target_lang,
        );
        list.media_path = Some(job.media_path.clone());
        if probe.duration_sec > 0.0 {
            list.media_duration_sec = Some(probe.duration_sec);
        }

        if list.cues.is_empty() {
            return Err(GlossubError::Whisper(format!(
                "Whisper detected no spoken dialogue on audio track {}.",
                job.audio_track + 1
            )));
        }

        let _ = state
            .db
            .update_job_source_lang(&job.id, &list.source_lang)
            .await;

        if let Ok(json) = serde_json::to_string(&list) {
            let _ = db_tx.send(DbWriteCmd::Checkpoint {
                stage: "cues_prepared".to_string(),
                payload_json: json,
            });
        }
        emit_progress(
            JobStage::Transcribe,
            1.0,
            format!(
                "Transcribed {} cues ({})",
                list.cues.len(),
                list.source_lang
            ),
            None,
            None,
        );
        list
    };

    check_cancelled(cancel)?;

    // -----------------------------------------------------------------------
    // Stage 3: Pass 0 Show Bible + Pass 1 Translate/Align + Pass 2 Repair
    // -----------------------------------------------------------------------
    let mut existing_bible: Option<ShowBible> = None;
    let mut already_translated_ids: HashSet<usize> = HashSet::new();

    if reuse_checkpoints {
        if let Some(raw_bible) = state.db.load_checkpoint(&job.id, "show_bible").await?
            && let Ok(bible) = serde_json::from_str::<ShowBible>(&raw_bible)
        {
            existing_bible = Some(bible);
        }
        if let Some(raw_cues) = state.db.load_checkpoint(&job.id, "cues_translated").await?
            && let Ok(saved_cues) = serde_json::from_str::<Vec<Cue>>(&raw_cues)
            && saved_cues.len() == cue_list.cues.len()
        {
            for (dst, saved) in cue_list.cues.iter_mut().zip(saved_cues) {
                if dst.id == saved.id && !saved.translation.trim().is_empty() {
                    dst.translation = saved.translation;
                    dst.groups = saved.groups;
                    dst.alignment_coverage = saved.alignment_coverage;
                    dst.note = saved.note;
                    already_translated_ids.insert(dst.id);
                }
            }
        }
    }

    let provider_id = (!job.llm_provider.trim().is_empty()).then_some(job.llm_provider.as_str());
    let model_override = (!job.llm_model.trim().is_empty()).then_some(job.llm_model.as_str());
    let provider = providers::build_provider(cfg, provider_id, model_override)?;

    let batch_size = cfg.translation.batch_size.max(1);
    let total_batches_est = cue_list.cues.len().div_ceil(batch_size).max(1);

    let translation_opts = TranslationOptions {
        source_lang: cue_list.source_lang.clone(),
        target_lang: job.target_lang.clone(),
        title: if job.title.trim().is_empty() {
            job.media_name.clone()
        } else {
            job.title.clone()
        },
        batch_size,
        context_window: cfg.translation.context_window,
        concurrency: Some(
            cfg.translation
                .concurrency
                .min(provider.recommended_concurrency())
                .max(1),
        ),
        max_groups: 8,
        align: job.align,
        study_notes: job.study_notes,
        enable_show_bible: cfg.translation.enable_show_bible,
        two_pass_mode: cfg.translation.two_pass_mode,
        existing_bible,
        already_translated_ids,
        model: model_override.map(str::to_string),
        effort: cfg
            .provider_by_id(provider.id())
            .and_then(|p| p.effort.clone()),
    };

    let tx_bible = tx.clone();
    let db_tx_bible = db_tx.clone();
    let db_tx_cp = db_tx.clone();
    let tx_cp = tx.clone();
    let tracker_cp = Arc::clone(&progress_tracker);
    let emit_pipe = emit_progress.clone();

    let hooks = PipelineHooks {
        on_bible: Some(Arc::new(move |bible| {
            let _ = tx_bible.send(JobEvent::Bible {
                show_bible: bible.clone(),
            });
            let _ = db_tx_bible.send(DbWriteCmd::Bible(bible.clone()));
        })),
        on_checkpoint: Some(Arc::new(move |done, total, cues_snapshot| {
            if let Ok(payload_json) = serde_json::to_string(cues_snapshot) {
                let _ = db_tx_cp.send(DbWriteCmd::Checkpoint {
                    stage: "cues_translated".to_string(),
                    payload_json,
                });
            }
            let frac = done as f64 / total.max(1) as f64;
            let overall = tracker_cp.advance(weighted_progress(JobStage::Translate, frac, is_asr));
            let msg = format!("Processed translation batch {done} of {total}");
            let _ = tx_cp.send(JobEvent::Progress {
                stage: JobStage::Translate,
                stage_progress: frac,
                progress: overall,
                message: msg.clone(),
                batch_done: Some(done),
                batch_total: Some(total),
            });
            let _ = db_tx_cp.send(DbWriteCmd::Progress {
                stage: JobStage::Translate,
                progress: overall,
                message: msg,
                batch_done: done,
                batch_total: total,
            });
        })),
        on_progress: Some(Arc::new(move |stage, stage_prog, msg| {
            let (bd, bt) = if stage == JobStage::Translate {
                (
                    Some(
                        ((stage_prog * total_batches_est as f64).round() as usize)
                            .min(total_batches_est),
                    ),
                    Some(total_batches_est),
                )
            } else {
                (None, None)
            };
            emit_pipe(stage, stage_prog, msg.to_string(), bd, bt);
        })),
        cancel: cancel.clone(),
    };

    pipeline::run_translation_pipeline(provider, &mut cue_list, &translation_opts, &hooks, is_asr)
        .await?;
    check_cancelled(cancel)?;

    // -----------------------------------------------------------------------
    // Stage 4: Atomic Export Rendering (returned to orchestrator for clean flush + commit)
    // -----------------------------------------------------------------------
    emit_progress(
        JobStage::Render,
        0.2,
        "Rendering bilingual subtitle exports...".to_string(),
        None,
        None,
    );

    let exports_dir = cfg.exports_dir().join(&job.id);
    let outputs = render_job_exports(job, &cue_list, &exports_dir, None, None, false)?;

    Ok((cue_list, outputs))
}

/// Renders all configured formats for a job atomically into `exports_dir`.
pub fn render_job_exports(
    job: &Job,
    cue_list: &CueList,
    exports_dir: &Path,
    layout_override: Option<RenderLayout>,
    romaji_override: Option<RomajiMode>,
    speakers: bool,
) -> Result<Vec<JobOutput>> {
    std::fs::create_dir_all(exports_dir)?;
    let stem = file_stem_sanitized(&job.media_name);
    let title = if job.title.trim().is_empty() {
        stem.clone()
    } else {
        job.title.clone()
    };

    let render_opts = RenderOptions {
        title,
        source_lang: cue_list.source_lang.clone(),
        target_lang: cue_list.target_lang.clone(),
        layout: layout_override.unwrap_or(job.layout),
        romaji: romaji_override.unwrap_or(job.romaji),
        speakers,
        style: RenderStyle::default(),
    };

    let formats: Vec<String> = if job.formats.is_empty() {
        vec!["ass".to_string(), "srt".to_string()]
    } else {
        job.formats.clone()
    };

    let mut outputs = Vec::new();
    let mut seen = HashSet::new();
    for raw_fmt in formats {
        let lower = raw_fmt.trim().to_ascii_lowercase();
        let Some(fmt) = parse_export_format(&lower) else {
            continue;
        };
        if !seen.insert(lower.clone()) {
            continue;
        }
        let content = render::render_format(cue_list, fmt, &render_opts)?;
        let out_path = exports_dir.join(format!("{stem}.{lower}"));
        let bytes = render::write_atomic(&out_path, &content)?;
        outputs.push(JobOutput {
            fmt: lower,
            path: out_path.to_string_lossy().to_string(),
            bytes,
        });
    }
    Ok(outputs)
}

/// Parses a format string (`ass`, `srt`, `vtt`, `json`) into `ExportFormat`.
pub fn parse_export_format(fmt: &str) -> Option<ExportFormat> {
    match fmt.trim().to_ascii_lowercase().as_str() {
        "ass" => Some(ExportFormat::Ass),
        "srt" => Some(ExportFormat::Srt),
        "vtt" | "webvtt" => Some(ExportFormat::Vtt),
        "json" => Some(ExportFormat::Json),
        _ => None,
    }
}

/// Sanitizes a filename stem for safe cross-platform export file names.
pub fn file_stem_sanitized(name: &str) -> String {
    let raw_stem = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("subtitles");
    let cleaned: String = raw_stem
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        "subtitles".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Parameters for running the full pipeline directly from the CLI (`glossub translate`).
pub struct DirectTranslateParams {
    pub input_path: PathBuf,
    pub source_lang: Option<String>,
    pub target_lang: String,
    pub provider_id: Option<String>,
    pub model_override: Option<String>,
    pub whisper_model: Option<String>,
    pub subtitle_path: Option<PathBuf>,
    pub subtitle_track: Option<usize>,
    pub audio_track: usize,
    pub layout: RenderLayout,
    pub romaji: RomajiMode,
    pub align: bool,
    pub study_notes: bool,
    pub two_pass: bool,
    pub title: String,
    pub formats: Vec<String>,
    pub out_dir: PathBuf,
    pub burn: bool,
}

/// Outcome of a direct CLI translation run.
pub struct DirectTranslateOutcome {
    pub cue_list: CueList,
    pub outputs: Vec<JobOutput>,
    pub burned_mp4: Option<PathBuf>,
    pub model_used: String,
}

/// Progress callback for direct CLI translation runs.
pub type DirectProgressCallback = Arc<dyn Fn(f64, &str) + Send + Sync>;

/// Executes the complete local pipeline directly for the CLI without needing the HTTP server.
pub async fn run_direct_translate(
    cfg: &AppConfig,
    params: DirectTranslateParams,
    on_progress: DirectProgressCallback,
    cancel: CancellationToken,
) -> Result<DirectTranslateOutcome> {
    let media_kind = media::classify_media_kind(&params.input_path).to_string();
    let is_asr = media_kind != "subtitle"
        && params.subtitle_path.is_none()
        && params.subtitle_track.is_none();

    let model_manager = ModelManager::new(cfg.models_dir());

    if is_asr {
        let id = params
            .whisper_model
            .as_deref()
            .unwrap_or(&cfg.whisper.default_model);
        if let Ok(spec) = whisper::find_model_spec(id)
            && model_manager.resolve_installed_model(id).is_err()
        {
            on_progress(
                0.01,
                &format!(
                    "Downloading and verifying {id} ({} MB)...",
                    spec.size_bytes / 1_000_000
                ),
            );
            whisper::download_model(id, model_manager.models_dir(), None, None).await?;
        }
    }
    on_progress(0.02, "Checking model, tools and provider...");
    let provider = preflight(
        cfg,
        &model_manager,
        is_asr.then_some(
            params
                .whisper_model
                .as_deref()
                .unwrap_or(&cfg.whisper.default_model),
        ),
        params.subtitle_track.is_some(),
        params.provider_id.as_deref(),
        params.model_override.as_deref(),
    )
    .await?;

    let mut cue_list = if !is_asr {
        let duration_opt = if media_kind != "subtitle" {
            media::probe_media(&params.input_path)
                .await
                .ok()
                .map(|p| p.duration_sec)
                .filter(|&d| d > 0.0)
        } else {
            None
        };

        let raw_cues = if media_kind == "subtitle" {
            media::parse_subtitle_file(&params.input_path)?
        } else if let Some(ref sp) = params.subtitle_path {
            media::parse_subtitle_file(sp)?
        } else if let Some(track_idx) = params.subtitle_track {
            media::extract_embedded_subtitle(&params.input_path, track_idx).await?
        } else {
            return Err(GlossubError::BadRequest(
                "no subtitle source specified".to_string(),
            ));
        };

        if raw_cues.is_empty() {
            return Err(GlossubError::SubtitleParse(
                "imported subtitle file has no timed cues".to_string(),
            ));
        }
        let src_lang = params
            .source_lang
            .as_deref()
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            .unwrap_or("en");
        let mut list =
            pipeline::prepare_imported_cues(raw_cues, src_lang, &params.target_lang, duration_opt);
        list.media_path = Some(params.input_path.to_string_lossy().to_string());
        on_progress(0.08, &format!("Imported {} cues", list.cues.len()));
        list
    } else {
        let probe = media::probe_media(&params.input_path).await?;
        probe.require_audio(params.audio_track)?;
        let model_id = params
            .whisper_model
            .clone()
            .unwrap_or_else(|| cfg.whisper.default_model.clone());
        let model_path = model_manager.resolve_installed_model(&model_id)?;

        on_progress(0.05, "Extracting 16 kHz mono audio...");
        let pcm = media::extract_pcm_16k_mono_track(&params.input_path, params.audio_track).await?;

        let explicit_source = params
            .source_lang
            .as_deref()
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            .map(str::to_string);

        let transcribe_opts = TranscribeOptions {
            model_id,
            model_path,
            backend: cfg.whisper.backend,
            cli_binary_path: cfg.whisper.cli_binary_path.clone(),
            language: explicit_source.clone(),
            threads: cfg.whisper.threads,
        };

        let prog_w = Arc::clone(&on_progress);
        let w_cb: whisper::ProgressCallback = Arc::new(move |frac, msg| {
            prog_w(weighted_progress(JobStage::Transcribe, frac, true), &msg);
        });

        let transcript =
            whisper::transcribe_samples(pcm, transcribe_opts, Some(cancel.clone()), Some(w_cb))
                .await?;
        let mut list = pipeline::prepare_from_transcript(
            &transcript,
            &SegmentRules::default(),
            explicit_source.as_deref(),
            &params.target_lang,
        );
        list.media_path = Some(params.input_path.to_string_lossy().to_string());
        if probe.duration_sec > 0.0 {
            list.media_duration_sec = Some(probe.duration_sec);
        }
        if list.cues.is_empty() {
            return Err(GlossubError::Whisper(
                "Whisper detected no speech in input media".to_string(),
            ));
        }
        list
    };

    let media_name = params
        .input_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("video")
        .to_string();
    let title = if params.title.trim().is_empty() {
        file_stem_sanitized(&media_name)
    } else {
        params.title.clone()
    };

    let t_opts = TranslationOptions {
        source_lang: cue_list.source_lang.clone(),
        target_lang: params.target_lang.clone(),
        title: title.clone(),
        batch_size: cfg.translation.batch_size.max(1),
        context_window: cfg.translation.context_window,
        concurrency: Some(
            cfg.translation
                .concurrency
                .min(provider.recommended_concurrency())
                .max(1),
        ),
        max_groups: 8,
        align: params.align,
        study_notes: params.study_notes,
        enable_show_bible: cfg.translation.enable_show_bible,
        two_pass_mode: params.two_pass || cfg.translation.two_pass_mode,
        existing_bible: None,
        already_translated_ids: HashSet::new(),
        model: params.model_override.clone(),
        effort: cfg
            .provider_by_id(provider.id())
            .and_then(|p| p.effort.clone()),
    };

    let prog_t = Arc::clone(&on_progress);
    let hooks = PipelineHooks {
        on_bible: None,
        on_checkpoint: None,
        on_progress: Some(Arc::new(move |stage, sp, msg| {
            prog_t(weighted_progress(stage, sp, is_asr), msg);
        })),
        cancel,
    };

    let t_res =
        pipeline::run_translation_pipeline(provider, &mut cue_list, &t_opts, &hooks, is_asr)
            .await?;

    on_progress(0.95, "Exporting subtitle files...");
    std::fs::create_dir_all(&params.out_dir)?;

    let stem = file_stem_sanitized(&media_name);
    let render_opts = RenderOptions {
        title,
        source_lang: cue_list.source_lang.clone(),
        target_lang: cue_list.target_lang.clone(),
        layout: params.layout,
        romaji: params.romaji,
        speakers: false,
        style: RenderStyle::default(),
    };

    let mut outputs = Vec::new();
    let mut ass_path_for_burn: Option<PathBuf> = None;

    for raw_fmt in &params.formats {
        let lower = raw_fmt.trim().to_ascii_lowercase();
        let Some(fmt) = parse_export_format(&lower) else {
            continue;
        };
        let content = render::render_format(&cue_list, fmt, &render_opts)?;
        let out_path = params
            .out_dir
            .join(format!("{stem}.{}.{lower}", cue_list.target_lang));
        let bytes = render::write_atomic(&out_path, &content)?;
        if fmt == ExportFormat::Ass {
            ass_path_for_burn = Some(out_path.clone());
        }
        outputs.push(JobOutput {
            fmt: lower,
            path: out_path.to_string_lossy().to_string(),
            bytes,
        });
    }

    let burned_mp4 = if params.burn && media_kind == "video" {
        on_progress(0.97, "Burning subtitles into MP4 via FFmpeg...");
        let temp_ass;
        let ass_file = if let Some(ref existing) = ass_path_for_burn {
            existing.as_path()
        } else {
            let ass_content = render::render_ass(&cue_list.cues, &render_opts);
            temp_ass = params.out_dir.join(format!("{stem}.burnin.tmp.ass"));
            render::write_atomic(&temp_ass, &ass_content)?;
            temp_ass.as_path()
        };
        let out_mp4 = params
            .out_dir
            .join(format!("{stem}.{}.bilingual.mp4", cue_list.target_lang));
        media::burn_in_ass_track(&params.input_path, ass_file, &out_mp4, params.audio_track)
            .await?;
        if ass_path_for_burn.is_none() {
            let _ = std::fs::remove_file(ass_file);
        }
        Some(out_mp4)
    } else {
        None
    };

    on_progress(1.0, "Complete");
    Ok(DirectTranslateOutcome {
        cue_list,
        outputs,
        burned_mp4,
        model_used: t_res.model_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffmpeg_install_hint_only_for_missing_binary() {
        let (msg, hint) = classify_job_error(&GlossubError::Ffmpeg {
            message: "Could not decode audio track 2".into(),
            stderr: Some("Invalid stream specifier\nmore diagnostics".into()),
        });
        assert!(msg.contains("Invalid stream specifier"));
        assert!(!msg.contains("more diagnostics"));
        assert!(!hint.unwrap().contains("Install"));
        let (_, hint) = classify_job_error(&GlossubError::Ffmpeg {
            message: "ffprobe not found in PATH".into(),
            stderr: None,
        });
        assert!(hint.unwrap().contains("Install"));
    }
}
