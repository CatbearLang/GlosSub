//! Local SQLite persistence (`jobs`, `job_checkpoints`, `gloss_cache`, `vocab` + FTS5) with WAL mode.

use crate::{
    error::{GlossubError, Result},
    models::{
        CreateVocabRequest, CueList, GlossExplanation, Job, JobOutput, JobStage, JobStatus,
        RenderLayout, RomajiMode, ShowBible, VocabEntry,
    },
};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use std::path::Path;
use std::sync::{Arc, Mutex};

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id              TEXT PRIMARY KEY,
    identity        TEXT UNIQUE NOT NULL,
    media_path      TEXT NOT NULL,
    media_name      TEXT NOT NULL,
    media_kind      TEXT NOT NULL,
    media_sha256    TEXT NOT NULL,
    subtitle_path   TEXT,
    subtitle_track  INTEGER,
    audio_track     INTEGER NOT NULL DEFAULT 0,
    source_lang     TEXT,
    target_lang     TEXT NOT NULL,
    title           TEXT NOT NULL DEFAULT '',
    layout          TEXT NOT NULL DEFAULT 'stacked',
    romaji          TEXT NOT NULL DEFAULT 'replace',
    align           INTEGER NOT NULL DEFAULT 1,
    study_notes     INTEGER NOT NULL DEFAULT 1,
    formats_json    TEXT NOT NULL DEFAULT '["ass","srt"]',
    whisper_model   TEXT NOT NULL,
    llm_provider    TEXT NOT NULL,
    llm_model       TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending',
    stage           TEXT NOT NULL DEFAULT 'queued',
    progress        REAL NOT NULL DEFAULT 0.0,
    message         TEXT NOT NULL DEFAULT '',
    error           TEXT,
    hint            TEXT,
    show_bible_json TEXT,
    cues_json       TEXT,
    outputs_json    TEXT NOT NULL DEFAULT '[]',
    cues_count      INTEGER NOT NULL DEFAULT 0,
    batch_done      INTEGER NOT NULL DEFAULT 0,
    batch_total     INTEGER NOT NULL DEFAULT 0,
    revision        INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_updated ON jobs(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);

CREATE TABLE IF NOT EXISTS job_checkpoints (
    job_id       TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    stage        TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    PRIMARY KEY (job_id, stage)
);

CREATE TABLE IF NOT EXISTS gloss_cache (
    cache_key     TEXT PRIMARY KEY,
    job_id        TEXT REFERENCES jobs(id) ON DELETE CASCADE,
    cue_id        INTEGER,
    source_lang   TEXT NOT NULL,
    target_lang   TEXT NOT NULL,
    term          TEXT NOT NULL,
    cue_hash      TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gloss_job ON gloss_cache(job_id);

CREATE TABLE IF NOT EXISTS vocab (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id             TEXT REFERENCES jobs(id) ON DELETE SET NULL,
    cue_id             INTEGER,
    source_lang        TEXT NOT NULL,
    target_lang        TEXT NOT NULL,
    surface            TEXT NOT NULL,
    lemma              TEXT NOT NULL,
    reading            TEXT NOT NULL DEFAULT '',
    pos                TEXT NOT NULL DEFAULT '',
    contextual_meaning TEXT NOT NULL,
    literal_meaning    TEXT NOT NULL DEFAULT '',
    register           TEXT NOT NULL DEFAULT 'neutral',
    grammar_note       TEXT NOT NULL DEFAULT '',
    context_src        TEXT NOT NULL DEFAULT '',
    context_tgt        TEXT NOT NULL DEFAULT '',
    source_title       TEXT NOT NULL DEFAULT '',
    timestamp_sec      REAL,
    created_at         TEXT NOT NULL,
    UNIQUE(source_lang, target_lang, lemma, context_src)
);
CREATE INDEX IF NOT EXISTS idx_vocab_created ON vocab(created_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS vocab_fts USING fts5(
    surface,
    lemma,
    reading,
    contextual_meaning,
    literal_meaning,
    grammar_note,
    context_src,
    context_tgt,
    source_title,
    content='vocab',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS vocab_ai AFTER INSERT ON vocab BEGIN
    INSERT INTO vocab_fts(
        rowid, surface, lemma, reading, contextual_meaning,
        literal_meaning, grammar_note, context_src, context_tgt, source_title
    ) VALUES (
        new.id, new.surface, new.lemma, new.reading, new.contextual_meaning,
        new.literal_meaning, new.grammar_note, new.context_src, new.context_tgt, new.source_title
    );
END;

CREATE TRIGGER IF NOT EXISTS vocab_ad AFTER DELETE ON vocab BEGIN
    INSERT INTO vocab_fts(
        vocab_fts, rowid, surface, lemma, reading, contextual_meaning,
        literal_meaning, grammar_note, context_src, context_tgt, source_title
    ) VALUES (
        'delete', old.id, old.surface, old.lemma, old.reading, old.contextual_meaning,
        old.literal_meaning, old.grammar_note, old.context_src, old.context_tgt, old.source_title
    );
END;

CREATE TRIGGER IF NOT EXISTS vocab_au AFTER UPDATE ON vocab BEGIN
    INSERT INTO vocab_fts(
        vocab_fts, rowid, surface, lemma, reading, contextual_meaning,
        literal_meaning, grammar_note, context_src, context_tgt, source_title
    ) VALUES (
        'delete', old.id, old.surface, old.lemma, old.reading, old.contextual_meaning,
        old.literal_meaning, old.grammar_note, old.context_src, old.context_tgt, old.source_title
    );
    INSERT INTO vocab_fts(
        rowid, surface, lemma, reading, contextual_meaning,
        literal_meaning, grammar_note, context_src, context_tgt, source_title
    ) VALUES (
        new.id, new.surface, new.lemma, new.reading, new.contextual_meaning,
        new.literal_meaning, new.grammar_note, new.context_src, new.context_tgt, new.source_title
    );
END;
"#;

/// Outcome of an optimistic-locked `save_job_cues_checked` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveCuesOutcome {
    Updated { revision: u64 },
    Conflict { current_revision: u64 },
}

/// Thread-safe local SQLite store using WAL mode and async `spawn_blocking` dispatch.
#[derive(Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
}

impl Database {
    /// Opens (or creates) a local SQLite database at `path`, applying WAL pragmas and migrations.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        Self::init(conn)
    }

    /// Opens an ephemeral in-memory SQLite database (primarily for unit/integration tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;
        conn.execute_batch(SCHEMA_SQL)?;
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (1, ?1)",
            params![now],
        )?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    async fn with_conn<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        tokio::task::spawn_blocking(move || {
            let mut guard = conn
                .lock()
                .map_err(|_| GlossubError::Internal("SQLite mutex poisoned".to_string()))?;
            f(&mut guard)
        })
        .await
        .map_err(|e| GlossubError::Internal(format!("database worker panicked: {e}")))?
    }

    /// Marks any `pending` or `running` jobs from a previous crashed process as `interrupted`.
    pub async fn recover_interrupted_jobs(&self) -> Result<usize> {
        self.with_conn(|conn| {
            let now = Utc::now().to_rfc3339();
            let count = conn.execute(
                "UPDATE jobs
                 SET status = 'interrupted',
                     message = CASE WHEN message = '' THEN 'Interrupted on restart — click Retry to resume' ELSE message END,
                     updated_at = ?1
                 WHERE status IN ('pending', 'running')",
                params![now],
            )?;
            Ok(count)
        })
        .await
    }

    /// Inserts a new job record (or replaces an existing job with the same identity when forced).
    pub async fn create_job(&self, job: &Job) -> Result<Job> {
        let job = job.clone();
        self.with_conn(move |conn| {
            let formats_json = serde_json::to_string(&job.formats)?;
            let show_bible_json = job
                .show_bible
                .as_ref()
                .map(serde_json::to_string)
                .transpose()?;
            let outputs_json = serde_json::to_string(&job.outputs)?;
            let created_at = job.created_at.to_rfc3339();
            let updated_at = job.updated_at.to_rfc3339();

            conn.execute(
                "INSERT INTO jobs (
                    id, identity, media_path, media_name, media_kind, media_sha256,
                    subtitle_path, subtitle_track, audio_track, source_lang, target_lang,
                    title, layout, romaji, align, study_notes, formats_json,
                    whisper_model, llm_provider, llm_model, status, stage, progress,
                    message, error, hint, show_bible_json, cues_json, outputs_json,
                    cues_count, batch_done, batch_total, revision, created_at, updated_at
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10, ?11,
                    ?12, ?13, ?14, ?15, ?16, ?17,
                    ?18, ?19, ?20, ?21, ?22, ?23,
                    ?24, ?25, ?26, ?27, NULL, ?28,
                    ?29, ?30, ?31, ?32, ?33, ?34
                )",
                params![
                    job.id,
                    job.identity,
                    job.media_path,
                    job.media_name,
                    job.media_kind,
                    job.media_sha256,
                    job.subtitle_path,
                    job.subtitle_track.map(|v| v as i64),
                    job.audio_track as i64,
                    job.source_lang,
                    job.target_lang,
                    job.title,
                    job.layout.as_str(),
                    job.romaji.as_str(),
                    i64::from(job.align),
                    i64::from(job.study_notes),
                    formats_json,
                    job.whisper_model,
                    job.llm_provider,
                    job.llm_model,
                    job.status.as_str(),
                    job.stage.as_str(),
                    job.progress,
                    job.message,
                    job.error,
                    job.hint,
                    show_bible_json,
                    outputs_json,
                    job.cues_count as i64,
                    job.batch_done as i64,
                    job.batch_total as i64,
                    job.revision as i64,
                    created_at,
                    updated_at,
                ],
            )?;
            Ok(job)
        })
        .await
    }

    /// Retrieves a single job by ID.
    pub async fn get_job(&self, id: &str) -> Result<Option<Job>> {
        let id = id.to_string();
        self.with_conn(move |conn| {
            conn.query_row(
                &format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1"),
                params![id],
                row_to_job,
            )
            .optional()
            .map_err(GlossubError::from)
        })
        .await
    }

    /// Retrieves an existing job matching the deduplication `identity`.
    pub async fn get_job_by_identity(&self, identity: &str) -> Result<Option<Job>> {
        let identity = identity.to_string();
        self.with_conn(move |conn| {
            conn.query_row(
                &format!("SELECT {JOB_COLUMNS} FROM jobs WHERE identity = ?1"),
                params![identity],
                row_to_job,
            )
            .optional()
            .map_err(GlossubError::from)
        })
        .await
    }

    /// Lists jobs newest-first with optional substring search on filename/title/languages.
    pub async fn list_jobs(&self, search: Option<String>, limit: usize) -> Result<Vec<Job>> {
        let limit = limit.clamp(1, 500) as i64;
        self.with_conn(move |conn| {
            let mut jobs = Vec::new();
            if let Some(q) = search.filter(|s| !s.trim().is_empty()) {
                let pattern = format!("%{}%", q.trim());
                let mut stmt = conn.prepare(&format!(
                    "SELECT {JOB_COLUMNS} FROM jobs
                     WHERE media_name LIKE ?1 OR title LIKE ?1 OR target_lang LIKE ?1 OR COALESCE(source_lang, '') LIKE ?1
                     ORDER BY updated_at DESC
                     LIMIT ?2"
                ))?;
                let rows = stmt.query_map(params![pattern, limit], row_to_job)?;
                for row in rows {
                    jobs.push(row?);
                }
            } else {
                let mut stmt = conn.prepare(&format!(
                    "SELECT {JOB_COLUMNS} FROM jobs ORDER BY updated_at DESC LIMIT ?1"
                ))?;
                let rows = stmt.query_map(params![limit], row_to_job)?;
                for row in rows {
                    jobs.push(row?);
                }
            }
            Ok(jobs)
        })
        .await
    }

    /// Updates job lifecycle status, pipeline stage, normalized progress, message, and batch counts.
    #[allow(clippy::too_many_arguments)]
    pub async fn update_job_progress(
        &self,
        id: &str,
        status: JobStatus,
        stage: JobStage,
        progress: f64,
        message: impl Into<String>,
        batch_done: usize,
        batch_total: usize,
    ) -> Result<()> {
        let id = id.to_string();
        let message = message.into();
        let progress = progress.clamp(0.0, 1.0);
        self.with_conn(move |conn| {
            let now = Utc::now().to_rfc3339();
            let updated = conn.execute(
                "UPDATE jobs
                 SET status = ?2,
                     stage = ?3,
                     progress = ?4,
                     message = ?5,
                     batch_done = ?6,
                     batch_total = ?7,
                     updated_at = ?8
                 WHERE id = ?1",
                params![
                    id,
                    status.as_str(),
                    stage.as_str(),
                    progress,
                    message,
                    batch_done as i64,
                    batch_total as i64,
                    now,
                ],
            )?;
            if updated == 0 {
                return Err(GlossubError::NotFound(format!("job '{id}' not found")));
            }
            Ok(())
        })
        .await
    }

    /// Updates the resolved source language (e.g. after Whisper auto-detection).
    pub async fn update_job_source_lang(&self, id: &str, source_lang: &str) -> Result<()> {
        let id = id.to_string();
        let source_lang = source_lang.to_string();
        self.with_conn(move |conn| {
            let now = Utc::now().to_rfc3339();
            conn.execute(
                "UPDATE jobs SET source_lang = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, source_lang, now],
            )?;
            Ok(())
        })
        .await
    }

    /// Persists the Pass 0 `ShowBible` onto a job.
    pub async fn save_job_bible(&self, id: &str, bible: &ShowBible) -> Result<()> {
        let id = id.to_string();
        let json = serde_json::to_string(bible)?;
        self.with_conn(move |conn| {
            let now = Utc::now().to_rfc3339();
            let updated = conn.execute(
                "UPDATE jobs SET show_bible_json = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, json, now],
            )?;
            if updated == 0 {
                return Err(GlossubError::NotFound(format!("job '{id}' not found")));
            }
            Ok(())
        })
        .await
    }

    /// Loads the stored `CueList` and current `revision` for a job.
    pub async fn get_job_cues(&self, id: &str) -> Result<Option<(CueList, u64)>> {
        let id = id.to_string();
        self.with_conn(move |conn| {
            let row: Option<(Option<String>, i64)> = conn
                .query_row(
                    "SELECT cues_json, revision FROM jobs WHERE id = ?1",
                    params![id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let Some((cues_json, rev)) = row else {
                return Ok(None);
            };
            let Some(raw) = cues_json else {
                return Ok(None);
            };
            let mut cues: CueList = serde_json::from_str(&raw)?;
            let revision = rev.max(0) as u64;
            cues.revision = revision;
            Ok(Some((cues, revision)))
        })
        .await
    }

    /// Atomically saves `CueList` with optional optimistic revision checking.
    /// Returns `SaveCuesOutcome::Conflict { current_revision }` when `expected_revision` does not match.
    pub async fn save_job_cues_checked(
        &self,
        job_id: &str,
        cues: &CueList,
        expected_revision: Option<u64>,
    ) -> Result<SaveCuesOutcome> {
        let job_id = job_id.to_string();
        let mut cues = cues.clone();
        self.with_conn(move |conn| {
            let tx = conn.transaction()?;
            let current_rev: Option<i64> = tx
                .query_row(
                    "SELECT revision FROM jobs WHERE id = ?1",
                    params![&job_id],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(current_rev) = current_rev else {
                return Err(GlossubError::NotFound(format!("job '{job_id}' not found")));
            };
            let current_rev = current_rev.max(0) as u64;

            if let Some(expected) = expected_revision
                && expected != current_rev
            {
                return Ok(SaveCuesOutcome::Conflict {
                    current_revision: current_rev,
                });
            }

            let next_rev = current_rev + 1;
            let now = Utc::now();
            cues.revision = next_rev;
            cues.updated_at = now;
            let cues_json = serde_json::to_string(&cues)?;

            tx.execute(
                "UPDATE jobs
                 SET cues_json = ?2,
                     cues_count = ?3,
                     revision = ?4,
                     updated_at = ?5
                 WHERE id = ?1",
                params![
                    &job_id,
                    cues_json,
                    cues.cues.len() as i64,
                    next_rev as i64,
                    now.to_rfc3339(),
                ],
            )?;
            tx.commit()?;
            Ok(SaveCuesOutcome::Updated { revision: next_rev })
        })
        .await
    }

    /// Saves `CueList` with optimistic revision check; returns new revision or a conflict error.
    pub async fn save_job_cues(
        &self,
        job_id: &str,
        cues: &CueList,
        expected_revision: Option<u64>,
    ) -> Result<u64> {
        match self
            .save_job_cues_checked(job_id, cues, expected_revision)
            .await?
        {
            SaveCuesOutcome::Updated { revision } => Ok(revision),
            SaveCuesOutcome::Conflict { current_revision } => {
                Err(GlossubError::BadRequest(format!(
                    "revision conflict: expected {:?}, current revision is {current_revision}",
                    expected_revision
                )))
            }
        }
    }

    /// Updates generated export output metadata on a job (e.g. after cue edits re-render).
    pub async fn update_job_outputs(&self, id: &str, outputs: &[JobOutput]) -> Result<()> {
        let id = id.to_string();
        let outputs_json = serde_json::to_string(outputs)?;
        self.with_conn(move |conn| {
            let now = Utc::now().to_rfc3339();
            let updated = conn.execute(
                "UPDATE jobs SET outputs_json = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, outputs_json, now],
            )?;
            if updated == 0 {
                return Err(GlossubError::NotFound(format!("job '{id}' not found")));
            }
            Ok(())
        })
        .await
    }

    /// Marks a job as completed, persisting final cues, output files, and clearing progress error.
    pub async fn complete_job(
        &self,
        id: &str,
        cues: &CueList,
        outputs: &[JobOutput],
    ) -> Result<()> {
        let id = id.to_string();
        let mut cues = cues.clone();
        let outputs_json = serde_json::to_string(outputs)?;
        self.with_conn(move |conn| {
            let now = Utc::now();
            cues.updated_at = now;
            let cues_json = serde_json::to_string(&cues)?;
            let show_bible_json = cues
                .show_bible
                .as_ref()
                .map(serde_json::to_string)
                .transpose()?;
            let updated = conn.execute(
                "UPDATE jobs
                 SET status = 'done',
                     stage = 'done',
                     progress = 1.0,
                     message = 'Completed',
                     error = NULL,
                     hint = NULL,
                     source_lang = COALESCE(?2, source_lang),
                     show_bible_json = COALESCE(?3, show_bible_json),
                     cues_json = ?4,
                     cues_count = ?5,
                     outputs_json = ?6,
                     updated_at = ?7
                 WHERE id = ?1",
                params![
                    id,
                    if cues.source_lang.is_empty() {
                        None
                    } else {
                        Some(cues.source_lang.as_str())
                    },
                    show_bible_json,
                    cues_json,
                    cues.cues.len() as i64,
                    outputs_json,
                    now.to_rfc3339(),
                ],
            )?;
            if updated == 0 {
                return Err(GlossubError::NotFound(format!("job '{id}' not found")));
            }
            Ok(())
        })
        .await
    }

    /// Marks a job as failed with human-readable error message and optional actionable hint.
    pub async fn fail_job(
        &self,
        id: &str,
        error: impl Into<String>,
        hint: Option<String>,
    ) -> Result<()> {
        let id = id.to_string();
        let error = error.into();
        self.with_conn(move |conn| {
            let now = Utc::now().to_rfc3339();
            conn.execute(
                "UPDATE jobs
                 SET status = 'error',
                     stage = 'error',
                     error = ?2,
                     hint = ?3,
                     message = ?2,
                     updated_at = ?4
                 WHERE id = ?1",
                params![id, error, hint, now],
            )?;
            Ok(())
        })
        .await
    }

    /// Marks a job as cancelled. Returns `true` if the job existed.
    pub async fn cancel_job(&self, id: &str) -> Result<bool> {
        let id = id.to_string();
        self.with_conn(move |conn| {
            let now = Utc::now().to_rfc3339();
            let count = conn.execute(
                "UPDATE jobs
                 SET status = 'cancelled',
                     stage = 'cancelled',
                     message = 'Cancelled by user',
                     updated_at = ?2
                 WHERE id = ?1",
                params![id, now],
            )?;
            Ok(count > 0)
        })
        .await
    }

    /// Deletes a job record (cascading checkpoints and gloss_cache; vocab entries keep `job_id = NULL`).
    pub async fn delete_job(&self, id: &str) -> Result<bool> {
        let id = id.to_string();
        self.with_conn(move |conn| {
            let count = conn.execute("DELETE FROM jobs WHERE id = ?1", params![id])?;
            Ok(count > 0)
        })
        .await
    }

    // -----------------------------------------------------------------------
    // Incremental Stage & Batch Checkpoints
    // -----------------------------------------------------------------------

    /// Upserts a JSON checkpoint for `(job_id, stage)` so interrupted jobs resume without re-paying LLM tokens.
    pub async fn save_checkpoint(
        &self,
        job_id: &str,
        stage: &str,
        payload_json: &str,
    ) -> Result<()> {
        let job_id = job_id.to_string();
        let stage = stage.to_string();
        let payload_json = payload_json.to_string();
        self.with_conn(move |conn| {
            let now = Utc::now().to_rfc3339();
            conn.execute(
                "INSERT INTO job_checkpoints (job_id, stage, payload_json, updated_at)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(job_id, stage) DO UPDATE SET
                     payload_json = excluded.payload_json,
                     updated_at = excluded.updated_at",
                params![job_id, stage, payload_json, now],
            )?;
            Ok(())
        })
        .await
    }

    /// Loads a previously saved checkpoint JSON payload for `(job_id, stage)`.
    pub async fn load_checkpoint(&self, job_id: &str, stage: &str) -> Result<Option<String>> {
        let job_id = job_id.to_string();
        let stage = stage.to_string();
        self.with_conn(move |conn| {
            conn.query_row(
                "SELECT payload_json FROM job_checkpoints WHERE job_id = ?1 AND stage = ?2",
                params![job_id, stage],
                |r| r.get(0),
            )
            .optional()
            .map_err(GlossubError::from)
        })
        .await
    }

    /// Clears all checkpoints for a job (e.g. when `force = true` restarts from scratch).
    pub async fn delete_checkpoints(&self, job_id: &str) -> Result<()> {
        let job_id = job_id.to_string();
        self.with_conn(move |conn| {
            conn.execute(
                "DELETE FROM job_checkpoints WHERE job_id = ?1",
                params![job_id],
            )?;
            Ok(())
        })
        .await
    }

    // -----------------------------------------------------------------------
    // Contextual Gloss Cache
    // -----------------------------------------------------------------------

    /// Looks up a cached contextual word/phrase gloss by deterministic `cache_key`.
    pub async fn get_gloss_cache(&self, cache_key: &str) -> Result<Option<GlossExplanation>> {
        let cache_key = cache_key.to_string();
        self.with_conn(move |conn| {
            let raw: Option<String> = conn
                .query_row(
                    "SELECT response_json FROM gloss_cache WHERE cache_key = ?1",
                    params![cache_key],
                    |r| r.get(0),
                )
                .optional()?;
            raw.map(|s| serde_json::from_str(&s).map_err(GlossubError::from))
                .transpose()
        })
        .await
    }

    /// Stores a contextual gloss in `gloss_cache` for instant subsequent lookups.
    #[allow(clippy::too_many_arguments)]
    pub async fn put_gloss_cache(
        &self,
        cache_key: &str,
        job_id: Option<&str>,
        cue_id: Option<usize>,
        source_lang: &str,
        target_lang: &str,
        term: &str,
        cue_hash: &str,
        gloss: &GlossExplanation,
    ) -> Result<()> {
        let cache_key = cache_key.to_string();
        let job_id = job_id.map(str::to_string);
        let source_lang = source_lang.to_string();
        let target_lang = target_lang.to_string();
        let term = term.to_string();
        let cue_hash = cue_hash.to_string();
        let response_json = serde_json::to_string(gloss)?;
        self.with_conn(move |conn| {
            let now = Utc::now().to_rfc3339();
            conn.execute(
                "INSERT INTO gloss_cache (
                    cache_key, job_id, cue_id, source_lang, target_lang,
                    term, cue_hash, response_json, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                ON CONFLICT(cache_key) DO UPDATE SET
                    response_json = excluded.response_json,
                    created_at = excluded.created_at",
                params![
                    cache_key,
                    job_id,
                    cue_id.map(|v| v as i64),
                    source_lang,
                    target_lang,
                    term,
                    cue_hash,
                    response_json,
                    now,
                ],
            )?;
            Ok(())
        })
        .await
    }

    // -----------------------------------------------------------------------
    // Saved Vocabulary Deck + FTS5 Search
    // -----------------------------------------------------------------------

    /// Saves (or updates on conflict) a vocabulary flashcard entry.
    pub async fn create_vocab(&self, req: &CreateVocabRequest) -> Result<VocabEntry> {
        let req = req.clone();
        self.with_conn(move |conn| {
            let now = Utc::now();
            let now_str = now.to_rfc3339();
            conn.execute(
                "INSERT INTO vocab (
                    job_id, cue_id, source_lang, target_lang, surface, lemma,
                    reading, pos, contextual_meaning, literal_meaning, register,
                    grammar_note, context_src, context_tgt, source_title,
                    timestamp_sec, created_at
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10, ?11,
                    ?12, ?13, ?14, ?15,
                    ?16, ?17
                )
                ON CONFLICT(source_lang, target_lang, lemma, context_src) DO UPDATE SET
                    surface = excluded.surface,
                    reading = excluded.reading,
                    pos = excluded.pos,
                    contextual_meaning = excluded.contextual_meaning,
                    literal_meaning = excluded.literal_meaning,
                    register = excluded.register,
                    grammar_note = excluded.grammar_note,
                    context_tgt = excluded.context_tgt,
                    source_title = excluded.source_title,
                    timestamp_sec = excluded.timestamp_sec",
                params![
                    req.job_id,
                    req.cue_id.map(|v| v as i64),
                    req.source_lang,
                    req.target_lang,
                    req.gloss.surface,
                    req.gloss.lemma,
                    req.gloss.reading,
                    req.gloss.pos,
                    req.gloss.contextual_meaning,
                    req.gloss.literal_meaning,
                    req.gloss.register,
                    req.gloss.grammar_note,
                    req.context_src,
                    req.context_tgt,
                    req.source_title,
                    req.timestamp_sec,
                    now_str,
                ],
            )?;

            let entry = conn.query_row(
                &format!(
                    "SELECT {VOCAB_COLUMNS} FROM vocab
                     WHERE source_lang = ?1 AND target_lang = ?2 AND lemma = ?3 AND context_src = ?4"
                ),
                params![
                    req.source_lang,
                    req.target_lang,
                    req.gloss.lemma,
                    req.context_src
                ],
                row_to_vocab,
            )?;
            Ok(entry)
        })
        .await
    }

    /// Lists saved vocabulary entries using FTS5 full-text search when `search` is non-empty.
    pub async fn list_vocab(
        &self,
        search: Option<String>,
        lang: Option<String>,
        limit: usize,
    ) -> Result<Vec<VocabEntry>> {
        let limit = limit.clamp(1, 1000) as i64;
        self.with_conn(move |conn| {
            let lang = lang.filter(|s| !s.trim().is_empty());
            let query_str = search.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());

            let mut entries = Vec::new();
            if let Some(q) = query_str {
                if let Some(fts_query) = build_fts_query(&q) {
                    let sql = if lang.is_some() {
                        format!(
                            "SELECT {VOCAB_COLUMNS_V}
                             FROM vocab v
                             JOIN vocab_fts ON vocab_fts.rowid = v.id
                             WHERE vocab_fts MATCH ?1 AND v.source_lang = ?2
                             ORDER BY bm25(vocab_fts), v.created_at DESC
                             LIMIT ?3"
                        )
                    } else {
                        format!(
                            "SELECT {VOCAB_COLUMNS_V}
                             FROM vocab v
                             JOIN vocab_fts ON vocab_fts.rowid = v.id
                             WHERE vocab_fts MATCH ?1
                             ORDER BY bm25(vocab_fts), v.created_at DESC
                             LIMIT ?2"
                        )
                    };
                    let mut stmt = conn.prepare(&sql)?;
                    if let Some(ref l) = lang {
                        let rows = stmt.query_map(params![fts_query, l, limit], row_to_vocab)?;
                        for row in rows {
                            entries.push(row?);
                        }
                    } else {
                        let rows = stmt.query_map(params![fts_query, limit], row_to_vocab)?;
                        for row in rows {
                            entries.push(row?);
                        }
                    }
                }
                // CJK substring fallback (default FTS5 unicode61 tokenizes runs without spaces).
                if entries.is_empty() {
                    let pattern = format!("%{q}%");
                    let sql = if lang.is_some() {
                        format!(
                            "SELECT {VOCAB_COLUMNS} FROM vocab
                             WHERE source_lang = ?2 AND (
                                 surface LIKE ?1 OR lemma LIKE ?1 OR reading LIKE ?1
                                 OR contextual_meaning LIKE ?1 OR context_src LIKE ?1 OR context_tgt LIKE ?1
                             )
                             ORDER BY created_at DESC LIMIT ?3"
                        )
                    } else {
                        format!(
                            "SELECT {VOCAB_COLUMNS} FROM vocab
                             WHERE surface LIKE ?1 OR lemma LIKE ?1 OR reading LIKE ?1
                                OR contextual_meaning LIKE ?1 OR context_src LIKE ?1 OR context_tgt LIKE ?1
                             ORDER BY created_at DESC LIMIT ?2"
                        )
                    };
                    let mut stmt = conn.prepare(&sql)?;
                    if let Some(ref l) = lang {
                        let rows = stmt.query_map(params![pattern, l, limit], row_to_vocab)?;
                        for row in rows {
                            entries.push(row?);
                        }
                    } else {
                        let rows = stmt.query_map(params![pattern, limit], row_to_vocab)?;
                        for row in rows {
                            entries.push(row?);
                        }
                    }
                }
            } else if let Some(ref l) = lang {
                let mut stmt = conn.prepare(&format!(
                    "SELECT {VOCAB_COLUMNS} FROM vocab WHERE source_lang = ?1 ORDER BY created_at DESC LIMIT ?2"
                ))?;
                let rows = stmt.query_map(params![l, limit], row_to_vocab)?;
                for row in rows {
                    entries.push(row?);
                }
            } else {
                let mut stmt = conn.prepare(&format!(
                    "SELECT {VOCAB_COLUMNS} FROM vocab ORDER BY created_at DESC LIMIT ?1"
                ))?;
                let rows = stmt.query_map(params![limit], row_to_vocab)?;
                for row in rows {
                    entries.push(row?);
                }
            }
            Ok(entries)
        })
        .await
    }

    /// Removes a vocabulary card by integer ID.
    pub async fn delete_vocab(&self, id: i64) -> Result<bool> {
        self.with_conn(move |conn| {
            let count = conn.execute("DELETE FROM vocab WHERE id = ?1", params![id])?;
            Ok(count > 0)
        })
        .await
    }

    /// Exports all saved vocabulary cards (optionally filtered by source language) newest-first.
    pub async fn export_vocab_all(&self, lang: Option<String>) -> Result<Vec<VocabEntry>> {
        self.with_conn(move |conn| {
            let lang = lang.filter(|s| !s.trim().is_empty());
            let mut entries = Vec::new();
            if let Some(l) = lang {
                let mut stmt = conn.prepare(&format!(
                    "SELECT {VOCAB_COLUMNS} FROM vocab WHERE source_lang = ?1 ORDER BY created_at DESC"
                ))?;
                let rows = stmt.query_map(params![l], row_to_vocab)?;
                for row in rows {
                    entries.push(row?);
                }
            } else {
                let mut stmt = conn.prepare(&format!(
                    "SELECT {VOCAB_COLUMNS} FROM vocab ORDER BY created_at DESC"
                ))?;
                let rows = stmt.query_map([], row_to_vocab)?;
                for row in rows {
                    entries.push(row?);
                }
            }
            Ok(entries)
        })
        .await
    }
}

// ---------------------------------------------------------------------------
// Row Mappers & Helpers
// ---------------------------------------------------------------------------

const JOB_COLUMNS: &str = "\
    id, identity, media_path, media_name, media_kind, media_sha256, \
    subtitle_path, subtitle_track, audio_track, source_lang, target_lang, \
    title, layout, romaji, align, study_notes, formats_json, \
    whisper_model, llm_provider, llm_model, status, stage, progress, \
    message, error, hint, show_bible_json, outputs_json, \
    cues_count, batch_done, batch_total, revision, created_at, updated_at";

const VOCAB_COLUMNS: &str = "\
    id, job_id, cue_id, source_lang, target_lang, surface, lemma, \
    reading, pos, contextual_meaning, literal_meaning, register, \
    grammar_note, context_src, context_tgt, source_title, timestamp_sec, created_at";

const VOCAB_COLUMNS_V: &str = "\
    v.id, v.job_id, v.cue_id, v.source_lang, v.target_lang, v.surface, v.lemma, \
    v.reading, v.pos, v.contextual_meaning, v.literal_meaning, v.register, \
    v.grammar_note, v.context_src, v.context_tgt, v.source_title, v.timestamp_sec, v.created_at";

fn row_to_job(row: &rusqlite::Row<'_>) -> rusqlite::Result<Job> {
    let layout_str: String = row.get(12)?;
    let romaji_str: String = row.get(13)?;
    let formats_json: String = row.get(16)?;
    let status_str: String = row.get(20)?;
    let stage_str: String = row.get(21)?;
    let show_bible_json: Option<String> = row.get(26)?;
    let outputs_json: String = row.get(27)?;
    let created_str: String = row.get(32)?;
    let updated_str: String = row.get(33)?;

    let formats: Vec<String> = serde_json::from_str(&formats_json).unwrap_or_default();
    let show_bible: Option<ShowBible> = show_bible_json
        .as_deref()
        .and_then(|s| serde_json::from_str(s).ok());
    let outputs: Vec<JobOutput> = serde_json::from_str(&outputs_json).unwrap_or_default();

    Ok(Job {
        id: row.get(0)?,
        identity: row.get(1)?,
        media_path: row.get(2)?,
        media_name: row.get(3)?,
        media_kind: row.get(4)?,
        media_sha256: row.get(5)?,
        subtitle_path: row.get(6)?,
        subtitle_track: row.get::<_, Option<i64>>(7)?.map(|v| v.max(0) as usize),
        audio_track: row.get::<_, i64>(8)?.max(0) as usize,
        source_lang: row.get(9)?,
        target_lang: row.get(10)?,
        title: row.get(11)?,
        layout: parse_layout(&layout_str),
        romaji: parse_romaji(&romaji_str),
        align: row.get::<_, i64>(14)? != 0,
        study_notes: row.get::<_, i64>(15)? != 0,
        formats,
        whisper_model: row.get(17)?,
        llm_provider: row.get(18)?,
        llm_model: row.get(19)?,
        status: parse_job_status(&status_str),
        stage: parse_job_stage(&stage_str),
        progress: row.get(22)?,
        message: row.get(23)?,
        error: row.get(24)?,
        hint: row.get(25)?,
        show_bible,
        outputs,
        cues_count: row.get::<_, i64>(28)?.max(0) as usize,
        batch_done: row.get::<_, i64>(29)?.max(0) as usize,
        batch_total: row.get::<_, i64>(30)?.max(0) as usize,
        revision: row.get::<_, i64>(31)?.max(0) as u64,
        created_at: parse_dt(&created_str),
        updated_at: parse_dt(&updated_str),
    })
}

fn row_to_vocab(row: &rusqlite::Row<'_>) -> rusqlite::Result<VocabEntry> {
    let created_str: String = row.get(17)?;
    Ok(VocabEntry {
        id: row.get(0)?,
        job_id: row.get(1)?,
        cue_id: row.get::<_, Option<i64>>(2)?.map(|v| v.max(0) as usize),
        source_lang: row.get(3)?,
        target_lang: row.get(4)?,
        surface: row.get(5)?,
        lemma: row.get(6)?,
        reading: row.get(7)?,
        pos: row.get(8)?,
        contextual_meaning: row.get(9)?,
        literal_meaning: row.get(10)?,
        register: row.get(11)?,
        grammar_note: row.get(12)?,
        context_src: row.get(13)?,
        context_tgt: row.get(14)?,
        source_title: row.get(15)?,
        timestamp_sec: row.get(16)?,
        created_at: parse_dt(&created_str),
    })
}

fn parse_dt(s: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(s)
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now())
}

fn parse_layout(s: &str) -> RenderLayout {
    match s {
        "aligned" => RenderLayout::Aligned,
        _ => RenderLayout::Stacked,
    }
}

fn parse_romaji(s: &str) -> RomajiMode {
    match s {
        "extra" => RomajiMode::Extra,
        "off" => RomajiMode::Off,
        _ => RomajiMode::Replace,
    }
}

fn parse_job_status(s: &str) -> JobStatus {
    match s {
        "pending" => JobStatus::Pending,
        "running" => JobStatus::Running,
        "done" => JobStatus::Done,
        "error" => JobStatus::Error,
        "cancelled" => JobStatus::Cancelled,
        "interrupted" => JobStatus::Interrupted,
        _ => JobStatus::Error,
    }
}

fn parse_job_stage(s: &str) -> JobStage {
    match s {
        "queued" => JobStage::Queued,
        "extract" => JobStage::Extract,
        "transcribe" => JobStage::Transcribe,
        "bible" => JobStage::Bible,
        "translate" => JobStage::Translate,
        "align" => JobStage::Align,
        "render" => JobStage::Render,
        "done" => JobStage::Done,
        "cancelled" => JobStage::Cancelled,
        _ => JobStage::Error,
    }
}

/// Converts arbitrary user search text into a safe FTS5 prefix MATCH expression.
fn build_fts_query(raw: &str) -> Option<String> {
    let tokens: Vec<String> = raw
        .split_whitespace()
        .filter_map(|part| {
            let cleaned: String = part
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
                .collect();
            if cleaned.is_empty() {
                None
            } else {
                Some(format!("\"{}\"*", cleaned.replace('"', "")))
            }
        })
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" AND "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{BibleCharacter, Cue};

    fn sample_job(id: &str, identity: &str, status: JobStatus) -> Job {
        let now = Utc::now();
        Job {
            id: id.to_string(),
            identity: identity.to_string(),
            media_path: "/tmp/demo.mp4".to_string(),
            media_name: "demo.mp4".to_string(),
            media_kind: "video".to_string(),
            media_sha256: "abc123".to_string(),
            subtitle_path: None,
            subtitle_track: None,
            audio_track: 0,
            source_lang: Some("ja".to_string()),
            target_lang: "es".to_string(),
            title: "Sample Demo".to_string(),
            layout: RenderLayout::Aligned,
            romaji: RomajiMode::Replace,
            align: true,
            study_notes: true,
            formats: vec!["ass".to_string(), "srt".to_string()],
            whisper_model: "large-v3-turbo-q5_0".to_string(),
            llm_provider: "codex".to_string(),
            llm_model: "gpt-5.4-mini".to_string(),
            status,
            stage: JobStage::Queued,
            progress: 0.0,
            message: String::new(),
            error: None,
            hint: None,
            show_bible: None,
            outputs: vec![],
            cues_count: 0,
            batch_done: 0,
            batch_total: 0,
            revision: 0,
            created_at: now,
            updated_at: now,
        }
    }

    fn sample_cues() -> CueList {
        CueList::new(
            "ja",
            "es",
            vec![Cue {
                id: 0,
                start: 0.5,
                end: 2.5,
                text: "こんにちは".to_string(),
                translation: "Hola".to_string(),
                reading: Some("konnichiwa".to_string()),
                reading_spans: vec![],
                words: vec![],
                lexical_tokens: vec!["こんにちは".to_string()],
                groups: vec![],
                alignment_coverage: None,
                note: None,
                speaker: None,
                sentence_id: Some(0),
                flags: vec![],
            }],
        )
    }

    #[tokio::test]
    async fn job_lifecycle_checkpoints_and_recovery() {
        let db = Database::open_in_memory().expect("open in-memory db");
        let job = sample_job("fic000000007", "ident-1", JobStatus::Running);
        db.create_job(&job).await.expect("create job");

        // Recover interrupted jobs
        let recovered = db.recover_interrupted_jobs().await.expect("recover");
        assert_eq!(recovered, 1);
        let fetched = db.get_job(&job.id).await.expect("get").expect("exists");
        assert_eq!(fetched.status, JobStatus::Interrupted);

        // Update progress & Show Bible
        db.update_job_progress(
            &job.id,
            JobStatus::Running,
            JobStage::Translate,
            0.55,
            "Batch 2/4",
            2,
            4,
        )
        .await
        .expect("update progress");

        let bible = ShowBible {
            tone: "Friendly documentary".to_string(),
            characters: vec![BibleCharacter {
                speaker_id: Some(0),
                name_src: "サム".to_string(),
                name_tgt: "Sam".to_string(),
                register: "polite".to_string(),
            }],
            glossary: vec![],
            style_notes: "Keep natural Spanish".to_string(),
        };
        db.save_job_bible(&job.id, &bible)
            .await
            .expect("save bible");

        // Checkpoints upsert & load
        db.save_checkpoint(&job.id, "translate:batch:0", r#"{"done":true}"#)
            .await
            .expect("save cp");
        db.save_checkpoint(&job.id, "translate:batch:0", r#"{"done":true,"v":2}"#)
            .await
            .expect("update cp");
        let cp = db
            .load_checkpoint(&job.id, "translate:batch:0")
            .await
            .expect("load cp");
        assert_eq!(cp.as_deref(), Some(r#"{"done":true,"v":2}"#));

        // Complete job
        let cues = sample_cues();
        let outputs = vec![JobOutput {
            fmt: "ass".to_string(),
            path: "/tmp/demo.ass".to_string(),
            bytes: 1234,
        }];
        db.complete_job(&job.id, &cues, &outputs)
            .await
            .expect("complete");

        let done = db.get_job(&job.id).await.expect("get").expect("exists");
        assert_eq!(done.status, JobStatus::Done);
        assert_eq!(done.cues_count, 1);
        assert_eq!(
            done.show_bible.as_ref().unwrap().tone,
            "Friendly documentary"
        );
        assert_eq!(done.outputs.len(), 1);

        // Search list_jobs
        let found = db
            .list_jobs(Some("Sample".to_string()), 10)
            .await
            .expect("list");
        assert_eq!(found.len(), 1);
    }

    #[tokio::test]
    async fn optimistic_locking_detects_revision_conflict() {
        let db = Database::open_in_memory().expect("db");
        let job = sample_job("fic000000008", "ident-2", JobStatus::Done);
        db.create_job(&job).await.expect("create");

        let cues = sample_cues();
        let rev1 = db
            .save_job_cues(&job.id, &cues, Some(0))
            .await
            .expect("save rev 1");
        assert_eq!(rev1, 1);

        // Stale revision 0 must report conflict
        let outcome = db
            .save_job_cues_checked(&job.id, &cues, Some(0))
            .await
            .expect("checked");
        assert_eq!(
            outcome,
            SaveCuesOutcome::Conflict {
                current_revision: 1
            }
        );

        let err = db.save_job_cues(&job.id, &cues, Some(0)).await.unwrap_err();
        assert!(err.to_string().contains("conflict"));

        // Matching revision 1 succeeds and bumps to 2
        let rev2 = db
            .save_job_cues(&job.id, &cues, Some(1))
            .await
            .expect("save rev 2");
        assert_eq!(rev2, 2);

        let (loaded, rev) = db.get_job_cues(&job.id).await.expect("get cues").unwrap();
        assert_eq!(rev, 2);
        assert_eq!(loaded.cues.len(), 1);
    }

    #[tokio::test]
    async fn gloss_cache_and_vocab_fts5_search() {
        let db = Database::open_in_memory().expect("db");
        let job = sample_job("fic000000009", "ident-3", JobStatus::Done);
        db.create_job(&job).await.expect("create");

        let gloss = GlossExplanation {
            surface: "知っていますか".to_string(),
            lemma: "知る".to_string(),
            reading: "shitte imasu ka".to_string(),
            pos: "verb".to_string(),
            contextual_meaning: "do you know?".to_string(),
            literal_meaning: "are you in a state of knowing?".to_string(),
            register: "polite".to_string(),
            grammar_note: "て-form + います expresses resultant state for 知る".to_string(),
            example_src: "その話を知っていますか。".to_string(),
            example_tgt: "Do you know that story?".to_string(),
        };

        db.put_gloss_cache(
            "k1",
            Some(&job.id),
            Some(0),
            "ja",
            "en",
            "知っていますか",
            "h1",
            &gloss,
        )
        .await
        .expect("put gloss");
        let hit = db
            .get_gloss_cache("k1")
            .await
            .expect("get gloss")
            .expect("hit");
        assert_eq!(hit.lemma, "知る");

        let entry = db
            .create_vocab(&CreateVocabRequest {
                job_id: Some(job.id.clone()),
                cue_id: Some(0),
                source_lang: "ja".to_string(),
                target_lang: "en".to_string(),
                gloss,
                context_src: "意味知っていますか".to_string(),
                context_tgt: "Do you know the meaning?".to_string(),
                source_title: "Sample".to_string(),
                timestamp_sec: Some(1.2),
            })
            .await
            .expect("create vocab");
        assert!(entry.id > 0);

        // FTS5 prefix search on English gloss/grammar note
        let fts_hits = db
            .list_vocab(Some("resultant".to_string()), Some("ja".to_string()), 20)
            .await
            .expect("fts search");
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].lemma, "知る");

        // CJK substring fallback search
        let ja_hits = db
            .list_vocab(Some("意味".to_string()), None, 20)
            .await
            .expect("ja search");
        assert_eq!(ja_hits.len(), 1);

        // Export & delete
        let exported = db.export_vocab_all(None).await.expect("export");
        assert_eq!(exported.len(), 1);
        assert!(db.delete_vocab(entry.id).await.expect("delete vocab"));
        assert!(db.export_vocab_all(None).await.expect("empty").is_empty());
    }

    #[tokio::test]
    async fn wal_mode_on_disk_and_cascade_semantics() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("glossub.sqlite");
        let db = Database::open(&db_path).expect("open on disk");

        let mode: String = db
            .with_conn(|conn| {
                conn.query_row("PRAGMA journal_mode;", [], |r| r.get(0))
                    .map_err(GlossubError::from)
            })
            .await
            .expect("pragma");
        assert_eq!(mode.to_ascii_lowercase(), "wal");

        let job = sample_job("fic000000010", "ident-4", JobStatus::Running);
        db.create_job(&job).await.expect("create");
        db.save_checkpoint(&job.id, "asr", "{}").await.expect("cp");
        db.create_vocab(&CreateVocabRequest {
            job_id: Some(job.id.clone()),
            cue_id: Some(0),
            source_lang: "ja".to_string(),
            target_lang: "en".to_string(),
            gloss: GlossExplanation {
                surface: "東京".to_string(),
                lemma: "東京".to_string(),
                reading: "toukyou".to_string(),
                pos: "noun".to_string(),
                contextual_meaning: "Tokyo".to_string(),
                literal_meaning: "eastern capital".to_string(),
                register: "neutral".to_string(),
                grammar_note: String::new(),
                example_src: String::new(),
                example_tgt: String::new(),
            },
            context_src: "東京へ行く".to_string(),
            context_tgt: "Go to Tokyo".to_string(),
            source_title: "Demo".to_string(),
            timestamp_sec: Some(1.0),
        })
        .await
        .expect("vocab");

        db.fail_job(&job.id, "boom", Some("retry later".to_string()))
            .await
            .expect("fail");
        assert_eq!(
            db.get_job(&job.id).await.unwrap().unwrap().status,
            JobStatus::Error
        );

        assert!(db.cancel_job(&job.id).await.expect("cancel"));
        assert_eq!(
            db.get_job(&job.id).await.unwrap().unwrap().status,
            JobStatus::Cancelled
        );

        // Deleting job cascades checkpoints but preserves user's saved vocab with job_id = NULL
        assert!(db.delete_job(&job.id).await.expect("delete"));
        assert!(db.load_checkpoint(&job.id, "asr").await.unwrap().is_none());
        let vocab = db.export_vocab_all(None).await.expect("vocab preserved");
        assert_eq!(vocab.len(), 1);
        assert_eq!(vocab[0].job_id, None);
    }
}
