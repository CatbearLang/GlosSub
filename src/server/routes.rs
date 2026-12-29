//! Complete Axum HTTP + SSE router, RFC 9110 Range media streaming, same-origin guard,
//! streaming uploads, embedded SPA delivery, and integration tests.

use crate::{
    WebAssets, compiled_gpu_backend,
    config::{AppConfig, ServerConfig, TranslationConfig, WhisperConfig},
    db::SaveCuesOutcome,
    detect_hardware, doctor,
    error::GlossubError,
    media,
    models::{
        ALIGNMENT_PALETTE_HEX, AlignmentGroup, CreateJobRequest, CreateVocabRequest, Cue, CueList,
        CueNote, ExportFormat, GlossExplanation, GlossResponse, Job, JobEvent, JobStatus,
        ModelDownloadEvent, ProviderConfig, ReadingSpan, RenderLayout, RomajiMode,
        SPEAKER_PALETTES, SUPPORTED_LANGUAGES, ShowBible, SubtitlesProbeResponse, TestLlmRequest,
        TestLlmResponse, UpdateCuesRequest, UploadResponse, WhisperModelSpec, WordTiming,
    },
    pipeline::{gloss::GlossParams, segment::prepare_lexical_tokens},
    providers::{self, StructuredRequest},
    render::{self, RenderOptions, RenderStyle},
    romanize::populate_readings,
    server::jobs::{AppState, file_stem_sanitized, parse_export_format, render_job_exports},
};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, FromRequest, Multipart, Path as AxumPath, Query, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post},
};
use chrono::Utc;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    convert::Infallible,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use tokio::io::AsyncWriteExt;
use tokio_stream::wrappers::BroadcastStream;
use tower::ServiceExt;
use tower_http::{services::ServeFile, trace::TraceLayer};
use uuid::Uuid;

const MAX_UPLOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB

const CSP_HEADER_VALUE: &str = "default-src 'self'; \
    img-src 'self' data: blob:; \
    media-src 'self' blob:; \
    style-src 'self' 'unsafe-inline'; \
    script-src 'self'; \
    connect-src 'self'; \
    worker-src 'self' blob:; \
    font-src 'self'; \
    object-src 'none'; \
    base-uri 'self'; \
    frame-ancestors 'none'";

// ---------------------------------------------------------------------------
// Flat Spec §4.1 Error Envelope (matches web/modules/api.mjs)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
    hint: Option<String>,
    extra: Option<Value>,
}

impl ApiError {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            hint: None,
            extra: None,
        }
    }

    fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    fn with_extra(mut self, extra: Value) -> Self {
        self.extra = Some(extra);
        self
    }

    fn bad_request(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "bad_request", msg)
    }

    fn forbidden(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, "forbidden", msg)
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", msg)
    }

    fn conflict(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, "conflict", msg)
    }

    fn unprocessable(msg: impl Into<String>) -> Self {
        Self::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "unprocessable_entity",
            msg,
        )
    }
}

impl From<GlossubError> for ApiError {
    fn from(err: GlossubError) -> Self {
        let mut status = err.status_code();
        let code = err.code();
        let (message, hint) = crate::server::jobs::classify_job_error(&err);
        if matches!(err, GlossubError::BadRequest(ref m) if m.contains("access denied")) {
            status = StatusCode::FORBIDDEN;
        }
        Self {
            status,
            code,
            message,
            hint,
            extra: None,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut obj = serde_json::Map::new();
        obj.insert("error".to_string(), Value::String(self.message));
        obj.insert("code".to_string(), Value::String(self.code.to_string()));
        if let Some(hint) = self.hint {
            obj.insert("hint".to_string(), Value::String(hint));
        }
        if let Some(Value::Object(extra_map)) = self.extra {
            for (k, v) in extra_map {
                obj.insert(k, v);
            }
        }
        (self.status, Json(Value::Object(obj))).into_response()
    }
}

type ApiResult<T> = std::result::Result<T, ApiError>;

// ---------------------------------------------------------------------------
// Router Builder & Same-Origin Guard Middleware
// ---------------------------------------------------------------------------

/// Builds the complete Axum router for the local GlosSub web app & REST/SSE API.
pub fn build_router(state: AppState) -> Router {
    // Streaming upload routes have DefaultBodyLimit disabled (capped manually at 4 GiB).
    let upload_routes = Router::new()
        .route("/api/uploads", post(handle_upload))
        .route("/api/upload", post(handle_upload))
        .layer(DefaultBodyLimit::disable());

    Router::new()
        .route("/api/health", get(handle_health))
        .route("/api/doctor", get(handle_doctor))
        .route("/api/config", get(handle_get_config).put(handle_put_config))
        .route("/api/config/test-llm", post(handle_test_llm))
        .route("/api/providers/test", post(handle_test_llm))
        .route("/api/llm/test", post(handle_test_llm))
        .route("/api/models", get(handle_list_models))
        .route(
            "/api/models/{id}/download",
            post(handle_start_model_download),
        )
        .route(
            "/api/models/{id}/download/events",
            get(handle_model_download_events),
        )
        .route("/api/models/{id}", delete(handle_delete_model))
        .route("/api/browse", get(handle_browse))
        .route("/api/media", get(handle_media))
        .route("/api/tracks", get(handle_tracks))
        .route("/api/subtitles", get(handle_subtitles))
        .route("/api/jobs", get(handle_list_jobs).post(handle_create_job))
        .route(
            "/api/jobs/{id}",
            get(handle_get_job).delete(handle_delete_job),
        )
        .route("/api/jobs/{id}/events", get(handle_job_events))
        .route("/api/jobs/{id}/cancel", post(handle_cancel_job))
        .route("/api/jobs/{id}/retry", post(handle_retry_job))
        .route(
            "/api/jobs/{id}/cues",
            get(handle_get_cues).put(handle_put_cues),
        )
        .route("/api/jobs/{id}/export/{format}", get(handle_export_job))
        .route("/api/jobs/{id}/preview", post(handle_audio_preview))
        .route("/api/jobs/{id}/burn-in", post(handle_burn_in))
        .route("/api/jobs/{id}/burn", post(handle_burn_in))
        .route("/api/jobs/{id}/gloss", post(handle_gloss))
        .route(
            "/api/vocab",
            get(handle_list_vocab).post(handle_create_vocab),
        )
        .route("/api/vocab/export.tsv", get(handle_export_vocab_tsv))
        .route("/api/vocab/{id}", delete(handle_delete_vocab))
        .merge(upload_routes)
        .fallback(serve_spa)
        .layer(middleware::from_fn(same_origin_guard))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// Rejects cross-origin mutating requests (`POST`/`PUT`/`DELETE`/`PATCH`) when `Origin` or `Referer`
/// points to a different origin (Spec §4.1). Missing headers (CLI / curl / tests) are allowed.
async fn same_origin_guard(req: Request, next: Next) -> Response {
    let method = req.method().clone();
    if matches!(
        method,
        Method::POST | Method::PUT | Method::DELETE | Method::PATCH
    ) {
        let headers = req.headers();
        let host_hdr = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(str::to_ascii_lowercase);

        let origin_val = headers
            .get(header::ORIGIN)
            .or_else(|| headers.get(header::REFERER))
            .and_then(|v| v.to_str().ok());

        if let Some(raw_origin) = origin_val
            && !is_allowed_origin(raw_origin, host_hdr.as_deref())
        {
            return ApiError::forbidden("cross-origin mutating request blocked")
                .with_hint("Use the local GlosSub interface directly on localhost.")
                .into_response();
        }
    }
    next.run(req).await
}

fn is_allowed_origin(origin_or_referer: &str, host_header: Option<&str>) -> bool {
    let Ok(uri) = origin_or_referer.parse::<Uri>() else {
        return false;
    };
    let Some(origin_host) = uri.host() else {
        return false;
    };
    let origin_host_lc = origin_host.to_ascii_lowercase();
    let origin_authority = match uri.port_u16() {
        Some(p) => format!("{origin_host_lc}:{p}"),
        None => origin_host_lc.clone(),
    };

    if let Some(req_host) = host_header {
        if origin_authority == req_host || origin_host_lc == req_host {
            return true;
        }
        // Allow localhost <-> 127.0.0.1 equivalence on the same port.
        let req_port = req_host.rsplit_once(':').map(|(_, p)| p);
        let orig_port = uri.port_u16().map(|p| p.to_string());
        let is_loopback_origin = matches!(
            origin_host_lc.as_str(),
            "127.0.0.1" | "localhost" | "[::1]" | "::1"
        );
        let req_host_only = req_host.split(':').next().unwrap_or(req_host);
        let is_loopback_req = matches!(req_host_only, "127.0.0.1" | "localhost" | "[::1]");
        if is_loopback_origin && is_loopback_req && req_port == orig_port.as_deref() {
            return true;
        }
        return false;
    }

    matches!(
        origin_host_lc.as_str(),
        "127.0.0.1" | "localhost" | "[::1]" | "::1"
    )
}

// ---------------------------------------------------------------------------
// Embedded SPA Static Asset Serving (rust-embed + strict CSP + ETag)
// ---------------------------------------------------------------------------

async fn serve_spa(uri: Uri) -> Response {
    let raw_path = uri.path();
    if raw_path.starts_with("/api/") || raw_path == "/api" {
        return ApiError::not_found(format!("API endpoint not found: {raw_path}")).into_response();
    }

    let trimmed = raw_path.trim_start_matches('/');
    let trimmed = trimmed.strip_prefix("assets/").unwrap_or(trimmed);
    let candidate = if trimmed.is_empty() {
        "index.html"
    } else {
        trimmed
    };

    if let Some(asset) = WebAssets::get(candidate) {
        return build_asset_response(
            candidate,
            asset.data.as_ref(),
            &asset.metadata.sha256_hash(),
        );
    }

    // SPA fallback for client routes without a file extension.
    if !candidate.contains('.')
        && let Some(index) = WebAssets::get("index.html")
    {
        return build_asset_response(
            "index.html",
            index.data.as_ref(),
            &index.metadata.sha256_hash(),
        );
    }

    ApiError::not_found(format!("asset not found: /{candidate}")).into_response()
}

fn build_asset_response(path: &str, bytes: &[u8], sha256: &[u8; 32]) -> Response {
    let content_type = if path.ends_with(".mjs") || path.ends_with(".js") {
        "application/javascript; charset=utf-8".to_string()
    } else if path.ends_with(".css") {
        "text/css; charset=utf-8".to_string()
    } else if path.ends_with(".html") {
        "text/html; charset=utf-8".to_string()
    } else if path.ends_with(".svg") {
        "image/svg+xml".to_string()
    } else {
        mime_guess::from_path(path)
            .first_or_octet_stream()
            .essence_str()
            .to_string()
    };

    let etag = format!("\"{}\"", hex::encode(&sha256[..8]));
    let mut headers = HeaderMap::new();
    if let Ok(ct) = HeaderValue::from_str(&content_type) {
        headers.insert(header::CONTENT_TYPE, ct);
    }
    if let Ok(et) = HeaderValue::from_str(&etag) {
        headers.insert(header::ETAG, et);
    }
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(
        header::HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static(CSP_HEADER_VALUE),
    );
    headers.insert(
        header::HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::HeaderName::from_static("x-frame-options"),
        HeaderValue::from_static("DENY"),
    );

    (StatusCode::OK, headers, bytes.to_vec()).into_response()
}

// ---------------------------------------------------------------------------
// Health, Doctor & Redacted Config Endpoints
// ---------------------------------------------------------------------------

async fn handle_health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "instance_id": state.instance_id,
        "ok": true,
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "gpu_accel": compiled_gpu_backend(),
    }))
}

async fn handle_doctor(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let cfg = state.config.read().await.clone();
    let detected = providers::detect_all_providers(&cfg).await;
    let report = doctor::collect_doctor_report(&cfg, detected).await;
    Ok(Json(
        serde_json::to_value(report).map_err(GlossubError::from)?,
    ))
}

fn redacted_config_json(cfg: &AppConfig) -> Value {
    let mut api_keys_set: BTreeMap<String, bool> = BTreeMap::new();
    for p in &cfg.providers {
        if !p.kind.is_cli() {
            api_keys_set.insert(p.id.clone(), cfg.resolve_api_key(&p.id).is_some());
        }
    }
    let any_key_set = api_keys_set.values().any(|&v| v);
    let media_root = cfg
        .server
        .allowed_roots
        .first()
        .cloned()
        .unwrap_or_else(|| dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")));

    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "data_dir": cfg.resolve_data_dir(),
        "media_root": media_root,
        "server": cfg.server,
        "whisper": {
            "backend": cfg.whisper.backend,
            "default_model": cfg.whisper.default_model,
            "model": cfg.whisper.default_model,
            "idle_unload_secs": cfg.whisper.idle_unload_secs,
            "threads": cfg.whisper.threads,
            "cli_binary_path": cfg.whisper.cli_binary_path,
        },
        "translation": cfg.translation,
        "providers": cfg.providers,
        "api_keys_set": api_keys_set,
        "llm": {
            "provider": cfg.translation.default_provider_id,
            "model": cfg.translation.default_model,
            "api_key_set": any_key_set,
            "concurrency": cfg.translation.concurrency,
            "two_pass_mode": cfg.translation.two_pass_mode,
        },
        "defaults": {
            "source_lang": cfg.translation.default_source_lang,
            "target_lang": cfg.translation.default_target_lang,
            "layout": cfg.translation.default_layout,
            "romaji": cfg.translation.romaji,
            "align": cfg.translation.align,
            "study_notes": cfg.translation.study_notes,
            "formats": cfg.translation.formats,
        },
        "render_palette": ALIGNMENT_PALETTE_HEX,
        "speaker_palettes": SPEAKER_PALETTES,
        "languages": SUPPORTED_LANGUAGES,
    })
}

async fn handle_get_config(State(state): State<AppState>) -> Json<Value> {
    let cfg = state.config.read().await;
    Json(redacted_config_json(&cfg))
}

#[derive(Debug, Deserialize)]
struct ApiKeyOverride {
    provider_id: String,
    api_key: String,
}

#[derive(Debug, Deserialize)]
struct LlmPatch {
    provider: Option<String>,
    model: Option<String>,
    concurrency: Option<usize>,
    two_pass_mode: Option<bool>,
    api_key: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DefaultsPatch {
    source_lang: Option<String>,
    target_lang: Option<String>,
    layout: Option<RenderLayout>,
    romaji: Option<RomajiMode>,
    align: Option<bool>,
    study_notes: Option<bool>,
    formats: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct WhisperPatch {
    backend: Option<crate::models::WhisperBackendKind>,
    default_model: Option<String>,
    model: Option<String>,
    idle_unload_secs: Option<u64>,
    threads: Option<usize>,
    cli_binary_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct ConfigUpdateRequest {
    server: Option<ServerConfig>,
    whisper: Option<WhisperPatch>,
    translation: Option<TranslationConfig>,
    providers: Option<Vec<ProviderConfig>>,
    llm: Option<LlmPatch>,
    defaults: Option<DefaultsPatch>,
    api_key_override: Option<ApiKeyOverride>,
    api_keys: Option<BTreeMap<String, String>>,
}

async fn handle_put_config(
    State(state): State<AppState>,
    Json(patch): Json<ConfigUpdateRequest>,
) -> ApiResult<Json<Value>> {
    let mut cfg = state.config.write().await;

    if let Some(server) = patch.server {
        cfg.server = server;
    }

    if let Some(w) = patch.whisper {
        let cur: &mut WhisperConfig = &mut cfg.whisper;
        if let Some(b) = w.backend {
            cur.backend = b;
        }
        if let Some(m) = w.default_model.or(w.model)
            && !m.trim().is_empty()
        {
            cur.default_model = m.trim().to_string();
        }
        if let Some(s) = w.idle_unload_secs {
            cur.idle_unload_secs = s;
        }
        if let Some(t) = w.threads {
            cur.threads = Some(t);
        }
        if let Some(p) = w.cli_binary_path {
            cur.cli_binary_path = Some(p);
        }
    }

    if let Some(t) = patch.translation {
        cfg.translation = t;
    }

    if let Some(d) = patch.defaults {
        if let Some(v) = d.source_lang {
            cfg.translation.default_source_lang = v;
        }
        if let Some(v) = d.target_lang {
            cfg.translation.default_target_lang = v;
        }
        if let Some(v) = d.layout {
            cfg.translation.default_layout = v;
        }
        if let Some(v) = d.romaji {
            cfg.translation.romaji = v;
        }
        if let Some(v) = d.align {
            cfg.translation.align = v;
        }
        if let Some(v) = d.study_notes {
            cfg.translation.study_notes = v;
        }
        if let Some(v) = d.formats {
            cfg.translation.formats = v;
        }
    }

    if let Some(l) = patch.llm {
        if let Some(ref p) = l.provider {
            cfg.translation.default_provider_id = p.clone();
        }
        if let Some(m) = l.model {
            cfg.translation.default_model = (!m.trim().is_empty()).then_some(m);
        }
        if let Some(c) = l.concurrency {
            cfg.translation.concurrency = c.max(1);
        }
        if let Some(tp) = l.two_pass_mode {
            cfg.translation.two_pass_mode = tp;
        }
        if let Some(key) = l.api_key
            && !key.trim().is_empty()
        {
            let target_pid = l
                .provider
                .unwrap_or_else(|| cfg.translation.default_provider_id.clone());
            cfg.api_keys.insert(target_pid, key.trim().to_string());
        }
    }

    if let Some(providers_list) = patch.providers {
        cfg.providers = providers_list;
    }

    // Preserve existing untouched API keys — only upsert non-empty keys!
    if let Some(ov) = patch.api_key_override
        && !ov.provider_id.trim().is_empty()
        && !ov.api_key.trim().is_empty()
    {
        cfg.api_keys.insert(
            ov.provider_id.trim().to_string(),
            ov.api_key.trim().to_string(),
        );
    }
    if let Some(keys) = patch.api_keys {
        for (pid, val) in keys {
            if !pid.trim().is_empty() && !val.trim().is_empty() {
                cfg.api_keys
                    .insert(pid.trim().to_string(), val.trim().to_string());
            }
        }
    }

    cfg.save().map_err(ApiError::from)?;
    Ok(Json(redacted_config_json(&cfg)))
}

async fn handle_test_llm(
    State(state): State<AppState>,
    Json(req): Json<TestLlmRequest>,
) -> ApiResult<Json<TestLlmResponse>> {
    let cfg = state.config.read().await.clone();
    let requested_id = req
        .provider
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(cfg.translation.default_provider_id.as_str());

    let provider = if req.base_url.is_some() || req.api_key.is_some() {
        let mut pcfg = cfg
            .provider_by_id(requested_id)
            .cloned()
            .ok_or_else(|| ApiError::bad_request(format!("unknown provider '{requested_id}'")))?;
        if let Some(ref url) = req.base_url
            && !url.trim().is_empty()
        {
            pcfg.base_url = Some(url.trim().to_string());
        }
        let key = req
            .api_key
            .clone()
            .filter(|k| !k.trim().is_empty())
            .or_else(|| cfg.resolve_api_key(&pcfg.id));
        providers::build_provider_from_config(&pcfg, key, req.model.as_deref())?
    } else {
        providers::build_provider(&cfg, Some(requested_id), req.model.as_deref())?
    };

    let ping_req = StructuredRequest {
        system: "Respond ONLY with valid JSON matching the schema.".to_string(),
        user: "Return {\"ok\": true}.".to_string(),
        schema: json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["ok"],
            "properties": { "ok": { "type": "boolean" } }
        }),
        schema_name: "connection_ping".to_string(),
        model: req.model.clone(),
        effort: Some("low".to_string()),
        max_tokens: Some(32),
        timeout_secs: Some(30),
    };

    let started = Instant::now();
    let resp = provider.complete_json_value(&ping_req).await?;
    let latency_ms = started.elapsed().as_millis() as u64;

    let model_requested = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| provider.default_model())
        .to_string();

    Ok(Json(TestLlmResponse {
        ok: true,
        latency_ms,
        provider: provider.id().to_string(),
        model: resp.model_used,
        model_requested,
        model_verified: resp.model_verified,
    }))
}

// ---------------------------------------------------------------------------
// Whisper GGML Model Endpoints & SSE Download Stream
// ---------------------------------------------------------------------------

async fn handle_list_models(State(state): State<AppState>) -> Json<Value> {
    let (_cpu, _cores, raw_ram_gb) = detect_hardware();
    let ram_gb = (raw_ram_gb * 10.0).round() / 10.0;
    let recommended_id = WhisperModelSpec::recommended_id_for_ram(raw_ram_gb);
    let manager = state.model_manager.clone();
    let models = tokio::task::spawn_blocking(move || manager.list_models(raw_ram_gb))
        .await
        .unwrap_or_default();
    Json(json!({
        "ram_gb": ram_gb,
        "recommended_id": recommended_id,
        "models": models,
    }))
}

async fn handle_start_model_download(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let _rx = state.model_manager.start_download(&id)?;
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({
            "id": id,
            "status": "downloading",
        })),
    ))
}

fn model_event_to_sse(ev: ModelDownloadEvent) -> Event {
    match ev {
        ModelDownloadEvent::Progress {
            model_id,
            downloaded_bytes,
            total_bytes,
            pct,
            speed_bps,
        } => {
            // Convert 0.0..=1.0 fraction to 0.0..=100.0 percentage for api.mjs/setup.mjs!
            let pct_100 = if pct <= 1.0 { pct * 100.0 } else { pct };
            let progress_frac = if pct <= 1.0 { pct } else { pct / 100.0 };
            Event::default().event("progress").data(
                json!({
                    "model_id": model_id,
                    "downloaded_bytes": downloaded_bytes,
                    "total_bytes": total_bytes,
                    "pct": pct_100,
                    "progress": progress_frac,
                    "speed_bps": speed_bps,
                })
                .to_string(),
            )
        }
        ModelDownloadEvent::Done {
            model_id,
            path,
            size_bytes,
        } => Event::default().event("done").data(
            json!({
                "model_id": model_id,
                "path": path,
                "size_bytes": size_bytes,
                "done": true,
                "status": "done",
            })
            .to_string(),
        ),
        ModelDownloadEvent::Error { model_id, error } => Event::default().event("error").data(
            json!({
                "model_id": model_id,
                "error": error,
            })
            .to_string(),
        ),
    }
}

async fn handle_model_download_events(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Sse<impl futures_util::Stream<Item = std::result::Result<Event, Infallible>>>> {
    // Verify model ID is valid.
    let _spec = crate::whisper::find_model_spec(&id)?;

    let maybe_rx = state.model_manager.subscribe_download(&id);
    let already_installed = state.model_manager.resolve_installed_model(&id).ok();

    let error = state.model_manager.last_error(&id);
    let stream = async_stream_model_events(id, maybe_rx, already_installed, error);

    Ok(Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keep-alive"),
    ))
}

fn async_stream_model_events(
    model_id: String,
    rx: Option<tokio::sync::broadcast::Receiver<ModelDownloadEvent>>,
    already_installed: Option<PathBuf>,
    error: Option<String>,
) -> std::pin::Pin<
    Box<dyn futures_util::Stream<Item = std::result::Result<Event, Infallible>> + Send>,
> {
    if let Some(rx) = rx {
        let s = BroadcastStream::new(rx).filter_map(|item| async move {
            match item {
                Ok(ev) => Some(Ok(model_event_to_sse(ev))),
                Err(_) => None,
            }
        });
        Box::pin(s)
    } else if let Some(path) = already_installed {
        let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let done_ev = model_event_to_sse(ModelDownloadEvent::Done {
            model_id,
            path: path.to_string_lossy().to_string(),
            size_bytes,
        });
        Box::pin(futures_util::stream::once(async move { Ok(done_ev) }))
    } else {
        let err_ev = model_event_to_sse(ModelDownloadEvent::Error {
            model_id,
            error: error
                .unwrap_or_else(|| "No active download for this model. Click Retry.".into()),
        });
        Box::pin(futures_util::stream::once(async move { Ok(err_ev) }))
    }
}

async fn handle_delete_model(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let deleted = state.model_manager.remove(&id)?;
    Ok(Json(json!({ "deleted": deleted, "id": id })))
}

// ---------------------------------------------------------------------------
// Local Filesystem Browse, Upload, Range Media Streaming, Tracks & Subtitles
// ---------------------------------------------------------------------------

fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~"
        && let Some(home) = dirs::home_dir()
    {
        return home;
    }
    if let Some(rest) = trimmed.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(trimmed)
}

fn effective_allowed_roots(cfg: &AppConfig) -> Vec<PathBuf> {
    let mut roots = cfg.server.allowed_roots.clone();
    roots.push(cfg.uploads_dir());
    roots.push(cfg.exports_dir());
    roots
}

fn validate_path_with_roots(raw: &str, cfg: &AppConfig) -> ApiResult<PathBuf> {
    let expanded = expand_tilde(raw);
    let roots = effective_allowed_roots(cfg);
    media::validate_allowed_path(&expanded, &roots).map_err(ApiError::from)
}

#[derive(Debug, Deserialize)]
struct BrowseQuery {
    path: Option<String>,
}

async fn handle_browse(
    State(state): State<AppState>,
    Query(q): Query<BrowseQuery>,
) -> ApiResult<Json<crate::models::BrowseResponse>> {
    let cfg = state.config.read().await.clone();
    let roots = effective_allowed_roots(&cfg);
    let dir_buf = q
        .path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(expand_tilde);
    let resp = media::browse_directory(dir_buf.as_deref(), &roots)?;
    Ok(Json(resp))
}

#[derive(Debug, Deserialize)]
struct PathQuery {
    path: String,
}

async fn handle_media(
    State(state): State<AppState>,
    Query(q): Query<PathQuery>,
    req: Request,
) -> ApiResult<Response> {
    let cfg = state.config.read().await.clone();
    let canon = validate_path_with_roots(&q.path, &cfg)?;
    if !canon.is_file() {
        return Err(ApiError::not_found(format!(
            "media file not found: {}",
            q.path
        )));
    }
    let Ok(resp) = ServeFile::new(canon).oneshot(req).await;
    Ok(resp.into_response())
}

async fn handle_tracks(
    State(state): State<AppState>,
    Query(q): Query<PathQuery>,
) -> ApiResult<Json<Value>> {
    let cfg = state.config.read().await.clone();
    let canon = validate_path_with_roots(&q.path, &cfg)?;
    let probe = media::probe_media(&canon).await?;
    Ok(Json(json!({
        "tracks": probe.audio_tracks,
        "duration_sec": probe.duration_sec,
        "media_kind": probe.media_kind,
    })))
}

async fn handle_subtitles(
    State(state): State<AppState>,
    Query(q): Query<PathQuery>,
) -> ApiResult<Json<SubtitlesProbeResponse>> {
    let cfg = state.config.read().await.clone();
    let canon = validate_path_with_roots(&q.path, &cfg)?;
    let sidecars = media::discover_sidecar_subtitles(&canon);
    let tracks = if media::classify_media_kind(&canon) == "subtitle" {
        Vec::new()
    } else {
        media::probe_media(&canon)
            .await
            .map(|p| p.subtitle_tracks)
            .unwrap_or_default()
    };
    Ok(Json(SubtitlesProbeResponse {
        video: canon.to_string_lossy().to_string(),
        sidecars,
        tracks,
    }))
}

#[derive(Debug, Deserialize)]
struct UploadQuery {
    filename: Option<String>,
}

fn sanitize_upload_filename(raw: &str) -> String {
    let base = Path::new(raw)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("upload.bin");
    let cleaned: String = base
        .chars()
        .filter(|&c| !c.is_control() && c != '/' && c != '\\' && c != '\0')
        .collect();
    let cleaned = cleaned.trim().trim_start_matches('.');
    if cleaned.is_empty() {
        "upload.bin".to_string()
    } else {
        cleaned.to_string()
    }
}

/// Supports BOTH raw binary stream (`POST /api/uploads?filename=...` from `web/modules/api.mjs`)
/// AND `multipart/form-data` (`POST /api/upload`), streaming directly to disk with zero RAM buffering.
async fn handle_upload(
    State(state): State<AppState>,
    Query(q): Query<UploadQuery>,
    req: Request,
) -> ApiResult<(StatusCode, Json<UploadResponse>)> {
    let uploads_root = {
        let cfg = state.config.read().await;
        cfg.uploads_dir()
    };
    let upload_dir = uploads_root.join(Uuid::new_v4().simple().to_string());
    tokio::fs::create_dir_all(&upload_dir)
        .await
        .map_err(GlossubError::from)?;

    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (dest_path, safe_name, written) = if content_type.starts_with("multipart/form-data") {
        let mut multipart = Multipart::from_request(req, &state)
            .await
            .map_err(|e| ApiError::bad_request(format!("invalid multipart upload: {e}")))?;
        let mut saved: Option<(PathBuf, String, u64)> = None;

        while let Some(mut field) = multipart
            .next_field()
            .await
            .map_err(|e| ApiError::bad_request(format!("multipart stream error: {e}")))?
        {
            if field.file_name().is_none() && q.filename.is_none() {
                continue;
            }
            let raw_name = field
                .file_name()
                .map(str::to_string)
                .or_else(|| q.filename.clone())
                .unwrap_or_else(|| "upload.bin".to_string());
            let safe_name = sanitize_upload_filename(&raw_name);
            let dest = upload_dir.join(&safe_name);
            let mut file = tokio::fs::File::create(&dest)
                .await
                .map_err(GlossubError::from)?;
            let mut total = 0u64;

            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|e| ApiError::bad_request(format!("upload chunk error: {e}")))?
            {
                total = total.saturating_add(chunk.len() as u64);
                if total > MAX_UPLOAD_BYTES {
                    drop(file);
                    let _ = tokio::fs::remove_dir_all(&upload_dir).await;
                    return Err(ApiError::new(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "payload_too_large",
                        "Upload exceeds 4 GiB limit",
                    ));
                }
                file.write_all(&chunk).await.map_err(GlossubError::from)?;
            }
            file.flush().await.map_err(GlossubError::from)?;
            saved = Some((dest, safe_name, total));
            break;
        }

        saved.ok_or_else(|| {
            let dir = upload_dir.clone();
            tokio::spawn(async move {
                let _ = tokio::fs::remove_dir_all(dir).await;
            });
            ApiError::bad_request("multipart form contained no file field")
        })?
    } else {
        let safe_name = sanitize_upload_filename(q.filename.as_deref().unwrap_or("upload.bin"));
        let dest = upload_dir.join(&safe_name);
        let mut file = tokio::fs::File::create(&dest)
            .await
            .map_err(GlossubError::from)?;
        let mut stream = req.into_body().into_data_stream();
        let mut total = 0u64;

        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res
                .map_err(|e| ApiError::bad_request(format!("upload stream interrupted: {e}")))?;
            total = total.saturating_add(chunk.len() as u64);
            if total > MAX_UPLOAD_BYTES {
                drop(file);
                let _ = tokio::fs::remove_dir_all(&upload_dir).await;
                return Err(ApiError::new(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "payload_too_large",
                    "Upload exceeds 4 GiB limit",
                ));
            }
            file.write_all(&chunk).await.map_err(GlossubError::from)?;
        }
        file.flush().await.map_err(GlossubError::from)?;
        (dest, safe_name, total)
    };

    if written == 0 {
        let _ = tokio::fs::remove_dir_all(&upload_dir).await;
        return Err(ApiError::bad_request("uploaded file is empty"));
    }

    let kind = media::classify_media_kind(&dest_path).to_string();
    Ok((
        StatusCode::CREATED,
        Json(UploadResponse {
            path: dest_path.to_string_lossy().to_string(),
            name: safe_name,
            kind,
            size_bytes: written,
        }),
    ))
}

// ---------------------------------------------------------------------------
// Job CRUD, SSE Stream, Cancel & Retry
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ListJobsQuery {
    q: Option<String>,
    limit: Option<usize>,
}

async fn handle_list_jobs(
    State(state): State<AppState>,
    Query(q): Query<ListJobsQuery>,
) -> ApiResult<Json<Value>> {
    let jobs = state.db.list_jobs(q.q, q.limit.unwrap_or(200)).await?;
    Ok(Json(json!({ "jobs": jobs })))
}

async fn handle_create_job(
    State(state): State<AppState>,
    Json(req): Json<CreateJobRequest>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let cfg = state.config.read().await.clone();

    if req.target_lang.trim().is_empty() {
        return Err(ApiError::unprocessable("target_lang is required"));
    }
    if let Some(ref src) = req.source_lang
        && !src.trim().is_empty()
        && !src.eq_ignore_ascii_case("auto")
        && src.eq_ignore_ascii_case(&req.target_lang)
    {
        return Err(ApiError::unprocessable(
            "source_lang and target_lang must be different",
        ));
    }

    let canon_media = validate_path_with_roots(&req.path, &cfg)?;
    if !canon_media.is_file() {
        return Err(ApiError::not_found(format!(
            "media file does not exist: {}",
            req.path
        )));
    }
    let canon_sub = match req
        .subtitle_path
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        Some(sp) => {
            let p = validate_path_with_roots(sp, &cfg)?;
            if !p.is_file() {
                return Err(ApiError::not_found(format!(
                    "subtitle file does not exist: {sp}"
                )));
            }
            Some(p.to_string_lossy().to_string())
        }
        None => None,
    };

    let media_sha256 = media::compute_media_hash(&canon_media).await?;
    let media_kind = media::classify_media_kind(&canon_media).to_string();
    let media_name = canon_media
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("media")
        .to_string();

    let whisper_model = req
        .whisper_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.whisper.default_model)
        .to_string();

    let llm_provider = req
        .llm_provider
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.translation.default_provider_id)
        .to_string();

    let llm_model = req
        .llm_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| cfg.translation.default_model.clone())
        .or_else(|| {
            cfg.provider_by_id(&llm_provider)
                .and_then(|p| p.model.clone())
        })
        .unwrap_or_default();

    // Changing a sidecar in place, selecting another layout, or choosing a different
    // audio ordinal must not reopen a stale project. Keep existing jobs in the library.
    let subtitle_hash = match canon_sub.as_deref() {
        Some(path) if media_kind != "subtitle" => {
            Some(media::compute_media_hash(Path::new(path)).await?)
        }
        _ => None,
    };
    let identity_fields = json!([
        "audio-ordinal-v1",
        media_sha256,
        canon_sub,
        subtitle_hash,
        req.subtitle_track,
        req.audio_track,
        req.source_lang,
        req.target_lang,
        req.align,
        req.study_notes,
        whisper_model,
        llm_provider,
        llm_model,
        req.title.trim(),
        req.layout,
        req.romaji,
        req.formats
    ]);
    let base_identity = hex::encode(Sha256::digest(identity_fields.to_string().as_bytes()));

    let existing = state.db.get_job_by_identity(&base_identity).await?;
    let identity = if let Some(existing_job) = existing {
        if !req.force
            && matches!(
                existing_job.status,
                JobStatus::Done | JobStatus::Running | JobStatus::Pending
            )
        {
            return Ok((
                StatusCode::ACCEPTED,
                Json(json!({
                    "job_id": existing_job.id,
                    "reused": true,
                    "job": existing_job,
                })),
            ));
        }
        // Preserve history & avoid UNIQUE constraint collision on forced/rerun jobs.
        format!(
            "{base_identity}:{}",
            &Uuid::new_v4().simple().to_string()[..8]
        )
    } else {
        base_identity
    };

    let job_id = Uuid::new_v4().simple().to_string()[..12].to_string();
    let now = Utc::now();
    let formats = if req.formats.is_empty() {
        vec!["ass".to_string(), "srt".to_string()]
    } else {
        req.formats.clone()
    };

    let job = Job {
        id: job_id.clone(),
        identity,
        media_path: canon_media.to_string_lossy().to_string(),
        media_name,
        media_kind,
        media_sha256,
        subtitle_path: canon_sub,
        subtitle_track: req.subtitle_track,
        audio_track: req.audio_track,
        source_lang: req
            .source_lang
            .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto")),
        target_lang: req.target_lang.trim().to_string(),
        title: req.title.trim().to_string(),
        layout: req.layout,
        romaji: req.romaji,
        align: req.align,
        study_notes: req.study_notes,
        formats,
        whisper_model,
        llm_provider,
        llm_model,
        status: JobStatus::Pending,
        stage: crate::models::JobStage::Queued,
        progress: 0.0,
        message: "Queued".to_string(),
        error: None,
        hint: None,
        show_bible: None,
        outputs: Vec::new(),
        cues_count: 0,
        batch_done: 0,
        batch_total: 0,
        revision: 0,
        created_at: now,
        updated_at: now,
    };

    check_job_requirements(&state, &cfg, &job, false).await?;
    state.db.create_job(&job).await?;
    state.spawn_job(job.clone(), false).await;

    Ok((
        StatusCode::ACCEPTED,
        Json(json!({
            "job_id": job_id,
            "reused": false,
            "job": job,
        })),
    ))
}

async fn handle_get_job(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Job>> {
    let job = state
        .db
        .get_job(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("job '{id}' not found")))?;
    Ok(Json(job))
}

async fn handle_cancel_job(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let existed = state.cancel_job(&id).await?;
    if !existed {
        return Err(ApiError::not_found(format!("job '{id}' not found")));
    }
    Ok(Json(json!({
        "id": id,
        "status": "cancelled",
    })))
}

async fn check_job_requirements(
    state: &AppState,
    cfg: &AppConfig,
    job: &Job,
    retry: bool,
) -> ApiResult<()> {
    let restored = retry
        && state
            .db
            .load_checkpoint(&job.id, "cues_prepared")
            .await?
            .and_then(|data| serde_json::from_str::<CueList>(&data).ok())
            .is_some_and(|c| !c.cues.is_empty());
    let asr = !restored
        && job.media_kind != "subtitle"
        && job.subtitle_path.is_none()
        && job.subtitle_track.is_none();
    super::jobs::preflight(
        cfg,
        &state.model_manager,
        asr.then_some(job.whisper_model.as_str()),
        !restored && job.subtitle_track.is_some(),
        Some(&job.llm_provider),
        Some(&job.llm_model),
    )
    .await
    .map_err(|error| {
        if asr
            && matches!(error, GlossubError::Whisper(_))
            && crate::whisper::find_model_spec(&job.whisper_model).is_ok()
        {
            return ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "model_required",
                error.to_string(),
            )
            .with_extra(json!({"model_id":job.whisper_model}));
        }
        ApiError::from(error)
    })?;
    Ok(())
}

async fn handle_retry_job(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let mut job = state
        .db
        .get_job(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("job '{id}' not found")))?;

    if state.subscribe_job(&id).await.is_some() {
        return Ok((
            StatusCode::ACCEPTED,
            Json(json!({ "job_id": job.id, "job": job })),
        ));
    }

    let cfg = state.config.read().await.clone();
    check_job_requirements(&state, &cfg, &job, true).await?;
    job.status = JobStatus::Pending;
    job.stage = crate::models::JobStage::Queued;
    job.message = "Resuming from last saved checkpoint...".to_string();
    job.error = None;
    job.hint = None;

    state
        .db
        .update_job_progress(
            &job.id,
            JobStatus::Pending,
            crate::models::JobStage::Queued,
            job.progress.min(0.95),
            &job.message,
            job.batch_done,
            job.batch_total,
        )
        .await?;

    state.spawn_job(job.clone(), true).await;

    Ok((
        StatusCode::ACCEPTED,
        Json(json!({ "job_id": job.id, "job": job })),
    ))
}

async fn handle_delete_job(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let _ = state.cancel_job(&id).await;
    let deleted = state.db.delete_job(&id).await?;
    if !deleted {
        return Err(ApiError::not_found(format!("job '{id}' not found")));
    }
    // Remove generated exports directory ONLY — never touch user's original media!
    let exports_dir = {
        let cfg = state.config.read().await;
        cfg.exports_dir().join(&id)
    };
    if exports_dir.is_dir() {
        let _ = tokio::fs::remove_dir_all(&exports_dir).await;
    }
    Ok(Json(json!({ "deleted": true })))
}

fn job_event_to_sse(ev: JobEvent) -> (Event, bool) {
    match ev {
        JobEvent::Snapshot {
            id,
            status,
            stage,
            progress,
            message,
            batch_done,
            batch_total,
            cues_count,
        } => (
            Event::default().event("snapshot").data(
                json!({
                    "id": id,
                    "status": status,
                    "stage": stage,
                    "progress": progress,
                    "message": message,
                    "batch_done": batch_done,
                    "batch_total": batch_total,
                    "cues_count": cues_count,
                })
                .to_string(),
            ),
            false,
        ),
        JobEvent::Progress {
            stage,
            stage_progress,
            progress,
            message,
            batch_done,
            batch_total,
        } => (
            Event::default().event("progress").data(
                json!({
                    "stage": stage,
                    "stage_progress": stage_progress,
                    "progress": progress,
                    "message": message,
                    "batch_done": batch_done,
                    "batch_total": batch_total,
                })
                .to_string(),
            ),
            false,
        ),
        JobEvent::Bible { show_bible } => (
            Event::default()
                .event("bible")
                .data(json!({ "show_bible": show_bible }).to_string()),
            false,
        ),
        JobEvent::Done {
            id,
            status,
            progress,
            outputs,
            cues_count,
        } => (
            Event::default().event("done").data(
                json!({
                    "id": id,
                    "status": status,
                    "progress": progress,
                    "outputs": outputs,
                    "cues_count": cues_count,
                })
                .to_string(),
            ),
            true,
        ),
        JobEvent::Error {
            id,
            status,
            error,
            hint,
        } => (
            Event::default().event("error").data(
                json!({
                    "id": id,
                    "status": status,
                    "error": error,
                    "hint": hint,
                })
                .to_string(),
            ),
            true,
        ),
        JobEvent::Cancelled { id, status } => (
            Event::default()
                .event("cancelled")
                .data(json!({ "id": id, "status": status }).to_string()),
            true,
        ),
    }
}

async fn handle_job_events(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Sse<impl futures_util::Stream<Item = std::result::Result<Event, Infallible>>>> {
    // Subscribe before reading the snapshot so a fast failure cannot fall
    // between the database read and the live event subscription.
    let maybe_rx = state.subscribe_job(&id).await;
    let job = state
        .db
        .get_job(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("job '{id}' not found")))?;

    let snapshot = JobEvent::Snapshot {
        id: job.id.clone(),
        status: job.status,
        stage: job.stage,
        progress: job.progress,
        message: job.message.clone(),
        batch_done: job.batch_done,
        batch_total: job.batch_total,
        cues_count: job.cues_count,
    };

    let terminal_now = match job.status {
        JobStatus::Done => Some(JobEvent::Done {
            id: job.id.clone(),
            status: JobStatus::Done,
            progress: 1.0,
            outputs: job.outputs.clone(),
            cues_count: job.cues_count,
        }),
        JobStatus::Error | JobStatus::Interrupted => Some(JobEvent::Error {
            id: job.id.clone(),
            status: job.status,
            error: job
                .error
                .clone()
                .unwrap_or_else(|| "Job did not complete.".to_string()),
            hint: job.hint.clone(),
        }),
        JobStatus::Cancelled => Some(JobEvent::Cancelled {
            id: job.id.clone(),
            status: JobStatus::Cancelled,
        }),
        JobStatus::Pending | JobStatus::Running => None,
    };

    let mut initial_events = vec![Ok::<Event, Infallible>(job_event_to_sse(snapshot).0)];
    if let Some(term) = terminal_now {
        initial_events.push(Ok(job_event_to_sse(term).0));
        let stream: std::pin::Pin<
            Box<dyn futures_util::Stream<Item = std::result::Result<Event, Infallible>> + Send>,
        > = Box::pin(futures_util::stream::iter(initial_events));
        return Ok(Sse::new(stream).keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        ));
    }

    let live_stream: std::pin::Pin<
        Box<dyn futures_util::Stream<Item = std::result::Result<Event, Infallible>> + Send>,
    > = if let Some(rx) = maybe_rx {
        let tail = futures_util::stream::unfold((rx, false), |(mut rx, ended)| async move {
            if ended {
                return None;
            }
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        let (sse_ev, is_term) = job_event_to_sse(ev);
                        return Some((Ok(sse_ev), (rx, is_term)));
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
                }
            }
        });
        Box::pin(futures_util::stream::iter(initial_events).chain(tail))
    } else {
        Box::pin(futures_util::stream::iter(initial_events))
    };

    Ok(Sse::new(live_stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keep-alive"),
    ))
}

// ---------------------------------------------------------------------------
// Cue Wire DTO (Emits BOTH `src`/`tgt` AND `src_word_idx`/`tgt_text` for api.mjs!)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
struct AlignmentGroupApi<'a> {
    color: u8,
    src: &'a [usize],
    src_word_idx: &'a [usize],
    tgt: &'a str,
    tgt_text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    tgt_start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tgt_end: Option<usize>,
}

impl<'a> From<&'a AlignmentGroup> for AlignmentGroupApi<'a> {
    fn from(g: &'a AlignmentGroup) -> Self {
        Self {
            color: g.color,
            src: &g.src,
            src_word_idx: &g.src,
            tgt: &g.tgt,
            tgt_text: &g.tgt,
            tgt_start: g.tgt_start,
            tgt_end: g.tgt_end,
        }
    }
}

#[derive(Debug, Serialize)]
struct CueApi<'a> {
    id: usize,
    start: f64,
    end: f64,
    text: &'a str,
    translation: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reading: Option<&'a str>,
    reading_spans: &'a [ReadingSpan],
    words: &'a [WordTiming],
    lexical_tokens: &'a [String],
    groups: Vec<AlignmentGroupApi<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    alignment_coverage: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'a CueNote>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sentence_id: Option<usize>,
    flags: &'a [String],
}

impl<'a> From<&'a Cue> for CueApi<'a> {
    fn from(c: &'a Cue) -> Self {
        Self {
            id: c.id,
            start: c.start,
            end: c.end,
            text: &c.text,
            translation: &c.translation,
            reading: c.reading.as_deref(),
            reading_spans: &c.reading_spans,
            words: &c.words,
            lexical_tokens: &c.lexical_tokens,
            groups: c.groups.iter().map(AlignmentGroupApi::from).collect(),
            alignment_coverage: c.alignment_coverage,
            note: c.note.as_ref(),
            speaker: c.speaker,
            sentence_id: c.sentence_id,
            flags: &c.flags,
        }
    }
}

#[derive(Debug, Serialize)]
struct CueListApi<'a> {
    source_lang: &'a str,
    target_lang: &'a str,
    revision: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    show_bible: Option<&'a ShowBible>,
    cues: Vec<CueApi<'a>>,
}

fn to_cue_list_api<'a>(list: &'a CueList, revision: u64) -> CueListApi<'a> {
    CueListApi {
        source_lang: &list.source_lang,
        target_lang: &list.target_lang,
        revision,
        show_bible: list.show_bible.as_ref(),
        cues: list.cues.iter().map(CueApi::from).collect(),
    }
}

async fn handle_get_cues(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let (cue_list, revision) = state
        .db
        .get_job_cues(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("cues not available for job '{id}'")))?;
    let dto = to_cue_list_api(&cue_list, revision);
    Ok(Json(serde_json::to_value(dto).map_err(GlossubError::from)?))
}

async fn handle_put_cues(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<UpdateCuesRequest>,
) -> ApiResult<Json<Value>> {
    let job = state
        .db
        .get_job(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("job '{id}' not found")))?;

    if matches!(job.status, JobStatus::Pending | JobStatus::Running) {
        return Err(ApiError::conflict(
            "cannot edit cues while job is still running",
        ));
    }

    if req.cues.is_empty() {
        return Err(ApiError::unprocessable("cues list cannot be empty"));
    }

    // Validate timestamps, text, and non-decreasing ordering.
    let mut prev_start = -1.0f64;
    let mut edits_by_id = HashMap::with_capacity(req.cues.len());
    for item in &req.cues {
        if !item.start.is_finite()
            || !item.end.is_finite()
            || item.start < 0.0
            || item.end <= item.start
        {
            return Err(ApiError::unprocessable(format!(
                "invalid timing for cue {}: start={}, end={}",
                item.id, item.start, item.end
            )));
        }
        if item.text.trim().is_empty() {
            return Err(ApiError::unprocessable(format!(
                "cue {} original text cannot be empty",
                item.id
            )));
        }
        if item.start + 1e-6 < prev_start {
            return Err(ApiError::unprocessable(format!(
                "cue {} starts before the previous cue ({} < {})",
                item.id, item.start, prev_start
            )));
        }
        prev_start = item.start;
        edits_by_id.insert(item.id, item);
    }

    let (mut cue_list, current_rev) = state
        .db
        .get_job_cues(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("cues not found for job '{id}'")))?;

    if req.revision != current_rev {
        return Err(ApiError::conflict(format!(
            "revision conflict: expected {}, current revision is {current_rev}",
            req.revision
        ))
        .with_hint("Reload the latest subtitles before saving.")
        .with_extra(json!({ "current_revision": current_rev })));
    }

    let src_lang = cue_list.source_lang.clone();
    for cue in &mut cue_list.cues {
        let Some(edit) = edits_by_id.get(&cue.id) else {
            continue;
        };
        let src_changed = cue.text != edit.text;
        let tgt_changed = cue.translation != edit.translation;
        let time_changed =
            (cue.start - edit.start).abs() > 1e-6 || (cue.end - edit.end).abs() > 1e-6;

        cue.start = (edit.start * 1000.0).round() / 1000.0;
        cue.end = (edit.end * 1000.0).round() / 1000.0;
        cue.text = edit.text.clone();
        cue.translation = edit.translation.clone();

        if src_changed {
            cue.words.clear();
            cue.lexical_tokens.clear();
            cue.groups.clear();
            cue.alignment_coverage = None;
            prepare_lexical_tokens(std::slice::from_mut(cue), &src_lang);
            populate_readings(std::slice::from_mut(cue), &src_lang);
            cue.add_flag("edited");
            cue.add_flag("low_confidence");
        } else if tgt_changed {
            cue.groups.clear();
            cue.alignment_coverage = None;
            cue.add_flag("edited");
            cue.add_flag("low_confidence");
        } else if time_changed {
            cue.add_flag("edited");
        }
    }

    let new_rev = match state
        .db
        .save_job_cues_checked(&id, &cue_list, Some(req.revision))
        .await?
    {
        SaveCuesOutcome::Updated { revision } => revision,
        SaveCuesOutcome::Conflict { current_revision } => {
            return Err(ApiError::conflict(format!(
                "revision conflict: expected {}, current revision is {current_revision}",
                req.revision
            ))
            .with_hint("Reload the latest subtitles before saving.")
            .with_extra(json!({ "current_revision": current_revision })));
        }
    };
    cue_list.revision = new_rev;

    // Re-render all exports atomically right away (zero ASR/LLM!).
    let exports_dir = {
        let cfg = state.config.read().await;
        cfg.exports_dir().join(&id)
    };
    let outputs = render_job_exports(&job, &cue_list, &exports_dir, None, None, false)?;
    state.db.update_job_outputs(&id, &outputs).await?;

    let api_cues: Vec<CueApi<'_>> = cue_list.cues.iter().map(CueApi::from).collect();
    Ok(Json(json!({
        "job_id": id,
        "revision": new_rev,
        "outputs": outputs,
        "cues": api_cues,
    })))
}

// ---------------------------------------------------------------------------
// On-Demand Export & FFmpeg Burn-In
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ExportQuery {
    layout: Option<RenderLayout>,
    romaji: Option<RomajiMode>,
    speakers: Option<bool>,
    filename: Option<String>,
}

async fn handle_export_job(
    State(state): State<AppState>,
    AxumPath((id, format)): AxumPath<(String, String)>,
    Query(q): Query<ExportQuery>,
    req: Request,
) -> ApiResult<Response> {
    let job = state
        .db
        .get_job(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("job '{id}' not found")))?;

    let fmt_lower = format.trim().to_ascii_lowercase();
    let base_stem = q
        .filename
        .as_deref()
        .map(file_stem_sanitized)
        .unwrap_or_else(|| file_stem_sanitized(&job.media_name));

    // Serve previously burned MP4 if requested at `/api/jobs/{id}/export/mp4`.
    if fmt_lower == "mp4" {
        let mp4_path = {
            let cfg = state.config.read().await;
            cfg.exports_dir().join(&id).join("burned.mp4")
        };
        if !mp4_path.is_file() {
            return Err(ApiError::not_found(
                "burned MP4 not generated yet; call POST /api/jobs/{id}/burn-in first",
            ));
        }
        let Ok(resp) = ServeFile::new(mp4_path).oneshot(req).await;
        let mut resp = resp.into_response();
        let disp = format!("attachment; filename=\"{base_stem}-bilingual.mp4\"");
        if let Ok(val) = HeaderValue::from_str(&disp) {
            resp.headers_mut().insert(header::CONTENT_DISPOSITION, val);
        }
        return Ok(resp);
    }

    let export_fmt = parse_export_format(&fmt_lower).ok_or_else(|| {
        ApiError::bad_request(format!(
            "unsupported export format '{format}'; expected ass, srt, vtt, json, or mp4"
        ))
    })?;

    let (cue_list, _rev) = state
        .db
        .get_job_cues(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("cues not available for job '{id}'")))?;

    let render_opts = RenderOptions {
        title: if job.title.trim().is_empty() {
            base_stem.clone()
        } else {
            job.title.clone()
        },
        source_lang: cue_list.source_lang.clone(),
        target_lang: cue_list.target_lang.clone(),
        layout: q.layout.unwrap_or(job.layout),
        romaji: q.romaji.unwrap_or(job.romaji),
        speakers: q.speakers.unwrap_or(false),
        style: RenderStyle::default(),
    };

    let content = render::render_format(&cue_list, export_fmt, &render_opts)?;
    let content_type = match export_fmt {
        ExportFormat::Ass => "text/plain; charset=utf-8",
        ExportFormat::Srt => "application/x-subrip; charset=utf-8",
        ExportFormat::Vtt => "text/vtt; charset=utf-8",
        ExportFormat::Json => "application/json; charset=utf-8",
        ExportFormat::AnkiTsv => "text/tab-separated-values; charset=utf-8",
    };
    let ext = export_fmt.as_str();
    let disp = format!("attachment; filename=\"{base_stem}.{ext}\"");

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    if let Ok(val) = HeaderValue::from_str(&disp) {
        headers.insert(header::CONTENT_DISPOSITION, val);
    }

    Ok((StatusCode::OK, headers, Body::from(content)).into_response())
}

#[derive(Debug, Default, Deserialize)]
struct BurnInRequest {
    layout: Option<RenderLayout>,
    romaji: Option<RomajiMode>,
    speakers: Option<bool>,
}

async fn handle_audio_preview(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> ApiResult<Json<Value>> {
    let job = state
        .db
        .get_job(&id)
        .await?
        .ok_or_else(|| ApiError::not_found("Job not found"))?;
    if job.media_kind != "video" || job.status != JobStatus::Done {
        return Err(ApiError::bad_request(
            "Preview requires a completed video job",
        ));
    }
    let cfg = state.config.read().await.clone();
    let input = validate_path_with_roots(&job.media_path, &cfg)?;
    let path = cfg.exports_dir().join(&job.id).join("preview.mp4");
    if !path.is_file() {
        let _permit = state
            .job_sem
            .acquire()
            .await
            .map_err(|_| GlossubError::Cancelled)?;
        media::prepare_audio_preview(&input, job.audio_track, &path).await?;
    }
    Ok(Json(json!({ "path": path })))
}

async fn handle_burn_in(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<BurnInRequest>>,
) -> ApiResult<Json<Value>> {
    let opts = body.map(|Json(b)| b).unwrap_or_default();
    let job = state
        .db
        .get_job(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("job '{id}' not found")))?;

    if job.media_kind != "video" || job.media_path.trim().is_empty() {
        return Err(ApiError::bad_request("Burn-in requires a video file."));
    }

    let (cue_list, _rev) = state
        .db
        .get_job_cues(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("cues not available for job '{id}'")))?;

    let exports_dir = {
        let cfg = state.config.read().await;
        cfg.exports_dir().join(&id)
    };
    tokio::fs::create_dir_all(&exports_dir)
        .await
        .map_err(GlossubError::from)?;

    let stem = file_stem_sanitized(&job.media_name);
    let render_opts = RenderOptions {
        title: if job.title.trim().is_empty() {
            stem.clone()
        } else {
            job.title.clone()
        },
        source_lang: cue_list.source_lang.clone(),
        target_lang: cue_list.target_lang.clone(),
        layout: opts.layout.unwrap_or(job.layout),
        romaji: opts.romaji.unwrap_or(job.romaji),
        speakers: opts.speakers.unwrap_or(false),
        style: RenderStyle::default(),
    };

    let ass_content = render::render_ass(&cue_list.cues, &render_opts);
    let ass_path = exports_dir.join("burnin.ass");
    render::write_atomic(&ass_path, &ass_content)?;

    let out_mp4 = exports_dir.join("burned.mp4");
    media::burn_in_ass_track(
        Path::new(&job.media_path),
        &ass_path,
        &out_mp4,
        job.audio_track,
    )
    .await?;

    let bytes = tokio::fs::metadata(&out_mp4)
        .await
        .map(|m| m.len())
        .unwrap_or(0);

    Ok(Json(json!({
        "ok": true,
        "output_path": out_mp4.to_string_lossy(),
        "filename": format!("{stem}-bilingual.mp4"),
        "bytes": bytes,
        "download_url": format!("/api/jobs/{id}/export/mp4"),
    })))
}

// ---------------------------------------------------------------------------
// On-Demand Contextual Word / Phrase Gloss (SQLite Cache + LLM Miss)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct GlossApiRequest {
    #[serde(alias = "cue_index")]
    cue_id: usize,
    surface: String,
    #[serde(default)]
    token_indices: Option<Vec<usize>>,
}

async fn handle_gloss(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<GlossApiRequest>,
) -> ApiResult<Json<GlossResponse>> {
    let surface = req.surface.trim();
    if surface.is_empty() {
        return Err(ApiError::bad_request("gloss surface cannot be empty"));
    }

    let job = state
        .db
        .get_job(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("job '{id}' not found")))?;

    let (cue_list, _rev) = state
        .db
        .get_job_cues(&id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("cues not found for job '{id}'")))?;

    let cue_pos = cue_list
        .cues
        .iter()
        .position(|c| c.id == req.cue_id)
        .ok_or_else(|| {
            ApiError::not_found(format!("cue {} not found in job '{id}'", req.cue_id))
        })?;
    let cue = &cue_list.cues[cue_pos];

    let cue_hash = {
        let mut h = Sha256::new();
        h.update(cue.text.as_bytes());
        h.update(b"|");
        h.update(cue.translation.as_bytes());
        hex::encode(h.finalize())
    };
    let cache_key = {
        let mut h = Sha256::new();
        h.update(id.as_bytes());
        h.update(b"|");
        h.update(req.cue_id.to_string().as_bytes());
        h.update(b"|");
        h.update(cue_list.source_lang.as_bytes());
        h.update(b"|");
        h.update(cue_list.target_lang.as_bytes());
        h.update(b"|");
        h.update(surface.to_lowercase().as_bytes());
        h.update(b"|");
        h.update(cue_hash.as_bytes());
        hex::encode(h.finalize())
    };

    if let Some(cached_gloss) = state.db.get_gloss_cache(&cache_key).await? {
        return Ok(Json(GlossResponse {
            cached: true,
            gloss: cached_gloss,
        }));
    }

    let cfg = state.config.read().await.clone();
    let provider_id = (!job.llm_provider.trim().is_empty()).then_some(job.llm_provider.as_str());
    let model_override = (!job.llm_model.trim().is_empty()).then_some(job.llm_model.as_str());
    let provider = providers::build_provider(&cfg, provider_id, model_override)?;

    let before = cue_pos.checked_sub(1).and_then(|i| cue_list.cues.get(i));
    let after = cue_list.cues.get(cue_pos + 1);
    let title = if job.title.trim().is_empty() {
        job.media_name.as_str()
    } else {
        job.title.as_str()
    };

    let (gloss, _usage, _model) = crate::pipeline::gloss::generate_gloss(
        provider.as_ref(),
        &GlossParams {
            cue,
            surface,
            token_indices: req.token_indices.as_deref(),
            source_lang: &cue_list.source_lang,
            target_lang: &cue_list.target_lang,
            title,
            bible: cue_list.show_bible.as_ref().or(job.show_bible.as_ref()),
            before,
            after,
            model: model_override.map(str::to_string),
            effort: Some("low".to_string()),
        },
    )
    .await?;

    state
        .db
        .put_gloss_cache(
            &cache_key,
            Some(&id),
            Some(req.cue_id),
            &cue_list.source_lang,
            &cue_list.target_lang,
            surface,
            &cue_hash,
            &gloss,
        )
        .await?;

    Ok(Json(GlossResponse {
        cached: false,
        gloss,
    }))
}

// ---------------------------------------------------------------------------
// Vocabulary CRUD & Anki TSV Export
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ListVocabQuery {
    q: Option<String>,
    lang: Option<String>,
    limit: Option<usize>,
}

async fn handle_list_vocab(
    State(state): State<AppState>,
    Query(q): Query<ListVocabQuery>,
) -> ApiResult<Json<Value>> {
    let entries = state
        .db
        .list_vocab(q.q, q.lang, q.limit.unwrap_or(500))
        .await?;
    let total = entries.len();
    Ok(Json(json!({
        "entries": entries,
        "total": total,
    })))
}

#[derive(Debug, Deserialize)]
struct CreateVocabPayload {
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default, alias = "cue_index")]
    cue_id: Option<usize>,
    #[serde(default)]
    source_lang: String,
    #[serde(default)]
    target_lang: String,
    #[serde(default)]
    gloss: Option<GlossExplanation>,
    // Optional flat fields supported alongside nested `gloss`
    #[serde(default, alias = "term")]
    surface: Option<String>,
    #[serde(default)]
    lemma: Option<String>,
    #[serde(default)]
    reading: Option<String>,
    #[serde(default)]
    pos: Option<String>,
    #[serde(default, alias = "translation")]
    contextual_meaning: Option<String>,
    #[serde(default)]
    literal_meaning: Option<String>,
    #[serde(default)]
    register: Option<String>,
    #[serde(default, alias = "notes")]
    grammar_note: Option<String>,
    #[serde(default, alias = "context_sentence")]
    context_src: String,
    #[serde(default, alias = "context_translation")]
    context_tgt: String,
    #[serde(default)]
    source_title: String,
    #[serde(default)]
    timestamp_sec: Option<f64>,
}

async fn handle_create_vocab(
    State(state): State<AppState>,
    Json(payload): Json<CreateVocabPayload>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let gloss = if let Some(g) = payload.gloss {
        g
    } else {
        let surface = payload
            .surface
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ApiError::bad_request("vocab surface/term is required"))?
            .to_string();
        let lemma = payload
            .lemma
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&surface)
            .to_string();
        let contextual_meaning = payload
            .contextual_meaning
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ApiError::bad_request("vocab contextual_meaning is required"))?
            .to_string();

        GlossExplanation {
            surface,
            lemma,
            reading: payload.reading.unwrap_or_default(),
            pos: payload.pos.unwrap_or_default(),
            contextual_meaning,
            literal_meaning: payload.literal_meaning.unwrap_or_default(),
            register: payload.register.unwrap_or_else(|| "neutral".to_string()),
            grammar_note: payload.grammar_note.unwrap_or_default(),
            example_src: String::new(),
            example_tgt: String::new(),
        }
    };

    if gloss.surface.trim().is_empty() || gloss.contextual_meaning.trim().is_empty() {
        return Err(ApiError::bad_request(
            "gloss surface and contextual_meaning are required",
        ));
    }

    let req = CreateVocabRequest {
        job_id: payload.job_id,
        cue_id: payload.cue_id,
        source_lang: if payload.source_lang.trim().is_empty() {
            "auto".to_string()
        } else {
            payload.source_lang
        },
        target_lang: if payload.target_lang.trim().is_empty() {
            "en".to_string()
        } else {
            payload.target_lang
        },
        gloss,
        context_src: payload.context_src,
        context_tgt: payload.context_tgt,
        source_title: payload.source_title,
        timestamp_sec: payload.timestamp_sec,
    };

    let entry = state.db.create_vocab(&req).await?;
    Ok((StatusCode::CREATED, Json(json!({ "entry": entry }))))
}

async fn handle_delete_vocab(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<i64>,
) -> ApiResult<Json<Value>> {
    let deleted = state.db.delete_vocab(id).await?;
    if !deleted {
        return Err(ApiError::not_found(format!("vocab entry {id} not found")));
    }
    Ok(Json(json!({ "deleted": true })))
}

#[derive(Debug, Deserialize)]
struct ExportVocabQuery {
    lang: Option<String>,
}

async fn handle_export_vocab_tsv(
    State(state): State<AppState>,
    Query(q): Query<ExportVocabQuery>,
) -> ApiResult<Response> {
    let entries = state.db.export_vocab_all(q.lang).await?;
    let tsv = render::render_anki_tsv(&entries);

    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/tab-separated-values; charset=utf-8"),
    );
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_static("attachment; filename=\"glossub-anki-deck.tsv\""),
    );
    Ok((StatusCode::OK, headers, Body::from(tsv)).into_response())
}

// ---------------------------------------------------------------------------
// Integration Tests (`tower::ServiceExt::oneshot`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        db::Database,
        models::{AlignmentGroup, Cue, CueList, Job, JobStage, JobStatus, ProviderKind},
    };
    use axum::body::to_bytes;

    #[tokio::test]
    async fn missing_model_rejected_before_creating_a_job() {
        let (app, state, tmp) = test_app().await;
        let path = tmp.path().join("input.mp4");
        std::fs::write(&path, b"test input").unwrap();
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/jobs")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({"path":path,"source_lang":"en","target_lang":"es",
                "llm_provider":"openai","whisper_model":"tiny"})
                .to_string(),
            ))
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        let status = res.status();
        let body = read_json(res).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["model_id"], "tiny");
        assert_eq!(body["code"], "model_required");
        assert!(state.db.list_jobs(None, 10).await.unwrap().is_empty());
    }

    async fn test_app() -> (Router, AppState, tempfile::TempDir) {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut cfg = AppConfig {
            data_dir: Some(tmp.path().to_path_buf()),
            ..Default::default()
        };
        cfg.server.allowed_roots = vec![tmp.path().to_path_buf()];
        // Hermetic provider config so /api/doctor never stalls on network/missing tools.
        for p in &mut cfg.providers {
            if p.kind.is_cli() {
                p.binary_path = Some("/nonexistent/glossub-test-cli".to_string());
            } else if p.kind == ProviderKind::OpenAiCompat {
                p.base_url = Some("http://127.0.0.1:1/v1".to_string());
            } else {
                p.api_key_env = Some("GLOSSUB_TEST_UNSET_API_KEY".to_string());
            }
        }
        cfg.api_keys
            .insert("openai".to_string(), "test-placeholder-010".to_string());

        let db = Database::open_in_memory().expect("in-memory sqlite");
        let state = AppState::new(cfg, db).await.expect("app state");
        let router = build_router(state.clone());
        (router, state, tmp)
    }

    async fn seed_completed_job(state: &AppState) -> String {
        let now = Utc::now();
        let job_id = "ficticio0005".to_string();
        let job = Job {
            id: job_id.clone(),
            identity: "marca-fict-006".to_string(),
            media_path: "/tmp/demo.mp4".to_string(),
            media_name: "japanese-sample-32s.mp4".to_string(),
            media_kind: "video".to_string(),
            media_sha256: "deadbeef".to_string(),
            subtitle_path: None,
            subtitle_track: None,
            audio_track: 0,
            source_lang: Some("ja".to_string()),
            target_lang: "en".to_string(),
            title: "Sample Demo".to_string(),
            layout: RenderLayout::Aligned,
            romaji: RomajiMode::Extra,
            align: true,
            study_notes: true,
            formats: vec!["ass".to_string(), "srt".to_string()],
            whisper_model: "large-v3-turbo-q5_0".to_string(),
            llm_provider: "openai".to_string(),
            llm_model: "gpt-4.1-mini".to_string(),
            status: JobStatus::Done,
            stage: JobStage::Done,
            progress: 1.0,
            message: "Completed".to_string(),
            error: None,
            hint: None,
            show_bible: None,
            outputs: vec![],
            cues_count: 1,
            batch_done: 1,
            batch_total: 1,
            revision: 0,
            created_at: now,
            updated_at: now,
        };
        state.db.create_job(&job).await.expect("create job");

        let mut cue_list = CueList::new(
            "ja",
            "en",
            vec![Cue {
                id: 0,
                start: 1.0,
                end: 4.5,
                text: "こんにちは".to_string(),
                translation: "Hello there".to_string(),
                reading: Some("Konnichiwa".to_string()),
                reading_spans: vec![ReadingSpan {
                    text: "konnichiwa".to_string(),
                    start: 0,
                    end: 5,
                    space: false,
                    uncertain: false,
                }],
                words: vec![],
                lexical_tokens: vec!["こんにちは".to_string()],
                groups: vec![AlignmentGroup {
                    color: 0,
                    src: vec![0],
                    tgt: "Hello".to_string(),
                    tgt_start: Some(0),
                    tgt_end: Some(5),
                }],
                alignment_coverage: Some(1.0),
                note: None,
                speaker: None,
                sentence_id: Some(0),
                flags: vec![],
            }],
        );
        cue_list.media_duration_sec = Some(10.0);
        state
            .db
            .complete_job(&job_id, &cue_list, &[])
            .await
            .expect("complete job");
        job_id
    }

    async fn read_json(resp: Response) -> Value {
        let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        serde_json::from_slice(&bytes).expect("valid JSON response")
    }

    #[tokio::test]
    async fn spa_root_health_and_doctor_work() {
        let (app, _state, _tmp) = test_app().await;

        // GET / serves embedded index.html with strict CSP
        let res = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let csp = res
            .headers()
            .get("content-security-policy")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(csp.contains("default-src 'self'"));
        let html = String::from_utf8(
            to_bytes(res.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(html.contains("glosSub"));

        // GET /api/health
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let health = read_json(res).await;
        assert_eq!(health["ok"], true);
        assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));

        // GET /api/doctor
        let res = app
            .oneshot(
                Request::builder()
                    .uri("/api/doctor")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let doc = read_json(res).await;
        assert!(doc["cpu_cores"].as_u64().unwrap_or(0) >= 1);
        assert!(doc["recommended_whisper_model"].as_str().is_some());
        assert!(doc["detected_clis"].is_array());
    }

    #[tokio::test]
    async fn config_redacts_api_keys_and_preserves_untouched_keys_on_put() {
        let (app, state, _tmp) = test_app().await;

        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/config")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body_bytes = to_bytes(res.into_body(), 1024 * 1024).await.unwrap();
        let body_str = String::from_utf8_lossy(&body_bytes);
        assert!(
            !body_str.contains("test-placeholder-010"),
            "raw API key must NEVER appear in GET /api/config"
        );
        let json_val: Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(json_val["api_keys_set"]["openai"], true);

        // PUT /api/config updating defaults must preserve untouched openai key!
        let put_req = Request::builder()
            .method(Method::PUT)
            .uri("/api/config")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "defaults": { "target_lang": "es" },
                    "api_key_override": { "provider_id": "anthropic", "api_key": "test-placeholder-011" }
                })
                .to_string(),
            ))
            .unwrap();
        let put_res = app.clone().oneshot(put_req).await.unwrap();
        assert_eq!(put_res.status(), StatusCode::OK);
        let put_str =
            String::from_utf8_lossy(&to_bytes(put_res.into_body(), 1024 * 1024).await.unwrap())
                .to_string();
        assert!(!put_str.contains("test-placeholder-010"));
        assert!(!put_str.contains("test-placeholder-011"));

        // Verify both keys remain intact in memory.
        let cfg = state.config.read().await;
        assert_eq!(
            cfg.api_keys.get("openai").map(String::as_str),
            Some("test-placeholder-010")
        );
        assert_eq!(
            cfg.api_keys.get("anthropic").map(String::as_str),
            Some("test-placeholder-011")
        );
        assert_eq!(cfg.translation.default_target_lang, "es");
    }

    #[tokio::test]
    async fn cross_origin_mutating_request_is_blocked() {
        let (app, _state, _tmp) = test_app().await;
        let req = Request::builder()
            .method(Method::PUT)
            .uri("/api/config")
            .header(header::HOST, "127.0.0.1:3456")
            .header(header::ORIGIN, "https://evil.example")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{}"))
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn vocab_crud_fts5_search_and_anki_tsv_export() {
        let (app, _state, _tmp) = test_app().await;

        // Create vocab card
        let create_req = Request::builder()
            .method(Method::POST)
            .uri("/api/vocab")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "source_lang": "ja",
                    "target_lang": "en",
                    "gloss": {
                        "surface": "知っていますか",
                        "lemma": "知る",
                        "reading": "shitte imasu ka",
                        "pos": "verb",
                        "contextual_meaning": "do you know?",
                        "literal_meaning": "are you in a state of knowing?",
                        "register": "polite",
                        "grammar_note": "Resultant state with te-iru",
                        "example_src": "それを知っていますか。",
                        "example_tgt": "Do you know that?"
                    },
                    "context_src": "意味知っていますか",
                    "context_tgt": "Do you know the meaning?",
                    "source_title": "Sample JP",
                    "timestamp_sec": 3.5
                })
                .to_string(),
            ))
            .unwrap();
        let create_res = app.clone().oneshot(create_req).await.unwrap();
        assert_eq!(create_res.status(), StatusCode::CREATED);
        let created = read_json(create_res).await;
        let vocab_id = created["entry"]["id"].as_i64().unwrap();
        assert!(vocab_id > 0);

        // Search via FTS5
        let list_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/vocab?q=Resultant&lang=ja")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list_res.status(), StatusCode::OK);
        let list_json = read_json(list_res).await;
        assert_eq!(list_json["total"], 1);
        assert_eq!(list_json["entries"][0]["lemma"], "知る");

        // Export Anki TSV
        let tsv_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/vocab/export.tsv")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tsv_res.status(), StatusCode::OK);
        let ct = tsv_res
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(ct.contains("text/tab-separated-values"));
        let tsv_body = String::from_utf8(
            to_bytes(tsv_res.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(tsv_body.contains("#separator:tab"));
        assert!(tsv_body.contains("知っていますか\tshitte imasu ka\tdo you know?"));

        // Delete vocab card
        let del_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri(format!("/api/vocab/{vocab_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_res.status(), StatusCode::OK);

        // Verify empty after delete
        let list_after = app
            .oneshot(
                Request::builder()
                    .uri("/api/vocab")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let after_json = read_json(list_after).await;
        assert_eq!(after_json["total"], 0);
    }

    #[tokio::test]
    async fn cues_optimistic_locking_409_conflict_and_export_formats() {
        let (app, state, _tmp) = test_app().await;
        let job_id = seed_completed_job(&state).await;

        // GET cues verifies both `src_word_idx`/`tgt_text` (api.mjs) and `src`/`tgt`
        let cues_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/jobs/{job_id}/cues"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cues_res.status(), StatusCode::OK);
        let cues_json = read_json(cues_res).await;
        assert_eq!(cues_json["revision"], 0);
        assert_eq!(
            cues_json["cues"][0]["groups"][0]["src_word_idx"],
            json!([0])
        );
        assert_eq!(cues_json["cues"][0]["groups"][0]["tgt_text"], "Hello");

        // Valid PUT at revision 0 -> bumps to 1 and invalidates edited cue's stale groups
        let ok_put = Request::builder()
            .method(Method::PUT)
            .uri(format!("/api/jobs/{job_id}/cues"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "revision": 0,
                    "cues": [{
                        "id": 0,
                        "start": 1.0,
                        "end": 4.5,
                        "text": "こんにちは",
                        "translation": "Hi there!"
                    }]
                })
                .to_string(),
            ))
            .unwrap();
        let ok_res = app.clone().oneshot(ok_put).await.unwrap();
        assert_eq!(ok_res.status(), StatusCode::OK);
        let ok_json = read_json(ok_res).await;
        assert_eq!(ok_json["revision"], 1);
        assert!(ok_json["cues"][0]["groups"].as_array().unwrap().is_empty());

        // Stale PUT at revision 0 -> 409 Conflict with current_revision = 1
        let conflict_put = Request::builder()
            .method(Method::PUT)
            .uri(format!("/api/jobs/{job_id}/cues"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "revision": 0,
                    "cues": [{
                        "id": 0,
                        "start": 1.0,
                        "end": 4.5,
                        "text": "こんにちは",
                        "translation": "Stale edit"
                    }]
                })
                .to_string(),
            ))
            .unwrap();
        let conflict_res = app.clone().oneshot(conflict_put).await.unwrap();
        assert_eq!(conflict_res.status(), StatusCode::CONFLICT);
        let conflict_json = read_json(conflict_res).await;
        assert_eq!(conflict_json["current_revision"], 1);

        // Export in all 4 formats: ass, srt, vtt, json
        for (fmt, expected_snippet) in [
            ("ass", "[Script Info]"),
            ("srt", "00:00:01,000 --> 00:00:04,500"),
            ("vtt", "WEBVTT"),
            ("json", "\"Hi there!\""),
        ] {
            let exp_res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!(
                            "/api/jobs/{job_id}/export/{fmt}?layout=aligned&romaji=extra"
                        ))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(exp_res.status(), StatusCode::OK, "export {fmt} failed");
            let text = String::from_utf8(
                to_bytes(exp_res.into_body(), 1024 * 1024)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            assert!(
                text.contains(expected_snippet),
                "export {fmt} missing expected snippet '{expected_snippet}'"
            );
        }
    }

    #[tokio::test]
    async fn streaming_upload_range_media_and_path_traversal_guard() {
        let (app, _state, _tmp) = test_app().await;

        // Raw binary upload via POST /api/uploads?filename=...
        let payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        let up_req = Request::builder()
            .method(Method::POST)
            .uri("/api/uploads?filename=sample.mp4")
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .body(Body::from(payload.as_slice()))
            .unwrap();
        let up_res = app.clone().oneshot(up_req).await.unwrap();
        assert_eq!(up_res.status(), StatusCode::CREATED);
        let up_json = read_json(up_res).await;
        let uploaded_path = up_json["path"].as_str().unwrap().to_string();
        assert_eq!(up_json["size_bytes"], payload.len() as u64);
        assert_eq!(up_json["kind"], "video");

        // RFC 9110 Range request -> 206 Partial Content
        let encoded = percent_encoding::utf8_percent_encode(
            &uploaded_path,
            percent_encoding::NON_ALPHANUMERIC,
        );
        let range_req = Request::builder()
            .uri(format!("/api/media?path={encoded}"))
            .header(header::RANGE, "bytes=0-9")
            .body(Body::empty())
            .unwrap();
        let range_res = app.clone().oneshot(range_req).await.unwrap();
        assert_eq!(range_res.status(), StatusCode::PARTIAL_CONTENT);
        assert!(range_res.headers().contains_key(header::CONTENT_RANGE));
        let slice = to_bytes(range_res.into_body(), 1024).await.unwrap();
        assert_eq!(slice.as_ref(), b"0123456789");

        // Use an existing file outside allowed_roots on every platform.
        let outside = tempfile::NamedTempFile::new().unwrap();
        let outside_path = outside.path().to_string_lossy();
        let encoded = percent_encoding::utf8_percent_encode(
            &outside_path,
            percent_encoding::NON_ALPHANUMERIC,
        );
        let bad_req = Request::builder()
            .uri(format!("/api/media?path={encoded}"))
            .body(Body::empty())
            .unwrap();
        let bad_res = app.oneshot(bad_req).await.unwrap();
        assert_eq!(bad_res.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn sse_job_events_replays_snapshot_and_done_for_completed_job() {
        let (app, state, _tmp) = test_app().await;
        let job_id = seed_completed_job(&state).await;

        let res = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/jobs/{job_id}/events"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let ct = res
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(ct.contains("text/event-stream"));
        let body = String::from_utf8(
            to_bytes(res.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(body.contains("event: snapshot"));
        assert!(body.contains("event: done"));
    }

    #[tokio::test]
    async fn server_job_and_retry_complete_without_writer_deadlock() {
        // Spin up a local mock OpenAI Chat Completions server for hermetic end-to-end execution.
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let content = json!({
                    "items": [
                        {
                            "i": 0,
                            "t": "Hello",
                            "g": [{ "s": [0], "t": "Hello" }],
                            "n": null
                        },
                        {
                            "i": 1,
                            "t": "Thank you",
                            "g": [{ "s": [0], "t": "Thank you" }],
                            "n": null
                        }
                    ]
                })
                .to_string();
                Json(json!({
                    "id": "chatcmpl-mock",
                    "model": "gpt-4.1-mini",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": content },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": 25,
                        "completion_tokens": 20,
                        "total_tokens": 45
                    }
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock llm");
        let mock_addr = listener.local_addr().unwrap();
        let mock_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let (app, state, tmp) = test_app().await;
        {
            let mut cfg = state.config.write().await;
            cfg.translation.enable_show_bible = false;
            cfg.translation.two_pass_mode = false;
            if let Some(p) = cfg.providers.iter_mut().find(|p| p.id == "openai") {
                p.base_url = Some(format!("http://{mock_addr}/v1"));
            }
        }

        // Write a tiny 2-cue Japanese SRT so the job takes the zero-ASR path.
        let srt_path = tmp.path().join("demo.srt");
        std::fs::write(
            &srt_path,
            "1\n00:00:00,500 --> 00:00:02,000\nこんにちは\n\n2\n00:00:02,500 --> 00:00:04,500\nありがとう\n",
        )
        .expect("write srt");

        // 1. Submit POST /api/jobs
        let create_req = Request::builder()
            .method(Method::POST)
            .uri("/api/jobs")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "path": srt_path.to_string_lossy(),
                    "source_lang": "ja",
                    "target_lang": "en",
                    "layout": "aligned",
                    "romaji": "extra",
                    "align": true,
                    "study_notes": false,
                    "formats": ["ass", "srt", "vtt", "json"],
                    "llm_provider": "openai",
                    "llm_model": "gpt-4.1-mini"
                })
                .to_string(),
            ))
            .unwrap();
        let create_res = app.clone().oneshot(create_req).await.unwrap();
        assert_eq!(create_res.status(), StatusCode::ACCEPTED);
        let created = read_json(create_res).await;
        let job_id = created["job_id"].as_str().unwrap().to_string();

        // 2. Poll until JobStatus::Done (would hang forever if db_tx writer deadlocked!)
        let deadline = Instant::now() + Duration::from_secs(10);
        let final_job = loop {
            let res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/api/jobs/{job_id}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            let j = read_json(res).await;
            let status = j["status"].as_str().unwrap_or("");
            if status == "done" {
                break j;
            }
            assert_ne!(status, "error", "job failed unexpectedly: {j}");
            assert!(
                Instant::now() < deadline,
                "timed out waiting for job to reach done (stuck at {j})"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        };

        assert_eq!(final_job["stage"], "done");
        assert_eq!(final_job["cues_count"], 2);
        assert_eq!(final_job["outputs"].as_array().unwrap().len(), 4);

        // 3. Verify GET /api/jobs/{id}/cues is immediately readable with translations & groups
        let cues_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/jobs/{job_id}/cues"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cues_res.status(), StatusCode::OK);
        let cues_json = read_json(cues_res).await;
        assert_eq!(cues_json["cues"].as_array().unwrap().len(), 2);
        assert_eq!(cues_json["cues"][0]["translation"], "Hello");
        assert_eq!(cues_json["cues"][1]["translation"], "Thank you");
        assert!(
            !cues_json["cues"][0]["groups"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        // 4. Verify POST /api/jobs/{id}/retry also completes cleanly reusing checkpoints
        let retry_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri(format!("/api/jobs/{job_id}/retry"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(retry_res.status(), StatusCode::ACCEPTED);

        let retry_deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!("/api/jobs/{job_id}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let j = read_json(res).await;
            let status = j["status"].as_str().unwrap_or("");
            if status == "done" {
                assert_eq!(j["cues_count"], 2);
                break;
            }
            assert_ne!(status, "error", "retry failed unexpectedly: {j}");
            assert!(
                Instant::now() < retry_deadline,
                "timed out waiting for retried job to reach done (stuck at {j})"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        mock_handle.abort();
    }
}
