use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Serialize;
use thiserror::Error;

/// Unified application error type for GlosSub.
#[derive(Debug, Error)]
pub enum GlossubError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("database error: {0}")]
    Database(#[from] rusqlite::Error),

    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("TOML parse error: {0}")]
    TomlDe(#[from] toml::de::Error),

    #[error("TOML write error: {0}")]
    TomlSer(#[from] toml::ser::Error),

    #[error("ffmpeg error: {message}")]
    Ffmpeg {
        message: String,
        stderr: Option<String>,
    },

    #[error("whisper error: {0}")]
    Whisper(String),

    #[error("AI provider '{provider}' error: {message}")]
    Provider {
        provider: String,
        message: String,
        retryable: bool,
    },

    #[error("subtitle parse error: {0}")]
    SubtitleParse(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("invalid request: {0}")]
    BadRequest(String),

    #[error("operation cancelled")]
    Cancelled,

    #[error("internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, GlossubError>;

#[derive(Debug, Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    code: &'static str,
    message: String,
    retryable: bool,
}

impl GlossubError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) | Self::SubtitleParse(_) | Self::Config(_) => {
                StatusCode::BAD_REQUEST
            }
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Cancelled => StatusCode::CONFLICT,
            Self::Provider {
                retryable: true, ..
            } => StatusCode::SERVICE_UNAVAILABLE,
            Self::Provider {
                retryable: false, ..
            } => StatusCode::BAD_GATEWAY,
            Self::Whisper(_) | Self::Ffmpeg { .. } => StatusCode::UNPROCESSABLE_ENTITY,
            Self::Io(_)
            | Self::Database(_)
            | Self::Http(_)
            | Self::Json(_)
            | Self::TomlDe(_)
            | Self::TomlSer(_)
            | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::Config(_) => "config_error",
            Self::Io(_) => "io_error",
            Self::Database(_) => "database_error",
            Self::Http(_) => "http_error",
            Self::Json(_) => "json_error",
            Self::TomlDe(_) | Self::TomlSer(_) => "toml_error",
            Self::Ffmpeg { .. } => "ffmpeg_error",
            Self::Whisper(_) => "whisper_error",
            Self::Provider { .. } => "provider_error",
            Self::SubtitleParse(_) => "subtitle_parse_error",
            Self::NotFound(_) => "not_found",
            Self::BadRequest(_) => "bad_request",
            Self::Cancelled => "cancelled",
            Self::Internal(_) => "internal_error",
        }
    }

    /// A smaller batch cannot recover from an account-wide spending limit.
    pub fn is_spend_limit(&self) -> bool {
        let Self::Provider { message, .. } = self else {
            return false;
        };
        let text = message.to_ascii_lowercase();
        [
            "spend cap",
            "spending limit",
            "insufficient_quota",
            "billing_hard_limit_reached",
        ]
        .iter()
        .any(|marker| text.contains(marker))
    }

    pub fn is_retryable(&self) -> bool {
        if self.is_spend_limit() {
            return false;
        }
        match self {
            Self::Provider { retryable, .. } => *retryable,
            Self::Http(err) => err.is_timeout() || err.is_connect(),
            _ => false,
        }
    }
}

impl IntoResponse for GlossubError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let body = ErrorEnvelope {
            error: ErrorBody {
                code: self.code(),
                message: self.to_string(),
                retryable: self.is_retryable(),
            },
        };
        (status, Json(body)).into_response()
    }
}
