use crate::{
    error::Result,
    models::{ProviderConfig, ProviderKind, RenderLayout, RomajiMode, WhisperBackendKind},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    /// Allowed filesystem roots for `/api/browse` and `/api/media` (default: user home dir).
    #[serde(default = "default_allowed_roots")]
    pub allowed_roots: Vec<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            allowed_roots: default_allowed_roots(),
        }
    }
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    3456
}

fn default_allowed_roots() -> Vec<PathBuf> {
    if let Some(home) = dirs::home_dir() {
        vec![home]
    } else {
        vec![PathBuf::from(".")]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhisperConfig {
    #[serde(default)]
    pub backend: WhisperBackendKind,
    #[serde(default = "default_whisper_model")]
    pub default_model: String,
    /// Unload Whisper weights from unified memory/VRAM after this many idle seconds.
    #[serde(default = "default_idle_unload_secs")]
    pub idle_unload_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cli_binary_path: Option<PathBuf>,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            backend: WhisperBackendKind::Builtin,
            default_model: default_whisper_model(),
            idle_unload_secs: default_idle_unload_secs(),
            threads: None,
            cli_binary_path: None,
        }
    }
}

fn default_whisper_model() -> String {
    "large-v3-turbo-q5_0".to_string()
}

fn default_idle_unload_secs() -> u64 {
    60
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranslationConfig {
    #[serde(default = "default_source_lang")]
    pub default_source_lang: String,
    #[serde(default = "default_target_lang")]
    pub default_target_lang: String,
    #[serde(default = "default_provider_id")]
    pub default_provider_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_context_window")]
    pub context_window: usize,
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    /// Force 2-pass translate + align (recommended for small local Ollama models < 14B).
    #[serde(default)]
    pub two_pass_mode: bool,
    #[serde(default = "default_true")]
    pub enable_show_bible: bool,
    #[serde(default = "default_true")]
    pub align: bool,
    #[serde(default)]
    pub romaji: RomajiMode,
    #[serde(default = "default_true")]
    pub study_notes: bool,
    #[serde(default)]
    pub default_layout: RenderLayout,
    #[serde(default = "default_formats")]
    pub formats: Vec<String>,
}

impl Default for TranslationConfig {
    fn default() -> Self {
        Self {
            default_source_lang: default_source_lang(),
            default_target_lang: default_target_lang(),
            default_provider_id: default_provider_id(),
            default_model: None,
            batch_size: default_batch_size(),
            context_window: default_context_window(),
            concurrency: default_concurrency(),
            two_pass_mode: false,
            enable_show_bible: true,
            align: true,
            romaji: RomajiMode::Replace,
            study_notes: true,
            default_layout: RenderLayout::Stacked,
            formats: default_formats(),
        }
    }
}

fn default_source_lang() -> String {
    "auto".to_string()
}

fn default_target_lang() -> String {
    "en".to_string()
}

fn default_provider_id() -> String {
    "auto".to_string()
}

fn default_batch_size() -> usize {
    25
}

fn default_context_window() -> usize {
    6
}

fn default_concurrency() -> usize {
    2
}

fn default_true() -> bool {
    true
}

fn default_formats() -> Vec<String> {
    vec!["ass".to_string(), "srt".to_string()]
}

/// Top-level persisted GlosSub local configuration (`~/.glossub/config.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub data_dir: Option<PathBuf>,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub whisper: WhisperConfig,
    #[serde(default)]
    pub translation: TranslationConfig,
    #[serde(default = "default_providers")]
    pub providers: Vec<ProviderConfig>,
    /// Optional locally saved API keys (stored in `0600` config.toml; NEVER returned by HTTP API).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub api_keys: BTreeMap<String, String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            data_dir: None,
            server: ServerConfig::default(),
            whisper: WhisperConfig::default(),
            translation: TranslationConfig::default(),
            providers: default_providers(),
            api_keys: BTreeMap::new(),
        }
    }
}

pub fn default_providers() -> Vec<ProviderConfig> {
    vec![
        ProviderConfig {
            id: "codex".to_string(),
            kind: ProviderKind::CodexCli,
            display_name: "OpenAI Codex CLI (ChatGPT Subscription)".to_string(),
            enabled: true,
            model: None,
            base_url: None,
            api_key_env: None,
            binary_path: None,
            effort: Some("low".to_string()),
            max_concurrency: 1,
            timeout_secs: 180,
            extra_args: vec![],
        },
        ProviderConfig {
            id: "agy".to_string(),
            kind: ProviderKind::AgyCli,
            display_name: "Antigravity CLI (Google Subscription)".to_string(),
            enabled: true,
            model: Some("gemini-4-hydrogen-medium".to_string()),
            base_url: None,
            api_key_env: None,
            binary_path: None,
            effort: None,
            max_concurrency: 1,
            timeout_secs: 180,
            extra_args: vec![],
        },
        ProviderConfig {
            id: "claude".to_string(),
            kind: ProviderKind::ClaudeCli,
            display_name: "Claude Code CLI".to_string(),
            enabled: true,
            model: Some("sonnet".to_string()),
            base_url: None,
            api_key_env: None,
            binary_path: None,
            effort: None,
            max_concurrency: 1,
            timeout_secs: 180,
            extra_args: vec![],
        },
        ProviderConfig {
            id: "gemini".to_string(),
            kind: ProviderKind::GeminiCli,
            display_name: "Gemini CLI".to_string(),
            enabled: true,
            model: Some("gemini-2.5-flash".to_string()),
            base_url: None,
            api_key_env: None,
            binary_path: None,
            effort: None,
            max_concurrency: 1,
            timeout_secs: 180,
            extra_args: vec![],
        },
        ProviderConfig {
            id: "openai".to_string(),
            kind: ProviderKind::OpenAiApi,
            display_name: "OpenAI API".to_string(),
            enabled: true,
            model: Some("gpt-4.1-mini".to_string()),
            base_url: Some("https://api.openai.com/v1".to_string()),
            api_key_env: Some("OPENAI_API_KEY".to_string()),
            binary_path: None,
            effort: None,
            max_concurrency: 3,
            timeout_secs: 120,
            extra_args: vec![],
        },
        ProviderConfig {
            id: "anthropic".to_string(),
            kind: ProviderKind::AnthropicApi,
            display_name: "Anthropic API".to_string(),
            enabled: true,
            model: Some("claude-sonnet-4-5".to_string()),
            base_url: Some("https://api.anthropic.com".to_string()),
            api_key_env: Some("ANTHROPIC_API_KEY".to_string()),
            binary_path: None,
            effort: None,
            max_concurrency: 3,
            timeout_secs: 120,
            extra_args: vec![],
        },
        ProviderConfig {
            id: "gemini-api".to_string(),
            kind: ProviderKind::GeminiApi,
            display_name: "Google Gemini API".to_string(),
            enabled: true,
            model: Some("gemini-2.5-flash".to_string()),
            base_url: Some("https://generativelanguage.googleapis.com".to_string()),
            api_key_env: Some("GEMINI_API_KEY".to_string()),
            binary_path: None,
            effort: None,
            max_concurrency: 3,
            timeout_secs: 120,
            extra_args: vec![],
        },
        ProviderConfig {
            id: "ollama".to_string(),
            kind: ProviderKind::OpenAiCompat,
            display_name: "Ollama / OpenAI-Compatible Local".to_string(),
            enabled: true,
            model: Some("qwen2.5:14b".to_string()),
            base_url: Some("http://127.0.0.1:11434/v1".to_string()),
            api_key_env: None,
            binary_path: None,
            effort: None,
            max_concurrency: 1,
            timeout_secs: 240,
            extra_args: vec![],
        },
    ]
}

impl AppConfig {
    /// Resolves the root GlosSub data directory (`GLOSSUB_HOME` env → `~/.glossub`).
    pub fn resolve_data_dir(&self) -> PathBuf {
        if let Some(dir) = &self.data_dir {
            return dir.clone();
        }
        Self::default_data_dir()
    }

    pub fn default_data_dir() -> PathBuf {
        if let Ok(env_dir) = std::env::var("GLOSSUB_HOME")
            && !env_dir.trim().is_empty()
        {
            return PathBuf::from(env_dir);
        }
        if cfg!(windows) {
            dirs::data_local_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join("glossub")
        } else {
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".glossub")
        }
    }

    pub fn config_path(data_dir: &Path) -> PathBuf {
        data_dir.join("config.toml")
    }

    pub fn db_path(&self) -> PathBuf {
        self.resolve_data_dir().join("glossub.sqlite")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.resolve_data_dir().join("models")
    }

    pub fn uploads_dir(&self) -> PathBuf {
        self.resolve_data_dir().join("uploads")
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.resolve_data_dir().join("cache")
    }

    pub fn exports_dir(&self) -> PathBuf {
        self.resolve_data_dir().join("exports")
    }

    /// Creates the local directory tree if missing.
    pub fn ensure_dirs(&self) -> Result<()> {
        for dir in [
            self.resolve_data_dir(),
            self.models_dir(),
            self.uploads_dir(),
            self.cache_dir(),
            self.exports_dir(),
        ] {
            std::fs::create_dir_all(dir)?;
        }
        Ok(())
    }

    /// Loads config from `<data_dir>/config.toml`, falling back to defaults if absent.
    pub fn load() -> Result<Self> {
        let data_dir = Self::default_data_dir();
        let path = Self::config_path(&data_dir);
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(&path)?;
        let cfg: Self = toml::from_str(&raw)?;
        Ok(cfg)
    }

    /// Atomically writes config to `<data_dir>/config.toml` with `0600` permissions on Unix.
    pub fn save(&self) -> Result<()> {
        let data_dir = self.resolve_data_dir();
        std::fs::create_dir_all(&data_dir)?;
        let path = Self::config_path(&data_dir);
        let tmp = path.with_extension("toml.tmp");
        let serialized = toml::to_string_pretty(self)?;
        std::fs::write(&tmp, serialized)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn provider_by_id(&self, id: &str) -> Option<&ProviderConfig> {
        self.providers.iter().find(|p| p.id == id)
    }

    /// Resolves an API key for a provider: saved local key first, then env var.
    pub fn resolve_api_key(&self, provider_id: &str) -> Option<String> {
        if let Some(k) = self.api_keys.get(provider_id)
            && !k.trim().is_empty()
        {
            return Some(k.clone());
        }
        if let Some(env_name) = self
            .provider_by_id(provider_id)
            .and_then(|p| p.api_key_env.as_deref())
            && let Ok(val) = std::env::var(env_name)
            && !val.trim().is_empty()
        {
            return Some(val);
        }
        None
    }

    /// Returns a clone with all secret API keys stripped (safe for CLI print / HTTP API).
    pub fn redacted(&self) -> Self {
        let mut copy = self.clone();
        copy.api_keys.clear();
        copy
    }
}
