//! Unified async LLM provider layer: subscription CLIs (`codex`, `claude`, `agy`, `gemini`)
//! and direct HTTP/2 APIs (`openai-api`, `anthropic-api`, `gemini-api`, `openai-compat`/Ollama).

pub mod cli;
pub mod http;
pub mod json_util;

use crate::{
    config::AppConfig,
    error::{GlossubError, Result},
    models::{DetectedCli, ProviderConfig, ProviderKind},
    providers::{
        cli::{
            AgyCliProvider, ClaudeCliProvider, CodexCliProvider, GeminiCliProvider, resolve_binary,
        },
        http::{AnthropicApiProvider, GeminiApiProvider, OpenAiApiProvider, OpenAiCompatProvider},
        json_util::truncate_chars,
    },
};
use futures_util::future::join_all;
use serde::de::DeserializeOwned;
use std::{future::Future, sync::Arc, time::Duration};

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LlmUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub thinking_tokens: u64,
    pub cache_read_tokens: u64,
    pub total_tokens: u64,
}

impl LlmUsage {
    /// Accumulates another call's token counts into `self`.
    pub fn accumulate(&mut self, other: &Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.thinking_tokens = self.thinking_tokens.saturating_add(other.thinking_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.total_tokens = self.total_tokens.saturating_add(other.total_tokens);
    }
}

#[derive(Debug, Clone)]
pub struct StructuredRequest {
    pub system: String,
    pub user: String,
    pub schema: serde_json::Value,
    pub schema_name: String,
    pub model: Option<String>,
    pub effort: Option<String>,
    pub max_tokens: Option<u32>,
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct RawJsonResponse {
    pub value: serde_json::Value,
    pub raw_text: String,
    pub usage: LlmUsage,
    pub model_used: String,
    /// True ONLY when the provider/CLI response explicitly reported the served model name.
    pub model_verified: bool,
}

#[async_trait::async_trait]
pub trait LlmProvider: Send + Sync {
    fn id(&self) -> &str;
    fn kind(&self) -> crate::models::ProviderKind;
    fn default_model(&self) -> &str;
    fn recommended_concurrency(&self) -> usize;
    fn prefers_two_pass(&self) -> bool {
        false
    }
    async fn check_health(&self) -> crate::models::DetectedCli;
    async fn complete_json_value(
        &self,
        req: &StructuredRequest,
    ) -> crate::error::Result<RawJsonResponse>;
}

/// Completes a structured JSON request and deserializes into `T`.
///
/// If initial deserialization fails, executes a single fast **1-shot repair prompt**
/// feeding back the exact serde validation error and malformed output.
pub async fn complete_typed<T: DeserializeOwned>(
    provider: &dyn LlmProvider,
    req: &StructuredRequest,
) -> Result<(T, LlmUsage, String)> {
    let first = provider.complete_json_value(req).await?;
    let mut total_usage = first.usage.clone();

    match serde_json::from_value::<T>(first.value) {
        Ok(parsed) => Ok((parsed, total_usage, first.model_used)),
        Err(first_err) => {
            tracing::warn!(
                provider = %provider.id(),
                schema = %req.schema_name,
                error = %first_err,
                "structured output failed deserialization; running 1-shot JSON repair"
            );

            let schema_compact = serde_json::to_string(&req.schema).unwrap_or_default();
            let repair_req = StructuredRequest {
                system: "You are a strict JSON repair assistant. Fix the malformed JSON output so it strictly conforms to the required JSON Schema and resolves the exact validation error. Preserve all semantic meaning and translations. Output ONLY the repaired JSON.".to_string(),
                user: format!(
                    "Schema name: {}\nRequired JSON Schema:\n{}\n\nValidation error:\n{}\n\nMalformed JSON output:\n{}\n\nReturn ONLY the corrected JSON.",
                    req.schema_name,
                    schema_compact,
                    first_err,
                    truncate_chars(&first.raw_text, 24_000),
                ),
                schema: req.schema.clone(),
                schema_name: req.schema_name.clone(),
                model: req.model.clone(),
                effort: req.effort.clone(),
                max_tokens: req.max_tokens,
                timeout_secs: req.timeout_secs,
            };

            let repaired = provider.complete_json_value(&repair_req).await?;
            total_usage.accumulate(&repaired.usage);

            let parsed = serde_json::from_value::<T>(repaired.value).map_err(|repair_err| {
                GlossubError::Provider {
                    provider: provider.id().to_string(),
                    message: format!(
                        "structured output for '{}' failed validation even after 1-shot repair (initial: {first_err}; after repair: {repair_err})",
                        req.schema_name
                    ),
                    retryable: false,
                }
            })?;

            Ok((parsed, total_usage, repaired.model_used))
        }
    }
}

/// Builds a concrete `LlmProvider` from `AppConfig`, optional provider ID/alias (`"auto"` supported),
/// and optional model override.
pub fn build_provider(
    config: &AppConfig,
    provider_id: Option<&str>,
    model_override: Option<&str>,
) -> Result<Arc<dyn LlmProvider>> {
    let requested = provider_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let def = config.translation.default_provider_id.trim();
            (!def.is_empty()).then_some(def)
        })
        .unwrap_or("auto");

    let effective_model = model_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            config
                .translation
                .default_model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        });

    let pcfg = if requested.eq_ignore_ascii_case("auto") {
        auto_select_provider_config(config)?
    } else {
        find_provider_config(config, requested)?
    };

    let api_key = config.resolve_api_key(&pcfg.id);
    // Fail fast for cloud API providers missing credentials so callers know before transcribing.
    if matches!(
        pcfg.kind,
        ProviderKind::OpenAiApi | ProviderKind::AnthropicApi | ProviderKind::GeminiApi
    ) && api_key.is_none()
    {
        return Err(GlossubError::Config(format!(
            "API key missing for provider '{}' (set {} or save key in config)",
            pcfg.id,
            pcfg.api_key_env.as_deref().unwrap_or("API key")
        )));
    }

    build_provider_from_config(&pcfg, api_key, effective_model)
}

/// Builds an `LlmProvider` directly from a `ProviderConfig` and optional explicit API key.
/// Useful for ad-hoc `/api/llm/test` checks and deterministic unit tests.
pub fn build_provider_from_config(
    pcfg: &ProviderConfig,
    api_key: Option<String>,
    model_override: Option<&str>,
) -> Result<Arc<dyn LlmProvider>> {
    let provider: Arc<dyn LlmProvider> = match pcfg.kind {
        ProviderKind::CodexCli => Arc::new(CodexCliProvider::new(pcfg.clone(), model_override)),
        ProviderKind::AgyCli => Arc::new(AgyCliProvider::new(pcfg.clone(), model_override)),
        ProviderKind::ClaudeCli => Arc::new(ClaudeCliProvider::new(pcfg.clone(), model_override)),
        ProviderKind::GeminiCli => Arc::new(GeminiCliProvider::new(pcfg.clone(), model_override)),
        ProviderKind::OpenAiApi => Arc::new(OpenAiApiProvider::new(
            pcfg.clone(),
            api_key,
            model_override,
        )),
        ProviderKind::AnthropicApi => Arc::new(AnthropicApiProvider::new(
            pcfg.clone(),
            api_key,
            model_override,
        )),
        ProviderKind::GeminiApi => Arc::new(GeminiApiProvider::new(
            pcfg.clone(),
            api_key,
            model_override,
        )),
        ProviderKind::OpenAiCompat => Arc::new(OpenAiCompatProvider::new(
            pcfg.clone(),
            api_key,
            model_override,
        )),
    };
    Ok(provider)
}

/// Probes all configured providers concurrently and returns their health/auth/model status.
pub async fn detect_all_providers(config: &AppConfig) -> Vec<DetectedCli> {
    let futures = config.providers.iter().map(|pcfg| {
        let api_key = config.resolve_api_key(&pcfg.id);
        let pcfg = pcfg.clone();
        async move {
            match build_provider_from_config(&pcfg, api_key, None) {
                Ok(provider) => provider.check_health().await,
                Err(err) => DetectedCli {
                    id: pcfg.id,
                    name: pcfg.display_name,
                    installed: false,
                    authenticated: false,
                    binary_path: pcfg.binary_path,
                    detail: Some(err.to_string()),
                    models: pcfg.model.into_iter().collect(),
                },
            }
        }
    });

    join_all(futures).await
}

fn canonical_provider_alias(id: &str) -> &str {
    match id.to_ascii_lowercase().as_str() {
        "codex-cli" | "codex_cli" => "codex",
        "agy-cli" | "agy_cli" | "antigravity" => "agy",
        "claude-cli" | "claude_cli" => "claude",
        "gemini-cli" | "gemini_cli" => "gemini",
        "openai-api" | "openai_api" => "openai",
        "anthropic-api" | "anthropic_api" => "anthropic",
        "gemini_api" => "gemini-api",
        "openai-compat" | "openai_compat" | "local" => "ollama",
        _ => id,
    }
}

fn find_provider_config(config: &AppConfig, requested: &str) -> Result<ProviderConfig> {
    if let Some(p) = config
        .providers
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(requested))
    {
        return Ok(p.clone());
    }

    let alias = canonical_provider_alias(requested);
    if let Some(p) = config
        .providers
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(alias))
    {
        return Ok(p.clone());
    }

    // Match by ProviderKind name if user renamed IDs in config.toml.
    let target_kind = match alias.to_ascii_lowercase().as_str() {
        "codex" => Some(ProviderKind::CodexCli),
        "agy" => Some(ProviderKind::AgyCli),
        "claude" => Some(ProviderKind::ClaudeCli),
        "gemini" => Some(ProviderKind::GeminiCli),
        "openai" => Some(ProviderKind::OpenAiApi),
        "anthropic" => Some(ProviderKind::AnthropicApi),
        "gemini-api" => Some(ProviderKind::GeminiApi),
        "ollama" => Some(ProviderKind::OpenAiCompat),
        _ => None,
    };

    if let Some(kind) = target_kind
        && let Some(p) = config.providers.iter().find(|p| p.kind == kind)
    {
        return Ok(p.clone());
    }

    Err(GlossubError::Config(format!(
        "unknown AI provider '{requested}'; configured providers: {}",
        config
            .providers
            .iter()
            .map(|p| p.id.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

fn auto_select_provider_config(config: &AppConfig) -> Result<ProviderConfig> {
    // 1. Prefer installed zero-extra-cost subscription CLI providers first.
    for p in config
        .providers
        .iter()
        .filter(|p| p.enabled && p.kind.is_cli())
    {
        let bin_name = match p.kind {
            ProviderKind::CodexCli => "codex",
            ProviderKind::AgyCli => "agy",
            ProviderKind::ClaudeCli => "claude",
            ProviderKind::GeminiCli => "gemini",
            _ => continue,
        };
        if resolve_binary(bin_name, p.binary_path.as_deref()).is_some() {
            return Ok(p.clone());
        }
    }

    // 2. Next prefer direct cloud API providers with an available API key.
    for p in config.providers.iter().filter(|p| {
        p.enabled
            && matches!(
                p.kind,
                ProviderKind::OpenAiApi | ProviderKind::AnthropicApi | ProviderKind::GeminiApi
            )
    }) {
        if config.resolve_api_key(&p.id).is_some() {
            return Ok(p.clone());
        }
    }

    // 3. Finally fall back to any enabled OpenAI-compatible / local Ollama provider.
    if let Some(p) = config
        .providers
        .iter()
        .find(|p| p.enabled && p.kind == ProviderKind::OpenAiCompat)
    {
        return Ok(p.clone());
    }

    Err(GlossubError::Config(
        "no enabled AI provider is ready; install codex/agy/claude/gemini CLI, configure Ollama, or set OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY"
            .to_string(),
    ))
}

/// Shared exponential-backoff retry loop for transient errors (`err.is_retryable() == true`).
/// Never retries non-retryable errors (e.g., HTTP 401/403, invalid arguments, auth errors).
pub(crate) async fn retry_transient<F, Fut, T>(
    provider_id: &str,
    max_attempts: usize,
    base_delay_ms: u64,
    mut op: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let attempts = max_attempts.max(1);
    #[cfg(test)]
    let effective_base_ms = base_delay_ms.min(10);
    #[cfg(not(test))]
    let effective_base_ms = base_delay_ms;

    let mut attempt = 0usize;
    loop {
        attempt += 1;
        match op().await {
            Ok(val) => return Ok(val),
            Err(err) => {
                if !err.is_retryable() || attempt >= attempts {
                    return Err(err);
                }
                let shift = (attempt - 1).min(5) as u32;
                let delay_ms = effective_base_ms.saturating_mul(1u64 << shift);
                tracing::warn!(
                    provider = %provider_id,
                    attempt,
                    max_attempts = attempts,
                    delay_ms,
                    error = %err,
                    "transient provider failure; retrying with exponential backoff"
                );
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct SampleOut {
        translation: String,
        score: u32,
    }

    struct MockRepairProvider {
        calls: AtomicUsize,
        fail_second: bool,
    }

    #[async_trait::async_trait]
    impl LlmProvider for MockRepairProvider {
        fn id(&self) -> &str {
            "mock-repair"
        }
        fn kind(&self) -> ProviderKind {
            ProviderKind::OpenAiApi
        }
        fn default_model(&self) -> &str {
            "mock-1"
        }
        fn recommended_concurrency(&self) -> usize {
            2
        }
        async fn check_health(&self) -> DetectedCli {
            DetectedCli {
                id: "mock-repair".into(),
                name: "Mock".into(),
                installed: true,
                authenticated: true,
                binary_path: None,
                detail: None,
                models: vec!["mock-1".into()],
            }
        }
        async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Wrong type for `score` (string instead of u32).
                Ok(RawJsonResponse {
                    value: json!({ "translation": "Hello", "score": "not-a-number" }),
                    raw_text: r#"{"translation":"Hello","score":"not-a-number"}"#.to_string(),
                    usage: LlmUsage {
                        input_tokens: 40,
                        output_tokens: 10,
                        thinking_tokens: 0,
                        cache_read_tokens: 0,
                        total_tokens: 50,
                    },
                    model_used: "mock-1".to_string(),
                    model_verified: true,
                })
            } else {
                // Verify the repair prompt included the exact serde error and malformed JSON!
                assert!(req.user.contains("invalid type"));
                assert!(req.user.contains("not-a-number"));
                let value = if self.fail_second {
                    json!({ "translation": "Hello", "score": "still-bad" })
                } else {
                    json!({ "translation": "Hello", "score": 95 })
                };
                Ok(RawJsonResponse {
                    raw_text: serde_json::to_string(&value).unwrap(),
                    value,
                    usage: LlmUsage {
                        input_tokens: 60,
                        output_tokens: 12,
                        thinking_tokens: 0,
                        cache_read_tokens: 0,
                        total_tokens: 72,
                    },
                    model_used: "mock-1".to_string(),
                    model_verified: true,
                })
            }
        }
    }

    fn sample_req() -> StructuredRequest {
        StructuredRequest {
            system: "Translate".into(),
            user: "Hola".into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "translation": { "type": "string" },
                    "score": { "type": "integer" }
                },
                "required": ["translation", "score"]
            }),
            schema_name: "sample_out".into(),
            model: None,
            effort: None,
            max_tokens: None,
            timeout_secs: None,
        }
    }

    #[tokio::test]
    async fn complete_typed_runs_one_shot_repair_and_sums_usage() {
        let provider = MockRepairProvider {
            calls: AtomicUsize::new(0),
            fail_second: false,
        };
        let (out, usage, model) = complete_typed::<SampleOut>(&provider, &sample_req())
            .await
            .expect("should repair on second attempt");
        assert_eq!(
            out,
            SampleOut {
                translation: "Hello".to_string(),
                score: 95
            }
        );
        assert_eq!(model, "mock-1");
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.output_tokens, 22);
        assert_eq!(usage.total_tokens, 122);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn complete_typed_stops_after_single_repair_failure() {
        let provider = MockRepairProvider {
            calls: AtomicUsize::new(0),
            fail_second: true,
        };
        let err = complete_typed::<SampleOut>(&provider, &sample_req())
            .await
            .unwrap_err();
        assert!(!err.is_retryable());
        assert!(err.to_string().contains("after 1-shot repair"));
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn build_provider_handles_aliases_overrides_and_missing_keys() {
        let mut cfg = AppConfig::default();
        cfg.api_keys
            .insert("openai".to_string(), "test-placeholder-006".to_string());
        cfg.api_keys
            .insert("anthropic".to_string(), "test-placeholder-007".to_string());
        cfg.api_keys.insert(
            "gemini-api".to_string(),
            "test-google-placeholder-004".to_string(),
        );

        let p = build_provider(&cfg, Some("openai-api"), Some("gpt-4.1")).unwrap();
        assert_eq!(p.id(), "openai");
        assert_eq!(p.kind(), ProviderKind::OpenAiApi);
        assert_eq!(p.default_model(), "gpt-4.1");

        let p2 = build_provider(&cfg, Some("anthropic-api"), None).unwrap();
        assert_eq!(p2.kind(), ProviderKind::AnthropicApi);

        let p3 = build_provider(&cfg, Some("openai-compat"), Some("qwen2.5:7b")).unwrap();
        assert_eq!(p3.kind(), ProviderKind::OpenAiCompat);
        assert_eq!(p3.default_model(), "qwen2.5:7b");
        assert!(p3.prefers_two_pass());

        // Unknown provider returns clear config error.
        assert!(build_provider(&cfg, Some("nonexistent-xyz"), None).is_err());

        // Cloud provider without key fails fast cleanly.
        let mut no_key_cfg = AppConfig::default();
        for prov in &mut no_key_cfg.providers {
            prov.api_key_env = Some("GLOSSUB_TEST_UNSET_KEY_XYZ".to_string());
        }
        assert!(build_provider(&no_key_cfg, Some("openai"), None).is_err());
    }

    #[tokio::test]
    async fn detect_all_providers_probes_every_configured_provider() {
        let mut cfg = AppConfig::default();
        // Point CLI providers at a nonexistent path so tests run hermetically and fast.
        for p in &mut cfg.providers {
            if p.kind.is_cli() {
                p.binary_path = Some("/nonexistent/glossub-test-bin".to_string());
            } else if p.kind == ProviderKind::OpenAiCompat {
                // Unbound local port for fast connection refused.
                p.base_url = Some("http://127.0.0.1:1/v1".to_string());
            } else {
                p.api_key_env = Some("GLOSSUB_TEST_UNSET_KEY_XYZ".to_string());
            }
        }
        cfg.api_keys
            .insert("openai".to_string(), "test-placeholder-008".to_string());

        let detected = detect_all_providers(&cfg).await;
        assert_eq!(detected.len(), cfg.providers.len());

        let codex = detected.iter().find(|d| d.id == "codex").unwrap();
        assert!(!codex.installed);
        assert!(!codex.authenticated);

        let openai = detected.iter().find(|d| d.id == "openai").unwrap();
        assert!(openai.installed);
        assert!(openai.authenticated);

        let anthropic = detected.iter().find(|d| d.id == "anthropic").unwrap();
        assert!(anthropic.installed);
        assert!(!anthropic.authenticated);
    }

    #[cfg(unix)]
    #[test]
    fn build_provider_auto_prefers_installed_cli_then_api_key_then_ollama() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let fake_cli = dir.path().join("fake-agy");
        std::fs::write(&fake_cli, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&fake_cli, std::fs::Permissions::from_mode(0o755)).unwrap();

        // 1. CLI binary installed -> auto picks installed CLI first.
        let mut cfg = AppConfig::default();
        for p in &mut cfg.providers {
            if p.kind.is_cli() {
                p.binary_path = Some("/nonexistent/bin-xyz".to_string());
            } else {
                p.api_key_env = Some("GLOSSUB_TEST_UNSET_KEY_XYZ".to_string());
            }
        }
        cfg.providers
            .iter_mut()
            .find(|p| p.id == "agy")
            .unwrap()
            .binary_path = Some(fake_cli.to_string_lossy().into_owned());
        cfg.api_keys
            .insert("openai".to_string(), "test-placeholder-009".to_string());

        let auto1 = build_provider(&cfg, Some("auto"), None).unwrap();
        assert_eq!(auto1.id(), "agy");

        // 2. No CLI binary -> auto picks API provider with key.
        cfg.providers
            .iter_mut()
            .find(|p| p.id == "agy")
            .unwrap()
            .binary_path = Some("/nonexistent/bin-xyz".to_string());
        let auto2 = build_provider(&cfg, Some("auto"), None).unwrap();
        assert_eq!(auto2.id(), "openai");

        // 3. No CLI and no API keys -> auto falls back to enabled local Ollama.
        cfg.api_keys.clear();
        let auto3 = build_provider(&cfg, None, None).unwrap();
        assert_eq!(auto3.id(), "ollama");
    }
}
