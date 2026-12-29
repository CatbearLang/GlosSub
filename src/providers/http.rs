//! Direct HTTP/2 API LLM providers (OpenAI, Anthropic, Gemini, Ollama / OpenAI-Compatible).

use crate::{
    error::{GlossubError, Result},
    models::{DetectedCli, ProviderConfig, ProviderKind},
    providers::{
        LlmProvider, LlmUsage, RawJsonResponse, StructuredRequest,
        json_util::{
            extract_json_value, normalize_gemini_schema, normalize_openai_strict_schema,
            redact_secrets, sanitize_schema_name, truncate_chars,
        },
        retry_transient,
    },
};
use async_trait::async_trait;
use reqwest::StatusCode;
use serde_json::{Value, json};
use std::{
    sync::{
        OnceLock,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
};

/// Shared pooled HTTP/2 `reqwest` client (`rustls-tls`) reused across all HTTP API providers.
pub fn shared_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .pool_max_idle_per_host(8)
            .user_agent(concat!("glossub/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("failed to build reqwest client")
    })
}

fn is_retryable_http_status(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504)
}

fn classify_reqwest_error(provider: &str, err: reqwest::Error, secrets: &[&str]) -> GlossubError {
    let retryable = err.is_timeout() || err.is_connect() || err.is_body() || err.is_request();
    let msg = redact_secrets(&err.to_string(), secrets);
    GlossubError::Provider {
        provider: provider.to_string(),
        message: format!("HTTP request failed: {}", truncate_chars(&msg, 400)),
        retryable,
    }
}

fn http_status_error(
    provider: &str,
    status: StatusCode,
    body: &str,
    secrets: &[&str],
) -> GlossubError {
    let safe_body = redact_secrets(body.trim(), secrets);
    // Explicitly never retry 401/403 authentication/authorization failures.
    let retryable = if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        false
    } else {
        is_retryable_http_status(status)
    };
    GlossubError::Provider {
        provider: provider.to_string(),
        message: format!(
            "HTTP {} {}: {}",
            status.as_u16(),
            status.canonical_reason().unwrap_or("Error"),
            truncate_chars(&safe_body, 400)
        ),
        retryable,
    }
}

fn default_models_with_configured(configured: &str, defaults: &[&str]) -> Vec<String> {
    let mut list = Vec::new();
    if !configured.trim().is_empty() {
        list.push(configured.to_string());
    }
    for m in defaults {
        if !list.iter().any(|x| x == m) {
            list.push((*m).to_string());
        }
    }
    list
}

fn build_chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

fn parse_openai_chat_response(
    provider_id: &str,
    requested_model: &str,
    body: &Value,
) -> Result<RawJsonResponse> {
    let choice = body
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .ok_or_else(|| GlossubError::Provider {
            provider: provider_id.to_string(),
            message: "chat completions response contained no choices".to_string(),
            retryable: false,
        })?;

    let message = choice
        .get("message")
        .ok_or_else(|| GlossubError::Provider {
            provider: provider_id.to_string(),
            message: "chat completions choice missing message".to_string(),
            retryable: false,
        })?;

    if let Some(refusal) = message
        .get("refusal")
        .and_then(|r| r.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        return Err(GlossubError::Provider {
            provider: provider_id.to_string(),
            message: format!("model refused request: {}", truncate_chars(refusal, 300)),
            retryable: false,
        });
    }

    let raw_text = match message.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    };

    let value = extract_json_value(&raw_text).map_err(|e| GlossubError::Provider {
        provider: provider_id.to_string(),
        message: format!("chat completion content was not valid JSON: {e}"),
        retryable: false,
    })?;

    let usage = if let Some(u) = body.get("usage") {
        let input_tokens = u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        let output_tokens = u
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let thinking_tokens = u
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let cache_read_tokens = u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let total_tokens = u
            .get("total_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(input_tokens + output_tokens);
        LlmUsage {
            input_tokens,
            output_tokens,
            thinking_tokens,
            cache_read_tokens,
            total_tokens,
        }
    } else {
        LlmUsage::default()
    };

    let reported_model = body
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let model_verified = reported_model.is_some();
    let model_used = reported_model.unwrap_or_else(|| requested_model.to_string());

    Ok(RawJsonResponse {
        value,
        raw_text,
        usage,
        model_used,
        model_verified,
    })
}

fn ensure_json_mention(system: &str, schema: &Value) -> String {
    if system.to_ascii_lowercase().contains("json") {
        format!(
            "{system}\n\nRespond strictly matching this JSON Schema:\n{}",
            serde_json::to_string(schema).unwrap_or_default()
        )
    } else {
        format!(
            "{system}\n\nRespond ONLY with valid JSON conforming to this schema:\n{}",
            serde_json::to_string(schema).unwrap_or_default()
        )
    }
}

// ---------------------------------------------------------------------------
// 1. OpenAI Direct HTTP API (`openai-api`)
// ---------------------------------------------------------------------------

pub struct OpenAiApiProvider {
    config: ProviderConfig,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
}

impl OpenAiApiProvider {
    pub fn new(
        config: ProviderConfig,
        api_key: Option<String>,
        model_override: Option<&str>,
    ) -> Self {
        let base_url = config
            .base_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
        let default_model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| config.model.clone().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "gpt-4.1-mini".to_string());
        Self {
            config,
            base_url,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            default_model,
        }
    }

    async fn send_once(&self, api_key: &str, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let model = req
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.default_model)
            .to_string();
        let timeout = Duration::from_secs(req.timeout_secs.unwrap_or(self.config.timeout_secs));
        let url = build_chat_completions_url(&self.base_url);
        let strict_schema = normalize_openai_strict_schema(&req.schema);
        let schema_name = sanitize_schema_name(&req.schema_name);

        let mut messages = Vec::with_capacity(2);
        if !req.system.trim().is_empty() {
            messages.push(json!({ "role": "system", "content": req.system }));
        }
        messages.push(json!({ "role": "user", "content": req.user }));

        let mut payload = json!({
            "model": model,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": true,
                    "schema": strict_schema
                }
            }
        });
        if let Some(max_tok) = req.max_tokens {
            payload["max_completion_tokens"] = json!(max_tok);
        }

        let resp = shared_http_client()
            .post(&url)
            .bearer_auth(api_key)
            .timeout(timeout)
            .json(&payload)
            .send()
            .await
            .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;

        // Graceful fallback to `json_object` if model rejects strict `json_schema` on 400.
        if status == StatusCode::BAD_REQUEST && looks_like_schema_rejection(&text) {
            tracing::warn!(
                provider = %self.config.id,
                model = %model,
                "OpenAI model rejected strict json_schema; falling back to json_object"
            );
            let mut fallback_payload = json!({
                "model": model,
                "messages": [
                    { "role": "system", "content": ensure_json_mention(&req.system, &req.schema) },
                    { "role": "user", "content": req.user }
                ],
                "response_format": { "type": "json_object" }
            });
            if let Some(max_tok) = req.max_tokens {
                fallback_payload["max_tokens"] = json!(max_tok);
            }

            let fb_resp = shared_http_client()
                .post(&url)
                .bearer_auth(api_key)
                .timeout(timeout)
                .json(&fallback_payload)
                .send()
                .await
                .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;

            let fb_status = fb_resp.status();
            let fb_text = fb_resp
                .text()
                .await
                .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;

            if !fb_status.is_success() {
                return Err(http_status_error(
                    &self.config.id,
                    fb_status,
                    &fb_text,
                    &[api_key],
                ));
            }
            let body: Value = serde_json::from_str(&fb_text)?;
            return parse_openai_chat_response(&self.config.id, &model, &body);
        }

        if !status.is_success() {
            return Err(http_status_error(
                &self.config.id,
                status,
                &text,
                &[api_key],
            ));
        }

        let body: Value = serde_json::from_str(&text)?;
        parse_openai_chat_response(&self.config.id, &model, &body)
    }
}

fn looks_like_schema_rejection(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    lower.contains("json_schema")
        || lower.contains("response_format")
        || lower.contains("strict")
        || lower.contains("structured output")
        || lower.contains("invalid schema")
        || lower.contains("additionalproperties")
}

#[async_trait]
impl LlmProvider for OpenAiApiProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::OpenAiApi
    }

    fn default_model(&self) -> &str {
        &self.default_model
    }

    fn recommended_concurrency(&self) -> usize {
        self.config.max_concurrency.max(1)
    }

    async fn check_health(&self) -> DetectedCli {
        let models = default_models_with_configured(
            &self.default_model,
            &["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini", "gpt-5.4-mini"],
        );
        let env_hint = self
            .config
            .api_key_env
            .as_deref()
            .unwrap_or("OPENAI_API_KEY");
        let auth = self.api_key.is_some();
        DetectedCli {
            id: self.config.id.clone(),
            name: self.config.display_name.clone(),
            installed: true,
            authenticated: auth,
            binary_path: None,
            detail: Some(if auth {
                format!("API key configured ({})", self.base_url)
            } else {
                format!("API key not set (set {env_hint} or configure in Settings)")
            }),
            models,
        }
    }

    async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let api_key = self
            .api_key
            .as_deref()
            .ok_or_else(|| GlossubError::Provider {
                provider: self.config.id.clone(),
                message: format!(
                    "missing API key for '{}' (set {} or save key in config)",
                    self.config.id,
                    self.config
                        .api_key_env
                        .as_deref()
                        .unwrap_or("OPENAI_API_KEY")
                ),
                retryable: false,
            })?;

        retry_transient(&self.config.id, 3, 500, || self.send_once(api_key, req)).await
    }
}

// ---------------------------------------------------------------------------
// 2. Anthropic Direct HTTP API (`anthropic-api`)
// ---------------------------------------------------------------------------

pub struct AnthropicApiProvider {
    config: ProviderConfig,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
}

impl AnthropicApiProvider {
    pub fn new(
        config: ProviderConfig,
        api_key: Option<String>,
        model_override: Option<&str>,
    ) -> Self {
        let base_url = config
            .base_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://api.anthropic.com".to_string());
        let default_model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| config.model.clone().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "claude-sonnet-4-5".to_string());
        Self {
            config,
            base_url,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            default_model,
        }
    }

    fn messages_url(&self) -> String {
        let trimmed = self.base_url.trim().trim_end_matches('/');
        if trimmed.ends_with("/v1/messages") {
            trimmed.to_string()
        } else if trimmed.ends_with("/v1") {
            format!("{trimmed}/messages")
        } else {
            format!("{trimmed}/v1/messages")
        }
    }

    async fn send_once(&self, api_key: &str, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let model = req
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.default_model)
            .to_string();
        let timeout = Duration::from_secs(req.timeout_secs.unwrap_or(self.config.timeout_secs));
        let tool_name = sanitize_schema_name(&req.schema_name);

        // Anthropic tool input_schema must be an object; wrap non-object schemas cleanly.
        let (input_schema, wrapped) = if req.schema.get("type").and_then(|v| v.as_str())
            == Some("object")
            || req.schema.get("properties").is_some()
        {
            (req.schema.clone(), false)
        } else {
            (
                json!({
                    "type": "object",
                    "properties": { "result": req.schema },
                    "required": ["result"]
                }),
                true,
            )
        };

        let mut payload = json!({
            "model": model,
            "max_tokens": req.max_tokens.unwrap_or(8192),
            "messages": [
                { "role": "user", "content": req.user }
            ],
            "tools": [
                {
                    "name": tool_name,
                    "description": "Emit the structured JSON response matching the required schema.",
                    "input_schema": input_schema
                }
            ],
            "tool_choice": {
                "type": "tool",
                "name": tool_name
            }
        });

        // Ephemeral prompt caching on static system prompt (60-80% input cost reduction across batches).
        if !req.system.trim().is_empty() {
            payload["system"] = json!([
                {
                    "type": "text",
                    "text": req.system,
                    "cache_control": { "type": "ephemeral" }
                }
            ]);
        }

        let resp = shared_http_client()
            .post(self.messages_url())
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .timeout(timeout)
            .json(&payload)
            .send()
            .await
            .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;

        if !status.is_success() {
            return Err(http_status_error(
                &self.config.id,
                status,
                &text,
                &[api_key],
            ));
        }

        let body: Value = serde_json::from_str(&text)?;
        let content = body
            .get("content")
            .and_then(|c| c.as_array())
            .ok_or_else(|| GlossubError::Provider {
                provider: self.config.id.clone(),
                message: "Anthropic response missing content blocks".to_string(),
                retryable: false,
            })?;

        let usage = if let Some(u) = body.get("usage") {
            let input_tokens = u.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            let output_tokens = u.get("output_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
            let cache_read_tokens = u
                .get("cache_read_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let cache_creation = u
                .get("cache_creation_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            LlmUsage {
                input_tokens,
                output_tokens,
                thinking_tokens: 0,
                cache_read_tokens,
                total_tokens: input_tokens + output_tokens + cache_read_tokens + cache_creation,
            }
        } else {
            LlmUsage::default()
        };

        let reported_model = body
            .get("model")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let model_verified = reported_model.is_some();
        let model_used = reported_model.unwrap_or(model);

        // Read `tool_use.input` directly.
        if let Some(tool_block) = content
            .iter()
            .find(|b| {
                b.get("type").and_then(|t| t.as_str()) == Some("tool_use")
                    && b.get("name").and_then(|n| n.as_str()) == Some(tool_name.as_str())
            })
            .or_else(|| {
                content
                    .iter()
                    .find(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_use"))
            })
            && let Some(input) = tool_block.get("input")
        {
            let value = if wrapped {
                input
                    .get("result")
                    .cloned()
                    .unwrap_or_else(|| input.clone())
            } else {
                input.clone()
            };
            let raw_text = serde_json::to_string(&value)?;
            return Ok(RawJsonResponse {
                value,
                raw_text,
                usage,
                model_used,
                model_verified,
            });
        }

        // Fallback: parse text blocks if model responded with text instead of tool_use.
        let joined_text: String = content
            .iter()
            .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        let value = extract_json_value(&joined_text).map_err(|e| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: format!("Anthropic response lacked tool_use and valid JSON text: {e}"),
            retryable: false,
        })?;

        Ok(RawJsonResponse {
            value,
            raw_text: joined_text,
            usage,
            model_used,
            model_verified,
        })
    }
}

#[async_trait]
impl LlmProvider for AnthropicApiProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::AnthropicApi
    }

    fn default_model(&self) -> &str {
        &self.default_model
    }

    fn recommended_concurrency(&self) -> usize {
        self.config.max_concurrency.max(1)
    }

    async fn check_health(&self) -> DetectedCli {
        let models = default_models_with_configured(
            &self.default_model,
            &["claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-1"],
        );
        let env_hint = self
            .config
            .api_key_env
            .as_deref()
            .unwrap_or("ANTHROPIC_API_KEY");
        let auth = self.api_key.is_some();
        DetectedCli {
            id: self.config.id.clone(),
            name: self.config.display_name.clone(),
            installed: true,
            authenticated: auth,
            binary_path: None,
            detail: Some(if auth {
                format!("API key configured ({})", self.base_url)
            } else {
                format!("API key not set (set {env_hint} or configure in Settings)")
            }),
            models,
        }
    }

    async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let api_key = self
            .api_key
            .as_deref()
            .ok_or_else(|| GlossubError::Provider {
                provider: self.config.id.clone(),
                message: format!(
                    "missing API key for '{}' (set {} or save key in config)",
                    self.config.id,
                    self.config
                        .api_key_env
                        .as_deref()
                        .unwrap_or("ANTHROPIC_API_KEY")
                ),
                retryable: false,
            })?;

        retry_transient(&self.config.id, 3, 500, || self.send_once(api_key, req)).await
    }
}

// ---------------------------------------------------------------------------
// 3. Google Gemini Direct HTTP API (`gemini-api`)
// ---------------------------------------------------------------------------

pub struct GeminiApiProvider {
    config: ProviderConfig,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
}

impl GeminiApiProvider {
    pub fn new(
        config: ProviderConfig,
        api_key: Option<String>,
        model_override: Option<&str>,
    ) -> Self {
        let base_url = config
            .base_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://generativelanguage.googleapis.com".to_string());
        let default_model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| config.model.clone().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "gemini-2.5-flash".to_string());
        Self {
            config,
            base_url,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            default_model,
        }
    }

    fn generate_url(&self, model: &str) -> String {
        let trimmed = self.base_url.trim().trim_end_matches('/');
        let clean_model = model.trim_start_matches("models/");
        if trimmed.ends_with("/v1beta") {
            format!("{trimmed}/models/{clean_model}:generateContent")
        } else {
            format!("{trimmed}/v1beta/models/{clean_model}:generateContent")
        }
    }

    async fn send_once(&self, api_key: &str, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let model = req
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.default_model)
            .to_string();
        let timeout = Duration::from_secs(req.timeout_secs.unwrap_or(self.config.timeout_secs));
        let url = self.generate_url(&model);
        let gemini_schema = normalize_gemini_schema(&req.schema);

        let build_payload = |include_schema: bool| {
            let mut gen_cfg = json!({
                "responseMimeType": "application/json"
            });
            if include_schema {
                gen_cfg["responseSchema"] = gemini_schema.clone();
            }
            if let Some(max_tok) = req.max_tokens {
                gen_cfg["maxOutputTokens"] = json!(max_tok);
            }

            let user_text = if include_schema {
                req.user.clone()
            } else {
                format!(
                    "{}\n\nRespond ONLY with valid JSON conforming to this schema:\n{}",
                    req.user,
                    serde_json::to_string(&req.schema).unwrap_or_default()
                )
            };

            let mut body = json!({
                "contents": [
                    {
                        "role": "user",
                        "parts": [{ "text": user_text }]
                    }
                ],
                "generationConfig": gen_cfg
            });
            if !req.system.trim().is_empty() {
                body["systemInstruction"] = json!({
                    "parts": [{ "text": req.system }]
                });
            }
            body
        };

        // Pass API key strictly via `x-goog-api-key` header (NEVER query string!).
        let resp = shared_http_client()
            .post(&url)
            .header("x-goog-api-key", api_key)
            .timeout(timeout)
            .json(&build_payload(true))
            .send()
            .await
            .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;

        let final_text = if status == StatusCode::BAD_REQUEST
            && (text.to_ascii_lowercase().contains("responseschema")
                || text.to_ascii_lowercase().contains("schema"))
        {
            tracing::warn!(
                provider = %self.config.id,
                model = %model,
                "Gemini rejected responseSchema; retrying with responseMimeType=application/json only"
            );
            let fb = shared_http_client()
                .post(&url)
                .header("x-goog-api-key", api_key)
                .timeout(timeout)
                .json(&build_payload(false))
                .send()
                .await
                .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;
            let fb_status = fb.status();
            let fb_body = fb
                .text()
                .await
                .map_err(|e| classify_reqwest_error(&self.config.id, e, &[api_key]))?;
            if !fb_status.is_success() {
                return Err(http_status_error(
                    &self.config.id,
                    fb_status,
                    &fb_body,
                    &[api_key],
                ));
            }
            fb_body
        } else {
            if !status.is_success() {
                return Err(http_status_error(
                    &self.config.id,
                    status,
                    &text,
                    &[api_key],
                ));
            }
            text
        };

        let body: Value = serde_json::from_str(&final_text)?;
        let candidate = body
            .get("candidates")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .ok_or_else(|| {
                let reason = body
                    .get("promptFeedback")
                    .and_then(|p| p.get("blockReason"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("no candidates returned");
                GlossubError::Provider {
                    provider: self.config.id.clone(),
                    message: format!("Gemini returned no candidates ({reason})"),
                    retryable: false,
                }
            })?;

        let raw_text: String = candidate
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
            .map(|parts| {
                parts
                    .iter()
                    .filter(|p| p.get("thought").and_then(|t| t.as_bool()) != Some(true))
                    .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();

        let value = extract_json_value(&raw_text).map_err(|e| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: format!("Gemini response was not valid JSON: {e}"),
            retryable: false,
        })?;

        let usage = if let Some(u) = body.get("usageMetadata") {
            let input_tokens = u
                .get("promptTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let output_tokens = u
                .get("candidatesTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let thinking_tokens = u
                .get("thoughtsTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let cache_read_tokens = u
                .get("cachedContentTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let total_tokens = u
                .get("totalTokenCount")
                .and_then(|v| v.as_u64())
                .unwrap_or(input_tokens + output_tokens + thinking_tokens);
            LlmUsage {
                input_tokens,
                output_tokens,
                thinking_tokens,
                cache_read_tokens,
                total_tokens,
            }
        } else {
            LlmUsage::default()
        };

        let reported_model = body
            .get("modelVersion")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let model_verified = reported_model.is_some();
        let model_used = reported_model.unwrap_or(model);

        Ok(RawJsonResponse {
            value,
            raw_text,
            usage,
            model_used,
            model_verified,
        })
    }
}

#[async_trait]
impl LlmProvider for GeminiApiProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::GeminiApi
    }

    fn default_model(&self) -> &str {
        &self.default_model
    }

    fn recommended_concurrency(&self) -> usize {
        self.config.max_concurrency.max(1)
    }

    async fn check_health(&self) -> DetectedCli {
        let models = default_models_with_configured(
            &self.default_model,
            &["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        );
        let env_hint = self
            .config
            .api_key_env
            .as_deref()
            .unwrap_or("GEMINI_API_KEY");
        let auth = self.api_key.is_some();
        DetectedCli {
            id: self.config.id.clone(),
            name: self.config.display_name.clone(),
            installed: true,
            authenticated: auth,
            binary_path: None,
            detail: Some(if auth {
                format!("API key configured ({})", self.base_url)
            } else {
                format!("API key not set (set {env_hint} or configure in Settings)")
            }),
            models,
        }
    }

    async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let api_key = self
            .api_key
            .as_deref()
            .ok_or_else(|| GlossubError::Provider {
                provider: self.config.id.clone(),
                message: format!(
                    "missing API key for '{}' (set {} or save key in config)",
                    self.config.id,
                    self.config
                        .api_key_env
                        .as_deref()
                        .unwrap_or("GEMINI_API_KEY")
                ),
                retryable: false,
            })?;

        retry_transient(&self.config.id, 3, 500, || self.send_once(api_key, req)).await
    }
}

// ---------------------------------------------------------------------------
// 4. OpenAI-Compatible Provider (Ollama, OpenRouter, LM Studio, DeepSeek, Groq, vLLM)
// ---------------------------------------------------------------------------

const TIER_JSON_SCHEMA: u8 = 0;
const TIER_JSON_OBJECT: u8 = 1;
const TIER_RAW_TEXT: u8 = 2;

/// A refusal, bad cue or context limit does not change server capabilities.
/// Some legacy endpoints send just {"error":"unsupported"} on a 400.
fn rejects_response_format(status: StatusCode, body: &str) -> bool {
    if !matches!(
        status,
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
    ) {
        return false;
    }
    let parsed = serde_json::from_str::<Value>(body).ok();
    let error = parsed.as_ref().and_then(|v| v.get("error"));
    let message = error
        .and_then(|e| e.as_str().or_else(|| e["message"].as_str()))
        .unwrap_or(body)
        .trim()
        .to_ascii_lowercase();
    let param = error.and_then(|e| e["param"].as_str()).unwrap_or_default();
    param.starts_with("response_format")
        || [
            "response_format",
            "json_schema",
            "json_object",
            "structured output",
            "invalid schema",
            "additionalproperties",
        ]
        .iter()
        .any(|term| message.contains(term))
        || (status == StatusCode::BAD_REQUEST && message == "unsupported")
}

pub struct OpenAiCompatProvider {
    config: ProviderConfig,
    base_url: String,
    api_key: Option<String>,
    default_model: String,
    /// Remembers the highest working structured-output tier to avoid redundant 400 roundtrips.
    format_tier: AtomicU8,
}

impl OpenAiCompatProvider {
    pub fn new(
        config: ProviderConfig,
        api_key: Option<String>,
        model_override: Option<&str>,
    ) -> Self {
        let base_url = config
            .base_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:11434/v1".to_string());
        let default_model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| config.model.clone().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "qwen2.5:14b".to_string());
        Self {
            config,
            base_url,
            api_key: api_key.filter(|k| !k.trim().is_empty()),
            default_model,
            format_tier: AtomicU8::new(TIER_JSON_SCHEMA),
        }
    }

    fn is_local_endpoint(&self) -> bool {
        let lower = self.base_url.to_ascii_lowercase();
        lower.contains("127.0.0.1") || lower.contains("localhost") || lower.contains("[::1]")
    }

    fn is_ollama_like(&self) -> bool {
        let lower = self.base_url.to_ascii_lowercase();
        self.config.id.eq_ignore_ascii_case("ollama")
            || lower.contains(":11434")
            || lower.contains("ollama")
    }

    async fn send_once(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let model = req
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.default_model)
            .to_string();
        let timeout = Duration::from_secs(req.timeout_secs.unwrap_or(self.config.timeout_secs));
        let url = build_chat_completions_url(&self.base_url);
        let secrets: Vec<&str> = self.api_key.as_deref().into_iter().collect();

        let start_tier = self.format_tier.load(Ordering::Relaxed);
        let mut tier = start_tier;

        loop {
            let mut payload = match tier {
                TIER_JSON_SCHEMA => {
                    let strict_schema = normalize_openai_strict_schema(&req.schema);
                    let schema_name = sanitize_schema_name(&req.schema_name);
                    let mut messages = Vec::with_capacity(2);
                    if !req.system.trim().is_empty() {
                        messages.push(json!({ "role": "system", "content": req.system }));
                    }
                    messages.push(json!({ "role": "user", "content": req.user }));
                    json!({
                        "model": model,
                        "messages": messages,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": schema_name,
                                "strict": true,
                                "schema": strict_schema
                            }
                        }
                    })
                }
                TIER_JSON_OBJECT => json!({
                    "model": model,
                    "messages": [
                        { "role": "system", "content": ensure_json_mention(&req.system, &req.schema) },
                        { "role": "user", "content": req.user }
                    ],
                    "response_format": { "type": "json_object" }
                }),
                _ => json!({
                    "model": model,
                    "messages": [
                        { "role": "system", "content": ensure_json_mention(&req.system, &req.schema) },
                        { "role": "user", "content": req.user }
                    ]
                }),
            };

            if let Some(max_tok) = req.max_tokens {
                payload["max_tokens"] = json!(max_tok);
            }

            let mut rb = shared_http_client()
                .post(&url)
                .timeout(timeout)
                .json(&payload);
            if let Some(ref key) = self.api_key {
                rb = rb.bearer_auth(key);
            }

            let resp = rb
                .send()
                .await
                .map_err(|e| classify_reqwest_error(&self.config.id, e, &secrets))?;
            let status = resp.status();
            let text = resp
                .text()
                .await
                .map_err(|e| classify_reqwest_error(&self.config.id, e, &secrets))?;

            // Probe weaker formats only when the server rejected the format itself.
            if tier < TIER_RAW_TEXT && rejects_response_format(status, &text) {
                let next_tier = tier + 1;
                tracing::debug!(
                    provider = %self.config.id,
                    model = %model,
                    from_tier = tier,
                    to_tier = next_tier,
                    "OpenAI-compatible endpoint rejected structured format; downgrading"
                );
                tier = next_tier;
                continue;
            }

            if !status.is_success() {
                return Err(http_status_error(&self.config.id, status, &text, &secrets));
            }

            let body: Value = serde_json::from_str(&text)?;
            let parsed = parse_openai_chat_response(&self.config.id, &model, &body)?;
            // Never let a failed probe poison subsequent batches or recursive retries.
            if tier != start_tier {
                self.format_tier.store(tier, Ordering::Relaxed);
            }
            return Ok(parsed);
        }
    }
}

#[async_trait]
impl LlmProvider for OpenAiCompatProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::OpenAiCompat
    }

    fn default_model(&self) -> &str {
        &self.default_model
    }

    fn recommended_concurrency(&self) -> usize {
        self.config.max_concurrency.max(1)
    }

    fn prefers_two_pass(&self) -> bool {
        // Small local Ollama models align far more reliably in 2-pass translate + align mode.
        self.is_ollama_like()
    }

    async fn check_health(&self) -> DetectedCli {
        let fallback_models =
            default_models_with_configured(&self.default_model, &["qwen2.5:14b", "qwen2.5:7b"]);

        if self.is_local_endpoint() {
            let models_url = format!("{}/models", self.base_url.trim_end_matches('/'));
            let mut rb = shared_http_client()
                .get(&models_url)
                .timeout(Duration::from_secs(2));
            if let Some(ref key) = self.api_key {
                rb = rb.bearer_auth(key);
            }

            match rb.send().await {
                Ok(resp) if resp.status().is_success() => {
                    let mut discovered = Vec::new();
                    if let Ok(json_body) = resp.json::<Value>().await
                        && let Some(arr) = json_body.get("data").and_then(|d| d.as_array())
                    {
                        for item in arr {
                            if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                                discovered.push(id.to_string());
                            }
                        }
                    }
                    DetectedCli {
                        id: self.config.id.clone(),
                        name: self.config.display_name.clone(),
                        installed: true,
                        authenticated: true,
                        binary_path: None,
                        detail: Some(format!("Reachable at {}", self.base_url)),
                        models: if discovered.is_empty() {
                            fallback_models
                        } else {
                            discovered
                        },
                    }
                }
                _ => DetectedCli {
                    id: self.config.id.clone(),
                    name: self.config.display_name.clone(),
                    installed: false,
                    authenticated: false,
                    binary_path: None,
                    detail: Some(format!("Local endpoint not reachable at {}", self.base_url)),
                    models: fallback_models,
                },
            }
        } else {
            let auth = self.api_key.is_some() || self.config.api_key_env.is_none();
            DetectedCli {
                id: self.config.id.clone(),
                name: self.config.display_name.clone(),
                installed: true,
                authenticated: auth,
                binary_path: None,
                detail: Some(if auth {
                    format!("Configured endpoint ({})", self.base_url)
                } else {
                    format!(
                        "API key not set ({})",
                        self.config.api_key_env.as_deref().unwrap_or("API key")
                    )
                }),
                models: fallback_models,
            }
        }
    }

    async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        retry_transient(&self.config.id, 3, 500, || self.send_once(req)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Json, Router,
        extract::State,
        http::{HeaderMap, StatusCode as AxumStatus},
        routing::{get, post},
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering as AtomOrd},
    };
    use tokio::net::TcpListener;

    async fn spawn_mock_server(app: Router) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    fn http_cfg(id: &str, kind: ProviderKind, base_url: String) -> ProviderConfig {
        ProviderConfig {
            id: id.to_string(),
            kind,
            display_name: format!("Mock {id}"),
            enabled: true,
            model: Some("mock-model".to_string()),
            base_url: Some(base_url),
            api_key_env: None,
            binary_path: None,
            effort: None,
            max_concurrency: 2,
            timeout_secs: 15,
            extra_args: vec![],
        }
    }

    fn sample_req() -> StructuredRequest {
        StructuredRequest {
            system: "You are a bilingual subtitle translator.".to_string(),
            user: "Translate: ありがとう".to_string(),
            schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "translation": { "type": "string" },
                    "note": { "type": ["string", "null"] }
                },
                "required": ["translation"]
            }),
            schema_name: "batch translate!".to_string(),
            model: None,
            effort: None,
            max_tokens: Some(512),
            timeout_secs: Some(15),
        }
    }

    #[tokio::test]
    async fn openai_api_retries_429_and_falls_back_on_strict_schema_400() {
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State(calls): State<Arc<AtomicUsize>>,
                     headers: HeaderMap,
                     Json(body): Json<Value>| async move {
                        assert_eq!(
                            headers.get("authorization").unwrap().to_str().unwrap(),
                            "Bearer test-placeholder-001"
                        );
                        let n = calls.fetch_add(1, AtomOrd::SeqCst);
                        if n == 0 {
                            return (AxumStatus::TOO_MANY_REQUESTS, Json(json!({"error": "rate limit"})));
                        }
                        if body["response_format"]["type"] == "json_schema" {
                            // Ensure strict schema normalization ran!
                            assert_eq!(
                                body["response_format"]["json_schema"]["schema"]["additionalProperties"],
                                false
                            );
                            return (
                                AxumStatus::BAD_REQUEST,
                                Json(json!({"error": {"message": "json_schema response_format not supported"}})),
                            );
                        }
                        assert_eq!(body["response_format"]["type"], "json_object");
                        (
                            AxumStatus::OK,
                            Json(json!({
                                "model": "gpt-4.1-mini",
                                "choices": [{
                                    "message": { "content": "{\"translation\":\"Thank you\",\"note\":null}" }
                                }],
                                "usage": {
                                    "prompt_tokens": 100,
                                    "completion_tokens": 15,
                                    "prompt_tokens_details": { "cached_tokens": 50 },
                                    "total_tokens": 115
                                }
                            })),
                        )
                    },
                ),
            )
            .with_state(calls.clone());

        let base = spawn_mock_server(app).await;
        let provider = OpenAiApiProvider::new(
            http_cfg("openai", ProviderKind::OpenAiApi, format!("{base}/v1")),
            Some("test-placeholder-001".to_string()),
            None,
        );
        let resp = provider.complete_json_value(&sample_req()).await.unwrap();
        assert_eq!(resp.value["translation"], "Thank you");
        assert_eq!(resp.usage.cache_read_tokens, 50);
        assert_eq!(calls.load(AtomOrd::SeqCst), 3); // 429 -> 400 fallback -> 200
    }

    #[tokio::test]
    async fn openai_api_never_retries_401_and_redacts_secret() {
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(|State(calls): State<Arc<AtomicUsize>>| async move {
                    calls.fetch_add(1, AtomOrd::SeqCst);
                    (
                        AxumStatus::UNAUTHORIZED,
                        "invalid api key test-placeholder-002",
                    )
                }),
            )
            .with_state(calls.clone());

        let base = spawn_mock_server(app).await;
        let provider = OpenAiApiProvider::new(
            http_cfg("openai", ProviderKind::OpenAiApi, format!("{base}/v1")),
            Some("test-placeholder-002".to_string()),
            None,
        );
        let err = provider
            .complete_json_value(&sample_req())
            .await
            .unwrap_err();
        assert!(!err.is_retryable());
        assert_eq!(calls.load(AtomOrd::SeqCst), 1);
        assert!(!err.to_string().contains("test-placeholder-002"));
        assert!(err.to_string().contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn anthropic_api_sends_ephemeral_cache_and_reads_tool_use_input() {
        let app = Router::new().route(
            "/v1/messages",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                assert_eq!(
                    headers.get("x-api-key").unwrap().to_str().unwrap(),
                    "test-placeholder-003"
                );
                assert_eq!(
                    headers.get("anthropic-version").unwrap().to_str().unwrap(),
                    "2023-06-01"
                );
                assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
                assert_eq!(body["tool_choice"]["type"], "tool");
                assert_eq!(body["tool_choice"]["name"], "batch_translate_");

                (
                    AxumStatus::OK,
                    Json(json!({
                        "model": "claude-sonnet-4-5",
                        "content": [{
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "batch_translate_",
                            "input": { "translation": "Thanks!", "note": null }
                        }],
                        "usage": {
                            "input_tokens": 200,
                            "output_tokens": 25,
                            "cache_read_input_tokens": 180
                        }
                    })),
                )
            }),
        );

        let base = spawn_mock_server(app).await;
        let provider = AnthropicApiProvider::new(
            http_cfg("anthropic", ProviderKind::AnthropicApi, base),
            Some("test-placeholder-003".to_string()),
            None,
        );
        let resp = provider.complete_json_value(&sample_req()).await.unwrap();
        assert_eq!(resp.value["translation"], "Thanks!");
        assert_eq!(resp.usage.cache_read_tokens, 180);
    }

    #[tokio::test]
    async fn gemini_api_uses_header_not_query_and_cleans_schema() {
        let app = Router::new().route(
            "/v1beta/models/mock-model:generateContent",
            post(
                |headers: HeaderMap, uri: axum::http::Uri, Json(body): Json<Value>| async move {
                    assert!(
                        uri.query().is_none(),
                        "API key must NEVER be in query string"
                    );
                    assert_eq!(
                        headers.get("x-goog-api-key").unwrap().to_str().unwrap(),
                        "test-google-placeholder-001"
                    );
                    let rs = &body["generationConfig"]["responseSchema"];
                    assert!(rs.get("$schema").is_none());
                    assert!(rs.get("additionalProperties").is_none());
                    assert_eq!(rs["properties"]["note"]["nullable"], true);
                    assert_eq!(rs["properties"]["note"]["type"], "string");
                    (
                        AxumStatus::OK,
                        Json(json!({
                            "candidates": [{
                                "content": {
                                    "parts": [
                                        { "thought": true, "text": "internal thinking" },
                                        { "text": "{\"translation\":\"Thank you!\",\"note\":null}" }
                                    ]
                                }
                            }],
                            "usageMetadata": {
                                "promptTokenCount": 70,
                                "candidatesTokenCount": 14,
                                "thoughtsTokenCount": 9,
                                "cachedContentTokenCount": 20,
                                "totalTokenCount": 93
                            }
                        })),
                    )
                },
            ),
        );

        let base = spawn_mock_server(app).await;
        let provider = GeminiApiProvider::new(
            http_cfg("gemini-api", ProviderKind::GeminiApi, base),
            Some("test-google-placeholder-001".to_string()),
            None,
        );
        let resp = provider.complete_json_value(&sample_req()).await.unwrap();
        assert_eq!(resp.value["translation"], "Thank you!");
        assert_eq!(resp.usage.thinking_tokens, 9);
        assert_eq!(resp.usage.cache_read_tokens, 20);
    }

    #[tokio::test]
    async fn compat_content_errors_do_not_downgrade_following_batches() {
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State(calls): State<Arc<AtomicUsize>>, Json(body): Json<Value>| async move {
                        let n = calls.fetch_add(1, AtomOrd::SeqCst);
                        if n < 2 {
                            let status =
                                [AxumStatus::UNPROCESSABLE_ENTITY, AxumStatus::BAD_REQUEST][n];
                            return (
                                status,
                                Json(json!({"error": {"message":"model refused this cue"}})),
                            );
                        }
                        (
                            AxumStatus::OK,
                            Json(json!({"choices":[{"message":{"content":
                    json!({"format":body["response_format"]["type"]}).to_string()}}]})),
                        )
                    },
                ),
            )
            .with_state(calls.clone());
        let base = spawn_mock_server(app).await;
        let provider = OpenAiCompatProvider::new(
            http_cfg("local", ProviderKind::OpenAiCompat, format!("{base}/v1")),
            None,
            None,
        );
        for status in [422, 400] {
            let error = provider
                .complete_json_value(&sample_req())
                .await
                .unwrap_err();
            assert!(error.to_string().contains(&format!("HTTP {status}")));
        }
        for _ in 0..7 {
            let reply = provider.complete_json_value(&sample_req()).await.unwrap();
            assert_eq!(reply.value["format"], "json_schema");
        }
        assert_eq!(calls.load(AtomOrd::SeqCst), 9);
    }

    #[tokio::test]
    async fn compat_does_not_remember_an_unsuccessful_format_probe() {
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new().route("/v1/chat/completions", post(
            |State(calls): State<Arc<AtomicUsize>>, Json(body): Json<Value>| async move {
                match calls.fetch_add(1, AtomOrd::SeqCst) {
                    0 => (AxumStatus::UNPROCESSABLE_ENTITY, Json(json!({"error":{"param":"response_format","message":"not supported"}}))),
                    1 => (AxumStatus::OK, Json(json!({"choices":[{"message":{"content":"invalid"}}]}))),
                    _ => (AxumStatus::OK, Json(json!({"choices":[{"message":{"content":
                        json!({"format":body["response_format"]["type"]}).to_string()}}]}))),
                }
            }
        )).with_state(calls.clone());
        let base = spawn_mock_server(app).await;
        let provider = OpenAiCompatProvider::new(
            http_cfg("local", ProviderKind::OpenAiCompat, format!("{base}/v1")),
            None,
            None,
        );
        assert!(provider.complete_json_value(&sample_req()).await.is_err());
        let reply = provider.complete_json_value(&sample_req()).await.unwrap();
        assert_eq!(reply.value["format"], "json_schema");
        assert_eq!(calls.load(AtomOrd::SeqCst), 3);
    }

    #[tokio::test]
    async fn ollama_compat_downgrades_json_schema_to_json_object_to_raw_and_prefers_two_pass() {
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(json!({ "data": [{ "id": "qwen2.5:14b" }, { "id": "llama3.2:3b" }] }))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(
                    |State(calls): State<Arc<AtomicUsize>>, Json(body): Json<Value>| async move {
                        calls.fetch_add(1, AtomOrd::SeqCst);
                        if body.get("response_format").is_some() {
                            return (AxumStatus::BAD_REQUEST, Json(json!({"error": "unsupported"})));
                        }
                        (
                            AxumStatus::OK,
                            Json(json!({
                                "model": "qwen2.5:14b",
                                "choices": [{
                                    "message": { "content": "```json\n{\"translation\":\"Many thanks\"}\n```" }
                                }]
                            })),
                        )
                    },
                ),
            )
            .with_state(calls.clone());

        let base = spawn_mock_server(app).await;
        let provider = OpenAiCompatProvider::new(
            http_cfg("ollama", ProviderKind::OpenAiCompat, format!("{base}/v1")),
            None,
            None,
        );
        assert!(provider.prefers_two_pass());

        let health = provider.check_health().await;
        assert!(health.installed);
        assert!(health.authenticated);
        assert!(health.models.contains(&"qwen2.5:14b".to_string()));

        // First call downgrades tier 0 -> 1 -> 2 (3 calls total).
        let resp = provider.complete_json_value(&sample_req()).await.unwrap();
        assert_eq!(resp.value["translation"], "Many thanks");
        assert_eq!(calls.load(AtomOrd::SeqCst), 3);

        // Second call remembers tier 2 immediately (only +1 call!).
        let resp2 = provider.complete_json_value(&sample_req()).await.unwrap();
        assert_eq!(resp2.value["translation"], "Many thanks");
        assert_eq!(calls.load(AtomOrd::SeqCst), 4);
    }

    #[tokio::test]
    async fn anthropic_api_wraps_and_unwraps_non_object_root_schema() {
        let app = Router::new().route(
            "/v1/messages",
            post(|Json(body): Json<Value>| async move {
                assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
                assert_eq!(
                    body["tools"][0]["input_schema"]["properties"]["result"]["type"],
                    "array"
                );
                (
                    AxumStatus::OK,
                    Json(json!({
                        "model": "claude-sonnet-4-5",
                        "content": [{
                            "type": "tool_use",
                            "id": "toolu_arr",
                            "name": "array_out",
                            "input": { "result": ["one", "two"] }
                        }]
                    })),
                )
            }),
        );

        let base = spawn_mock_server(app).await;
        let provider = AnthropicApiProvider::new(
            http_cfg("anthropic", ProviderKind::AnthropicApi, base),
            Some("test-placeholder-004".to_string()),
            None,
        );
        let mut req = sample_req();
        req.schema_name = "array_out".to_string();
        req.schema = json!({ "type": "array", "items": { "type": "string" } });

        let resp = provider.complete_json_value(&req).await.unwrap();
        assert_eq!(resp.value, json!(["one", "two"]));
    }

    #[tokio::test]
    async fn gemini_api_falls_back_when_response_schema_rejected() {
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/v1beta/models/mock-model:generateContent",
                post(
                    |State(calls): State<Arc<AtomicUsize>>, Json(body): Json<Value>| async move {
                        calls.fetch_add(1, AtomOrd::SeqCst);
                        if body["generationConfig"].get("responseSchema").is_some() {
                            return (
                                AxumStatus::BAD_REQUEST,
                                Json(json!({"error": {"message": "Invalid responseSchema nesting"}})),
                            );
                        }
                        (
                            AxumStatus::OK,
                            Json(json!({
                                "candidates": [{
                                    "content": { "parts": [{ "text": "{\"translation\":\"Fallback OK\"}" }] }
                                }]
                            })),
                        )
                    },
                ),
            )
            .with_state(calls.clone());

        let base = spawn_mock_server(app).await;
        let provider = GeminiApiProvider::new(
            http_cfg("gemini-api", ProviderKind::GeminiApi, base),
            Some("test-google-placeholder-002".to_string()),
            None,
        );
        let resp = provider.complete_json_value(&sample_req()).await.unwrap();
        assert_eq!(resp.value["translation"], "Fallback OK");
        assert_eq!(calls.load(AtomOrd::SeqCst), 2);
    }

    #[test]
    fn remote_openai_compat_does_not_force_two_pass() {
        let openrouter = OpenAiCompatProvider::new(
            http_cfg(
                "openrouter",
                ProviderKind::OpenAiCompat,
                "https://openrouter.ai/api/v1".to_string(),
            ),
            Some("test-placeholder-12".to_string()),
            None,
        );
        assert!(!openrouter.prefers_two_pass());
    }
}
