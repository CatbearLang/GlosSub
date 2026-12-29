//! First-class subscription CLI LLM providers: `codex`, `claude`, `agy`, and `gemini`.

use crate::{
    error::{GlossubError, Result},
    media::{binary_in_dir, is_executable_file},
    models::{DetectedCli, ProviderConfig, ProviderKind},
    providers::{
        LlmProvider, LlmUsage, RawJsonResponse, StructuredRequest,
        json_util::{
            extract_json_value, normalize_openai_strict_schema, redact_secrets, strip_ansi_and_cr,
            truncate_chars,
        },
        retry_transient,
    },
};
use async_trait::async_trait;
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
};

/// Prompts larger than this threshold (bytes) use stdin/stream-json instead of argv to avoid `ARG_MAX`.
const LARGE_PROMPT_BYTES: usize = 60_000;

/// Health-check subprocess timeout in seconds.
const HEALTH_TIMEOUT_SECS: u64 = 12;

/// Output captured from a single CLI subprocess execution.
#[derive(Debug, Clone)]
struct CliRunOutput {
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// Resolves an executable binary path from an optional override, `PATH`, and common user bin dirs.
pub fn resolve_binary(default_name: &str, override_path: Option<&str>) -> Option<PathBuf> {
    if let Some(custom) = override_path.map(str::trim).filter(|s| !s.is_empty()) {
        let expanded = expand_tilde(custom);
        if expanded.is_absolute()
            || custom.contains(std::path::MAIN_SEPARATOR)
            || custom.contains('/')
        {
            return is_executable_file(&expanded).then_some(expanded);
        }
        return find_in_search_dirs(custom);
    }
    find_in_search_dirs(default_name)
}

fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(path)
}

fn find_in_search_dirs(name: &str) -> Option<PathBuf> {
    let mut dirs_to_check: Vec<PathBuf> = Vec::new();
    if let Some(path_var) = std::env::var_os("PATH") {
        dirs_to_check.extend(std::env::split_paths(&path_var));
    }
    if let Some(home) = dirs::home_dir() {
        dirs_to_check.push(home.join(".local/bin"));
        dirs_to_check.push(home.join(".cargo/bin"));
        dirs_to_check.push(home.join(".npm-global/bin"));
    }
    dirs_to_check.push(PathBuf::from("/opt/homebrew/bin"));
    dirs_to_check.push(PathBuf::from("/usr/local/bin"));

    dirs_to_check
        .iter()
        .find_map(|dir| binary_in_dir(dir, name))
}

/// Builds an enriched `PATH` string including `~/.local/bin` and Homebrew bins so CLI tools find `node` etc.
fn enriched_path_env() -> Option<std::ffi::OsString> {
    let mut paths: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    let mut extras = Vec::new();
    if let Some(home) = dirs::home_dir() {
        extras.push(home.join(".local/bin"));
        extras.push(home.join(".cargo/bin"));
    }
    extras.push(PathBuf::from("/opt/homebrew/bin"));
    extras.push(PathBuf::from("/usr/local/bin"));
    for extra in extras {
        if !paths.contains(&extra) {
            paths.push(extra);
        }
    }
    std::env::join_paths(paths).ok()
}

/// Runs a CLI subprocess with optional stdin payload, concurrent stdout/stderr draining, and hard timeout.
async fn run_cli_process(
    provider_id: &str,
    binary: &Path,
    args: &[String],
    stdin_payload: Option<&str>,
    timeout_secs: u64,
) -> Result<CliRunOutput> {
    let mut cmd = Command::new(binary);
    cmd.args(args)
        .stdin(if stdin_payload.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if let Some(path_env) = enriched_path_env() {
        cmd.env("PATH", path_env);
    }

    let mut child = cmd.spawn().map_err(|e| GlossubError::Provider {
        provider: provider_id.to_string(),
        message: format!("failed to spawn '{}': {e}", binary.display()),
        retryable: false,
    })?;

    let mut stdout_pipe = child.stdout.take().expect("stdout piped");
    let mut stderr_pipe = child.stderr.take().expect("stderr piped");
    let stdin_pipe = child.stdin.take();

    let io_future = async {
        let write_stdin = async {
            if let (Some(mut stdin), Some(payload)) = (stdin_pipe, stdin_payload) {
                // Ignore BrokenPipe if child exits before reading all stdin; we'll surface its stderr.
                let _ = stdin.write_all(payload.as_bytes()).await;
                let _ = stdin.shutdown().await;
            }
            std::io::Result::Ok(())
        };

        let read_stdout = async {
            let mut buf = Vec::new();
            stdout_pipe.read_to_end(&mut buf).await?;
            std::io::Result::Ok(buf)
        };

        let read_stderr = async {
            let mut buf = Vec::new();
            stderr_pipe.read_to_end(&mut buf).await?;
            std::io::Result::Ok(buf)
        };

        let ((), out_bytes, err_bytes) = tokio::try_join!(write_stdin, read_stdout, read_stderr)?;
        let status = child.wait().await?;
        std::io::Result::Ok((status, out_bytes, err_bytes))
    };

    let timeout = Duration::from_secs(timeout_secs.max(1));
    match tokio::time::timeout(timeout, io_future).await {
        Ok(Ok((status, out_bytes, err_bytes))) => Ok(CliRunOutput {
            exit_code: status.code(),
            stdout: String::from_utf8_lossy(&out_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&err_bytes).into_owned(),
        }),
        Ok(Err(io_err)) => Err(GlossubError::Provider {
            provider: provider_id.to_string(),
            message: format!("CLI I/O error: {io_err}"),
            retryable: true,
        }),
        Err(_) => {
            let _ = child.kill().await;
            Err(GlossubError::Provider {
                provider: provider_id.to_string(),
                message: format!("CLI timed out after {timeout_secs}s"),
                retryable: true,
            })
        }
    }
}

/// Classifies a CLI failure message as retryable (rate limits/network/5xx) vs non-retryable (auth/invalid args).
fn classify_cli_error_retryable(
    exit_code: Option<i32>,
    msg: &str,
    non_retryable_codes: &[i32],
) -> bool {
    if let Some(code) = exit_code
        && non_retryable_codes.contains(&code)
    {
        return false;
    }
    let lower = msg.to_ascii_lowercase();
    let permanent_markers = [
        "unauthorized",
        "forbidden",
        "not logged in",
        "not authenticated",
        "login required",
        "please sign in",
        "sign in",
        "invalid api key",
        "authentication",
        "invalid_api_key",
        "permission denied",
        "model not found",
        "unknown model",
        "unsupported model",
        "invalid schema",
        "unknown flag",
        "unrecognized option",
        "invalid argument",
        "401",
        "403",
    ];
    if permanent_markers.iter().any(|m| lower.contains(m)) {
        return false;
    }

    let transient_markers = [
        "rate limit",
        "rate_limit",
        "too many requests",
        "429",
        "overloaded",
        "temporarily unavailable",
        "service unavailable",
        "500",
        "502",
        "503",
        "504",
        "timeout",
        "timed out",
        "connection reset",
        "econnreset",
        "etimedout",
        "network",
        "try again",
        "upstream",
        "capacity",
    ];
    transient_markers.iter().any(|m| lower.contains(m))
}

fn format_cli_prompt(req: &StructuredRequest) -> String {
    if req.system.trim().is_empty() {
        req.user.clone()
    } else {
        format!(
            "<system_instructions>\n{}\n</system_instructions>\n\n<user_request>\n{}\n</user_request>\n\nReturn ONLY a valid JSON object matching the required schema.",
            req.system.trim(),
            req.user.trim()
        )
    }
}

fn format_gemini_cli_prompt(req: &StructuredRequest) -> String {
    let schema_str = serde_json::to_string(&req.schema).unwrap_or_default();
    format!(
        "{}\n\n<required_json_schema name=\"{}\">\n{}\n</required_json_schema>\n\nRespond with ONLY valid JSON matching the schema above (no markdown fences, no commentary).",
        format_cli_prompt(req),
        req.schema_name,
        schema_str
    )
}

fn extract_usage_from_obj(obj: &Value) -> LlmUsage {
    let input_tokens = obj
        .get("input_tokens")
        .or_else(|| obj.get("prompt_tokens"))
        .or_else(|| obj.get("prompt"))
        .or_else(|| obj.get("input"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output_tokens = obj
        .get("output_tokens")
        .or_else(|| obj.get("completion_tokens"))
        .or_else(|| obj.get("candidates"))
        .or_else(|| obj.get("output"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let thinking_tokens = obj
        .get("thinking_tokens")
        .or_else(|| obj.get("reasoning_tokens"))
        .or_else(|| obj.get("thoughts"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let cache_read_tokens = obj
        .get("cache_read_tokens")
        .or_else(|| obj.get("cache_read_input_tokens"))
        .or_else(|| obj.get("cached_input_tokens"))
        .or_else(|| obj.get("cached"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let total_tokens = obj
        .get("total_tokens")
        .or_else(|| obj.get("total"))
        .and_then(|v| v.as_u64())
        .unwrap_or_else(|| input_tokens + output_tokens + thinking_tokens);

    LlmUsage {
        input_tokens,
        output_tokens,
        thinking_tokens,
        cache_read_tokens,
        total_tokens,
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

// ---------------------------------------------------------------------------
// 1. OpenAI Codex CLI Provider (`codex`)
// ---------------------------------------------------------------------------

pub struct CodexCliProvider {
    config: ProviderConfig,
    default_model: String,
}

fn is_codex_default_model_placeholder(model: &str) -> bool {
    let trimmed = model.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("default")
        || trimmed.eq_ignore_ascii_case("auto")
}

fn codex_model_list(configured: &str, catalog: &str) -> Vec<String> {
    let mut models = default_models_with_configured(configured, &["default"]);
    if let Ok(value) = serde_json::from_str::<Value>(catalog)
        && let Some(entries) = value.get("models").and_then(Value::as_array)
    {
        for entry in entries {
            if entry["visibility"] == "list"
                && let Some(slug) = entry["slug"].as_str().map(str::trim)
                && !slug.is_empty()
                && !models.iter().any(|model| model == slug)
            {
                models.push(slug.to_string());
            }
        }
    }
    models
}

impl CodexCliProvider {
    pub fn new(config: ProviderConfig, model_override: Option<&str>) -> Self {
        let default_model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| config.model.clone().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "default".to_string());
        Self {
            config,
            default_model,
        }
    }

    fn resolve_bin(&self) -> Option<PathBuf> {
        resolve_binary("codex", self.config.binary_path.as_deref())
    }

    async fn run_once(&self, binary: &Path, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let requested_model = req
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.default_model)
            .to_string();
        let timeout_secs = req.timeout_secs.unwrap_or(self.config.timeout_secs);

        let strict_schema = normalize_openai_strict_schema(&req.schema);
        let tmp_dir = tempfile::tempdir().map_err(|e| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: format!("failed to create temp dir for codex: {e}"),
            retryable: false,
        })?;
        let schema_path = tmp_dir.path().join("schema.json");
        let output_path = tmp_dir.path().join("last_message.json");

        let schema_bytes = serde_json::to_vec_pretty(&strict_schema)?;
        tokio::fs::write(&schema_path, schema_bytes).await?;

        let prompt = format_cli_prompt(req);
        // Keep an explicit model pinned even when the account rejects it.
        let explicit_model = (!is_codex_default_model_placeholder(&requested_model))
            .then_some(requested_model.as_str());
        let mut args = vec!["exec".to_string(), "-".to_string()];
        if let Some(m) = explicit_model {
            args.push("-m".to_string());
            args.push(m.to_string());
        }
        args.extend([
            "-s".to_string(),
            "read-only".to_string(),
            "--skip-git-repo-check".to_string(),
            "--ephemeral".to_string(),
            "--no-subagents".to_string(),
            "--color".to_string(),
            "never".to_string(),
            "--output-schema".to_string(),
            schema_path.to_string_lossy().into_owned(),
            "-o".to_string(),
            output_path.to_string_lossy().into_owned(),
            "--json".to_string(),
        ]);
        args.extend(self.config.extra_args.iter().cloned());

        let mut run =
            run_cli_process(&self.config.id, binary, &args, Some(&prompt), timeout_secs).await?;
        // Older Codex versions reject this flag before starting a turn.
        if run.exit_code != Some(0)
            && run.stderr.contains("unexpected argument '--no-subagents'")
            && let Some(i) = args.iter().position(|arg| arg == "--no-subagents")
        {
            args.splice(i..=i, ["--disable".to_string(), "multi_agent".to_string()]);
            run = run_cli_process(&self.config.id, binary, &args, Some(&prompt), timeout_secs)
                .await?;
        }

        let (jsonl_text, usage, jsonl_error) = parse_codex_jsonl(&run.stdout);

        let file_text = tokio::fs::read_to_string(output_path)
            .await
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        if run.exit_code != Some(0) && file_text.is_none() {
            let detail = jsonl_error
                .or_else(|| {
                    let err = strip_ansi_and_cr(&run.stderr).trim().to_string();
                    (!err.is_empty()).then_some(err)
                })
                .unwrap_or_else(|| truncate_chars(strip_ansi_and_cr(&run.stdout).trim(), 400));
            let safe_detail = redact_secrets(&detail, &[]);
            let retryable = classify_cli_error_retryable(run.exit_code, &safe_detail, &[]);
            return Err(GlossubError::Provider {
                provider: self.config.id.clone(),
                message: format!(
                    "codex exited with status {:?}: {}",
                    run.exit_code,
                    truncate_chars(&safe_detail, 500)
                ),
                retryable,
            });
        }

        let raw_text = file_text
            .or(jsonl_text)
            .unwrap_or_else(|| run.stdout.trim().to_string());

        let value = extract_json_value(&raw_text).map_err(|e| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: format!("codex returned non-JSON output: {e}"),
            retryable: false,
        })?;

        let model_used = explicit_model.unwrap_or("default").to_string();
        Ok(RawJsonResponse {
            value,
            raw_text,
            usage,
            model_used,
            // Codex exec JSONL does not confirm the served model name unless explicitly reported.
            model_verified: false,
        })
    }
}

fn parse_codex_jsonl(stdout: &str) -> (Option<String>, LlmUsage, Option<String>) {
    let mut last_agent_message: Option<String> = None;
    let mut usage = LlmUsage::default();
    let mut last_error: Option<String> = None;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(event) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let ev_type = event.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ev_type {
            "item.completed" => {
                if let Some(item) = event.get("item")
                    && item.get("type").and_then(|v| v.as_str()) == Some("agent_message")
                {
                    if let Some(text) = item.get("text").and_then(|v| v.as_str()) {
                        last_agent_message = Some(text.to_string());
                    } else if let Some(content) = item.get("content").and_then(|v| v.as_array()) {
                        let joined: String = content
                            .iter()
                            .filter_map(|part| part.get("text").and_then(|v| v.as_str()))
                            .collect::<Vec<_>>()
                            .join("\n");
                        if !joined.is_empty() {
                            last_agent_message = Some(joined);
                        }
                    }
                }
            }
            "turn.completed" => {
                if let Some(u) = event.get("usage") {
                    usage.accumulate(&extract_usage_from_obj(u));
                }
            }
            "error" | "turn.failed" => {
                if let Some(msg) = event
                    .get("message")
                    .or_else(|| event.get("error").and_then(|e| e.get("message")))
                    .or_else(|| event.get("error"))
                    .and_then(|v| v.as_str())
                {
                    last_error = Some(msg.to_string());
                }
            }
            _ => {}
        }
    }

    (last_agent_message, usage, last_error)
}

#[async_trait]
impl LlmProvider for CodexCliProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::CodexCli
    }

    fn default_model(&self) -> &str {
        &self.default_model
    }

    fn recommended_concurrency(&self) -> usize {
        self.config.max_concurrency.max(1)
    }

    async fn check_health(&self) -> DetectedCli {
        let mut models = codex_model_list(&self.default_model, "");
        let Some(binary) = self.resolve_bin() else {
            return DetectedCli {
                id: self.config.id.clone(),
                name: self.config.display_name.clone(),
                installed: false,
                authenticated: false,
                binary_path: None,
                detail: Some("codex binary not found in PATH or ~/.local/bin".to_string()),
                models,
            };
        };

        let bin_str = binary.to_string_lossy().into_owned();
        let args = vec!["login".to_string(), "status".to_string()];
        match run_cli_process(&self.config.id, &binary, &args, None, HEALTH_TIMEOUT_SECS).await {
            Ok(out) => {
                let combined = strip_ansi_and_cr(if !out.stdout.trim().is_empty() {
                    &out.stdout
                } else {
                    &out.stderr
                })
                .trim()
                .to_string();
                let authenticated = out.exit_code == Some(0);
                if authenticated
                    && let Ok(catalog) = run_cli_process(
                        &self.config.id,
                        &binary,
                        &["debug".into(), "models".into()],
                        None,
                        5,
                    )
                    .await
                    && catalog.exit_code == Some(0)
                {
                    models = codex_model_list(&self.default_model, &catalog.stdout);
                }
                DetectedCli {
                    id: self.config.id.clone(),
                    name: self.config.display_name.clone(),
                    installed: true,
                    authenticated,
                    binary_path: Some(bin_str),
                    detail: if combined.is_empty() {
                        Some(if authenticated {
                            "Authenticated".to_string()
                        } else {
                            "Not logged in (run `codex login`)".to_string()
                        })
                    } else {
                        Some(truncate_chars(&redact_secrets(&combined, &[]), 200))
                    },
                    models,
                }
            }
            Err(err) => DetectedCli {
                id: self.config.id.clone(),
                name: self.config.display_name.clone(),
                installed: true,
                authenticated: false,
                binary_path: Some(bin_str),
                detail: Some(truncate_chars(&err.to_string(), 200)),
                models,
            },
        }
    }

    async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let binary = self.resolve_bin().ok_or_else(|| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: "codex CLI binary not found; install Codex CLI or set binary_path".to_string(),
            retryable: false,
        })?;

        retry_transient(&self.config.id, 3, 750, || self.run_once(&binary, req)).await
    }
}

// ---------------------------------------------------------------------------
// 2. Claude Code CLI Provider (`claude`)
// ---------------------------------------------------------------------------

pub struct ClaudeCliProvider {
    config: ProviderConfig,
    default_model: String,
}

impl ClaudeCliProvider {
    pub fn new(config: ProviderConfig, model_override: Option<&str>) -> Self {
        let default_model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| config.model.clone().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "sonnet".to_string());
        Self {
            config,
            default_model,
        }
    }

    fn resolve_bin(&self) -> Option<PathBuf> {
        resolve_binary("claude", self.config.binary_path.as_deref())
    }

    async fn run_once(&self, binary: &Path, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let model = req
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.default_model)
            .to_string();
        let timeout_secs = req.timeout_secs.unwrap_or(self.config.timeout_secs);
        let schema_str = serde_json::to_string(&req.schema)?;

        // IMPORTANT: NEVER pass `--bare` — `--bare` disables OAuth/Pro/Max subscription auth!
        let mut args = vec![
            "-p".to_string(),
            "--output-format".to_string(),
            "json".to_string(),
            "--json-schema".to_string(),
            schema_str,
            "--model".to_string(),
            model.clone(),
            "--no-session-persistence".to_string(),
            "--tools".to_string(),
            "".to_string(),
        ];
        args.extend(self.config.extra_args.iter().cloned());

        let prompt = format_cli_prompt(req);
        let run =
            run_cli_process(&self.config.id, binary, &args, Some(&prompt), timeout_secs).await?;

        parse_claude_envelope(&self.config.id, &model, &run)
    }
}

fn parse_claude_envelope(
    provider_id: &str,
    requested_model: &str,
    run: &CliRunOutput,
) -> Result<RawJsonResponse> {
    let stdout_trimmed = strip_ansi_and_cr(&run.stdout);
    let envelope = extract_json_value(stdout_trimmed.trim()).ok();

    if let Some(ref env) = envelope
        && env.get("is_error").and_then(|v| v.as_bool()) == Some(true)
    {
        let msg = env
            .get("result")
            .or_else(|| env.get("error"))
            .and_then(|v| v.as_str())
            .unwrap_or("claude returned is_error=true");
        let safe = redact_secrets(msg, &[]);
        return Err(GlossubError::Provider {
            provider: provider_id.to_string(),
            message: format!("claude CLI error: {}", truncate_chars(&safe, 500)),
            retryable: classify_cli_error_retryable(run.exit_code, &safe, &[]),
        });
    }

    if run.exit_code != Some(0) {
        let stderr_clean = strip_ansi_and_cr(&run.stderr).trim().to_string();
        let detail = if !stderr_clean.is_empty() {
            stderr_clean
        } else {
            stdout_trimmed.trim().to_string()
        };
        let safe = redact_secrets(&detail, &[]);
        return Err(GlossubError::Provider {
            provider: provider_id.to_string(),
            message: format!(
                "claude exited with status {:?}: {}",
                run.exit_code,
                truncate_chars(&safe, 500)
            ),
            retryable: classify_cli_error_retryable(run.exit_code, &safe, &[]),
        });
    }

    if let Some(env) = envelope {
        let usage = env
            .get("usage")
            .map(extract_usage_from_obj)
            .unwrap_or_default();
        let reported_model = env
            .get("model")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| {
                env.get("modelUsage")
                    .and_then(|m| m.as_object())
                    .and_then(|map| map.keys().next().cloned())
            });
        let model_verified = reported_model.is_some();
        let model_used = reported_model.unwrap_or_else(|| requested_model.to_string());

        // Prefer `structured_output` (used with `--json-schema`), fallback to `result`.
        if let Some(so) = env.get("structured_output")
            && !so.is_null()
        {
            return match so {
                Value::String(s) => {
                    let val = extract_json_value(s).map_err(|e| GlossubError::Provider {
                        provider: provider_id.to_string(),
                        message: format!("claude structured_output was invalid JSON: {e}"),
                        retryable: false,
                    })?;
                    Ok(RawJsonResponse {
                        value: val,
                        raw_text: s.clone(),
                        usage,
                        model_used,
                        model_verified,
                    })
                }
                other => Ok(RawJsonResponse {
                    value: other.clone(),
                    raw_text: serde_json::to_string(other)?,
                    usage,
                    model_used,
                    model_verified,
                }),
            };
        }

        if let Some(res) = env.get("result")
            && !res.is_null()
        {
            return match res {
                Value::String(s) => {
                    let val = extract_json_value(s).map_err(|e| GlossubError::Provider {
                        provider: provider_id.to_string(),
                        message: format!("claude result was not valid JSON: {e}"),
                        retryable: false,
                    })?;
                    Ok(RawJsonResponse {
                        value: val,
                        raw_text: s.clone(),
                        usage,
                        model_used,
                        model_verified,
                    })
                }
                other => Ok(RawJsonResponse {
                    value: other.clone(),
                    raw_text: serde_json::to_string(other)?,
                    usage,
                    model_used,
                    model_verified,
                }),
            };
        }

        // If envelope itself didn't have `structured_output`/`result`, return it directly.
        return Ok(RawJsonResponse {
            raw_text: serde_json::to_string(&env)?,
            value: env,
            usage,
            model_used,
            model_verified,
        });
    }

    Err(GlossubError::Provider {
        provider: provider_id.to_string(),
        message: format!(
            "claude returned unparseable output: {}",
            truncate_chars(stdout_trimmed.trim(), 300)
        ),
        retryable: false,
    })
}

#[async_trait]
impl LlmProvider for ClaudeCliProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::ClaudeCli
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
            &[
                "sonnet",
                "haiku",
                "opus",
                "claude-sonnet-4-5",
                "claude-haiku-4-5",
            ],
        );
        let Some(binary) = self.resolve_bin() else {
            return DetectedCli {
                id: self.config.id.clone(),
                name: self.config.display_name.clone(),
                installed: false,
                authenticated: false,
                binary_path: None,
                detail: Some("claude binary not found in PATH or ~/.local/bin".to_string()),
                models,
            };
        };

        let bin_str = binary.to_string_lossy().into_owned();
        let args = vec!["--version".to_string()];
        match run_cli_process(&self.config.id, &binary, &args, None, HEALTH_TIMEOUT_SECS).await {
            Ok(out) => {
                let version = strip_ansi_and_cr(if !out.stdout.trim().is_empty() {
                    &out.stdout
                } else {
                    &out.stderr
                })
                .trim()
                .to_string();
                let ok = out.exit_code == Some(0);
                DetectedCli {
                    id: self.config.id.clone(),
                    name: self.config.display_name.clone(),
                    installed: true,
                    authenticated: ok,
                    binary_path: Some(bin_str),
                    detail: Some(if version.is_empty() {
                        "Claude Code CLI ready".to_string()
                    } else {
                        truncate_chars(&version, 200)
                    }),
                    models,
                }
            }
            Err(err) => DetectedCli {
                id: self.config.id.clone(),
                name: self.config.display_name.clone(),
                installed: true,
                authenticated: false,
                binary_path: Some(bin_str),
                detail: Some(truncate_chars(&err.to_string(), 200)),
                models,
            },
        }
    }

    async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let binary = self.resolve_bin().ok_or_else(|| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: "claude CLI binary not found; install Claude Code CLI or set binary_path"
                .to_string(),
            retryable: false,
        })?;

        retry_transient(&self.config.id, 3, 750, || self.run_once(&binary, req)).await
    }
}

// ---------------------------------------------------------------------------
// 3. Antigravity CLI Provider (`agy`)
// ---------------------------------------------------------------------------

pub struct AgyCliProvider {
    config: ProviderConfig,
    default_model: String,
}

fn agy_model_embeds_effort(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    ["-none", "-low", "-medium", "-high", "-xhigh", "-max"]
        .iter()
        .any(|suffix| lower.ends_with(suffix))
}

fn is_agy_effort_conflict_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("conflicts with --effort")
        || (lower.contains("invalid model selection") && lower.contains("--effort"))
}

impl AgyCliProvider {
    pub fn new(config: ProviderConfig, model_override: Option<&str>) -> Self {
        let default_model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| config.model.clone().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "gemini-4-hydrogen-medium".to_string());
        Self {
            config,
            default_model,
        }
    }

    fn resolve_bin(&self) -> Option<PathBuf> {
        resolve_binary("agy", self.config.binary_path.as_deref())
    }

    async fn run_once(&self, binary: &Path, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let model = req
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.default_model)
            .to_string();
        // Omit `--effort` whenever the model ID already encodes an effort suffix
        // (e.g. `gemini-4-hydrogen-medium`, `gemini-4-carbon-low`, `claude-sonnet-5-5-low`),
        // because `agy` rejects `--model <suffixed>` combined with `--effort`.
        let effort = if agy_model_embeds_effort(&model) {
            None
        } else {
            req.effort
                .as_deref()
                .or(self.config.effort.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        };
        let timeout_secs = req.timeout_secs.unwrap_or(self.config.timeout_secs).max(10);

        let tmp_dir = tempfile::tempdir().map_err(|e| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: format!("failed to create temp dir for agy: {e}"),
            retryable: false,
        })?;
        let schema_path = tmp_dir.path().join("schema.json");
        tokio::fs::write(&schema_path, serde_json::to_vec_pretty(&req.schema)?).await?;

        let prompt = format_cli_prompt(req);
        let use_stream_json = prompt.len() > LARGE_PROMPT_BYTES;

        match self
            .exec_agy_attempt(
                binary,
                &model,
                effort,
                &schema_path,
                &prompt,
                use_stream_json,
                timeout_secs,
            )
            .await
        {
            Ok(resp) => Ok(resp),
            Err(err) if effort.is_some() && is_agy_effort_conflict_error(&err.to_string()) => {
                tracing::warn!(
                    provider = %self.config.id,
                    model = %model,
                    "agy reported --model/--effort conflict; retrying without --effort"
                );
                self.exec_agy_attempt(
                    binary,
                    &model,
                    None,
                    &schema_path,
                    &prompt,
                    use_stream_json,
                    timeout_secs,
                )
                .await
            }
            Err(err) => Err(err),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn exec_agy_attempt(
        &self,
        binary: &Path,
        model: &str,
        effort: Option<&str>,
        schema_path: &Path,
        prompt: &str,
        use_stream_json: bool,
        timeout_secs: u64,
    ) -> Result<RawJsonResponse> {
        let mut args: Vec<String> = Vec::new();
        let stdin_payload: Option<String> = if use_stream_json {
            args.extend([
                "-p".to_string(),
                "".to_string(),
                "--input-format".to_string(),
                "stream-json".to_string(),
                "--output-format".to_string(),
                "stream-json".to_string(),
            ]);
            let ndjson = serde_json::json!({
                "type": "user",
                "message": {
                    "role": "user",
                    "content": prompt
                }
            });
            Some(format!("{}\n", serde_json::to_string(&ndjson)?))
        } else {
            args.extend([
                "-p".to_string(),
                prompt.to_string(),
                "--output-format".to_string(),
                "json".to_string(),
            ]);
            None
        };

        args.extend(["--model".to_string(), model.to_string()]);
        if let Some(eff) = effort {
            args.extend(["--effort".to_string(), eff.to_string()]);
        }
        args.extend([
            "--json-schema".to_string(),
            schema_path.to_string_lossy().into_owned(),
            "--disable-slash-commands".to_string(),
            "--sandbox".to_string(),
            "--print-timeout".to_string(),
            format!("{timeout_secs}s"),
        ]);
        args.extend(self.config.extra_args.iter().cloned());

        // Give the outer tokio timeout slight headroom over `--print-timeout`.
        let run = run_cli_process(
            &self.config.id,
            binary,
            &args,
            stdin_payload.as_deref(),
            timeout_secs + 15,
        )
        .await?;

        parse_agy_output(&self.config.id, model, &run, use_stream_json)
    }
}

/// Parses `agy models` stdout (cleaning ANSI codes and `\r` spinner lines).
pub fn parse_agy_models_output(raw: &str) -> Vec<String> {
    let cleaned = strip_ansi_and_cr(raw);
    let mut models = Vec::new();
    for line in cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.contains("Fetching available models") {
            continue;
        }
        let Some(first) = trimmed.split_whitespace().next() else {
            continue;
        };
        let valid_id = first.len() >= 3
            && first.contains('-')
            && first
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.');
        if valid_id && !models.iter().any(|m| m == first) {
            models.push(first.to_string());
        }
    }
    models
}

fn parse_agy_output(
    provider_id: &str,
    requested_model: &str,
    run: &CliRunOutput,
    is_stream_json: bool,
) -> Result<RawJsonResponse> {
    let cleaned_stdout = strip_ansi_and_cr(&run.stdout);
    let envelope: Option<Value> = if is_stream_json {
        // Scan NDJSON lines for the final result object carrying status / structured_output / response.
        cleaned_stdout
            .lines()
            .rev()
            .filter_map(|l| serde_json::from_str::<Value>(l.trim()).ok())
            .find(|v| {
                v.get("status").is_some()
                    || v.get("structured_output").is_some()
                    || v.get("response").is_some()
                    || v.get("type").and_then(|t| t.as_str()) == Some("result")
            })
            .or_else(|| extract_json_value(cleaned_stdout.trim()).ok())
    } else {
        extract_json_value(cleaned_stdout.trim()).ok()
    };

    if let Some(ref env) = envelope
        && let Some(status) = env.get("status").and_then(|v| v.as_str())
        && !status.eq_ignore_ascii_case("SUCCESS")
    {
        let err_msg = env
            .get("error")
            .or_else(|| env.get("message"))
            .or_else(|| env.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or(status);
        let safe = redact_secrets(err_msg, &[]);
        return Err(GlossubError::Provider {
            provider: provider_id.to_string(),
            message: format!(
                "agy returned status '{status}': {}",
                truncate_chars(&safe, 500)
            ),
            retryable: classify_cli_error_retryable(run.exit_code, &safe, &[]),
        });
    }

    if run.exit_code != Some(0) {
        let stderr_clean = strip_ansi_and_cr(&run.stderr).trim().to_string();
        let detail = if !stderr_clean.is_empty() {
            stderr_clean
        } else {
            cleaned_stdout.trim().to_string()
        };
        let safe = redact_secrets(&detail, &[]);
        return Err(GlossubError::Provider {
            provider: provider_id.to_string(),
            message: format!(
                "agy exited with status {:?}: {}",
                run.exit_code,
                truncate_chars(&safe, 500)
            ),
            retryable: classify_cli_error_retryable(run.exit_code, &safe, &[]),
        });
    }

    let env = envelope.ok_or_else(|| GlossubError::Provider {
        provider: provider_id.to_string(),
        message: format!(
            "agy returned non-JSON stdout: {}",
            truncate_chars(cleaned_stdout.trim(), 300)
        ),
        retryable: false,
    })?;

    let usage = env
        .get("usage")
        .map(extract_usage_from_obj)
        .unwrap_or_default();
    let reported_model = env
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let model_verified = reported_model.is_some();
    let model_used = reported_model.unwrap_or_else(|| requested_model.to_string());

    if let Some(so) = env.get("structured_output")
        && !so.is_null()
    {
        return match so {
            Value::String(s) => {
                let value = extract_json_value(s).map_err(|e| GlossubError::Provider {
                    provider: provider_id.to_string(),
                    message: format!("agy structured_output invalid JSON: {e}"),
                    retryable: false,
                })?;
                Ok(RawJsonResponse {
                    value,
                    raw_text: s.clone(),
                    usage,
                    model_used,
                    model_verified,
                })
            }
            other => Ok(RawJsonResponse {
                value: other.clone(),
                raw_text: serde_json::to_string(other)?,
                usage,
                model_used,
                model_verified,
            }),
        };
    }

    if let Some(resp) = env.get("response").or_else(|| env.get("result"))
        && !resp.is_null()
    {
        return match resp {
            Value::String(s) => {
                let value = extract_json_value(s).map_err(|e| GlossubError::Provider {
                    provider: provider_id.to_string(),
                    message: format!("agy response was not valid JSON: {e}"),
                    retryable: false,
                })?;
                Ok(RawJsonResponse {
                    value,
                    raw_text: s.clone(),
                    usage,
                    model_used,
                    model_verified,
                })
            }
            other => Ok(RawJsonResponse {
                value: other.clone(),
                raw_text: serde_json::to_string(other)?,
                usage,
                model_used,
                model_verified,
            }),
        };
    }

    Ok(RawJsonResponse {
        raw_text: serde_json::to_string(&env)?,
        value: env,
        usage,
        model_used,
        model_verified,
    })
}

#[async_trait]
impl LlmProvider for AgyCliProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::AgyCli
    }

    fn default_model(&self) -> &str {
        &self.default_model
    }

    fn recommended_concurrency(&self) -> usize {
        self.config.max_concurrency.max(1)
    }

    async fn check_health(&self) -> DetectedCli {
        let fallback_models = default_models_with_configured(
            &self.default_model,
            &[
                "gemini-4-carbon-low",
                "gemini-4-neon-low",
                "gemini-4-hydrogen-low",
                "gemini-4-hydrogen-medium",
            ],
        );

        let Some(binary) = self.resolve_bin() else {
            return DetectedCli {
                id: self.config.id.clone(),
                name: self.config.display_name.clone(),
                installed: false,
                authenticated: false,
                binary_path: None,
                detail: Some("agy binary not found in PATH or ~/.local/bin".to_string()),
                models: fallback_models,
            };
        };

        let bin_str = binary.to_string_lossy().into_owned();
        let status_args = vec!["login".to_string(), "--status".to_string()];
        let (authenticated, detail) = match run_cli_process(
            &self.config.id,
            &binary,
            &status_args,
            None,
            HEALTH_TIMEOUT_SECS,
        )
        .await
        {
            Ok(out) => {
                let text = strip_ansi_and_cr(if !out.stdout.trim().is_empty() {
                    &out.stdout
                } else {
                    &out.stderr
                })
                .trim()
                .to_string();
                let auth = out.exit_code == Some(0);
                let det = if text.is_empty() {
                    if auth {
                        "Authenticated".to_string()
                    } else {
                        "Not logged in (run `agy login`)".to_string()
                    }
                } else {
                    truncate_chars(&redact_secrets(&text, &[]), 200)
                };
                (auth, Some(det))
            }
            Err(err) => (false, Some(truncate_chars(&err.to_string(), 200))),
        };

        let models = if authenticated {
            let model_args = vec!["models".to_string()];
            match run_cli_process(&self.config.id, &binary, &model_args, None, 15).await {
                Ok(out) if out.exit_code == Some(0) => {
                    let parsed = parse_agy_models_output(&out.stdout);
                    if parsed.is_empty() {
                        fallback_models
                    } else {
                        parsed
                    }
                }
                _ => fallback_models,
            }
        } else {
            fallback_models
        };

        DetectedCli {
            id: self.config.id.clone(),
            name: self.config.display_name.clone(),
            installed: true,
            authenticated,
            binary_path: Some(bin_str),
            detail,
            models,
        }
    }

    async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let binary = self.resolve_bin().ok_or_else(|| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: "agy CLI binary not found; install Antigravity CLI or set binary_path"
                .to_string(),
            retryable: false,
        })?;

        retry_transient(&self.config.id, 3, 750, || self.run_once(&binary, req)).await
    }
}

// ---------------------------------------------------------------------------
// 4. Gemini CLI Provider (`gemini`)
// ---------------------------------------------------------------------------

pub struct GeminiCliProvider {
    config: ProviderConfig,
    default_model: String,
}

impl GeminiCliProvider {
    pub fn new(config: ProviderConfig, model_override: Option<&str>) -> Self {
        let default_model = model_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(|| config.model.clone().filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "gemini-2.5-flash".to_string());
        Self {
            config,
            default_model,
        }
    }

    fn resolve_bin(&self) -> Option<PathBuf> {
        resolve_binary("gemini", self.config.binary_path.as_deref())
    }

    async fn run_once(&self, binary: &Path, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let model = req
            .model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.default_model)
            .to_string();
        let timeout_secs = req.timeout_secs.unwrap_or(self.config.timeout_secs);
        let full_prompt = format_gemini_cli_prompt(req);

        let (args, stdin_payload) = if full_prompt.len() > LARGE_PROMPT_BYTES {
            let mut a = vec![
                "-p".to_string(),
                "Process the instructions and data from stdin and respond with ONLY valid JSON."
                    .to_string(),
                "--model".to_string(),
                model.clone(),
                "--output-format".to_string(),
                "json".to_string(),
            ];
            a.extend(self.config.extra_args.iter().cloned());
            (a, Some(full_prompt))
        } else {
            let mut a = vec![
                "-p".to_string(),
                full_prompt,
                "--model".to_string(),
                model.clone(),
                "--output-format".to_string(),
                "json".to_string(),
            ];
            a.extend(self.config.extra_args.iter().cloned());
            (a, None)
        };

        let run = run_cli_process(
            &self.config.id,
            binary,
            &args,
            stdin_payload.as_deref(),
            timeout_secs,
        )
        .await?;

        parse_gemini_cli_output(&self.config.id, &model, &run)
    }
}

fn parse_gemini_cli_output(
    provider_id: &str,
    requested_model: &str,
    run: &CliRunOutput,
) -> Result<RawJsonResponse> {
    let cleaned_stdout = strip_ansi_and_cr(&run.stdout);
    let envelope = extract_json_value(cleaned_stdout.trim()).ok();

    if let Some(ref env) = envelope
        && let Some(err) = env.get("error")
        && !err.is_null()
    {
        let msg = err
            .get("message")
            .and_then(|v| v.as_str())
            .or_else(|| err.as_str())
            .unwrap_or("gemini CLI returned error");
        let safe = redact_secrets(msg, &[]);
        return Err(GlossubError::Provider {
            provider: provider_id.to_string(),
            message: format!("gemini CLI error: {}", truncate_chars(&safe, 500)),
            retryable: classify_cli_error_retryable(run.exit_code, &safe, &[42]),
        });
    }

    if run.exit_code != Some(0) {
        let stderr_clean = strip_ansi_and_cr(&run.stderr).trim().to_string();
        let detail = if !stderr_clean.is_empty() {
            stderr_clean
        } else {
            cleaned_stdout.trim().to_string()
        };
        let safe = redact_secrets(&detail, &[]);
        return Err(GlossubError::Provider {
            provider: provider_id.to_string(),
            message: format!(
                "gemini exited with status {:?}: {}",
                run.exit_code,
                truncate_chars(&safe, 500)
            ),
            // Gemini CLI exit code 42 = input/argument error (non-retryable).
            retryable: classify_cli_error_retryable(run.exit_code, &safe, &[42]),
        });
    }

    let env = envelope.ok_or_else(|| GlossubError::Provider {
        provider: provider_id.to_string(),
        message: format!(
            "gemini CLI returned non-JSON stdout: {}",
            truncate_chars(cleaned_stdout.trim(), 300)
        ),
        retryable: false,
    })?;

    let mut usage = LlmUsage::default();
    let mut reported_model: Option<String> = None;
    if let Some(models_stats) = env
        .get("stats")
        .and_then(|s| s.get("models"))
        .and_then(|m| m.as_object())
    {
        for (m_name, m_obj) in models_stats {
            if reported_model.is_none() && !m_name.trim().is_empty() {
                reported_model = Some(m_name.clone());
            }
            if let Some(tokens) = m_obj.get("tokens") {
                usage.accumulate(&extract_usage_from_obj(tokens));
            }
        }
    } else if let Some(u) = env.get("usage") {
        usage.accumulate(&extract_usage_from_obj(u));
    }
    let model_verified = reported_model.is_some();
    let model_used = reported_model.unwrap_or_else(|| requested_model.to_string());

    if let Some(resp) = env.get("response")
        && !resp.is_null()
    {
        return match resp {
            Value::String(s) => {
                let value = extract_json_value(s).map_err(|e| GlossubError::Provider {
                    provider: provider_id.to_string(),
                    message: format!("gemini response text was not valid JSON: {e}"),
                    retryable: false,
                })?;
                Ok(RawJsonResponse {
                    value,
                    raw_text: s.clone(),
                    usage,
                    model_used,
                    model_verified,
                })
            }
            other => Ok(RawJsonResponse {
                value: other.clone(),
                raw_text: serde_json::to_string(other)?,
                usage,
                model_used,
                model_verified,
            }),
        };
    }

    Ok(RawJsonResponse {
        raw_text: serde_json::to_string(&env)?,
        value: env,
        usage,
        model_used,
        model_verified,
    })
}

#[async_trait]
impl LlmProvider for GeminiCliProvider {
    fn id(&self) -> &str {
        &self.config.id
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::GeminiCli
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
        let Some(binary) = self.resolve_bin() else {
            return DetectedCli {
                id: self.config.id.clone(),
                name: self.config.display_name.clone(),
                installed: false,
                authenticated: false,
                binary_path: None,
                detail: Some("gemini binary not found in PATH or ~/.local/bin".to_string()),
                models,
            };
        };

        let bin_str = binary.to_string_lossy().into_owned();
        let args = vec!["--version".to_string()];
        match run_cli_process(&self.config.id, &binary, &args, None, HEALTH_TIMEOUT_SECS).await {
            Ok(out) => {
                let version = strip_ansi_and_cr(if !out.stdout.trim().is_empty() {
                    &out.stdout
                } else {
                    &out.stderr
                })
                .trim()
                .to_string();
                let ok = out.exit_code == Some(0);
                DetectedCli {
                    id: self.config.id.clone(),
                    name: self.config.display_name.clone(),
                    installed: true,
                    authenticated: ok,
                    binary_path: Some(bin_str),
                    detail: Some(if version.is_empty() {
                        "Gemini CLI ready".to_string()
                    } else {
                        truncate_chars(&version, 200)
                    }),
                    models,
                }
            }
            Err(err) => DetectedCli {
                id: self.config.id.clone(),
                name: self.config.display_name.clone(),
                installed: true,
                authenticated: false,
                binary_path: Some(bin_str),
                detail: Some(truncate_chars(&err.to_string(), 200)),
                models,
            },
        }
    }

    async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
        let binary = self.resolve_bin().ok_or_else(|| GlossubError::Provider {
            provider: self.config.id.clone(),
            message: "gemini CLI binary not found; install Gemini CLI or set binary_path"
                .to_string(),
            retryable: false,
        })?;

        retry_transient(&self.config.id, 3, 750, || self.run_once(&binary, req)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use serde_json::json;

    #[cfg(windows)]
    #[test]
    fn prefers_windows_executable_over_npm_shell_script() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("codex"), "#!/bin/sh").unwrap();
        assert_eq!(binary_in_dir(root, "codex"), None);
        std::fs::write(root.join("codex.cmd"), "").unwrap();
        assert_eq!(binary_in_dir(root, "codex"), Some(root.join("codex.cmd")));
        std::fs::write(root.join("codex.exe"), "").unwrap();
        assert_eq!(binary_in_dir(root, "codex"), Some(root.join("codex.exe")));
        assert_eq!(
            binary_in_dir(root, "codex.cmd"),
            Some(root.join("codex.cmd"))
        );
    }

    #[cfg(unix)]
    fn write_mock_script(dir: &Path, name: &str, script_body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{script_body}\n")).expect("write script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod +x");
        path
    }

    #[cfg(unix)]
    fn base_cfg(id: &str, kind: ProviderKind, bin: &Path) -> ProviderConfig {
        ProviderConfig {
            id: id.to_string(),
            kind,
            display_name: format!("Mock {id}"),
            enabled: true,
            model: Some("test-model".to_string()),
            base_url: None,
            api_key_env: None,
            binary_path: Some(bin.to_string_lossy().into_owned()),
            effort: Some("low".to_string()),
            max_concurrency: 1,
            timeout_secs: 30,
            extra_args: vec![],
        }
    }

    #[cfg(unix)]
    fn sample_request() -> StructuredRequest {
        StructuredRequest {
            system: "Translate accurately.".to_string(),
            user: "Translate: こんにちは".to_string(),
            schema: json!({
                "type": "object",
                "properties": {
                    "translation": { "type": "string" },
                    "note": { "type": "string" }
                },
                "required": ["translation"]
            }),
            schema_name: "translation_resp".to_string(),
            model: None,
            effort: None,
            max_tokens: None,
            timeout_secs: Some(15),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_mock_cli_reads_output_file_and_jsonl_usage() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-codex",
            r#"
if [ "$1" = "login" ] && [ "$2" = "status" ]; then
  echo "Logged in using ChatGPT"
  exit 0
fi
OUT_FILE=""
SCHEMA_FILE=""
SUBAGENTS_DISABLED=""
while [ $# -gt 0 ]; do
  case "$1" in
    --disable) [ "$2" = multi_agent ] && SUBAGENTS_DISABLED=yes; shift 2 ;;
    --no-subagents) echo "unexpected argument '--no-subagents'" >&2; exit 2 ;;
    -o) OUT_FILE="$2"; shift 2 ;;
    --output-schema) SCHEMA_FILE="$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ "$SUBAGENTS_DISABLED" = yes ] || exit 2
# Consume stdin so we verify prompt was piped via `-`
STDIN_DATA=$(cat)
if [ -z "$STDIN_DATA" ]; then
  echo "missing stdin" >&2
  exit 1
fi
# Verify strict schema was normalized with additionalProperties: false
if ! grep -q '"additionalProperties": false' "$SCHEMA_FILE"; then
  echo "schema not normalized" >&2
  exit 1
fi
printf '{"translation":"Hello","note":null}' > "$OUT_FILE"
echo '{"type":"item.completed","item":{"type":"agent_message","text":"{\"translation\":\"Fallback\"}"}}'
echo '{"type":"turn.completed","usage":{"input_tokens":120,"cached_input_tokens":40,"output_tokens":35}}'
exit 0
"#,
        );

        let provider =
            CodexCliProvider::new(base_cfg("codex", ProviderKind::CodexCli, &script), None);
        let health = provider.check_health().await;
        assert!(health.installed);
        assert!(health.authenticated);
        assert!(health.detail.as_deref().unwrap_or("").contains("ChatGPT"));

        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "Hello");
        assert_eq!(resp.usage.input_tokens, 120);
        assert_eq!(resp.usage.cache_read_tokens, 40);
        assert_eq!(resp.usage.output_tokens, 35);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_mock_cli_falls_back_to_jsonl_when_out_file_empty() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-codex-fb",
            r#"
cat >/dev/null
echo '{"type":"item.completed","item":{"type":"agent_message","text":"{\"translation\":\"FromJSONL\"}"}}'
echo '{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5}}'
exit 0
"#,
        );
        let provider =
            CodexCliProvider::new(base_cfg("codex", ProviderKind::CodexCli, &script), None);
        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "FromJSONL");
        assert_eq!(resp.usage.total_tokens, 15);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn claude_mock_cli_never_passes_bare_and_parses_structured_output() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-claude",
            r#"
if [ "$1" = "--version" ]; then
  echo "2.1.0 (Claude Code)"
  exit 0
fi
for arg in "$@"; do
  if [ "$arg" = "--bare" ]; then
    echo "FORBIDDEN --bare flag!" >&2
    exit 99
  fi
done
STDIN_DATA=$(cat)
if [ -z "$STDIN_DATA" ]; then
  echo "missing stdin" >&2
  exit 1
fi
echo '{"is_error":false,"structured_output":{"translation":"Hi there","note":"casual"},"usage":{"input_tokens":80,"output_tokens":20,"cache_read_input_tokens":30}}'
exit 0
"#,
        );
        let provider =
            ClaudeCliProvider::new(base_cfg("claude", ProviderKind::ClaudeCli, &script), None);
        let health = provider.check_health().await;
        assert!(health.installed);
        assert!(health.authenticated);

        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "Hi there");
        assert_eq!(resp.usage.input_tokens, 80);
        assert_eq!(resp.usage.cache_read_tokens, 30);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn claude_mock_cli_surfaces_is_error_as_provider_error() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-claude-err",
            r#"
cat >/dev/null
echo '{"is_error":true,"result":"Authentication failed: please sign in"}'
exit 0
"#,
        );
        let provider =
            ClaudeCliProvider::new(base_cfg("claude", ProviderKind::ClaudeCli, &script), None);
        let err = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap_err();
        assert!(!err.is_retryable());
        assert!(err.to_string().contains("Authentication failed"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn agy_mock_cli_health_models_and_structured_output() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-agy",
            r#"
if [ "$1" = "login" ] && [ "$2" = "--status" ]; then
  echo "Signed in as test-user (Google OAuth)."
  exit 0
fi
if [ "$1" = "models" ]; then
  printf '\r⠋ Fetching available models...\rgemini-4-neon-low    Gemini Neon (Low)\ngemini-4-carbon-low  Gemini Carbon (Low)\n'
  exit 0
fi
echo '{"status":"SUCCESS","structured_output":{"translation":"Good morning"},"usage":{"input_tokens":50,"output_tokens":15,"thinking_tokens":12,"cache_read_tokens":10,"total_tokens":77}}'
exit 0
"#,
        );
        let provider = AgyCliProvider::new(base_cfg("agy", ProviderKind::AgyCli, &script), None);
        let health = provider.check_health().await;
        assert!(health.installed);
        assert!(health.authenticated);
        assert_eq!(
            health.models,
            vec!["gemini-4-neon-low", "gemini-4-carbon-low"]
        );

        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "Good morning");
        assert_eq!(resp.usage.thinking_tokens, 12);
        assert_eq!(resp.usage.total_tokens, 77);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn agy_mock_cli_uses_stream_json_for_large_prompts() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-agy-large",
            r#"
SAW_STREAM=0
for arg in "$@"; do
  if [ "$arg" = "stream-json" ]; then
    SAW_STREAM=1
  fi
done
if [ "$SAW_STREAM" -ne 1 ]; then
  echo "expected stream-json for >60KB prompt" >&2
  exit 1
fi
STDIN_DATA=$(cat)
if [ -z "$STDIN_DATA" ]; then
  echo "missing stdin payload" >&2
  exit 1
fi
echo '{"type":"progress","delta":"working"}'
echo '{"type":"result","status":"SUCCESS","structured_output":{"translation":"Large OK"},"usage":{"input_tokens":5000,"output_tokens":100,"total_tokens":5100}}'
exit 0
"#,
        );
        let provider = AgyCliProvider::new(base_cfg("agy", ProviderKind::AgyCli, &script), None);
        let mut req = sample_request();
        req.user = "a".repeat(65_000);
        let resp = provider.complete_json_value(&req).await.unwrap();
        assert_eq!(resp.value["translation"], "Large OK");
        assert_eq!(resp.usage.total_tokens, 5100);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn gemini_mock_cli_strips_fences_and_parses_stats() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-gemini",
            r#"
if [ "$1" = "--version" ]; then
  echo "0.9.1"
  exit 0
fi
cat <<'EOF'
{
  "response": "```json\n{\"translation\": \"Hello from Gemini\"}\n```",
  "stats": {
    "models": {
      "gemini-2.5-flash": {
        "tokens": {
          "prompt": 90,
          "candidates": 22,
          "thoughts": 5,
          "cached": 10,
          "total": 117
        }
      }
    }
  }
}
EOF
exit 0
"#,
        );
        let provider =
            GeminiCliProvider::new(base_cfg("gemini", ProviderKind::GeminiCli, &script), None);
        let health = provider.check_health().await;
        assert!(health.installed);
        assert!(health.authenticated);

        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "Hello from Gemini");
        assert_eq!(resp.usage.input_tokens, 90);
        assert_eq!(resp.usage.output_tokens, 22);
        assert_eq!(resp.usage.thinking_tokens, 5);
        assert_eq!(resp.usage.cache_read_tokens, 10);
        assert_eq!(resp.usage.total_tokens, 117);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn gemini_mock_cli_exit_42_is_not_retryable() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-gemini-42",
            r#"
echo "invalid input" >&2
exit 42
"#,
        );
        let provider =
            GeminiCliProvider::new(base_cfg("gemini", ProviderKind::GeminiCli, &script), None);
        let err = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap_err();
        assert!(!err.is_retryable());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_mock_cli_retries_transient_429_and_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let counter_file = dir.path().join("attempts");
        let script = write_mock_script(
            dir.path(),
            "mock-codex-retry",
            &format!(
                r#"
OUT_FILE=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) OUT_FILE="$2"; shift 2 ;;
    *) shift ;;
  esac
done
cat >/dev/null
COUNT=0
if [ -f "{counter}" ]; then COUNT=$(cat "{counter}"); fi
COUNT=$((COUNT + 1))
echo "$COUNT" > "{counter}"
if [ "$COUNT" -eq 1 ]; then
  echo "HTTP 429 rate limit exceeded, try again" >&2
  exit 1
fi
printf '{{"translation":"Recovered","note":null}}' > "$OUT_FILE"
exit 0
"#,
                counter = counter_file.display()
            ),
        );

        let provider =
            CodexCliProvider::new(base_cfg("codex", ProviderKind::CodexCli, &script), None);
        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "Recovered");
        assert_eq!(std::fs::read_to_string(&counter_file).unwrap().trim(), "2");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn agy_mock_cli_falls_back_to_fenced_response_and_errors_on_failed_status() {
        let dir = tempfile::tempdir().unwrap();
        let ok_script = write_mock_script(
            dir.path(),
            "mock-agy-response-fb",
            r#"
cat <<'EOF'
{"status":"SUCCESS","response":"```json\n{\"translation\":\"FromResponse\"}\n```","usage":{"input_tokens":12,"output_tokens":8,"total_tokens":20}}
EOF
exit 0
"#,
        );
        let provider = AgyCliProvider::new(base_cfg("agy", ProviderKind::AgyCli, &ok_script), None);
        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "FromResponse");
        assert_eq!(resp.usage.total_tokens, 20);

        let err_script = write_mock_script(
            dir.path(),
            "mock-agy-fail-status",
            r#"
echo '{"status":"FAILED","error":"Not logged in: please sign in"}'
exit 0
"#,
        );
        let err_provider =
            AgyCliProvider::new(base_cfg("agy", ProviderKind::AgyCli, &err_script), None);
        let err = err_provider
            .complete_json_value(&sample_request())
            .await
            .unwrap_err();
        assert!(!err.is_retryable());
        assert!(err.to_string().contains("FAILED"));
    }

    #[test]
    fn parse_agy_models_handles_real_spinner_and_columns() {
        let sample = "\r⠋ Fetching available models...\r⠙ Fetching available models...\rgemini-4-neon-high            Gemini Neon (High)\ngemini-4-hydrogen-medium      Gemini Hydrogen (Medium)\nclaude-sonnet-5-5-low         Claude Sonnet 5.5 (Low)\n";
        let parsed = parse_agy_models_output(sample);
        assert_eq!(
            parsed,
            vec![
                "gemini-4-neon-high",
                "gemini-4-hydrogen-medium",
                "claude-sonnet-5-5-low"
            ]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_mock_cli_omits_model_flag_for_none_and_default() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-codex-default-model",
            r#"
OUT_FILE=""
while [ $# -gt 0 ]; do
  case "$1" in
    -m|--model) echo "UNEXPECTED -m flag passed: $2" >&2; exit 2 ;;
    -o) OUT_FILE="$2"; shift 2 ;;
    *) shift ;;
  esac
done
cat >/dev/null
printf '{"translation":"AccountDefault","note":null}' > "$OUT_FILE"
exit 0
"#,
        );

        let mut cfg = base_cfg("codex", ProviderKind::CodexCli, &script);
        cfg.model = None;
        let provider = CodexCliProvider::new(cfg, None);
        assert_eq!(provider.default_model(), "default");

        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "AccountDefault");
        assert_eq!(resp.model_used, "default");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_mock_cli_keeps_explicit_model_on_chatgpt_account_error() {
        let dir = tempfile::tempdir().unwrap();
        let counter_file = dir.path().join("codex_calls");
        let script = write_mock_script(
            dir.path(),
            "mock-codex-chatgpt-fallback",
            &format!(
                r#"
OUT_FILE=""
HAS_MODEL=0
MODEL_VAL=""
while [ $# -gt 0 ]; do
  case "$1" in
    -m) HAS_MODEL=1; MODEL_VAL="$2"; shift 2 ;;
    -o) OUT_FILE="$2"; shift 2 ;;
    *) shift ;;
  esac
done
cat >/dev/null
COUNT=0
if [ -f "{counter}" ]; then COUNT=$(cat "{counter}"); fi
COUNT=$((COUNT + 1))
echo "$COUNT" > "{counter}"
if [ "$HAS_MODEL" -eq 1 ]; then
  echo "The '$MODEL_VAL' model is not supported when using Codex with a ChatGPT account." >&2
  exit 1
fi
printf '{{"translation":"ChatGPTDefaultOK","note":null}}' > "$OUT_FILE"
exit 0
"#,
                counter = counter_file.display()
            ),
        );

        let mut cfg = base_cfg("codex", ProviderKind::CodexCli, &script);
        cfg.model = Some("gpt-5.4-mini".to_string());
        let provider = CodexCliProvider::new(cfg, None);

        let err = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("not supported"));
        assert_eq!(std::fs::read_to_string(counter_file).unwrap().trim(), "1");
    }

    #[test]
    fn codex_catalog_shows_only_listed_models_and_keeps_configured_choice() {
        let catalog = r#"{"models":[{"slug":"sol","visibility":"list"},
            {"slug":"internal","visibility":"hide"},{"slug":"sol","visibility":"list"},
            {"slug":"new","visibility":"list"}]}"#;
        assert_eq!(codex_model_list("sol", catalog), ["sol", "default", "new"]);
        assert_eq!(codex_model_list("sol", "bad json"), ["sol", "default"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn agy_mock_cli_omits_effort_when_model_embeds_effort_suffix() {
        let dir = tempfile::tempdir().unwrap();
        let script = write_mock_script(
            dir.path(),
            "mock-agy-no-effort-conflict",
            r#"
for arg in "$@"; do
  if [ "$arg" = "--effort" ]; then
    echo '{"status":"ERROR","error":"invalid model selection: --model gemini-4-hydrogen-medium conflicts with --effort=low"}'
    exit 1
  fi
done
echo '{"status":"SUCCESS","structured_output":{"translation":"NoConflictOK"},"usage":{"input_tokens":15,"output_tokens":5,"total_tokens":20}}'
exit 0
"#,
        );

        let mut cfg = base_cfg("agy", ProviderKind::AgyCli, &script);
        cfg.model = Some("gemini-4-hydrogen-medium".to_string());
        cfg.effort = Some("low".to_string());
        let provider = AgyCliProvider::new(cfg, None);

        // Even when request ALSO asks for `effort: Some("low")` (like `/gloss`), `--effort` is omitted.
        let mut req = sample_request();
        req.effort = Some("low".to_string());

        let resp = provider.complete_json_value(&req).await.unwrap();
        assert_eq!(resp.value["translation"], "NoConflictOK");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn agy_mock_cli_retries_without_effort_if_unsuffixed_model_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let counter_file = dir.path().join("agy_calls");
        let script = write_mock_script(
            dir.path(),
            "mock-agy-effort-retry",
            &format!(
                r#"
HAS_EFFORT=0
for arg in "$@"; do
  if [ "$arg" = "--effort" ]; then HAS_EFFORT=1; fi
done
COUNT=0
if [ -f "{counter}" ]; then COUNT=$(cat "{counter}"); fi
COUNT=$((COUNT + 1))
echo "$COUNT" > "{counter}"
if [ "$HAS_EFFORT" -eq 1 ]; then
  echo '{{"status":"ERROR","error":"invalid model selection: --model gemini-pro-orchestrator conflicts with --effort=low"}}'
  exit 1
fi
echo '{{"status":"SUCCESS","structured_output":{{"translation":"EffortFallbackOK"}},"usage":{{"input_tokens":10,"output_tokens":4,"total_tokens":14}}}}'
exit 0
"#,
                counter = counter_file.display()
            ),
        );

        let mut cfg = base_cfg("agy", ProviderKind::AgyCli, &script);
        cfg.model = Some("gemini-pro-orchestrator".to_string());
        cfg.effort = Some("low".to_string());
        let provider = AgyCliProvider::new(cfg, None);

        let resp = provider
            .complete_json_value(&sample_request())
            .await
            .unwrap();
        assert_eq!(resp.value["translation"], "EffortFallbackOK");
        assert_eq!(std::fs::read_to_string(&counter_file).unwrap().trim(), "2");
    }
}
