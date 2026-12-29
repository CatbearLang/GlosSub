//! System diagnostics (`glossub doctor` / `GET /api/doctor`):
//! hardware detection, FFmpeg/FFprobe checks, Whisper model inventory, and AI CLI/API readiness.

use crate::{
    compiled_gpu_backend,
    config::AppConfig,
    detect_hardware,
    media::find_binary,
    models::{DetectedCli, DoctorReport, WhisperModelSpec},
};
use std::path::PathBuf;
use tokio::process::Command;

/// Checks whether `ffmpeg` is available and returns `(ok, version_line, path)`.
pub async fn detect_ffmpeg() -> (bool, Option<String>, Option<PathBuf>) {
    detect_tool_version("ffmpeg", &["-version"]).await
}

/// Checks whether `ffprobe` is available and returns `(ok, version_line, path)`.
pub async fn detect_ffprobe() -> (bool, Option<String>, Option<PathBuf>) {
    detect_tool_version("ffprobe", &["-version"]).await
}

async fn detect_tool_version(name: &str, args: &[&str]) -> (bool, Option<String>, Option<PathBuf>) {
    let Some(path) = find_binary(name) else {
        return (false, None, None);
    };
    match Command::new(&path).args(args).output().await {
        Ok(out) if out.status.success() => {
            let line = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            (true, line, Some(path))
        }
        _ => (false, None, Some(path)),
    }
}

/// Standalone probe of local AI subscription CLI binaries (`codex`, `agy`, `claude`, `gemini`)
/// without creating a compile-time dependency on `crate::providers`.
pub async fn detect_local_cli_binaries() -> Vec<DetectedCli> {
    let specs = [
        (
            "codex",
            "OpenAI Codex CLI (ChatGPT)",
            "codex",
            Some(&["login", "status"][..]),
        ),
        (
            "agy",
            "Antigravity CLI (Google)",
            "agy",
            Some(&["login", "--status"][..]),
        ),
        ("claude", "Claude Code CLI", "claude", None),
        ("gemini", "Gemini CLI", "gemini", None),
    ];

    let mut results = Vec::with_capacity(specs.len());
    for (id, name, bin, auth_args) in specs {
        let found = find_binary(bin);
        let Some(path) = found else {
            results.push(DetectedCli {
                id: id.to_string(),
                name: name.to_string(),
                installed: false,
                authenticated: false,
                binary_path: None,
                detail: Some("not installed".to_string()),
                models: Vec::new(),
            });
            continue;
        };

        let (authenticated, detail) = if let Some(args) = auth_args {
            match Command::new(&path).args(args).output().await {
                Ok(out) if out.status.success() => {
                    let msg = String::from_utf8_lossy(&out.stdout)
                        .lines()
                        .next()
                        .unwrap_or("authenticated")
                        .trim()
                        .to_string();
                    (true, Some(msg))
                }
                Ok(out) => {
                    let msg = String::from_utf8_lossy(&out.stderr)
                        .lines()
                        .next()
                        .unwrap_or("not signed in")
                        .trim()
                        .to_string();
                    (false, Some(msg))
                }
                Err(e) => (false, Some(format!("probe failed: {e}"))),
            }
        } else {
            match Command::new(&path).arg("--version").output().await {
                Ok(out) if out.status.success() => {
                    let ver = String::from_utf8_lossy(&out.stdout)
                        .lines()
                        .next()
                        .unwrap_or("installed")
                        .trim()
                        .to_string();
                    (true, Some(ver))
                }
                _ => (false, Some("installed (version check failed)".to_string())),
            }
        };

        results.push(DetectedCli {
            id: id.to_string(),
            name: name.to_string(),
            installed: true,
            authenticated,
            binary_path: Some(path.to_string_lossy().to_string()),
            detail,
            models: Vec::new(),
        });
    }
    results
}

/// Detects configured/environment API keys by provider ID (NEVER returns raw key values).
pub fn detect_api_keys(config: &AppConfig) -> Vec<String> {
    let mut detected = Vec::new();
    for provider in &config.providers {
        if provider.kind.is_cli() {
            continue;
        }
        if config.resolve_api_key(&provider.id).is_some() {
            detected.push(provider.id.clone());
        }
    }
    if std::env::var("OPENROUTER_API_KEY")
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
        && !detected.iter().any(|id| id == "openrouter")
    {
        detected.push("openrouter".to_string());
    }
    detected
}

/// Builds a complete `DoctorReport` combining hardware, FFmpeg, Whisper models, and provider readiness.
/// Accepts pre-collected `detected_clis` (e.g. from `crate::providers::detect_all_providers`) so
/// `doctor.rs` stays decoupled from `providers`. Pass an empty `Vec` to auto-probe local CLI binaries.
pub async fn collect_doctor_report(
    config: &AppConfig,
    detected_clis: Vec<DetectedCli>,
) -> DoctorReport {
    let (cpu_brand, cpu_cores, raw_ram_gb) = detect_hardware();
    let ram_gb = (raw_ram_gb * 10.0).round() / 10.0;
    let data_dir = config.resolve_data_dir();
    let dir = config.models_dir();
    let models =
        tokio::task::spawn_blocking(move || WhisperModelSpec::catalog(Some(&dir), raw_ram_gb))
            .await
            .unwrap_or_default();
    let whisper_models_downloaded: Vec<String> = models
        .iter()
        .filter(|m| m.installed)
        .map(|m| m.id.clone())
        .collect();
    let recommended_whisper_model =
        WhisperModelSpec::recommended_id_for_ram(raw_ram_gb).to_string();

    let ((ffmpeg_ok, ffmpeg_version, _), (ffprobe_ok, _, _)) =
        tokio::join!(detect_ffmpeg(), detect_ffprobe());

    let clis = if detected_clis.is_empty() {
        detect_local_cli_binaries().await
    } else {
        detected_clis
    };

    let detected_api_keys = detect_api_keys(config);

    let any_cli_ready = clis.iter().any(|c| c.installed && c.authenticated);
    let active_provider_ready = match config.translation.default_provider_id.as_str() {
        "auto" => any_cli_ready || !detected_api_keys.is_empty(),
        id => {
            clis.iter()
                .any(|c| c.id == id && c.installed && c.authenticated)
                || detected_api_keys.iter().any(|k| k == id)
        }
    };

    let mut warnings = Vec::new();
    if !ffmpeg_ok {
        warnings.push("FFmpeg not found; install FFmpeg for video decoding, thumbnails, and subtitle burn-in.".to_string());
    }
    if !ffprobe_ok {
        warnings.push("FFprobe not found; track/duration probing will be unavailable.".to_string());
    }
    let selected = &config.whisper.default_model;
    let model_ready = whisper_models_downloaded.contains(selected)
        || (std::path::Path::new(selected)
            .extension()
            .is_some_and(|ext| ext == "bin")
            && std::path::Path::new(selected).is_file());
    if !model_ready {
        warnings.push(format!(
            "Selected Whisper model '{selected}' is missing or corrupt. Download it or select an installed model in Models & Settings."
        ));
    }
    if !active_provider_ready {
        warnings.push(
            "The selected AI provider is unavailable. Check the local endpoint, CLI login or API key in Settings."
                .to_string(),
        );
    }

    let ready = ffmpeg_ok && ffprobe_ok && model_ready && active_provider_ready;

    DoctorReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        ready,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_brand,
        cpu_cores,
        ram_gb,
        gpu_accel: compiled_gpu_backend().to_string(),
        ffmpeg_ok,
        ffmpeg_version,
        ffprobe_ok,
        whisper_backend: if cfg!(feature = "whisper-builtin") {
            "whisper-rs".to_string()
        } else {
            "whisper-cli".to_string()
        },
        whisper_models_downloaded,
        selected_model_ready: model_ready,
        recommended_whisper_model,
        detected_clis: clis,
        detected_api_keys,
        active_provider_ready,
        data_dir,
        warnings,
    }
}

/// Convenience alias for `collect_doctor_report`.
pub async fn run_doctor(config: &AppConfig, providers_status: Vec<DetectedCli>) -> DoctorReport {
    collect_doctor_report(config, providers_status).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn doctor_detects_hardware_and_local_ffmpeg() {
        let cfg = AppConfig::default();
        let report = collect_doctor_report(
            &cfg,
            vec![DetectedCli {
                id: "codex".to_string(),
                name: "Codex".to_string(),
                installed: true,
                authenticated: true,
                binary_path: Some("/usr/local/bin/codex".to_string()),
                detail: Some("Logged in".to_string()),
                models: vec![],
            }],
        )
        .await;

        assert!(report.cpu_cores >= 1);
        assert!(report.ram_gb > 0.0);
        assert!(!report.recommended_whisper_model.is_empty());
        assert!(report.active_provider_ready);
        // Requires ffmpeg & ffprobe on this machine (PATH or a common user bin dir)
        assert!(report.ffmpeg_ok);
        assert!(report.ffprobe_ok);
        assert!(report.ffmpeg_version.is_some());
    }

    #[tokio::test]
    async fn unreachable_local_endpoint_is_not_ready() {
        let mut cfg = AppConfig::default();
        cfg.translation.default_provider_id = "ollama".into();
        let report = collect_doctor_report(
            &cfg,
            vec![DetectedCli {
                id: "ollama".into(),
                name: "Ollama".into(),
                installed: false,
                authenticated: false,
                binary_path: None,
                detail: None,
                models: vec![],
            }],
        )
        .await;
        assert!(!report.active_provider_ready);
        assert!(!report.ready);
    }

    #[tokio::test]
    async fn doctor_local_cli_binary_probe_succeeds() {
        let clis = detect_local_cli_binaries().await;
        assert_eq!(clis.len(), 4);
        assert!(clis.iter().any(|c| c.id == "codex"));
        assert!(clis.iter().any(|c| c.id == "agy"));
        assert!(clis.iter().any(|c| c.id == "claude"));
        assert!(clis.iter().any(|c| c.id == "gemini"));
    }
}
