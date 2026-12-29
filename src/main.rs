use clap::{Parser, Subcommand, ValueEnum};
use glossub::{
    config::AppConfig,
    db::Database,
    detect_hardware, doctor,
    error::GlossubError,
    media,
    models::{ModelDownloadEvent, RenderLayout, RomajiMode, WhisperBackendKind, WhisperModelSpec},
    providers, render,
    server::{
        self,
        jobs::{DirectTranslateParams, run_direct_translate},
    },
    whisper,
};
use indicatif::{ProgressBar, ProgressStyle};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::{EnvFilter, fmt};

#[derive(Debug, Parser)]
#[command(
    name = "glossub",
    version,
    about = "Bilingual subtitles with local Whisper transcription and your choice of AI provider"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum LayoutArg {
    Aligned,
    Stacked,
}

impl From<LayoutArg> for RenderLayout {
    fn from(v: LayoutArg) -> Self {
        match v {
            LayoutArg::Aligned => RenderLayout::Aligned,
            LayoutArg::Stacked => RenderLayout::Stacked,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum RomajiArg {
    Off,
    Extra,
    Replace,
}

impl From<RomajiArg> for RomajiMode {
    fn from(v: RomajiArg) -> Self {
        match v {
            RomajiArg::Off => RomajiMode::Off,
            RomajiArg::Extra => RomajiMode::Extra,
            RomajiArg::Replace => RomajiMode::Replace,
        }
    }
}

#[derive(Debug, Subcommand)]
// Clap parses one command per process. Keep the CLI fields inline.
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Start the local web workbench and API server (default command).
    Serve {
        /// Bind interface (default: 127.0.0.1).
        #[arg(long)]
        host: Option<String>,
        /// Bind TCP port (default: 3456).
        #[arg(long)]
        port: Option<u16>,
        /// Automatically open the web workbench in the default browser.
        #[arg(long, default_value_t = false)]
        open: bool,
    },
    /// Transcribe, translate, align, and export bilingual subtitles from the terminal.
    Translate {
        /// Video, audio, subtitle file, or directory for batch translation.
        input: PathBuf,
        /// Source language code or 'auto' (e.g. ja, ko, zh, es, en, fr, de, pt, it, ru).
        #[arg(long, default_value = "auto")]
        from: String,
        /// Target translation language code (e.g. es, en, ja).
        #[arg(long)]
        to: Option<String>,
        /// AI provider ID (auto, codex, agy, claude, gemini, openai, anthropic, gemini-api, ollama).
        #[arg(long)]
        provider: Option<String>,
        /// Override LLM model name.
        #[arg(long)]
        model: Option<String>,
        /// Override local Whisper GGML model ID or .bin path.
        #[arg(long)]
        whisper_model: Option<String>,
        /// Audio track for transcription and MP4 export (0 = first audio track).
        #[arg(long, default_value_t = 0)]
        audio_track: usize,
        /// Zero-ASR subtitle input: external file path OR embedded track ('track:N').
        #[arg(long)]
        subtitle: Option<String>,
        /// Subtitle visual layout ('aligned' word-by-word or 'stacked').
        #[arg(long, value_enum)]
        layout: Option<LayoutArg>,
        /// Phonetic reading mode for ja/zh/ko ('off', 'extra', or 'replace').
        #[arg(long, value_enum)]
        romaji: Option<RomajiArg>,
        /// Optional video/series title to seed the Episode Show Bible.
        #[arg(long, default_value = "")]
        title: String,
        /// Comma-separated export formats (ass,srt,vtt,json).
        #[arg(long, default_value = "ass,srt")]
        format: String,
        /// Output directory (defaults to the input file's directory).
        #[arg(long, alias = "output-dir")]
        out: Option<PathBuf>,
        /// Force 2-pass Translate -> Align (recommended for small local Ollama models).
        #[arg(long, default_value_t = false)]
        two_pass: bool,
        /// Burn bilingual ASS subtitles into an H.264 MP4 via local FFmpeg.
        #[arg(long, default_value_t = false)]
        burn: bool,
        /// Disable color-matched phrase alignment.
        #[arg(long, default_value_t = false)]
        no_align: bool,
        /// Disable idiom & grammar study notes.
        #[arg(long, default_value_t = false)]
        no_notes: bool,
    },
    /// Manage local Whisper GGML models.
    Models {
        #[command(subcommand)]
        action: Option<ModelCommands>,
    },
    /// Inspect local hardware, FFmpeg, Whisper models, and authenticated AI providers.
    Doctor {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Inspect or update local GlosSub configuration (API keys are always redacted).
    Config {
        #[command(subcommand)]
        action: Option<ConfigCommands>,
    },
    /// Browse or export your saved vocabulary deck to Anki TSV.
    Vocab {
        #[command(subcommand)]
        action: Option<VocabCommands>,
    },
}

#[derive(Debug, Subcommand)]
enum ModelCommands {
    /// List available and installed GGML Whisper models.
    List,
    /// Download a Whisper GGML model from Hugging Face (resumable).
    Download { id: String },
    /// Remove an installed Whisper model from disk.
    Remove { id: String },
    /// Print the recommended Whisper model for this machine's RAM.
    Recommend,
}

#[derive(Debug, Subcommand)]
enum ConfigCommands {
    /// Print current resolved configuration (with API keys redacted).
    Show,
    /// Print the configuration file path.
    Path,
    /// Update a configuration value (e.g. `glossub config set translation.default_provider_id codex`).
    Set { key: String, value: String },
}

#[derive(Debug, Subcommand)]
enum VocabCommands {
    /// List or search saved vocabulary cards.
    List {
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        lang: Option<String>,
    },
    /// Export saved vocabulary cards to an Anki-ready UTF-8 .tsv file (or '-' for stdout).
    Export {
        out: PathBuf,
        #[arg(long)]
        lang: Option<String>,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("glossub=warn")),
        )
        .init();

    let cli = Cli::parse();
    let mut cfg = AppConfig::load()?;

    match cli.command.unwrap_or(Commands::Serve {
        host: None,
        port: None,
        open: true,
    }) {
        Commands::Serve { host, port, open } => {
            server::serve(cfg, host, port, open).await?;
        }
        Commands::Translate {
            input,
            from,
            to,
            provider,
            model,
            whisper_model,
            audio_track,
            subtitle,
            layout,
            romaji,
            title,
            format,
            out,
            two_pass,
            burn,
            no_align,
            no_notes,
        } => {
            handle_translate(
                &cfg,
                TranslateCliArgs {
                    input,
                    from,
                    to: to.unwrap_or_else(|| cfg.translation.default_target_lang.clone()),
                    provider,
                    model,
                    whisper_model,
                    audio_track,
                    subtitle,
                    layout: layout
                        .map(Into::into)
                        .unwrap_or(cfg.translation.default_layout),
                    romaji: romaji.map(Into::into).unwrap_or(cfg.translation.romaji),
                    title,
                    format,
                    out,
                    two_pass,
                    burn,
                    align: !no_align,
                    study_notes: !no_notes,
                },
            )
            .await?;
        }
        Commands::Models { action } => {
            handle_models(&cfg, action.unwrap_or(ModelCommands::List)).await?;
        }
        Commands::Doctor { json } => {
            handle_doctor(&cfg, json).await?;
        }
        Commands::Config { action } => {
            handle_config(&mut cfg, action.unwrap_or(ConfigCommands::Show))?;
        }
        Commands::Vocab { action } => {
            handle_vocab(
                &cfg,
                action.unwrap_or(VocabCommands::List {
                    query: None,
                    lang: None,
                }),
            )
            .await?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// `glossub translate` (Single File or Batch Directory)
// ---------------------------------------------------------------------------

struct TranslateCliArgs {
    input: PathBuf,
    from: String,
    to: String,
    provider: Option<String>,
    model: Option<String>,
    whisper_model: Option<String>,
    subtitle: Option<String>,
    audio_track: usize,
    layout: RenderLayout,
    romaji: RomajiMode,
    title: String,
    format: String,
    out: Option<PathBuf>,
    two_pass: bool,
    burn: bool,
    align: bool,
    study_notes: bool,
}

async fn handle_translate(cfg: &AppConfig, args: TranslateCliArgs) -> anyhow::Result<()> {
    let inputs = collect_translate_inputs(&args.input)?;
    if inputs.is_empty() {
        anyhow::bail!(
            "No supported video, audio, or subtitle files found at {}",
            args.input.display()
        );
    }

    let (subtitle_path, subtitle_track) = match args.subtitle.as_deref() {
        Some(raw) if raw.starts_with("track:") => {
            let idx: usize = raw["track:".len()..].trim().parse().map_err(|_| {
                anyhow::anyhow!("Invalid --subtitle track specifier '{raw}'; expected track:N")
            })?;
            (None, Some(idx))
        }
        Some(raw) if !raw.trim().is_empty() => (Some(PathBuf::from(raw.trim())), None),
        _ => (None, None),
    };

    let formats: Vec<String> = args
        .format
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let formats = if formats.is_empty() {
        vec!["ass".to_string(), "srt".to_string()]
    } else {
        formats
    };

    let cancel = CancellationToken::new();
    let cancel_sig = cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel_sig.cancel();
        }
    });

    let total = inputs.len();
    for (idx, file_path) in inputs.into_iter().enumerate() {
        let name = file_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("input");
        if total > 1 {
            println!("\n[{}/{}] Processing {name}...", idx + 1, total);
        }

        let pb = ProgressBar::new(100);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.cyan} [{elapsed_precise}] [{wide_bar:.magenta/blue}] {pos:>3}% {msg}",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("=>-"),
        );
        pb.enable_steady_tick(std::time::Duration::from_millis(120));

        let pb_clone = pb.clone();
        let on_progress = Arc::new(move |frac: f64, msg: &str| {
            pb_clone.set_position((frac.clamp(0.0, 1.0) * 100.0).round() as u64);
            pb_clone.set_message(msg.to_string());
        });

        let out_dir = args.out.clone().unwrap_or_else(|| {
            file_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        });

        let source_lang = if args.from.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(args.from.clone())
        };

        let outcome = run_direct_translate(
            cfg,
            DirectTranslateParams {
                input_path: file_path.clone(),
                source_lang,
                target_lang: args.to.clone(),
                provider_id: args.provider.clone(),
                model_override: args.model.clone(),
                whisper_model: args.whisper_model.clone(),
                audio_track: args.audio_track,
                subtitle_path: if total == 1 {
                    subtitle_path.clone()
                } else {
                    None
                },
                subtitle_track: if total == 1 { subtitle_track } else { None },
                layout: args.layout,
                romaji: args.romaji,
                align: args.align,
                study_notes: args.study_notes,
                two_pass: args.two_pass,
                title: args.title.clone(),
                formats: formats.clone(),
                out_dir,
                burn: args.burn,
            },
            on_progress,
            cancel.clone(),
        )
        .await;

        match outcome {
            Ok(res) => {
                pb.finish_with_message(format!(
                    "Done ({} cues, {} -> {}, model: {})",
                    res.cue_list.cues.len(),
                    res.cue_list.source_lang,
                    res.cue_list.target_lang,
                    res.model_used
                ));
                for out in &res.outputs {
                    println!("  -> {} ({} bytes)", out.path, out.bytes);
                }
                if let Some(ref mp4) = res.burned_mp4 {
                    println!("  -> {} (burned MP4)", mp4.display());
                }
            }
            Err(err) => {
                pb.abandon_with_message(format!("Failed: {err}"));
                return Err(err.into());
            }
        }
    }

    Ok(())
}

fn collect_translate_inputs(input: &Path) -> anyhow::Result<Vec<PathBuf>> {
    if input.is_file() {
        return Ok(vec![input.to_path_buf()]);
    }
    if input.is_dir() {
        let mut files = Vec::new();
        for entry in std::fs::read_dir(input)?.flatten() {
            let p = entry.path();
            if p.is_file() && media::classify_media_kind(&p) != "other" {
                files.push(p);
            }
        }
        files.sort();
        return Ok(files);
    }
    anyhow::bail!("Input path does not exist: {}", input.display());
}

// ---------------------------------------------------------------------------
// `glossub models`
// ---------------------------------------------------------------------------

async fn handle_models(cfg: &AppConfig, action: ModelCommands) -> anyhow::Result<()> {
    let (_cpu, _cores, ram_gb) = detect_hardware();
    let models_dir = cfg.models_dir();
    let catalog = WhisperModelSpec::catalog(Some(&models_dir), ram_gb);

    match action {
        ModelCommands::List => {
            println!(
                "{:<22} {:>8}  {:>7}  {:<10} {:<10} NOTES",
                "MODEL ID", "SIZE", "MIN RAM", "TIER", "STATUS"
            );
            println!("{}", "-".repeat(76));
            for m in catalog {
                let status = if m.installed {
                    if m.bundled { "bundled" } else { "installed" }
                } else if m.corrupt {
                    "corrupt"
                } else if m.partial_bytes > 0 {
                    "partial"
                } else {
                    "available"
                };
                let notes = if m.id == cfg.whisper.default_model {
                    "selected"
                } else if m.recommended {
                    "RAM suggestion"
                } else {
                    ""
                };
                println!(
                    "{:<22} {:>5.0} MB  {:>4} GB  {:<10} {:<10} {}",
                    m.id,
                    m.size_bytes as f64 / 1_000_000.0,
                    m.min_ram_gb,
                    m.quality_tier,
                    status,
                    notes
                );
            }
            println!("\nModels directory: {}", models_dir.display());
        }
        ModelCommands::Recommend => {
            println!("{}", WhisperModelSpec::recommended_id_for_ram(ram_gb));
        }
        ModelCommands::Download { id } => {
            let spec = whisper::find_model_spec(&id)?;
            println!(
                "Downloading Whisper model '{}' ({:.0} MB) to {}...",
                spec.id,
                spec.size_bytes as f64 / 1_000_000.0,
                models_dir.display()
            );

            let (tx, mut rx) = broadcast::channel::<ModelDownloadEvent>(64);
            let pb = ProgressBar::new(spec.size_bytes);
            pb.set_style(
                ProgressStyle::with_template(
                    "{spinner:.green} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, {eta})",
                )
                .unwrap_or_else(|_| ProgressStyle::default_bar())
                .progress_chars("#>-"),
            );

            let pb_task = pb.clone();
            let ui_handle = tokio::spawn(async move {
                while let Ok(ev) = rx.recv().await {
                    match ev {
                        ModelDownloadEvent::Progress {
                            downloaded_bytes,
                            total_bytes,
                            ..
                        } => {
                            if let Some(tot) = total_bytes {
                                pb_task.set_length(tot);
                            }
                            pb_task.set_position(downloaded_bytes);
                        }
                        ModelDownloadEvent::Done { size_bytes, .. } => {
                            pb_task.set_length(size_bytes);
                            pb_task.set_position(size_bytes);
                            pb_task.finish_with_message("Downloaded");
                            break;
                        }
                        ModelDownloadEvent::Error { error, .. } => {
                            pb_task.abandon_with_message(format!("Error: {error}"));
                            break;
                        }
                    }
                }
            });

            let final_path = whisper::download_model(&id, &models_dir, Some(tx), None).await?;
            let _ = ui_handle.await;
            println!("Installed: {}", final_path.display());
        }
        ModelCommands::Remove { id } => {
            let removed = whisper::remove_model(&id, &models_dir)?;
            if removed {
                println!("Removed Whisper model '{id}'.");
            } else {
                println!("Whisper model '{id}' was not installed.");
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `glossub doctor`
// ---------------------------------------------------------------------------

async fn handle_doctor(cfg: &AppConfig, as_json: bool) -> anyhow::Result<()> {
    let detected = providers::detect_all_providers(cfg).await;
    let report = doctor::collect_doctor_report(cfg, detected).await;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("GlosSub v{} System Diagnostics", report.version);
    println!("{}", "=".repeat(64));
    println!(
        "  System:         {} / {} ({}, {} cores, {:.1} GB RAM)",
        report.os, report.arch, report.cpu_brand, report.cpu_cores, report.ram_gb
    );
    println!(
        "  GPU / Whisper:  {} ({})",
        report.gpu_accel, report.whisper_backend
    );
    println!(
        "  FFmpeg:         {}",
        if report.ffmpeg_ok {
            format!(
                "OK ({})",
                report.ffmpeg_version.as_deref().unwrap_or("present")
            )
        } else {
            "MISSING".to_string()
        }
    );
    println!(
        "  FFprobe:        {}",
        if report.ffprobe_ok { "OK" } else { "MISSING" }
    );
    println!(
        "  Whisper Models: {} (recommended: {})",
        if report.whisper_models_downloaded.is_empty() {
            "none downloaded".to_string()
        } else {
            report.whisper_models_downloaded.join(", ")
        },
        report.recommended_whisper_model
    );
    println!("  Data Directory: {}", report.data_dir.display());
    println!();
    println!("  AI Providers (Local Subscription CLIs & APIs):");
    println!(
        "  {:<12} {:<10} {:<14} DETAIL",
        "ID", "INSTALLED", "AUTHENTICATED"
    );
    println!("  {}", "-".repeat(60));
    for p in &report.detected_clis {
        println!(
            "  {:<12} {:<10} {:<14} {}",
            p.id,
            if p.installed { "yes" } else { "no" },
            if p.authenticated { "ready" } else { "no" },
            p.detail.as_deref().unwrap_or("")
        );
    }

    if !report.detected_api_keys.is_empty() {
        println!(
            "\n  API Keys Detected: {}",
            report.detected_api_keys.join(", ")
        );
    }

    println!();
    if report.ready {
        println!("  Status: READY");
    } else {
        println!("  Status: SETUP NEEDED");
        for w in &report.warnings {
            println!("    - {w}");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `glossub config`
// ---------------------------------------------------------------------------

fn handle_config(cfg: &mut AppConfig, action: ConfigCommands) -> anyhow::Result<()> {
    match action {
        ConfigCommands::Show => {
            println!("{}", toml::to_string_pretty(&cfg.redacted())?);
            let configured_keys: Vec<&str> = cfg.api_keys.keys().map(String::as_str).collect();
            if !configured_keys.is_empty() {
                println!(
                    "# Saved local API keys (redacted): {}",
                    configured_keys.join(", ")
                );
            }
        }
        ConfigCommands::Path => {
            println!(
                "{}",
                AppConfig::config_path(&cfg.resolve_data_dir()).display()
            );
        }
        ConfigCommands::Set { key, value } => {
            apply_config_set(cfg, &key, &value)?;
            cfg.save()?;
            if key.starts_with("api_keys.") {
                println!("Saved redacted secret for '{key}'.");
            } else {
                println!("Updated {key} = {value}");
            }
        }
    }
    Ok(())
}

fn parse_bool(val: &str) -> anyhow::Result<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => anyhow::bail!("expected boolean (true/false), got '{val}'"),
    }
}

fn apply_config_set(cfg: &mut AppConfig, key: &str, value: &str) -> anyhow::Result<()> {
    let k = key.trim();
    let v = value.trim();

    if let Some(pid) = k.strip_prefix("api_keys.") {
        if pid.is_empty() {
            anyhow::bail!("provider id cannot be empty in '{k}'");
        }
        if v.is_empty() {
            cfg.api_keys.remove(pid);
        } else {
            cfg.api_keys.insert(pid.to_string(), v.to_string());
        }
        return Ok(());
    }

    if let Some(rest) = k.strip_prefix("providers.") {
        let mut parts = rest.splitn(2, '.');
        let pid = parts.next().unwrap_or("");
        let field = parts.next().unwrap_or("");
        let prov = cfg
            .providers
            .iter_mut()
            .find(|p| p.id == pid)
            .ok_or_else(|| GlossubError::NotFound(format!("unknown provider '{pid}'")))?;
        match field {
            "model" => prov.model = (!v.is_empty()).then_some(v.to_string()),
            "base_url" => prov.base_url = (!v.is_empty()).then_some(v.to_string()),
            "effort" => prov.effort = (!v.is_empty()).then_some(v.to_string()),
            "enabled" => prov.enabled = parse_bool(v)?,
            "binary_path" => prov.binary_path = (!v.is_empty()).then_some(v.to_string()),
            "max_concurrency" => prov.max_concurrency = v.parse::<usize>()?.max(1),
            "timeout_secs" => prov.timeout_secs = v.parse::<u64>()?.max(5),
            _ => anyhow::bail!("unsupported provider field '{field}'"),
        }
        return Ok(());
    }

    match k {
        "server.host" | "host" => cfg.server.host = v.to_string(),
        "server.port" | "port" => cfg.server.port = v.parse()?,
        "whisper.default_model" | "whisper.model" | "whisper_model" => {
            cfg.whisper.default_model = v.to_string();
        }
        "whisper.backend" => {
            cfg.whisper.backend = match v.to_ascii_lowercase().as_str() {
                "builtin" => WhisperBackendKind::Builtin,
                "cli" => WhisperBackendKind::Cli,
                _ => anyhow::bail!("expected 'builtin' or 'cli', got '{v}'"),
            };
        }
        "whisper.threads" => cfg.whisper.threads = Some(v.parse::<usize>()?.max(1)),
        "whisper.idle_unload_secs" => cfg.whisper.idle_unload_secs = v.parse()?,
        "translation.default_source_lang" | "source_lang" => {
            cfg.translation.default_source_lang = v.to_string();
        }
        "translation.default_target_lang" | "target_lang" => {
            cfg.translation.default_target_lang = v.to_string();
        }
        "translation.default_provider_id" | "provider" => {
            cfg.translation.default_provider_id = v.to_string();
        }
        "translation.default_model" | "model" => {
            cfg.translation.default_model = (!v.is_empty()).then_some(v.to_string());
        }
        "translation.batch_size" | "batch_size" => {
            cfg.translation.batch_size = v.parse::<usize>()?.max(1);
        }
        "translation.context_window" | "context_window" => {
            cfg.translation.context_window = v.parse()?;
        }
        "translation.concurrency" | "concurrency" => {
            cfg.translation.concurrency = v.parse::<usize>()?.max(1);
        }
        "translation.two_pass_mode" | "two_pass" => {
            cfg.translation.two_pass_mode = parse_bool(v)?;
        }
        "translation.enable_show_bible" | "show_bible" => {
            cfg.translation.enable_show_bible = parse_bool(v)?;
        }
        "translation.align" | "align" => cfg.translation.align = parse_bool(v)?,
        "translation.study_notes" | "study_notes" => cfg.translation.study_notes = parse_bool(v)?,
        "translation.default_layout" | "layout" => {
            cfg.translation.default_layout = match v.to_ascii_lowercase().as_str() {
                "aligned" => RenderLayout::Aligned,
                "stacked" => RenderLayout::Stacked,
                _ => anyhow::bail!("expected 'aligned' or 'stacked', got '{v}'"),
            };
        }
        "translation.romaji" | "romaji" => {
            cfg.translation.romaji = match v.to_ascii_lowercase().as_str() {
                "off" => RomajiMode::Off,
                "extra" => RomajiMode::Extra,
                "replace" => RomajiMode::Replace,
                _ => anyhow::bail!("expected 'off', 'extra', or 'replace', got '{v}'"),
            };
        }
        "translation.formats" | "formats" => {
            cfg.translation.formats = v
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
        }
        _ => anyhow::bail!("unknown config key '{k}'"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `glossub vocab`
// ---------------------------------------------------------------------------

async fn handle_vocab(cfg: &AppConfig, action: VocabCommands) -> anyhow::Result<()> {
    let db = Database::open(cfg.db_path())?;
    match action {
        VocabCommands::List { query, lang } => {
            let entries = db.list_vocab(query, lang, 200).await?;
            if entries.is_empty() {
                println!("No saved vocabulary entries found.");
                return Ok(());
            }
            println!(
                "{:<5} {:<7} {:<22} {:<30} SOURCE",
                "ID", "LANG", "TERM", "MEANING"
            );
            println!("{}", "-".repeat(82));
            for e in entries {
                let term = if e.reading.is_empty() {
                    e.surface.clone()
                } else {
                    format!("{} ({})", e.surface, e.reading)
                };
                println!(
                    "{:<5} {:<7} {:<22} {:<30} {}",
                    e.id,
                    format!("{}->{}", e.source_lang, e.target_lang),
                    truncate_display(&term, 21),
                    truncate_display(&e.contextual_meaning, 29),
                    truncate_display(&e.source_title, 20),
                );
            }
        }
        VocabCommands::Export { out, lang } => {
            let entries = db.export_vocab_all(lang).await?;
            let tsv = render::render_anki_tsv(&entries);
            if out.as_os_str() == "-" {
                print!("{tsv}");
            } else {
                let bytes = render::write_atomic(&out, &tsv)?;
                println!(
                    "Exported {} vocabulary card(s) to {} ({bytes} bytes).",
                    entries.len(),
                    out.display()
                );
            }
        }
    }
    Ok(())
}

fn truncate_display(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = chars[..max_chars.saturating_sub(1)].iter().collect();
        out.push('…');
        out
    }
}
