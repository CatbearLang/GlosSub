//! Local Whisper transcription (`whisper-rs` with Metal/CUDA/Vulkan/CPU + `whisper-cli` fallback),
//! pre-ASR adaptive energy/ZCR VAD speech segmentation, and resumable GGML model manager.

use crate::{
    error::{GlossubError, Result},
    media::find_binary,
    models::{
        ModelDownloadEvent, Transcript, TranscriptSegment, WhisperBackendKind, WhisperModelSpec,
        WordTiming,
    },
};
use futures_util::StreamExt;
use reqwest::header::RANGE;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

/// Whisper native sample rate (16 kHz mono float32).
pub const WHISPER_SAMPLE_RATE: usize = 16_000;

/// Options controlling a single local transcription run.
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    pub model_id: String,
    pub model_path: PathBuf,
    pub backend: WhisperBackendKind,
    pub cli_binary_path: Option<PathBuf>,
    /// `None` or `Some("auto")` triggers automatic language detection.
    pub language: Option<String>,
    pub threads: Option<usize>,
}

/// Progress callback receiving `(fraction 0.0..=1.0, human_message)`.
pub type ProgressCallback = Arc<dyn Fn(f64, String) + Send + Sync>;

// ---------------------------------------------------------------------------
// Pre-ASR Adaptive Energy + Zero-Crossing Rate VAD
// ---------------------------------------------------------------------------

/// Detects speech regions `(start_sample, end_sample)` in 16 kHz mono `f32` PCM.
///
/// Uses adaptive noise-floor RMS + zero-crossing hysteresis with:
/// - `350 ms` hangover padding
/// - `250 ms` minimum speech duration
/// - `< 600 ms` silence gap merging
/// - `28 s` max window cap (splitting long speech at the lowest-energy frame inside `[18s, 28s]`)
///
/// Running Whisper per speech window eliminates silence hallucinations and timestamp collapses.
pub fn detect_speech_regions(samples: &[f32]) -> Vec<(usize, usize)> {
    const FRAME_LEN: usize = 480; // 30 ms at 16 kHz
    const HOP_LEN: usize = 160; // 10 ms at 16 kHz
    const HANGOVER_FRAMES: usize = 35; // 350 ms
    const MIN_SPEECH_FRAMES: usize = 25; // 250 ms
    const MERGE_GAP_SAMPLES: usize = 9_600; // 600 ms
    const PAD_SAMPLES: usize = 2_400; // 150 ms edge pad
    const MAX_WINDOW_SAMPLES: usize = 28 * WHISPER_SAMPLE_RATE; // 28 s
    const MIN_SPLIT_SEARCH_SAMPLES: usize = 18 * WHISPER_SAMPLE_RATE; // 18 s

    if samples.len() < FRAME_LEN {
        if samples.iter().any(|s| s.abs() > 0.01) {
            return vec![(0, samples.len())];
        }
        return Vec::new();
    }

    let n_frames = (samples.len() - FRAME_LEN) / HOP_LEN + 1;
    let mut rms = Vec::with_capacity(n_frames);
    let mut zcr = Vec::with_capacity(n_frames);

    for i in 0..n_frames {
        let start = i * HOP_LEN;
        let frame = &samples[start..start + FRAME_LEN];
        let mut energy_sum = 0.0f64;
        let mut crossings = 0usize;
        let mut prev = frame[0];
        for &s in frame {
            let v = s as f64;
            energy_sum += v * v;
            if (s >= 0.0 && prev < 0.0) || (s < 0.0 && prev >= 0.0) {
                crossings += 1;
            }
            prev = s;
        }
        rms.push((energy_sum / FRAME_LEN as f64).sqrt() as f32);
        zcr.push(crossings as f32 / FRAME_LEN as f32);
    }

    // Adaptive noise floor from the 15th percentile of frame RMS.
    let mut sorted_rms = rms.clone();
    sorted_rms.sort_by(|a, b| a.total_cmp(b));
    let p15 = sorted_rms[(sorted_rms.len() * 15) / 100];
    let max_rms = *sorted_rms.last().unwrap_or(&0.0);
    if max_rms < 0.005 {
        return Vec::new();
    }

    let noise_floor = p15.clamp(0.002, 0.03);
    let enter_thresh = (noise_floor * 2.8).max(0.011).min(max_rms * 0.45);
    let exit_thresh = (noise_floor * 1.7).max(0.006).min(enter_thresh * 0.75);

    // Hysteresis state machine with hangover.
    let mut raw_regions: Vec<(usize, usize)> = Vec::new();
    let mut in_speech = false;
    let mut speech_start_frame = 0usize;
    let mut hangover_left = 0usize;

    for i in 0..n_frames {
        let e = rms[i];
        let z = zcr[i];
        let voice_like_zcr = (0.005..=0.40).contains(&z);
        let strong_enter = e >= enter_thresh && (voice_like_zcr || e >= enter_thresh * 1.6);
        let stay_active = e >= exit_thresh && (voice_like_zcr || e >= exit_thresh * 1.5);

        if !in_speech {
            if strong_enter {
                in_speech = true;
                speech_start_frame = i;
                hangover_left = HANGOVER_FRAMES;
            }
        } else if stay_active {
            hangover_left = HANGOVER_FRAMES;
        } else if hangover_left > 0 {
            hangover_left -= 1;
        } else {
            let end_frame = i
                .saturating_sub(HANGOVER_FRAMES / 2)
                .max(speech_start_frame + 1);
            if end_frame.saturating_sub(speech_start_frame) >= MIN_SPEECH_FRAMES {
                let s = (speech_start_frame * HOP_LEN).saturating_sub(PAD_SAMPLES);
                let e_samp = ((end_frame * HOP_LEN) + FRAME_LEN + PAD_SAMPLES).min(samples.len());
                raw_regions.push((s, e_samp));
            }
            in_speech = false;
        }
    }

    if in_speech {
        let end_frame = n_frames;
        if end_frame.saturating_sub(speech_start_frame) >= MIN_SPEECH_FRAMES {
            let s = (speech_start_frame * HOP_LEN).saturating_sub(PAD_SAMPLES);
            raw_regions.push((s, samples.len()));
        }
    }

    if raw_regions.is_empty() {
        return Vec::new();
    }

    // Merge adjacent regions separated by < 600 ms.
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(raw_regions.len());
    for (s, e) in raw_regions {
        if let Some(last) = merged.last_mut()
            && s <= last.1 + MERGE_GAP_SAMPLES
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }

    // Split any window exceeding 28s at the lowest-RMS frame inside [18s, 28s].
    let mut windows = Vec::with_capacity(merged.len());
    for (mut s, e) in merged {
        while e.saturating_sub(s) > MAX_WINDOW_SAMPLES {
            let search_start_frame = (s + MIN_SPLIT_SEARCH_SAMPLES) / HOP_LEN;
            let search_end_frame =
                ((s + MAX_WINDOW_SAMPLES) / HOP_LEN).min(n_frames.saturating_sub(1));
            let mut best_frame = search_end_frame;
            let mut best_energy = f32::INFINITY;
            for (idx, &val) in rms
                .iter()
                .enumerate()
                .take(search_end_frame + 1)
                .skip(search_start_frame)
            {
                if val < best_energy {
                    best_energy = val;
                    best_frame = idx;
                }
            }
            let split_sample = (best_frame * HOP_LEN).max(s + WHISPER_SAMPLE_RATE).min(e);
            windows.push((s, split_sample));
            s = split_sample;
        }
        if e > s {
            windows.push((s, e));
        }
    }

    windows
}

// ---------------------------------------------------------------------------
// Transcription Entry Point (Built-in whisper-rs + whisper-cli fallback)
// ---------------------------------------------------------------------------

/// Transcribes 16 kHz mono `f32` PCM locally using either built-in `whisper-rs` or `whisper-cli`.
pub async fn transcribe_samples(
    samples: Vec<f32>,
    opts: TranscribeOptions,
    cancel: Option<CancellationToken>,
    progress: Option<ProgressCallback>,
) -> Result<Transcript> {
    transcribe_resumable(samples, opts, cancel, progress, None).await
}

pub(crate) struct WindowCache {
    pub db: crate::db::Database,
    pub job_id: String,
    pub resume: bool,
}

pub(crate) async fn transcribe_resumable(
    samples: Vec<f32>,
    opts: TranscribeOptions,
    cancel: Option<CancellationToken>,
    progress: Option<ProgressCallback>,
    cache: Option<WindowCache>,
) -> Result<Transcript> {
    #[cfg(not(feature = "whisper-builtin"))]
    let _ = cache;
    if samples.is_empty() {
        return Err(GlossubError::Whisper(
            "cannot transcribe empty audio buffer".to_string(),
        ));
    }
    if !opts.model_path.is_file() {
        return Err(GlossubError::NotFound(format!(
            "Whisper GGML model '{}' not found at {} — download it first via Models",
            opts.model_id,
            opts.model_path.display()
        )));
    }

    match opts.backend {
        WhisperBackendKind::Builtin => {
            #[cfg(feature = "whisper-builtin")]
            {
                transcribe_builtin(samples, opts, cancel, cache, progress).await
            }
            #[cfg(not(feature = "whisper-builtin"))]
            {
                transcribe_via_cli(samples, opts, cancel, progress).await
            }
        }
        WhisperBackendKind::Cli => transcribe_via_cli(samples, opts, cancel, progress).await,
    }
}

#[cfg(feature = "whisper-builtin")]
async fn transcribe_builtin(
    samples: Vec<f32>,
    opts: TranscribeOptions,
    cancel: Option<CancellationToken>,
    cache: Option<WindowCache>,
    progress: Option<ProgressCallback>,
) -> Result<Transcript> {
    tokio::task::spawn_blocking(move || {
        use std::sync::Once;
        use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

        static LOG_INIT: Once = Once::new();
        LOG_INIT.call_once(whisper_rs::install_logging_hooks);

        let duration = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
        let vad_windows = detect_speech_regions(&samples);
        let speech_regions: Vec<(f64, f64)> = vad_windows
            .iter()
            .map(|&(s, e)| {
                (
                    s as f64 / WHISPER_SAMPLE_RATE as f64,
                    e as f64 / WHISPER_SAMPLE_RATE as f64,
                )
            })
            .collect();

        if vad_windows.is_empty() {
            return Ok(Transcript {
                language: opts
                    .language
                    .as_deref()
                    .filter(|l| !l.is_empty() && *l != "auto")
                    .unwrap_or("en")
                    .to_string(),
                duration,
                segments: Vec::new(),
                speech_regions,
            });
        }

        if let Some(cb) = &progress {
            cb(
                0.02,
                format!(
                    "Loading Whisper model '{}' ({} speech windows)...",
                    opts.model_id,
                    vad_windows.len()
                ),
            );
        }

        // Lazy-load WhisperContext ONLY for the active transcription; dropped on return!
        let mut ctx_params = WhisperContextParameters::default();
        ctx_params.use_gpu(cfg!(any(
            feature = "metal",
            feature = "cuda",
            feature = "vulkan"
        )));

        let ctx = WhisperContext::new_with_params(&opts.model_path, ctx_params)
            .map_err(|e| GlossubError::Whisper(format!("failed to load Whisper model: {e}")))?;
        let mut state = ctx
            .create_state()
            .map_err(|e| GlossubError::Whisper(format!("failed to create Whisper state: {e}")))?;

        let n_threads = opts.threads.unwrap_or_else(|| {
            let cores = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            cores.clamp(1, 6)
        }) as i32;

        let explicit_lang = opts
            .language
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"))
            .map(str::to_string);

        let mut all_segments = Vec::new();
        let mut lang_votes: HashMap<String, f64> = HashMap::new();
        let total_windows = vad_windows.len();
        let eot_id = ctx.token_eot();

        for (win_idx, &(win_start, win_end)) in vad_windows.iter().enumerate() {
            if let Some(tok) = &cancel
                && tok.is_cancelled()
            {
                return Err(GlossubError::Cancelled);
            }

            let window_samples = &samples[win_start..win_end];
            let window_offset_sec = win_start as f64 / WHISPER_SAMPLE_RATE as f64;
            let window_dur_sec = window_samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;

            let stage = format!("asr_v1_{win_start}_{win_end}");
            if let Some(cache) = &cache
                && cache.resume
                && let Some(json) = tokio::runtime::Handle::current()
                    .block_on(cache.db.load_checkpoint(&cache.job_id, &stage))?
                && let Ok((lang, saved)) =
                    serde_json::from_str::<(String, Vec<TranscriptSegment>)>(&json)
            {
                *lang_votes.entry(lang).or_insert(0.0) += window_dur_sec;
                all_segments.extend(saved);
                if let Some(cb) = &progress {
                    cb(
                        (win_idx + 1) as f64 / total_windows as f64,
                        format!("Restored speech window {}/{total_windows}", win_idx + 1),
                    );
                }
                continue;
            }
            let first_segment = all_segments.len();
            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
            params.set_n_threads(n_threads);
            params.set_translate(false);
            params.set_no_context(true);
            params.set_token_timestamps(true);
            params.set_suppress_blank(true);
            params.set_suppress_nst(true);
            params.set_no_speech_thold(0.6);
            params.set_logprob_thold(-1.0);
            params.set_entropy_thold(2.4);
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);
            params.set_language(explicit_lang.as_deref());

            state.full(params, window_samples).map_err(|e| {
                GlossubError::Whisper(format!("Whisper decode failed on window {win_idx}: {e}"))
            })?;

            let detected = whisper_rs::get_lang_str(state.full_lang_id_from_state())
                .unwrap_or("en")
                .to_string();
            *lang_votes.entry(detected.clone()).or_insert(0.0) += window_dur_sec;
            let seg_lang = explicit_lang.as_deref().unwrap_or(&detected);

            let n_segs = state.full_n_segments();
            for seg_i in 0..n_segs {
                let Some(seg) = state.get_segment(seg_i) else {
                    continue;
                };
                let text = seg
                    .to_str_lossy()
                    .map(|c| c.trim().to_string())
                    .unwrap_or_default();
                if text.is_empty() {
                    continue;
                }

                let seg_start = (window_offset_sec + (seg.start_timestamp() as f64 * 0.01))
                    .clamp(0.0, duration);
                let seg_end = (window_offset_sec + (seg.end_timestamp() as f64 * 0.01))
                    .clamp(seg_start, duration);
                let no_speech_prob = Some(seg.no_speech_probability());

                let mut raw_tokens = Vec::new();
                let mut logprob_sum = 0.0f64;
                let mut logprob_count = 0usize;

                let n_toks = seg.n_tokens();
                for tok_i in 0..n_toks {
                    let Some(tok) = seg.get_token(tok_i) else {
                        continue;
                    };
                    if tok.token_id() >= eot_id {
                        continue;
                    }
                    let Ok(bytes) = tok.to_bytes() else {
                        continue;
                    };
                    if bytes.is_empty() {
                        continue;
                    }
                    let data = tok.token_data();
                    let t0 =
                        (window_offset_sec + (data.t0 as f64 * 0.01)).clamp(seg_start, seg_end);
                    let t1 = (window_offset_sec + (data.t1 as f64 * 0.01)).clamp(t0, seg_end);
                    if data.plog.is_finite() {
                        logprob_sum += data.plog as f64;
                        logprob_count += 1;
                    }
                    raw_tokens.push(RawTokenPiece {
                        bytes: bytes.to_vec(),
                        start: t0,
                        end: t1,
                        prob: data.p.clamp(0.0, 1.0),
                    });
                }

                let mut text = text;
                let mut words = assemble_words(&raw_tokens, seg_lang);
                let avg_logprob = if logprob_count > 0 {
                    Some((logprob_sum / logprob_count as f64) as f32)
                } else {
                    None
                };

                let Some((clean_start, clean_end)) = sanitize_segment_tail(
                    seg_start,
                    seg_end,
                    &mut text,
                    &mut words,
                    seg_lang,
                    no_speech_prob,
                    avg_logprob,
                ) else {
                    continue;
                };

                all_segments.push(TranscriptSegment {
                    start: clean_start,
                    end: clean_end,
                    text,
                    words,
                    no_speech_prob,
                    avg_logprob,
                    speaker: None,
                });
            }

            if let Some(cache) = &cache {
                let json = serde_json::to_string(&(&detected, &all_segments[first_segment..]))?;
                tokio::runtime::Handle::current().block_on(cache.db.save_checkpoint(
                    &cache.job_id,
                    &stage,
                    &json,
                ))?;
            }
            if let Some(cb) = &progress {
                let frac = (win_idx + 1) as f64 / total_windows as f64;
                cb(
                    frac,
                    format!("Transcribed speech window {}/{total_windows}", win_idx + 1),
                );
            }
        }

        // Explicitly drop state and context so unified memory/VRAM is released right away.
        drop(state);
        drop(ctx);

        let resolved_lang = explicit_lang.unwrap_or_else(|| {
            lang_votes
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(l, _)| l)
                .unwrap_or_else(|| "en".to_string())
        });

        Ok(Transcript {
            language: resolved_lang,
            duration,
            segments: all_segments,
            speech_regions,
        })
    })
    .await
    .map_err(|e| GlossubError::Whisper(format!("whisper worker thread panicked: {e}")))?
}

struct RawTokenPiece {
    bytes: Vec<u8>,
    start: f64,
    end: f64,
    prob: f32,
}

/// Merges Whisper BPE byte pieces into UTF-8 safe `WordTiming` tokens.
/// Buffers incomplete multibyte UTF-8 sequences (crucial for CJK!) and merges subword pieces
/// on space-delimited scripts while keeping CJK tokens clean.
fn assemble_words(tokens: &[RawTokenPiece], lang: &str) -> Vec<WordTiming> {
    let is_cjk = matches!(lang, "ja" | "zh" | "yue");

    // Step 1: decode raw BPE byte sequences into valid UTF-8 pieces without splitting multibyte chars.
    let mut decoded: Vec<(String, f64, f64, f32)> = Vec::new();
    let mut byte_buf: Vec<u8> = Vec::new();
    let mut buf_start = 0.0f64;
    let mut buf_end = 0.0f64;
    let mut prob_sum = 0.0f32;
    let mut prob_n = 0usize;

    for tok in tokens {
        if byte_buf.is_empty() {
            buf_start = tok.start;
        }
        buf_end = tok.end.max(buf_start);
        prob_sum += tok.prob;
        prob_n += 1;
        byte_buf.extend_from_slice(&tok.bytes);

        if let Ok(text) = std::str::from_utf8(&byte_buf) {
            decoded.push((
                text.to_string(),
                buf_start,
                buf_end,
                prob_sum / prob_n.max(1) as f32,
            ));
            byte_buf.clear();
            prob_sum = 0.0;
            prob_n = 0;
        }
    }
    if !byte_buf.is_empty() {
        let lossy = String::from_utf8_lossy(&byte_buf).into_owned();
        decoded.push((lossy, buf_start, buf_end, prob_sum / prob_n.max(1) as f32));
    }

    // Step 2: merge subword tokens into clean words.
    let mut words: Vec<WordTiming> = Vec::new();
    for (raw_text, start, end, prob) in decoded {
        let starts_with_space = raw_text.starts_with(char::is_whitespace);
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            continue;
        }

        if is_cjk {
            words.push(WordTiming {
                text: trimmed.to_string(),
                start,
                end,
                prob: Some(prob),
                speaker: None,
            });
        } else if !starts_with_space && let Some(prev) = words.last_mut() {
            prev.text.push_str(trimmed);
            prev.end = prev.end.max(end);
            prev.prob = Some(match prev.prob {
                Some(p) => (p + prob) * 0.5,
                None => prob,
            });
        } else {
            words.push(WordTiming {
                text: trimmed.to_string(),
                start,
                end,
                prob: Some(prob),
                speaker: None,
            });
        }
    }

    words
}

/// Subprocess fallback invoking external `whisper-cli -m <model> -ojf -ml 1`.
async fn transcribe_via_cli(
    samples: Vec<f32>,
    opts: TranscribeOptions,
    cancel: Option<CancellationToken>,
    progress: Option<ProgressCallback>,
) -> Result<Transcript> {
    let bin = opts
        .cli_binary_path
        .clone()
        .or_else(|| find_binary("whisper-cli"))
        .or_else(|| find_binary("whisper-cpp"))
        .ok_or_else(|| {
            GlossubError::Whisper(
                "whisper-cli not found in PATH (and builtin whisper-rs backend was not used)"
                    .to_string(),
            )
        })?;

    let duration = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
    let speech_regions: Vec<(f64, f64)> = detect_speech_regions(&samples)
        .into_iter()
        .map(|(s, e)| {
            (
                s as f64 / WHISPER_SAMPLE_RATE as f64,
                e as f64 / WHISPER_SAMPLE_RATE as f64,
            )
        })
        .collect();

    let tmp_dir = tempfile::tempdir()?;
    let wav_path = tmp_dir.path().join("input.wav");
    let out_prefix = tmp_dir.path().join("out");
    write_pcm16_wav(&wav_path, &samples)?;

    if let Some(cb) = &progress {
        cb(
            0.1,
            format!("Running whisper-cli with '{}'...", opts.model_id),
        );
    }

    let mut cmd = Command::new(&bin);
    cmd.arg("-m")
        .arg(&opts.model_path)
        .arg("-f")
        .arg(&wav_path)
        .arg("-of")
        .arg(&out_prefix)
        .args(["-ojf", "-ml", "1"]);
    if let Some(lang) = opts
        .language
        .as_deref()
        .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"))
    {
        cmd.args(["-l", lang]);
    } else {
        cmd.args(["-l", "auto"]);
    }

    let child = cmd.output();
    let output = if let Some(tok) = cancel {
        tokio::select! {
            _ = tok.cancelled() => return Err(GlossubError::Cancelled),
            res = child => res?,
        }
    } else {
        child.await?
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(GlossubError::Whisper(format!(
            "whisper-cli failed: {stderr}"
        )));
    }

    let json_path = tmp_dir.path().join("out.json");
    let raw = tokio::fs::read_to_string(&json_path).await.map_err(|e| {
        GlossubError::Whisper(format!("failed to read whisper-cli JSON output: {e}"))
    })?;
    let mut transcript = parse_whisper_cli_json(&raw, duration)?;
    transcript.speech_regions = speech_regions;

    if let Some(cb) = &progress {
        cb(1.0, "Transcription complete".to_string());
    }
    Ok(transcript)
}

fn write_pcm16_wav(path: &Path, samples: &[f32]) -> Result<()> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&(WHISPER_SAMPLE_RATE as u32).to_le_bytes());
    buf.extend_from_slice(&((WHISPER_SAMPLE_RATE * 2) as u32).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let i = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&i.to_le_bytes());
    }
    std::fs::write(path, buf)?;
    Ok(())
}

fn parse_whisper_cli_json(raw: &str, duration: f64) -> Result<Transcript> {
    let val: serde_json::Value = serde_json::from_str(raw)?;
    let language = val
        .pointer("/result/language")
        .and_then(|v| v.as_str())
        .unwrap_or("en")
        .to_string();

    let mut segments = Vec::new();
    if let Some(arr) = val.get("transcription").and_then(|v| v.as_array()) {
        for item in arr {
            let text = item
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if text.is_empty() {
                continue;
            }
            let start = item
                .pointer("/offsets/from")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
                / 1000.0;
            let end = item
                .pointer("/offsets/to")
                .and_then(|v| v.as_f64())
                .unwrap_or(start * 1000.0)
                / 1000.0;

            let mut words = Vec::new();
            if let Some(toks) = item.get("tokens").and_then(|v| v.as_array()) {
                for tok in toks {
                    let t_text = tok
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    if t_text.is_empty() || (t_text.starts_with('[') && t_text.ends_with(']')) {
                        continue;
                    }
                    let w_start = tok
                        .pointer("/offsets/from")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(start * 1000.0)
                        / 1000.0;
                    let w_end = tok
                        .pointer("/offsets/to")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(w_start * 1000.0)
                        / 1000.0;
                    let prob = tok.get("p").and_then(|v| v.as_f64()).map(|p| p as f32);
                    words.push(WordTiming {
                        text: t_text.to_string(),
                        start: w_start,
                        end: w_end.max(w_start),
                        prob,
                        speaker: None,
                    });
                }
            }

            let mut text = text;
            let Some((clean_start, clean_end)) = sanitize_segment_tail(
                start,
                end.max(start),
                &mut text,
                &mut words,
                &language,
                None,
                None,
            ) else {
                continue;
            };

            segments.push(TranscriptSegment {
                start: clean_start,
                end: clean_end,
                text,
                words,
                no_speech_prob: None,
                avg_logprob: None,
                speaker: None,
            });
        }
    }

    Ok(Transcript {
        language,
        duration,
        segments,
        speech_regions: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// GGML Model Manager (Catalog, Resumable HTTP Range Download, Removal)
// ---------------------------------------------------------------------------

// Cache only successful checks in this process. Revalidate after a replacement,
// modification or restart, without hashing hundreds of MB on every UI poll.
fn verify_file(path: &Path, spec: &WhisperModelSpec) -> Result<bool> {
    use std::{sync::OnceLock, time::SystemTime};
    type Fingerprint = (u64, SystemTime, Option<SystemTime>, String);
    static VERIFIED: OnceLock<Mutex<HashMap<PathBuf, Fingerprint>>> = OnceLock::new();
    let cache = VERIFIED.get_or_init(Default::default);
    let meta = std::fs::metadata(path)?;
    let Some(expected) = &spec.sha256 else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() != spec.size_bytes {
        return Ok(false);
    }
    let key = (
        meta.len(),
        meta.modified()?,
        meta.created().ok(),
        expected.clone(),
    );
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.get(path) == Some(&key) {
        return Ok(true);
    }
    guard.remove(path);
    let mut reader = std::io::BufReader::with_capacity(256 * 1024, std::fs::File::open(path)?);
    let mut hash = Sha256::new();
    let len = std::io::copy(&mut reader, &mut hash)?;
    if len != spec.size_bytes || !hex::encode(hash.finalize()).eq_ignore_ascii_case(expected) {
        return Ok(false);
    }
    guard.insert(path.into(), key);
    Ok(true)
}

pub(crate) fn inspect_model(spec: &mut WhisperModelSpec, dir: &Path) {
    let bundled = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|parent| parent.join("models")));
    inspect_locations(spec, dir, bundled.as_deref());
}

fn inspect_locations(spec: &mut WhisperModelSpec, dir: &Path, bundle: Option<&Path>) {
    let local = dir.join(&spec.filename);
    let part = dir.join(format!("{}.part", spec.filename));
    spec.partial_bytes = part.metadata().map(|m| m.len()).unwrap_or_default();
    spec.progress = (spec.partial_bytes as f64 / spec.size_bytes as f64).min(1.0);
    for (base, bundled) in std::iter::once((dir, false)).chain(bundle.map(|p| (p, true))) {
        let path = base.join(&spec.filename);
        if !path.is_file() {
            continue;
        }
        if verify_file(&path, spec).unwrap_or(false) {
            spec.installed = true;
            spec.bundled = bundled && local != path;
            spec.corrupt = false;
            spec.progress = 1.0;
            spec.path = Some(path);
            return;
        }
        spec.corrupt = true;
    }
}

/// Shared map tracking active resumable model downloads and their SSE broadcasters.
pub type DownloadTracker =
    Arc<Mutex<HashMap<String, (f64, broadcast::Sender<ModelDownloadEvent>)>>>;

#[derive(Clone)]
pub struct ModelManager {
    models_dir: PathBuf,
    active_downloads: DownloadTracker,
    errors: Arc<Mutex<HashMap<String, String>>>,
}

impl ModelManager {
    pub fn new(models_dir: PathBuf) -> Self {
        Self {
            models_dir,
            active_downloads: Arc::new(Mutex::new(HashMap::new())),
            errors: Default::default(),
        }
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Lists all curated GGML models with installed/downloading status and RAM recommendation.
    pub fn list_models(&self, total_ram_gb: f64) -> Vec<WhisperModelSpec> {
        let before = self
            .active_downloads
            .lock()
            .ok()
            .map(|v| v.clone())
            .unwrap_or_default();
        let mut catalog = WhisperModelSpec::catalog(Some(&self.models_dir), total_ram_gb);
        if let Ok(active) = self.active_downloads.lock() {
            for spec in &mut catalog {
                if let Some((pct, _)) = active.get(&spec.id).or_else(|| before.get(&spec.id)) {
                    spec.downloading = true;
                    spec.progress = spec.progress.max(*pct);
                } else if !spec.installed {
                    spec.download_error = self.last_error(&spec.id);
                }
            }
        }
        catalog
    }

    /// Resolves the on-disk path of an installed GGML model by catalog ID (or direct `.bin` path).
    pub fn resolve_installed_model(&self, id_or_path: &str) -> Result<PathBuf> {
        let direct = Path::new(id_or_path);
        if direct.extension().is_some_and(|e| e == "bin") && direct.is_file() {
            return Ok(direct.to_path_buf());
        }
        let mut spec = find_model_spec(id_or_path)?;
        inspect_model(&mut spec, &self.models_dir);
        if let Some(path) = spec.path {
            return Ok(path);
        }
        let reason = if self.subscribe_download(&spec.id).is_some() {
            "is downloading. Wait for verification, then retry"
        } else if spec.corrupt {
            "failed size or SHA-256 verification. Choose Repair in Models & Settings, then retry"
        } else {
            "is not installed. Download it in Models & Settings, then retry"
        };
        Err(GlossubError::Whisper(format!(
            "Whisper model '{}' {reason}. CLI: glossub models download {}",
            spec.id, spec.id
        )))
    }

    pub fn last_error(&self, id: &str) -> Option<String> {
        self.errors.lock().ok()?.get(id).cloned()
    }

    /// Subscribes to SSE progress events for an in-flight download of `model_id`, if any.
    pub fn subscribe_download(
        &self,
        model_id: &str,
    ) -> Option<broadcast::Receiver<ModelDownloadEvent>> {
        self.active_downloads
            .lock()
            .ok()
            .and_then(|map| map.get(model_id).map(|(_, tx)| tx.subscribe()))
    }

    /// Starts (or attaches to) a background resumable HTTP Range download for `model_id`.
    pub fn start_download(
        &self,
        model_id: &str,
    ) -> Result<broadcast::Receiver<ModelDownloadEvent>> {
        let spec = find_model_spec(model_id)?;
        let mut active = self
            .active_downloads
            .lock()
            .map_err(|_| GlossubError::Internal("model download lock poisoned".to_string()))?;

        if let Some((_, tx)) = active.get(&spec.id) {
            return Ok(tx.subscribe());
        }

        let (tx, rx) = broadcast::channel(64);
        let errors = self.errors.clone();
        if let Ok(mut map) = errors.lock() {
            map.remove(&spec.id);
        }
        active.insert(spec.id.clone(), (0.0, tx.clone()));
        drop(active);

        let models_dir = self.models_dir.clone();
        let active_ref = Arc::clone(&self.active_downloads);
        let id = spec.id.clone();

        tokio::spawn(async move {
            let res =
                download_model(&id, &models_dir, Some(tx.clone()), Some(active_ref.clone())).await;
            if let Err(err) = res {
                let message =
                    format!("{err}. Check your connection and free disk space, then retry.");
                if let Ok(mut map) = errors.lock() {
                    map.insert(id.clone(), message.clone());
                }
                let _ = tx.send(ModelDownloadEvent::Error {
                    model_id: id.clone(),
                    error: message,
                });
            }
            if let Ok(mut guard) = active_ref.lock() {
                guard.remove(&id);
            }
        });

        Ok(rx)
    }

    /// Removes an installed model (and any leftover `.part` file) from disk.
    pub fn remove(&self, model_id: &str) -> Result<bool> {
        let active = self
            .active_downloads
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if active.contains_key(model_id) {
            return Err(GlossubError::BadRequest(
                "Wait for the download to finish before deleting this model.".into(),
            ));
        }
        if let Ok(mut map) = self.errors.lock() {
            map.remove(model_id);
        }
        remove_model(model_id, &self.models_dir)
    }
}

/// Looks up a GGML model specification by ID.
pub fn find_model_spec(id: &str) -> Result<WhisperModelSpec> {
    WhisperModelSpec::catalog(None, 8.0)
        .into_iter()
        .find(|m| m.id == id)
        .ok_or_else(|| {
            GlossubError::NotFound(format!(
                "unknown Whisper model '{id}'; run `glossub models list` to view valid model IDs"
            ))
        })
}

/// Downloads a GGML model from Hugging Face with HTTP `Range` resume into `.part` and atomic rename.
pub async fn download_model(
    id: &str,
    models_dir: &Path,
    progress_tx: Option<broadcast::Sender<ModelDownloadEvent>>,
    active_tracker: Option<DownloadTracker>,
) -> Result<PathBuf> {
    download_spec(
        find_model_spec(id)?,
        models_dir,
        progress_tx,
        active_tracker,
    )
    .await
}

async fn check_download(path: &Path, spec: &WhisperModelSpec) -> Result<bool> {
    let (path, spec) = (path.to_owned(), spec.clone());
    tokio::task::spawn_blocking(move || verify_file(&path, &spec))
        .await
        .map_err(|e| GlossubError::Internal(format!("Could not verify Whisper file: {e}")))?
}

fn lock_model(models_dir: &Path, spec: &WhisperModelSpec) -> Result<std::fs::File> {
    let lock = std::fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(models_dir.join(format!("{}.lock", spec.filename)))?;
    lock.try_lock().map_err(|_| {
        GlossubError::Whisper(
            "Another download owns this model. Wait for it to finish and retry.".into(),
        )
    })?;
    Ok(lock)
}

async fn download_spec(
    spec: WhisperModelSpec,
    models_dir: &Path,
    progress_tx: Option<broadcast::Sender<ModelDownloadEvent>>,
    active_tracker: Option<DownloadTracker>,
) -> Result<PathBuf> {
    tokio::fs::create_dir_all(models_dir).await?;
    let final_path = models_dir.join(&spec.filename);
    let part_path = models_dir.join(format!("{}.part", spec.filename));
    let _lock = lock_model(models_dir, &spec)?;
    let done = || {
        if let Some(tx) = &progress_tx {
            let _ = tx.send(ModelDownloadEvent::Done {
                model_id: spec.id.clone(),
                path: final_path.to_string_lossy().to_string(),
                size_bytes: spec.size_bytes,
            });
        }
        Ok(final_path.clone())
    };
    if final_path.is_file() && check_download(&final_path, &spec).await? {
        return done();
    }
    let mut existing_bytes = tokio::fs::metadata(&part_path)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    if existing_bytes >= spec.size_bytes {
        if check_download(&part_path, &spec).await? {
            tokio::fs::rename(&part_path, &final_path).await?;
            return done();
        }
        tokio::fs::remove_file(&part_path).await?;
        existing_bytes = 0;
    }

    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(60))
        .user_agent(concat!("glossub/", env!("CARGO_PKG_VERSION")))
        .build()?;

    let mut req = client.get(&spec.download_url);
    if existing_bytes > 0 {
        req = req.header(RANGE, format!("bytes={existing_bytes}-"));
    }

    let mut resp = req.send().await?;
    if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        // Stale or already-complete `.part` file; restart cleanly.
        // Retain the prefix until a full replacement response has been validated.
        resp = client.get(&spec.download_url).send().await?;
    }

    if !resp.status().is_success() {
        return Err(GlossubError::Whisper(format!(
            "Hugging Face download for '{}' returned HTTP {}",
            spec.id,
            resp.status()
        )));
    }

    let resumed = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    if resumed {
        let range = format!(
            "bytes {existing_bytes}-{}/{}",
            spec.size_bytes - 1,
            spec.size_bytes
        );
        if resp
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|h| h.to_str().ok())
            != Some(range.as_str())
        {
            return Err(GlossubError::Whisper(
                "Unexpected Content-Range. Partial file preserved for retry".into(),
            ));
        }
    } else if resp.status() == reqwest::StatusCode::OK {
        existing_bytes = 0;
    } else {
        return Err(GlossubError::Whisper(format!(
            "Unexpected HTTP status {}",
            resp.status()
        )));
    }
    if let Some(bytes) = resp.content_length()
        && bytes != spec.size_bytes - existing_bytes
    {
        return Err(GlossubError::Whisper(format!(
            "Incorrect response length for {}. Partial file preserved for retry",
            spec.id
        )));
    }
    let total_bytes = Some(spec.size_bytes);

    let mut file = if resumed {
        tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .await?
    } else {
        tokio::fs::File::create(&part_path).await?
    };

    let mut downloaded = existing_bytes;
    let started_at = Instant::now();
    let mut last_emit = Instant::now();
    let mut stream = resp.bytes_stream();

    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(chunk) => chunk,
            Err(e) => {
                file.flush().await?;
                return Err(GlossubError::Whisper(format!(
                    "Download interrupted at {downloaded} bytes. Retry to resume ({})",
                    e.without_url()
                )));
            }
        };
        if chunk.len() as u64 > spec.size_bytes - downloaded {
            return Err(GlossubError::Whisper(
                "Response exceeds expected model size. Retry to resume.".into(),
            ));
        }
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;

        let elapsed = started_at.elapsed().as_secs_f64().max(0.05);
        let session_bytes = downloaded.saturating_sub(existing_bytes);
        let speed_bps = (session_bytes as f64 / elapsed) as u64;
        let pct = total_bytes
            .filter(|&t| t > 0)
            .map(|t| (downloaded as f64 / t as f64).clamp(0.0, 1.0))
            .unwrap_or(0.0);

        if last_emit.elapsed().as_millis() >= 150 {
            last_emit = Instant::now();
            if let Some(tracker) = &active_tracker
                && let Ok(mut map) = tracker.lock()
                && let Some((entry_pct, _)) = map.get_mut(&spec.id)
            {
                *entry_pct = pct;
            }
            if let Some(tx) = &progress_tx {
                let _ = tx.send(ModelDownloadEvent::Progress {
                    model_id: spec.id.clone(),
                    downloaded_bytes: downloaded,
                    total_bytes,
                    pct,
                    speed_bps,
                });
            }
        }
    }

    file.flush().await?;
    drop(file);

    if downloaded != spec.size_bytes {
        return Err(GlossubError::Whisper(format!(
            "Incomplete download ({downloaded} of {} bytes). Retry to resume",
            spec.size_bytes
        )));
    }
    if let Some(tx) = &progress_tx {
        let _ = tx.send(ModelDownloadEvent::Progress {
            model_id: spec.id.clone(),
            downloaded_bytes: downloaded,
            total_bytes,
            pct: 1.0,
            speed_bps: 0,
        });
    }
    if !check_download(&part_path, &spec).await? {
        tokio::fs::remove_file(&part_path).await?;
        return Err(GlossubError::Whisper(format!(
            "SHA-256 mismatch for {}. Damaged download discarded. Retry to download again",
            spec.id
        )));
    }
    tokio::fs::rename(&part_path, &final_path).await?;
    done()
}

/// Removes an installed GGML model (and any partial download) from `models_dir`.
pub fn remove_model(id: &str, models_dir: &Path) -> Result<bool> {
    let spec = find_model_spec(id)?;
    if !models_dir.exists() {
        return Ok(false);
    }
    let _lock = lock_model(models_dir, &spec)?;
    let bin_path = models_dir.join(&spec.filename);
    let part_path = models_dir.join(format!("{}.part", spec.filename));
    let mut removed = false;
    if bin_path.is_file() {
        std::fs::remove_file(&bin_path)?;
        removed = true;
    }
    if part_path.is_file() {
        std::fs::remove_file(&part_path)?;
        removed = true;
    }
    Ok(removed)
}

/// Counts meaningful non-whitespace, non-punctuation characters for ASR speed validation.
fn count_spoken_chars(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

/// Drops or trims Whisper end-of-window collapsed hallucinations (e.g. 20 chars pinned to
/// `[32.000 -> 32.000]` or `< 0.25s` after audio ends) and implausibly fast burst segments.
/// Returns `Some((start, end))` if valid speech remains, or `None` if the segment should be dropped.
fn sanitize_segment_tail(
    seg_start: f64,
    seg_end: f64,
    text: &mut String,
    words: &mut Vec<WordTiming>,
    lang: &str,
    no_speech_prob: Option<f32>,
    avg_logprob: Option<f32>,
) -> Option<(f64, f64)> {
    let is_cjk = matches!(lang, "ja" | "zh" | "yue");
    let max_seg_cps = if is_cjk { 20.0 } else { 34.0 };
    let max_tail_cps = if is_cjk { 24.0 } else { 40.0 };

    // Drop high-confidence silence hallucinations.
    if no_speech_prob.is_some_and(|p| p >= 0.85) && avg_logprob.is_some_and(|lp| lp <= -1.0) {
        return None;
    }

    let mut start = seg_start;
    let mut end = seg_end.max(seg_start);

    // 1. Trim collapsed zero/tiny-duration hallucinated tail tokens pinned at the segment end.
    if words.len() >= 2 {
        let last_end = words.last().map(|w| w.end).unwrap_or(end);
        // Find longest suffix whose start times are all clustered within 80ms of `last_end`.
        let mut tail_idx = words.len();
        while tail_idx > 0 {
            let w = &words[tail_idx - 1];
            if last_end - w.start <= 0.08 && (w.end - w.start) <= 0.08 {
                tail_idx -= 1;
            } else {
                break;
            }
        }

        if tail_idx < words.len() {
            let tail_slice = &words[tail_idx..];
            let tail_chars: usize = tail_slice.iter().map(|w| count_spoken_chars(&w.text)).sum();
            let tail_dur = (last_end - tail_slice[0].start).max(0.0);
            let tail_cps = tail_chars as f64 / tail_dur.max(0.001);
            let collapsed_tail = (tail_chars >= 4 && tail_dur <= 0.12)
                || (tail_chars >= 6 && tail_cps > max_tail_cps);

            if collapsed_tail {
                words.truncate(tail_idx);
                // Drop a trailing low-confidence punctuation token pinned right at the cut point.
                while let Some(last) = words.last() {
                    if count_spoken_chars(&last.text) == 0
                        && (last.end - last.start) <= 0.02
                        && last.prob.is_some_and(|p| p < 0.55)
                    {
                        words.pop();
                    } else {
                        break;
                    }
                }
                if words.is_empty() {
                    return None;
                }
                let sep = if is_cjk { "" } else { " " };
                *text = words
                    .iter()
                    .map(|w| w.text.as_str())
                    .collect::<Vec<_>>()
                    .join(sep);
                start = words.first().map(|w| w.start).unwrap_or(start).min(end);
                end = words.last().map(|w| w.end).unwrap_or(end).max(start);
            }
        }
    }

    // 2. Reject whole segments with physically impossible speech rate or collapsed duration.
    let spoken_chars = count_spoken_chars(text);
    if spoken_chars == 0 {
        return None;
    }
    let dur = (end - start).max(0.0);
    if dur < 0.25 && spoken_chars > 3 {
        return None;
    }
    if spoken_chars >= 6 && (spoken_chars as f64 / dur.max(0.001)) > max_seg_cps {
        return None;
    }

    Some((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_spec() -> WhisperModelSpec {
        let mut spec = find_model_spec("tiny").unwrap();
        spec.size_bytes = 8;
        spec.sha256 = Some(hex::encode(Sha256::digest(b"abcdefgh")));
        spec
    }

    #[test]
    fn clean_install_uses_verified_bundle_with_empty_profile() {
        let dir = tempfile::tempdir().unwrap();
        let bundle = tempfile::tempdir().unwrap();
        let id = crate::config::AppConfig::default().whisper.default_model;
        assert_eq!(id, "large-v3-turbo-q5_0");
        let mut spec = find_model_spec(&id).unwrap();
        assert_eq!(spec.size_bytes, 574041195);
        assert!(
            WhisperModelSpec::catalog(None, 32.0)
                .iter()
                .all(|m| m.sha256.as_deref().is_some_and(|s| s.len() == 64))
        );
        spec.size_bytes = 8;
        spec.sha256 = small_spec().sha256;
        std::fs::write(bundle.path().join(&spec.filename), b"abcdefgh").unwrap();
        inspect_locations(&mut spec, dir.path(), Some(bundle.path()));
        assert!(spec.installed && spec.bundled && !spec.corrupt);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn missing_truncated_and_wrong_digest_are_not_installed() {
        let dir = tempfile::tempdir().unwrap();
        for bytes in [None, Some(&b"abc"[..]), Some(&b"wrongsha"[..])] {
            let mut spec = small_spec();
            if let Some(bytes) = bytes {
                std::fs::write(dir.path().join(&spec.filename), bytes).unwrap();
            }
            inspect_locations(&mut spec, dir.path(), None);
            assert_eq!(spec.corrupt, bytes.is_some());
            assert!(!spec.installed && spec.path.is_none());
        }
    }

    #[tokio::test]
    async fn interrupted_download_resumes_only_a_matching_range_and_verifies_before_install() {
        use axum::{
            Router,
            body::{Body, Bytes},
            http::{HeaderMap, Response},
            routing::get,
        };
        let app = Router::new()
            .route(
                "/",
                get(|headers: HeaderMap| async move {
                    if let Some(range) = headers.get("range") {
                        assert_eq!(range, "bytes=4-");
                        return Response::builder()
                            .status(206)
                            .header("Content-Range", "bytes 4-7/8")
                            .body(Body::from("efgh"))
                            .unwrap();
                    }
                    Response::new(Body::from_stream(futures_util::stream::once(async {
                        Ok::<_, std::convert::Infallible>(Bytes::from_static(b"abcd"))
                    })))
                }),
            )
            .route(
                "/bad",
                get(|| async {
                    Response::builder()
                        .status(206)
                        .header("Content-Range", "bytes 0-3/8")
                        .body(Body::from("abcd"))
                        .unwrap()
                }),
            )
            .route("/corrupt", get(|| async { "wrongsha" }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        let mut spec = small_spec();
        let installed = dir.join(&spec.filename);
        let part = dir.join(format!("{}.part", spec.filename));
        for path in ["/corrupt", "/", "/bad"] {
            spec.download_url = format!("{url}{path}");
            let err = download_spec(spec.clone(), dir, None, None)
                .await
                .unwrap_err()
                .to_string();
            assert!(!installed.exists());
            if path == "/corrupt" {
                assert!(err.contains("SHA-256") && !part.exists(), "{err}");
            } else {
                assert_eq!(std::fs::read(&part).unwrap(), b"abcd");
            }
        }
        spec.download_url = url;
        download_spec(spec, dir, None, None).await.unwrap();
        assert_eq!(std::fs::read(installed).unwrap(), b"abcdefgh");
        assert!(!part.exists());
        server.abort();
    }

    fn synth_tone(secs: f32, amp: f32, freq_hz: f32) -> Vec<f32> {
        let n = (secs * WHISPER_SAMPLE_RATE as f32) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / WHISPER_SAMPLE_RATE as f32;
                amp * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
            })
            .collect()
    }

    #[test]
    fn vad_detects_two_speech_bursts_and_skips_silence() {
        let mut audio = vec![0.0f32; WHISPER_SAMPLE_RATE * 2]; // 2s silence
        audio.extend(synth_tone(2.0, 0.25, 440.0)); // 2s speech #1
        audio.extend(vec![0.0f32; WHISPER_SAMPLE_RATE * 2]); // 2s silence (> 600ms)
        audio.extend(synth_tone(2.0, 0.22, 320.0)); // 2s speech #2
        audio.extend(vec![0.0f32; WHISPER_SAMPLE_RATE]); // 1s silence

        let regions = detect_speech_regions(&audio);
        assert_eq!(
            regions.len(),
            2,
            "expected 2 speech regions, got {regions:?}"
        );
        assert!(regions[0].0 < WHISPER_SAMPLE_RATE * 2 + 1600);
        assert!(regions[1].0 > WHISPER_SAMPLE_RATE * 5);
    }

    #[test]
    fn vad_splits_windows_longer_than_28s() {
        // 35s continuous speech with a quiet dip around 22s
        let mut audio = synth_tone(22.0, 0.2, 400.0);
        audio.extend(synth_tone(0.3, 0.02, 400.0)); // low-energy dip inside [18s, 28s]
        audio.extend(synth_tone(13.0, 0.2, 400.0));

        let regions = detect_speech_regions(&audio);
        assert!(
            regions.len() >= 2,
            "expected >28s speech to split, got {regions:?}"
        );
        for (s, e) in &regions {
            assert!(
                e - s <= 28 * WHISPER_SAMPLE_RATE,
                "window exceeded 28s cap: {}",
                (e - s) as f64 / WHISPER_SAMPLE_RATE as f64
            );
        }
    }

    #[test]
    fn vad_returns_empty_on_pure_silence() {
        let silence = vec![0.0f32; WHISPER_SAMPLE_RATE * 5];
        assert!(detect_speech_regions(&silence).is_empty());
    }

    #[test]
    fn assemble_words_preserves_multibyte_cjk_and_merges_latin_subwords() {
        // Split UTF-8 bytes of "東" (E6 9D B1) across two BPE tokens
        let cjk_tokens = vec![
            RawTokenPiece {
                bytes: vec![0xE6, 0x9D],
                start: 0.1,
                end: 0.2,
                prob: 0.9,
            },
            RawTokenPiece {
                bytes: vec![0xB1],
                start: 0.2,
                end: 0.3,
                prob: 0.8,
            },
        ];
        let ja_words = assemble_words(&cjk_tokens, "ja");
        assert_eq!(ja_words.len(), 1);
        assert_eq!(ja_words[0].text, "東");

        // Latin subwords: " Hel", "lo", " world" -> ["Hello", "world"]
        let en_tokens = vec![
            RawTokenPiece {
                bytes: b" Hel".to_vec(),
                start: 0.0,
                end: 0.2,
                prob: 0.9,
            },
            RawTokenPiece {
                bytes: b"lo".to_vec(),
                start: 0.2,
                end: 0.4,
                prob: 0.8,
            },
            RawTokenPiece {
                bytes: b" world".to_vec(),
                start: 0.5,
                end: 0.9,
                prob: 0.95,
            },
        ];
        let en_words = assemble_words(&en_tokens, "en");
        assert_eq!(en_words.len(), 2);
        assert_eq!(en_words[0].text, "Hello");
        assert_eq!(en_words[1].text, "world");
    }

    #[test]
    fn model_manager_catalog_and_remove() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mgr = ModelManager::new(tmp.path().to_path_buf());
        let list = mgr.list_models(8.0);
        assert!(
            list.iter()
                .any(|m| m.id == "large-v3-turbo-q5_0" && m.recommended)
        );
        assert!(mgr.resolve_installed_model("tiny").is_err());

        // Simulate installed tiny model
        let tiny_path = tmp.path().join("ggml-tiny.bin");
        std::fs::write(&tiny_path, b"ggml-stub").expect("write");
        assert!(mgr.resolve_installed_model("tiny").is_err());

        let list2 = mgr.list_models(8.0);
        assert!(
            list2
                .iter()
                .any(|m| m.id == "tiny" && m.corrupt && !m.installed)
        );

        assert!(mgr.remove("tiny").expect("remove"));
        assert!(!tiny_path.exists());
    }

    #[test]
    fn parse_whisper_cli_json_handles_segments_and_tokens() {
        let sample = r#"{
            "result": { "language": "ja" },
            "transcription": [
                {
                    "offsets": { "from": 500, "to": 2500 },
                    "text": " こんにちは",
                    "tokens": [
                        { "text": "[_BEG_]", "offsets": { "from": 500, "to": 500 }, "p": 0.99 },
                        { "text": "こんにちは", "offsets": { "from": 500, "to": 2400 }, "p": 0.92 }
                    ]
                }
            ]
        }"#;
        let t = parse_whisper_cli_json(sample, 10.0).expect("parse cli json");
        assert_eq!(t.language, "ja");
        assert_eq!(t.segments.len(), 1);
        assert_eq!(t.segments[0].words.len(), 1);
        assert_eq!(t.segments[0].words[0].text, "こんにちは");
    }

    #[tokio::test]
    async fn vad_runs_cleanly_on_test_clip_audio() {
        let _tmp_guard;
        let clip: PathBuf = if let Some(env_path) = std::env::var_os("GLOSSUB_TEST_CLIP_MP4") {
            let p = PathBuf::from(env_path);
            if !p.is_file() {
                return;
            }
            _tmp_guard = None;
            p
        } else {
            if find_binary("ffmpeg").is_none() {
                return;
            }
            let tmp = tempfile::tempdir().expect("tempdir");
            let wav = tmp.path().join("speech.wav");
            let mut synth = vec![0.0f32; WHISPER_SAMPLE_RATE / 2];
            synth.extend(synth_tone(1.5, 0.25, 360.0));
            synth.extend(vec![0.0f32; WHISPER_SAMPLE_RATE]);
            write_pcm16_wav(&wav, &synth).expect("write wav");
            _tmp_guard = Some(tmp);
            wav
        };

        let pcm = crate::media::extract_pcm_16k_mono(&clip)
            .await
            .expect("extract pcm");
        let regions = detect_speech_regions(&pcm);
        assert!(!regions.is_empty(), "expected clip to contain speech");
        for (s, e) in &regions {
            assert!(e > s);
            assert!(e - s <= 28 * WHISPER_SAMPLE_RATE);
        }
    }

    #[test]
    fn sanitize_segment_tail_drops_collapsed_end_of_clip_hallucination() {
        // Exact repro from japanese-sample-32s.mp4: 20 chars pinned to 31.95->32.007 (57 ms)
        let mut text = "2つの種類を作ることができるようになります".to_string();
        let mut words: Vec<WordTiming> = [
            "2",
            "つ",
            "の",
            "種",
            "類",
            "を",
            "作",
            "る",
            "こと",
            "が",
            "でき",
            "る",
            "よう",
            "にな",
            "ります",
        ]
        .iter()
        .map(|t| WordTiming {
            text: (*t).to_string(),
            start: 32.0,
            end: 32.0,
            prob: Some(0.42),
            speaker: None,
        })
        .collect();
        assert!(
            sanitize_segment_tail(
                31.95,
                32.007,
                &mut text,
                &mut words,
                "ja",
                Some(0.1),
                Some(-0.6)
            )
            .is_none(),
            "collapsed 57ms 20-char hallucination segment must be dropped"
        );

        // Merged case: valid spoken words followed by collapsed [32.000 -> 32.000] tail
        let mut merged_text = "ブロックで、2つの種類を作ることができます".to_string();
        let mut merged_words = vec![
            WordTiming {
                text: "ブ".into(),
                start: 30.33,
                end: 30.63,
                prob: Some(0.99),
                speaker: None,
            },
            WordTiming {
                text: "ロ".into(),
                start: 30.67,
                end: 31.00,
                prob: Some(0.99),
                speaker: None,
            },
            WordTiming {
                text: "ック".into(),
                start: 31.00,
                end: 31.66,
                prob: Some(0.99),
                speaker: None,
            },
            WordTiming {
                text: "で".into(),
                start: 31.66,
                end: 32.00,
                prob: Some(0.99),
                speaker: None,
            },
            WordTiming {
                text: "、".into(),
                start: 32.00,
                end: 32.00,
                prob: Some(0.41),
                speaker: None,
            },
            WordTiming {
                text: "2".into(),
                start: 32.00,
                end: 32.00,
                prob: Some(0.48),
                speaker: None,
            },
            WordTiming {
                text: "つ".into(),
                start: 32.00,
                end: 32.00,
                prob: Some(0.99),
                speaker: None,
            },
            WordTiming {
                text: "の".into(),
                start: 32.00,
                end: 32.00,
                prob: Some(0.99),
                speaker: None,
            },
            WordTiming {
                text: "種".into(),
                start: 32.00,
                end: 32.00,
                prob: Some(0.30),
                speaker: None,
            },
            WordTiming {
                text: "類".into(),
                start: 32.00,
                end: 32.00,
                prob: Some(0.66),
                speaker: None,
            },
            WordTiming {
                text: "を".into(),
                start: 32.00,
                end: 32.00,
                prob: Some(0.38),
                speaker: None,
            },
            WordTiming {
                text: "作".into(),
                start: 32.00,
                end: 32.00,
                prob: Some(0.13),
                speaker: None,
            },
        ];
        let res = sanitize_segment_tail(
            30.33,
            32.007,
            &mut merged_text,
            &mut merged_words,
            "ja",
            Some(0.05),
            Some(-0.3),
        );
        assert!(res.is_some());
        assert_eq!(merged_text, "ブロックで");
        assert_eq!(merged_words.len(), 4);
    }

    #[test]
    fn sanitize_segment_tail_keeps_normal_speech() {
        let mut text = "それは目の不自由な方の歩行をサポートする".to_string();
        let mut words = vec![
            WordTiming {
                text: "それは".into(),
                start: 25.84,
                end: 26.28,
                prob: Some(0.98),
                speaker: None,
            },
            WordTiming {
                text: "目の不自由な方の歩行をサポートする".into(),
                start: 26.28,
                end: 29.68,
                prob: Some(0.99),
                speaker: None,
            },
        ];
        let span = sanitize_segment_tail(
            25.84,
            29.68,
            &mut text,
            &mut words,
            "ja",
            Some(0.01),
            Some(-0.1),
        );
        assert!(span.is_some());
        assert_eq!(text, "それは目の不自由な方の歩行をサポートする");
    }
}
