//! Local media probing (`ffprobe`), 16 kHz mono PCM extraction (`ffmpeg`),
//! subtitle parsing/import (SRT/VTT/ASS), ASS burn-in, fast fingerprinting, and safe local file browsing.

use crate::{
    error::{GlossubError, Result},
    models::{
        BrowseDir, BrowseFile, BrowseResponse, Cue, SubtitleSidecar, SubtitleTrackInfo, TrackInfo,
    },
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tokio::process::Command;

const VIDEO_EXTS: &[&str] = &["mp4", "mkv", "webm", "mov", "avi", "m4v", "ts", "flv"];
const AUDIO_EXTS: &[&str] = &["wav", "mp3", "m4a", "flac", "ogg", "opus", "aac", "wma"];
const SUBTITLE_EXTS: &[&str] = &["srt", "vtt", "ass", "ssa"];

const BITMAP_SUB_CODECS: &[&str] = &[
    "hdmv_pgs_subtitle",
    "dvd_subtitle",
    "dvb_subtitle",
    "xsub",
    "pgssub",
    "vobsub",
    "dvb_teletext",
    "hdmv_text_subtitle",
];

const TEXT_SUB_CODECS: &[&str] = &[
    "subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text", "utf8", "ttml", "sami",
];

/// Structured metadata returned by `probe_media`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaProbe {
    pub path: PathBuf,
    pub duration_sec: f64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub media_kind: String,
    pub audio_tracks: Vec<TrackInfo>,
    pub subtitle_tracks: Vec<SubtitleTrackInfo>,
}

impl MediaProbe {
    /// The job uses an audio-only ordinal. Subtitle tracks keep their global stream indices.
    pub fn require_audio(&self, ordinal: usize) -> Result<&TrackInfo> {
        let count = self.audio_tracks.len();
        if count == 0 {
            return Err(GlossubError::BadRequest(
                "No audio tracks found. Choose a file with speech or import subtitles instead."
                    .into(),
            ));
        }
        self.audio_tracks.get(ordinal).ok_or_else(|| GlossubError::BadRequest(format!(
            "Audio track {} is unavailable ({count} audio track(s) found). Start a new job and select an available audio track.",
            ordinal.saturating_add(1)
        )))
    }
}

pub(crate) fn binary_in_dir(dir: &Path, name: &str) -> Option<PathBuf> {
    let candidate = dir.join(name);
    // npm also installs an extensionless POSIX shell script on Windows.
    #[cfg(windows)]
    if candidate.extension().is_none() {
        return ["exe", "cmd", "bat"]
            .into_iter()
            .map(|ext| candidate.with_extension(ext))
            .find(|path| is_executable_file(path));
    }
    is_executable_file(&candidate).then_some(candidate)
}

pub(crate) fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

/// Locates an executable in PATH or standard local install locations.
pub fn find_binary(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path)
        .filter(|dir| !dir.as_os_str().is_empty())
        .chain(dirs::home_dir().map(|home| home.join(".local/bin")))
        .chain(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"].map(PathBuf::from))
        .find_map(|dir| binary_in_dir(&dir, name))
}

/// Classifies a local file path into `video`, `audio`, `subtitle`, or `other`.
pub fn classify_media_kind(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some(e) if VIDEO_EXTS.contains(&e) => "video",
        Some(e) if AUDIO_EXTS.contains(&e) => "audio",
        Some(e) if SUBTITLE_EXTS.contains(&e) => "subtitle",
        _ => "other",
    }
}

/// Probes duration, resolution, audio tracks, and embedded subtitle tracks via `ffprobe`.
pub async fn probe_media(path: &Path) -> Result<MediaProbe> {
    if !path.is_file() {
        return Err(GlossubError::NotFound(format!(
            "media file does not exist: {}",
            path.display()
        )));
    }
    let ffprobe = find_binary("ffprobe").ok_or_else(|| GlossubError::Ffmpeg {
        message: "ffprobe not found in PATH or ~/.local/bin; please install FFmpeg".to_string(),
        stderr: None,
    })?;

    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(GlossubError::Ffmpeg {
            message: format!("ffprobe failed for {}", path.display()),
            stderr: if stderr.is_empty() {
                None
            } else {
                Some(stderr)
            },
        });
    }

    #[derive(Deserialize)]
    struct FfprobeOut {
        format: Option<FfprobeFormat>,
        #[serde(default)]
        streams: Vec<FfprobeStream>,
    }
    #[derive(Deserialize)]
    struct FfprobeFormat {
        duration: Option<String>,
    }
    #[derive(Deserialize)]
    struct FfprobeStream {
        index: Option<usize>,
        codec_type: Option<String>,
        codec_name: Option<String>,
        width: Option<u32>,
        height: Option<u32>,
        channels: Option<u32>,
        duration: Option<String>,
        #[serde(default)]
        tags: std::collections::HashMap<String, String>,
        #[serde(default)]
        disposition: std::collections::HashMap<String, u32>,
    }

    let parsed: FfprobeOut =
        serde_json::from_slice(&output.stdout).map_err(|e| GlossubError::Ffmpeg {
            message: format!("failed to parse ffprobe JSON: {e}"),
            stderr: None,
        })?;

    let mut duration_sec = parsed
        .format
        .as_ref()
        .and_then(|f| f.duration.as_deref())
        .and_then(|d| d.parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(0.0);

    let mut width = None;
    let mut height = None;
    let mut audio_tracks = Vec::new();
    let mut subtitle_tracks = Vec::new();
    let mut has_video = false;
    let mut has_audio = false;

    for stream in parsed.streams {
        if duration_sec <= 0.0
            && let Some(d) = stream
                .duration
                .as_deref()
                .and_then(|s| s.parse::<f64>().ok())
            && d.is_finite()
            && d > duration_sec
        {
            duration_sec = d;
        }
        let codec_type = stream.codec_type.as_deref().unwrap_or("");
        let codec = stream.codec_name.unwrap_or_else(|| "unknown".to_string());
        let language = stream
            .tags
            .get("language")
            .or_else(|| stream.tags.get("LANGUAGE"))
            .cloned()
            .filter(|s| !s.is_empty() && s != "und");
        let title = stream
            .tags
            .get("title")
            .or_else(|| stream.tags.get("TITLE"))
            .cloned()
            .filter(|s| !s.is_empty());

        match codec_type {
            "video" => {
                // Skip attached cover art PNG/MJPEG on audio files
                if codec != "mjpeg" && codec != "png" {
                    has_video = true;
                    if width.is_none() {
                        width = stream.width;
                        height = stream.height;
                    }
                }
            }
            "audio" => {
                has_audio = true;
                audio_tracks.push(TrackInfo {
                    index: stream.index.unwrap_or(audio_tracks.len()),
                    is_default: stream.disposition.get("default") == Some(&1),
                    codec,
                    channels: stream.channels.unwrap_or(2),
                    language,
                    title,
                });
            }
            "subtitle" => {
                let lower = codec.to_ascii_lowercase();
                let is_bitmap = BITMAP_SUB_CODECS.iter().any(|c| *c == lower);
                let is_text = !is_bitmap && TEXT_SUB_CODECS.iter().any(|c| *c == lower);
                subtitle_tracks.push(SubtitleTrackInfo {
                    index: stream.index.unwrap_or(subtitle_tracks.len()),
                    codec,
                    language,
                    title,
                    selectable: is_text,
                    image: is_bitmap,
                });
            }
            _ => {}
        }
    }

    let media_kind = if has_video {
        "video"
    } else if has_audio {
        "audio"
    } else {
        classify_media_kind(path)
    }
    .to_string();

    Ok(MediaProbe {
        path: path.to_path_buf(),
        duration_sec,
        width,
        height,
        media_kind,
        audio_tracks,
        subtitle_tracks,
    })
}

/// Decodes any FFmpeg-supported video/audio file directly to 16 kHz mono `f32` PCM in memory (zero temp WAV).
pub async fn extract_pcm_16k_mono(path: &Path) -> Result<Vec<f32>> {
    extract_pcm_16k_mono_track(path, 0).await
}

/// Decodes a specific audio track (0-based among audio streams) to 16 kHz mono `f32` PCM in memory.
pub async fn extract_pcm_16k_mono_track(path: &Path, audio_track: usize) -> Result<Vec<f32>> {
    if !path.is_file() {
        return Err(GlossubError::NotFound(format!(
            "media file does not exist: {}",
            path.display()
        )));
    }
    let ffmpeg = find_binary("ffmpeg").ok_or_else(|| GlossubError::Ffmpeg {
        message: "ffmpeg not found in PATH or ~/.local/bin; please install FFmpeg".to_string(),
        stderr: None,
    })?;

    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path);
    // An explicit selection of track zero must also override FFmpeg's default disposition.
    cmd.args(["-map", &format!("0:a:{audio_track}")]);
    cmd.args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]);

    let output = cmd.output().await?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(GlossubError::Ffmpeg {
            message: format!(
                "Could not decode audio track {} in {}",
                audio_track.saturating_add(1),
                path.display()
            ),
            stderr: if stderr.is_empty() {
                None
            } else {
                Some(stderr)
            },
        });
    }

    if output.stdout.len() < 4 {
        return Err(GlossubError::Ffmpeg {
            message: format!("no audio samples decoded from {}", path.display()),
            stderr: None,
        });
    }

    let (chunks, _) = output.stdout.as_chunks::<4>();
    let samples: Vec<f32> = chunks
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect();
    Ok(samples)
}

/// Extracts an embedded text subtitle track (`stream_index` from `ffprobe`) into `Cue`s in memory.
/// Rejects bitmap subtitle tracks (PGS/DVD/DVB/xsub) with an actionable error.
pub async fn extract_embedded_subtitle(media_path: &Path, stream_index: usize) -> Result<Vec<Cue>> {
    let probe = probe_media(media_path).await?;
    if let Some(track) = probe
        .subtitle_tracks
        .iter()
        .find(|t| t.index == stream_index)
    {
        if track.image || !track.selectable {
            return Err(GlossubError::BadRequest(format!(
                "subtitle stream #{stream_index} uses image/bitmap codec '{}' which cannot be extracted as text; use Whisper audio transcription instead",
                track.codec
            )));
        }
    } else if !probe.subtitle_tracks.is_empty() {
        return Err(GlossubError::NotFound(format!(
            "subtitle stream #{stream_index} not found in {}",
            media_path.display()
        )));
    }

    let ffmpeg = find_binary("ffmpeg").ok_or_else(|| GlossubError::Ffmpeg {
        message: "ffmpeg not found in PATH or ~/.local/bin".to_string(),
        stderr: None,
    })?;

    let output = Command::new(ffmpeg)
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(media_path)
        .args(["-map", &format!("0:{stream_index}"), "-f", "srt", "pipe:1"])
        .output()
        .await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(GlossubError::Ffmpeg {
            message: format!(
                "failed to extract subtitle stream #{stream_index} from {}",
                media_path.display()
            ),
            stderr: if stderr.is_empty() {
                None
            } else {
                Some(stderr)
            },
        });
    }

    let srt = String::from_utf8_lossy(&output.stdout);
    parse_subtitle_str(&srt, "srt")
}

// ---------------------------------------------------------------------------
// Subtitle Parsing (SRT, WebVTT, ASS/SSA) — Imported Cues Keep `words: []`
// ---------------------------------------------------------------------------

/// Parses a local `.srt`, `.vtt`, `.ass`, or `.ssa` file into `Vec<Cue>` (never invents word timings).
pub fn parse_subtitle_file(path: &Path) -> Result<Vec<Cue>> {
    if !path.is_file() {
        return Err(GlossubError::NotFound(format!(
            "subtitle file does not exist: {}",
            path.display()
        )));
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("srt");
    let raw = std::fs::read_to_string(path)?;
    parse_subtitle_str(&raw, ext)
}

/// Parses subtitle text in `srt`, `vtt`, `ass`, or `ssa` format into normalized `Cue`s.
pub fn parse_subtitle_str(content: &str, ext: &str) -> Result<Vec<Cue>> {
    let clean = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    let normalized = clean.replace("\r\n", "\n").replace('\r', "\n");
    let ext_lower = ext.trim().trim_start_matches('.').to_ascii_lowercase();

    let mut cues = match ext_lower.as_str() {
        "srt" => parse_srt(&normalized)?,
        "vtt" | "webvtt" => parse_vtt(&normalized)?,
        "ass" | "ssa" => parse_ass(&normalized)?,
        other => {
            return Err(GlossubError::SubtitleParse(format!(
                "unsupported subtitle format '.{other}'; expected .srt, .vtt, .ass, or .ssa"
            )));
        }
    };

    cues.retain(|c| c.end > c.start && !c.text.trim().is_empty());
    cues.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then_with(|| a.end.total_cmp(&b.end))
    });
    for (idx, cue) in cues.iter_mut().enumerate() {
        cue.id = idx;
    }
    Ok(cues)
}

fn make_imported_cue(id: usize, start: f64, end: f64, text: String) -> Cue {
    Cue {
        id,
        start,
        end,
        text,
        translation: String::new(),
        reading: None,
        reading_spans: Vec::new(),
        words: Vec::new(), // Imported cues MUST NEVER invent fake word timestamps
        lexical_tokens: Vec::new(),
        groups: Vec::new(),
        alignment_coverage: None,
        note: None,
        speaker: None,
        sentence_id: Some(id),
        flags: Vec::new(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ScriptKind {
    Cjk,
    Hangul,
    Cyrillic,
    Latin,
    Other,
}

#[derive(Debug, Clone)]
struct RawSubLine {
    text: String,
    italic: bool,
    script: ScriptKind,
}

#[derive(Debug, Clone)]
struct RawSubBlock {
    start: f64,
    end: f64,
    lines: Vec<RawSubLine>,
}

fn detect_line_script(text: &str) -> ScriptKind {
    let mut cjk = 0usize;
    let mut hangul = 0usize;
    let mut cyrillic = 0usize;
    let mut latin = 0usize;
    for ch in text.chars() {
        let cp = ch as u32;
        if (0x3040..=0x30FF).contains(&cp)
            || (0x4E00..=0x9FFF).contains(&cp)
            || (0x3400..=0x4DBF).contains(&cp)
            || (0xF900..=0xFAFF).contains(&cp)
        {
            cjk += 1;
        } else if (0xAC00..=0xD7A3).contains(&cp)
            || (0x1100..=0x11FF).contains(&cp)
            || (0x3130..=0x318F).contains(&cp)
        {
            hangul += 1;
        } else if (0x0400..=0x04FF).contains(&cp) {
            cyrillic += 1;
        } else if ch.is_ascii_alphabetic()
            || (0x00C0..=0x024F).contains(&cp)
            || (0x1E00..=0x1EFF).contains(&cp)
        {
            latin += 1;
        }
    }
    // Weight CJK/Hangul higher per char because one kanji/hangul syllable equals ~3 Latin chars.
    let cjk_w = cjk * 3;
    let hangul_w = hangul * 3;
    let max = cjk_w.max(hangul_w).max(cyrillic).max(latin);
    if max == 0 {
        ScriptKind::Other
    } else if cjk_w == max {
        ScriptKind::Cjk
    } else if hangul_w == max {
        ScriptKind::Hangul
    } else if cyrillic == max {
        ScriptKind::Cyrillic
    } else {
        ScriptKind::Latin
    }
}

fn lang_expected_script(lang: &str) -> Option<ScriptKind> {
    match lang.trim().to_ascii_lowercase().as_str() {
        "ja" | "zh" | "yue" => Some(ScriptKind::Cjk),
        "ko" => Some(ScriptKind::Hangul),
        "ru" | "uk" | "bg" => Some(ScriptKind::Cyrillic),
        "en" | "es" | "fr" | "de" | "pt" | "it" => Some(ScriptKind::Latin),
        _ => None,
    }
}

fn is_wrapped_italic(raw_line: &str) -> bool {
    let t = raw_line.trim();
    let lower = t.to_ascii_lowercase();
    (lower.starts_with("<i>") && lower.ends_with("</i>"))
        || (lower.starts_with("{\\i1}") && !lower.starts_with("{\\i0}"))
}

fn parse_raw_sub_lines(lines: &[&str]) -> Vec<RawSubLine> {
    lines
        .iter()
        .filter_map(|raw| {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            let italic = is_wrapped_italic(trimmed);
            let cleaned = strip_html_and_ass_tags(trimmed);
            if cleaned.is_empty() {
                return None;
            }
            let script = detect_line_script(&cleaned);
            Some(RawSubLine {
                text: cleaned,
                italic,
                script,
            })
        })
        .collect()
}

/// Filters bilingual SRT/VTT blocks so only source-language line(s) are kept as `Cue::text`.
fn blocks_to_cues(blocks: Vec<RawSubBlock>) -> Vec<Cue> {
    let multi_line_blocks: Vec<&RawSubBlock> =
        blocks.iter().filter(|b| b.lines.len() >= 2).collect();
    let mut cross_script_count = 0usize;
    let mut italic_top_plain_bottom_count = 0usize;
    let mut top_script_votes: std::collections::HashMap<ScriptKind, usize> =
        std::collections::HashMap::new();

    for b in &multi_line_blocks {
        let first = &b.lines[0];
        let last = b.lines.last().unwrap();
        if first.script != ScriptKind::Other
            && last.script != ScriptKind::Other
            && first.script != last.script
        {
            cross_script_count += 1;
            *top_script_votes.entry(first.script).or_insert(0) += 1;
        }
        if first.italic && !last.italic {
            italic_top_plain_bottom_count += 1;
        }
    }

    let dominant_source_script =
        if !multi_line_blocks.is_empty() && cross_script_count * 2 >= multi_line_blocks.len() {
            top_script_votes
                .into_iter()
                .max_by_key(|(_, n)| *n)
                .map(|(s, _)| s)
        } else {
            None
        };

    let is_italic_bilingual = dominant_source_script.is_none()
        && !multi_line_blocks.is_empty()
        && italic_top_plain_bottom_count * 10 >= multi_line_blocks.len() * 7;

    let mut cues = Vec::with_capacity(blocks.len());
    for b in blocks {
        let selected: Vec<&str> = if b.lines.len() >= 2 {
            if let Some(src_script) = dominant_source_script {
                let matching: Vec<&str> = b
                    .lines
                    .iter()
                    .filter(|l| l.script == src_script)
                    .map(|l| l.text.as_str())
                    .collect();
                if !matching.is_empty() {
                    matching
                } else {
                    b.lines.iter().map(|l| l.text.as_str()).collect()
                }
            } else if is_italic_bilingual {
                let italic_lines: Vec<&str> = b
                    .lines
                    .iter()
                    .filter(|l| l.italic)
                    .map(|l| l.text.as_str())
                    .collect();
                if !italic_lines.is_empty() && italic_lines.len() < b.lines.len() {
                    italic_lines
                } else {
                    b.lines.iter().map(|l| l.text.as_str()).collect()
                }
            } else {
                // Single-cue fallback: if line 0 is italic and differs in script from line 1, keep line 0.
                let first = &b.lines[0];
                let last = b.lines.last().unwrap();
                if first.italic
                    && !last.italic
                    && first.script != ScriptKind::Other
                    && last.script != ScriptKind::Other
                    && first.script != last.script
                {
                    b.lines
                        .iter()
                        .filter(|l| l.script == first.script)
                        .map(|l| l.text.as_str())
                        .collect()
                } else {
                    b.lines.iter().map(|l| l.text.as_str()).collect()
                }
            }
        } else {
            b.lines.iter().map(|l| l.text.as_str()).collect()
        };

        let text = selected.join("\n");
        if !text.is_empty() {
            cues.push(make_imported_cue(cues.len(), b.start, b.end, text));
        }
    }
    cues
}

/// Optional language-aware helper that strips non-source-script lines from multi-line imported cues.
pub fn filter_cues_by_source_lang(cues: &mut [Cue], source_lang: Option<&str>) {
    let Some(expected) = source_lang.and_then(lang_expected_script) else {
        return;
    };
    for cue in cues.iter_mut() {
        if !cue.text.contains('\n') {
            continue;
        }
        let lines: Vec<&str> = cue
            .text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let has_expected = lines.iter().any(|l| detect_line_script(l) == expected);
        let has_other = lines.iter().any(|l| {
            let s = detect_line_script(l);
            s != ScriptKind::Other && s != expected
        });
        if has_expected && has_other {
            cue.text = lines
                .into_iter()
                .filter(|l| detect_line_script(l) == expected)
                .collect::<Vec<_>>()
                .join("\n");
        }
    }
}

fn parse_srt(content: &str) -> Result<Vec<Cue>> {
    let mut blocks = Vec::new();
    for block in content.split("\n\n") {
        let lines: Vec<&str> = block.lines().map(str::trim_end).collect();
        let Some(ts_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((start, end)) = parse_arrow_times(lines[ts_idx]) else {
            continue;
        };
        let parsed_lines = parse_raw_sub_lines(&lines[ts_idx + 1..]);
        if !parsed_lines.is_empty() {
            blocks.push(RawSubBlock {
                start,
                end,
                lines: parsed_lines,
            });
        }
    }
    Ok(blocks_to_cues(blocks))
}

fn parse_vtt(content: &str) -> Result<Vec<Cue>> {
    let mut blocks = Vec::new();
    for block in content.split("\n\n") {
        let trimmed = block.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("WEBVTT")
            || trimmed.starts_with("NOTE")
            || trimmed.starts_with("STYLE")
            || trimmed.starts_with("REGION")
        {
            continue;
        }
        let lines: Vec<&str> = block.lines().map(str::trim_end).collect();
        let Some(ts_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((start, end)) = parse_arrow_times(lines[ts_idx]) else {
            continue;
        };
        let parsed_lines = parse_raw_sub_lines(&lines[ts_idx + 1..]);
        if !parsed_lines.is_empty() {
            blocks.push(RawSubBlock {
                start,
                end,
                lines: parsed_lines,
            });
        }
    }
    Ok(blocks_to_cues(blocks))
}

fn parse_ass(content: &str) -> Result<Vec<Cue>> {
    let mut raw_entries: Vec<(String, f64, f64, String)> = Vec::new();
    let mut in_events = false;
    let mut start_col = 1usize;
    let mut end_col = 2usize;
    let mut style_col = 3usize;
    let mut text_col = 9usize;
    let mut total_cols = 10usize;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') && line.ends_with(']') {
            in_events = line.eq_ignore_ascii_case("[Events]");
            continue;
        }
        if !in_events {
            continue;
        }
        if let Some(fmt) = line
            .strip_prefix("Format:")
            .or_else(|| line.strip_prefix("format:"))
        {
            let cols: Vec<String> = fmt
                .split(',')
                .map(|c| c.trim().to_ascii_lowercase())
                .collect();
            total_cols = cols.len();
            if let Some(i) = cols.iter().position(|c| c == "start") {
                start_col = i;
            }
            if let Some(i) = cols.iter().position(|c| c == "end") {
                end_col = i;
            }
            if let Some(i) = cols.iter().position(|c| c == "style") {
                style_col = i;
            }
            if let Some(i) = cols.iter().position(|c| c == "text") {
                text_col = i;
            }
            continue;
        }
        let Some(body) = line
            .strip_prefix("Dialogue:")
            .or_else(|| line.strip_prefix("dialogue:"))
        else {
            continue;
        };
        let fields: Vec<&str> = body.trim_start().splitn(total_cols, ',').collect();
        if fields.len() <= text_col || fields.len() <= start_col || fields.len() <= end_col {
            continue;
        }
        let Some(start) = parse_timestamp(fields[start_col].trim()) else {
            continue;
        };
        let Some(end) = parse_timestamp(fields[end_col].trim()) else {
            continue;
        };
        let style = fields
            .get(style_col)
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let raw_text = fields[text_col]
            .replace("\\N", "\n")
            .replace("\\n", "\n")
            .replace("\\h", " ");
        let cleaned = strip_html_and_ass_tags(&raw_text);
        if !cleaned.is_empty() {
            raw_entries.push((style, start, end, cleaned));
        }
    }

    // If this is a bilingual GlosSub ASS (Original + Traduccion/Translation/Romaji), keep only Original.
    let has_original = raw_entries.iter().any(|(s, _, _, _)| s == "original");
    let has_secondary = raw_entries
        .iter()
        .any(|(s, _, _, _)| matches!(s.as_str(), "traduccion" | "translation" | "romaji"));
    let filter_original_only = has_original && has_secondary;

    let mut cues = Vec::new();
    for (style, start, end, text) in raw_entries {
        if filter_original_only && style != "original" {
            continue;
        }
        cues.push(make_imported_cue(cues.len(), start, end, text));
    }
    Ok(cues)
}

fn parse_arrow_times(line: &str) -> Option<(f64, f64)> {
    let (lhs, rhs) = line.split_once("-->")?;
    let start_tok = lhs.split_whitespace().last()?;
    let end_tok = rhs.split_whitespace().next()?;
    let start = parse_timestamp(start_tok)?;
    let end = parse_timestamp(end_tok)?;
    Some((start, end))
}

fn parse_timestamp(raw: &str) -> Option<f64> {
    let s = raw.trim().replace(',', ".");
    let parts: Vec<&str> = s.split(':').collect();
    match parts.as_slice() {
        [h, m, sec] => {
            let h: f64 = h.parse().ok()?;
            let m: f64 = m.parse().ok()?;
            let sec: f64 = sec.parse().ok()?;
            Some((h * 3600.0 + m * 60.0 + sec).max(0.0))
        }
        [m, sec] => {
            let m: f64 = m.parse().ok()?;
            let sec: f64 = sec.parse().ok()?;
            Some((m * 60.0 + sec).max(0.0))
        }
        _ => None,
    }
}

fn strip_html_and_ass_tags(input: &str) -> String {
    static ASS_TAG_RE: OnceLock<Regex> = OnceLock::new();
    static HTML_TAG_RE: OnceLock<Regex> = OnceLock::new();
    let ass_re = ASS_TAG_RE.get_or_init(|| Regex::new(r"\{[^}]*\}").expect("valid ass regex"));
    let html_re = HTML_TAG_RE.get_or_init(|| Regex::new(r"</?[^>]+>").expect("valid html regex"));

    let no_ass = ass_re.replace_all(input, "");
    let no_html = html_re.replace_all(&no_ass, "");
    no_html
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// Sidecar Discovery, ASS Burn-in, Safe Local Browser & Fast Media Hash
// ---------------------------------------------------------------------------

/// Discovers sibling `.srt`/`.vtt`/`.ass`/`.ssa` subtitle files matching a media file's stem.
pub fn discover_sidecar_subtitles(media_path: &Path) -> Vec<SubtitleSidecar> {
    let Some(parent) = media_path.parent() else {
        return Vec::new();
    };
    let Some(stem) = media_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
    else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Vec::new();
    };

    let mut sidecars = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() || classify_media_kind(&path) != "subtitle" {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower_name = name.to_lowercase();
        let matches_stem = lower_name.starts_with(&format!("{stem}."))
            || lower_name.starts_with(&format!("{stem}_"))
            || lower_name.starts_with(&format!("{stem}-"));
        if !matches_stem {
            continue;
        }
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        sidecars.push(SubtitleSidecar {
            name: name.to_string(),
            path: path.to_string_lossy().to_string(),
            size_bytes,
        });
    }
    sidecars.sort_by(|a, b| a.name.cmp(&b.name));
    sidecars
}

/// Escapes a filesystem path for FFmpeg's `ass='<path>'` libavfilter argument.
pub fn escape_ffmpeg_filter_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut out = String::with_capacity(raw.len() + 16);
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            ':' => out.push_str("\\:"),
            '\'' => out.push_str("\\'"),
            '[' => out.push_str("\\["),
            ']' => out.push_str("\\]"),
            ',' => out.push_str("\\,"),
            ';' => out.push_str("\\;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Browsers without track controls need a single-audio preview to play an alternate dub.
/// Keep the video bitstream and publish only a complete, seekable file.
pub async fn prepare_audio_preview(input: &Path, audio_track: usize, dest: &Path) -> Result<()> {
    let ffmpeg = find_binary("ffmpeg").ok_or_else(|| GlossubError::Ffmpeg {
        message: "ffmpeg not found in PATH or ~/.local/bin".into(),
        stderr: None,
    })?;
    let probe = probe_media(input).await?;
    let audio = probe.require_audio(audio_track)?;
    let parent = dest
        .parent()
        .ok_or_else(|| GlossubError::BadRequest("Missing preview directory".into()))?;
    tokio::fs::create_dir_all(parent).await?;
    let temp = tempfile::NamedTempFile::new_in(parent)?.into_temp_path();
    let output = Command::new(ffmpeg)
        .kill_on_drop(true)
        .args(["-nostdin", "-y", "-v", "error", "-i"])
        .arg(input)
        .args([
            "-map",
            "0:V:0",
            "-map",
            &format!("0:a:{audio_track}"),
            "-c:v",
            "copy",
            "-c:a",
            if audio.codec == "aac" { "copy" } else { "aac" },
            "-f",
            "mp4",
        ])
        .arg(&temp)
        .output()
        .await?;
    if !output.status.success() {
        return Err(GlossubError::Ffmpeg {
            message: "Could not prepare the selected audio for playback".into(),
            stderr: Some(String::from_utf8_lossy(&output.stderr).into_owned()),
        });
    }
    temp.persist(dest).map_err(|e| GlossubError::Io(e.error))?;
    Ok(())
}

/// Hard-burns an `.ass` bilingual subtitle file into an H.264/AAC faststart `.mp4` locally.
pub async fn burn_in_ass(media_path: &Path, ass_path: &Path, out_mp4_path: &Path) -> Result<()> {
    burn_in_ass_track(media_path, ass_path, out_mp4_path, 0).await
}

pub async fn burn_in_ass_track(
    media_path: &Path,
    ass_path: &Path,
    out_mp4_path: &Path,
    audio_track: usize,
) -> Result<()> {
    if !media_path.is_file() {
        return Err(GlossubError::NotFound(format!(
            "media file does not exist: {}",
            media_path.display()
        )));
    }
    if !ass_path.is_file() {
        return Err(GlossubError::NotFound(format!(
            "ASS subtitle file does not exist: {}",
            ass_path.display()
        )));
    }
    if let Some(parent) = out_mp4_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let ffmpeg = find_binary("ffmpeg").ok_or_else(|| GlossubError::Ffmpeg {
        message: "ffmpeg not found in PATH or ~/.local/bin".to_string(),
        stderr: None,
    })?;

    let probe = probe_media(media_path).await?;
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(media_path)
        .args(["-map", "0:V:0"]);
    // A silent video can still be subtitled from a sidecar or embedded text.
    if !probe.audio_tracks.is_empty() || audio_track != 0 {
        let audio = probe.require_audio(audio_track)?;
        let codec = if audio.codec == "aac" { "copy" } else { "aac" };
        cmd.args(["-map", &format!("0:a:{audio_track}"), "-c:a", codec]);
    }

    let escaped = escape_ffmpeg_filter_path(ass_path);
    let vf = format!("ass='{escaped}'");

    let output = cmd
        .args([
            "-vf",
            &vf,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
        ])
        .arg(out_mp4_path)
        .output()
        .await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(GlossubError::Ffmpeg {
            message: format!(
                "ffmpeg subtitle burn-in failed for {}",
                media_path.display()
            ),
            stderr: if stderr.is_empty() {
                None
            } else {
                Some(stderr)
            },
        });
    }
    Ok(())
}

/// Canonicalizes `path` and verifies it resides inside one of `allowed_roots` (blocking symlink escapes).
pub fn validate_allowed_path(path: &Path, allowed_roots: &[PathBuf]) -> Result<PathBuf> {
    if allowed_roots.is_empty() {
        return Err(GlossubError::BadRequest(
            "no allowed filesystem roots configured".to_string(),
        ));
    }
    let canon = std::fs::canonicalize(path)
        .map_err(|_| GlossubError::NotFound(format!("path does not exist: {}", path.display())))?;
    for root in allowed_roots {
        if let Ok(canon_root) = std::fs::canonicalize(root)
            && canon.starts_with(&canon_root)
        {
            return Ok(canon);
        }
    }
    Err(GlossubError::BadRequest(format!(
        "access denied: '{}' is outside allowed media roots",
        path.display()
    )))
}

/// Safely lists directories and supported media/subtitle files inside `allowed_roots`.
pub fn browse_directory(dir: Option<&Path>, allowed_roots: &[PathBuf]) -> Result<BrowseResponse> {
    let default_root = allowed_roots
        .first()
        .cloned()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    let target = dir.unwrap_or(default_root.as_path());
    let current = validate_allowed_path(target, allowed_roots)?;
    if !current.is_dir() {
        return Err(GlossubError::BadRequest(format!(
            "not a directory: {}",
            current.display()
        )));
    }

    let matched_root = allowed_roots
        .iter()
        .filter_map(|r| std::fs::canonicalize(r).ok())
        .find(|r| current.starts_with(r))
        .unwrap_or_else(|| current.clone());

    let parent = current
        .parent()
        .filter(|p| p.starts_with(&matched_root))
        .map(|p| p.to_string_lossy().to_string());

    let mut dirs_out = Vec::new();
    let mut files_out = Vec::new();

    for entry in std::fs::read_dir(&current)?.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            if validate_allowed_path(&path, allowed_roots).is_ok() {
                dirs_out.push(BrowseDir {
                    name: name.to_string(),
                    path: path.to_string_lossy().to_string(),
                });
            }
        } else if meta.is_file() {
            let kind = classify_media_kind(&path);
            if kind != "other" && validate_allowed_path(&path, allowed_roots).is_ok() {
                files_out.push(BrowseFile {
                    name: name.to_string(),
                    path: path.to_string_lossy().to_string(),
                    size_bytes: meta.len(),
                    kind: kind.to_string(),
                });
            }
        }
    }

    dirs_out.sort_by_key(|d| d.name.to_lowercase());
    files_out.sort_by_key(|f| f.name.to_lowercase());

    Ok(BrowseResponse {
        current: current.to_string_lossy().to_string(),
        parent,
        root: matched_root.to_string_lossy().to_string(),
        dirs: dirs_out,
        files: files_out,
    })
}

/// Computes a fast deterministic SHA-256 fingerprint over file size + first 64 KiB + last 64 KiB.
pub async fn compute_media_hash(path: &Path) -> Result<String> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || {
        const CHUNK: usize = 64 * 1024;
        let mut file = std::fs::File::open(&path)?;
        let size = file.metadata()?.len();
        let mut hasher = Sha256::new();
        hasher.update(size.to_le_bytes());

        if size <= (CHUNK as u64) * 2 {
            let mut buf = Vec::with_capacity(size as usize);
            file.read_to_end(&mut buf)?;
            hasher.update(&buf);
        } else {
            let mut head = vec![0u8; CHUNK];
            file.read_exact(&mut head)?;
            hasher.update(&head);

            file.seek(SeekFrom::End(-(CHUNK as i64)))?;
            let mut tail = vec![0u8; CHUNK];
            file.read_exact(&mut tail)?;
            hasher.update(&tail);
        }

        Ok(hex::encode(hasher.finalize()))
    })
    .await
    .map_err(|e| GlossubError::Internal(format!("hash task panicked: {e}")))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_srt_vtt_and_ass_cleanly() {
        let srt = "\u{FEFF}1\r\n00:00:01,250 --> 00:00:03,500\r\n<i>Hello</i> <b>world</b>\r\n\r\n2\r\n00:00:04,000 --> 00:00:06,000\r\nSecond line\r\n";
        let cues = parse_subtitle_str(srt, "srt").expect("parse srt");
        assert_eq!(cues.len(), 2);
        assert!((cues[0].start - 1.25).abs() < 1e-6);
        assert_eq!(cues[0].text, "Hello world");
        assert!(cues[0].words.is_empty());

        let vtt = "WEBVTT\n\nNOTE ignore me\n\n00:01.500 --> 00:04.250\n<c.c0>Hola</c> mundo\n";
        let vtt_cues = parse_subtitle_str(vtt, "vtt").expect("parse vtt");
        assert_eq!(vtt_cues.len(), 1);
        assert!((vtt_cues[0].start - 1.5).abs() < 1e-6);
        assert_eq!(vtt_cues[0].text, "Hola mundo");

        let ass = "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:02.10,0:00:05.40,Original,,0,0,0,,{\\1c&H0055AAFF&}東京\\Nにようこそ\n";
        let ass_cues = parse_subtitle_str(ass, "ass").expect("parse ass");
        assert_eq!(ass_cues.len(), 1);
        assert!((ass_cues[0].start - 2.10).abs() < 1e-6);
        assert_eq!(ass_cues[0].text, "東京\nにようこそ");
        assert!(ass_cues[0].words.is_empty());
    }

    #[test]
    fn path_validation_blocks_traversal_outside_root() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let allowed = vec![tmp.path().to_path_buf()];
        let inside = tmp.path().join("video.mp4");
        std::fs::write(&inside, b"fake").expect("write");

        assert!(validate_allowed_path(&inside, &allowed).is_ok());
        let parent = tmp.path().parent().expect("parent");
        assert!(validate_allowed_path(parent, &allowed).is_err());

        let browse = browse_directory(Some(tmp.path()), &allowed).expect("browse");
        assert_eq!(browse.files.len(), 1);
        assert_eq!(browse.files[0].kind, "video");
    }

    #[test]
    fn ffmpeg_filter_path_escaping() {
        let escaped = escape_ffmpeg_filter_path(Path::new("/tmp/ep:01's [sub].ass"));
        assert_eq!(escaped, "/tmp/ep\\:01\\'s \\[sub\\].ass");
    }

    #[tokio::test]
    async fn audio_track_zero_is_first_audio_even_when_second_is_default() {
        let Some(ffmpeg) = find_binary("ffmpeg") else {
            return;
        };
        let tmp = tempfile::tempdir().unwrap();
        let clip = tmp.path().join("tracks.mkv");
        let status = Command::new(ffmpeg)
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=64x64:d=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=d=1",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:a",
                "-c:v",
                "ffv1",
                "-c:a",
                "pcm_s16le",
                "-disposition:a:0",
                "0",
                "-disposition:a:1",
                "default",
            ])
            .arg(&clip)
            .status()
            .await
            .unwrap();
        assert!(status.success());
        let mut probe = probe_media(&clip).await.unwrap();
        assert_eq!(probe.require_audio(0).unwrap().index, 1);
        assert_eq!(probe.require_audio(1).unwrap().index, 2);
        assert!(!probe.require_audio(0).unwrap().is_default);
        assert!(probe.require_audio(1).unwrap().is_default);
        assert!(
            probe
                .require_audio(2)
                .unwrap_err()
                .to_string()
                .contains("Audio track 3")
        );
        probe.audio_tracks.clear();
        assert!(
            probe
                .require_audio(0)
                .unwrap_err()
                .to_string()
                .contains("No audio tracks")
        );
        let first = extract_pcm_16k_mono_track(&clip, 0).await.unwrap();
        let second = extract_pcm_16k_mono_track(&clip, 1).await.unwrap();
        assert!(first.iter().any(|s| s.abs() > 0.01));
        assert!(second.iter().all(|s| s.abs() < 0.001));
    }

    #[tokio::test]
    async fn real_ffprobe_ffmpeg_pcm_and_hash_on_test_clip() {
        let _tmp_guard;
        let clip: PathBuf = if let Some(env_path) = std::env::var_os("GLOSSUB_TEST_CLIP_MP4") {
            let p = PathBuf::from(env_path);
            if !p.is_file() {
                return;
            }
            _tmp_guard = None;
            p
        } else {
            let Some(ffmpeg) = find_binary("ffmpeg") else {
                return;
            };
            if find_binary("ffprobe").is_none() {
                return;
            }
            let tmp = tempfile::tempdir().expect("tempdir");
            let synth = tmp.path().join("synth.mp4");
            let status = Command::new(ffmpeg)
                .args([
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=320x240:d=2:r=24",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                ])
                .arg(&synth)
                .status()
                .await
                .expect("spawn ffmpeg");
            if !status.success() {
                return;
            }
            _tmp_guard = Some(tmp);
            synth
        };

        let probe = probe_media(&clip).await.expect("probe mp4");
        assert_eq!(probe.media_kind, "video");
        assert!(probe.duration_sec > 1.0);
        assert!(probe.width.is_some());
        assert!(probe.height.is_some());
        assert!(!probe.audio_tracks.is_empty());

        let pcm = extract_pcm_16k_mono(&clip).await.expect("extract pcm");
        assert!(pcm.len() > 16_000);
        assert!(pcm.iter().any(|s| s.abs() > 0.01));

        let hash1 = compute_media_hash(&clip).await.expect("hash 1");
        let hash2 = compute_media_hash(&clip).await.expect("hash 2");
        assert_eq!(hash1.len(), 64);
        assert_eq!(hash1, hash2);
    }

    #[test]
    fn discover_sidecars_and_parse_japanese_subs() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let video = tmp.path().join("ep01.mp4");
        let ja_srt_path = tmp.path().join("ep01.ja.srt");
        let ja_ass_path = tmp.path().join("ep01.ass");

        std::fs::write(&video, b"").expect("video");
        std::fs::write(
            &ja_srt_path,
            "1\n00:00:00,500 --> 00:00:02,800\n地面に並んだデコボコ板の意味知っていますか。\n\n2\n00:00:03,000 --> 00:00:05,200\n視覚に障害のある人のための点字ブロックです。\n",
        )
        .expect("ja srt");
        std::fs::write(
            &ja_ass_path,
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:00.50,0:00:02.80,Original,,0,0,0,,{\\1c&H0055AAFF&}地面に並んだ{\\r}デコボコ板\n",
        )
        .expect("ass");
        std::fs::write(tmp.path().join("other.srt"), b"").expect("other");

        let sidecars = discover_sidecar_subtitles(&video);
        let names: Vec<&str> = sidecars.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["ep01.ass", "ep01.ja.srt"]);

        let srt_cues = parse_subtitle_file(&ja_srt_path).expect("parse ja srt");
        assert_eq!(srt_cues.len(), 2);
        assert!(
            srt_cues
                .iter()
                .all(|c| c.words.is_empty() && c.end > c.start)
        );

        let ass_cues = parse_subtitle_file(&ja_ass_path).expect("parse ja ass");
        assert_eq!(ass_cues.len(), 1);
        assert!(ass_cues.iter().all(|c| !c.text.contains("{\\")));

        if let Some(ext_srt) = std::env::var_os("GLOSSUB_TEST_JA_SRT") {
            let p = PathBuf::from(ext_srt);
            if p.is_file() {
                let cues = parse_subtitle_file(&p).expect("parse env ja srt");
                assert!(!cues.is_empty());
            }
        }
        if let Some(ext_ass) = std::env::var_os("GLOSSUB_TEST_JA_ASS") {
            let p = PathBuf::from(ext_ass);
            if p.is_file() {
                let cues = parse_subtitle_file(&p).expect("parse env ja ass");
                assert!(!cues.is_empty());
            }
        }
    }

    #[test]
    fn bilingual_srt_and_ass_import_strips_translation_lines() {
        // 1. Cross-script bilingual SRT (GlosSub JA/EN export)
        let ja_en_srt = "\
1
00:00:02,910 --> 00:00:09,450
<i>地面に並んだデコボコ板の意味知っていますか</i>
Do you know what these bumpy paving tiles on the ground are for?

2
00:00:09,530 --> 00:00:13,950
<i>今日はとてもいい天気ですね</i>
The weather is very nice today, is it not?
";
        let cues = parse_subtitle_str(ja_en_srt, "srt").expect("parse ja-en srt");
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "地面に並んだデコボコ板の意味知っていますか");
        assert_eq!(cues[1].text, "今日はとてもいい天気ですね");
        assert!(cues[0].translation.is_empty());

        // 2. Same-script GlosSub italic bilingual SRT (ES/EN)
        let es_en_srt = "\
1
00:00:01,000 --> 00:00:03,000
<i>Hola mundo</i>
Hello world

2
00:00:03,500 --> 00:00:05,500
<i>Buenos días</i>
Good morning
";
        let es_cues = parse_subtitle_str(es_en_srt, "srt").expect("parse es-en srt");
        assert_eq!(es_cues[0].text, "Hola mundo");
        assert_eq!(es_cues[1].text, "Buenos días");

        // 3. Monolingual 2-line SRT keeps BOTH lines intact
        let mono_srt = "\
1
00:00:01,000 --> 00:00:04,000
First line of dialogue
continued on second line
";
        let mono_cues = parse_subtitle_str(mono_srt, "srt").expect("parse mono srt");
        assert_eq!(
            mono_cues[0].text,
            "First line of dialogue\ncontinued on second line"
        );

        // 4. Bilingual GlosSub ASS keeps only Original style
        let bi_ass = "\
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:02.91,0:00:09.45,Original,,0,0,164,,{\\1c&H0050C8FF&}地面に並んだ{\\r}デコボコ板
Dialogue: 0,0:00:02.91,0:00:09.45,Traduccion,,0,0,40,,Do you know what these tiles are?
";
        let ass_cues = parse_subtitle_str(bi_ass, "ass").expect("parse bilingual ass");
        assert_eq!(ass_cues.len(), 1);
        assert_eq!(ass_cues[0].text, "地面に並んだデコボコ板");
    }
}
