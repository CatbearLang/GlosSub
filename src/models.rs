use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Supported source/target language codes (exact §3.6 & §4.3 parity).
pub const SUPPORTED_LANGUAGES: [&str; 10] =
    ["ja", "ko", "zh", "es", "en", "fr", "de", "pt", "it", "ru"];

/// 8-color lexical alignment palette (exact parity with GlosSub web CSS & ASS).
/// Assigned strictly in order of appearance in the target translation (`color % 8`).
pub const ALIGNMENT_PALETTE_HEX: [&str; 8] = [
    "#FFAA55", // 0 Orange
    "#60D060", // 1 Green
    "#FF80E0", // 2 Pink
    "#FFC850", // 3 Amber
    "#6090FF", // 4 Blue
    "#E0E080", // 5 Yellow-Green
    "#FFA0A0", // 6 Salmon
    "#80FFC0", // 7 Mint
];

/// Matching ASS override color codes (`&H00BBGGRR` byte order).
pub const ALIGNMENT_PALETTE_ASS: [&str; 8] = [
    "&H0055AAFF",
    "&H0060D060",
    "&H00E080FF",
    "&H0050C8FF",
    "&H00FF9060",
    "&H0080E0E0",
    "&H00A0A0FF",
    "&H00C0FF80",
];

/// Speaker hue family for character-colored subtitles (6 distinct families, §1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SpeakerPalette {
    pub base: &'static str,
    pub pale: &'static str,
    pub shades: [&'static str; 8],
}

pub const SPEAKER_PALETTES: [SpeakerPalette; 6] = [
    SpeakerPalette {
        base: "#FFC94D",
        pale: "#FFF0CD",
        shades: [
            "#FFC133", "#FFFB7A", "#FF730A", "#E0FF52", "#FF8766", "#FFD000", "#FFCB85", "#F2FF1F",
        ],
    },
    SpeakerPalette {
        base: "#5CC8FF",
        pale: "#D1F0FF",
        shades: [
            "#33BAFF", "#7AAEFF", "#0AEEFF", "#7A93FF", "#66FFE9", "#33A2FF", "#85E4FF", "#709BFF",
        ],
    },
    SpeakerPalette {
        base: "#FF7AB8",
        pale: "#FFDAEB",
        shades: [
            "#FF66AD", "#FF7A94", "#FF5CD4", "#FF6866", "#FF66F7", "#FF669B", "#FF85CC", "#FF6676",
        ],
    },
    SpeakerPalette {
        base: "#6EE08A",
        pale: "#D6F6DE",
        shades: [
            "#57DB77", "#92E8BE", "#39D435", "#70E0C2", "#98E481", "#2DD269", "#9AE9A4", "#46D79E",
        ],
    },
    SpeakerPalette {
        base: "#B596FF",
        pale: "#EAE2FF",
        shades: [
            "#A985FF", "#C57AFF", "#928FFF", "#DD66FF", "#7A93FF", "#B785FF", "#A28FFF", "#D17AFF",
        ],
    },
    SpeakerPalette {
        base: "#FF8F57",
        pale: "#FFE0D0",
        shades: [
            "#FF7733", "#FFCA7A", "#FF7066", "#FFDF52", "#FF667C", "#FF7400", "#FF9F85", "#FFBA1F",
        ],
    },
];

/// Converts CSS `#RRGGBB` to ASS `&H00BBGGRR`.
pub fn hex_to_ass_bgr(hex: &str) -> String {
    let h = hex.trim_start_matches('#');
    if h.len() == 6 {
        format!("&H00{}{}{}", &h[4..6], &h[2..4], &h[0..2]).to_uppercase()
    } else {
        "&H00FFFFFF".to_string()
    }
}

// ---------------------------------------------------------------------------
// ASR Transcript Models (Whisper -> Cleanup -> Segmentation)
// ---------------------------------------------------------------------------

/// A single ASR word/token with start/end timestamps in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTiming {
    pub text: String,
    pub start: f64,
    pub end: f64,
    #[serde(default, alias = "confidence", skip_serializing_if = "Option::is_none")]
    pub prob: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<usize>,
}

/// Raw Whisper segment before cleanup & deterministic segmentation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub words: Vec<WordTiming>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_speech_prob: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_logprob: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<usize>,
}

/// Complete ASR transcript output with detected language & speech regions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    pub language: String,
    pub duration: f64,
    pub segments: Vec<TranscriptSegment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speech_regions: Vec<(f64, f64)>,
}

// ---------------------------------------------------------------------------
// Subtitle, Romanization & Color Alignment Models (§2 & §4.3)
// ---------------------------------------------------------------------------

fn is_false(v: &bool) -> bool {
    !*v
}

/// Phonetic reading span keyed by Unicode scalar char offsets in `Cue::text` (§2.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadingSpan {
    pub text: String,
    /// Start character offset (Unicode scalar index) into `Cue::text`.
    pub start: usize,
    /// Exclusive end character offset (Unicode scalar index) into `Cue::text`.
    pub end: usize,
    #[serde(default)]
    pub space: bool,
    /// True when the reading comes from a static dictionary guess for an ambiguous proper name
    /// (e.g. Japanese kanji personal names with multiple nanori readings) without contextual confirmation.
    #[serde(default, skip_serializing_if = "is_false")]
    pub uncertain: bool,
}

/// Backwards-compatible alias for `ReadingSpan`.
pub type RomanizationSpan = ReadingSpan;

/// Color-linked correspondence between source token indices and a target phrase (§2.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignmentGroup {
    pub color: u8,
    pub src: Vec<usize>,
    pub tgt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tgt_start: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tgt_end: Option<usize>,
}

/// High-signal language-learning note attached to a cue (§3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoteCategory {
    Idiom,
    Grammar,
    Nuance,
    Culture,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueNote {
    pub phrase: String,
    pub kind: NoteCategory,
    pub explanation: String,
}

/// A single bilingual subtitle cue (matches §2, §3.3, §4.3 API wire shape).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cue {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub translation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reading: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reading_spans: Vec<ReadingSpan>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<WordTiming>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lexical_tokens: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<AlignmentGroup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment_coverage: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<CueNote>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sentence_id: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
}

impl Cue {
    /// Returns the authoritative token slice: `words` if present, else `lexical_tokens` (§2.5).
    pub fn token_texts(&self) -> Vec<&str> {
        if !self.words.is_empty() {
            self.words.iter().map(|w| w.text.as_str()).collect()
        } else {
            self.lexical_tokens.iter().map(String::as_str).collect()
        }
    }

    pub fn has_flag(&self, flag: &str) -> bool {
        self.flags.iter().any(|f| f == flag)
    }

    pub fn add_flag(&mut self, flag: &str) {
        if !self.has_flag(flag) {
            self.flags.push(flag.to_string());
        }
    }

    pub fn is_music(&self) -> bool {
        self.has_flag("music")
    }

    pub fn is_low_confidence(&self) -> bool {
        self.has_flag("low_confidence")
    }

    pub fn is_split_long(&self) -> bool {
        self.has_flag("split_long")
    }
}

/// Authoritative bilingual subtitle document persisted per job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CueList {
    pub version: u32,
    pub source_lang: String,
    pub target_lang: String,
    #[serde(default)]
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_duration_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_bible: Option<ShowBible>,
    pub cues: Vec<Cue>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl CueList {
    pub const CURRENT_VERSION: u32 = 2;

    pub fn new(
        source_lang: impl Into<String>,
        target_lang: impl Into<String>,
        cues: Vec<Cue>,
    ) -> Self {
        let now = Utc::now();
        Self {
            version: Self::CURRENT_VERSION,
            source_lang: source_lang.into(),
            target_lang: target_lang.into(),
            revision: 0,
            media_path: None,
            media_duration_sec: None,
            show_bible: None,
            cues,
            created_at: now,
            updated_at: now,
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 0 "Show Bible" (§3.2 Strict JSON Schema)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BibleCharacter {
    #[serde(default)]
    pub speaker_id: Option<usize>,
    pub name_src: String,
    pub name_tgt: String,
    pub register: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BibleGlossaryTerm {
    pub src: String,
    pub tgt: String,
    #[serde(default)]
    pub note: Option<String>,
}

/// Compact episode/video localization guide injected into Pass 1 prompts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShowBible {
    #[serde(default)]
    pub tone: String,
    #[serde(default)]
    pub characters: Vec<BibleCharacter>,
    #[serde(default)]
    pub glossary: Vec<BibleGlossaryTerm>,
    #[serde(default)]
    pub style_notes: String,
}

// ---------------------------------------------------------------------------
// Jobs, Stages, Exports & SSE Events (§4.2–§4.4)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Pending,
    Running,
    Done,
    Error,
    Cancelled,
    Interrupted,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Done => "done",
            Self::Error => "error",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStage {
    Queued,
    Extract,
    Transcribe,
    Bible,
    Translate,
    Align,
    Render,
    Done,
    Error,
    Cancelled,
}

impl JobStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Extract => "extract",
            Self::Transcribe => "transcribe",
            Self::Bible => "bible",
            Self::Translate => "translate",
            Self::Align => "align",
            Self::Render => "render",
            Self::Done => "done",
            Self::Error => "error",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderLayout {
    #[default]
    Stacked,
    Aligned,
}

impl RenderLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stacked => "stacked",
            Self::Aligned => "aligned",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RomajiMode {
    #[default]
    Replace,
    Extra,
    Off,
}

impl RomajiMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Replace => "replace",
            Self::Extra => "extra",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Ass,
    Srt,
    Vtt,
    Json,
    AnkiTsv,
}

impl ExportFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ass => "ass",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Json => "json",
            Self::AnkiTsv => "tsv",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobOutput {
    pub fmt: String,
    pub path: String,
    pub bytes: u64,
}

/// Request body for `POST /api/jobs` (§4.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreateJobRequest {
    pub path: String,
    pub target_lang: String,
    #[serde(default)]
    pub source_lang: Option<String>,
    #[serde(default = "default_true")]
    pub align: bool,
    #[serde(default)]
    pub layout: RenderLayout,
    #[serde(default)]
    pub romaji: RomajiMode,
    #[serde(default = "default_true")]
    pub study_notes: bool,
    #[serde(default = "default_formats")]
    pub formats: Vec<String>,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub audio_track: usize,
    #[serde(default)]
    pub subtitle_path: Option<String>,
    #[serde(default)]
    pub subtitle_track: Option<usize>,
    #[serde(default)]
    pub whisper_model: Option<String>,
    #[serde(default)]
    pub llm_provider: Option<String>,
    #[serde(default)]
    pub llm_model: Option<String>,
    #[serde(default)]
    pub force: bool,
}

fn default_formats() -> Vec<String> {
    vec!["ass".to_string(), "srt".to_string()]
}

/// Persistent local job record (§4.2 `jobs` table).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Job {
    /// 12-char hex UUID prefix.
    pub id: String,
    /// SHA-256 deduplication key.
    pub identity: String,
    pub media_path: String,
    pub media_name: String,
    /// `video`, `audio`, or `subtitle`.
    pub media_kind: String,
    pub media_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle_track: Option<usize>,
    #[serde(default)]
    pub audio_track: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_lang: Option<String>,
    pub target_lang: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub layout: RenderLayout,
    #[serde(default)]
    pub romaji: RomajiMode,
    #[serde(default = "default_true")]
    pub align: bool,
    #[serde(default = "default_true")]
    pub study_notes: bool,
    #[serde(default = "default_formats")]
    pub formats: Vec<String>,
    pub whisper_model: String,
    pub llm_provider: String,
    pub llm_model: String,
    pub status: JobStatus,
    pub stage: JobStage,
    /// Normalized progress `0.0..=1.0`.
    pub progress: f64,
    #[serde(default)]
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub show_bible: Option<ShowBible>,
    #[serde(default)]
    pub outputs: Vec<JobOutput>,
    #[serde(default)]
    pub cues_count: usize,
    #[serde(default)]
    pub batch_done: usize,
    #[serde(default)]
    pub batch_total: usize,
    #[serde(default)]
    pub revision: u64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Real-time Server-Sent Event payload streamed over `/api/jobs/{id}/events` (§4.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "snake_case")]
pub enum JobEvent {
    Snapshot {
        id: String,
        status: JobStatus,
        stage: JobStage,
        progress: f64,
        message: String,
        batch_done: usize,
        batch_total: usize,
        cues_count: usize,
    },
    Progress {
        stage: JobStage,
        stage_progress: f64,
        progress: f64,
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        batch_done: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        batch_total: Option<usize>,
    },
    Bible {
        show_bible: ShowBible,
    },
    Done {
        id: String,
        status: JobStatus,
        progress: f64,
        outputs: Vec<JobOutput>,
        cues_count: usize,
    },
    Error {
        id: String,
        status: JobStatus,
        error: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hint: Option<String>,
    },
    Cancelled {
        id: String,
        status: JobStatus,
    },
}

/// Real-time SSE payload for `GET /api/models/{id}/download/events` (§4.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "snake_case")]
pub enum ModelDownloadEvent {
    Progress {
        model_id: String,
        downloaded_bytes: u64,
        total_bytes: Option<u64>,
        pct: f64,
        speed_bps: u64,
    },
    Done {
        model_id: String,
        path: String,
        size_bytes: u64,
    },
    Error {
        model_id: String,
        error: String,
    },
}

// ---------------------------------------------------------------------------
// Language Learning: On-Demand Gloss & Vocabulary Deck (§3.5, §4.2, §4.3)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlossExplanation {
    pub surface: String,
    pub lemma: String,
    pub reading: String,
    pub pos: String,
    pub contextual_meaning: String,
    pub literal_meaning: String,
    pub register: String,
    pub grammar_note: String,
    pub example_src: String,
    pub example_tgt: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlossRequest {
    pub cue_id: usize,
    pub surface: String,
    #[serde(default)]
    pub token_indices: Option<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlossResponse {
    pub cached: bool,
    pub gloss: GlossExplanation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocabEntry {
    pub id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cue_id: Option<usize>,
    pub source_lang: String,
    pub target_lang: String,
    pub surface: String,
    pub lemma: String,
    #[serde(default)]
    pub reading: String,
    #[serde(default)]
    pub pos: String,
    pub contextual_meaning: String,
    #[serde(default)]
    pub literal_meaning: String,
    #[serde(default)]
    pub register: String,
    #[serde(default)]
    pub grammar_note: String,
    #[serde(default)]
    pub context_src: String,
    #[serde(default)]
    pub context_tgt: String,
    #[serde(default)]
    pub source_title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_sec: Option<f64>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreateVocabRequest {
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub cue_id: Option<usize>,
    pub source_lang: String,
    pub target_lang: String,
    pub gloss: GlossExplanation,
    #[serde(default)]
    pub context_src: String,
    #[serde(default)]
    pub context_tgt: String,
    #[serde(default)]
    pub source_title: String,
    #[serde(default)]
    pub timestamp_sec: Option<f64>,
}

// ---------------------------------------------------------------------------
// Media, Browse, Editor & Config API DTOs (§4.3)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackInfo {
    /// Global ffprobe stream index. For audio_track, use the position in the audio list.
    pub index: usize,
    #[serde(default)]
    pub is_default: bool,
    pub codec: String,
    pub channels: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleSidecar {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleTrackInfo {
    pub index: usize,
    pub codec: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub selectable: bool,
    pub image: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitlesProbeResponse {
    pub video: String,
    pub sidecars: Vec<SubtitleSidecar>,
    pub tracks: Vec<SubtitleTrackInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowseDir {
    pub name: String,
    pub path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowseFile {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    pub kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowseResponse {
    pub current: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub root: String,
    pub dirs: Vec<BrowseDir>,
    pub files: Vec<BrowseFile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UploadResponse {
    pub path: String,
    pub name: String,
    pub kind: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CueEditItem {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub translation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdateCuesRequest {
    pub revision: u64,
    pub cues: Vec<CueEditItem>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestLlmRequest {
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestLlmResponse {
    pub ok: bool,
    pub latency_ms: u64,
    pub provider: String,
    /// Effective model reported by the provider when `model_verified` is true, else requested model.
    pub model: String,
    /// Exact model string requested by GlosSub.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model_requested: String,
    /// True ONLY when the provider's response explicitly reported the served model name.
    #[serde(default)]
    pub model_verified: bool,
}

// ---------------------------------------------------------------------------
// AI Providers, Local Whisper Models & System Doctor
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    CodexCli,
    AgyCli,
    ClaudeCli,
    GeminiCli,
    OpenAiApi,
    AnthropicApi,
    GeminiApi,
    OpenAiCompat,
}

impl ProviderKind {
    pub fn is_cli(self) -> bool {
        matches!(
            self,
            Self::CodexCli | Self::AgyCli | Self::ClaudeCli | Self::GeminiCli
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub id: String,
    pub kind: ProviderKind,
    pub display_name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Environment variable name holding the API key (never serialized as raw secret).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default = "default_provider_concurrency")]
    pub max_concurrency: usize,
    #[serde(default = "default_provider_timeout")]
    pub timeout_secs: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_args: Vec<String>,
}

fn default_true() -> bool {
    true
}

fn default_provider_concurrency() -> usize {
    2
}

fn default_provider_timeout() -> u64 {
    180
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WhisperBackendKind {
    #[default]
    Builtin,
    Cli,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhisperModelSpec {
    pub id: String,
    pub filename: String,
    pub display_name: String,
    pub quality_tier: String,
    pub size_bytes: u64,
    pub min_ram_gb: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub download_url: String,
    pub multilingual: bool,
    pub quantized: bool,
    #[serde(default)]
    pub recommended: bool,
    #[serde(default)]
    pub installed: bool,
    #[serde(default)]
    pub downloading: bool,
    #[serde(default)]
    pub bundled: bool,
    #[serde(default)]
    pub corrupt: bool,
    #[serde(default)]
    pub partial_bytes: u64,
    #[serde(default)]
    pub download_error: Option<String>,
    #[serde(default)]
    pub progress: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
}

impl WhisperModelSpec {
    const HF_BASE: &'static str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";

    /// Curated catalog of official GGML Whisper models.
    pub fn catalog(models_dir: Option<&Path>, total_ram_gb: f64) -> Vec<Self> {
        let recommended_id = Self::recommended_id_for_ram(total_ram_gb);
        // Exact LFS lengths and SHA-256 digests from ggerganov/whisper.cpp.
        let raw = [
            (
                "tiny",
                "ggml-tiny.bin",
                "Tiny (Fastest, Basic)",
                "fast",
                77_691_713,
                "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
                2,
                true,
                false,
            ),
            (
                "base",
                "ggml-base.bin",
                "Base (Fast, Lightweight)",
                "fast",
                147_951_465,
                "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
                2,
                true,
                false,
            ),
            (
                "small-q5_1",
                "ggml-small-q5_1.bin",
                "Small Q5_1 (Ultra-Light)",
                "balanced",
                190_085_487,
                "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
                4,
                true,
                true,
            ),
            (
                "small",
                "ggml-small.bin",
                "Small (Balanced)",
                "balanced",
                487_601_967,
                "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
                4,
                true,
                false,
            ),
            (
                "medium-q5_0",
                "ggml-medium-q5_0.bin",
                "Medium Q5_0 (High Quality)",
                "high",
                539_212_467,
                "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
                6,
                true,
                true,
            ),
            (
                "large-v3-turbo-q5_0",
                "ggml-large-v3-turbo-q5_0.bin",
                "Large v3 Turbo Q5_0 (Best for 8 GB RAM)",
                "flagship",
                574_041_195,
                "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
                6,
                true,
                true,
            ),
            (
                "large-v3-turbo",
                "ggml-large-v3-turbo.bin",
                "Large v3 Turbo (Best for 16+ GB RAM)",
                "flagship",
                1_624_555_275,
                "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
                12,
                true,
                false,
            ),
            (
                "large-v3-q5_0",
                "ggml-large-v3-q5_0.bin",
                "Large v3 Q5_0 (Max Accuracy)",
                "max",
                1_081_140_203,
                "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
                10,
                true,
                true,
            ),
        ];

        raw.into_iter()
            .map(
                |(
                    id,
                    filename,
                    display_name,
                    quality_tier,
                    size_bytes,
                    digest,
                    min_ram_gb,
                    multilingual,
                    quantized,
                )| {
                    let mut spec = Self {
                        id: id.to_string(),
                        filename: filename.to_string(),
                        display_name: display_name.to_string(),
                        quality_tier: quality_tier.to_string(),
                        size_bytes,
                        min_ram_gb,
                        sha256: Some(digest.into()),
                        download_url: format!("{}/{filename}", Self::HF_BASE),
                        multilingual,
                        quantized,
                        recommended: id == recommended_id,
                        installed: false,
                        downloading: false,
                        bundled: false,
                        corrupt: false,
                        partial_bytes: 0,
                        download_error: None,
                        progress: 0.0,
                        path: None,
                    };
                    if let Some(dir) = models_dir {
                        crate::whisper::inspect_model(&mut spec, dir);
                    }
                    spec
                },
            )
            .collect()
    }

    /// Selects a safe, fast default model for the machine's RAM budget.
    pub fn recommended_id_for_ram(total_ram_gb: f64) -> &'static str {
        if total_ram_gb < 6.0 {
            "small-q5_1"
        } else if total_ram_gb < 14.0 {
            "large-v3-turbo-q5_0"
        } else {
            "large-v3-turbo"
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedCli {
    pub id: String,
    pub name: String,
    pub installed: bool,
    pub authenticated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
}

/// System health & auto-discovery report for `GET /api/doctor` and `glossub doctor` (§4.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorReport {
    pub version: String,
    pub ready: bool,
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub cpu_cores: usize,
    pub ram_gb: f64,
    pub gpu_accel: String,
    pub ffmpeg_ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffmpeg_version: Option<String>,
    pub ffprobe_ok: bool,
    pub whisper_backend: String,
    pub whisper_models_downloaded: Vec<String>,
    #[serde(default)]
    pub selected_model_ready: bool,
    pub recommended_whisper_model: String,
    pub detected_clis: Vec<DetectedCli>,
    pub detected_api_keys: Vec<String>,
    pub active_provider_ready: bool,
    pub data_dir: PathBuf,
    #[serde(default)]
    pub warnings: Vec<String>,
}
