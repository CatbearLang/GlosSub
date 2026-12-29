pub mod config;
pub mod db;
pub mod doctor;
pub mod error;
pub mod media;
pub mod models;
pub mod pipeline;
pub mod providers;
pub mod render;
pub mod romanize;
pub mod server;
pub mod whisper;

use rust_embed::Embed;
use sysinfo::System;

/// Embedded frontend assets compiled directly into the single binary.
#[derive(Embed)]
#[folder = "web/"]
pub struct WebAssets;

/// Reports compiled-in GPU acceleration backend name for `glossub doctor` and UI badges.
pub fn compiled_gpu_backend() -> &'static str {
    if cfg!(feature = "metal") {
        "metal"
    } else if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "vulkan") {
        "vulkan"
    } else if cfg!(feature = "whisper-builtin") {
        "cpu"
    } else {
        "external-cli"
    }
}

/// Detects host CPU brand, logical core count, and total RAM in GiB.
pub fn detect_hardware() -> (String, usize, f64) {
    let Ok(mut sys) = System::new() else {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        return (std::env::consts::ARCH.to_string(), cores, 8.0);
    };
    sys.refresh_memory();
    sys.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());
    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let cores = sys.cpus().len().max(1);
    let ram_gb = sys.total_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    (cpu_brand, cores, ram_gb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        ALIGNMENT_PALETTE_ASS, ALIGNMENT_PALETTE_HEX, WhisperModelSpec, hex_to_ass_bgr,
    };
    use pinyin::ToPinyin;

    #[test]
    fn palette_hex_matches_ass_bgr() {
        for (hex, ass) in ALIGNMENT_PALETTE_HEX
            .iter()
            .zip(ALIGNMENT_PALETTE_ASS.iter())
        {
            assert_eq!(hex_to_ass_bgr(hex), *ass);
        }
    }

    #[test]
    fn bundled_sqlite_and_fts5_work() {
        let conn = rusqlite::Connection::open_in_memory().expect("open sqlite");
        conn.execute_batch(
            "CREATE VIRTUAL TABLE cues_fts USING fts5(source_text, target_text);
             INSERT INTO cues_fts VALUES ('こんにちは', 'hello');",
        )
        .expect("fts5 table");
        let count: i64 = conn
            .query_row(
                "SELECT count(*) FROM cues_fts WHERE cues_fts MATCH 'hello'",
                [],
                |r| r.get(0),
            )
            .expect("fts5 query");
        assert_eq!(count, 1);
    }

    #[test]
    fn embedded_web_assets_exist() {
        assert!(WebAssets::get("index.html").is_some());
    }

    #[test]
    fn chinese_pinyin_smoke() {
        let out: Vec<&str> = "你好"
            .to_pinyin()
            .flatten()
            .map(|p| p.with_tone())
            .collect();
        assert_eq!(out, vec!["nǐ", "hǎo"]);
    }

    #[cfg(feature = "japanese-dict")]
    #[test]
    fn japanese_lindera_and_wanakana_smoke() {
        use lindera::dictionary::load_dictionary;
        use lindera::mode::Mode;
        use lindera::segmenter::Segmenter;
        use std::borrow::Cow;
        use wana_kana::ConvertJapanese;

        let dict = load_dictionary("embedded://ipadic").expect("load embedded ipadic");
        let segmenter = Segmenter::new(Mode::Normal, dict, None);
        let mut tokens = segmenter.segment(Cow::Borrowed("東京")).expect("segment");
        assert!(!tokens.is_empty());
        let reading = tokens[0].get_detail(7).unwrap_or("");
        assert_eq!(reading, "トウキョウ");
        assert_eq!(reading.to_romaji(), "toukyou");
    }

    #[cfg(feature = "whisper-builtin")]
    #[test]
    fn whisper_rs_symbols_linked() {
        let _params = whisper_rs::WhisperContextParameters::default();
        assert!(!compiled_gpu_backend().is_empty());
    }

    #[test]
    fn ram_recommendation_picks_quantized_on_8gb() {
        assert_eq!(
            WhisperModelSpec::recommended_id_for_ram(8.0),
            "large-v3-turbo-q5_0"
        );
        assert_eq!(
            WhisperModelSpec::recommended_id_for_ram(16.0),
            "large-v3-turbo"
        );
    }
}
