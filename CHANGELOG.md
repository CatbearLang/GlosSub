# Changelog

All notable changes to **GlosSub** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

- Keep Japanese readings intact when a line contains an uncertain personal name. Aligned translations now correct only the name.
- Show the uncertain-reading mark for Japanese personal names in the player.

## [2.2.1]

- Stop splitting batches and retrying when the provider reports a spending limit.
- Keep the Windows release lightweight. Building and packaging no longer download Whisper weights.
- Fetch and verify the selected model on first transcription, then continue automatically. Text subtitles skip the download.

## [2.2.0]

- Ship verified Whisper large-v3-turbo-q5_0 with Windows packages and build scripts.
- Use the selected model for first run and generation. Show bundled, damaged, partial and active download states across page reloads.
- Check sizes, SHA-256 and HTTP ranges before installing. Keep partial downloads for retry.
- Identify the running executable and data directory, lock concurrent access and offer an available port on conflicts.
- Check tools, model and translation provider before starting jobs. Save completed built-in Whisper windows and reuse translation checkpoints on retry.

## [2.1.0]

- Build a Windows x64 CPU release with a double-click launcher and support for MinGW-w64.
- Detect Windows CLI executables alongside npm scripts and support multiple versions of Codex CLI.
- Read the model catalog from Codex. Keep explicitly selected models pinned when a request fails.
- Fix compilation of contextual Japanese readings and make the media access test portable.

- Keep structured responses after a content rejection. Cache a weaker format only after a successful response.
- Preserve provider diagnostics, resume incomplete batches cue by cue and honor the configured batch size for alignment.
- Add an optional local Apple adapter for Japanese to Spanish with an installed translation fallback and offline regression tests.

- Match audio selection across browser, transcription, alternate-track preview and MP4 export. The CLI accepts `--audio-track` (zero-based).
- Diagnose missing, invalid and silent tracks separately from missing FFmpeg tools.
- Send canonical gloss and vocabulary requests, keep long glosses accessible on small screens, and honor saved language preferences.
- Exercise the real browser and HTTP server in CI. Generate the Homebrew formula from each release archive.
- Clarify which text can reach an external provider.

## [2.0.0] — Open-Source Rust Rewrite

Complete ground-up rewrite of GlosSub as a **single-binary Rust application** with GPU-accelerated Whisper transcription, an upgraded multi-pass AI translation & alignment engine, interactive language-learning tools, and an offline option using a local translation model.

### Added

- **Single-Binary Local Rust Architecture (`Edition 2024`):**
  - Compiles to one self-contained executable with ~20 MB idle RAM, embedded zero-build SPA (`rust-embed`), and bundled SQLite + FTS5 (`rusqlite`).
  - Full CLI (`glossub serve`, `translate`, `models`, `doctor`, `config`, `vocab`) alongside a localhost Axum HTTP + SSE server (`127.0.0.1:3456`).
- **Built-in GPU-Accelerated Local Whisper & Pre-ASR VAD:**
  - Native `whisper.cpp` bindings (`whisper-rs`) with compile-time GPU acceleration flags (`metal`, `cuda`, `vulkan`) plus external `whisper-cli` fallback.
  - Pre-ASR adaptive energy + zero-crossing rate VAD splitting speech into clean ≤28s windows to eliminate silence hallucinations and timestamp collapses.
  - Curated GGML model manager (`tiny` through `large-v3-turbo` / `large-v3-q5_0`) with RAM-aware recommendations (`large-v3-turbo-q5_0` default for 8 GB Macs), resumable HTTP `Range` downloads, and immediate context memory release after ASR.
- **Bring Your Own AI (Subscription CLIs + Direct HTTP/2 APIs + Offline Local):**
  - First-class zero-extra-billing subscription CLI support: `codex` (ChatGPT), `claude` (Claude Pro/Max OAuth-compatible), `agy` (Antigravity), and `gemini` (Gemini CLI).
  - Pooled HTTP/2 (`rustls`) direct API providers: `openai`, `anthropic` (with ephemeral prompt caching), `gemini-api` (`x-goog-api-key` header), and `ollama` / OpenAI-compatible endpoints (Ollama, LM Studio, OpenRouter, DeepSeek, vLLM) with automatic 3-tier schema downgrade and 2-pass preference for smaller local models.
  - Automatic 1-shot JSON schema repair on malformed LLM responses and exponential backoff on transient failures.
- **Upgraded Translation & Color-Alignment Pipeline:**
  - **Pass 0 Show Bible:** Extracts character names, speaker registers, and episode glossary for cross-batch consistency.
  - **Pass 1 Single-Pass Translate + Color-Align (+ Study Notes):** Combines natural translation, 8-color lexical pairing, and concise idiom/grammar notes with rolling 6-cue context and SQLite batch checkpointing.
  - **Automatic Pass 2 Alignment Repair:** Triggers automatically when batch alignment coverage drops below `85%` or in `--two-pass` mode.
  - **10 Languages (90 Directed Pairs):** Dedicated linguistic paradigms and word-boundary guards for `ja`, `ko`, `zh`, `es`, `en`, `fr`, `de`, `pt`, `it`, and `ru`, including Japanese kanji-to-kana cut protection and dual-line learner reading-time extension.
- **Pure-Rust Multi-Script Romanization:**
  - Japanese Hepburn Romaji via embedded Lindera IPADIC + WanaKana (with particle and gemination fixes), Chinese tone-marked Pinyin, and Korean Revised Romanization via Hangul Jamo decomposition — all emitting Unicode-scalar character-offset spans that inherit alignment colors.
- **Interactive Cinema Workbench & Learning Suite:**
  - Zero-CDN, strict-CSP web interface featuring light and cohesive dark themes, First-Run Setup Wizard, zero-copy local disk browser (`/api/browse`), RFC 9110 `Range` video streaming (`/api/media`), and real-time SSE job & download progress.
  - Color-matched `.subtitle-pairs` interlinear layout (72% source shrink, 36% viewport cap, 8-way outline), practice transport (repeat loop, auto-pause per line, speed `0.5×–1.5×`, keyboard shortcuts), synced searchable transcript sidebar, and optimistic-locking inline cue editor with undo/redo.
  - Clickable word/phrase **Contextual Tutor Gloss** popover (cached in SQLite `gloss_cache`) and FTS5-searchable **Vocabulary Deck** with flashcard review and **Anki 2.1.54+ `.tsv`** export.
- **Multi-Format Exports & Packaging:**
  - Pixel-matched `.ass` (aligned & stacked, 8-color & 6-speaker palettes), `.srt`, color-styled `.vtt`, `.json`, Anki `.tsv`, and FFmpeg hard-burned `.mp4`.
  - Multi-stage `Dockerfile`, Homebrew packaging (`packaging/homebrew/`), and GitHub Actions CI & cross-platform release workflows.

### Removed

- Removed all external SaaS infrastructure, user accounts, hosted databases, cloud auth/billing gateways, remote transcription servers, and Python/Node runtime dependencies.
