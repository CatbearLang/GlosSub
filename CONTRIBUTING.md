# Contributing to GlosSub

Thank you for your interest in contributing to **GlosSub**! This guide covers local builds across macOS, Linux, and Windows, the codebase architecture, and how to extend GlosSub with new AI providers or language paradigms.

---

## Prerequisites

- **Rust `1.95+`** (Edition 2024) with `rustfmt` and `clippy`
- **CMake** (`cmake`) and **Clang / libclang** (required by `whisper-rs` / `bindgen` when building with default `whisper-builtin`)
- **FFmpeg & FFprobe** (`ffmpeg`, `ffprobe`) on `PATH` for media tests and runtime decoding
- **Node.js 22+** and **Google Chrome** for the optional browser tests. The application itself requires no JavaScript build.

---

## Building Locally

### macOS (Apple Silicon — Metal GPU)

```bash
# Install build & runtime tools
xcode-select --install
brew install cmake ffmpeg

# Point bindgen at Xcode Command Line Tools libclang
export LIBCLANG_PATH="/Library/Developer/CommandLineTools/usr/lib"

# Build & run tests with Apple Metal Whisper acceleration
cargo build --features metal
cargo test --features metal
```

> **Note on `LIBCLANG_PATH`:** `whisper-rs-sys` uses `bindgen` during compilation. If Cargo fails to locate `libclang.dylib` on macOS, export `LIBCLANG_PATH="/Library/Developer/CommandLineTools/usr/lib"` (or `"$(brew --prefix llvm)/lib"` if using Homebrew LLVM).

### Linux (CPU or Vulkan GPU)

```bash
# Debian / Ubuntu
sudo apt update
sudo apt install -y build-essential cmake clang libclang-dev pkg-config ffmpeg

# Default CPU build (whisper-builtin + japanese-dict)
cargo build
cargo test

# Vulkan GPU build (AMD / Intel / NVIDIA)
sudo apt install -y libvulkan-dev glslc
cargo build --features vulkan
cargo test --features vulkan
```

### Windows (CPU or NVIDIA CUDA)

Install **Visual Studio 2022 Build Tools** (Desktop development with C++), **CMake**, **LLVM** (set `LIBCLANG_PATH=C:\Program Files\LLVM\bin`), and **FFmpeg** (`winget install Gyan.FFmpeg`).

```powershell
# Default CPU build
cargo build
cargo test

# NVIDIA CUDA GPU build (requires NVIDIA CUDA Toolkit on PATH / CUDA_PATH)
cargo build --features cuda
cargo test --features cuda
```

### Cargo Feature Flags

| Flag | Default | Description |
|---|:---:|---|
| `whisper-builtin` | Yes | Links `whisper-rs` (`whisper.cpp`) directly into the binary |
| `japanese-dict` | Yes | Embeds `lindera` IPADIC dictionary + `wana_kana` Hepburn romaji |
| `metal` | No | Enables `whisper-builtin` + Apple Metal GPU backend |
| `cuda` | No | Enables `whisper-builtin` + NVIDIA CUDA GPU backend |
| `vulkan` | No | Enables `whisper-builtin` + Vulkan GPU backend |
| `--no-default-features` | — | Lightweight build without `whisper-rs` or embedded IPADIC (uses external `whisper-cli`) |

---

## Browser regression test

On macOS or Linux with Google Chrome and FFmpeg (libx264, AAC and libass), run these commands from the project root. The test launches the actual Rust server and a fresh Chrome profile. It uses a temporary home, generated clips and local stand-ins for the Whisper CLI and translation provider. It needs no API keys or Whisper weights.

```bash
cargo build --locked  # add --features metal on Apple Silicon
npm ci --prefix tests/browser
npm --prefix tests/browser test
```

Set `GLOSSUB_BIN` to an absolute path to test a release executable. Before presenting, also try a spoken clip with your actual model and provider. Check the selected language on playback, click a colored phrase twice, save it, and inspect the Anki export.

## Release packaging

For a build without publication, run **Actions → Release → Run workflow** on the branch and leave the tag blank. Each runner builds and smoke-tests its native executable with an empty profile and uploads a platform-specific artifact. The Windows ZIP contains `glossub.exe`. The macOS Apple Silicon and Linux archives contain `glossub` and the executable launcher. A GitHub source archive contains only the source tree. Download and extract the artifact for the intended platform before sharing the package. A pushed version tag or a manually specified existing version tag enables publication.

The release workflow checks out the requested tag, packages that source with `git archive`, and attaches the resulting tarball, formula and checksums alongside the binaries. The tag must match the package version with a leading `v`. Verify the downloaded assets against `SHA256SUMS.txt` and test the generated `glossub.rb` in a tap before advertising a Homebrew installation. Publishing a tap is a separate step.

## Architecture Map

GlosSub compiles into a single binary with the frontend embedded directly from `web/` via `rust-embed`.

### Rust Backend (`src/`)

```text
src/
├── main.rs               # Clap CLI entry point (serve, translate, models, doctor, config, vocab)
├── lib.rs                # Crate root, WebAssets (rust-embed), GPU backend & hardware detection
├── config.rs             # ~/.glossub/config.toml (0600 atomic writes, key resolution & redaction)
├── models.rs             # Shared domain types, 8-color & 6-speaker palettes, Whisper catalog, SSE/API DTOs
├── error.rs              # Typed GlossubError + HTTP status / retryable classification
├── db.rs                 # Bundled SQLite (WAL, FTS5): jobs, checkpoints, gloss_cache, vocab
├── doctor.rs             # Hardware, FFmpeg/FFprobe, Whisper model, and AI provider diagnostics
├── media.rs              # ffprobe tracks/subtitles, 16 kHz PCM extraction, SRT/VTT/ASS import, burn-in MP4, safe browser
├── whisper.rs            # Pre-ASR adaptive VAD, whisper-rs / whisper-cli transcription, resumable GGML downloader
├── romanize.rs           # Pure-Rust Japanese (Lindera+WanaKana), Chinese (Pinyin), Korean (Hangul RR) char-offset spans
├── render.rs             # Pixel-matched ASS (aligned & stacked), SRT, VTT, JSON, and Anki TSV exporters
├── providers/
│   ├── mod.rs            # LlmProvider trait, 1-shot JSON repair (complete_typed), auto-selection, retry backoff
│   ├── cli.rs            # Subscription CLIs: codex, claude (OAuth-safe), agy, gemini
│   ├── http.rs           # Direct HTTP/2 APIs: OpenAI, Anthropic (prompt caching), Gemini, Ollama/OpenAI-compat
│   └── json_util.rs      # Balanced JSON extraction, OpenAI/Gemini schema normalizers, secret redaction
├── pipeline/
│   ├── mod.rs            # High-level transcript/imported-cue prep & translation orchestration
│   ├── cleanup.rs        # Deterministic ASR hallucination removal (credits, sound tags, weak outros, loops)
│   ├── segment.rs        # Cue segmentation, Japanese kanji-kana cut guard, VAD speech fitting, reading-time extension
│   ├── languages.rs      # 10-language linguistic paradigms & spaced-script target word-boundary guards
│   ├── prompts.rs        # Cache-friendly system prompts, compact indexed payloads & strict JSON Schemas
│   ├── align.rs          # Fail-closed alignment sanitization, orphan punctuation absorption, coverage scoring
│   ├── translate.rs      # Pass 0 Show Bible, Pass 1 combined translate+align, auto Pass 2 repair, checkpointing
│   └── gloss.rs          # On-demand contextual word/phrase tutor explanation generator
└── server/
    ├── mod.rs            # Axum server startup, loopback bind warning, CSP & same-origin middleware
    ├── routes.rs         # REST + SSE endpoints, RFC 9110 Range media streaming, SPA fallback
    └── jobs.rs           # Concurrency semaphores (1 Whisper / 2 jobs), 5-stage pipeline runner, cancellation
```

### Embedded Frontend (`web/`)

Zero build tools, zero npm runtime packages, zero third-party CDNs — plain HTML5, CSS3, and native ES Modules (`.mjs`) served directly under a strict Content-Security-Policy (`default-src 'self'`).

```text
web/
├── index.html            # Application shell & semantic views (Create, Watch, Library, Vocabulary, Modals)
├── styles.css            # Light editorial theme + cohesive midnight-indigo dark theme ([data-theme="dark"])
├── favicon.svg           # Brand vector mark
├── app.js                # Entry point, view navigation, theme persistence, modal lifecycle
└── modules/
    ├── api.mjs           # Fetch + SSE EventSource client for all /api/* routes
    ├── setup.mjs         # First-run Setup Wizard & Settings/Models modal
    ├── create.mjs        # 3-step job setup, drag-and-drop upload, local disk browser, 5-stage live progress
    ├── cues.mjs          # Shared palette/speaker colors, interlinear .subtitle-pairs & reading span logic
    ├── player.mjs        # Cinema stage, 72% column shrink, 36% viewport cap, shortcuts, synced transcript sidebar
    ├── gloss.mjs         # Floating contextual gloss popover & 1-click Save to Vocabulary
    ├── editor.mjs        # Inline cue editor, undo/redo stacks, optimistic revision lock (409), exports
    ├── library.mjs       # Persistent SQLite job history & Continue Watching banner
    └── vocab.mjs         # Vocabulary deck, FTS5 search, flashcard review, Anki .tsv export
```

---

## How to Add an AI Provider

1. **Register the provider kind:** Add a variant to `ProviderKind` in `src/models.rs` and update `ProviderKind::is_cli()` if it runs via a local CLI subprocess.
2. **Add default configuration:** Add an entry in `default_providers()` in `src/config.rs` with sensible defaults (`id`, `display_name`, `model`, `base_url` / `api_key_env`, `max_concurrency`, `timeout_secs`).
3. **Implement `LlmProvider`:**
   - For a local CLI tool, add a provider struct in `src/providers/cli.rs` using `resolve_binary`, `run_cli_process`, and `retry_transient`. Ensure secrets and ANSI sequences are stripped via `json_util`.
   - For an HTTP API, add a provider struct in `src/providers/http.rs` using `shared_http_client()` (`rustls-tls`), `redact_secrets`, and `retry_transient` (never retry `401`/`403` auth errors).
4. **Wire resolution:** Hook the new variant into `build_provider_from_config()`, `canonical_provider_alias()`, and `find_provider_config()` in `src/providers/mod.rs`.
5. **Add hermetic tests:** Write unit tests using a mock executable script (CLI) or an in-process Axum test server (HTTP) covering happy paths, malformed JSON 1-shot repair, transient retries, and secret redaction. Never require live API keys in `cargo test`.

---

## How to Add a Language Paradigm

1. **Allow the language code:** Add the ISO 639-1 code to `SUPPORTED_LANGUAGES` in `src/models.rs`.
2. **Add linguistic guidance & script rules:** Add a `LanguageParadigm` entry to `PARADIGMS` in `src/pipeline/languages.rs`, and update `is_dense_script()` / `is_spaced_script()` as appropriate.
3. **Segmentation & typography:**
   - Add soft-break conjunctions in `src/pipeline/segment.rs` (`conjunctions_for`).
   - If the language uses a non-Latin script that benefits from phonetic readings, implement char-offset `ReadingSpan` generation in `src/romanize.rs`.
   - Update font fallbacks in `src/render.rs` (`RenderStyle`) if a dedicated system font is needed for `.ass` rendering.
4. **Frontend selectors:** Add the language option to the language dropdowns in `web/index.html` and `web/modules/create.mjs` (and reading-card sample text if phonetic readings are supported).
5. **Tests:** Add unit tests covering paradigm lookup, word-boundary validation, segmentation, and romanization (if applicable).

---

## Pull Request Checklist

Before opening a pull request, please verify:

```bash
# 1. Formatting
cargo fmt --all -- --check

# 2. Lint (zero warnings; add --features metal on Apple Silicon)
cargo clippy --all-targets -- -D warnings

# 3. Full test suite (add --features metal on Apple Silicon)
cargo test

# 4. Frontend ES module syntax check (if web/ changed)
node --check web/app.js web/modules/*.mjs
```

- Keep PRs focused and well-scoped.
- Do not introduce external CDNs, tracking scripts, runtime npm dependencies, or hardcoded local filesystem paths.
- Never commit API keys, `.env` files, test media binaries, or personal information.
