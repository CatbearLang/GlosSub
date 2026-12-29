<div align="center">

# GlosSub

[Guía de apertura en español](LEEME.md) · **Source archives require compilation.** For ready-to-run builds, use the release asset for your operating system. On macOS and Linux, the included launcher can also build the source locally.

### Drop a video. Watch it in two languages.

**A single-binary, GPU-accelerated bilingual subtitle & language-learning workbench written in Rust.**<br>
Local Whisper transcription · Color-matched interlinear subtitles · Click-word tutor glosses · Bring Your Own AI

[![Rust 1.95+](https://img.shields.io/badge/Rust-1.95%2B-orange?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-5a4bd0.svg)](LICENSE)
[![Local Whisper](https://img.shields.io/badge/Whisper-Local-1f6545)](#bring-your-own-ai)
[![Whisper GPU](https://img.shields.io/badge/Whisper-Metal_%7C_CUDA_%7C_Vulkan_%7C_CPU-2b5b84)](#hardware--whisper-model-guide)
[![Languages](https://img.shields.io/badge/Languages-10_(90_Pairs)-7b4bd0)](#supported-languages)

[Quickstart](#quickstart) · [Bring Your Own AI](#bring-your-own-ai) · [How It Works](#how-the-translation-engine-works) · [Whisper Models](#hardware--whisper-model-guide) · [Languages](#supported-languages) · [Shortcuts](#player-keyboard-shortcuts)

</div>

---

## The Same Color, The Same Idea

Standard dual subtitles force your eyes to guess which foreign words correspond to which part of the translation — especially across different word orders like **Japanese/Korean (SOV) → English/Spanish (SVO)** or **German separable verbs**.

GlosSub pairs matching meaning chunks in the original line and translation with the **exact same color** from an 8-color high-contrast palette, assigned strictly in the reading order of your native language:

```text
  [知っていますか]     [意味]           [デコボコ板の]          [地面に並んだ]
   shitte imasu ka    imi              dekoboko-ita no        jimen ni naranda
   ───────────────    ─────────────    ───────────────────    ────────────────────────
   Do you know        the meaning      of the bumpy tiles     lined up on the ground?
     🟠 Orange          🟢 Green          🩷 Pink                🟡 Amber
```

- **Instant comprehension:** Your eye maps ideas across word-order jumps effortlessly — whether in **Word-by-Word interlinear columns** or **Full-Sentence stacked lines**.
- **Phonetic reading spans that keep the colors:** Japanese **Romaji** (via embedded Lindera IPADIC), Chinese **tone-marked Pinyin**, and Korean **Revised Romanization** inherit the exact same alignment color per span.
- **Click any word or colored phrase** while watching to pause playback, open an on-demand **Contextual Tutor Gloss** (lemma, reading, literal breakdown, register, grammar note, fresh example), and save it straight to your **Vocabulary Deck** for 1-click **Anki (`.tsv`)** export.

---

## Why GlosSub?

| Feature | GlosSub v2 (Local Rust) |
|---|---|
| **Footprint** | Single self-contained binary · **~20 MB idle RAM** · zero npm/Python runtime dependencies |
| **Speech Recognition** | Built-in `whisper.cpp` (`whisper-rs`) with **Metal**, **CUDA**, **Vulkan**, or CPU + pre-ASR adaptive VAD |
| **Memory Safety** | Whisper weights lazy-load on demand and drop immediately after transcription (safe on 8 GB Macs) |
| **Privacy & Storage** | Local Whisper, SQLite and FTS5. The translation provider receives text and context. Choose a local model for offline use. |
| **Large Media Files** | Zero-copy local disk linking + RFC 9110 `Range` (`206 Partial Content`) video streaming |
| **AI Translation** | **Bring Your Own AI** — reuse ChatGPT, Claude Pro/Max, Antigravity, or Gemini CLI subscriptions, direct APIs, or offline Ollama |
| **Learning Tools** | Interactive cinema player (light & dark themes), clickable word glosses, idiom/grammar notes, repeat/auto-pause, speed `0.5×–1.5×`, Anki `.tsv` |
| **Subtitles & Exports** | Pixel-matched `.ass` (aligned & stacked), `.srt`, `.vtt`, `.json`, Anki `.tsv`, and FFmpeg hard-burned `.mp4` |

---

## Quickstart

### Prerequisites

Install **FFmpeg** (provides `ffmpeg` and `ffprobe` for audio extraction, track probing, and optional subtitle burn-in):

- **macOS:** `brew install ffmpeg`
- **Ubuntu / Debian:** `sudo apt install ffmpeg`
- **Windows:** `winget install Gyan.FFmpeg`

**Windows x64** — Download the Windows ZIP from Releases, extract the entire folder and open **Abrir GlosSub.cmd**. The ZIP includes the local Whisper engine. The first transcription downloads the selected model automatically (Q5 by default, 574 MB). Text subtitles need no model. The launcher checks for FFmpeg and ffprobe and offers installation through winget. Choose your own translation provider. See [Windows usage and recovery](packaging/windows/USAGE.md).

For a source checkout, see the [Windows build and ChatGPT setup guide](packaging/windows/README.md). After building, double-click **Abrir GlosSub.cmd** to start the local workbench or reopen its tab.

**macOS or Linux** — In an extracted native package or source tree, run `bash "./Abrir GlosSub.command"`. On macOS, you can also open the launcher from Finder. Native packages run directly. Source packages require the build tools below and compile on first use, enabling Metal on Apple Silicon.

### 1. Install GlosSub

Start in an extracted source archive or checkout containing `Cargo.toml`, `Cargo.lock`, `src/` and `web/`. The commands below use those local files. Add Cargo’s bin directory to your PATH if needed. For burned-in MP4, install an FFmpeg build with libass and libx264.

<details open>
<summary><b>Build from source — Apple Silicon (Metal GPU)</b></summary>

Requires Rust `1.95+`, Xcode Command Line Tools, and `cmake` (`brew install cmake`).

```bash
# Point bindgen at Xcode Command Line Tools libclang on macOS
export LIBCLANG_PATH="/Library/Developer/CommandLineTools/usr/lib"

cargo install --locked --path . --features metal
```

</details>

<details>
<summary><b>Build from source — Linux (CPU / Vulkan) or Windows (CPU / CUDA)</b></summary>

```bash
# Linux prerequisites (Debian / Ubuntu)
sudo apt install build-essential cmake clang libclang-dev pkg-config ffmpeg

# CPU (default: whisper-builtin + japanese-dict)
cargo install --locked --path .

# Linux / cross-platform Vulkan GPU (requires Vulkan SDK / libvulkan-dev)
cargo install --locked --path . --features vulkan

# NVIDIA CUDA GPU (requires CUDA Toolkit)
cargo install --locked --path . --features cuda

# Lightweight build using an external whisper-cli binary (skips whisper-rs & embedded IPADIC)
cargo install --locked --path . --no-default-features
```

</details>

<details>
<summary><b>Homebrew (macOS / Linux)</b></summary>

The release workflow builds `glossub.rb` from the exact source archive and its SHA-256. A published release and a tap are required for Homebrew installation. Until those are available, build from the source directory as shown above. See [release packaging](CONTRIBUTING.md#release-packaging).

</details>

<details>
<summary><b>Docker (self-contained runtime with FFmpeg + CJK fonts)</b></summary>

```bash
docker build -t glossub .
docker run --rm -p 127.0.0.1:3456:3456 \
  -v glossub-data:/data \
  -v "$HOME/Videos:/home/glossub/Videos:ro" \
  -e OPENAI_API_KEY \
  glossub
```

Open **http://127.0.0.1:3456** in your browser. Data, downloaded Whisper models, and SQLite history persist in `/data` (`GLOSSUB_HOME=/data`).

</details>

### 2. Verify Setup & Download a Whisper Model

Git, builds and release archives omit model weights. The app and CLI download and verify the selected model automatically when transcription needs it, then reuse the local copy. Keep the tab open during setup. To prepare for offline transcription, click **Download** in the wizard ahead of time. RAM suggestions never change the selection. Resume interrupted downloads from Settings. Use Retry in the library to reuse completed speech windows and translation batches.

```bash
# Inspect hardware, GPU backend, FFmpeg, Whisper models, and detected AI CLIs/keys
glossub doctor

# Download the flagship quantized model (~574 MB — ideal for 8 GB Macs and most laptops)
glossub models download large-v3-turbo-q5_0

# Or check what GlosSub recommends for your machine's RAM
glossub models recommend
```

### 3. Choose a translator and launch the workbench

Whisper transcribes locally. **Auto can choose a cloud provider** for translation, alignment, study notes and glosses. The provider can receive subtitle text, surrounding dialogue and the title or filename. For offline use, run an on-device model, select the local endpoint explicitly under **Models & Settings → AI Providers**, and check its URL and model before generating. You can skip the Whisper download when importing text subtitles.

```bash
glossub serve --open
```

> **Tip:** Running `glossub` with no subcommand starts the local server on `127.0.0.1:3456` and opens your browser directly.

When a video has multiple audio streams, select **More options → Audio track**. The browser numbers tracks from 1. An alternate dub may require a local preview as large as the original video, removed when you delete the job. For jobs created with incorrect audio indices in the original 2.0.0 build, create a new job with **Generate again from scratch**. Retrying preserves the old settings.

### 4. Or Translate Headlessly from the Terminal

```bash
# Full local ASR + Pass 0 Show Bible + Pass 1 Translate & Color-Align + Exports
glossub translate episode.mp4 --from ja --to en --layout aligned --romaji replace

# Zero-ASR fast path: translate an existing .srt/.vtt/.ass file or embedded track
glossub translate episode.mkv --from ja --subtitle episode.ja.srt --to es --format ass,srt,vtt,json

# Second audio track (zero-based among audio streams), local OpenAI-compatible endpoint
glossub translate episode.mp4 --audio-track 1 --from ja --to es --provider ollama --burn

# Hard-burn color-matched bilingual .ass subtitles into a portable MP4
glossub translate clip.mp4 --from ja --to en --layout aligned --burn

# Export your saved Vocabulary Deck to Anki
glossub vocab export anki-deck.tsv
```

---

## Bring Your Own AI

GlosSub cleanly separates **three provider types** — with zero cookie scraping or third-party token extraction:

1. **Subscription CLIs (`codex`, `agy`, `claude`, `gemini`)** — Invoke the vendor's official CLI using your own existing CLI login (e.g., `codex login` for ChatGPT, `agy login` for Antigravity, `claude` OAuth for Claude Pro/Max). **No API key required**; verify plan eligibility, usage limits, and data policies with each vendor.
2. **Direct API Keys (`openai`, `anthropic`, `gemini-api`)** — Standard pay-per-token HTTP/2 APIs configured via environment variables or saved locally with `0600` permissions in `~/.glossub/config.toml`.
3. **Local / OpenAI-Compatible Endpoints (`ollama`, LM Studio, etc.)** — Fully offline translation on your own hardware (no cloud calls).

When `--provider` is left on `auto` (the default), GlosSub automatically picks:
1. The first installed, enabled **Subscription CLI** (sign-in may still be required) (`codex` → `agy` → `claude` → `gemini`), then
2. The first configured **Direct API** with an available key, then
3. Your local **Ollama / OpenAI-compatible** endpoint.

| Provider ID | Kind | Auth / Billing | Default Model | Highlights |
|---|---|---|---|---|
| `codex` | ChatGPT Subscription CLI | `codex login` — uses your official Codex CLI session | Account default (`-m` omitted) | Ephemeral, read-only `codex exec` with JSON Schema. The selector uses the CLI catalog. An explicit model stays pinned and a rejected selection returns an error. |
| `claude` | Claude Pro / Max CLI | `claude` OAuth — check your plan | `sonnet` | Uses `--json-schema` with tools disabled; never passes `--bare` so OAuth subscriptions work seamlessly |
| `agy` | Antigravity Subscription CLI | `agy login` — Google subscription | `gemini-4-hydrogen-medium` | Dynamic model discovery + automatic `stream-json` stdin handoff for large batches |
| `gemini` | Gemini CLI | `gemini` login | `gemini-2.5-flash` | Structured JSON extraction with automatic large-prompt stdin piping |
| `openai` | OpenAI Direct API | `OPENAI_API_KEY` | `gpt-4.1-mini` | Pooled HTTP/2 (`rustls`), strict `json_schema` with automatic fallback |
| `anthropic` | Anthropic Direct API | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` | Forced tool-use structured output + **ephemeral prompt caching** (cuts batch input cost 60–80%) |
| `gemini-api` | Google Gemini Direct API | `GEMINI_API_KEY` | `gemini-2.5-flash` | Native `responseSchema`; key sent strictly via `x-goog-api-key` header |
| `ollama` | OpenAI-Compatible Endpoint | None (local) or API key | `qwen2.5:14b` | Works with **Ollama** (`127.0.0.1:11434/v1`), **LM Studio**, **OpenRouter**, **DeepSeek**, **vLLM**; auto-enables 2-pass translate+align for smaller local models |

GlosSub stores configuration in `%LOCALAPPDATA%\glossub\config.toml` on Windows and `~/.glossub/config.toml` on Unix. Set `GLOSSUB_HOME` to choose a separate data directory. Keep that directory outside your checkout. Before sharing diagnostic output, remove account details and local paths.

### Provider Terms & Responsible Use

GlosSub works with the plan you already pay for by running each vendor's own CLI. The notes below summarize the vendors' public pages as read on **December 29, 2026**. They are not legal advice, terms change, and what applies to you depends on your plan, your country and how you use or distribute the software. Read the linked pages before you use a subscription.

| Provider | Outlook | What the vendor says |
|---|---|---|
| 🟢 **Google Antigravity** (`agy`) | Favorable | The [terms](https://antigravity.google/terms) permit running the unmodified Antigravity harness through supported interfaces, including the CLI in headless mode. The [FAQ](https://antigravity.google/docs/faq/) names `agy -p`. They prohibit using its credentials directly in third-party software, turning it into a raw model proxy, and sharing, pooling or reselling access. |
| 🟢 **ChatGPT / Codex** (`codex`) | Favorable, with conditions | OpenAI documents [`codex exec`](https://learn.chatgpt.com/docs/non-interactive-mode) for scripts and recommends API keys as the default for automation. It also offers [ChatGPT plan usage for open-source and locally hosted apps](https://developers.openai.com/siwc/token-sharing-open-source) through Sign in with ChatGPT, which GlosSub does not use yet. |
| 🟡 **Claude** (`claude`) | Needs more caution | Anthropic lets users sign in to the unmodified Claude Code with their own subscription, but sets extra [conditions](https://code.claude.com/docs/en/legal-and-compliance) for products that run it. It tells developers building on Claude to use API keys, and does not permit third-party apps to route requests through subscription credentials on behalf of their users. If in doubt, use the `anthropic` provider with your own API key. |

The terms for the `gemini` CLI and the direct APIs were not part of this review.

**How GlosSub uses these tools**

- It runs the vendor's official CLI, installed and signed in by you, on your own computer.
- Each person uses their own account. GlosSub does not share the maintainer's subscription or anyone else's.
- It does not extract OAuth tokens from subscription logins.
- It does not rotate accounts to get around usage limits.

**Please do not use GlosSub to**

- sell or share access to someone else's subscription;
- rotate accounts to avoid limits;
- turn a subscription into a general-purpose API for other people;
- advertise unlimited or guaranteed free translations;
- present GlosSub as an official product of any of these companies.

Breaking a provider's terms can lead to your account being suspended. If you plan to sell or host a product based on GlosSub, review the commercial terms first.

**Choose your provider before you translate.** With `auto`, GlosSub uses the first available CLI and may spend quota from an account you did not expect. Select a provider under **Models & Settings → AI Providers**, or pass `--provider`.

**What is sent.** Audio and video stay on your computer. The selected provider can receive subtitle text, phrases you click, surrounding dialogue, the title or filename, and glossary context. The provider handles that data under its own terms and privacy settings. A local model on your own machine keeps the text on your device.

**Planned, not implemented yet**

- Explicit consent before GlosSub uses a subscription.
- Manual provider selection in place of the automatic default.
- An in-app privacy notice that shows what each provider receives.
- An evaluation of the official Sign in with ChatGPT integration for open-source apps.

**Independence.** GlosSub is an independent open-source project. It is not affiliated with, endorsed by or sponsored by OpenAI, Google or Anthropic. Product names and trademarks belong to their owners.

---

## How the Translation Engine Works

```mermaid
flowchart LR
    A["Media or Subtitles (MP4, MKV, WAV, SRT, VTT, ASS)"] --> B["Pre-ASR Adaptive VAD + Local Whisper (or Subtitle Import)"]
    B --> C["ASR Cleanup and Kanji-Kana Cut Guard"]
    C --> D["Pass 0: Show Bible (Names, Register, Glossary)"]
    D --> E["Pass 1: Single-Pass Translate + Align (+ Pass 2 Fallback)"]
    E --> F["Multi-Script Romanization (Romaji, Pinyin, Korean RR)"]
    F --> G["Interactive Player, Click-Word Glosses, and Exports (Anki TSV, ASS, SRT, VTT, JSON, MP4)"]
```

### Under the Hood

1. **Pre-ASR Adaptive VAD & Cleanup:** Energy + zero-crossing hysteresis VAD segments audio into clean speech windows (capped at 28s) before Whisper decoding, preventing silence hallucinations and timestamp collapses while speeding up ASR. Deterministic cleanup strips Whisper credit markers, sound-only tags, weak outros, and repetition loops, while a **Japanese kanji-to-kana cut guard** prevents splitting verb stems from their conjugations.
2. **Pass 0 — Episode Show Bible:** For episodes with 8+ cues, a fast initial pass extracts character names, speaker registers (e.g., polite vs. casual pronouns), and recurring terms into a compact JSON Show Bible injected into every batch's cacheable system prefix.
3. **Pass 1 — Single-Pass Translate + Color-Align (+ Optional Study Notes):** Translates batches of 25 cues with a 6-cue rolling context window, outputting natural dialogue, color-matched lexical groups, and concise idiom/grammar notes in a single round-trip — with 1-shot serde schema repair on malformed JSON and incremental SQLite checkpointing.
4. **Fail-Closed Alignment Sanitizer & Automatic Pass 2 Fallback:** Deterministically verifies token bounds, exact verbatim target substrings, word boundaries on spaced scripts, and non-overlapping spans, then assigns palette colors `0..7` in target reading order. If batch alignment coverage drops below `85%` (or `--two-pass` / local Ollama is active), a focused Pass 2 alignment repair pass runs automatically on under-covered cues.
5. **Learner Reading-Time Extension & Pixel-Matched Export:** Extends ASR cue end times safely into trailing silence so learners have time to read both lines, computes Unicode-scalar `reading_spans` inheriting group colors, and exports identical geometry to both the browser stage and `.ass` files (72% source column shrink, 36% viewport height cap).

---

## Hardware & Whisper Model Guide

GlosSub downloads official GGML Whisper models from Hugging Face with resumable HTTP `Range` support (`glossub models download <id>` or 1-click inside the web Setup Wizard).

| Model ID | Disk Size | Min RAM | Quality Tier | Best For |
|---|---:|---:|---|---|
| `tiny` | ~78 MB | 2 GB | Fast | Instant smoke tests & ultra-constrained devices |
| `base` | ~148 MB | 2 GB | Fast | Quick drafts on older CPUs |
| `small-q5_1` | ~190 MB | 4 GB | Balanced | **Low-RAM / fast** (`< 6 GB` RAM auto-default) |
| `small` | ~488 MB | 4 GB | Balanced | Unquantized lightweight multilingual ASR |
| `medium-q5_0` | ~539 MB | 6 GB | High | Strong quantized classic encoder-decoder |
| `large-v3-turbo-q5_0` | ~574 MB | 6 GB | Flagship | **Default · Best for 8 GB Macs & 6–14 GB RAM laptops** |
| `large-v3-q5_0` | ~1.08 GB | 10 GB | Max Accuracy | Dense/accented speech on **16 GB+ RAM** machines |
| `large-v3-turbo` | ~1.62 GB | 12 GB | Flagship | **Auto-recommended on 16 GB+ RAM** — full-precision speed + accuracy |

### Compile-Time Feature Flags

| Feature | Included in Default | Purpose |
|---|:---:|---|
| `whisper-builtin` | Yes | Built-in `whisper-rs` (`whisper.cpp`) transcription engine |
| `japanese-dict` | Yes | Embedded Lindera IPADIC dictionary + WanaKana Hepburn Romaji |
| `metal` | Opt-in | Apple Silicon / macOS Metal GPU acceleration for Whisper |
| `cuda` | Opt-in | NVIDIA CUDA GPU acceleration for Whisper |
| `vulkan` | Opt-in | Cross-platform AMD / Intel / NVIDIA Vulkan GPU acceleration |

---

## Supported Languages

GlosSub ships dedicated linguistic alignment paradigms and boundary rules for **10 languages (90 directed pairs)**:

| Code | Language | Phonetic Reading Line | Linguistic Alignment Paradigm |
|---|---|---|---|
| `ja` | Japanese | **Hepburn Romaji** (embedded Lindera IPADIC + particle fixes) | SOV order, agglutinative verb/auxiliary grouping, kanji-kana cut guard |
| `ko` | Korean | **Revised Romanization** (pure-Rust Hangul Jamo + liaison rules) | SOV order, eojeol space preservation, speech-level grouping |
| `zh` | Chinese | **Tone-marked Pinyin** (pure-Rust char-offset spans) | Analytic compounds, chengyu idioms, aspect markers (`了/过/着`) |
| `es` | Spanish | — | Pro-drop verbs, `tú`/`usted`/`vos` register, clitics & contractions |
| `en` | English | — | Phrasal verbs, auxiliaries, contractions, idiomatic chunks |
| `fr` | French | — | Discontinuous negation (`ne…pas`), elisions, clitic clusters |
| `de` | German | — | V2/verb-final clauses & non-consecutive **separable verb prefixes** |
| `pt` | Portuguese | — | Pro-drop verbs, prepositional contractions, `você`/`tu` register |
| `it` | Italian | — | Articulated prepositions, combined clitics, compound past auxiliaries |
| `ru` | Russian | — | Flexible case-driven word order, verb aspect pairs, null copula |

---

## Player Keyboard Shortcuts

All shortcuts are active in the **Watch & Learn** stage and automatically ignored while typing in search bars or the cue editor.

| Shortcut | Action |
|---|---|
| `Space` | Play / Pause |
| `J` · `←` · `Alt + ←` | Jump to previous subtitle line and play |
| `K` · `→` · `Alt + →` | Jump to next subtitle line and play |
| `R` · `Alt + R` | Toggle repeat current line loop |
| `P` | Toggle auto-pause after every line |
| `T` | Toggle translation line visibility |
| `O` | Toggle original line visibility |
| `[` / `]` | Decrease / increase playback speed (`0.5×` – `1.5×`) |
| `F` | Toggle cinema full screen |
| `Esc` | Close contextual gloss popover or modal |

---

## Export Formats

- **`.ass` (Advanced SubStation Alpha):** Pixel-matched `aligned` (word-by-word interlinear) and `stacked` layouts with 8-color lexical palette, optional 6-speaker hue families, and crisp outlines for VLC, mpv, or FFmpeg burn-in.
- **`.srt` (SubRip):** Clean bilingual cues with italic original, optional reading line, and translation.
- **`.vtt` (WebVTT):** Valid `WEBVTT` with embedded `STYLE` color classes (`.c0`–`.c7`) for web players.
- **`.json`:** Complete `CueList` document (words, tokens, readings, alignment groups, study notes, and Show Bible).
- **`.tsv` (Anki 2.1.54+):** UTF-8 tab-separated flashcard deck with metadata headers (`Term`, `Reading`, `Meaning`, `Literal`, `GrammarNote`, `ContextSentence`, `ContextTranslation`, `Tags`). In **Anki → File → Import**, map Term to Front, Meaning to Back and Tags to the tags field, or select a custom note type to keep all columns.
- **Burn-in `.mp4`:** Hard-burned H.264/AAC `+faststart` video rendered locally via FFmpeg's `ass` filter.

---

## Privacy, Contributing & License

- **Security & Privacy:** See [SECURITY.md](SECURITY.md) for loopback isolation, `0600` config storage, filesystem root containment, and responsible disclosure.
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for platform build steps, architecture map, and guides for adding AI providers or language paradigms.
- **Release History:** See [CHANGELOG.md](CHANGELOG.md).
- **License:** Released under the [MIT License](LICENSE).
