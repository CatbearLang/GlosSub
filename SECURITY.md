# Security Policy

GlosSub runs a local workbench and CLI. Your media files, transcription audio, SQLite database, and vocabulary deck stay on your machine.

---

## Privacy & Data Flow Guarantees

- **Zero accounts & zero telemetry:** GlosSub has no user accounts, analytics, crash-reporting beacons, or hosted backend servers.
- **Local media & speech recognition:** Audio extraction (`ffmpeg`), voice activity detection, and Whisper speech transcription (`whisper-rs` / `whisper-cli`) execute strictly on your local hardware. Audio and video files are never uploaded to third-party servers.
- **Explicit AI translation scope:** The default `auto` selection can use a cloud CLI or API. Translation, alignment, notes and glosses can send subtitle text, clicked phrases, surrounding dialogue, title or filename, and glossary context to the provider. To keep text on-device, choose a local model and endpoint explicitly. An OpenAI-compatible URL can also point to a remote service.

---

## Local Security Controls

### 1. Loopback-Only Default Binding & Same-Origin Protection
- `glossub serve` binds to `127.0.0.1:3456` by default so the workbench is not exposed to your local network unless you explicitly pass `--host`.
- Binding to a non-loopback address emits an explicit startup security warning.
- All state-changing HTTP endpoints (`POST`, `PUT`, `DELETE`) enforce same-origin validation on `Origin` / `Referer` headers and reject cross-origin browser requests with `403 Forbidden`, mitigating DNS-rebinding and local-CSRF attacks from other browser tabs.

### 2. Secret & Credential Hygiene
- Configuration is persisted atomically to `~/.glossub/config.toml` (or `$GLOSSUB_HOME/config.toml`) with **`0600` (owner read/write only)** file permissions on Unix.
- API keys are never returned by `GET /api/config` (which exposes only boolean configured status) or `glossub config show`.
- Outbound HTTP errors and diagnostic logs pass through secret redaction so bearer tokens and API keys are never printed to stdout or stderr.
- Google Gemini direct API requests send credentials strictly in the `x-goog-api-key` HTTP header, never in URL query strings.

### 3. Filesystem Containment
- Local disk browsing (`/api/browse`) and zero-copy media streaming (`/api/media`) canonicalize every requested path with `std::fs::canonicalize` before opening it.
- Path traversal (`..`) and symlink escapes outside configured `server.allowed_roots` (default: the current user's home directory) are rejected with `403 Forbidden`.
- Deleting a job removes only GlosSub's SQLite record and generated export files — it never modifies or deletes your original source video.

### 4. Browser & Subprocess Hardening
- The embedded frontend is served with a strict **Content-Security-Policy** (`default-src 'self'`, no external scripts/CDNs/fonts, `frame-ancestors 'none'`).
- Subtitle text, cue notes, and filenames are rendered via safe DOM APIs (`textContent`) rather than unsafe HTML injection.
- External subprocesses (`ffmpeg`, `ffprobe`, AI CLIs, `whisper-cli`) are invoked via explicit `Command::new` argument arrays with zero shell interpolation, strict timeouts, `kill_on_drop(true)`, and escaped FFmpeg filter paths.

---

## Supported Versions

| Version | Supported |
|---|:---:|
| `2.x` | Yes |
| `< 2.0` | No (legacy archive) |

---

## Reporting a Vulnerability

If you discover a security vulnerability in GlosSub — such as a path-containment bypass, command injection, cross-origin CSRF issue, or credential leak — **please do not open a public GitHub issue**.

Use the **Security → Report a vulnerability** option on the project repository when available, or contact the maintainer privately.

Please include:
1. A clear description of the vulnerability and potential impact.
2. Step-by-step reproduction instructions or a minimal proof of concept.
3. Affected GlosSub version, OS, and build feature flags (output of `glossub doctor --json` if relevant).

We aim to acknowledge vulnerability reports within **72 hours** and coordinate a fix and disclosure timeline with the reporter before publishing details.
