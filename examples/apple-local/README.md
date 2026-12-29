# Local Apple adapter for Japanese to Spanish demos

This optional example runs a loopback-only adapter and a separate GlosSub library on Apple Silicon. It uses Foundation Models for subtitles, word alignment and glosses. If a single translation is rejected, empty, implausibly long or unavailable, it tries an installed Apple Translation session for that cue only. The session cannot request downloads. A failed alignment leaves the translation readable.

## Run from the root of this repository

Use macOS 26 or later with Apple Intelligence enabled, the macOS 26.4 SDK or later, Python 3.10+, FFmpeg and ffprobe. Have the Whisper model `ggml-large-v3-turbo-q5_0.bin` in `~/.glossub/models/`. Make sure Japanese to Spanish translation is available offline on this Mac.

```sh
cargo build --locked --release --features metal
swiftc -parse-as-library -target arm64-apple-macosx26.0 examples/apple-local/bin/engine.swift -o examples/apple-local/bin/engine
mkdir -p examples/apple-local/ejemplos
DEMO_BIN="$PWD/target/release/glossub" python3 examples/apple-local/bin/demo.py
```

Put local samples in `examples/apple-local/ejemplos/`. Choose Japanese and Spanish, then select the audio track by position. Use Ctrl+C to stop the demo. The launcher writes a fresh demo configuration on each start, with a random loopback port. Never point `DEMO_DATA` at an existing non-demo library.

The adapter depends on the two-pass GlosSub prompt format. It does not implement episode glossaries, idiom notes, other language pairs or a general OpenAI service. Word colors can be incomplete. Review the source text, names and timing before presenting.

## Test without models

```sh
python3 -m unittest discover -s examples/apple-local
```

The browser suite also exercises a 21-cue synthetic input, a refused cue, checkpoint recovery and export. No user media is included.
