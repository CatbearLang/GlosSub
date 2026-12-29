# GlosSub on Windows x64

Run the commands from the project folder in PowerShell. FFmpeg and FFprobe must be on PATH. Install them with `winget install Gyan.FFmpeg` and open a new terminal if needed.

## Build from source

Use Rust 1.95+ and CMake. For MSVC, install Visual Studio Build Tools with Desktop development with C++, the Windows SDK and LLVM with libclang. For the GNU toolchain, use WinLibs x64 GCC with MinGW-w64, Ninja, Clang and libclang. Make sure `rustc -vV` reports the matching host.

If Clang is installed without libclang, the build script can use a local copy installed with `uv pip install --target target/tools libclang==18.1.1`. Alternatively, set `LIBCLANG_PATH` to the folder containing `libclang.dll`.

Close running copies of GlosSub before rebuilding. The following command runs the tests and builds the CPU release with Whisper and the Japanese dictionary.

```powershell
powershell.exe -NoProfile -File .\packaging\windows\build.ps1 -Test
```

Builds and release ZIPs exclude weights. The first transcription automatically downloads and verifies the selected model (574 MB by default). Keep the tab open until the job starts. You can also download it in advance in Settings. Use `-TestOnly` for tests.

The output is `target\release\glossub.exe`. The MinGW build links the GCC runtime statically. No compiler is needed to run the resulting executable.

## Use an existing ChatGPT subscription

Install the official Codex CLI and run `codex login` if needed. To keep GlosSub independent of other Codex installations, you can use the following commands with Node.js and npm installed. They install a separate CLI under your Windows profile and select it in GlosSub.

```powershell
$app = '.\target\release\glossub.exe'
$dir = "$env:LOCALAPPDATA\glossub\codex-cli"
npm install --prefix $dir @openai/codex@latest
$cli = (Get-ChildItem $dir -Recurse -Filter codex.exe | Select-Object -First 1).FullName
& $cli login status
& $app config set providers.codex.binary_path $cli
& $app config set translation.default_provider_id codex
& $app config set translation.default_target_lang es
(& $cli debug models | ConvertFrom-Json).models | Where-Object visibility -eq list | Select-Object slug
```

Choose a listed model in **Models & Settings** or set it before starting the server. This example uses Sol. Use `default` to return to the CLI default.

```powershell
& $app config set providers.codex.model gpt-6.2-sol
& $app doctor
```

The Whisper download is optional for existing SRT, VTT or ASS subtitles. Double-click **Abrir GlosSub.cmd** to start the app. If port 3456 is occupied, confirm the offered port. Concurrent copies require separate data directories. Keep the console open during use. Press Ctrl+C there to stop the server.

Windows stores settings, models, history and exports in `%LOCALAPPDATA%\glossub` unless `GLOSSUB_HOME` overrides it. Codex manages sign-in. Translation sends subtitle text and context to the selected provider. Whisper processes audio locally.
