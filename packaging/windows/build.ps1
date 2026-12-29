# Run in a new PowerShell process from the source tree.
param([switch]$Test, [switch]$TestOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..\..')
$hostTriple = ((rustc -vV | Select-String '^host: ').Line -replace '^host: ', '')
$linkArgs = @()
# Keep local profile and checkout paths out of Rust panic locations.
$remaps = @()
foreach ($root in @($env:USERPROFILE, $env:CARGO_HOME, $PWD.Path)) {
    if ($root) {
        $remaps += "--remap-path-prefix=$root=/build"
        $remaps += "--remap-path-prefix=$($root.Replace('\','/'))=/build"
    }
}
$flags = if ($env:CARGO_ENCODED_RUSTFLAGS) {
    $env:CARGO_ENCODED_RUSTFLAGS -split [char]31
} elseif ($env:RUSTFLAGS) {
    $env:RUSTFLAGS -split '\s+'
}
$env:CARGO_ENCODED_RUSTFLAGS = (@($flags | Where-Object { $_ }) + $remaps) -join [char]31
if ($hostTriple -eq 'x86_64-pc-windows-gnu') {
    # Prefer WinLibs GCC even when an LLVM-MinGW shim is earlier on PATH.
    $gcc = Get-Command g++.exe -All | Where-Object {
        Test-Path (Join-Path (Split-Path $_.Source) '..\lib\gcc\x86_64-w64-mingw32')
    } | Select-Object -First 1
    if (!$gcc) { throw 'Install WinLibs GCC x64 with MinGW-w64 and Ninja.' }
    $bin = Split-Path $gcc.Source
    $env:PATH = "$bin;$env:PATH"
    $env:CMAKE_GENERATOR = 'Ninja'
    # whisper.cpp embeds __FILE__ in its C and C++ diagnostics.
    $nativeMap = '"-ffile-prefix-map=' + $PWD.Path.Replace('\','/') + '=/build"'
    $env:CMAKE_C_FLAGS = $nativeMap
    $env:CMAKE_CXX_FLAGS = "-finput-charset=UTF-8 $nativeMap"
    $env:CMAKE_PROJECT_INCLUDE = "$PSScriptRoot/mingw.cmake".Replace('\','/')
    $clangHeaders = (clang.exe -print-resource-dir).Trim().Replace('\','/') + '/include'
    $mingwHeaders = (Split-Path $bin).Replace('\','/') + '/x86_64-w64-mingw32/include'
    $env:BINDGEN_EXTRA_CLANG_ARGS = "--target=x86_64-w64-windows-gnu -isystem `"$clangHeaders`" -isystem `"$mingwHeaders`""
    if (!$env:LIBCLANG_PATH -and (Test-Path 'target/tools/clang/native/libclang.dll')) {
        $env:LIBCLANG_PATH = "$PWD\target\tools\clang\native"
    }
    # Put static archives first so the executable runs without MinGW runtime DLLs.
    $staticDir = New-Item -ItemType Directory -Force -Path 'target/mingw-static'
    foreach ($lib in 'libstdc++.a','libwinpthread.a','libgcc_eh.a') {
        $src = & g++.exe "-print-file-name=$lib"
        Copy-Item -LiteralPath $src -Destination $staticDir.FullName -Force
    }
    $linkArgs = @('--', '-L', "native=$($staticDir.FullName)", '-C', 'link-arg=-static')
    $env:CARGO_PROFILE_RELEASE_LTO = 'false'
    $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = '16'
    $env:CARGO_PROFILE_DEV_DEBUG = '0'
} elseif ($hostTriple -ne 'x86_64-pc-windows-msvc') {
    throw "Expected Windows x64 Rust (GNU or MSVC), found $hostTriple"
}
if ($Test -or $TestOnly) {
    cargo test --locked
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
if ($TestOnly) { exit 0 }
cargo rustc --locked --release --bin glossub @linkArgs
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& '.\target\release\glossub.exe' --version
if ($LASTEXITCODE) { exit $LASTEXITCODE }
