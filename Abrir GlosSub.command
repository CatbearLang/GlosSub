#!/bin/bash
# Works with macOS's built-in Bash 3.2 and with Bash on Linux.
set -e
cd -- "$(dirname -- "$0")"
root="$PWD"
os=$(uname -s)
arch=$(uname -m)
if [ "$os" = Darwin ]; then
    export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
elif [ "$os" = Linux ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
else
    echo "En Windows, extrae el ZIP de Windows x64 y abre Abrir GlosSub.cmd." >&2
    exit 1
fi

# Native releases ship an executable. The source package builds into target/.
app="$root/glossub"
if [ ! -x "$app" ] || [ ! -f "$app" ]; then
    [ -f "$root/Cargo.toml" ] || {
        echo "Falta el ejecutable. Extrae toda la carpeta de GlosSub antes de abrirla." >&2
        exit 1
    }
    if [ "$os" = Darwin ]; then
        if ! xcrun --find clang >/dev/null 2>&1; then
            echo "Instala las herramientas de Apple desde Terminal con xcode-select --install y vuelve a abrir este archivo." >&2
            exit 1
        fi
        needed=()
        if ! command -v cargo >/dev/null || ! command -v rustc >/dev/null; then needed+=(rust); fi
        if ! command -v cmake >/dev/null; then needed+=(cmake); fi
        if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then needed+=(ffmpeg); fi
        if [ "${#needed[@]}" -gt 0 ]; then
            echo "Herramientas pendientes para Mac: ${needed[*]}."
            if command -v brew >/dev/null && [ -t 0 ]; then
                read -r -p "¿Instalarlas con Homebrew? [s/N] " answer || answer=n
                case "$answer" in
                    s|S|y|Y) brew install "${needed[@]}" ;;
                esac
            else
                echo "Con Homebrew puedes instalarlas con brew install ${needed[*]}"
            fi
        fi
        if [ -z "$LIBCLANG_PATH" ]; then
            clang_dir=$(dirname "$(xcrun --find clang)")
            for lib in "$clang_dir/../lib" /Library/Developer/CommandLineTools/usr/lib; do
                if [ -f "$lib/libclang.dylib" ]; then export LIBCLANG_PATH="$lib"; break; fi
            done
        fi
    fi
    for tool in rustc cargo cmake; do
        if ! command -v "$tool" >/dev/null; then
            echo "Falta $tool. Consulta LEEME.md para instalar los requisitos del código fuente." >&2
            exit 1
        fi
    done
    if ! rustc --version | awk -F '[ .]' 'NR==1 && ($2>1 || ($2==1 && $3>=95)) {ok=1} END {exit !ok}'; then
        echo "Actualiza Rust a la versión 1.95 o posterior y vuelve a abrir GlosSub." >&2
        exit 1
    fi
    args=(build --release --locked --target-dir "$root/target")
    if [ "$os" = Darwin ] && [ "$arch" = arm64 ]; then args+=(--features metal); fi
    echo "Preparando GlosSub. La primera compilación necesita internet y puede tardar varios minutos."
    cargo "${args[@]}" || {
        echo "La compilación falló. Revisa el primer error que aparece arriba y vuelve a abrir el lanzador para reintentar." >&2
        exit 1
    }
    app="$root/target/release/glossub"
fi
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    echo "Para transcribir audio o vídeo instala FFmpeg y ffprobe. Puedes usar subtítulos de texto."
fi
exec "$app" serve --host 127.0.0.1 --open
