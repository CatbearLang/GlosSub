# Abrir GlosSub 2.2.1

Extrae toda la carpeta en una ubicación en la que puedas escribir y conserva abierta la terminal durante el uso.

## Windows x64

Descarga el ZIP cuyo nombre incluye `windows`. Al extraerlo verás `glossub.exe` y `Abrir GlosSub.cmd` juntos. Abre el segundo. Si solo ves `Cargo.toml` y una carpeta `src`, tienes el código fuente. Para compilarlo, sigue la [guía de Windows](packaging/windows/README.md).

## Mac con Apple Silicon

Abre **Abrir GlosSub.command**. En el paquete nativo se ejecuta el programa de Mac incluido. En la descarga marcada **fuente** el lanzador compila el programa en tu Mac con aceleración Metal y lo abre cuando termina. La primera compilación requiere internet, espacio libre, las herramientas de desarrollo de Apple, Rust 1.95 o posterior y CMake. Si falta alguna herramienta, el lanzador te lo indica. Con Homebrew instalado, te permite instalar las dependencias que faltan.

Si prefieres preparar tú las herramientas, ejecuta `xcode-select --install` en Terminal si aún no tienes las herramientas de Apple. Cuando termine, puedes usar `brew install rust cmake ffmpeg` si utilizas Homebrew. Si tu gestor de archivos ha perdido el permiso de ejecución del lanzador, abre Terminal en la carpeta extraída y ejecuta `bash "./Abrir GlosSub.command"`.

## Linux

Abre la terminal en la carpeta extraída y ejecuta `bash "./Abrir GlosSub.command"`. Si el paquete incluye el ejecutable nativo `glossub`, el lanzador lo abre. Con el código fuente, instala Rust 1.95 o posterior, Cargo, CMake, Clang, libclang, un compilador C++ y pkg-config antes de ejecutarlo. En Debian o Ubuntu, además de Rust y Cargo, puedes usar `sudo apt install build-essential cmake clang libclang-dev pkg-config ffmpeg`.

## Primera generación

Para transcribir audio o vídeo necesitas FFmpeg y ffprobe. Al generar por primera vez, GlosSub descarga y verifica el modelo de Whisper seleccionado (por defecto, Q5 de 574 MB). Mantén abierta la pestaña mientras continúa la descarga. Si traduces subtítulos de texto, puedes trabajar sin esos pesos.

Configura tu propio proveedor de traducción en **Models & Settings**. Para usar tu suscripción de ChatGPT, instala la CLI oficial de Codex, inicia sesión con `codex login` y selecciona el modelo de Sol disponible en tu cuenta. El programa no incluye cuentas ni credenciales.

Si el puerto está ocupado, la consola ofrece otro. Para detener el servidor, pulsa Ctrl+C en la terminal.
