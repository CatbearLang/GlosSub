# GlosSub para Windows x64

Extrae la carpeta completa y abre **Abrir GlosSub.cmd**. También puedes ejecutar `glossub.exe`. El puerto habitual es 3456. Si está ocupado, la consola propone uno libre. Confirma con S. Solo se vuelve a abrir una instancia si coinciden la copia del programa y su carpeta de datos. Mantén la consola abierta mientras trabajas. Para detener el servidor, pulsa Ctrl+C en la consola.

## Primera traducción

1. Para audio y vídeo, el lanzador comprueba FFmpeg y FFprobe. Si faltan, acepta su instalación con winget o instálalos y añade su carpeta bin al PATH. Vuelve a abrir GlosSub.
2. Abre **Models & Settings** y elige un proveedor de traducción. Para usar tu suscripción de ChatGPT, instala la CLI oficial de Codex, ejecuta `codex login` y selecciona **OpenAI Codex CLI**. Con Node.js y npm puedes instalarla con `npm install -g @openai/codex@latest`.
3. Elige un modelo disponible en tu cuenta. Para usar Sol, selecciona la versión de Sol que aparezca en tu catálogo. Puedes probar la conexión desde los ajustes.
4. Al generar subtítulos desde audio o vídeo, GlosSub descarga automáticamente el modelo elegido, comprueba su SHA-256 y continúa. El predeterminado es `large-v3-turbo-q5_0` (574 MB). Mantén la pestaña abierta. Se guarda en la carpeta local de datos para reutilizarlo. Para descargarlo antes, pulsa **Download** en el asistente. Traducir SRT, VTT o ASS no descarga ningún modelo.
5. Elige el archivo, el idioma de origen y el idioma de destino. Genera los subtítulos y revísalos en el reproductor.

Esta compilación usa la CPU para transcribir localmente. El proveedor de traducción recibe texto y contexto, que pueden incluir el título o nombre del archivo. Si quieres conservar todo el contenido en el equipo, elige un proveedor local y comprueba su dirección.

## Datos locales

Cada usuario configura su propia cuenta. La distribución no incluye sesiones, credenciales, archivos multimedia ni historial. GlosSub guarda los ajustes, el historial y las exportaciones en `%LOCALAPPDATA%\glossub` o en la carpeta indicada por `GLOSSUB_HOME`. Guarda esa carpeta fuera de los archivos que compartas.

Para diagnosticar la instalación, ejecuta `.\glossub.exe doctor` en PowerShell desde esta carpeta. Revisa las rutas y los identificadores de cuenta antes de compartir los resultados.

## Recuperación

- En **Models & Settings → Whisper Models**, usa **Resume** si se interrumpió la descarga, **Repair** si el archivo falló la verificación o **Set default** para cambiar de modelo. Las descargas continúan mientras el servidor siga abierto.
- Si falla un trabajo, corrige el problema indicado, conserva el archivo original y pulsa **Retry** desde la biblioteca. Se reutilizan las ventanas de voz completas del motor integrado y los lotes de traducción guardados. Una ventana o un lote a medias puede repetirse.
- Para ejecutar dos copias a la vez, abre PowerShell en la segunda carpeta y usa un directorio de datos distinto. Cierra versiones anteriores que compartan los mismos datos antes de actualizar.

```powershell
$env:GLOSSUB_HOME = Join-Path $env:LOCALAPPDATA 'glossub-pruebas'
.\glossub.exe serve --port 0 --open
```

El [modelo Q5](https://huggingface.co/ggerganov/whisper.cpp/blob/main/ggml-large-v3-turbo-q5_0.bin) se descarga desde Hugging Face y está bajo la [licencia MIT de OpenAI](https://github.com/openai/whisper/blob/main/LICENSE).
