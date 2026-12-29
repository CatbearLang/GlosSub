@echo off
setlocal
cd /d "%~dp0"
set "app=glossub.exe"
if not exist "%app%" set "app=target\release\glossub.exe"
if not exist "%app%" (
    echo Esta carpeta contiene el codigo fuente. Para ejecutar GlosSub sin compilar,
    echo extrae el ZIP de Windows x64 y abre el lanzador que esta junto a glossub.exe.
    echo Para compilar desde el codigo fuente, consulta packaging\windows\README.md.
    pause
    exit /b 1
)
where.exe ffmpeg.exe >nul 2>nul && where.exe ffprobe.exe >nul 2>nul
if errorlevel 1 (
    echo Para transcribir audio necesitas FFmpeg y FFprobe. Los subtitulos de texto no los necesitan.
    where.exe winget.exe >nul 2>nul
    if not errorlevel 1 (
        choice /C SN /M "Instalar FFmpeg con winget"
        if not errorlevel 2 (
            winget install --id Gyan.FFmpeg --exact
            echo Vuelve a abrir el programa despues de instalar FFmpeg.
            pause
            exit /b
        )
    ) else (
        echo Instala FFmpeg y agrega su carpeta bin al PATH.
    )
)
"%~dp0%app%" serve --host 127.0.0.1 --open
if errorlevel 1 pause
