@echo off
chcp 65001 >nul
title Narrador Cinematografico

echo.
echo  Verificando entorno Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo  ERROR: Python no encontrado. Instala Python 3.11+ desde python.org
    pause
    exit /b 1
)

if not exist ".venv" (
    echo  Creando entorno virtual...
    python -m venv .venv
)

echo  Activando entorno virtual...
call .venv\Scripts\activate.bat

echo  Instalando / verificando dependencias...
pip install -r requirements.txt --quiet

echo  Verificando ffmpeg...
ffmpeg -version >nul 2>&1
if errorlevel 1 (
    echo  ERROR: ffmpeg no encontrado en PATH.
    echo  Descargalo en https://ffmpeg.org/download.html y agrega la carpeta al PATH.
    echo  Sin ffmpeg no se puede mezclar ni exportar el audio.
    echo.
    pause
    exit /b 1
)

echo  Generando audiolibro...
echo.
python narrator.py

pause
