"""
narrator.py — Narrador Cinematográfico Local
Punto de entrada principal. Ejecutar con: python narrator.py
"""
import sys
import os

# Verificar dependencias antes de importar
REQUIRED = ["rich", "pygame", "anthropic", "azure.cognitiveservices.speech", "pydub"]
missing = []
for pkg in REQUIRED:
    try:
        __import__(pkg.replace(".", "_") if "." in pkg else pkg)
    except ImportError:
        missing.append(pkg)

if missing:
    print("Faltan dependencias. Ejecuta:")
    print(f"  pip install {' '.join(missing).replace('azure.cognitiveservices.speech', 'azure-cognitiveservices-speech')}")
    sys.exit(1)

from app.ui import NarratorApp

if __name__ == "__main__":
    app = NarratorApp()
    app.run()
