"""
narrator.py — Narrador Cinematográfico Local
Punto de entrada principal. Ejecutar con: python narrator.py
"""
import sys
import os

# Verificar dependencias antes de importar
REQUIRED = {
    "rich": "rich", "pygame": "pygame", "pydub": "pydub",
}
missing = []
for module_name, pip_name in REQUIRED.items():
    try:
        __import__(module_name)
    except ImportError:
        missing.append(pip_name)

if missing:
    print("Faltan dependencias. Ejecuta:")
    print(f"  pip install {' '.join(missing)}")
    sys.exit(1)

from app.interface.ui import NarratorApp

if __name__ == "__main__":
    app = NarratorApp()
    app.run()
