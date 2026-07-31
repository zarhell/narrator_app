"""
narrator.py — Narrador Cinematográfico Local

Genera el audiolibro completo de cada sesión: analiza el texto (si todavía no
hay scene_map.json), sintetiza las voces que falten y exporta un .mp3 navegable
por capítulo en output/<sesión>/chapters/.

No es interactivo: se ejecuta y termina.
    python narrator.py                 → todas las sesiones de sessions/
    python narrator.py 01-la-caida     → solo esa sesión
"""
import sys

REQUIRED = {"rich": "rich", "pydub": "pydub"}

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

from app.interface.cli import run

if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else None))
