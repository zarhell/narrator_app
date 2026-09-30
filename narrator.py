"""
narrator.py — Narrador Cinematográfico Local

Genera el audiolibro de cada sesión a partir de su guion.json: sintetiza las
voces que falten, mezcla voz + ambiente + OST + FX y exporta un .mp3 navegable
por capítulo en output/<sesión>/chapters/.

El guion lo produce `python normalizar.py`; acá ya no interviene el modelo de
lenguaje. No es interactivo: se ejecuta y termina.

    python narrator.py                            → todas las sesiones
    python narrator.py 01-la-caida                → solo esa sesión
    python narrator.py 01-la-caida --capitulo 3   → solo ese capítulo
    python narrator.py 01-la-caida --capitulo 0   → todos los capítulos
    python narrator.py 01-la-caida --escena 5     → solo esa voz, para probarla
"""
import sys

# La consola de Windows suele venir en cp1252, y ahí `rich` revienta al escribir
# un "→" del propio encabezado: un traceback antes de hacer nada.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError, ValueError):
        pass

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
    sys.exit(run(sys.argv[1:]))
