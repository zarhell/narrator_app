"""
normalizar.py — Transcripción cruda → guion.json. El original nunca se toca.

    python normalizar.py                                   usa normalize_input
    python normalizar.py "context/text/sesion dnd 2.txt"   o la ruta directo

Las rutas con espacios conviene entrecomillarlas, pero si te olvidás también
funciona. El resultado queda en sessions/, listo para `python narrator.py`.
"""
import sys

# La consola de Windows suele venir en cp1252, y ahí `rich` revienta al escribir
# un "→" del propio encabezado: un traceback antes de hacer nada.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError, ValueError):
        pass

try:
    import rich  # noqa: F401
except ImportError:
    print("Falta una dependencia. Ejecuta:")
    print("  pip install rich")
    sys.exit(1)

from app.interface.normalize_cli import run

if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
