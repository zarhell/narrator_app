"""
normalizar.py — Prepara una transcripción cruda para el narrador.

Toma el texto tal como salió de la sesión y, con Ollama, genera un archivo
NUEVO dividido en capítulos y escenas, y enriquecido con descripción del
escenario (clima, olores, sonidos). El original nunca se modifica.

    python normalizar.py                        usa normalize_input de config.json
    python normalizar.py "context/text/sesion dnd 2.txt" o pasás la ruta directo

El resultado queda en una carpeta de sessions/, lista para:
    python narrator.py <nombre-de-la-sesion>
"""
import sys

try:
    import rich  # noqa: F401
except ImportError:
    print("Falta una dependencia. Ejecuta:")
    print("  pip install rich")
    sys.exit(1)

from app.interface.normalize_cli import run

if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else None))
