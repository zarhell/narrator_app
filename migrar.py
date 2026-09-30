"""
migrar.py — Saca la prosa del `guion.json` a un `.md` por escena (RF-21).

Script de un solo uso: cuando todas las sesiones estén migradas, borralo. Solo
hace falta para guiones viejos — `normalizar.py` ya escribe el formato partido.

Medido sobre una sesión real, el 82% del `guion.json` era prosa entre comillas
JSON. Sacándola, el mapa se lee de un vistazo y el texto se edita como texto.

No toca el catálogo `sounds` ni las emociones, y una escena que ya tenga
`text_file` se saltea: correrlo dos veces es inofensivo.

    python migrar.py                → todas las sesiones
    python migrar.py sesion-dnd-1   → solo esa
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.domain.guion import generate_text_filename

SESSIONS_DIR = Path(__file__).parent / "sessions"
PARAGRAPH_SEPARATOR = "\n\n"


def migrate(directory: Path) -> bool:
    guion_path = directory / "guion.json"
    if not guion_path.exists():
        print(f"  {directory.name}: sin guion.json, nada que migrar")
        return False

    raw = json.loads(guion_path.read_text(encoding="utf-8"))
    scenes = raw.get("scenes")
    if not isinstance(scenes, list):
        print(f"  {directory.name}: el guion no tiene escenas, se saltea")
        return False

    antes = len(guion_path.read_text(encoding="utf-8"))
    escritos = 0

    for index, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict) or scene.get("text_file"):
            continue                      # ya migrada

        paragraphs = _paragraphs(scene.get("text"))
        if not paragraphs:
            continue

        scene_id = int(scene.get("scene_id") or index)
        reference = generate_text_filename(scene_id)
        destination = directory / reference
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(PARAGRAPH_SEPARATOR.join(paragraphs) + "\n",
                               encoding="utf-8")

        scene.pop("text", None)
        scene["text_file"] = reference
        escritos += 1

    if not escritos:
        print(f"  {directory.name}: ya estaba migrada")
        return False

    _write_atomic(guion_path, json.dumps(raw, ensure_ascii=False, indent=2))
    despues = len(guion_path.read_text(encoding="utf-8"))

    sonidos = len(raw.get("sounds") or {})
    print(f"  {directory.name}: {escritos} escenas → texto/, "
          f"guion.json {antes:,} → {despues:,} chars "
          f"({100 - despues * 100 // max(antes, 1)}% menos), {sonidos} sonidos intactos")
    return True


def _paragraphs(raw) -> list[str]:
    if isinstance(raw, str):
        return [p.strip() for p in raw.split("\n") if p.strip()]
    if isinstance(raw, list):
        return [str(p).strip() for p in raw if str(p).strip()]
    return []


def _write_atomic(path: Path, content: str) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def main(name: str | None) -> int:
    if not SESSIONS_DIR.exists():
        print(f"No existe {SESSIONS_DIR}")
        return 1

    directories = ([SESSIONS_DIR / name] if name
                   else sorted(d for d in SESSIONS_DIR.iterdir() if d.is_dir()))

    if name and not directories[0].is_dir():
        print(f"No existe la sesión '{name}'")
        return 1

    print(f"Sacando la prosa del guion a texto/ en {SESSIONS_DIR}\n")
    migradas = sum(1 for d in directories if migrate(d))
    print(f"\n{migradas} sesiones migradas.")
    if migradas:
        print("El guion.json quedó como mapa; la prosa se edita en texto/escena-NNN.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
