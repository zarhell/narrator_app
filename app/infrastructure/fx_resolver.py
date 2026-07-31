"""
fx_resolver.py — Resuelve las cues de FX de una escena a archivos + instantes.

Lo usa `ChapterExporter` para incrustar cada efecto en el mp3 final, en el
punto del texto donde el usuario escribió su tag `[FX:codigo]`.
"""
from pathlib import Path

from ..domain.fx_cues import build_narration, estimate_cue_times
from ..domain.scene_loader import Scene
from .config import FX_DIR
from .logging_util import event


def resolve_fx_cues(scene: Scene, duration_ms: int) -> list[tuple[Path, int]]:
    """
    Devuelve [(archivo de FX, milisegundos desde el inicio)] para la escena.

    Las cues cuyo código no está en `scene.fx_files`, o cuyo archivo no existe
    en `sounds/fx/`, se descartan con un evento observable: un tag mal escrito
    no debe romper la reproducción, pero tampoco desaparecer en silencio.
    """
    narration = build_narration(scene.ambient_intro_description, scene.original_text)
    if not narration.cues:
        return []

    resolved: list[tuple[Path, int]] = []
    for code, offset_ms in estimate_cue_times(narration, duration_ms):
        filename = scene.fx_files.get(code)
        if not filename:
            event("fx.unknown_code", level="warning",
                  scene_id=scene.scene_id, code=code)
            continue

        fx_path = FX_DIR / filename
        if not fx_path.exists():
            event("fx.missing_file", level="warning",
                  scene_id=scene.scene_id, code=code, file=filename)
            continue

        resolved.append((fx_path, offset_ms))

    return resolved
