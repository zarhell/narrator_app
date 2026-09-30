"""fx_resolver.py — Cues de FX de una escena → archivos con su instante."""
from pathlib import Path

from ..domain.fx_cues import build_narration, estimate_cue_times
from ..domain.guion import Scene
from .config import FX_DIR
from .logging_util import event


def resolve_fx_cues(scene: Scene, duration_ms: int) -> list[tuple[Path, int]]:
    """[(archivo de FX, milisegundos desde el inicio)].

    Un código sin `.mp3` asignado no rompe el export, pero tampoco desaparece
    en silencio: se descarta con un evento observable.
    """
    narration = build_narration(scene.raw_text)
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
