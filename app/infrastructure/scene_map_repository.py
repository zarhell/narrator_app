"""
scene_map_repository.py — Único punto de lectura/escritura de scene_map.json.

scene_map.json es la fuente única de verdad (RF-06): las asignaciones de
audio manual (ambiente/OST/FX, RF-03) viven acá, no en un archivo aparte.
Escritura atómica (tmp + os.replace()), mismo patrón que yt_cache.py usaba.
"""
import json
import os
import threading
from pathlib import Path
from typing import Optional

from .config import AMBIENT_DIR, OST_DIR, FX_DIR
from ..domain.enums import Channel
from ..domain.scene_loader import Chapter, Scene, SceneLoader

_FX_CHANNEL = "fx"

_CHANNEL_DIRS = {
    Channel.AMBIENT.value: AMBIENT_DIR,
    Channel.OST.value:     OST_DIR,
    _FX_CHANNEL:           FX_DIR,
}


class SceneMapRepository:
    """Implementa el Protocol SceneRepository (app/ports.py)."""

    def __init__(self, scene_map_path: str | Path):
        self._loader = SceneLoader(scene_map_path)
        self.path = self._loader.path
        self._lock = threading.Lock()

    def load(self) -> bool:
        return self._loader.load()

    @property
    def scenes(self) -> list[Scene]:
        return self._loader.scenes

    @property
    def chapters(self) -> list[Chapter]:
        return self._loader.chapters

    def get_chapter(self, number: int) -> Optional[Chapter]:
        return self._loader.get_chapter(number)

    def get_scene(self, scene_id: int) -> Optional[Scene]:
        return self._loader.get_scene(scene_id)

    def save(self, scenes: list[Scene]) -> None:
        payload = [self._to_dict(scene) for scene in scenes]
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
        self._loader.load()

    def assign_audio(self, scene_id: int, channel: str, file_path: Path,
                      fx_code: str = "") -> Scene:
        """Valida que el archivo exista bajo sounds/<channel>/ y lo persiste (RF-03/RF-06)."""
        scene = self.get_scene(scene_id)
        if scene is None:
            raise ValueError(f"Escena {scene_id} no existe en {self.path}")

        directory = _CHANNEL_DIRS.get(channel)
        if directory is None:
            raise ValueError(f"Canal de audio desconocido: {channel}")

        resolved = file_path if file_path.is_absolute() else directory / file_path
        if not resolved.exists() or resolved.stat().st_size == 0:
            raise FileNotFoundError(
                f"No existe (o está vacío) el archivo de audio: {resolved}")

        if channel == Channel.AMBIENT.value:
            scene.ambient_file = resolved.name
        elif channel == Channel.OST.value:
            scene.ost_file = resolved.name
        else:
            scene.fx_files[fx_code or resolved.stem] = resolved.name

        self.save(self.scenes)
        return scene

    def _to_dict(self, scene: Scene) -> dict:
        return {
            "scene_id":                  scene.scene_id,
            "title":                     scene.title,
            "location":                  scene.location,
            "time_of_day":               scene.time_of_day,
            "weather":                   scene.weather,
            "atmosphere":                scene.atmosphere,
            "emotion":                   scene.emotion,
            "emotion_intensity":         scene.emotion_intensity,
            "ambient_file":              scene.ambient_file,
            "ost_file":                  scene.ost_file,
            "fx_files":                  scene.fx_files,
            "ambient_intro_description": scene.ambient_intro_description,
            "original_text":             scene.original_text,
            "dialogue_tags":             scene.dialogue_tags,
        }
