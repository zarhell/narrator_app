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

_CHANNEL_DIRS = {
    Channel.AMBIENT.value: AMBIENT_DIR,
    Channel.OST.value:     OST_DIR,
    Channel.FX.value:      FX_DIR,
}


class SceneMapRepository:
    """Implementa el Protocol SceneRepository (app/domain/ports.py)."""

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

    def missing_audio_references(self) -> list[str]:
        """
        Referencias de audio manual que apuntan a archivos inexistentes o vacíos.

        El usuario asigna ambiente/OST/FX editando `scene_map.json` a mano
        (RF-03/RF-06), así que un nombre mal escrito es el error más probable.
        Se reporta antes de sintetizar, para no descubrirlo recién al exportar.
        """
        problems: list[str] = []
        for scene in self.scenes:
            for channel, filename in self._audio_references(scene):
                path = _CHANNEL_DIRS[channel] / filename
                if not path.exists() or path.stat().st_size == 0:
                    problems.append(
                        f"escena {scene.scene_id} · {channel}: falta {filename}")
        return problems

    @staticmethod
    def _audio_references(scene: Scene) -> list[tuple[str, str]]:
        references = [
            (Channel.AMBIENT.value, scene.ambient_file),
            (Channel.OST.value,     scene.ost_file),
        ]
        references += [(Channel.FX.value, name) for name in scene.fx_files.values()]
        return [(channel, name) for channel, name in references if name]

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
