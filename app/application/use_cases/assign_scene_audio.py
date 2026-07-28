"""
assign_scene_audio.py — Caso de uso: asignar audio manual a una escena (RF-03/RF-06).
"""
from pathlib import Path

from ...domain.ports import SceneRepository
from ...domain.scene_loader import Scene


class AssignSceneAudioUseCase:
    def __init__(self, repository: SceneRepository):
        self.repository = repository

    def execute(self, scene_id: int, channel: str, file_path: str | Path,
                fx_code: str = "") -> Scene:
        return self.repository.assign_audio(scene_id, channel, Path(file_path), fx_code)
