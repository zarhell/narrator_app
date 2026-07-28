"""
export_chapter.py — Caso de uso: exportar un capítulo a mp3 navegable (RF-07).
"""
from pathlib import Path

from ...domain.ports import ChapterExporterPort, ChapterNotFoundError, SceneRepository


class ExportChapterUseCase:
    def __init__(self, repository: SceneRepository, exporter: ChapterExporterPort):
        self.repository = repository
        self.exporter = exporter

    def execute(self, chapter_number: int) -> Path:
        chapter = self.repository.get_chapter(chapter_number)
        if chapter is None:
            raise ChapterNotFoundError(f"Capítulo {chapter_number} no existe")
        return self.exporter.export(chapter)
