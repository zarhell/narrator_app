"""
play_chapter.py — Caso de uso: reproducir un capítulo interactivamente (RF-04).
"""
from ...infrastructure.playback_controller import PlaybackController
from ...domain.ports import ChapterNotFoundError, SceneRepository
from ...domain.scene_loader import Chapter


class PlayChapterUseCase:
    def __init__(self, repository: SceneRepository, playback: PlaybackController):
        self.repository = repository
        self.playback = playback

    def execute(self, chapter_number: int) -> Chapter:
        chapter = self.repository.get_chapter(chapter_number)
        if chapter is None:
            raise ChapterNotFoundError(f"Capítulo {chapter_number} no existe")
        self.playback.start_chapter(chapter)
        return chapter
