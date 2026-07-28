"""
synthesize_chapter.py — Caso de uso: sintetizar la voz de un capítulo (RF-02/RF-05).
"""
from typing import Callable, Optional

from ...domain.ports import ChapterNotFoundError, SceneRepository
from ...infrastructure.synthesizer import Synthesizer
from ...domain.tts_protocol import SynthesisResult


class SynthesizeChapterUseCase:
    def __init__(self, repository: SceneRepository, synthesizer: Synthesizer):
        self.repository = repository
        self.synthesizer = synthesizer

    def execute(self, chapter_number: int, force: bool = False,
                on_done: Optional[Callable] = None) -> list[SynthesisResult]:
        chapter = self.repository.get_chapter(chapter_number)
        if chapter is None:
            raise ChapterNotFoundError(f"Capítulo {chapter_number} no existe")
        return self.synthesizer.synthesize_batch(chapter.scenes, force=force, on_done=on_done)
