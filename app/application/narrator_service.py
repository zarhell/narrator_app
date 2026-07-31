"""
narrator_service.py — Facade de aplicación (RNF-07).

Único objeto que la interfaz conoce: compone los casos de uso y sus
dependencias de infraestructura. No implementa lógica de negocio propia,
solo delega — evita el "large orchestrator" que desaconseja Clean Architecture.
"""
from typing import Callable, Optional

from ..infrastructure.chapter_exporter import ChapterExporter
from ..infrastructure.config import AppConfig
from ..infrastructure.engine_registry import EngineRegistry
from ..infrastructure.llm import build_text_generator
from ..infrastructure.ollama_scene_analyzer import OllamaSceneAnalyzer
from ..infrastructure.scene_map_repository import SceneMapRepository
from ..infrastructure.sessions import Session
from ..infrastructure.synthesizer import Synthesizer
from ..domain.scene_loader import Scene
from .use_cases.analyze_transcript import AnalyzeTranscriptUseCase
from .use_cases.build_audiobook import AudiobookReport, BuildAudiobookUseCase
from .use_cases.export_chapter import ExportChapterUseCase


class NarratorService:
    def __init__(self, build_audiobook: BuildAudiobookUseCase,
                 synthesizer: Synthesizer):
        self._build_audiobook = build_audiobook
        self._synthesizer = synthesizer

    @classmethod
    def build(cls, cfg: AppConfig, session: Session) -> "NarratorService":
        """Composition root: conecta la infraestructura real (el LLM local, los
        motores TTS, ffmpeg vía pydub) con los casos de uso, para una sesión
        concreta.

        Todas las rutas salen de la sesión, así que dos sesiones con los mismos
        scene_id nunca se pisan los archivos generados."""
        repository = SceneMapRepository(session.scene_map)

        analyzer = OllamaSceneAnalyzer(build_text_generator(cfg), cfg.analysis_chunk_chars)
        synthesizer = Synthesizer(cfg, EngineRegistry(cfg), session.voice_dir)
        exporter = ChapterExporter(cfg, session.voice_dir, session.chapters_dir)

        analyze = AnalyzeTranscriptUseCase(repository, analyzer)
        export_chapter = ExportChapterUseCase(repository, exporter)

        return cls(
            build_audiobook=BuildAudiobookUseCase(
                repository, analyze, synthesizer, export_chapter, session),
            synthesizer=synthesizer,
        )

    # ── API pública ───────────────────────────────────────────────────────────

    def build_audiobook(self, on_step: Optional[Callable[[str], None]] = None,
                        on_scene: Optional[Callable[[Scene, bool], None]] = None
                        ) -> AudiobookReport:
        """Flujo completo de la sesión: analizar (si hace falta) → sintetizar → exportar."""
        return self._build_audiobook.execute(on_step, on_scene)

    def engine_availability(self) -> dict[str, bool]:
        return self._synthesizer.engine_availability()
