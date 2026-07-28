"""
narrator_service.py — Facade de aplicación (RNF-07, UC-INT-01).

Único objeto que la interfaz (ui.py) conoce: compone los 5 casos de uso y
sus dependencias de infraestructura. No implementa lógica de negocio propia,
solo delega — evita el "large orchestrator" que desaconseja Clean Architecture.
"""
from pathlib import Path
from typing import Callable, Optional

from ..infrastructure.audio_engine import AudioEngine
from ..infrastructure.chapter_exporter import ChapterExporter
from ..infrastructure.config import AppConfig
from ..infrastructure.engine_registry import EngineRegistry
from ..infrastructure.mpv_player import MpvPlayer
from ..infrastructure.ollama_client import HttpOllamaClient
from ..infrastructure.ollama_scene_analyzer import OllamaSceneAnalyzer
from ..infrastructure.playback_controller import PlaybackController
from ..domain.scene_loader import Chapter, Scene
from ..infrastructure.scene_map_repository import SceneMapRepository
from ..infrastructure.synthesizer import Synthesizer
from ..domain.tts_protocol import SynthesisResult
from .use_cases.analyze_transcript import AnalyzeTranscriptUseCase
from .use_cases.assign_scene_audio import AssignSceneAudioUseCase
from .use_cases.export_chapter import ExportChapterUseCase
from .use_cases.play_chapter import PlayChapterUseCase
from .use_cases.synthesize_chapter import SynthesizeChapterUseCase


class NarratorService:
    def __init__(
        self,
        repository: SceneMapRepository,
        analyze: AnalyzeTranscriptUseCase,
        assign_audio: AssignSceneAudioUseCase,
        synthesize_chapter: SynthesizeChapterUseCase,
        play_chapter: PlayChapterUseCase,
        export_chapter: ExportChapterUseCase,
        playback: PlaybackController,
    ):
        self.repository = repository
        self.playback = playback
        self._analyze = analyze
        self._assign_audio = assign_audio
        self._synthesize_chapter = synthesize_chapter
        self._play_chapter = play_chapter
        self._export_chapter = export_chapter

    @classmethod
    def build(cls, cfg: AppConfig) -> "NarratorService":
        """Composition root: conecta infraestructura real (Ollama, motores TTS,
        pygame/mpv, ffmpeg vía pydub) con los casos de uso."""
        repository = SceneMapRepository(cfg.scene_map_path)

        ollama_client = HttpOllamaClient(cfg.ollama_host, cfg.ollama_model)
        analyzer = OllamaSceneAnalyzer(ollama_client, cfg.analysis_chunk_chars)

        registry = EngineRegistry(cfg)
        synthesizer = Synthesizer(cfg, registry)

        pygame_engine = AudioEngine(cfg)
        mpv_player = MpvPlayer(cfg)
        playback = PlaybackController(cfg, pygame_engine, mpv_player)

        exporter = ChapterExporter(cfg)

        return cls(
            repository=repository,
            analyze=AnalyzeTranscriptUseCase(repository, analyzer),
            assign_audio=AssignSceneAudioUseCase(repository),
            synthesize_chapter=SynthesizeChapterUseCase(repository, synthesizer),
            play_chapter=PlayChapterUseCase(repository, playback),
            export_chapter=ExportChapterUseCase(repository, exporter),
            playback=playback,
        )

    # ── API pública (lo único que ui.py llama) ────────────────────────────────

    def analyze(self, text_path: str | Path,
                on_progress: Optional[Callable] = None) -> int:
        return self._analyze.execute(text_path, on_progress)

    def assign_audio(self, scene_id: int, channel: str, file_path: str | Path,
                      fx_code: str = "") -> Scene:
        return self._assign_audio.execute(scene_id, channel, file_path, fx_code)

    def synthesize_chapter(self, chapter_number: int, force: bool = False,
                            on_done: Optional[Callable] = None) -> list[SynthesisResult]:
        return self._synthesize_chapter.execute(chapter_number, force, on_done)

    def synthesize_scenes(self, scenes: list[Scene], force: bool = False,
                           on_done: Optional[Callable] = None) -> list[SynthesisResult]:
        """Sintetiza escenas sueltas (no todo un capítulo) — ej. re-síntesis puntual."""
        return self._synthesize_chapter.synthesizer.synthesize_batch(scenes, force, on_done)

    def voice_file_exists(self, scene: Scene) -> bool:
        return self._synthesize_chapter.synthesizer.voice_file_exists(scene)

    def engine_availability(self) -> dict[str, bool]:
        return self._synthesize_chapter.synthesizer.engine_availability()

    def play_chapter(self, chapter_number: int) -> Chapter:
        return self._play_chapter.execute(chapter_number)

    def export_chapter(self, chapter_number: int) -> Path:
        return self._export_chapter.execute(chapter_number)
