"""
narrator_service.py — Facade de aplicación (RNF-07).

Único objeto que la interfaz conoce: compone los casos de uso y sus
dependencias. No implementa lógica propia, solo delega.
"""
from typing import Callable, Optional

from ..domain.guion import Scene
from ..infrastructure.chapter_exporter import ChapterExporter
from ..infrastructure.config import AppConfig, pause_settings
from ..infrastructure.engine_registry import EngineRegistry
from ..infrastructure.guion_repository import GuionRepository
from ..infrastructure.sessions import Session
from ..infrastructure.synthesizer import Synthesizer
from .use_cases.build_audiobook import AudiobookReport, BuildAudiobookUseCase
from .use_cases.export_chapter import ExportChapterUseCase
from .use_cases.preview_scene import PreviewReport, PreviewSceneUseCase


class NarratorService:
    def __init__(self, build_audiobook: BuildAudiobookUseCase,
                 preview_scene: PreviewSceneUseCase,
                 synthesizer: Synthesizer):
        self._build_audiobook = build_audiobook
        self._preview_scene = preview_scene
        self._synthesizer = synthesizer

    @classmethod
    def build(cls, cfg: AppConfig, session: Session) -> "NarratorService":
        """Composition root: conecta la infraestructura real con los casos de
        uso, para una sesión concreta. Todas las rutas salen de la sesión, así
        que dos sesiones con los mismos scene_id nunca se pisan los archivos.
        El modelo de lenguaje no aparece acá: lo usa `normalizar.py` (RF-16)."""
        repository = GuionRepository(session.guion)
        synthesizer = Synthesizer(cfg, EngineRegistry(cfg), session.voice_dir)
        # El mismo exporter para el capítulo y para la escena suelta: así el
        # preview de `--escena` suena exactamente como va a sonar el capítulo.
        exporter = ChapterExporter(cfg, session.voice_dir, session.chapters_dir,
                                   preview_dir=session.preview_dir)

        return cls(
            build_audiobook=BuildAudiobookUseCase(
                repository, synthesizer, ExportChapterUseCase(repository, exporter),
                session,
                pauses=pause_settings(cfg),
                chars_per_second=cfg.narration_chars_per_second),
            preview_scene=PreviewSceneUseCase(repository, synthesizer, session,
                                              exporter=exporter),
            synthesizer=synthesizer,
        )

    # ── API pública ───────────────────────────────────────────────────────────

    def build_audiobook(self, on_step: Optional[Callable[[str], None]] = None,
                        on_scene: Optional[Callable[[Scene, bool], None]] = None,
                        chapter: Optional[int] = None) -> AudiobookReport:
        """Cargar el guion → sintetizar → exportar. Con `chapter` se procesa uno
        solo, que es como se itera sin rehacer la sesión entera."""
        return self._build_audiobook.execute(on_step, on_scene, chapter)

    def preview_scene(self, scene_id: int, force: bool = True) -> PreviewReport:
        """Una escena sola, sintetizada y mezclada con su ambiente, OST y FX.
        Re-sintetiza aunque el mp3 ya exista y no toca los capítulos."""
        return self._preview_scene.execute(scene_id, force=force)

    def engine_availability(self) -> dict[str, bool]:
        return self._synthesizer.engine_availability()
