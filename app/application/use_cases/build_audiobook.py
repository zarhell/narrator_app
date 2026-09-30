"""
build_audiobook.py — Caso de uso principal: guion → mp3 por capítulo.

Carga el guion, avisa qué audio del catálogo falta, sintetiza las voces que no
estén y exporta cada capítulo. Ya no analiza nada: el guion viene hecho de
`normalizar.py`, el único paso que necesita el modelo de lenguaje (RF-16).

No imprime: informa el avance por callbacks, para que la interfaz decida cómo
mostrarlo.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ...domain.guion import Scene
from ...domain.ports import ChapterNotFoundError, SceneRepository
from ...domain.prosody import PauseSettings
from ...domain.sound_duration import DEFAULT_CHARS_PER_SECOND
from ...infrastructure.sessions import Session
from ...infrastructure.synthesizer import Synthesizer
from .export_chapter import ExportChapterUseCase


class MissingGuionError(Exception):
    """No hay `guion.json` en la sesión: hay que correr `normalizar.py` primero."""


@dataclass
class AudiobookReport:
    session:       str = ""
    scenes:        int = 0
    synthesized:   int = 0
    reused_voices: int = 0
    failed_scenes: list[str] = field(default_factory=list)
    missing_audio: list[str] = field(default_factory=list)
    warnings:      list[str] = field(default_factory=list)
    exported:      list[Path] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.exported) and not self.failed_scenes


class BuildAudiobookUseCase:
    def __init__(self, repository: SceneRepository, synthesizer: Synthesizer,
                 export: ExportChapterUseCase, session: Session,
                 pauses: PauseSettings = PauseSettings(),
                 chars_per_second: float = DEFAULT_CHARS_PER_SECOND):
        self.repository = repository
        self.synthesizer = synthesizer
        self.export = export
        self.session = session
        # Para estimar cuánto dura cada escena y, con eso, cuánto tiene que
        # durar el .mp3 de cada código del catálogo (RF-23).
        self.pauses = pauses
        self.chars_per_second = chars_per_second

    def execute(self, on_step: Optional[Callable[[str], None]] = None,
                on_scene: Optional[Callable[[Scene, bool], None]] = None,
                chapter: Optional[int] = None) -> AudiobookReport:
        report = AudiobookReport(session=self.session.name)
        notify_step = on_step or (lambda _message: None)

        self._load_guion(report, notify_step)
        chapters = self._select_chapters(chapter)
        scenes = [scene for c in chapters for scene in c.scenes]

        report.scenes = len(scenes)
        # Antes de pedir el audio faltante, porque es lo que hace accionable el
        # pedido: el reporte muestra la duración que acaba de escribirse.
        self._annotate_durations(notify_step)
        report.missing_audio = self.repository.missing_audio_references()

        self._synthesize_pending(scenes, report, notify_step, on_scene)
        self._export(chapters, report, notify_step)
        return report

    # ── Pasos ─────────────────────────────────────────────────────────────────

    def _load_guion(self, report, notify_step) -> None:
        if not self.repository.load():
            raise MissingGuionError(
                f"La sesión '{self.session.name}' no tiene {self.session.guion.name}.\n"
                f"Generalo con: python normalizar.py \"<ruta del texto crudo>\""
            )

        notify_step(f"{self.session.guion.name}: {len(self.repository.scenes)} escenas "
                    f"/ {len(self.repository.chapters)} capítulos")

    def _annotate_durations(self, notify_step) -> None:
        """Escribe en el guion cuánto tiene que durar cada sonido (RF-23).

        Se recalcula sobre **todas** las escenas aunque se exporte un capítulo
        suelto: el catálogo es de la sesión entera, y anotarlo por capítulo
        dejaría los códigos de los otros con un número que no es el suyo.
        """
        changed = self.repository.annotate_sound_durations(
            self.pauses, self.chars_per_second)
        if changed:
            notify_step(f"Duración recomendada actualizada en {len(changed)} "
                        f"códigos del catálogo")

    def _select_chapters(self, number: Optional[int]) -> list:
        # 0 es "todos", igual que no pasar nada: es lo que uno escribe cuando el
        # parámetro ya está en la línea de comandos.
        if number is None or number == 0:
            return self.repository.chapters

        chapter = self.repository.get_chapter(number)
        if chapter is None:
            available = ", ".join(str(c.number) for c in self.repository.chapters)
            raise ChapterNotFoundError(
                f"El capítulo {number} no existe en esta sesión. Hay: {available}")
        return [chapter]

    def _synthesize_pending(self, scenes, report, notify_step, on_scene) -> None:
        pending = [s for s in scenes if not self.synthesizer.voice_file_exists(s)]
        report.reused_voices = len(scenes) - len(pending)

        if not pending:
            notify_step("Voces: todas las escenas ya estaban sintetizadas")
            return

        notify_step(f"Sintetizando {len(pending)} escenas "
                    f"({report.reused_voices} ya existían)...")

        def on_done(scene: Scene, result) -> None:
            if result.ok:
                report.synthesized += 1
            else:
                report.failed_scenes.append(f"escena {scene.scene_id}: {result.error}")
            if on_scene:
                on_scene(scene, result.ok)

        self.synthesizer.synthesize_batch(pending, force=False, on_done=on_done)

    def _export(self, chapters, report, notify_step) -> None:
        if report.failed_scenes:
            notify_step("Export omitido: hay escenas sin voz sintetizada")
            return

        notify_step(f"Exportando {len(chapters)} capítulos...")
        for chapter in chapters:
            report.exported.append(self.export.execute(chapter.number))
