"""
build_audiobook.py — Caso de uso principal: transcripción → mp3 por capítulo.

Es el flujo completo que corre el ejecutable para una sesión, sin interacción:
analiza el texto si todavía no hay `scene_map.json`, avisa si alguna referencia
de audio manual apunta a un archivo que no existe, sintetiza las voces que
falten y exporta cada capítulo.

No imprime nada: informa el avance por callbacks para que la interfaz decida
cómo mostrarlo (Clean Architecture — la aplicación no conoce la presentación).
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ...domain.ports import SceneRepository
from ...domain.scene_loader import Scene
from ...infrastructure.sessions import Session, read_transcript
from ...infrastructure.synthesizer import Synthesizer
from .analyze_transcript import AnalyzeTranscriptUseCase
from .export_chapter import ExportChapterUseCase

_HEADING_RE = re.compile(r"^#{2,3}\s+\S", re.MULTILINE)

_SIN_ESTRUCTURA = (
    "el texto no tiene encabezados '## capítulo' / '### escena': los capítulos "
    "se van a partir en bloques arbitrarios. Normalizá el texto con esos "
    "encabezados para obtener los capítulos reales."
)


class MissingTranscriptError(Exception):
    """No hay scene_map.json ni un texto que analizar para generarlo."""


@dataclass
class AudiobookReport:
    """Qué hizo el pipeline, para que la interfaz lo resuma al final."""
    session:          str = ""
    analyzed_scenes:  int = 0
    synthesized:      int = 0
    reused_voices:    int = 0
    failed_scenes:    list[str] = field(default_factory=list)
    missing_audio:    list[str] = field(default_factory=list)
    warnings:         list[str] = field(default_factory=list)
    exported:         list[Path] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.exported) and not self.failed_scenes


class BuildAudiobookUseCase:
    def __init__(self, repository: SceneRepository, analyze: AnalyzeTranscriptUseCase,
                 synthesizer: Synthesizer, export: ExportChapterUseCase,
                 session: Session):
        self.repository = repository
        self.analyze = analyze
        self.synthesizer = synthesizer
        self.export = export
        self.session = session

    def execute(self, on_step: Optional[Callable[[str], None]] = None,
                on_scene: Optional[Callable[[Scene, bool], None]] = None) -> AudiobookReport:
        report = AudiobookReport(session=self.session.name)
        notify_step = on_step or (lambda _message: None)

        self._ensure_scene_map(report, notify_step)
        report.missing_audio = self.repository.missing_audio_references()

        self._synthesize_pending(report, notify_step, on_scene)
        self._export_chapters(report, notify_step)
        return report

    # ── Pasos ─────────────────────────────────────────────────────────────────

    def _ensure_scene_map(self, report, notify_step) -> None:
        if self.repository.load():
            notify_step(f"scene_map.json: {len(self.repository.scenes)} escenas "
                        f"/ {len(self.repository.chapters)} capítulos")
            return

        transcript = self.session.transcript
        if not transcript.exists():
            raise MissingTranscriptError(
                f"La sesión '{self.session.name}' no tiene transcripción en "
                f"{transcript.parent}: poné ahí el .md/.txt de la sesión."
            )

        text = read_transcript(transcript)
        if not _HEADING_RE.search(text):
            report.warnings.append(f"{transcript.name}: {_SIN_ESTRUCTURA}")

        notify_step(f"Analizando {transcript.name} con Ollama...")
        report.analyzed_scenes = self.analyze.execute(transcript)
        self.repository.load()

    def _synthesize_pending(self, report, notify_step, on_scene) -> None:
        pending = [s for s in self.repository.scenes
                   if not self.synthesizer.voice_file_exists(s)]
        report.reused_voices = len(self.repository.scenes) - len(pending)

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

    def _export_chapters(self, report, notify_step) -> None:
        if report.failed_scenes:
            notify_step("Export omitido: hay escenas sin voz sintetizada")
            return

        chapters = self.repository.chapters
        notify_step(f"Exportando {len(chapters)} capítulos...")
        for chapter in chapters:
            report.exported.append(self.export.execute(chapter.number))
