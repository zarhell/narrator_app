"""
ports.py — Contratos (Protocol) entre la aplicación y la infraestructura.

La capa de aplicación (app/application/use_cases/) depende solo de estas abstracciones,
nunca de las implementaciones concretas (DIP). Cada Protocol es intencionalmente
mínimo (ISP): expone solo lo que sus consumidores necesitan.
"""
from pathlib import Path
from typing import Callable, Optional, Protocol, runtime_checkable

from .scene_loader import Chapter, Scene

ProgressCallback = Callable[[int, int, str], None]


class SceneAnalysisError(Exception):
    """Error de dominio: el análisis de escenas no pudo completarse."""


class ChapterNotFoundError(Exception):
    """No existe un capítulo con ese número en scene_map.json."""


@runtime_checkable
class SceneRepository(Protocol):
    """Acceso a scene_map.json — fuente única de verdad (RF-06)."""

    scenes:   list[Scene]
    chapters: list[Chapter]

    def load(self) -> bool: ...

    def save(self, scenes: list[Scene]) -> None: ...

    def get_chapter(self, number: int) -> Optional[Chapter]: ...

    def get_scene(self, scene_id: int) -> Optional[Scene]: ...

    def missing_audio_references(self) -> list[str]: ...


@runtime_checkable
class SceneAnalyzer(Protocol):
    """Genera la metadata de escena a partir de una transcripción (RF-01)."""

    def analyze(self, text: str, on_progress: Optional[ProgressCallback] = None) -> list[Scene]: ...


@runtime_checkable
class ChapterExporterPort(Protocol):
    """Exporta un capítulo a un archivo navegable (RF-07)."""

    def export(self, chapter: Chapter) -> Path: ...


@runtime_checkable
class TextGenerator(Protocol):
    """Generación de texto con un modelo de lenguaje local, sea cual sea el backend.

    Neutral respecto de cómo corre el modelo: un servidor Ollama por HTTP o un
    .gguf cargado en proceso con llama.cpp cumplen el mismo contrato, así que
    el analizador y el normalizador no saben cuál tienen enfrente.

    `as_json` fuerza una respuesta JSON válida (análisis de escenas); en False
    devuelve texto libre (normalización a Markdown).
    """

    def generate(self, prompt: str, system: str, as_json: bool = True) -> str: ...
