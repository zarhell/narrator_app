"""ports.py — Contratos (Protocol) entre la aplicación y la infraestructura."""
from pathlib import Path
from typing import Callable, Optional, Protocol, runtime_checkable

from .guion import Chapter, Guion, Scene
from .prosody import PauseSettings

ProgressCallback = Callable[[int, int, str], None]


class SceneAnalysisError(Exception):
    """El modelo no pudo producir un guion utilizable."""


class TruncatedResponseError(SceneAnalysisError):
    """La respuesta salió cortada por falta de tokens.

    Se arregla al revés que un JSON malformado: el modelo no falló, escribió de
    más para el presupuesto dado. Mover `llm_num_predict` o
    `normalize_chunk_chars`, no cambiar de modelo.
    """


class ChapterNotFoundError(Exception):
    """No existe un capítulo con ese número en el guion."""


class SceneNotFoundError(Exception):
    """No existe una escena con ese `scene_id` en el guion."""


@runtime_checkable
class SceneRepository(Protocol):
    scenes:   list[Scene]
    chapters: list[Chapter]

    def load(self) -> bool: ...

    def save(self, guion: Guion) -> None: ...

    def get_chapter(self, number: int) -> Optional[Chapter]: ...

    def get_scene(self, scene_id: int) -> Optional[Scene]: ...

    def missing_audio_references(self) -> list[str]: ...

    def annotate_sound_durations(self, settings: PauseSettings,
                                 chars_per_second: float) -> list[str]: ...


@runtime_checkable
class TranscriptNormalizer(Protocol):
    def normalize(self, text: str,
                  on_progress: Optional[Callable[[int, int], None]] = None): ...


@runtime_checkable
class ChapterExporterPort(Protocol):
    def export(self, chapter: Chapter) -> Path: ...


@runtime_checkable
class ScenePreviewPort(Protocol):
    """Mezclar una escena suelta, para el ciclo corto de `--escena`.

    Aparte de `ChapterExporterPort` y no un método más suyo (ISP): quien exporta
    capítulos no necesita esto, y el caso de uso del preview no necesita saber
    exportar capítulos. Que hoy los cumpla la misma clase es un detalle de
    infraestructura.
    """

    def export_scene(self, scene: Scene) -> Path: ...

    def scene_sounds(self, scene: Scene) -> tuple[str, ...]: ...


@runtime_checkable
class TextGenerator(Protocol):
    """Generación de texto, sea Ollama por HTTP o un .gguf cargado en proceso.

    `schema` restringe la forma de la respuesta, no solo su sintaxis: con JSON
    libre el modelo devuelve `{}` en 2 de cada 5 llamadas (BUG-A-04), y un
    esquema con `required` vuelve esa salida inalcanzable. Cada backend lo
    traduce a lo suyo (`format` en Ollama, `response_format` en llama.cpp).
    """

    def generate(self, prompt: str, system: str, as_json: bool = True,
                 schema: Optional[dict] = None) -> str: ...
