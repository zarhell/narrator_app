"""
normalize_transcript.py — Caso de uso: transcripción cruda → `guion.json`.

Escribe siempre un archivo **nuevo**: el crudo del usuario es su registro de la
partida. Si el destino ya existe, falla en vez de sobrescribir.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from ...domain.ports import SceneAnalysisError
from ...infrastructure.guion_repository import GuionRepository
from ...infrastructure.sessions import GUION_FILENAME, read_transcript
from ...infrastructure.transcript_normalizer import (
    NormalizationReport, OllamaTranscriptNormalizer,
)


class NormalizationTargetExists(Exception):
    """El guion ya existe: no se pisa sin querer."""


@dataclass
class NormalizationResult:
    source: Path
    target: Path
    report: NormalizationReport


class NormalizeTranscriptUseCase:
    def __init__(self, normalizer: OllamaTranscriptNormalizer):
        self.normalizer = normalizer

    def execute(self, source: Path, output_dir: Path,
                on_progress: Optional[Callable[[int, int], None]] = None,
                overwrite: bool = False) -> NormalizationResult:
        if not source.exists():
            raise FileNotFoundError(f"No existe la transcripción a normalizar: {source}")

        name = _slug(source.stem)
        target = Path(output_dir) / name / GUION_FILENAME
        if target.exists() and not overwrite:
            raise NormalizationTargetExists(
                f"Ya existe {target}. Borralo o renombralo si querés regenerarlo."
            )

        text = read_transcript(source)
        guion, report = self.normalizer.normalize(text, on_progress)

        guion.session = name
        guion.source = str(source)
        GuionRepository(target).save(guion)

        if report.failed_fragment is not None:
            raise SceneAnalysisError(
                f"El modelo devolvió un JSON inválido en el fragmento {report.failed_fragment} "
                f"(tras reintentar).\nSe guardó el guion parcial ({report.completed_fragments}/{report.fragments} "
                f"fragmentos completados, {report.scenes} escenas) en {target}."
            )

        return NormalizationResult(source=source, target=target, report=report)


def _slug(raw: str) -> str:
    cleaned = "".join(c if c.isalnum() else "-" for c in raw.lower())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-") or "sesion"
