"""
normalize_transcript.py — Caso de uso: transcripción cruda → normalizada y enriquecida (RF-12).

Escribe siempre un archivo **nuevo**: el crudo del usuario es su registro de la
partida y no se toca. Si el destino ya existe, falla en vez de sobrescribir.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from ...infrastructure.sessions import read_transcript
from ...infrastructure.transcript_normalizer import (
    NormalizationReport, OllamaTranscriptNormalizer,
)


class NormalizationTargetExists(Exception):
    """El archivo normalizado ya existe: no se pisa sin querer."""


@dataclass
class NormalizationResult:
    source:  Path
    target:  Path
    report:  NormalizationReport


class NormalizeTranscriptUseCase:
    def __init__(self, normalizer: OllamaTranscriptNormalizer):
        self.normalizer = normalizer

    def execute(self, source: Path, output_dir: Path,
                on_progress: Optional[Callable[[int, int], None]] = None,
                overwrite: bool = False) -> NormalizationResult:
        if not source.exists():
            raise FileNotFoundError(f"No existe la transcripción a normalizar: {source}")

        target = self._target_for(source, output_dir)
        if target.exists() and not overwrite:
            raise NormalizationTargetExists(
                f"Ya existe {target}. Borralo o renombralo si querés regenerarlo."
            )

        text = read_transcript(source)
        normalized, report = self.normalizer.normalize(text, on_progress)

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(normalized, encoding="utf-8")
        return NormalizationResult(source=source, target=target, report=report)

    @staticmethod
    def _target_for(source: Path, output_dir: Path) -> Path:
        """
        Deja el resultado dentro de una carpeta de sesión lista para el pipeline:
        <output_dir>/<nombre-del-crudo>/<nombre-del-crudo>.md
        """
        name = _slug(source.stem)
        return Path(output_dir) / name / f"{name}.md"


def _slug(raw: str) -> str:
    cleaned = "".join(c if c.isalnum() else "-" for c in raw.lower())
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-") or "sesion"
