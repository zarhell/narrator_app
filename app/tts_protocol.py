"""
tts_protocol.py — Contrato formal para motores TTS (mejoras #1 ISP + DIP).

Define el Protocol que todo motor debe cumplir. El Synthesizer depende
de esta abstracción, no de las clases concretas, lo que permite:
  - Inyectar motores en tests (mocks)
  - Añadir motores nuevos sin tocar el Synthesizer (OCP)
  - Un contrato mínimo y explícito (ISP)
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from .scene_loader import Scene


@dataclass
class SynthesisResult:
    """Resultado de una síntesis. Evita el bool desnudo (clean code)."""
    ok:          bool
    output_path: Path | None = None
    error:       str | None  = None
    engine_used: str         = ""

    @classmethod
    def success(cls, path: Path, engine: str) -> "SynthesisResult":
        return cls(ok=True, output_path=path, engine_used=engine)

    @classmethod
    def failure(cls, error: str, engine: str) -> "SynthesisResult":
        return cls(ok=False, error=error, engine_used=engine)


@runtime_checkable
class TTSEngine(Protocol):
    """
    Contrato que todo motor TTS debe cumplir.
    El Synthesizer solo conoce esta interfaz, no las implementaciones.
    """

    name: str

    def is_available(self) -> bool:
        """True si el motor puede usarse (repo instalado, deps presentes)."""
        ...

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult:
        """Sintetiza la voz de una escena al output_path indicado."""
        ...

    def unload(self) -> None:
        """Libera recursos (VRAM) del motor."""
        ...
