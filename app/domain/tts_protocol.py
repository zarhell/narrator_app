"""tts_protocol.py — Contrato que cumple todo motor TTS."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from .guion import Scene


@dataclass
class SynthesisResult:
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
    name: str

    def is_available(self) -> bool: ...

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult: ...

    def unload(self) -> None: ...
