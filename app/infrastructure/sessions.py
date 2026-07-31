"""
sessions.py — Descubrimiento de sesiones y lectura de sus transcripciones.

Cada sesión es una carpeta bajo `sessions/` con su transcripción adentro. Su
`scene_map.json` y su audio generado viven aislados, así que dos sesiones con
los mismos `scene_id` nunca se pisan los archivos.

    sessions/01-la-caida/          output/01-la-caida/
        sesion.md                      voice/scene_001.mp3
        scene_map.json                 chapters/chapter_01.mp3

`sounds/` en cambio es compartido: un ambiente de taberna sirve para cualquier
sesión.
"""
from dataclasses import dataclass
from pathlib import Path

from .config import OUTPUT_DIR, SESSIONS_DIR
from .logging_util import event

TRANSCRIPT_SUFFIXES = (".md", ".txt")
_FALLBACK_ENCODING = "cp1252"


class SessionError(Exception):
    """La carpeta de una sesión no se puede interpretar."""


@dataclass(frozen=True)
class Session:
    """Una sesión y todas sus rutas, ya resueltas."""
    name:         str
    transcript:   Path
    scene_map:    Path
    voice_dir:    Path
    chapters_dir: Path

    @classmethod
    def from_directory(cls, directory: Path) -> "Session":
        output = OUTPUT_DIR / directory.name
        return cls(
            name=directory.name,
            transcript=_find_transcript(directory),
            scene_map=directory / "scene_map.json",
            voice_dir=output / "voice",
            chapters_dir=output / "chapters",
        )


def discover_sessions() -> list[Session]:
    """Todas las sesiones de `sessions/`, en orden alfabético por carpeta."""
    if not SESSIONS_DIR.exists():
        return []
    return [Session.from_directory(d)
            for d in sorted(SESSIONS_DIR.iterdir()) if d.is_dir()]


def find_session(name: str) -> Session:
    directory = SESSIONS_DIR / name
    if not directory.is_dir():
        available = ", ".join(s.name for s in discover_sessions()) or "ninguna"
        raise SessionError(
            f"No existe la sesión '{name}' en {SESSIONS_DIR}. Disponibles: {available}")
    return Session.from_directory(directory)


def read_transcript(path: Path) -> str:
    """
    Lee la transcripción tolerando que no esté en UTF-8.

    Las transcripciones exportadas desde Windows suelen venir en cp1252; leerlas
    como UTF-8 con `errors="replace"` corrompería los acentos y esa basura
    llegaría al análisis y al TTS. Acá se intenta UTF-8 y se cae a cp1252.
    """
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        event("transcript.fallback_encoding", level="warning",
              file=path.name, encoding=_FALLBACK_ENCODING)
        return path.read_text(encoding=_FALLBACK_ENCODING)


def _find_transcript(directory: Path) -> Path:
    candidates = sorted(p for p in directory.iterdir()
                        if p.is_file() and p.suffix.lower() in TRANSCRIPT_SUFFIXES)
    if not candidates:
        raise SessionError(
            f"La sesión '{directory.name}' no tiene transcripción: poné un "
            f".md o .txt dentro de {directory}")
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise SessionError(
            f"La sesión '{directory.name}' tiene más de una transcripción ({names}). "
            f"Dejá solo la que querés usar.")
    return candidates[0]
