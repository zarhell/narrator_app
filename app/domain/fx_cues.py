"""
fx_cues.py — Efectos puntuales marcados en el texto como `[FX:codigo]` (RF-08).

Única fuente de verdad sobre ese formato. `solo=N` pide además N milisegundos
sin voz encima, que `prosody` traduce a una pausa real.
"""
import re
from dataclasses import dataclass

FX_TAG_RE = re.compile(r"\[FX:([A-Za-z0-9_-]+)(?:\s+solo=(\d+))?\]")


@dataclass(frozen=True)
class FxCue:
    code:        str
    char_offset: int
    solo_ms:     int = 0


@dataclass(frozen=True)
class Narration:
    text: str
    cues: tuple[FxCue, ...]


def strip_cue_tags(text: str) -> str:
    return FX_TAG_RE.sub("", text)


def parse_fx_cues(text: str) -> tuple[FxCue, ...]:
    """Las cues con su posición medida sobre el texto ya limpio: el narrador
    nunca pronuncia los tags, así que los offsets se descuentan."""
    cues: list[FxCue] = []
    removed = 0
    for match in FX_TAG_RE.finditer(text):
        cues.append(FxCue(
            code=match.group(1),
            char_offset=match.start() - removed,
            solo_ms=int(match.group(2)) if match.group(2) else 0,
        ))
        removed += len(match.group(0))
    return tuple(cues)


def build_narration(text: str) -> Narration:
    """Texto limpio y cues en una sola pasada, para que no se desincronicen:
    el TTS sintetiza exactamente el texto sobre el que se miden las posiciones."""
    raw = text or ""
    return Narration(text=strip_cue_tags(raw), cues=parse_fx_cues(raw))


def forced_pauses(narration: Narration) -> tuple[tuple[int, int], ...]:
    return tuple((cue.char_offset, cue.solo_ms)
                 for cue in narration.cues if cue.solo_ms > 0)


def estimate_cue_times(narration: Narration, duration_ms: int) -> tuple[tuple[str, int], ...]:
    """Instante de cada cue, repartiendo proporcionalmente por caracteres.

    Es una estimación: sin alineación forzada (whisper/aeneas), en escenas
    largas puede desviarse algunos segundos.
    """
    total_chars = len(narration.text)
    if total_chars <= 0 or duration_ms <= 0:
        return tuple((cue.code, 0) for cue in narration.cues)

    return tuple(
        (cue.code, min(duration_ms, int(cue.char_offset / total_chars * duration_ms)))
        for cue in narration.cues
    )
