"""
fx_cues.py — Efectos de sonido puntuales marcados en el texto (RF-08).

El usuario marca un FX escribiendo `[FX:codigo]` dentro de `original_text`,
donde `codigo` es una clave de `Scene.fx_files`. Este módulo es la única
fuente de verdad sobre ese formato:

  - `build_narration(intro, body)` devuelve, de una sola pasada, el texto
    **limpio** (lo que el narrador realmente dice, sin los tags) y las cues
    con su posición medida sobre ese texto limpio. Que ambos salgan juntos
    evita que se desincronicen: el TTS sintetiza exactamente el texto sobre
    el que se calculan las posiciones.
  - `estimate_cue_times()` convierte esas posiciones en milisegundos.

⚠ La conversión posición → tiempo es una **estimación proporcional**
(caracteres recorridos / caracteres totales × duración del audio). No hay
alineación forzada (whisper/aeneas), así que en escenas largas puede
desviarse algunos segundos. Es el mismo criterio ya usado en el proyecto
para recortar el audio de referencia de Qwen3.
"""
import re
from dataclasses import dataclass

FX_TAG_RE = re.compile(r"\[FX:([A-Za-z0-9_-]+)\]")


@dataclass(frozen=True)
class FxCue:
    """Un FX y dónde cae dentro del texto limpio (en caracteres)."""
    code:        str
    char_offset: int


@dataclass(frozen=True)
class Narration:
    """Lo que el narrador dice, más los FX marcados en él."""
    text: str
    cues: tuple[FxCue, ...]


def strip_fx_tags(text: str) -> str:
    """Texto sin los tags — es lo que se manda al motor TTS."""
    return FX_TAG_RE.sub("", text)


def parse_fx_cues(text: str) -> tuple[FxCue, ...]:
    """
    Extrae las cues con su posición sobre el texto ya limpio.

    El offset se descuenta de los tags previos porque el narrador nunca
    pronuncia los tags: la posición relevante es la del texto hablado.
    """
    cues: list[FxCue] = []
    removed = 0
    for match in FX_TAG_RE.finditer(text):
        cues.append(FxCue(code=match.group(1), char_offset=match.start() - removed))
        removed += len(match.group(0))
    return tuple(cues)


def build_narration(intro: str, body: str) -> Narration:
    """Combina intro ambiental + texto principal, ya sin tags y con sus cues."""
    raw = "\n\n".join(p for p in (intro, body) if p)
    return Narration(text=strip_fx_tags(raw), cues=parse_fx_cues(raw))


def estimate_cue_times(narration: Narration, duration_ms: int) -> tuple[tuple[str, int], ...]:
    """
    Estima el instante de cada cue: (código, milisegundos desde el inicio).

    Sin texto o sin duración no hay nada que repartir: todo cae en 0.
    """
    total_chars = len(narration.text)
    if total_chars <= 0 or duration_ms <= 0:
        return tuple((cue.code, 0) for cue in narration.cues)

    return tuple(
        (cue.code, min(duration_ms, int(cue.char_offset / total_chars * duration_ms)))
        for cue in narration.cues
    )
