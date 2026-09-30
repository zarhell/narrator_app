"""
voice_assembly.py — Une los segmentos de voz con sus pausas (RF-13).

Los motores generan un audio por segmento; acá se pegan con el silencio que
decidió `prosody.split_for_prosody()`. Con un sample de respiración, las pausas
largas dejan de ser silencio digital.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydub import AudioSegment
from pydub.silence import detect_leading_silence

from .logging_util import event

# El motor deja silencio propio en los bordes de cada segmento. Sin recortarlo,
# la pausa sale del doble: medido, 900 ms configurados daban 1396 ms reales.
_EDGE_SILENCE_THRESHOLD_DB = -45.0
_EDGE_KEEP_MS = 30            # margen para no comerse el ataque de la voz


@dataclass(frozen=True)
class BreathSettings:
    """`sample=None` = las pausas son silencio puro."""
    sample:         Optional[AudioSegment] = None
    min_pause_ms:   int = 700
    gain_db:        float = -6.0


def load_breath(path: str | Path | None, gain_db: float = -6.0,
                min_pause_ms: int = 700) -> BreathSettings:
    """Carga el sample una sola vez. Si falla, se sigue con silencio puro."""
    if not path:
        return BreathSettings(min_pause_ms=min_pause_ms, gain_db=gain_db)

    sample_path = Path(path)
    if not sample_path.exists():
        event("breath.sample_missing", level="warning", file=str(sample_path))
        return BreathSettings(min_pause_ms=min_pause_ms, gain_db=gain_db)

    try:
        sample = AudioSegment.from_file(sample_path) + gain_db
    except Exception as exc:
        event("breath.sample_unreadable", level="warning",
              file=sample_path.name, error=type(exc).__name__)
        return BreathSettings(min_pause_ms=min_pause_ms, gain_db=gain_db)

    return BreathSettings(sample=sample, min_pause_ms=min_pause_ms, gain_db=gain_db)


def assemble(parts: list[tuple[AudioSegment, int]],
             breath: Optional[BreathSettings] = None,
             trim_edges: bool = True) -> AudioSegment:
    """parts: [(audio del segmento, milisegundos de pausa que van después)]."""
    if not parts:
        return AudioSegment.silent(duration=0)

    breath = breath or BreathSettings()
    combined: Optional[AudioSegment] = None

    for audio, pause_ms in parts:
        piece = trim_silence(audio) if trim_edges else audio
        combined = piece if combined is None else combined + piece
        if pause_ms > 0:
            combined += _gap(pause_ms, breath)

    return combined if combined is not None else AudioSegment.silent(duration=0)


def trim_silence(audio: AudioSegment) -> AudioSegment:
    threshold = _EDGE_SILENCE_THRESHOLD_DB
    leading = detect_leading_silence(audio, silence_threshold=threshold)
    trailing = detect_leading_silence(audio.reverse(), silence_threshold=threshold)

    start = max(0, leading - _EDGE_KEEP_MS)
    end = max(start, len(audio) - max(0, trailing - _EDGE_KEEP_MS))
    trimmed = audio[start:end]

    return trimmed if len(trimmed) > 0 else audio


def _gap(pause_ms: int, breath: BreathSettings) -> AudioSegment:
    """La respiración va al **final** del hueco, justo antes de la frase
    siguiente: es donde uno toma aire de verdad. No alarga la pausa."""
    if breath.sample is None or pause_ms < breath.min_pause_ms:
        return AudioSegment.silent(duration=pause_ms)

    sample = breath.sample
    if len(sample) >= pause_ms:
        return sample[-pause_ms:]

    return AudioSegment.silent(duration=pause_ms - len(sample)) + sample
