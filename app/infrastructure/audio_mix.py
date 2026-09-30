"""
audio_mix.py — La cama de audio sigue a la voz (RF-17).

Ambiente y OST tienen dos niveles: apenas presentes bajo la narración, arriba
en los huecos. Los huecos no hay que marcarlos — `prosody` ya deja silencio
real en cada corte de párrafo, y una escena con `solo_ms` arranca callada.
"""
from dataclasses import dataclass

from pydub import AudioSegment
from pydub.silence import detect_nonsilent

# Mismo criterio con el que voice_assembly recorta los bordes de cada segmento.
_SILENCE_THRESHOLD_DB = -45.0


@dataclass(frozen=True)
class DuckSettings:
    under_voice_db: float
    solo_db:        float
    fade_ms:        int = 400
    # Un hueco más corto que esto no levanta la cama: entre frase y frase el
    # volumen estaría bombeando todo el tiempo.
    min_gap_ms:     int = 600
    threshold_db:   float = _SILENCE_THRESHOLD_DB


def duck(bed: AudioSegment, voice: AudioSegment,
         settings: DuckSettings) -> AudioSegment:
    """`bed` con el volumen siguiendo a `voice`. Ambos deben durar lo mismo."""
    gaps = find_gaps(voice, settings)
    if not gaps:
        return bed + settings.under_voice_db

    mixed = AudioSegment.empty()
    cursor = 0

    for start, end in gaps:
        mixed += bed[cursor:start] + settings.under_voice_db
        mixed += _lift(bed[start:end], settings)
        cursor = end

    mixed += bed[cursor:] + settings.under_voice_db
    return mixed


def find_gaps(voice: AudioSegment,
              settings: DuckSettings) -> list[tuple[int, int]]:
    """Tramos `(inicio, fin)` en ms donde el narrador no habla."""
    voiced = detect_nonsilent(
        voice,
        min_silence_len=max(1, settings.min_gap_ms),
        silence_thresh=settings.threshold_db,
    )
    if not voiced:
        return [(0, len(voice))]

    gaps: list[tuple[int, int]] = []

    if voiced[0][0] >= settings.min_gap_ms:
        gaps.append((0, voiced[0][0]))

    for (_, previous_end), (next_start, _) in zip(voiced, voiced[1:]):
        if next_start - previous_end >= settings.min_gap_ms:
            gaps.append((previous_end, next_start))

    if len(voice) - voiced[-1][1] >= settings.min_gap_ms:
        gaps.append((voiced[-1][1], len(voice)))

    return gaps


def _lift(segment: AudioSegment, settings: DuckSettings) -> AudioSegment:
    """El tramo libre, al nivel alto y con fundido en los dos bordes."""
    lifted = segment + settings.solo_db
    delta = settings.under_voice_db - settings.solo_db
    fade = min(settings.fade_ms, len(lifted) // 2)

    if fade <= 0 or delta >= 0:
        return lifted

    return (lifted
            .fade(from_gain=delta, start=0, duration=fade)
            .fade(to_gain=delta, end=len(lifted), duration=fade))


def loop_to_length(segment: AudioSegment, target_ms: int) -> AudioSegment:
    if target_ms <= 0:
        return AudioSegment.silent(duration=0)
    if len(segment) >= target_ms:
        return segment[:target_ms]

    looped = segment
    while len(looped) < target_ms:
        looped += segment
    return looped[:target_ms]
