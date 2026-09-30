"""
sound_duration.py — Cuánto tiene que durar cada `.mp3` del catálogo (RF-23).

`ChapterExporter` recorta la cama a la duración de la voz de la escena y, si el
archivo es más corto, lo repite sin crossfade: la costura se escucha. El
catálogo dice entonces cuántos milisegundos hace falta conseguir para que eso
no pase, y el `hint` deja de ser lo único que se sabe antes de ir a buscarlo.

Es una **estimación sobre el texto, no una medición**: se calcula antes de
sintetizar, que es justamente cuando sirve. El número sale de los caracteres a
narrar más los silencios que `prosody` va a insertar, así que se mueve si tocás
las pausas o `narration_chars_per_second`.
"""
import math
from dataclasses import replace

from .enums import Channel
from .fx_cues import build_narration, forced_pauses
from .guion import Guion, Scene
from .prosody import PauseSettings, split_for_prosody

# Narración en español, medida en caracteres por segundo. Es el único número
# que no sale del texto, y calibrarlo es una división: agarrá un scene_NNN.mp3
# ya sintetizado, dividí los caracteres de su .md por los segundos que dura.
DEFAULT_CHARS_PER_SECOND = 14.0

# Los FX quedan afuera: son one-shot, se superponen enteros y nunca se repiten,
# así que no tienen largo mínimo que cumplir.
_BED_CHANNELS = {Channel.AMBIENT.value, Channel.OST.value}


def estimate_narration_ms(text: str, settings: PauseSettings,
                          chars_per_second: float = DEFAULT_CHARS_PER_SECOND) -> int:
    """Cuánto va a durar narrar `text`, redondeado al segundo de arriba.

    Se segmenta con el mismo `split_for_prosody` que usa la síntesis, así el
    tiempo de los silencios es el real y no una fracción inventada: en una
    escena de veinte párrafos las pausas solas son casi veinte segundos.
    """
    narration = build_narration(text)
    segments = split_for_prosody(narration.text, settings, forced_pauses(narration))
    if not segments:
        return 0

    cps = chars_per_second if chars_per_second > 0 else DEFAULT_CHARS_PER_SECOND
    speech_ms = sum(len(segment.text) for segment in segments) / cps * 1000
    silence_ms = sum(segment.pause_after_ms for segment in segments)

    return int(math.ceil((speech_ms + silence_ms) / 1000.0) * 1000)


def required_durations(scenes: list[Scene], settings: PauseSettings,
                       chars_per_second: float = DEFAULT_CHARS_PER_SECOND
                       ) -> dict[str, int]:
    """Por cada código de cama, el tramo continuo más largo que va a cubrir.

    **Máximo, no suma**: cada escena se mezcla por separado y arranca la cama
    desde el ms 0 del archivo, así que un ambiente compartido por cinco escenas
    no necesita durar las cinco — necesita aguantar la más larga. El `solo_ms`
    sí suma, porque la cama suena ahí antes de que entre la voz.
    """
    longest: dict[str, int] = {}

    for scene in scenes:
        narration_ms = estimate_narration_ms(scene.raw_text, settings, chars_per_second)
        for code, solo_ms in ((scene.ambient_cue, scene.ambient_solo_ms),
                              (scene.ost_cue, scene.ost_solo_ms)):
            if not code:
                continue
            longest[code] = max(longest.get(code, 0), solo_ms + narration_ms)

    return longest


def annotate(guion: Guion, settings: PauseSettings,
             chars_per_second: float = DEFAULT_CHARS_PER_SECOND) -> list[str]:
    """Escribe `min_duration_ms` en el catálogo. Devuelve los códigos que cambiaron.

    Se recalcula entero cada vez en vez de completar solo los que faltan: el
    número deriva del texto, y el texto se edita a mano en los `.md`. Uno viejo
    que sobrevive es peor que ninguno, porque nadie lo mira dos veces.

    Un código en **0** no es un error: o es un FX, o es una entrada del catálogo
    que ninguna escena referencia.
    """
    required = required_durations(guion.scenes, settings, chars_per_second)
    changed: list[str] = []

    for code, cue in guion.sounds.items():
        needed = required.get(code, 0) if cue.channel in _BED_CHANNELS else 0
        if needed != cue.min_duration_ms:
            guion.sounds[code] = replace(cue, min_duration_ms=needed)
            changed.append(code)

    return changed


def format_ms(milliseconds: int) -> str:
    """`214000` → `3:34`. Para el reporte: nadie compra un mp3 en milisegundos."""
    seconds = max(0, int(round(milliseconds / 1000)))
    return f"{seconds // 60}:{seconds % 60:02d}"
