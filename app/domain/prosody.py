"""
prosody.py — Corta el texto en segmentos y decide cuánto silencio va entre ellos (RF-13).

Reparto de trabajo entre el modelo y nosotros:

  - **El modelo ya pausa** en comas y puntos dentro de una misma llamada, y lo
    hace mejor que un silencio pegado: entona la frase completa.
  - **El modelo no puede saber** que terminó un párrafo, porque le entregamos un
    párrafo por vez. Ahí el silencio hay que ponerlo nosotros, y es la mejora
    que más se nota.

De ahí los valores por defecto: silencio en los cortes de párrafo y en los
puntos suspensivos (el beat dramático), y `sentence_ms`/`comma_ms` en 0 porque
activarlos obliga a una llamada al modelo por frase o por cláusula — más lento y
con peor entonación.

`chunk_ms` es aparte: el silencio de un corte que no pidió la prosodia sino el
límite de caracteres del motor. Sin él, dos trozos quedarían pegados de golpe.

Módulo de dominio: texto puro, sin audio ni infraestructura.
"""
import re
from dataclasses import dataclass

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n|\n")
_ELLIPSIS_SPLIT  = re.compile(r"(?:(?<=\.\.\.)|(?<=…))\s+")
_SENTENCE_SPLIT  = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT    = re.compile(r"(?<=[,;])\s+")


@dataclass(frozen=True)
class PauseSettings:
    """Silencio en milisegundos después de cada tipo de corte."""
    paragraph_ms: int = 900   # fin de párrafo: el modelo no puede saberlo
    ellipsis_ms:  int = 700   # beat dramático de los puntos suspensivos
    chunk_ms:     int = 300   # corte forzado por el límite del motor
    sentence_ms:  int = 0     # >0 parte por oración: más lento, peor entonación
    comma_ms:     int = 0     # >0 parte por cláusula: bastante peor
    max_chars:    int = 450   # límite práctico del motor por llamada


@dataclass(frozen=True)
class Segment:
    """Un trozo a sintetizar y el silencio que va inmediatamente después."""
    text:           str
    pause_after_ms: int


def split_for_prosody(text: str, settings: PauseSettings) -> tuple[Segment, ...]:
    """
    Divide el texto en segmentos con su pausa. El último no lleva: el silencio
    del final lo pone el export al concatenar escenas.
    """
    paragraphs = [p for p in (p.strip() for p in _PARAGRAPH_SPLIT.split(text)) if p]
    segments: list[Segment] = []

    for index, paragraph in enumerate(paragraphs):
        pieces = _merge_to_limit(_prosodic_units(paragraph, settings), settings)
        closing = 0 if index == len(paragraphs) - 1 else settings.paragraph_ms

        for position, (piece, pause) in enumerate(pieces):
            is_last = position == len(pieces) - 1
            segments.append(Segment(
                text=piece,
                pause_after_ms=max(pause, closing) if is_last else pause,
            ))

    return tuple(segments)


def _prosodic_units(paragraph: str, settings: PauseSettings) -> list[tuple[str, int]]:
    """
    Trozos que la prosodia pide cortar, con la pausa de cada uno.

    Los puntos suspensivos cortan siempre (son un beat que el autor escribió a
    propósito y son raros, así que salen casi gratis). Frases y cláusulas solo si
    se activan: ahí cada corte es una llamada más al modelo.
    """
    units: list[tuple[str, int]] = []

    for chunk in _split_keeping_pause(paragraph, _ELLIPSIS_SPLIT, settings.ellipsis_ms):
        text, ellipsis_pause = chunk
        if settings.sentence_ms <= 0 and settings.comma_ms <= 0:
            units.append((text, ellipsis_pause))
            continue

        sentences = _split_keeping_pause(text, _SENTENCE_SPLIT, settings.sentence_ms)
        for position, (sentence, sentence_pause) in enumerate(sentences):
            is_last = position == len(sentences) - 1
            pause = max(sentence_pause, ellipsis_pause) if is_last else sentence_pause
            units.extend(_split_clauses(sentence, pause, settings))

    return units


def _split_keeping_pause(text: str, pattern: re.Pattern,
                         pause_ms: int) -> list[tuple[str, int]]:
    """
    Parte por `pattern` y le da `pause_ms` a cada trozo salvo al último, que
    hereda la pausa de su contenedor. Con `pause_ms <= 0` no parte nada.
    """
    stripped = text.strip()
    if pause_ms <= 0:
        return [(stripped, 0)]

    pieces = [p.strip() for p in pattern.split(stripped) if p.strip()]
    if not pieces:
        return []
    return [(piece, pause_ms if index < len(pieces) - 1 else 0)
            for index, piece in enumerate(pieces)]


def _split_clauses(sentence: str, sentence_pause: int,
                   settings: PauseSettings) -> list[tuple[str, int]]:
    if settings.comma_ms <= 0:
        return [(sentence, sentence_pause)]

    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c.strip()]
    return [(clause, sentence_pause if index == len(clauses) - 1 else settings.comma_ms)
            for index, clause in enumerate(clauses)]


def _merge_to_limit(units: list[tuple[str, int]],
                    settings: PauseSettings) -> list[tuple[str, int]]:
    """
    Junta trozos para no llamar al modelo más veces que las necesarias, y corta
    los que exceden `max_chars`.

    **Solo agrupa trozos sin pausa propia**: si un trozo pide silencio, se
    respeta como segmento aparte. Agrupar por encima de una pausa la haría
    desaparecer, que es justo el bug que tenía la primera versión de esto.

    Los cortes que impone el límite de caracteres llevan `chunk_ms`, no la pausa
    de prosodia: no los pidió la narración sino el motor.
    """
    merged: list[tuple[str, int]] = []
    current = ""

    def flush(pause: int) -> None:
        nonlocal current
        if current:
            merged.append((current, pause))
            current = ""

    for text, pause in units:
        if len(text) > settings.max_chars:
            flush(settings.chunk_ms)
            pieces = _hard_split(text, settings.max_chars)
            merged.extend((piece, settings.chunk_ms) for piece in pieces[:-1])
            merged.append((pieces[-1], pause))
            continue

        if current and len(current) + len(text) + 1 > settings.max_chars:
            flush(settings.chunk_ms)

        current = f"{current} {text}".strip()
        if pause > 0:                  # este trozo pide silencio: cierra acá
            flush(pause)

    flush(0)
    return merged


def _hard_split(text: str, max_chars: int) -> list[str]:
    """Última red: un párrafo u oración más largo que el límite se corta por palabra."""
    pieces: list[str] = []
    current = ""
    for word in text.split():
        if current and len(current) + len(word) + 1 > max_chars:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces
