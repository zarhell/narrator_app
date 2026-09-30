"""
prosody.py — Corta el texto en segmentos y les asigna su silencio (RF-13).

El modelo ya pausa en comas y puntos dentro de una misma llamada, y entona
mejor la frase completa. Lo que no puede saber es que terminó un párrafo,
porque le entregamos un párrafo por vez: ese silencio lo ponemos acá, y es la
mejora que más se nota. Por eso `sentence_ms` y `comma_ms` vienen en 0 —
activarlos cuesta una llamada al modelo por frase o por cláusula.
"""
import re
from dataclasses import dataclass

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n|\n")
_ELLIPSIS_SPLIT  = re.compile(r"(?:(?<=\.\.\.)|(?<=…))\s+")
_SENTENCE_SPLIT  = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT    = re.compile(r"(?<=[,;])\s+")


@dataclass(frozen=True)
class PauseSettings:
    paragraph_ms: int = 900
    ellipsis_ms:  int = 700
    chunk_ms:     int = 300   # corte que impone el límite del motor, no la prosodia
    sentence_ms:  int = 0
    comma_ms:     int = 0
    max_chars:    int = 450


@dataclass(frozen=True)
class Segment:
    text:           str
    pause_after_ms: int


def split_for_prosody(text: str, settings: PauseSettings,
                      forced_pauses: tuple[tuple[int, int], ...] = ()) -> tuple[Segment, ...]:
    """Segmentos con su pausa. El último no lleva: el silencio del final lo
    pone el export al concatenar escenas.

    `forced_pauses` son `(offset en caracteres, ms)` que la narración pidió
    explícitamente — hoy, los `[FX:codigo solo=N]`. Se corta ahí aunque no haya
    fin de párrafo.
    """
    segments: list[Segment] = []

    for block, forced_ms in _blocks(text, forced_pauses):
        block_segments = _split_block(block, settings)
        if block_segments and forced_ms > 0:
            last = block_segments[-1]
            block_segments[-1] = Segment(last.text, max(last.pause_after_ms, forced_ms))
        segments.extend(block_segments)

    return tuple(segments)


def _blocks(text: str, forced_pauses: tuple[tuple[int, int], ...]
            ) -> list[tuple[str, int]]:
    if not forced_pauses:
        return [(text, 0)]

    blocks: list[tuple[str, int]] = []
    start = 0
    for offset, pause_ms in sorted(forced_pauses):
        offset = max(start, min(offset, len(text)))
        blocks.append((text[start:offset], pause_ms))
        start = offset

    blocks.append((text[start:], 0))
    return [(block, pause) for block, pause in blocks if block.strip()]


def _split_block(text: str, settings: PauseSettings) -> list[Segment]:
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

    return segments


def _prosodic_units(paragraph: str, settings: PauseSettings) -> list[tuple[str, int]]:
    """Los puntos suspensivos cortan siempre —son un beat escrito a propósito y
    son raros—; frases y cláusulas solo si se activan."""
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
    """Con `pause_ms <= 0` no parte nada. El último trozo hereda la pausa de su
    contenedor."""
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
    """Junta trozos para no llamar al modelo de más, pero **solo los que no
    piden pausa propia**: agrupar por encima de una pausa la hace desaparecer.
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
        if pause > 0:
            flush(pause)

    flush(0)
    return merged


def _hard_split(text: str, max_chars: int) -> list[str]:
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
