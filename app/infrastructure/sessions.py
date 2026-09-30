"""
sessions.py — Descubrimiento de sesiones y lectura de texto crudo.

Cada sesión es una carpeta bajo `sessions/` con su `guion.json`. El audio
generado vive aislado por sesión, así que dos sesiones con los mismos
`scene_id` nunca se pisan los archivos. `sounds/` en cambio es compartido.
"""
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .config import OUTPUT_DIR, SESSIONS_DIR
from .logging_util import event

GUION_FILENAME = "guion.json"

# En orden de preferencia ante empate. Las transcripciones del proyecto cubren
# tres: UTF-8, cp1252 y cp850 (la codepage DOS del español). `latin-1` va última
# porque decodifica cualquier byte: es la red que garantiza que leer no lance.
TRANSCRIPT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "cp850", "latin-1")


class SessionError(Exception):
    """La carpeta de una sesión no se puede interpretar."""


@dataclass(frozen=True)
class Session:
    name:         str
    guion:        Path
    voice_dir:    Path
    chapters_dir: Path

    @classmethod
    def from_directory(cls, directory: Path) -> "Session":
        output = OUTPUT_DIR / directory.name
        return cls(
            name=directory.name,
            guion=directory / GUION_FILENAME,
            voice_dir=output / "voice",
            chapters_dir=output / "chapters",
        )

    @property
    def preview_dir(self) -> Path:
        """Donde cae la mezcla de una escena suelta (`--escena`).

        Derivada en vez de un campo más para que **toda** construcción de
        Session la tenga sin tocarse: cuelga del mismo `output/<sesión>/` que
        la voz. Separada de `chapters/` a propósito: un `chapter_NN.mp3` armado
        con una escena sola pisaría el bueno.
        """
        return self.voice_dir.parent / "preview"


def discover_sessions() -> list[Session]:
    """Las carpetas que empiezan con `.` se saltean: es la forma de apartar una
    sesión a medias sin sacarla de `sessions/`."""
    if not SESSIONS_DIR.exists():
        return []
    return [Session.from_directory(d)
            for d in sorted(SESSIONS_DIR.iterdir())
            if d.is_dir() and not d.name.startswith(".")]


def find_session(name: str) -> Session:
    directory = SESSIONS_DIR / name
    if not directory.is_dir():
        available = ", ".join(s.name for s in discover_sessions()) or "ninguna"
        raise SessionError(
            f"No existe la sesión '{name}' en {SESSIONS_DIR}. Disponibles: {available}")
    return Session.from_directory(directory)


def read_transcript(path: Path) -> str:
    text, encoding = decode_transcript(path.read_bytes())
    if encoding not in ("utf-8", "utf-8-sig"):
        event("transcript.encoding", level="warning",
              file=path.name, encoding=encoding)
    return text


def decode_transcript(raw: bytes) -> tuple[str, str]:
    """`(texto, codificación elegida)`. Nunca lanza: `latin-1` acepta todo.

    Quedarse con la primera que no falle **no alcanza**: las codificaciones de
    un byte casi siempre "funcionan" y devuelven acentos equivocados en
    silencio. Gana la que produzca el texto más plausible (ver `rareza`).
    """
    mejor: tuple[str, str, int] | None = None

    for encoding in TRANSCRIPT_ENCODINGS:
        try:
            text = raw.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
        puntaje = rareza(text)
        if mejor is None or puntaje < mejor[2]:
            mejor = (text, encoding, puntaje)

    if mejor is None:
        return raw.decode("latin-1", errors="replace"), "latin-1"
    return mejor[0], mejor[1]


def rareza(text: str) -> int:
    """Cuántos caracteres son implausibles en prosa narrativa. Dos señales:

      - **Controles y símbolos sueltos.** Las acentuadas de cp850 caen en cp1252
        sobre signos de moneda (`ñ`→`¤`, `ó`→`¢`). Medido sobre
        `sesion dnd 1.txt`: cp850 da 0 y latin-1 1.641.
      - **Minúsculas entre mayúsculas.** Las acentuadas mayúsculas caen en otras
        letras (`Ó`→`à`), así que la primera señal no las ve: `PRÓLOGO` mal
        leído da `PRàLOGO`, que puntúa 0.

    Es una señal estadística: necesita volumen. Sobre una línea suelta las
    candidatas pueden empatar, y ahí decide el orden de `TRANSCRIPT_ENCODINGS`.
    """
    total = 0
    for indice, char in enumerate(text):
        if char in "\t\n\r":
            continue
        categoria = unicodedata.category(char)
        if categoria.startswith("C") or categoria in ("So", "Sc", "Sk"):
            total += 1
        elif (categoria == "Ll" and 0 < indice < len(text) - 1
                and text[indice - 1].isupper() and text[indice + 1].isupper()):
            total += 1
    return total
