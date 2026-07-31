"""
transcript_normalizer.py — Normaliza y enriquece una transcripción con Ollama (RF-12).

Toma el texto crudo de una sesión y produce un archivo **nuevo** (el original
nunca se toca) que:
  - lo divide en `## CAPÍTULO` y `### ESCENA`, que es lo que el analizador
    necesita para armar capítulos reales en vez de bloques arbitrarios;
  - lo enriquece con descripción sensorial del escenario (clima, olores,
    sonidos, temperatura) para que la narración suene cinematográfica.

⚠ Las descripciones que agrega **las inventa el modelo** y el narrador las va a
leer en voz alta. El diálogo y los hechos de la partida se conservan, pero el
resultado hay que leerlo antes de sintetizar.

Se procesa por fragmentos porque una sesión entera no entra en el contexto de un
modelo local. Cada fragmento recibe el capítulo/escena en curso, para que la
numeración no se reinicie en cada llamada.
"""
import re
from dataclasses import dataclass
from typing import Callable, Optional

from ..domain.ports import SceneAnalysisError, TextGenerator
from .logging_util import event

SYSTEM_PROMPT = """Eres un editor de audiolibros de fantasía épica. Recibís el fragmento de una
transcripción de una partida de rol y lo devolvés estructurado y enriquecido en Markdown.

REGLAS OBLIGATORIAS:
1. CONSERVÁ todo lo que pasa: diálogos, acciones, decisiones y nombres propios. No inventes
   eventos, no cambies lo que hicieron los personajes, no elimines escenas.
2. ESTRUCTURA el texto con encabezados Markdown:
   - `## CAPÍTULO N — Título evocador` cuando arranca una parte claramente nueva de la historia.
   - `### ESCENA — Título corto` cuando cambia el lugar, el momento o la situación.
3. ENRIQUECÉ cada escena: justo después de su encabezado, agregá uno o dos párrafos que
   describan el escenario con detalle sensorial — qué se ve, el clima, la temperatura, los
   olores, los sonidos de fondo. Esa descripción es ambientación: puede ser tuya, pero tiene
   que ser coherente con lo que el texto cuenta.
4. Mantené la prosa narrativa en tercera persona y en español.
5. Devolvé SOLO el Markdown resultante. Sin explicaciones, sin comentarios, sin backticks.

CONTINUIDAD: {continuity}"""

_USER_PROMPT = """Fragmento a estructurar y enriquecer:

{fragment}"""

_CONTINUITY_START = ("es el comienzo de la sesión. Empezá en `## CAPÍTULO 1`.")
_CONTINUITY_MID = (
    "venís del capítulo «{chapter}», escena «{scene}». Seguí desde ahí: no reinicies la "
    "numeración de capítulos y abrí un `## CAPÍTULO` nuevo solo si el fragmento realmente "
    "empieza una parte nueva de la historia."
)

_CHAPTER_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)
_SCENE_RE   = re.compile(r"^###\s+(.+)$", re.MULTILINE)
_FENCE_RE   = re.compile(r"^```[a-z]*\s*|\s*```$", re.MULTILINE)

# El enriquecido agrega descripción, así que el resultado debe crecer. Si sale
# más corto que esto, el modelo resumió o se comió contenido.
_MIN_LENGTH_RATIO = 0.8


@dataclass
class NormalizationReport:
    fragments:  int = 0
    chapters:   int = 0
    scenes:     int = 0
    shrunk:     list[str] = None   # fragmentos que salieron sospechosamente cortos

    def __post_init__(self):
        if self.shrunk is None:
            self.shrunk = []


class OllamaTranscriptNormalizer:
    """Estructura y enriquece una transcripción usando un modelo local."""

    def __init__(self, client: TextGenerator, chunk_chars: int = 4000):
        self.client = client
        self.chunk_chars = chunk_chars

    def normalize(self, text: str,
                  on_progress: Optional[Callable[[int, int], None]] = None
                  ) -> tuple[str, NormalizationReport]:
        fragments = split_into_fragments(text, self.chunk_chars)
        report = NormalizationReport(fragments=len(fragments))

        chapter, scene = "", ""
        parts: list[str] = []

        for index, fragment in enumerate(fragments, start=1):
            rendered = self._normalize_fragment(fragment, chapter, scene, index)
            parts.append(rendered)

            if len(rendered) < len(fragment) * _MIN_LENGTH_RATIO:
                report.shrunk.append(f"fragmento {index}")
                event("normalize.fragment_shrunk", level="warning",
                      fragment=index, antes=len(fragment), despues=len(rendered))

            chapter = _last(_CHAPTER_RE, rendered) or chapter
            scene   = _last(_SCENE_RE, rendered) or scene

            if on_progress:
                on_progress(index, len(fragments))

        result = "\n\n".join(parts)
        report.chapters = len(_CHAPTER_RE.findall(result))
        report.scenes   = len(_SCENE_RE.findall(result))
        return result, report

    # ── Interno ───────────────────────────────────────────────────────────────

    def _normalize_fragment(self, fragment: str, chapter: str, scene: str,
                            index: int) -> str:
        continuity = (_CONTINUITY_MID.format(chapter=chapter, scene=scene or "—")
                      if chapter else _CONTINUITY_START)

        rendered = self.client.generate(
            _USER_PROMPT.format(fragment=fragment),
            SYSTEM_PROMPT.format(continuity=continuity),
            as_json=False,           # acá el modelo escribe Markdown, no JSON
        ).strip()

        if not rendered:
            raise SceneAnalysisError(
                f"El modelo devolvió vacío el fragmento {index} al normalizar.")

        return _FENCE_RE.sub("", rendered).strip()


def split_into_fragments(text: str, max_chars: int) -> list[str]:
    """
    Divide el texto en fragmentos que quepan en el contexto del modelo.

    La unidad es la **línea**, no el doble salto: las transcripciones reales
    separan párrafos con un solo `\\n`, así que partir por `\\n\\n` dejaba
    fragmentos gigantes (medidos: 6 fragmentos de ~16k caracteres). Los párrafos
    que por sí solos no entran se cortan por oración.
    """
    fragments: list[str] = []
    current = ""

    for paragraph in _paragraphs(text, max_chars):
        if current and len(current) + len(paragraph) + 2 > max_chars:
            fragments.append(current)
            current = paragraph
        else:
            current += ("\n\n" if current else "") + paragraph

    if current:
        fragments.append(current)
    return fragments


def _paragraphs(text: str, max_chars: int) -> list[str]:
    """Líneas no vacías, cortando por oración las que no entran en un fragmento."""
    units: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        units.extend([line] if len(line) <= max_chars
                     else _split_by_sentence(line, max_chars))
    return units


def _split_by_sentence(paragraph: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current += (" " if current else "") + sentence
    if current:
        pieces.append(current)
    return pieces


def _last(pattern: re.Pattern, text: str) -> str:
    matches = pattern.findall(text)
    return matches[-1].strip() if matches else ""
