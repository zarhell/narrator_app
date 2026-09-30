"""
transcript_normalizer.py — Transcripción cruda → guion (RF-12, RF-16).

Único paso de modelo del pipeline: parte en capítulos y escenas, enriquece con
imaginería sensorial, puntúa para la voz sintética y marca qué sonido necesita
cada escena.

⚠ Las descripciones **las inventa el modelo** y el narrador las va a leer en
voz alta. Hay que leer el guion antes de sintetizar.

Se procesa por fragmentos porque una sesión entera no entra en el contexto de
un modelo local. Cada fragmento recibe el capítulo y la escena en curso más los
códigos ya inventados, para que la numeración no se reinicie y el ambiente de
la taberna no se llame distinto en cada llamada.
"""
import json
import re
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Optional

from ..domain.enums import Emotion
from ..domain.guion import (
    Guion, PARAGRAPH_SEPARATOR, SoundCue, parse, rebalance_chapters,
)
from ..domain.ports import SceneAnalysisError, TextGenerator, TruncatedResponseError
from .config import OUTPUT_DIR
from .logging_util import event

SYSTEM_PROMPT = """Eres un director de audiolibros de fantasía épica. Recibís el fragmento de una
transcripción de una partida de rol y devolvés SOLO un JSON válido con ese fragmento
convertido en guion.

FORMATO EXACTO:
{{
  "sounds": {{
    "amb_taberna": {{"channel": "ambient", "hint": "murmullo de taberna, jarras, fuego de hogar"}},
    "fx_puerta":   {{"channel": "fx",      "hint": "puerta pesada de madera cerrándose de golpe"}}
  }},
  "scenes": [
    {{
      "chapter": 1,
      "chapter_title": "CAPÍTULO 1 — Título evocador del capítulo",
      "title": "Título corto de la escena",
      "emotion": "misterio",
      "emotion_intensity": 0.8,
      "ambient": {{"cue": "amb_taberna", "solo_ms": 4000}},
      "ost": null,
      "text": ["primer párrafo", "segundo párrafo"]
    }}
  ]
}}

REGLAS:
0. CAPÍTULOS Y ESCENAS SON COSAS DISTINTAS.
   - Un **capítulo** es un tramo largo de la historia y agrupa **varias escenas**. Una sesión
     entera son unos pocos capítulos, no uno por fragmento. Casi siempre este fragmento
     continúa el capítulo en curso: mirá CONTINUIDAD abajo y quedate ahí.
   - Una **escena** es un momento dentro del capítulo. Cortá escena cuando cambia el lugar,
     el momento o la situación, no cada dos párrafos.
   - "title" es el título **de la escena** y tiene que ser DISTINTO de "chapter_title".
     Repetir el título del capítulo en cada escena es un error.
1. CONSERVÁ todo lo que pasa: diálogos, acciones, decisiones y nombres propios. No inventes
   eventos, no cambies lo que hicieron los personajes, no elimines escenas.
2. ENRIQUECÉ cada escena con imaginería sensorial. El primer párrafo describe el escenario
   apelando a los cinco sentidos:
     vista  — "El cielo era tan brillante que ocultaba el horizonte."
     oído   — "El romper de las olas resonaba a lo lejos."
     olfato — "Un olor a tierra húmeda impregnaba el aire."
     gusto  — "La brisa dejaba un leve sabor salado en los labios."
     tacto  — "La losa era dura y fría bajo sus manos."
   Usá al menos tres sentidos por escena y que sean coherentes con lo que el texto cuenta.
   Esa descripción la va a leer el narrador en voz alta.
3. PUNTUÁ PARA LA VOZ. El texto lo lee un sintetizador que convierte la puntuación en ritmo:
   - Un párrafo nuevo es una pausa larga: cortá párrafo donde la narración deba respirar.
   - "..." es un beat dramático antes de lo que sigue. Usalo con intención, no de relleno.
   - Escribí frases que se puedan decir de una sola respiración.
   - Nada de viñetas, listas, paréntesis ni markdown dentro de "text".
4. MARCÁ EL AUDIO. Por cada sonido que la escena necesite, agregá una entrada a "sounds" con
   un código en minúsculas y un "hint" en español que describa **cómo suena**:
   - "ambient": el fondo continuo de la escena. Uno solo, referenciado en "ambient".
   - "fx": un golpe puntual. Marcalo en el texto como [FX:codigo] justo antes de la frase donde
     ocurre. Si tiene que escucharse sin voz encima, escribí [FX:codigo solo=1500].
   - "ost": solo si la escena pide música (batalla, revelación, muerte de un personaje).
   NO inventes nombres de archivo: el "hint" describe el sonido, el archivo lo asigna una persona.
   REUTILIZÁ estos códigos que ya existen cuando el sonido sea el mismo: {known_codes}
5. "emotion" es una de: {emotions}. "emotion_intensity" va entre 0.0 y 1.0.
6. "solo_ms" es cuántos milisegundos suena el ambiente solo antes de que entre la voz: entre
   2000 y 5000 al abrir una escena nueva, 0 si la escena continúa la anterior.
7. Devolvé SOLO el JSON. Sin explicaciones, sin comentarios, sin backticks.

CONTINUIDAD: {continuity}"""

_USER_PROMPT = """Fragmento a convertir en guion:

{fragment}"""

# El mismo contrato que el prompt, en un formato que la gramática del modelo
# puede hacer cumplir; los dos tienen que cambiar juntos.
#
# Lo que importa son los `required` y los `minItems`: sin ellos `{}` es una
# respuesta válida, y medido contra qwen3:14b el modelo la elige en 2 de cada 5
# llamadas (BUG-A-04). Con el esquema es inalcanzable: 5 de 5 corridas
# devolvieron escenas.
_AUDIO_REF_SCHEMA = {
    "type": ["object", "null"],
    "properties": {
        "cue":     {"type": "string"},
        "solo_ms": {"type": "integer"},
    },
    "required": ["cue"],
}

GUION_SCHEMA = {
    "type": "object",
    "properties": {
        "sounds": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string", "enum": ["ambient", "ost", "fx"]},
                    "hint":    {"type": "string"},
                },
                "required": ["channel", "hint"],
            },
        },
        "scenes": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "chapter":           {"type": "integer"},
                    "chapter_title":     {"type": "string"},
                    "title":             {"type": "string"},
                    "emotion":           {"type": "string",
                                          "enum": [e.value for e in Emotion]},
                    "emotion_intensity": {"type": "number"},
                    # Omitirlos no los deja "libres": el modelo produce la
                    # forma que el esquema describe y deja de emitirlos. Medido:
                    # sin estos campos, las 39 escenas de la sesión real salieron
                    # con `ambient: null` pese a que el catálogo pedía 11.
                    "ambient": _AUDIO_REF_SCHEMA,
                    "ost":     _AUDIO_REF_SCHEMA,
                    "text": {"type": "array", "minItems": 1,
                             "items": {"type": "string"}},
                },
                # `chapter_title` en required por lo mismo: en properties no
                # alcanza, el modelo lo omite y el capítulo cae al genérico
                # "Capítulo 3".
                "required": ["chapter", "chapter_title", "title", "emotion",
                             "ambient", "text"],
            },
        },
    },
    "required": ["sounds", "scenes"],
}

_CONTINUITY_START = "es el comienzo de la sesión. Empezá en el capítulo 1, escena 1."
_CONTINUITY_MID = (
    "venís del capítulo {chapter} «{chapter_title}», que **ya lleva {escenas} escena(s)**, "
    "y la última fue «{scene}». Seguí desde ahí: no reinicies la numeración. {consejo}"
)

# Garantías del código, no sugerencias al modelo: con 4.000 caracteres a la
# vista no puede juzgar el largo del conjunto. Sin el piso, una sesión salió con
# 19 de 29 capítulos de una sola escena; sin el techo, la siguiente salió con 42
# escenas en un único capítulo y `--capitulo N` sin nada que elegir.
_MIN_SCENES_PER_CHAPTER = 3
_MAX_SCENES_PER_CHAPTER = 12

_FENCE_RE  = re.compile(r"^```[a-z]*\s*|\s*```$", re.MULTILINE)
_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

# El enriquecido agrega descripción, así que el resultado debe crecer. Más
# corto que esto = el modelo resumió o se comió contenido.
_MIN_LENGTH_RATIO = 0.8

# BUG-A-04: JSON válido pero vacío. Medido contra Ollama 0.32.5 + qwen3:14b,
# pasa en 3 de cada 6 corridas sobre el mismo fragmento, con y sin `num_ctx`
# explícito. Reintentar cambia el resultado; cambiar de modelo no.
_SIN_ESCENAS = (
    "El modelo devolvió una respuesta vacía: JSON válido pero sin ninguna escena.\n"
    "Es un fallo intermitente conocido (BUG-A-04): sobre el mismo texto, una "
    "corrida devuelve el guion y la siguiente devuelve '{}'.\n"
    "Volvé a intentar. Si se repite, probá bajar 'normalize_chunk_chars' en "
    "config.json para que cada llamada le pida menos al modelo."
)


@dataclass
class NormalizationReport:
    fragments: int = 0
    completed_fragments: int = 0
    chapters:  int = 0
    scenes:    int = 0
    sounds:    int = 0
    unassigned: int = 0
    shrunk:    list[str] = field(default_factory=list)
    failed_fragment: Optional[int] = None


class OllamaTranscriptNormalizer:
    def __init__(self, client: TextGenerator, chunk_chars: int = 4000):
        self.client = client
        self.chunk_chars = chunk_chars

    def normalize(self, text: str,
                  on_progress: Optional[Callable[[int, int], None]] = None
                  ) -> tuple[Guion, NormalizationReport]:
        fragments = split_into_fragments(text, self.chunk_chars)
        report = NormalizationReport(fragments=len(fragments))

        sounds: dict[str, dict] = {}
        scenes: list[dict] = []

        for index, fragment in enumerate(fragments, start=1):
            try:
                data = self._normalize_fragment(fragment, scenes, sounds, index)
            except SceneAnalysisError:
                if index == 1 or not scenes:
                    raise
                event("normalize.partial_save", level="warning",
                      fragment=index, total=len(fragments), scenes=len(scenes))
                report.failed_fragment = index
                report.completed_fragments = index - 1
                break

            _merge_sounds(sounds, data.get("sounds"))
            new_scenes = _merge_scenes(scenes, data.get("scenes"))

            if not new_scenes:
                event("normalize.empty_fragment", level="warning",
                      fragment=index, chars=len(fragment))
                if index == 1:
                    raise SceneAnalysisError(_SIN_ESCENAS)

            written = sum(len(_scene_text(scene)) for scene in new_scenes)
            if written < len(fragment) * _MIN_LENGTH_RATIO:
                report.shrunk.append(f"fragmento {index}")
                event("normalize.fragment_shrunk", level="warning",
                      fragment=index, antes=len(fragment), despues=written)

            report.completed_fragments = index
            if on_progress:
                on_progress(index, len(fragments))

        if not scenes:
            raise SceneAnalysisError(_SIN_ESCENAS)

        guion = parse({"sounds": sounds, "scenes": scenes})

        # El clamp de `_merge_scenes` decide con un fragmento a la vista; acá
        # ya están todas las escenas, así que los límites se pueden hacer
        # cumplir de verdad respetando los cortes que el modelo puso bien.
        rebalance_chapters(guion.scenes, _MIN_SCENES_PER_CHAPTER,
                           _MAX_SCENES_PER_CHAPTER)

        report.chapters = len(guion.chapters)
        report.scenes = len(guion.scenes)
        report.sounds = len(guion.sounds)
        report.unassigned = len(guion.unassigned_cues())
        return guion, report

    # ── Interno ───────────────────────────────────────────────────────────────

    def _normalize_fragment(self, fragment: str, scenes: list[dict],
                            sounds: dict[str, dict], index: int,
                            max_retries: int = 1) -> dict:
        last_error: Exception | None = None
        for attempt in range(1 + max_retries):
            try:
                raw = self.client.generate(
                    _USER_PROMPT.format(fragment=fragment),
                    SYSTEM_PROMPT.format(
                        known_codes=", ".join(sounds) or "ninguno todavía",
                        emotions=", ".join(e.value for e in Emotion),
                        continuity=_continuity(scenes),
                    ),
                    as_json=True,
                    schema=GUION_SCHEMA,
                ).strip()

                if not raw:
                    raise SceneAnalysisError(
                        f"El modelo devolvió vacío el fragmento {index} al armar el guion.")

                return _load_json(raw, index)
            except SceneAnalysisError as exc:
                last_error = exc
                if attempt < max_retries:
                    event("normalize.fragment_retry", level="warning",
                          fragment=index, attempt=attempt + 1, error=str(exc))

        if isinstance(last_error, TruncatedResponseError):
            # Si vuelve a truncar no es un problema del modelo: le pedimos más
            # de lo que puede contestar, así que el consejo va al revés que el
            # de un JSON malformado.
            raise TruncatedResponseError(
                f"El fragmento {index} no entra en la respuesta: {last_error}\n"
                f"El texto quedó cortado, no mal formado, así que un modelo más "
                f"grande escribiría más y truncaría antes.\n"
                f"Bajá 'normalize_chunk_chars' para pedirle menos por llamada, o "
                f"subí 'llm_num_predict' (y 'llm_num_ctx' con él, porque el "
                f"prompt y la respuesta comparten la misma ventana).") from last_error

        if last_error:
            raise last_error
        raise SceneAnalysisError(f"Error desconocido en fragmento {index}")


def _continuity(scenes: list[dict]) -> str:
    """Qué sabe el modelo del capítulo en curso al arrancar el fragmento
    siguiente. El dato clave es **cuántas escenas lleva acumuladas**: sin él no
    tiene con qué decidir si ya es hora de cerrarlo."""
    if not scenes:
        return _CONTINUITY_START

    last = scenes[-1]
    chapter = last.get("chapter", 1)
    en_curso = _scenes_in_chapter(scenes, chapter)

    # Decirle siempre "quedate donde estás" produjo una sesión de 42 escenas
    # en un solo capítulo.
    if en_curso < _MIN_SCENES_PER_CHAPTER:
        consejo = (f"**Quedate en el capítulo {chapter}**: recién arranca y todavía no "
                   f"tiene cuerpo suficiente.")
    elif en_curso >= _MAX_SCENES_PER_CHAPTER - 3:
        consejo = (f"El capítulo {chapter} ya está largo: **cerralo y abrí el "
                   f"{chapter + 1}** en cuanto la historia dé un giro razonable.")
    else:
        consejo = (f"Quedate en el capítulo {chapter} salvo que el fragmento arranque una "
                   f"parte claramente nueva de la historia (otro lugar, otro día, otro "
                   f"objetivo).")

    return _CONTINUITY_MID.format(
        chapter=chapter,
        chapter_title=last.get("chapter_title", "—"),
        escenas=en_curso,
        scene=last.get("title", "—"),
        consejo=consejo,
    )


def _load_json(raw: str, index: int) -> dict:
    """Tolera que el modelo envuelva el JSON en una línea de cortesía o en
    backticks: cortar el fragmento 19 de 28 por eso obligaría a rehacer los 18
    anteriores."""
    for candidate in (raw, _FENCE_RE.sub("", raw).strip()):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    match = _OBJECT_RE.search(raw)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    dump = _dump_raw(raw, index)
    event("normalize.invalid_json", level="error",
          fragment=index, chars=len(raw), volcado=dump.name)
    raise SceneAnalysisError(
        f"El modelo devolvió un JSON inválido en el fragmento {index} "
        f"({len(raw):,} caracteres).\n"
        f"La respuesta cruda quedó en {dump} para que puedas mirarla.\n"
        f"Si termina cortada a la mitad, es presupuesto de salida: subí "
        f"'llm_num_predict' o bajá 'normalize_chunk_chars'.")


def _dump_raw(raw: str, index: int) -> Path:
    """Sin esto, «JSON inválido» no deja nada que mirar y hay que volver a
    correr media hora de modelo. Mirando el final del volcado se distingue un
    JSON cortado de uno malformado."""
    directory = OUTPUT_DIR / "normalize-debug"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"fragmento-{index:03d}-{int(time.time())}.txt"
    try:
        path.write_text(raw, encoding="utf-8")
    except OSError as exc:                       # nunca tapar el error original
        event("normalize.dump_failed", level="warning",
              fragment=index, error=type(exc).__name__)
    return path


def _merge_sounds(catalog: dict[str, dict], incoming) -> None:
    """El primer `hint` gana: el modelo ya lo vio en contexto."""
    if not isinstance(incoming, dict):
        return

    for code, entry in incoming.items():
        if not isinstance(entry, dict) or code in catalog:
            continue
        catalog[code] = {
            "channel": str(entry.get("channel") or "ambient").lower(),
            "file":    entry.get("file") or None,
            "hint":    str(entry.get("hint") or ""),
        }


def _merge_scenes(scenes: list[dict], incoming) -> list[dict]:
    """Agrega las escenas del fragmento, renumerando y acotando el capítulo.

    El `scene_id` lo ponemos nosotros: el modelo pierde la cuenta entre llamadas
    y un id repetido haría que dos escenas compartan archivo de voz. El
    `chapter_title` se conserva mientras el capítulo no cambie, o el mismo
    número termina con títulos distintos según qué escena lo mire.
    """
    if not isinstance(incoming, list):
        return []

    added: list[dict] = []

    for raw in incoming:
        if not isinstance(raw, dict) or not _scene_text(raw):
            continue

        previas = scenes + added
        ultimo = previas[-1].get("chapter", 1) if previas else 1
        chapter = _clamp_chapter(raw.get("chapter"), ultimo, bool(previas),
                                 _scenes_in_chapter(previas, ultimo))

        raw["chapter"] = chapter
        raw["scene_id"] = len(previas) + 1
        if chapter == ultimo and previas:
            raw["chapter_title"] = _chapter_title(previas, chapter,
                                                  raw.get("chapter_title"))
        added.append(raw)

    scenes.extend(added)
    return added


def _clamp_chapter(raw, last: int, started: bool, en_curso: int) -> int:
    """El capítulo que le toca a la escena, sin creerle del todo al modelo."""
    try:
        chapter = int(raw)
    except (TypeError, ValueError):
        return last if started else 1

    if not started:
        return max(1, chapter)

    # Pasado el máximo se cierra igual, opine lo que opine el modelo.
    if en_curso >= _MAX_SCENES_PER_CHAPTER:
        return last + 1

    # Solo se habilita el siguiente cuando el actual ya juntó suficientes.
    techo = last + 1 if en_curso >= _MIN_SCENES_PER_CHAPTER else last
    return min(max(chapter, last), techo)


def _scenes_in_chapter(scenes: list[dict], chapter: int) -> int:
    total = 0
    for scene in reversed(scenes):
        if scene.get("chapter") != chapter:
            break
        total += 1
    return total


def _chapter_title(scenes: list[dict], chapter: int, propuesto) -> str:
    """El título con el que se abrió el capítulo; el del modelo solo si no hay."""
    for scene in scenes:
        if scene.get("chapter") == chapter and scene.get("chapter_title"):
            return scene["chapter_title"]
    return str(propuesto or f"Capítulo {chapter}")


def _scene_text(scene: dict) -> str:
    raw = scene.get("text")
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        return PARAGRAPH_SEPARATOR.join(str(p).strip() for p in raw if str(p).strip())
    return ""


def split_into_fragments(text: str, max_chars: int) -> list[str]:
    """La unidad es la **línea**, no el doble salto: las transcripciones reales
    separan párrafos con un solo salto, y partir por doble dejaba fragmentos de
    ~16k caracteres."""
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
    """Líneas no vacías, cortando por oración las que no entran."""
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
