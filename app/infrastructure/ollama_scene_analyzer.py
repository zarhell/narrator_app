"""
ollama_scene_analyzer.py — Análisis de escenas vía un modelo local en Ollama.

Reemplaza el análisis previo con Claude/heurístico (RF-01, DT-10): un único
camino, siempre a través de un modelo local, sin fallback silencioso. Reutiliza
el fragmentado por encabezados Markdown (mejor granularidad que un chunking
ciego por caracteres) ya validado antes — lo que cambia es que la metadata de
cada fragmento la produce Ollama, no un conteo de palabras clave.
"""
import json
import re
from typing import Optional

from .config import AMBIENT_DIR, OST_DIR, list_audio_files
from ..domain.ports import ProgressCallback, SceneAnalysisError, TextGenerator
from ..domain.scene_loader import Scene

SYSTEM_PROMPT_TEMPLATE = """Eres un director de audio para audiolibros de fantasía épica.
Tu tarea es analizar fragmentos de texto y devolver SOLO un JSON válido, sin texto adicional.

Los archivos de sonido ambiente disponibles son: {ambient_files}
Los archivos de OST disponibles son: {ost_files}

Para cada fragmento devuelve exactamente este JSON:
{{
  "title": "<título corto de la escena>",
  "location": "<nombre del lugar>",
  "time_of_day": "<amanecer|mañana|tarde|noche|medianoche>",
  "weather": "<claro|nublado|lluvia|tormenta|niebla|nieve>",
  "atmosphere": "<descripción ambiental evocadora en 2-3 oraciones: incluye olores, temperatura, sonidos del entorno, sensaciones físicas>",
  "emotion": "<tensión|misterio|alegría|tristeza|acción|calma|épico|peligro|revelación>",
  "emotion_intensity": <float 0.0-1.0, qué tan intensa es la emoción>,
  "ambient_file": "<sugerencia: nombre exacto del archivo de ambiente más apropiado, o null>",
  "ost_file": "<sugerencia: nombre exacto del archivo OST más apropiado, o null>",
  "ambient_intro_description": "<frase narrativa en español para leer ANTES del texto: describe el ambiente con detalle sensorial>",
  "dialogue_tags": ["<no verbales presentes en el fragmento, ej: [laughs], [sighs] — lista vacía si no hay>"]
}}

Las sugerencias de ambient_file/ost_file son solo orientativas: la asignación final de audio la hace el usuario a mano.
Devuelve SOLO el JSON. Sin explicaciones. Sin markdown. Sin backticks."""

_HEADING_RE       = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_SCENE_PREFIX_RE  = re.compile(r"^ESCENA\s*—\s*", re.IGNORECASE)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"_{4,}", "", text)
    text = re.sub(r"\.{4,}", ".", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_for_analysis(text: str, max_chars: int) -> list[str]:
    """Divide el texto en bloques por párrafo, sin cortar uno a la mitad."""
    paragraphs = text.split("\n\n")
    chunks, current = [], ""
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        if len(current) + len(p) + 2 <= max_chars:
            current += ("\n\n" if current else "") + p
        else:
            if current:
                chunks.append(current)
            current = p
    if current:
        chunks.append(current)
    return chunks


def split_by_headings(text: str, fallback_max_chars: int) -> list[tuple[str, str]]:
    """
    Divide por encabezados Markdown de nivel 2 (## PRÓLOGO/CAPÍTULO) y 3
    (### ESCENA). Sin encabezados, cae a split_for_analysis por párrafo.
    Solo decide los LÍMITES de cada fragmento; la metadata la produce Ollama.
    """
    headings = [(len(m.group(1)), m.group(2).strip(), m.start(), m.end())
                for m in _HEADING_RE.finditer(text) if len(m.group(1)) in (2, 3)]
    if not headings:
        return [(f"Fragmento {i + 1}", chunk)
                for i, chunk in enumerate(split_for_analysis(text, fallback_max_chars))]

    fragments: list[tuple[str, str]] = []
    pending_chapter: Optional[str] = None

    for i, (level, heading, _start, end) in enumerate(headings):
        body_end = headings[i + 1][2] if i + 1 < len(headings) else len(text)
        body = text[end:body_end].strip()

        if level == 2:
            pending_chapter = heading
            if body:
                fragments.append((heading, body))
                pending_chapter = None
            continue

        name = _SCENE_PREFIX_RE.sub("", heading).strip() or heading
        if pending_chapter and name.lower() not in pending_chapter.lower():
            title = f"{pending_chapter} — {name}"
        else:
            title = pending_chapter or name
        pending_chapter = None
        if body:
            fragments.append((title, body))

    return fragments


class OllamaSceneAnalyzer:
    """Implementa el Protocol SceneAnalyzer (app/domain/ports.py) con un LLM local."""

    def __init__(self, client: TextGenerator, chunk_chars: int = 6000):
        self.client = client
        self.chunk_chars = chunk_chars

    def analyze(self, text: str, on_progress: Optional[ProgressCallback] = None) -> list[Scene]:
        fragments = split_by_headings(clean_text(text), self.chunk_chars)
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            ambient_files=list_audio_files(AMBIENT_DIR),
            ost_files=list_audio_files(OST_DIR),
        )

        scenes: list[Scene] = []
        for i, (title, fragment) in enumerate(fragments):
            scene_id = i + 1
            user_prompt = f"Escena {scene_id} — {title}. Analiza este fragmento:\n\n{fragment}"
            data = self._ask_ollama(user_prompt, system_prompt, scene_id)
            scene = self._to_scene(scene_id, title, fragment, data)
            scenes.append(scene)
            if on_progress:
                on_progress(scene_id, len(fragments), scene.title)

        return scenes

    def _ask_ollama(self, prompt: str, system: str, scene_id: int) -> dict:
        raw_text = self.client.generate(prompt, system)
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise SceneAnalysisError(
                f"Ollama devolvió un JSON inválido en la escena {scene_id}: {exc}") from exc

    def _to_scene(self, scene_id: int, title: str, fragment: str, data: dict) -> Scene:
        return Scene(
            scene_id=scene_id,
            title=data.get("title") or title,
            location=data.get("location", ""),
            time_of_day=data.get("time_of_day", ""),
            weather=data.get("weather", ""),
            atmosphere=data.get("atmosphere", ""),
            emotion=data.get("emotion", "calma"),
            emotion_intensity=float(data.get("emotion_intensity", 1.0)),
            ambient_file=data.get("ambient_file"),
            ost_file=data.get("ost_file"),
            ambient_intro_description=data.get("ambient_intro_description", ""),
            original_text=data.get("original_text") or fragment,
            dialogue_tags=data.get("dialogue_tags", []),
        )
