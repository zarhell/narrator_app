"""
scene_analyzer.py — Análisis de escenas, con o sin Claude.

Migra la FASE 1 del pipeline que antes vivía en el notebook de Colab
(narrador_cinematografico_colab.ipynb, CELDAS 4-5) a este repo: limpia el
texto de la sesión y produce scene_map.json.

Dos modos, igual que OllamaQueryGenerator con Ollama/heurísticas (ai_query.py):
  - Con anthropic_api_key configurada: Claude analiza cada fragmento y
    devuelve metadatos ricos (lugar, hora, clima, emoción, atmósfera, SSML).
  - Sin API key: modo heurístico y gratuito, pensado para texto ya
    normalizado con encabezados Markdown (## CAPÍTULO/PRÓLOGO, ### ESCENA).
    Usa esos encabezados como límites de escena reales (mejor granularidad
    que un chunking ciego por caracteres) y adivina la emoción por palabras
    clave. No genera atmósfera/SSML/sonidos sugeridos: esos campos quedan
    vacíos y se completan luego a mano o vía YouTube Manager.
"""
import json
import re
import time
from pathlib import Path
from typing import Callable, Optional

from .config       import AppConfig, AMBIENT_DIR, OST_DIR, list_audio_files
from .logging_util import log, notify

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
  "ambient_file": "<nombre exacto del archivo de ambiente más apropiado o null>",
  "ost_file": "<nombre exacto del archivo OST más apropiado o null>",
  "ambient_intro_description": "<frase narrativa en español para leer ANTES del texto: describe el ambiente con detalle sensorial>",
  "dialogue_tags": ["<no verbales presentes en el fragmento, ej: [laughs], [sighs] — lista vacía si no hay>"],
  "ssml": "<el texto del fragmento convertido a SSML para Azure TTS (fallback), con <break> para pausas y <emphasis> en momentos dramáticos>",
  "original_text": "<el texto original sin modificar>"
}}

Reglas SSML:
- Usa <break time='500ms'/> después de comas importantes
- Usa <break time='1s'/> entre párrafos o momentos de tensión
- Usa <break time='2s'/> en revelaciones dramáticas o muertes
- Usa <emphasis level='strong'> en nombres propios importantes y frases clave
- Usa <prosody rate='-10%'> en momentos lentos/contemplativos
- Usa <prosody rate='10%'> en momentos de acción o urgencia
- El SSML debe estar envuelto en <speak version='1.0' xml:lang='es-ES'><voice name='{narrator_voice}'>...</voice></speak>

Devuelve SOLO el JSON. Sin explicaciones. Sin markdown. Sin backticks."""

# Palabras clave por emoción para el modo heurístico (sin API).
_EMOTION_KEYWORDS: dict[str, list[str]] = {
    "peligro":    ["peligro", "amenaza", "muerte", "morir", "sangre", "veneno", "trampa"],
    "acción":     ["batalla", "combate", "espada", "atacó", "atacar", "lucha", "golpe", "corrió", "esquivó"],
    "tensión":    ["tensión", "nervios", "silencio incómodo", "temblor", "sospecha", "cuidado"],
    "misterio":   ["misterio", "extraño", "desconocido", "sombra", "oculto", "secreto", "enigma"],
    "tristeza":   ["triste", "lágrima", "lloró", "dolor", "pérdida", "murió", "luto", "melancolía"],
    "alegría":    ["alegría", "sonrió", "carcajada", "celebr", "fiesta", "feliz", "risas"],
    "épico":      ["legendario", "leyenda", "heroico", "gloria", "destino", "profecía"],
    "revelación": ["descubrió", "reveló", "verdad", "en realidad", "resultó ser"],
}

# Encabezados Markdown de capítulo/prólogo vs. escena (texto ya normalizado).
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_CHAPTER_MARK_RE = re.compile(r"^(PRÓLOGO|CAPÍTULO\s+\S+)\b", re.IGNORECASE)
_SCENE_PREFIX_RE = re.compile(r"^ESCENA\s*—\s*", re.IGNORECASE)


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"_{4,}", "", text)
    text = re.sub(r"\.{4,}", ".", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_for_analysis(text: str, max_chars: int) -> list[str]:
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


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """
    Divide por encabezados Markdown de nivel 2 (## PRÓLOGO/CAPÍTULO) y 3
    (### ESCENA), que es como quedó normalizado sesion_dnd_1_normalizado.md.
    El encabezado de capítulo se antepone a la primera escena del capítulo
    para que SceneLoader._group_chapters() lo detecte. Si el texto no tiene
    encabezados, cae a _split_for_analysis por párrafo.
    """
    headings = [(len(m.group(1)), m.group(2).strip(), m.start(), m.end())
                for m in _HEADING_RE.finditer(text) if len(m.group(1)) in (2, 3)]
    if not headings:
        return [(f"Fragmento {i+1}", chunk)
                for i, chunk in enumerate(_split_for_analysis(text, 6000))]

    scenes: list[tuple[str, str]] = []
    pending_chapter: Optional[str] = None

    for i, (level, heading, _start, end) in enumerate(headings):
        body_end = headings[i + 1][2] if i + 1 < len(headings) else len(text)
        body = text[end:body_end].strip()

        if level == 2:
            pending_chapter = heading
            if body:  # capítulo con prosa propia antes de su primera escena
                scenes.append((heading, body))
                pending_chapter = None
            continue

        # level == 3 (### ESCENA — ...)
        name = _SCENE_PREFIX_RE.sub("", heading).strip() or heading
        if pending_chapter and name.lower() not in pending_chapter.lower():
            title = f"{pending_chapter} — {name}"
        else:
            title = pending_chapter or name
        pending_chapter = None
        if body:
            scenes.append((title, body))

    return scenes


def _guess_emotion(text: str) -> str:
    lowered = text.lower()
    scores = {emo: sum(lowered.count(kw) for kw in kws)
              for emo, kws in _EMOTION_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "calma"


class SceneAnalyzer:
    """Convierte un .txt/.md de sesión en scene_map.json, con o sin Claude."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

    def is_available(self) -> bool:
        """True si hay Anthropic API Key configurada (modo Claude)."""
        return bool(self.cfg.anthropic_api_key)

    def analyze(
        self,
        text_path: str | Path,
        out_path: Optional[str | Path] = None,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
    ) -> int:
        """
        Analiza el texto en text_path y escribe scene_map.json en out_path
        (por defecto cfg.scene_map_path, dentro del repo). Devuelve el
        número de escenas generadas. on_progress(escena, total, título) se
        llama tras completar cada escena/fragmento.

        Usa Claude si hay anthropic_api_key configurada; si no, cae al modo
        heurístico (gratuito, sin llamadas de red) descrito en el docstring
        del módulo.
        """
        text_path = Path(text_path)
        raw = text_path.read_text(encoding="utf-8", errors="replace")
        full_text = _clean_text(raw)

        if self.is_available():
            scene_map = self._analyze_with_claude(full_text, on_progress)
        else:
            notify("warning",
                   "Sin Anthropic API Key: usando modo heurístico "
                   "(divide por encabezados, sin atmósfera/SSML enriquecidos)")
            scene_map = self._analyze_heuristic(full_text, on_progress)

        out = Path(out_path) if out_path else Path(self.cfg.scene_map_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(scene_map, f, ensure_ascii=False, indent=2)

        notify("info", f"scene_map.json generado con {len(scene_map)} escenas en {out}")
        return len(scene_map)

    # ── Modo Claude ───────────────────────────────────────────────────────────

    def _analyze_with_claude(
        self, full_text: str, on_progress: Optional[Callable[[int, int, str], None]],
    ) -> list[dict]:
        import anthropic   # import perezoso: no requerido en modo heurístico

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            ambient_files=list_audio_files(AMBIENT_DIR),
            ost_files=list_audio_files(OST_DIR),
            narrator_voice=self.cfg.narrator_voice,
        )

        chunks = _split_for_analysis(full_text, self.cfg.analysis_chunk_chars)
        client = anthropic.Anthropic(api_key=self.cfg.anthropic_api_key)

        scene_map: list[dict] = []
        for i, chunk in enumerate(chunks):
            scene_id = i + 1
            user_msg = f"Escena {scene_id}. Analiza este fragmento:\n\n{chunk}"

            response = client.messages.create(
                model=self.cfg.claude_model,
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw_json = response.content[0].text.strip()
            raw_json = re.sub(r"^```json\s*", "", raw_json)
            raw_json = re.sub(r"```\s*$", "", raw_json)

            try:
                scene = json.loads(raw_json)
                scene["scene_id"] = scene_id
            except json.JSONDecodeError as exc:
                log.error("Error parseando JSON de Claude en fragmento %s: %s", scene_id, exc)
                scene = {"scene_id": scene_id, "original_text": chunk, "ssml": "", "error": str(exc)}

            scene_map.append(scene)
            if on_progress:
                on_progress(scene_id, len(chunks), scene.get("title", "sin título"))
            time.sleep(1.0)   # cortesía con el rate limit de la API

        return scene_map

    # ── Modo heurístico (sin API) ────────────────────────────────────────────

    def _analyze_heuristic(
        self, full_text: str, on_progress: Optional[Callable[[int, int, str], None]],
    ) -> list[dict]:
        scenes = _split_by_headings(full_text)
        scene_map: list[dict] = []

        for i, (title, text) in enumerate(scenes):
            scene_id = i + 1
            scene = {
                "scene_id": scene_id,
                "title": title,
                "location": "",
                "time_of_day": "",
                "weather": "",
                "atmosphere": "",
                "emotion": _guess_emotion(text),
                "emotion_intensity": 1.0,
                "ambient_file": None,
                "ost_file": None,
                "ambient_intro_description": "",
                "dialogue_tags": [],
                "ssml": "",
                "original_text": text,
            }
            scene_map.append(scene)
            if on_progress:
                on_progress(scene_id, len(scenes), title)

        return scene_map
