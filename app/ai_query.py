"""
ai_query.py — Generador de queries de YouTube con Ollama.
Analiza la escena y sugiere búsquedas de música y efectos de sonido.
"""
import json
import re
import subprocess
from dataclasses import dataclass


@dataclass
class SceneQueries:
    ambient_queries: list[str]   # queries para efectos de ambiente
    ost_queries:     list[str]   # queries para música de fondo
    rationale:       str         # explicación del modelo


SYSTEM_PROMPT = """Eres un director de audio para audiolibros de rol y fantasía épica.
Tu tarea es generar queries de búsqueda de YouTube para encontrar música y efectos de sonido
que complementen una escena narrativa.

Responde SOLO con un JSON válido, sin texto adicional, sin backticks, sin comentarios:
{
  "ambient_queries": ["query1", "query2", "query3"],
  "ost_queries": ["query1", "query2", "query3"],
  "rationale": "breve explicación de por qué elegiste estos sonidos"
}

Reglas para los queries:
- ambient_queries: efectos de sonido de ambiente (taberna, lluvia, bosque, batalla, etc.)
  Ejemplo: "medieval tavern ambience sound effect no copyright"
- ost_queries: música instrumental de fondo acorde a la emoción
  Ejemplo: "epic orchestral fantasy music no copyright dark atmosphere"
- Siempre añade "no copyright" o "royalty free" al final de cada query
- Prefiere resultados largos (30min, 1hour) para loops continuos
- En inglés para mejores resultados en YouTube
- Máximo 3 queries por categoría"""


def _scene_to_prompt(scene: dict) -> str:
    return f"""Escena de D&D / fantasía épica con los siguientes datos:
- Título: {scene.get('title', '')}
- Lugar: {scene.get('location', '')}
- Hora del día: {scene.get('time_of_day', '')}
- Clima: {scene.get('weather', '')}
- Emoción dominante: {scene.get('emotion', '')}
- Atmósfera: {scene.get('atmosphere', '')}

Genera los queries de YouTube ideales para esta escena."""


class OllamaQueryGenerator:
    """Usa Ollama local para generar queries de YouTube según la escena."""

    def __init__(self, model: str = "llama3", host: str = "http://localhost:11434"):
        self.model = model
        self.host  = host
        self._ok: bool | None = None

    # ── Verificación ──────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        if self._ok is not None:
            return self._ok
        try:
            import urllib.request
            req = urllib.request.urlopen(f"{self.host}/api/tags", timeout=3)
            self._ok = req.status == 200
        except Exception:
            self._ok = False
        return self._ok

    def list_models(self) -> list[str]:
        try:
            import urllib.request, json as _json
            req  = urllib.request.urlopen(f"{self.host}/api/tags", timeout=5)
            data = _json.loads(req.read())
            return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []

    # ── Generación de queries ─────────────────────────────────────────────────

    def generate_queries(self, scene: dict) -> SceneQueries:
        """
        Genera queries de YouTube para la escena usando Ollama.
        Fallback a heurísticas si Ollama no está disponible.
        """
        if self.is_available():
            try:
                return self._ollama_generate(scene)
            except Exception:
                pass
        return self._heuristic_generate(scene)

    def _ollama_generate(self, scene: dict) -> SceneQueries:
        import urllib.request
        import urllib.error

        payload = json.dumps({
            "model":  self.model,
            "system": SYSTEM_PROMPT,
            "prompt": _scene_to_prompt(scene),
            "stream": False,
            "options": {
                "temperature": 0.4,
                "top_p":       0.9,
                "num_predict": 512,
            },
        }).encode()

        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())

        raw = data.get("response", "").strip()
        return self._parse_response(raw)

    def _parse_response(self, raw: str) -> SceneQueries:
        # Limpiar backticks y prefijos de markdown
        raw = re.sub(r"^```json\s*", "", raw)
        raw = re.sub(r"```\s*$",     "", raw)
        raw = raw.strip()

        parsed = json.loads(raw)
        return SceneQueries(
            ambient_queries=parsed.get("ambient_queries", [])[:3],
            ost_queries=    parsed.get("ost_queries",     [])[:3],
            rationale=      parsed.get("rationale",       ""),
        )

    # ── Heurísticas de fallback ───────────────────────────────────────────────

    def _heuristic_generate(self, scene: dict) -> SceneQueries:
        """Genera queries sin IA basado en metadatos de la escena."""
        emotion  = scene.get("emotion", "calma").lower()
        location = scene.get("location", "").lower()
        weather  = scene.get("weather",  "").lower()
        time_    = scene.get("time_of_day", "").lower()

        # ── Queries de ambiente ───────────────────────────────────────────────
        AMBIENT_MAP = {
            "taberna":  ["medieval tavern ambience 1 hour no copyright",
                         "fantasy inn sound effects royalty free"],
            "bosque":   ["forest ambience night sounds 1 hour no copyright",
                         "enchanted forest ambient sound royalty free"],
            "ciudad":   ["medieval city ambience sound effect no copyright",
                         "fantasy town market sounds royalty free"],
            "cueva":    ["cave ambience dripping water echo no copyright",
                         "dungeon sound effects royalty free 1 hour"],
            "batalla":  ["battle ambience war sound effects no copyright",
                         "medieval battle sounds royalty free"],
            "castillo": ["castle dungeon ambience no copyright",
                         "gothic castle sound effects royalty free"],
        }
        WEATHER_MAP = {
            "lluvia":    ["rain ambience indoor no copyright 1 hour"],
            "tormenta":  ["thunderstorm ambience no copyright 1 hour"],
            "niebla":    ["foggy mist ambience mysterious sound no copyright"],
            "nieve":     ["winter snow wind ambience no copyright"],
        }

        ambient = []
        for key, queries in AMBIENT_MAP.items():
            if key in location:
                ambient.extend(queries[:2])
                break
        if not ambient:
            ambient = ["fantasy ambient sound effects no copyright 1 hour"]

        for key, queries in WEATHER_MAP.items():
            if key in weather:
                ambient.extend(queries[:1])

        # ── Queries de OST ────────────────────────────────────────────────────
        EMOTION_MAP = {
            "tensión":    ["tense dark orchestral music no copyright",
                           "suspense fantasy music royalty free"],
            "misterio":   ["mysterious ambient fantasy music no copyright",
                           "dark mystery orchestral royalty free 1 hour"],
            "alegría":    ["happy uplifting fantasy music no copyright",
                           "cheerful medieval tavern music royalty free"],
            "tristeza":   ["sad emotional orchestral music fantasy no copyright",
                           "melancholic piano fantasy royalty free"],
            "acción":     ["epic action battle music no copyright",
                           "intense combat fantasy music royalty free"],
            "calma":      ["calm peaceful fantasy ambient music no copyright",
                           "relaxing medieval music royalty free 1 hour"],
            "épico":      ["epic orchestral fantasy music no copyright 1 hour",
                           "cinematic adventure music royalty free"],
            "peligro":    ["danger tense dark music fantasy no copyright",
                           "horror suspense orchestral royalty free"],
            "revelación": ["epic reveal orchestral music no copyright",
                           "cinematic discovery theme royalty free"],
        }
        ost = EMOTION_MAP.get(emotion, [
            "fantasy orchestral music no copyright 1 hour",
            "epic adventure music royalty free",
        ])

        return SceneQueries(
            ambient_queries=ambient[:3],
            ost_queries=ost[:3],
            rationale=f"Heurística: {location or 'genérico'} / {emotion} / {weather or 'sin clima'}",
        )


# ── Import necesario dentro del módulo ───────────────────────────────────────
import json
