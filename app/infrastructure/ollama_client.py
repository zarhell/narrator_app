"""
ollama_client.py — Cliente HTTP mínimo para un servidor Ollama local.

Implementa el Protocol TextGenerator (app/domain/ports.py) vía urllib (stdlib),
sin sumar una dependencia nueva al proyecto (RF-05: sin API keys de nube).

Este cliente asume que el servidor ya está corriendo: quién decide usarlo y
quién verifica que exista es app/infrastructure/llm.py.
"""
import json
import urllib.error
import urllib.request

from ..domain.ports import SceneAnalysisError
from .logging_util import event


class HttpOllamaClient:
    """Pega al endpoint REST /api/generate de un Ollama corriendo en local."""

    def __init__(self, host: str, model: str, timeout_s: float = 120.0):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def generate(self, prompt: str, system: str, as_json: bool = True) -> str:
        """
        as_json=True fuerza que el modelo responda un JSON válido (análisis de
        escenas). El normalizador pide Markdown, así que usa as_json=False.
        """
        payload_request = {
            "model":  self.model,
            "system": system,
            "prompt": prompt,
            "stream": False,
        }
        if as_json:
            payload_request["format"] = "json"
        body = json.dumps(payload_request).encode("utf-8")

        request = urllib.request.Request(
            f"{self.host}/api/generate", data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            event("ollama.unreachable", level="error", host=self.host,
                  model=self.model, error=type(exc).__name__)
            raise SceneAnalysisError(
                f"No se pudo contactar a Ollama en {self.host}: {exc}") from exc

        return payload.get("response", "")
