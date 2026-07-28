"""
ollama_client.py — Cliente HTTP mínimo para un servidor Ollama local.

Implementa el Protocol OllamaClient (app/ports.py) vía urllib (stdlib),
sin sumar una dependencia nueva al proyecto (RF-05: sin API keys de nube).
"""
import json
import urllib.error
import urllib.request

from ..domain.ports import SceneAnalysisError


class HttpOllamaClient:
    """Pega al endpoint REST /api/generate de un Ollama corriendo en local."""

    def __init__(self, host: str, model: str, timeout_s: float = 120.0):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def generate(self, prompt: str, system: str) -> str:
        body = json.dumps({
            "model":  self.model,
            "system": system,
            "prompt": prompt,
            "format": "json",
            "stream": False,
        }).encode("utf-8")

        request = urllib.request.Request(
            f"{self.host}/api/generate", data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise SceneAnalysisError(
                f"No se pudo contactar a Ollama en {self.host}: {exc}") from exc

        return payload.get("response", "")
