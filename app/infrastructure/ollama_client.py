"""
ollama_client.py — Cliente HTTP mínimo para un servidor Ollama local.

Vía urllib (stdlib), sin sumar dependencias. Asume que el servidor ya corre:
quién lo verifica es llm.py.

La ventana de contexto se manda explícita (RF-19). Sin `options.num_ctx` rige
el default de la instalación, que puede quedar corto (medido: unas 2.220 tokens
solo de entrada), y cuando el prompt desborda Ollama lo **trunca por
izquierda** — justo donde va el system prompt con las reglas del formato. No
arregla BUG-A-04: eso se midió y pasa igual con `num_ctx` explícito.
"""
import json
import urllib.error
import urllib.request

from ..domain.ports import SceneAnalysisError, TruncatedResponseError
from .logging_util import event

# El valor real sale de config, compartido con el backend de llama.cpp.
_NUM_CTX     = 8192
_NUM_PREDICT = 4096


class HttpOllamaClient:
    def __init__(self, host: str, model: str, timeout_s: float = 120.0,
                 num_ctx: int = _NUM_CTX, num_predict: int = _NUM_PREDICT):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        self.num_predict = num_predict

    def generate(self, prompt: str, system: str, as_json: bool = True,
                 schema: dict | None = None) -> str:
        body = json.dumps(self._payload(prompt, system, as_json, schema)).encode("utf-8")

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

        self._check_truncation(payload)
        return payload.get("response", "")

    def _check_truncation(self, payload: dict) -> None:
        """Sin mirar `done_reason`, una respuesta cortada llega como «JSON
        inválido» y manda a buscar el problema a la calidad del modelo, en vez
        de al presupuesto de salida que le dimos nosotros."""
        if payload.get("done_reason") != "length":
            return

        generated = payload.get("eval_count")
        event("ollama.truncated", level="error", model=self.model,
              generados=generated, tope=self.num_predict)
        raise TruncatedResponseError(
            f"El modelo llegó al tope de {self.num_predict} tokens de respuesta "
            f"(generó {generated}) y quedó cortada a la mitad.")

    def _payload(self, prompt: str, system: str, as_json: bool,
                 schema: dict | None = None) -> dict:
        """Aparte para poder verificarlo sin red. `format` acepta las dos formas
        de Ollama: `"json"` libre o un esquema completo, que gana cuando está
        porque es estrictamente más específico."""
        payload = {
            "model":   self.model,
            "system":  system,
            "prompt":  prompt,
            "stream":  False,
            "options": {
                "num_ctx":     self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        if schema:
            payload["format"] = schema
        elif as_json:
            payload["format"] = "json"
        return payload
