"""
llamacpp_client.py — Modelo de lenguaje embebido, sin servidor externo.

Carga un .gguf en el propio proceso. La carga es diferida, igual que en los
motores TTS: no toca la GPU hasta la primera generación, y `unload()` libera la
VRAM para que después entre el motor de voz (RNF-04: un modelo grande a la vez).
"""
import gc
from pathlib import Path

from ..domain.ports import SceneAnalysisError, TruncatedResponseError
from .logging_util import event, log, notify

# El valor real sale de config, compartido con el backend de Ollama (RF-19).
_N_CTX = 8192
_MAX_TOKENS = 4096


class LlamaCppClient:
    def __init__(self, model_path: str | Path, n_ctx: int = _N_CTX,
                 n_gpu_layers: int = -1, max_tokens: int = _MAX_TOKENS):
        self.model_path   = str(model_path)
        self.n_ctx        = n_ctx
        self.n_gpu_layers = n_gpu_layers   # -1 = todas las capas a la GPU
        self.max_tokens   = max_tokens
        self._model  = None
        self._loaded = False

    def generate(self, prompt: str, system: str, as_json: bool = True,
                 schema: dict | None = None) -> str:
        """`schema` fuerza la forma, que es lo que impide la respuesta vacía
        `{}` (BUG-A-04); `as_json` solo garantiza sintaxis."""
        try:
            self._load()
            extra = {}
            if as_json or schema:
                formato = {"type": "json_object"}
                if schema:
                    formato["schema"] = schema
                extra = {"response_format": formato}
            response = self._model.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": prompt},
                ],
                max_tokens=self.max_tokens,
                **extra,
            )
        except Exception as exc:
            event("llm.failure", level="error", backend="llamacpp",
                  model=Path(self.model_path).name, error=type(exc).__name__)
            raise SceneAnalysisError(
                f"llama.cpp falló con {self.model_path}: {exc}") from exc

        choice = response["choices"][0]
        if choice.get("finish_reason") == "length":
            event("llamacpp.truncated", level="error",
                  model=Path(self.model_path).name, tope=self.max_tokens)
            raise TruncatedResponseError(
                f"El modelo llegó al tope de {self.max_tokens} tokens de respuesta "
                f"y quedó cortada a la mitad.")

        return choice["message"]["content"] or ""

    def unload(self) -> None:
        """La VRAM la administra llama.cpp, no torch."""
        if self._loaded:
            self._model  = None
            self._loaded = False
            gc.collect()
            log.info("llama.cpp descargado de memoria")

    # ── Interno ───────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._loaded:
            return
        notify("info", f"Cargando {Path(self.model_path).name} (llama.cpp)...")
        from llama_cpp import Llama

        self._model = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            verbose=False,
        )
        self._loaded = True
