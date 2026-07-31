"""
llamacpp_client.py — Modelo de lenguaje embebido, sin servidor externo.

Implementa el Protocol TextGenerator (app/domain/ports.py) cargando un archivo
.gguf en el propio proceso con llama.cpp. Es la alternativa a Ollama: no hay
nada que instalar como servicio, arrancar ni supervisar — si el .gguf está en
disco y el paquete está instalado, funciona.

La carga es diferida, igual que en los motores TTS: el modelo no toca la GPU
hasta la primera generación, y unload() libera la VRAM para que después entre
el motor de voz (RNF-04: un modelo grande a la vez).
"""
import gc
from pathlib import Path

from ..domain.ports import SceneAnalysisError
from .logging_util import event, log, notify

# Ventana de contexto. Tiene que cubrir el fragmento más grande que se manda
# (analysis_chunk_chars / normalize_chunk_chars) más la respuesta: 8k tokens da
# margen de sobra para los 6000 caracteres del análisis.
_N_CTX = 8192
_MAX_TOKENS = 4096


class LlamaCppClient:
    """Genera texto con un .gguf local vía llama_cpp.Llama."""

    def __init__(self, model_path: str | Path, n_ctx: int = _N_CTX,
                 n_gpu_layers: int = -1, max_tokens: int = _MAX_TOKENS):
        self.model_path   = str(model_path)
        self.n_ctx        = n_ctx
        self.n_gpu_layers = n_gpu_layers   # -1 = todas las capas a la GPU
        self.max_tokens   = max_tokens
        self._model  = None
        self._loaded = False

    def generate(self, prompt: str, system: str, as_json: bool = True) -> str:
        """
        as_json=True fuerza que el modelo responda un JSON válido (análisis de
        escenas). El normalizador pide Markdown, así que usa as_json=False.
        """
        try:
            self._load()
            extra = {"response_format": {"type": "json_object"}} if as_json else {}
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

        return response["choices"][0]["message"]["content"] or ""

    def unload(self) -> None:
        """Libera el modelo. La VRAM la administra llama.cpp, no torch."""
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
