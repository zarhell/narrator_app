"""
llm.py — Construcción y diagnóstico del modelo de lenguaje (RF-12, RF-19).

`build_text_generator()` es el único lugar donde se construye el cliente, así
que quien lo usa no sabe si detrás hay un servidor Ollama o un .gguf en
proceso. `llm_status()` responde antes de arrancar el pipeline si el modelo
está disponible y, si no, cuál de los motivos es: sin eso el usuario se entera
a mitad de camino con un error de conexión que asume que Ollama está instalado.
"""
import importlib.util
import json
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..domain.ports import TextGenerator
from .config import AppConfig
from .llamacpp_client import LlamaCppClient
from .logging_util import event
from .ollama_client import HttpOllamaClient

OLLAMA   = "ollama"
LLAMACPP = "llamacpp"
BACKENDS = (OLLAMA, LLAMACPP)

_TAGS_TIMEOUT_S = 3.0   # sonda: si no contesta rápido, no está corriendo

_SWITCH_HINT = ('O cambiá "llm_backend" a "llamacpp" en config.json para cargar '
                'un .gguf local y no depender de ningún servidor.')


@dataclass(frozen=True)
class LlmStatus:
    ready:   bool
    backend: str
    detail:  str
    fix:     str = ""


# ── Construcción ──────────────────────────────────────────────────────────────

def build_text_generator(cfg: AppConfig, timeout_s: float = 120.0, *,
                         normalization: bool = False) -> TextGenerator:
    """`timeout_s` solo aplica a Ollama (llama.cpp corre in-process). La
    ventana de contexto va a los dos, en un solo lugar, para que no vuelvan a
    divergir (RF-19)."""
    model, model_path = _selection(cfg, normalization)
    if _backend(cfg) == LLAMACPP:
        return LlamaCppClient(model_path, n_ctx=cfg.llm_num_ctx,
                              max_tokens=cfg.llm_num_predict)
    return HttpOllamaClient(cfg.ollama_host, model, timeout_s=timeout_s,
                            num_ctx=cfg.llm_num_ctx,
                            num_predict=cfg.llm_num_predict)


# ── Preflight ─────────────────────────────────────────────────────────────────

def llm_status(cfg: AppConfig, *, normalization: bool = False) -> LlmStatus:
    """Diagnostica el backend configurado sin cargar el modelo."""
    backend = _backend(cfg)
    status = (_llamacpp_status(cfg, normalization) if backend == LLAMACPP
              else _ollama_status(cfg, normalization))

    if not status.ready:
        event("llm.unavailable", level="warning",
              backend=status.backend, detail=status.detail)
    return status


def _ollama_status(cfg: AppConfig, normalization: bool) -> LlmStatus:
    model, _ = _selection(cfg, normalization)

    if not shutil.which(OLLAMA):
        return LlmStatus(
            False, OLLAMA,
            "Ollama no está instalado: no hay binario 'ollama' en el PATH.",
            f"Instalalo desde https://ollama.com y después: ollama pull {model}\n"
            f"{_SWITCH_HINT}",
        )

    tags = _ollama_tags(cfg.ollama_host)
    if tags is None:
        return LlmStatus(
            False, OLLAMA,
            f"Ollama está instalado pero no responde en {cfg.ollama_host}.",
            "Arrancá el servidor: ollama serve",
        )

    if not _has_model(tags, model):
        installed = ", ".join(tags) or "ninguno"
        return LlmStatus(
            False, OLLAMA,
            f"Ollama corre pero no tiene el modelo '{model}' "
            f"(instalados: {installed}).",
            f"Bajalo: ollama pull {model}\n"
            f"O poné en 'ollama_model' uno de los que ya tenés.",
        )

    return LlmStatus(True, OLLAMA, f"{model} @ {cfg.ollama_host}")


def _llamacpp_status(cfg: AppConfig, normalization: bool) -> LlmStatus:
    _, model_path = _selection(cfg, normalization)
    field = "normalize_model_path / llm_model_path" if normalization else "llm_model_path"

    # find_spec en vez de importar: es una sonda, no tiene por qué cargar CUDA.
    if importlib.util.find_spec("llama_cpp") is None:
        return LlmStatus(
            False, LLAMACPP,
            "Falta el paquete llama-cpp-python.",
            "pip install llama-cpp-python --extra-index-url "
            "https://abetlen.github.io/llama-cpp-python/whl/cu124\n"
            "En Windows conviene el wheel precompilado: compilar desde "
            "fuente es frágil.",
        )

    if not model_path:
        return LlmStatus(
            False, LLAMACPP,
            f"No hay modelo configurado: '{field}' está vacío.",
            "Bajá un .gguf (con 12 GB de VRAM entra un 7B-8B en Q5) a "
            "models/llm/ y poné su ruta en config.json.",
        )

    if not Path(model_path).is_file():
        return LlmStatus(
            False, LLAMACPP,
            f"No existe el .gguf en {model_path}.",
            f"Corregí '{field}' en config.json, o bajá el modelo a esa ruta.",
        )

    return LlmStatus(True, LLAMACPP, f"{Path(model_path).name} (llama.cpp, local)")


# ── Interno ───────────────────────────────────────────────────────────────────

def _backend(cfg: AppConfig) -> str:
    value = (cfg.llm_backend or OLLAMA).strip().lower()
    if value not in BACKENDS:
        event("llm.unknown_backend", level="warning",
              backend=value, usando=OLLAMA)
        return OLLAMA
    return value


def _selection(cfg: AppConfig, normalization: bool) -> tuple[str, str]:
    """(modelo de Ollama, ruta del .gguf) de cada tarea. Normalizar escribe
    prosa que el narrador lee en voz alta, así que conviene un modelo más
    grande que el del análisis (RF-12). Vacío = usa el del análisis."""
    if normalization:
        return (cfg.normalize_model or cfg.ollama_model,
                cfg.normalize_model_path or cfg.llm_model_path)
    return cfg.ollama_model, cfg.llm_model_path


def _ollama_tags(host: str) -> Optional[list[str]]:
    """Modelos instalados según /api/tags, o None si el servidor no responde."""
    try:
        request = urllib.request.Request(f"{host.rstrip('/')}/api/tags")
        with urllib.request.urlopen(request, timeout=_TAGS_TIMEOUT_S) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    return [m.get("name", "") for m in payload.get("models", []) if m.get("name")]


def _has_model(tags: list[str], model: str) -> bool:
    """Ollama nombra los modelos con tag ('llama3:latest'); la config casi
    siempre los escribe sin él ('llama3'). Sin tag se compara la base."""
    if ":" in model:
        return model in tags
    return any(tag.split(":")[0] == model for tag in tags)
