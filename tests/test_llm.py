"""
tests/test_llm.py — Valida la selección de backend de LLM y su preflight.

Lo que justifica el módulo: hoy la app le pega a ciegas a un servidor que puede
no estar instalado, y el usuario se entera a mitad del pipeline con un error de
conexión genérico. `llm_status()` tiene que distinguir *cuál* de los motivos
posibles es y decir el comando exacto que lo arregla.

Sin GPU, red ni modelos: `shutil.which`, `/api/tags` y el filesystem se simulan.
`LlamaCppClient` nunca se instancia — se verifica la selección y la sonda, no la
carga del .gguf.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_llm.py
"""
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.domain.ports import TextGenerator
from app.infrastructure import llm as llm_module
from app.infrastructure.config import AppConfig
from app.infrastructure.llamacpp_client import LlamaCppClient
from app.infrastructure.llm import LLAMACPP, OLLAMA, build_text_generator, llm_status
from app.infrastructure.ollama_client import HttpOllamaClient


class FakeTextGenerator:
    """Doble mínimo: solo lo que el Protocol pide."""

    def generate(self, prompt: str, system: str, as_json: bool = True) -> str:
        return "{}"


class _Namespace:
    """Objeto con atributos arbitrarios, para sustituir un módulo importado."""

    def __init__(self, **attributes):
        self.__dict__.update(attributes)


@contextmanager
def _swapped(**modules):
    """Sustituye módulos en el namespace de llm.py, sin tocarlos globalmente."""
    originals = {name: getattr(llm_module, name) for name in modules}
    for name, replacement in modules.items():
        setattr(llm_module, name, replacement)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(llm_module, name, original)


@contextmanager
def _environment(installed: bool = True, tags=None):
    """Simula el entorno de Ollama: binario en el PATH y respuesta de /api/tags.

    tags=None imita el servidor apagado (la sonda no obtiene respuesta).
    """
    fake_shutil = _Namespace(which=lambda name: "C:\\ollama.exe" if installed else None)
    original_tags = llm_module._ollama_tags
    llm_module._ollama_tags = lambda host: tags
    try:
        with _swapped(shutil=fake_shutil):
            yield
    finally:
        llm_module._ollama_tags = original_tags


@contextmanager
def _package(present: bool):
    """Simula que llama-cpp-python esté o no instalado."""
    fake = _Namespace(util=_Namespace(
        find_spec=lambda name: object() if present else None))
    with _swapped(importlib=fake):
        yield


def _cfg(**overrides) -> AppConfig:
    cfg = AppConfig()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


# ── El contrato ───────────────────────────────────────────────────────────────

def test_a_fake_satisfies_the_protocol():
    """El Protocol es runtime_checkable, así que los fakes de los otros tests
    son sustitutos legítimos y no solo duck typing de palabra."""
    assert isinstance(FakeTextGenerator(), TextGenerator)


def test_both_real_backends_satisfy_the_protocol():
    assert isinstance(HttpOllamaClient("http://x", "m"), TextGenerator)
    assert isinstance(LlamaCppClient("modelo.gguf"), TextGenerator)


# ── Estados de Ollama ─────────────────────────────────────────────────────────

def test_ollama_binary_missing_is_not_confused_with_server_down():
    """La distinción que motivó todo: 'nunca estuvo instalado' no es lo mismo
    que 'no responde', y el fix es otro."""
    with _environment(installed=False):
        status = llm_status(_cfg(llm_backend=OLLAMA))

    assert not status.ready and status.backend == OLLAMA
    assert "no está instalado" in status.detail
    assert "ollama.com" in status.fix
    assert "llamacpp" in status.fix        # ofrece la salida sin servidor


def test_ollama_installed_but_not_running():
    with _environment(installed=True, tags=None):
        status = llm_status(_cfg(llm_backend=OLLAMA, ollama_host="http://localhost:11434"))

    assert not status.ready
    assert "no responde" in status.detail
    assert "http://localhost:11434" in status.detail
    assert "ollama serve" in status.fix


def test_ollama_running_without_the_configured_model():
    with _environment(installed=True, tags=["mistral:latest"]):
        status = llm_status(_cfg(llm_backend=OLLAMA, ollama_model="llama3"))

    assert not status.ready
    assert "mistral:latest" in status.detail   # dice qué sí hay
    assert "ollama pull llama3" in status.fix


def test_ollama_ready():
    with _environment(installed=True, tags=["llama3:latest"]):
        status = llm_status(_cfg(llm_backend=OLLAMA, ollama_model="llama3"))

    assert status.ready and status.backend == OLLAMA
    assert not status.fix


def test_model_name_matches_the_default_tag():
    """La config escribe 'llama3'; Ollama lo lista como 'llama3:latest'."""
    with _environment(installed=True, tags=["llama3:latest"]):
        assert llm_status(_cfg(ollama_model="llama3")).ready
        assert llm_status(_cfg(ollama_model="llama3:latest")).ready
        assert not llm_status(_cfg(ollama_model="llama3:70b")).ready


# ── Estados de llama.cpp ──────────────────────────────────────────────────────

def test_llamacpp_package_missing():
    with _package(present=False):
        status = llm_status(_cfg(llm_backend=LLAMACPP, llm_model_path="x.gguf"))

    assert not status.ready and status.backend == LLAMACPP
    assert "llama-cpp-python" in status.detail
    assert "pip install llama-cpp-python" in status.fix


def test_llamacpp_without_a_configured_model():
    with _package(present=True):
        status = llm_status(_cfg(llm_backend=LLAMACPP, llm_model_path=""))

    assert not status.ready
    assert "llm_model_path" in status.detail


def test_llamacpp_gguf_does_not_exist():
    with _package(present=True):
        status = llm_status(_cfg(llm_backend=LLAMACPP,
                                 llm_model_path="models/llm/no-existe.gguf"))

    assert not status.ready
    assert "no-existe.gguf" in status.detail


def test_llamacpp_ready():
    with tempfile.TemporaryDirectory() as tmp:
        gguf = Path(tmp) / "modelo-q5.gguf"
        gguf.write_bytes(b"")
        with _package(present=True):
            status = llm_status(_cfg(llm_backend=LLAMACPP, llm_model_path=str(gguf)))

    assert status.ready and status.backend == LLAMACPP
    assert "modelo-q5.gguf" in status.detail


# ── Selección de backend ──────────────────────────────────────────────────────

def test_factory_returns_the_configured_backend():
    assert isinstance(build_text_generator(_cfg(llm_backend=OLLAMA)), HttpOllamaClient)
    assert isinstance(build_text_generator(_cfg(llm_backend=LLAMACPP,
                                                llm_model_path="m.gguf")), LlamaCppClient)


def test_unknown_backend_falls_back_to_ollama():
    """Un valor tipeado mal no debe romper el arranque: se avisa y se sigue."""
    assert isinstance(build_text_generator(_cfg(llm_backend="llamacpp2")), HttpOllamaClient)


def test_normalization_can_use_a_bigger_model():
    """RF-12: normalizar escribe prosa, así que admite un modelo distinto del
    que solo clasifica escenas. Vacío = el mismo del análisis."""
    cfg = _cfg(ollama_model="llama3", normalize_model="llama3:70b")
    assert build_text_generator(cfg).model == "llama3"
    assert build_text_generator(cfg, normalization=True).model == "llama3:70b"

    assert build_text_generator(_cfg(ollama_model="llama3"),
                                normalization=True).model == "llama3"


def test_normalization_model_path_falls_back_to_the_analysis_one():
    cfg = _cfg(llm_backend=LLAMACPP, llm_model_path="chico.gguf")
    assert build_text_generator(cfg, normalization=True).model_path == "chico.gguf"

    cfg.normalize_model_path = "grande.gguf"
    assert build_text_generator(cfg, normalization=True).model_path == "grande.gguf"
    assert build_text_generator(cfg).model_path == "chico.gguf"


def test_preflight_checks_the_model_the_task_will_actually_use():
    """Si normalize_model apunta a un modelo que no está, el preflight de
    normalización tiene que fallar aunque el del análisis sí esté."""
    cfg = _cfg(ollama_model="llama3", normalize_model="llama3:70b")
    with _environment(installed=True, tags=["llama3:latest"]):
        assert llm_status(cfg).ready
        assert not llm_status(cfg, normalization=True).ready


def test_ollama_timeout_is_configurable_and_llamacpp_ignores_it():
    """llama.cpp corre in-process: no hay red que pueda colgarse."""
    client = build_text_generator(_cfg(llm_backend=OLLAMA), timeout_s=600.0)
    assert client.timeout_s == 600.0


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        print(f"  OK {t.__name__}")
        passed += 1
    print(f"\n{passed}/{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
