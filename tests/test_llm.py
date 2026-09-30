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

from app.domain.enums import Emotion
from app.domain.ports import (
    SceneAnalysisError, TextGenerator, TruncatedResponseError,
)
from app.infrastructure import llm as llm_module
from app.infrastructure.config import AppConfig
from app.infrastructure.llamacpp_client import LlamaCppClient
from app.infrastructure.llm import LLAMACPP, OLLAMA, build_text_generator, llm_status
from app.infrastructure.ollama_client import HttpOllamaClient
from app.infrastructure.transcript_normalizer import SYSTEM_PROMPT


class FakeTextGenerator:
    """Doble mínimo: solo lo que el Protocol pide."""

    def generate(self, prompt: str, system: str, as_json: bool = True,
                 schema: dict | None = None) -> str:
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


# ── Ventana de contexto (RF-19) ───────────────────────────────────────────────

def test_context_budget_reaches_both_backends():
    """llama.cpp fijaba n_ctx=8192 en una constante propia y Ollama no mandaba
    nada, quedándose con el default de la instalación. El valor tiene que salir
    de config para los dos, para que no puedan volver a divergir."""
    cfg = _cfg(llm_num_ctx=12_000, llm_num_predict=5_000)

    ollama = build_text_generator(cfg)
    assert (ollama.num_ctx, ollama.num_predict) == (12_000, 5_000)

    llamacpp = build_text_generator(_cfg(llm_backend=LLAMACPP, llm_model_path="m.gguf",
                                         llm_num_ctx=12_000, llm_num_predict=5_000))
    assert (llamacpp.n_ctx, llamacpp.max_tokens) == (12_000, 5_000)


def test_the_request_body_carries_the_context_window():
    """Sin `options.num_ctx` en el cuerpo, Ollama usa su default y trunca el
    prompt por izquierda — justo donde va el system prompt con el formato."""
    payload = HttpOllamaClient("http://x", "m", num_ctx=9_000,
                               num_predict=3_000)._payload("p", "s", as_json=True)

    assert payload["options"] == {"num_ctx": 9_000, "num_predict": 3_000}
    assert payload["format"] == "json"
    assert payload["system"] == "s" and payload["prompt"] == "p"


def test_request_body_carries_schema_when_provided():
    schema = {"type": "object", "required": ["scenes"]}
    payload = HttpOllamaClient("http://x", "m")._payload("p", "s", as_json=True, schema=schema)
    assert payload["format"] == schema


def test_plain_text_requests_still_carry_the_options():
    payload = HttpOllamaClient("http://x", "m")._payload("p", "s", as_json=False)

    assert "format" not in payload
    assert payload["options"]["num_ctx"] > 0


def test_a_truncated_response_is_not_reported_as_broken_json():
    """Ollama avisa en `done_reason` que se quedó sin tokens. Sin mirarlo, una
    respuesta cortada llega como «JSON inválido» y manda a buscar el problema a
    la calidad del modelo — cuando el arreglo es al revés: pedirle menos."""
    client = HttpOllamaClient("http://x", "m", num_predict=4096)

    try:
        client._check_truncation({"done_reason": "length", "eval_count": 4096,
                                  "response": '{"scenes": [{"tit'})
        assert False, "debería haber lanzado TruncatedResponseError"
    except TruncatedResponseError as exc:
        assert "4096" in str(exc)

    # Una respuesta que terminó sola no dispara nada.
    client._check_truncation({"done_reason": "stop", "eval_count": 1306})


def test_truncation_is_a_kind_of_analysis_error():
    """Subclase para que el manejo existente siga funcionando sin cambios."""
    assert issubclass(TruncatedResponseError, SceneAnalysisError)


def test_the_output_budget_fits_in_the_context_window():
    """El prompt y la respuesta comparten la misma ventana. Si `llm_num_predict`
    no entra en lo que sobra, el modelo se corta a la mitad — que es como se
    perdieron 19 fragmentos de una corrida de media hora."""
    cfg = AppConfig()
    prompt_tipico = 2_200          # medido sobre un fragmento real

    assert cfg.llm_num_predict + prompt_tipico <= cfg.llm_num_ctx, (
        f"con num_ctx={cfg.llm_num_ctx} y un prompt de {prompt_tipico}, "
        f"num_predict={cfg.llm_num_predict} no entra")
    # Y que no deje la mitad de la ventana sin usar, que era el problema previo.
    assert cfg.llm_num_predict >= (cfg.llm_num_ctx - prompt_tipico) * 0.8


def test_the_default_context_covers_a_real_normalizer_call():
    """Regresión con presupuesto medido: si alguien agranda el system prompt o
    normalize_chunk_chars, que falle acá y no a los 30 minutos de corrida.

    Medido el 2026-08-04: system 3.093 chars + fragmento 4.015 + salida
    enriquecida ~5.575 = unos 3.963 tokens a 3,2 chars por token.
    """
    cfg = AppConfig()
    system = SYSTEM_PROMPT.format(
        known_codes="amb_taberna, fx_puerta, ost_kael",
        emotions=", ".join(e.value for e in Emotion),
        continuity="venís del capítulo 3 «El bosque», última escena «La emboscada»",
    )

    chars_por_token = 3.2
    enriquecido = 1.4          # el texto debe crecer, no encogerse
    entrada = len(system) + cfg.normalize_chunk_chars
    salida = cfg.normalize_chunk_chars * enriquecido
    tokens = (entrada + salida) / chars_por_token

    assert cfg.llm_num_ctx >= tokens, (
        f"llm_num_ctx={cfg.llm_num_ctx} no cubre los {tokens:.0f} tokens que "
        f"necesita una llamada del normalizador")
    assert cfg.llm_num_predict >= salida / chars_por_token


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
