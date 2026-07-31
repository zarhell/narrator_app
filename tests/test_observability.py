"""
tests/test_observability.py — Valida RNF-08 (observabilidad).

Sin GPU, red ni audio real: el motor TTS que falla es un doble que lanza
la excepción de OOM que produciría CUDA.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_observability.py
"""
import logging
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.infrastructure.logging_util import (
    _LOG_FILE, event, is_out_of_memory, log, notify,
)
from app.infrastructure.local_tts import _failure
from app.domain.scene_loader import Scene


class CudaOutOfMemoryError(RuntimeError):
    """Imita a torch.cuda.OutOfMemoryError sin depender de torch."""


class _Capture(logging.Handler):
    """Handler de prueba: se cuelga del logger real y guarda (nivel, mensaje)."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records: list[tuple[str, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((record.levelname.lower(), record.getMessage()))


@contextmanager
def _captured_events():
    """Captura lo que se loguea, que es donde va a parar todo evento (RNF-08)."""
    handler = _Capture()
    log.addHandler(handler)
    try:
        yield handler.records
    finally:
        log.removeHandler(handler)


def test_log_file_lives_in_repo_root():
    """El log va a la raíz del repo, no dentro de app/ (regresión del
    refactor a capas, que dejaba un app/narrator.log huérfano)."""
    assert _LOG_FILE.parent.name == "narrator_app"
    assert _LOG_FILE.name == "narrator.log"


def test_event_includes_structured_context():
    with _captured_events() as captured:
        event("tts.oom", level="error", engine="qwen3", scene_id=12)

    level, message = captured[-1]
    assert level == "error"
    assert message.startswith("tts.oom")
    assert "engine=qwen3" in message
    assert "scene_id=12" in message


def test_event_without_context_is_just_the_name():
    with _captured_events() as captured:
        event("llm.unavailable")

    assert captured[-1] == ("info", "llm.unavailable")


def test_notify_still_works_unchanged():
    """notify() mantiene su contrato — sus call sites no se tocaron."""
    with _captured_events() as captured:
        notify("warning", "mensaje libre")

    assert captured[-1] == ("warning", "mensaje libre")


def test_is_out_of_memory_recognises_cuda_failures():
    assert is_out_of_memory(CudaOutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert is_out_of_memory(RuntimeError("CUDA error: out of memory"))


def test_is_out_of_memory_ignores_unrelated_errors():
    assert not is_out_of_memory(FileNotFoundError("falta ffmpeg"))
    assert not is_out_of_memory(ValueError("texto vacío"))


def test_oom_produces_actionable_result_not_raw_cuda_error():
    """RNF-08: el OOM se clasifica y se reporta accionable, no como el
    traceback crudo de CUDA."""
    with _captured_events() as captured:
        result = _failure(
            CudaOutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"),
            "qwen3", Scene(scene_id=7),
        )

    assert not result.ok
    assert "VRAM insuficiente" in result.error
    assert "CUDA out of memory" not in result.error
    assert any("tts.oom" in message and "scene_id=7" in message
               for _, message in captured)


def test_non_oom_failure_keeps_original_message():
    with _captured_events() as captured:
        result = _failure(FileNotFoundError("ffmpeg no encontrado"), "qwen3", Scene(scene_id=8))

    assert not result.ok
    assert "ffmpeg no encontrado" in result.error
    assert any("tts.failure" in message for _, message in captured)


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
