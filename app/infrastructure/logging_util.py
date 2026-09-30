"""
logging_util.py — Logger central y observabilidad (RNF-08).

Canal único para trazas, en lugar de silenciarlas con 'except → return False'
o esparcirlas en print(). `notify` es un mensaje libre; `event` lleva un nombre
estable y contexto estructurado, para diagnosticar sin depender de que el
usuario reproduzca el fallo.

Escribe a un archivo en la raíz del repo. Lo que el usuario ve por consola no
sale de acá: la interfaz lo recibe por callbacks.
"""
import logging
from pathlib import Path
from typing import Any

_LOG_FILE = Path(__file__).parent.parent.parent / "narrator.log"

_OOM_MARKERS = ("out of memory", "outofmemory", "cuda_error_out_of_memory")


def _build_logger() -> logging.Logger:
    logger = logging.getLogger("narrador")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(_LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(fh)
    return logger


log = _build_logger()


def notify(level: str, message: str) -> None:
    """level: 'info' | 'warning' | 'error'"""
    getattr(log, level, log.info)(message)


def event(name: str, level: str = "info", **context: Any) -> None:
    """El nombre (ej. 'tts.oom') es grepeable y no cambia con la redacción."""
    notify(level, _format_event(name, context))


def _format_event(name: str, context: dict[str, Any]) -> str:
    if not context:
        return name
    details = " ".join(f"{key}={value}" for key, value in context.items())
    return f"{name} | {details}"


def is_out_of_memory(exc: BaseException) -> bool:
    """Se clasifica sin importar torch (puede no estar instalado): por nombre de
    clase o por el texto del mensaje, que es como CUDA reporta el fallo."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _OOM_MARKERS)
