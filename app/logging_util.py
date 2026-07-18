"""
logging_util.py — Logger central de la app.

Reemplaza los print() dispersos (mejora clean code: side effects) y da
un canal único para trazas de error, en lugar de silenciarlas con
'except Exception → return False'.

El logger escribe a un archivo rotativo y opcionalmente a un callback
de UI (para mostrar en Rich sin acoplar la lógica a la consola).
"""
import logging
from pathlib import Path
from typing import Callable, Optional

_LOG_FILE = Path(__file__).parent.parent / "narrator.log"

# Callback opcional que la UI puede registrar para mostrar mensajes en vivo
_ui_sink: Optional[Callable[[str, str], None]] = None   # (level, message)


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


def set_ui_sink(sink: Optional[Callable[[str, str], None]]) -> None:
    """La UI registra aquí un callback para recibir mensajes de nivel INFO+."""
    global _ui_sink
    _ui_sink = sink


def notify(level: str, message: str) -> None:
    """
    Registra en el log y reenvía a la UI si hay sink.
    level: 'info' | 'warning' | 'error'
    """
    getattr(log, level, log.info)(message)
    if _ui_sink is not None:
        _ui_sink(level, message)
