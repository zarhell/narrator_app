"""
enums.py — Enumeraciones y constantes compartidas.

Centraliza los identificadores de motor, canales de audio y emociones
para que no queden como strings sueltas repartidas por el código.
"""
from enum import Enum


class Engine(str, Enum):
    """Motores TTS soportados. Hereda de str para comparación directa."""
    AUTO      = "auto"
    INDEXTTS2 = "indextts2"
    QWEN3     = "qwen3"
    DIA       = "dia"
    NONE      = "none"

    @classmethod
    def from_str(cls, value: str) -> "Engine":
        try:
            return cls(value.lower())
        except ValueError:
            return cls.AUTO

    @property
    def is_local(self) -> bool:
        return self in (Engine.INDEXTTS2, Engine.QWEN3, Engine.DIA)


class Channel(str, Enum):
    """Canales de audio simultáneos."""
    VOICE   = "voice"
    AMBIENT = "ambient"
    OST     = "ost"
    FX      = "fx"     # efectos puntuales, one-shot (RF-08)


class Emotion(str, Enum):
    """Emociones reconocidas por el mapeador. Fallback a CALMA."""
    TENSION    = "tensión"
    MISTERIO   = "misterio"
    ALEGRIA    = "alegría"
    TRISTEZA   = "tristeza"
    ACCION     = "acción"
    CALMA      = "calma"
    EPICO      = "épico"
    PELIGRO    = "peligro"
    REVELACION = "revelación"

    @classmethod
    def from_str(cls, value: str) -> "Emotion":
        try:
            return cls(value.lower())
        except ValueError:
            return cls.CALMA


# Emociones que activan IndexTTS2 en modo auto (control emocional fuerte)
STRONG_EMOTIONS: frozenset[Emotion] = frozenset({
    Emotion.TENSION, Emotion.ACCION, Emotion.PELIGRO,
    Emotion.EPICO, Emotion.REVELACION,
})
