"""enums.py — Identificadores compartidos: motores, canales y emociones."""
from enum import Enum


class Engine(str, Enum):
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
    VOICE   = "voice"
    AMBIENT = "ambient"
    OST     = "ost"
    FX      = "fx"


class Emotion(str, Enum):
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


# Las que activan IndexTTS2 en modo auto: es el motor con control emocional.
STRONG_EMOTIONS: frozenset[Emotion] = frozenset({
    Emotion.TENSION, Emotion.ACCION, Emotion.PELIGRO,
    Emotion.EPICO, Emotion.REVELACION,
})
