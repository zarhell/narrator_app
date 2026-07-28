"""
emotion_map.py — Mapeo de emociones de escena a parámetros de cada motor TTS.

Recibe objetos Scene tipados (mejora #4: ya no scene.__dict__) y usa
el Enum Emotion (mejora #3). La tabla _EMOTION_TABLE sigue siendo el
patrón extensible que la review destacó como bueno.
"""
from dataclasses import dataclass, field

from .enums        import Emotion, Engine, STRONG_EMOTIONS
from .scene_loader import Scene


# ── Parámetros por motor ──────────────────────────────────────────────────────

@dataclass
class IndexTTS2Params:
    """Sliders de emoción de IndexTTS2 (0.0 – 1.0 cada uno)."""
    happy:   float = 0.0
    sad:     float = 0.0
    angry:   float = 0.0
    fearful: float = 0.0
    disgust: float = 0.0
    neutral: float = 1.0
    speed:   float = 1.0
    pitch:   float = 0.0    # semitones, -6 a +6

    def to_emo_vector(self) -> list[float]:
        """
        Orden fijo que espera IndexTTS2.infer(emo_vector=...):
        [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm].
        No modelamos melancholic/surprised (sin equivalente en _EMOTION_TABLE)
        y mapeamos "neutral" al slot "calm", que es su análogo más cercano.
        """
        return [self.happy, self.angry, self.sad, self.fearful,
                self.disgust, 0.0, 0.0, self.neutral]


@dataclass
class Qwen3Params:
    seed:         int   = 42
    temperature:  float = 0.7
    speed:        float = 1.0
    voice_prompt: str   = "narrador épico masculino, voz profunda y seria"


@dataclass
class DIAParams:
    temperature: float    = 0.8
    cfg_scale:   float    = 3.0
    allowed_tags: set[str] = field(default_factory=lambda: {
        "[laughs]", "[cough]", "[sighs]", "[sniff]", "[clears throat]",
        "[gasps]", "[whispers]", "[shouts]",
    })


# ── Tabla de mapeo principal ──────────────────────────────────────────────────
# Emotion → (IndexTTS2Params, Qwen3 voice_prompt, DIA temperature)

_EMOTION_TABLE: dict[Emotion, tuple[IndexTTS2Params, str, float]] = {
    Emotion.TENSION: (
        IndexTTS2Params(fearful=0.5, neutral=0.5, speed=0.95, pitch=-1.0),
        "narrador tenso, voz contenida, ritmo pausado con urgencia",
        0.75,
    ),
    Emotion.MISTERIO: (
        IndexTTS2Params(neutral=0.7, fearful=0.3, speed=0.88, pitch=-2.0),
        "narrador misterioso, susurrante, pausado y evocador",
        0.85,
    ),
    Emotion.ALEGRIA: (
        IndexTTS2Params(happy=0.8, neutral=0.2, speed=1.08, pitch=1.5),
        "narrador alegre y cálido, con energía positiva",
        0.65,
    ),
    Emotion.TRISTEZA: (
        IndexTTS2Params(sad=0.9, neutral=0.1, speed=0.82, pitch=-2.5),
        "narrador melancólico, voz grave y pausada, cargada de emoción",
        0.70,
    ),
    Emotion.ACCION: (
        IndexTTS2Params(angry=0.3, happy=0.2, neutral=0.5, speed=1.18, pitch=0.5),
        "narrador dinámico y rápido, con energía intensa",
        0.72,
    ),
    Emotion.CALMA: (
        IndexTTS2Params(neutral=1.0, speed=0.90, pitch=-0.5),
        "narrador tranquilo y contemplativo, voz serena",
        0.60,
    ),
    Emotion.EPICO: (
        IndexTTS2Params(happy=0.2, angry=0.2, neutral=0.6, speed=0.92, pitch=-1.5),
        "narrador épico y grandioso, voz potente y resonante",
        0.75,
    ),
    Emotion.PELIGRO: (
        IndexTTS2Params(fearful=0.6, angry=0.3, neutral=0.1, speed=1.05, pitch=-1.0),
        "narrador de alerta, tenso y urgente, con gravedad",
        0.80,
    ),
    Emotion.REVELACION: (
        IndexTTS2Params(happy=0.3, fearful=0.2, neutral=0.5, speed=0.85, pitch=-1.0),
        "narrador revelador, pausado, con asombro contenido",
        0.70,
    ),
}

_DEFAULT_ENTRY = (
    IndexTTS2Params(neutral=1.0, speed=0.93, pitch=-1.0),
    "narrador épico masculino, voz profunda y seria",
    0.72,
)

# Reglas de inyección de etiquetas no verbales por emoción (DIA)
_DIA_TAG_RULES: dict[Emotion, list[str]] = {
    Emotion.TRISTEZA: ["[sighs]", "[sniff]"],
    Emotion.TENSION:  ["[gasps]"],
    Emotion.ALEGRIA:  ["[laughs]"],
    Emotion.PELIGRO:  ["[gasps]", "[clears throat]"],
}


class EmotionMapper:
    """Convierte una Scene en parámetros concretos para cada motor TTS."""

    def _entry(self, scene: Scene) -> tuple[IndexTTS2Params, str, float]:
        emotion = Emotion.from_str(scene.emotion)
        return _EMOTION_TABLE.get(emotion, _DEFAULT_ENTRY)

    def get_indextts2(self, scene: Scene, intensity: float = 1.0) -> IndexTTS2Params:
        params, _, _ = self._entry(scene)
        if intensity == 1.0:
            return params
        return IndexTTS2Params(
            happy=   round(params.happy   * intensity, 3),
            sad=     round(params.sad     * intensity, 3),
            angry=   round(params.angry   * intensity, 3),
            fearful= round(params.fearful * intensity, 3),
            disgust= round(params.disgust * intensity, 3),
            neutral= round(min(1.0, params.neutral + (1.0 - intensity) * 0.3), 3),
            speed=   params.speed,
            pitch=   params.pitch,
        )

    def get_qwen3(self, scene: Scene, seed: int) -> Qwen3Params:
        params, voice_fragment, _ = self._entry(scene)
        return Qwen3Params(
            seed=         seed,
            temperature=  0.7,
            speed=        params.speed,
            voice_prompt= voice_fragment,
        )

    def get_dia(self, scene: Scene) -> DIAParams:
        _, _, temperature = self._entry(scene)
        return DIAParams(temperature=temperature)

    def inject_dia_tags(self, text: str, scene: Scene) -> str:
        """Inserta etiquetas no verbales según la emoción de la escena."""
        emotion = Emotion.from_str(scene.emotion)
        tags    = _DIA_TAG_RULES.get(emotion, [])

        for tag in tags:
            idx = text.find(".\n")
            if idx != -1:
                text = text[:idx + 2] + tag + " " + text[idx + 2:]
                break

        for tag in scene.dialogue_tags:
            if tag not in text:
                text += f" {tag}"

        return text

    def has_dialogue(self, scene: Scene) -> bool:
        text = scene.original_text or ""
        return "—" in text or text.count('"') >= 2 or text.count("«") >= 1

    def is_strong_emotion(self, scene: Scene) -> bool:
        return Emotion.from_str(scene.emotion) in STRONG_EMOTIONS
