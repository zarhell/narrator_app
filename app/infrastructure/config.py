"""
config.py — Configuración central tipada.

`from_dict()` ignora las claves que no conoce, así que un config.json viejo
carga sin romper — pero también sin avisar. Si un ajuste no surte efecto,
revisá que el nombre exista acá.
"""
import json
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any

from ..domain.enums import Engine
from ..domain.prosody import PauseSettings

BASE_DIR      = Path(__file__).parent.parent.parent
SOUNDS_DIR    = BASE_DIR / "sounds"
AMBIENT_DIR   = SOUNDS_DIR / "ambient"
OST_DIR       = SOUNDS_DIR / "ost"
FX_DIR        = SOUNDS_DIR / "fx"
SESSIONS_DIR  = BASE_DIR / "sessions"
OUTPUT_DIR    = BASE_DIR / "output"
MODELS_DIR    = BASE_DIR / "models"
CONFIG_FILE   = BASE_DIR / "config.json"

# Las rutas de voz y capítulos son por sesión (ver sessions.py); acá solo se
# crean las raíces.
for d in [AMBIENT_DIR, OST_DIR, FX_DIR, SESSIONS_DIR, OUTPUT_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class AppConfig:

    # ── Mezcla de audio ──────────────────────────────────────────────────────
    vol_narrator:  float = 1.0
    vol_ambient:   float = 0.18
    vol_ost:       float = 0.12
    vol_fx:        float = 0.5
    # Fundido de salida de la cama al terminar la escena. **No toca la voz**:
    # hasta que se separaron, era un crossfade entre escenas y se comía 2,5 s de
    # narración en cada corte.
    fade_ms:       int   = 2500
    # Silencio entre escena y escena. Es la respiración del corte, y lo que hace
    # que el offset del sidecar apunte al arranque real.
    scene_gap_ms:  int   = 900

    # ── Ducking: la cama sigue a la voz (RF-17) ───────────────────────────────
    # vol_ambient/vol_ost son el nivel **bajo la narración**; estos, el de los
    # silencios. Igualarlos vuelve al comportamiento de volumen fijo.
    vol_ambient_solo: float = 0.55
    vol_ost_solo:     float = 0.45
    duck_fade_ms:     int   = 400
    duck_min_gap_ms:  int   = 600

    # ── Pausas y respiración de la narración (RF-13) ───────────────────────────
    pause_paragraph_ms: int = 900
    pause_ellipsis_ms:  int = 700
    pause_chunk_ms:     int = 300
    # En 0, las pausas de frase y de coma las hace el modelo, que entona mejor.
    # Con un valor > 0 se parte la síntesis en cada frase o cláusula: bastante
    # más lento y con peor entonación.
    pause_sentence_ms:  int = 0
    pause_comma_ms:     int = 0

    breath_sample:       str = ""      # vacío = las pausas son silencio puro
    breath_min_pause_ms: int = 700
    breath_gain_db:      float = -6.0

    # ── Duración recomendada de cada sonido (RF-23) ───────────────────────────
    # Con qué velocidad se estima la narración para decidir cuánto tiene que
    # durar el .mp3 de cada código. Calibralo dividiendo los caracteres de un
    # texto/escena-NNN.md por los segundos de su voz ya sintetizada.
    narration_chars_per_second: float = 14.0

    # ── Modelo de lenguaje (solo lo usa normalizar.py — RF-12/RF-16) ─────────
    # "ollama" habla por HTTP con un servidor aparte; "llamacpp" carga un .gguf
    # dentro del proceso.
    llm_backend: str = "ollama"
    llm_model_path: str = ""           # solo llamacpp
    ollama_host:  str = "http://localhost:11434"
    ollama_model: str = "llama3"

    # Compartidos por los dos backends (RF-19). Tienen que cubrir system prompt
    # + fragmento + respuesta: medido, una llamada de normalizar.py necesita
    # unos 4.000 tokens, y el default de Ollama (2048) trunca el prompt por
    # izquierda comiéndose las reglas del formato. Si subís
    # normalize_chunk_chars, subí esto también.
    llm_num_ctx:     int = 8192
    # Techo de la respuesta, no reserva: subirlo no cuesta VRAM. Tiene que
    # quedar por debajo de llm_num_ctx menos el prompt (~2.100 tokens medidos).
    llm_num_predict: int = 5120

    # ── Transcripción → guion (RF-12, RF-16) ─────────────────────────────────
    normalize_input:      str = ""
    normalize_output_dir: str = str(SESSIONS_DIR)
    # Conviene uno grande: acá el modelo escribe prosa y dirige el audio, no
    # solo clasifica. Vacío = usa ollama_model.
    normalize_model:      str = ""     # backend ollama
    normalize_model_path: str = ""     # backend llamacpp
    normalize_chunk_chars: int = 4000

    # ── Motor TTS local ──────────────────────────────────────────────────────
    tts_engine:     str = Engine.AUTO.value   # auto | indextts2 | qwen3 | dia
    indextts2_repo: str = str(MODELS_DIR / "IndexTTS2")
    qwen3_repo:     str = str(MODELS_DIR / "Qwen3-TTS")
    # DIA no tiene soporte nativo de español: se mantiene solo para selección
    # manual, nunca se elige en modo auto.
    dia_repo:       str = str(MODELS_DIR / "DIA")

    qwen3_ref_audio: str = ""
    qwen3_ref_text:  str = ""
    qwen3_seed:      int = 42

    # ── Hardware ─────────────────────────────────────────────────────────────
    tts_device:  str = "cuda"   # cuda | cpu
    tts_gpu_id:  int = 0

    synth_workers: int = 1      # >1 solo con VRAM suficiente

    # ── Acceso estilo dict ───────────────────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        if hasattr(self, key):
            setattr(self, key, value)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    # ── Serialización ────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppConfig":
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @property
    def engine(self) -> Engine:
        return Engine.from_str(self.tts_engine)


def pause_settings(cfg: AppConfig, max_chars: int = PauseSettings.max_chars) -> PauseSettings:
    """AppConfig → PauseSettings, en un solo lugar.

    Vive acá y no en `local_tts.py` porque hay dos consumidores: la síntesis, que
    pasa el límite de caracteres de su motor, y la estimación de duración
    (`RF-23`), que se queda con el default. Dos copias de este mapeo es
    exactamente el error de `RF-19` — el mismo valor resuelto en un cliente y
    olvidado en el otro.
    """
    return PauseSettings(
        paragraph_ms=cfg.pause_paragraph_ms,
        ellipsis_ms=cfg.pause_ellipsis_ms,
        chunk_ms=cfg.pause_chunk_ms,
        sentence_ms=cfg.pause_sentence_ms,
        comma_ms=cfg.pause_comma_ms,
        max_chars=max_chars,
    )


def load_config() -> AppConfig:
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, encoding="utf-8") as f:
            return AppConfig.from_dict(json.load(f))
    return AppConfig()
