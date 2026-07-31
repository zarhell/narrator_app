"""
config.py — Configuración central tipada de la app.

AppConfig es un dataclass, no un dict plano: cada ajuste tiene tipo, valor por
defecto y un comentario que explica para qué sirve. Sigue aceptando el acceso
por clave (cfg["campo"]) porque varios módulos lo usan.

from_dict() ignora las claves que no conoce, así que un config.json viejo carga
sin romper — pero también sin avisar. Si un ajuste no surte efecto, revisá que
el nombre exista acá.
"""
import json
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any

from ..domain.enums import Engine

# ── Rutas base ────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent.parent.parent
SOUNDS_DIR    = BASE_DIR / "sounds"
AMBIENT_DIR   = SOUNDS_DIR / "ambient"
OST_DIR       = SOUNDS_DIR / "ost"
FX_DIR        = SOUNDS_DIR / "fx"
SESSIONS_DIR  = BASE_DIR / "sessions"
OUTPUT_DIR    = BASE_DIR / "output"
MODELS_DIR    = BASE_DIR / "models"
CONFIG_FILE   = BASE_DIR / "config.json"

# Las rutas de voz y capítulos son por sesión (ver app/infrastructure/sessions.py):
# output/<sesión>/voice y output/<sesión>/chapters. Acá solo se crean las raíces.
for d in [AMBIENT_DIR, OST_DIR, FX_DIR, SESSIONS_DIR, OUTPUT_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class AppConfig:
    """Configuración tipada. Cada campo documenta su propósito."""

    # ── Mezcla de audio ──────────────────────────────────────────────────────
    vol_narrator:  float = 1.0
    vol_ambient:   float = 0.18
    vol_ost:       float = 0.12
    vol_fx:        float = 0.5
    fade_ms:       int   = 2500   # fundido de entrada/salida de ambiente y OST

    # ── Pausas y respiración de la narración (RF-13) ───────────────────────────
    # Silencio en milisegundos. Subilos si la narración suena apurada; bajalos si
    # suena entrecortada.
    pause_paragraph_ms: int = 900   # fin de párrafo: el modelo no puede saberlo
    pause_ellipsis_ms:  int = 700   # beat dramático de los puntos suspensivos
    pause_chunk_ms:     int = 300   # corte forzado por el límite del motor
    # Estos dos en 0 = las pausas de frase y de coma las hace el modelo, que
    # entona mejor. Con un valor > 0 se parte la síntesis en cada frase o
    # cláusula: bastante más lento y con peor entonación. Probalos si querés un
    # ritmo más marcado.
    pause_sentence_ms:  int = 0
    pause_comma_ms:     int = 0

    # Sample de respiración (.mp3/.wav). Vacío = las pausas son silencio puro.
    breath_sample:       str = ""
    breath_min_pause_ms: int = 700   # desde qué pausa se escucha la respiración
    breath_gain_db:      float = -6.0

    # ── Modelo de lenguaje (análisis RF-01 + normalización RF-12) ─────────────
    # "ollama"   → habla por HTTP con un servidor Ollama que corre aparte.
    # "llamacpp" → carga un .gguf dentro del proceso; sin servidor externo.
    llm_backend: str = "ollama"
    # Solo para llamacpp: ruta al .gguf del modelo de análisis.
    llm_model_path: str = ""
    # Solo para ollama:
    ollama_host:  str = "http://localhost:11434"
    ollama_model: str = "llama3"
    analysis_chunk_chars: int = 6000   # tamaño del fragmento que se manda a analizar

    # ── Normalización + enriquecido de transcripciones (RF-12) ────────────────
    # Ruta del .txt/.md crudo a normalizar. El resultado es un archivo NUEVO:
    # el original nunca se toca.
    normalize_input:      str = ""
    normalize_output_dir: str = str(SESSIONS_DIR)
    # Modelo para normalizar. Vacío = usa el del análisis. Conviene uno más
    # grande: acá el modelo escribe prosa, no solo clasifica.
    normalize_model:      str = ""   # backend ollama
    normalize_model_path: str = ""   # backend llamacpp
    normalize_chunk_chars: int = 4000

    # ── Motor TTS local ──────────────────────────────────────────────────────
    tts_engine:     str = Engine.AUTO.value   # auto | indextts2 | qwen3 | dia
    indextts2_repo: str = str(MODELS_DIR / "IndexTTS2")
    qwen3_repo:     str = str(MODELS_DIR / "Qwen3-TTS")
    # DIA (nari-labs) no tiene soporte nativo de español (solo inglés, con
    # workaround no fiable de romanización). Se mantiene solo para selección
    # manual (tts_engine=dia); nunca se elige en modo auto.
    dia_repo:       str = str(MODELS_DIR / "DIA")

    # Referencia de voz (clonación Qwen3 / IndexTTS2)
    qwen3_ref_audio: str = ""
    qwen3_ref_text:  str = ""
    qwen3_seed:      int = 42

    # ── Hardware ─────────────────────────────────────────────────────────────
    tts_device:  str = "cuda"   # cuda | cpu
    tts_gpu_id:  int = 0

    # ── Concurrencia ─────────────────────────────────────────────────────────
    synth_workers: int = 1   # >1 solo si la GPU tiene VRAM suficiente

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


def load_config() -> AppConfig:
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, encoding="utf-8") as f:
            return AppConfig.from_dict(json.load(f))
    return AppConfig()


def list_audio_files(directory: Path) -> list[str]:
    exts = {".mp3", ".wav", ".ogg", ".flac"}
    if not directory.exists():
        return []
    return sorted(f.name for f in directory.iterdir() if f.suffix.lower() in exts)
