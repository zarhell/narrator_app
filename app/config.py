"""
config.py — Configuración central tipada de la app (mejora #6).

AppConfig reemplaza el dict plano por un dataclass con tipos explícitos.
Mantiene compatibilidad hacia atrás vía to_dict()/from_dict() y el acceso
por clave (cfg["campo"]) que usaban los módulos previos.
"""
import json
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any

from .enums import Engine

# ── Rutas base ────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent.parent
SOUNDS_DIR    = BASE_DIR / "sounds"
AMBIENT_DIR   = SOUNDS_DIR / "ambient"
OST_DIR       = SOUNDS_DIR / "ost"
FX_DIR        = SOUNDS_DIR / "fx"
SOUNDS_CACHE_DIR = SOUNDS_DIR / "cache"
OUTPUT_DIR    = BASE_DIR / "output"
VOICE_DIR     = OUTPUT_DIR / "voice"
SCENES_DIR    = OUTPUT_DIR / "scenes"
MODELS_DIR    = BASE_DIR / "models"
CONFIG_FILE   = BASE_DIR / "config.json"
YT_CACHE_FILE = BASE_DIR / "yt_cache.json"

for d in [AMBIENT_DIR, OST_DIR, FX_DIR, SOUNDS_CACHE_DIR, VOICE_DIR, SCENES_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class AppConfig:
    """Configuración tipada. Cada campo documenta su propósito."""

    # ── API externas ─────────────────────────────────────────────────────────
    anthropic_api_key: str = ""
    azure_speech_key:  str = ""
    azure_region:      str = "eastus"
    narrator_voice:    str = "es-ES-AlvaroNeural"

    # ── Mezcla de audio ──────────────────────────────────────────────────────
    vol_narrator:  float = 1.0
    vol_ambient:   float = 0.18
    vol_ost:       float = 0.12
    fade_ms:       int   = 2500
    max_tts_chars: int   = 4000

    # ── Rutas de datos ───────────────────────────────────────────────────────
    scene_map_path: str = str(BASE_DIR / "scene_map.json")
    text_file_path: str = ""

    # ── YouTube / Ollama ─────────────────────────────────────────────────────
    ollama_host:    str = "http://localhost:11434"
    ollama_model:   str = "llama3"
    yt_audio_mode:  str = "stream"
    yt_max_results: int = 5
    mpv_path:       str = "mpv"
    # Navegador del que yt-dlp reutiliza cookies de sesión (chrome/edge/firefox/...)
    # para esquivar el bloqueo anti-bot de YouTube. "" = sin cookies.
    # Chrome/Edge modernos en Windows bloquean la desencriptación en vivo vía DPAPI
    # (Application-Bound Encryption) — en ese caso usar yt_cookies_file en su lugar.
    yt_cookies_from_browser: str = ""
    # Ruta a un cookies.txt exportado manualmente (formato Netscape, vía extensión
    # de navegador). Tiene prioridad sobre yt_cookies_from_browser si está seteado.
    yt_cookies_file: str = ""

    # ── Motor TTS local ──────────────────────────────────────────────────────
    tts_engine:     str = Engine.AUTO.value   # auto | indextts2 | qwen3 | dia | azure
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

    # ── Análisis de escenas (Claude) ─────────────────────────────────────────
    claude_model:          str = "claude-sonnet-5"
    analysis_chunk_chars:  int = 6000   # tamaño de fragmento enviado a Claude

    # ── Hardware ─────────────────────────────────────────────────────────────
    tts_device:  str = "cuda"   # cuda | cpu
    tts_gpu_id:  int = 0

    # ── Concurrencia (mejora #5) ─────────────────────────────────────────────
    synth_workers: int = 1   # >1 solo si la GPU tiene VRAM suficiente

    # ── Acceso estilo dict (compatibilidad con módulos previos) ──────────────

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


def save_config(cfg: AppConfig) -> None:
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)


def list_audio_files(directory: Path) -> list[str]:
    exts = {".mp3", ".wav", ".ogg", ".flac"}
    if not directory.exists():
        return []
    return sorted(f.name for f in directory.iterdir() if f.suffix.lower() in exts)
