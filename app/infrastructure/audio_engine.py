"""
audio_engine.py — Motor de audio con pygame.
Maneja reproducción de voz, ambiente y OST de forma simultánea
usando canales independientes de pygame.mixer.
"""
import threading
import time
from pathlib import Path

import pygame

from .config import AMBIENT_DIR, OST_DIR, VOICE_DIR, SCENES_DIR


# ── Canales pygame ────────────────────────────────────────────────────────────
CH_VOICE   = 0
CH_AMBIENT = 1
CH_OST     = 2
TOTAL_CH   = 3


class AudioEngine:
    def __init__(self, cfg: dict):
        self.cfg         = cfg
        self._lock       = threading.Lock()
        self._initialized = False
        self._current_ambient: str | None = None
        self._current_ost: str | None     = None
        self._playing    = False
        self._paused     = False

        # Callbacks opcionales
        self.on_scene_end:    callable | None = None
        self.on_progress:     callable | None = None  # (elapsed_ms, total_ms)

    # ── Inicialización ────────────────────────────────────────────────────────

    def init(self):
        if self._initialized:
            return
        pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=1024)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(TOTAL_CH)
        self._initialized = True

    def quit(self):
        if self._initialized:
            pygame.mixer.quit()
            self._initialized = False

    # ── Volumen ───────────────────────────────────────────────────────────────

    def _vol_narrator(self) -> float:
        return float(self.cfg.get("vol_narrator", 1.0))

    def _vol_ambient(self) -> float:
        return float(self.cfg.get("vol_ambient", 0.18))

    def _vol_ost(self) -> float:
        return float(self.cfg.get("vol_ost", 0.12))

    def set_volume(self, channel: str, value: float):
        value = max(0.0, min(1.0, value))
        if channel == "narrator":
            self.cfg["vol_narrator"] = value
            ch = pygame.mixer.Channel(CH_VOICE)
            ch.set_volume(value)
        elif channel == "ambient":
            self.cfg["vol_ambient"] = value
            ch = pygame.mixer.Channel(CH_AMBIENT)
            ch.set_volume(value)
        elif channel == "ost":
            self.cfg["vol_ost"] = value
            ch = pygame.mixer.Channel(CH_OST)
            ch.set_volume(value)

    # ── Reproducción ──────────────────────────────────────────────────────────

    def play_scene(self, scene: dict, use_premixed: bool = True) -> bool:
        """
        Reproduce una escena. Si use_premixed=True intenta usar el mp3
        ya mezclado de Colab. Si no existe, mezcla en tiempo real.
        """
        self.init()
        self.stop()

        sid = scene.get("scene_id", 0)
        premixed_path = SCENES_DIR / f"scene_{sid:03d}_mixed.mp3"
        voice_path    = VOICE_DIR   / f"scene_{sid:03d}.mp3"

        if use_premixed and premixed_path.exists():
            return self._play_premixed(premixed_path)

        if voice_path.exists():
            return self._play_layered(scene, voice_path)

        return False

    def _play_premixed(self, path: Path) -> bool:
        """Reproduce el mp3 ya mezclado en un solo canal."""
        try:
            sound = pygame.mixer.Sound(str(path))
            ch    = pygame.mixer.Channel(CH_VOICE)
            ch.set_volume(1.0)
            ch.play(sound)
            self._playing = True
            self._paused  = False
            self._monitor_thread(ch, sound)
            return True
        except Exception as e:
            return False

    def _play_layered(self, scene: dict, voice_path: Path) -> bool:
        """Mezcla en tiempo real: voz + ambiente + OST en canales separados."""
        try:
            # Voz
            voice_sound = pygame.mixer.Sound(str(voice_path))
            ch_v = pygame.mixer.Channel(CH_VOICE)
            ch_v.set_volume(self._vol_narrator())
            ch_v.play(voice_sound)

            # Ambiente
            ambient_file = scene.get("ambient_file")
            if ambient_file:
                ambient_path = AMBIENT_DIR / ambient_file
                if ambient_path.exists():
                    amb_sound = pygame.mixer.Sound(str(ambient_path))
                    ch_a = pygame.mixer.Channel(CH_AMBIENT)
                    ch_a.set_volume(self._vol_ambient())
                    ch_a.play(amb_sound, loops=-1)
                    self._current_ambient = ambient_file

            # OST
            ost_file = scene.get("ost_file")
            if ost_file:
                ost_path = OST_DIR / ost_file
                if ost_path.exists():
                    ost_sound = pygame.mixer.Sound(str(ost_path))
                    ch_o = pygame.mixer.Channel(CH_OST)
                    ch_o.set_volume(self._vol_ost())
                    ch_o.play(ost_sound, loops=-1)
                    self._current_ost = ost_file

            self._playing = True
            self._paused  = False
            self._monitor_thread(ch_v, voice_sound)
            return True
        except Exception:
            return False

    def _monitor_thread(self, voice_ch: pygame.mixer.Channel, voice_sound: pygame.mixer.Sound):
        """Hilo que monitorea el fin de la voz y dispara on_scene_end."""
        total_ms = int(voice_sound.get_length() * 1000)

        def _watch():
            start = time.time()
            while voice_ch.get_busy():
                if self._paused:
                    time.sleep(0.1)
                    continue
                elapsed = int((time.time() - start) * 1000)
                if self.on_progress:
                    self.on_progress(min(elapsed, total_ms), total_ms)
                time.sleep(0.25)

            self._playing = False
            self._fade_background()
            if self.on_scene_end:
                self.on_scene_end()

        t = threading.Thread(target=_watch, daemon=True)
        t.start()

    def _fade_background(self, fade_ms: int = 2000):
        pygame.mixer.Channel(CH_AMBIENT).fadeout(fade_ms)
        pygame.mixer.Channel(CH_OST).fadeout(fade_ms)

    # ── Controles ─────────────────────────────────────────────────────────────

    def pause(self):
        if self._playing and not self._paused:
            pygame.mixer.pause()
            self._paused = True

    def resume(self):
        if self._playing and self._paused:
            pygame.mixer.unpause()
            self._paused = False

    def stop(self):
        pygame.mixer.stop()
        self._playing = False
        self._paused  = False
        self._current_ambient = None
        self._current_ost     = None

    def is_playing(self) -> bool:
        return self._playing and not self._paused

    def is_paused(self) -> bool:
        return self._paused
