"""
playback_controller.py — Lógica de reproducción sin UI (mejora #2 SRP).

Extrae de ui.py toda la coordinación de audio: qué fuente usar por escena
y navegación entre escenas de un capítulo. Todo el audio (voz, ambiente,
OST) sale de archivos locales — la curación es manual (RF-03) y las rutas
viven en scene_map.json (RF-06), ya no hay streams de YouTube que resolver.

No importa Rich ni imprime nada: recibe los servicios por inyección (DIP)
y expone métodos que la UI llama y cuyo resultado la UI muestra. Esto lo
hace testeable con mocks, a diferencia del código anterior.
"""
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Optional

from .config        import AppConfig, AMBIENT_DIR, OST_DIR, VOICE_DIR, SCENES_DIR
from ..domain.enums         import Channel
from .logging_util  import log
from ..domain.scene_loader  import Chapter, Scene


class AudioSource(Enum):
    """De dónde sale el audio de una escena."""
    PREMIXED = auto()   # mp3 ya mezclado por adelantado → pygame
    LAYERED  = auto()   # voz + ambiente + OST locales → mpv
    NONE     = auto()   # sin audio disponible


@dataclass
class ScenePlan:
    """Plan de reproducción resuelto para una escena (sin efectos)."""
    scene:         Scene
    source:        AudioSource
    voice_path:    Optional[Path] = None
    premixed_path: Optional[Path] = None
    ambient_path:  Optional[Path] = None
    ost_path:      Optional[Path] = None


class PlaybackController:
    """
    Coordina la reproducción de un capítulo. La UI le pide planes y le
    ordena reproducir; el controller no sabe nada de la presentación.
    """

    def __init__(self, cfg: AppConfig, pygame_engine, mpv_player):
        self.cfg      = cfg
        self.pygame   = pygame_engine
        self.mpv      = mpv_player

        self._chapter: Optional[Chapter] = None
        self._index   = 0

    # ── Navegación de capítulo ────────────────────────────────────────────────

    def start_chapter(self, chapter: Chapter) -> None:
        self._chapter = chapter
        self._index   = 0

    @property
    def current_scene(self) -> Optional[Scene]:
        if not self._chapter or not (0 <= self._index < len(self._chapter.scenes)):
            return None
        return self._chapter.scenes[self._index]

    @property
    def position(self) -> tuple[int, int]:
        total = len(self._chapter.scenes) if self._chapter else 0
        return (self._index + 1, total)

    def next_scene(self) -> Optional[Scene]:
        self._index += 1
        return self.current_scene

    def prev_scene(self) -> Optional[Scene]:
        self._index = max(0, self._index - 1)
        return self.current_scene

    def has_more(self) -> bool:
        return bool(self._chapter) and self._index < len(self._chapter.scenes)

    # ── Resolución del plan de audio ──────────────────────────────────────────

    def build_plan(self, scene: Scene) -> ScenePlan:
        """Decide la fuente de audio sin reproducir todavía (testeable)."""
        premixed = SCENES_DIR / f"scene_{scene.scene_id:03d}_mixed.mp3"
        voice    = VOICE_DIR  / f"scene_{scene.scene_id:03d}.mp3"

        if premixed.exists():
            return ScenePlan(scene, AudioSource.PREMIXED, premixed_path=premixed)

        ambient_path = self._resolve_local(AMBIENT_DIR, scene.ambient_file)
        ost_path     = self._resolve_local(OST_DIR, scene.ost_file)

        if voice.exists() or ambient_path or ost_path:
            return ScenePlan(
                scene, AudioSource.LAYERED,
                voice_path=voice if voice.exists() else None,
                ambient_path=ambient_path, ost_path=ost_path,
            )

        return ScenePlan(scene, AudioSource.NONE)

    @staticmethod
    def _resolve_local(directory: Path, filename: Optional[str]) -> Optional[Path]:
        if not filename:
            return None
        path = directory / filename
        return path if path.exists() else None

    # ── Ejecución del plan ────────────────────────────────────────────────────

    def play(self, plan: ScenePlan) -> None:
        """Ejecuta el plan resuelto en los reproductores correspondientes."""
        self.stop()

        if plan.source is AudioSource.PREMIXED:
            self.pygame.play_scene(plan.scene.__dict__, use_premixed=True)
            return

        if plan.source is AudioSource.LAYERED:
            if plan.voice_path:
                self.mpv.play(Channel.VOICE.value, str(plan.voice_path),
                              volume=self.cfg.vol_narrator)
            if plan.ambient_path:
                self.mpv.play(Channel.AMBIENT.value, str(plan.ambient_path),
                              volume=self.cfg.vol_ambient, loop=True)
            if plan.ost_path:
                self.mpv.play(Channel.OST.value, str(plan.ost_path),
                              volume=self.cfg.vol_ost, loop=True)
            return

        log.info("Escena %s sin audio", plan.scene.scene_id)

    def pause(self) -> None:
        self.mpv.pause()
        self.pygame.pause()

    def resume(self) -> None:
        self.mpv.resume()
        self.pygame.resume()

    def stop(self) -> None:
        self.mpv.stop()
        self.pygame.stop()

    def is_paused(self) -> bool:
        return self.mpv.is_paused() if hasattr(self.mpv, "is_paused") else False
