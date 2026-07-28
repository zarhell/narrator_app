"""
playback_controller.py — Lógica de reproducción sin UI (mejora #2 SRP).

Extrae de ui.py toda la coordinación de audio: qué fuente usar por escena,
resolución de streams de YouTube y navegación entre escenas de un capítulo.

No importa Rich ni imprime nada: recibe los servicios por inyección (DIP)
y expone métodos que la UI llama y cuyo resultado la UI muestra. Esto lo
hace testeable con mocks, a diferencia del código anterior.
"""
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Optional

from .config        import AppConfig, BASE_DIR, AMBIENT_DIR, OST_DIR, VOICE_DIR, SCENES_DIR
from .enums         import Channel
from .logging_util  import log
from .scene_loader  import Chapter, Scene
from .yt_cache      import YTCache


class AudioSource(Enum):
    """De dónde sale el audio de una escena."""
    PREMIXED = auto()   # mp3 ya mezclado (Colab) → pygame
    LAYERED  = auto()   # voz local + streams YouTube → mpv
    NONE     = auto()   # sin audio disponible


@dataclass
class ScenePlan:
    """Plan de reproducción resuelto para una escena (sin efectos)."""
    scene:        Scene
    source:       AudioSource
    voice_path:   Optional[Path] = None
    premixed_path: Optional[Path] = None
    ambient_stream: Optional[str] = None
    ost_stream:     Optional[str] = None
    ambient_title:  str = ""
    ost_title:      str = ""


class PlaybackController:
    """
    Coordina la reproducción de un capítulo. La UI le pide planes y le
    ordena reproducir; el controller no sabe nada de la presentación.
    """

    def __init__(self, cfg: AppConfig, pygame_engine, mpv_player,
                 yt_searcher, cache: YTCache):
        self.cfg      = cfg
        self.pygame   = pygame_engine
        self.mpv      = mpv_player
        self.yt       = yt_searcher
        self.cache    = cache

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

        if voice.exists() or self._has_yt_audio(scene):
            plan = ScenePlan(scene, AudioSource.LAYERED,
                             voice_path=voice if voice.exists() else None)
            self._attach_streams(plan, scene)
            return plan

        return ScenePlan(scene, AudioSource.NONE)

    def _has_yt_audio(self, scene: Scene) -> bool:
        return (self.cache.has_scene_audio(scene.scene_id, Channel.AMBIENT.value)
                or self.cache.has_scene_audio(scene.scene_id, Channel.OST.value))

    def _attach_streams(self, plan: ScenePlan, scene: Scene) -> None:
        for channel in (Channel.AMBIENT, Channel.OST):
            entry = self.cache.get_scene_audio(scene.scene_id, channel.value)
            if not entry:
                continue
            stream = self._resolve_stream(entry, scene.scene_id, channel.value)
            if channel is Channel.AMBIENT:
                plan.ambient_stream, plan.ambient_title = stream, entry.get("title", "")
            else:
                plan.ost_stream, plan.ost_title = stream, entry.get("title", "")

    def _resolve_stream(self, entry: dict, scene_id: int, channel: str) -> Optional[str]:
        """Devuelve la ruta del archivo local guardado en /sounds (si existe) o la stream_url."""
        local_rel = entry.get("local_path")
        if local_rel:
            local_p = BASE_DIR / local_rel if not Path(local_rel).is_absolute() else Path(local_rel)
            if local_p.exists() and local_p.stat().st_size > 0:
                return str(local_p)

        yt_url = entry.get("url")
        if not yt_url:
            return None

        # Si el modo de audio es local, descargar el archivo a /sounds usando yt-dlp
        mode = self.cfg.get("yt_audio_mode", "stream")
        if mode == "local":
            target_dir = AMBIENT_DIR if channel == Channel.AMBIENT.value else OST_DIR
            target_file = target_dir / f"scene_{scene_id:03d}_{channel}.mp3"
            downloaded = self.yt.download_audio(yt_url, target_file)
            if downloaded:
                try:
                    rel_path = str(downloaded.relative_to(BASE_DIR))
                except ValueError:
                    rel_path = str(downloaded)
                self.cache.set_scene_audio(
                    scene_id, channel, url=yt_url, title=entry.get("title", ""),
                    stream_url=entry.get("stream_url"), local_path=rel_path
                )
                return str(downloaded)

        if entry.get("stream_url"):
            return entry["stream_url"]

        stream = self.yt.get_stream_url(yt_url)
        if stream:
            self.cache.set_scene_audio(
                scene_id, channel, url=yt_url, title=entry.get("title", ""),
                stream_url=stream, local_path=entry.get("local_path")
            )
        return stream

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
            if plan.ambient_stream:
                self.mpv.play(Channel.AMBIENT.value, plan.ambient_stream,
                              volume=self.cfg.vol_ambient, loop=True)
            if plan.ost_stream:
                self.mpv.play(Channel.OST.value, plan.ost_stream,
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
