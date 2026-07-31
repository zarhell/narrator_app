"""
chapter_exporter.py — Exporta un capítulo a un único archivo navegable (RF-07).

Mezcla voz + ambiente + OST por escena y concatena las escenas del capítulo.
Escribe, junto al audio, un sidecar JSON con el offset de inicio de cada
escena — la metadata de navegación que un reproductor externo puede leer.
(context/spec/arquitectura-propuesta.md deja abierta la alternativa de capítulos
ID3 reales vía mutagen; se elige el sidecar para no sumar una dependencia.)
"""
import json
import math
from pathlib import Path

from pydub import AudioSegment

from .config import AppConfig, AMBIENT_DIR, OST_DIR
from .fx_resolver import resolve_fx_cues
from .logging_util import event
from ..domain.scene_loader import Chapter, Scene


class ChapterExportError(Exception):
    """El capítulo no se puede exportar (ej. falta la voz de alguna escena)."""


class ChapterExporter:
    """Implementa el Protocol ChapterExporterPort (app/domain/ports.py)."""

    def __init__(self, cfg: AppConfig, voice_dir: Path, chapters_dir: Path,
                 output_format: str = "mp3"):
        self.cfg = cfg
        self.voice_dir = Path(voice_dir)
        self.chapters_dir = Path(chapters_dir)
        self.output_format = output_format

    def export(self, chapter: Chapter) -> Path:
        if not chapter.scenes:
            raise ChapterExportError(f"Capítulo {chapter.number} no tiene escenas")

        mixed_scenes = [self._mix_scene(scene) for scene in chapter.scenes]
        combined, offsets_ms = self._concatenate(mixed_scenes)

        self.chapters_dir.mkdir(parents=True, exist_ok=True)
        audio_path = self.chapters_dir / f"chapter_{chapter.number:02d}.{self.output_format}"
        combined.export(audio_path, format=self.output_format)

        self._write_metadata(chapter, offsets_ms, audio_path)
        return audio_path

    def _mix_scene(self, scene: Scene) -> AudioSegment:
        voice_path = self.voice_dir / f"scene_{scene.scene_id:03d}.mp3"
        if not voice_path.exists():
            event("export.missing_voice", level="error",
                  scene_id=scene.scene_id, expected=voice_path.name)
            raise ChapterExportError(
                f"Falta la voz sintetizada de la escena {scene.scene_id} ({voice_path})")

        mixed = AudioSegment.from_file(voice_path) + self._to_db(self.cfg.vol_narrator)

        for filename, directory, volume in (
            (scene.ambient_file, AMBIENT_DIR, self.cfg.vol_ambient),
            (scene.ost_file,     OST_DIR,     self.cfg.vol_ost),
        ):
            if not filename:
                continue
            path = directory / filename
            if not path.exists():
                continue
            layer = self._loop_to_length(AudioSegment.from_file(path), len(mixed))
            mixed = mixed.overlay(layer + self._to_db(volume))

        return self._overlay_fx(mixed, scene)

    def _overlay_fx(self, mixed: AudioSegment, scene: Scene) -> AudioSegment:
        """
        Superpone los FX puntuales (RF-08). Acá la posición es exacta: ya se
        conoce la duración real de la escena mezclada, no hay que estimarla
        como en la reproducción en vivo.
        """
        for fx_path, offset_ms in resolve_fx_cues(scene, len(mixed)):
            fx_segment = AudioSegment.from_file(fx_path) + self._to_db(self.cfg.vol_fx)
            mixed = mixed.overlay(fx_segment, position=min(offset_ms, len(mixed)))
        return mixed

    def _concatenate(self, segments: list[AudioSegment]) -> tuple[AudioSegment, list[int]]:
        combined = segments[0]
        offsets_ms = [0]
        for segment in segments[1:]:
            fade_ms = min(self.cfg.fade_ms, len(combined), len(segment))
            offsets_ms.append(len(combined) - fade_ms)
            combined = combined.append(segment, crossfade=fade_ms) if fade_ms > 0 \
                else combined + segment
        return combined, offsets_ms

    @staticmethod
    def _to_db(linear_volume: float) -> float:
        return 20 * math.log10(max(linear_volume, 1e-4))

    @staticmethod
    def _loop_to_length(segment: AudioSegment, target_ms: int) -> AudioSegment:
        if len(segment) >= target_ms:
            return segment[:target_ms]
        looped = segment
        while len(looped) < target_ms:
            looped += segment
        return looped[:target_ms]

    def _write_metadata(self, chapter: Chapter, offsets_ms: list[int], audio_path: Path) -> None:
        metadata = {
            "chapter": chapter.number,
            "title":   chapter.title,
            "scenes": [
                {"scene_id": scene.scene_id, "title": scene.title, "start_ms": offset}
                for scene, offset in zip(chapter.scenes, offsets_ms)
            ],
        }
        sidecar_path = audio_path.with_suffix(".json")
        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
