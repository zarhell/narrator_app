"""
chapter_exporter.py — Un capítulo a un único archivo navegable (RF-07).

Mezcla voz + ambiente + OST por escena, concatena, y escribe al lado un sidecar
JSON con el offset de cada escena. Se eligió el sidecar sobre capítulos ID3
reales (mutagen) para no sumar una dependencia.

`export_scene()` saca una escena sola por el **mismo** `_mix_scene()`: lo que se
escucha en el ciclo corto de `--escena` es exactamente lo que va a sonar en el
capítulo, y no una segunda mezcla que se desincroniza de esta.
"""
import json
import math
from pathlib import Path

from pydub import AudioSegment

from .audio_mix import DuckSettings, duck, loop_to_length
from .config import AppConfig, AMBIENT_DIR, OST_DIR
from .fx_resolver import resolve_fx_cues
from .logging_util import event
from ..domain.guion import Chapter, Scene


class ChapterExportError(Exception):
    """El capítulo no se puede exportar (ej. falta la voz de alguna escena)."""


class ChapterExporter:
    def __init__(self, cfg: AppConfig, voice_dir: Path, chapters_dir: Path,
                 output_format: str = "mp3", preview_dir: Path | None = None):
        self.cfg = cfg
        self.voice_dir = Path(voice_dir)
        self.chapters_dir = Path(chapters_dir)
        self.output_format = output_format
        # Hermana de chapters/, no dentro: lo que deja --escena es descartable y
        # así se borra de una sin llevarse el entregable puesto.
        self.preview_dir = (Path(preview_dir) if preview_dir
                            else self.chapters_dir.parent / "preview")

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

    # ── Una escena suelta (ciclo corto de la ambientación) ────────────────────

    def export_scene(self, scene: Scene) -> Path:
        """La escena ya mezclada, para escuchar los sonidos sin rehacer el
        capítulo. Sin sidecar: una escena no se navega."""
        self.preview_dir.mkdir(parents=True, exist_ok=True)
        audio_path = self.preview_dir / f"scene_{scene.scene_id:03d}.{self.output_format}"
        self._mix_scene(scene).export(audio_path, format=self.output_format)
        return audio_path

    def scene_sounds(self, scene: Scene) -> tuple[str, ...]:
        """Qué suena encima de la voz, con el archivo ya resuelto **en disco**.

        Es lo que imprime `--escena`, y por eso mira el filesystem y no el
        guion: una escena sin ambiente y otra con el nombre mal escrito en el
        catálogo producen el mismo mp3, y sin esto se verían igual también.
        """
        sounds = [f"{path.parent.name}: {path.name}" for path, _ in self._beds(scene)]

        fx = sorted({path.name for path, _ in resolve_fx_cues(scene, 0)})
        if fx:
            sounds.append(f"fx: {', '.join(fx)}")
        return tuple(sounds)

    # ── Mezcla de una escena ──────────────────────────────────────────────────

    def _mix_scene(self, scene: Scene) -> AudioSegment:
        voice = self._load_voice(scene)
        beds = self._beds(scene)

        # El solo es silencio al principio de la voz: así es un hueco más y el
        # ducking lo levanta sin lógica aparte. Sin cama que suene ahí sería
        # silencio a secas, y el guion sale del normalizador con `solo_ms` en
        # casi todas las escenas y los `.mp3` sin asignar todavía.
        solo_ms = max(scene.ambient_solo_ms, scene.ost_solo_ms) if beds else 0
        voice_track = AudioSegment.silent(duration=solo_ms) + voice if solo_ms else voice

        mixed = voice_track
        for path, settings in beds:
            bed = loop_to_length(AudioSegment.from_file(path), len(voice_track))
            mixed = mixed.overlay(self._fade_out(duck(bed, voice_track, settings)))

        return self._overlay_fx(mixed, scene, len(voice), solo_ms)

    def _load_voice(self, scene: Scene) -> AudioSegment:
        voice_path = self.voice_dir / f"scene_{scene.scene_id:03d}.mp3"
        if not voice_path.exists():
            event("export.missing_voice", level="error",
                  scene_id=scene.scene_id, expected=voice_path.name)
            raise ChapterExportError(
                f"Falta la voz sintetizada de la escena {scene.scene_id} ({voice_path})")
        return AudioSegment.from_file(voice_path) + self._to_db(self.cfg.vol_narrator)

    def _beds(self, scene: Scene) -> list[tuple[Path, DuckSettings]]:
        """Las camas que **existen en disco**, con sus dos niveles. El filtro va
        acá porque el resto del método necesita saber si va a sonar algo."""
        candidates = (
            (scene.ambient_file, AMBIENT_DIR, self.cfg.vol_ambient, self.cfg.vol_ambient_solo),
            (scene.ost_file,     OST_DIR,     self.cfg.vol_ost,     self.cfg.vol_ost_solo),
        )

        beds: list[tuple[Path, DuckSettings]] = []
        for filename, directory, under, solo in candidates:
            if not filename:
                continue

            path = directory / filename
            if not path.exists():
                event("export.missing_bed", level="warning", scene_id=scene.scene_id,
                      channel=directory.name, file=filename)
                continue

            beds.append((path, DuckSettings(
                under_voice_db=self._to_db(under),
                solo_db=self._to_db(max(solo, under)),
                fade_ms=self.cfg.duck_fade_ms,
                min_gap_ms=self.cfg.duck_min_gap_ms,
            )))
        return beds

    def _fade_out(self, bed: AudioSegment) -> AudioSegment:
        """Baja la cama al terminar la escena en vez de cortarla de golpe. Es lo
        único que hace `fade_ms`, y solo sobre el ambiente. No hay fundido de
        entrada a propósito: una escena con `solo_ms` abre justamente para que
        el lugar se escuche ya presente."""
        fade_ms = min(self.cfg.fade_ms, len(bed) // 2)
        return bed.fade_out(fade_ms) if fade_ms > 0 else bed

    def _overlay_fx(self, mixed: AudioSegment, scene: Scene,
                    narration_ms: int, offset_ms: int) -> AudioSegment:
        """Acá la posición es exacta: ya se conoce la duración real de la
        narración. Las posiciones se miden sobre la voz y se corren `offset_ms`,
        que es lo que dura el solo del principio."""
        for fx_path, position_ms in resolve_fx_cues(scene, narration_ms):
            fx_segment = AudioSegment.from_file(fx_path) + self._to_db(self.cfg.vol_fx)
            mixed = mixed.overlay(fx_segment,
                                  position=min(position_ms + offset_ms, len(mixed)))
        return mixed

    # ── Capítulo ──────────────────────────────────────────────────────────────

    def _concatenate(self, segments: list[AudioSegment]) -> tuple[AudioSegment, list[int]]:
        """Pega las escenas con un silencio en medio, **sin crossfade**: lo que
        se cruzaba era narración con narración, 2,5 s de una voz encima de la
        otra en cada corte, y el offset del sidecar apuntaba 2,5 s antes del
        arranque real. El fundido que sí tiene sentido está en `_fade_out()`."""
        gap = AudioSegment.silent(duration=max(0, self.cfg.scene_gap_ms))

        combined = segments[0]
        offsets_ms = [0]
        for segment in segments[1:]:
            combined += gap
            offsets_ms.append(len(combined))
            combined += segment
        return combined, offsets_ms

    @staticmethod
    def _to_db(linear_volume: float) -> float:
        return 20 * math.log10(max(linear_volume, 1e-4))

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
