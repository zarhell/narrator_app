"""
guion_repository.py — Único punto de lectura/escritura de `guion.json`.

Escritura atómica: el guion es trabajo del modelo más las asignaciones a mano
del usuario, así que una escritura a medias cuesta caro.
"""
import json
import os
import threading
from pathlib import Path
from typing import Optional

from .config import AMBIENT_DIR, FX_DIR, OST_DIR
from .logging_util import event
from ..domain.enums import Channel
from ..domain.guion import (
    Chapter, Guion, GuionError, PARAGRAPH_SEPARATOR, Scene,
    generate_text_filename, parse, to_dict,
)
from ..domain.prosody import PauseSettings
from ..domain.sound_duration import annotate, format_ms

_CHANNEL_DIRS = {
    Channel.AMBIENT.value: AMBIENT_DIR,
    Channel.OST.value:     OST_DIR,
    Channel.FX.value:      FX_DIR,
}


class GuionRepository:
    def __init__(self, guion_path: str | Path):
        self.path = Path(guion_path)
        self._guion: Optional[Guion] = None
        self._lock = threading.Lock()

    # ── Lectura ───────────────────────────────────────────────────────────────

    def load(self) -> bool:
        """False si el archivo todavía no existe."""
        if not self.path.exists():
            return False

        with open(self.path, encoding="utf-8") as f:
            raw = json.load(f)

        for scene in raw.get("scenes") or []:
            if isinstance(scene, dict):
                self._inject_text(scene)

        self._guion = parse(raw)
        return True

    def _inject_text(self, scene: dict) -> None:
        """Mete los párrafos del `.md` en el dict **antes** de parsear: `parse()`
        calcula `fx_files` y el texto narrado a partir de ellos, así que
        inyectarlos en el `Scene` ya construido dejaría los FX vacíos."""
        reference = scene.get("text_file")
        if not reference:
            return                      # guion viejo con el texto inline

        path = self._resolve(str(reference), scene.get("scene_id"))
        if not path.exists():
            raise GuionError(
                f"La escena {scene.get('scene_id')} apunta a '{reference}', que no existe "
                f"({path}). Restauralo o poné su texto inline en 'text'.")

        scene["text"] = _split_paragraphs(path.read_text(encoding="utf-8"))

    def _resolve(self, reference: str, scene_id=None) -> Path:
        """Ruta del `.md`, verificando que no se escape de la sesión."""
        base = self.path.parent.resolve()
        path = (base / reference).resolve()
        if not path.is_relative_to(base):
            raise GuionError(
                f"El 'text_file' de la escena {scene_id} apunta fuera de la sesión: "
                f"'{reference}'.")
        return path

    @property
    def guion(self) -> Guion:
        if self._guion is None:
            raise GuionError(
                f"El guion {self.path.name} no está cargado: llamá a load() primero.")
        return self._guion

    @property
    def scenes(self) -> list[Scene]:
        return self._guion.scenes if self._guion else []

    @property
    def chapters(self) -> list[Chapter]:
        return self._guion.chapters if self._guion else []

    def get_chapter(self, number: int) -> Optional[Chapter]:
        for chapter in self.chapters:
            if chapter.number == number:
                return chapter
        return None

    def get_scene(self, scene_id: int) -> Optional[Scene]:
        for scene in self.scenes:
            if scene.scene_id == scene_id:
                return scene
        return None

    # ── Escritura ─────────────────────────────────────────────────────────────

    def save(self, guion: Guion) -> None:
        """Escribe el mapa y un `.md` por escena (RF-21).

        **La atomicidad que importa es la del conjunto**: si los `.md` se
        renombran y el `guion.json` no, el guion apunta a un texto que ya
        cambió. Por eso primero se escribe todo en `.tmp` y recién al final se
        renombra, que es la parte que el sistema de archivos hace rápido.
        """
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pending: list[tuple[Path, Path]] = []

            for scene in guion.scenes:
                if not scene.paragraphs:
                    continue
                scene.text_file = generate_text_filename(scene.scene_id)
                pending.append(self._stage(self._resolve(scene.text_file),
                                           scene.raw_text + "\n"))

            pending.append(self._stage_map(guion))

            for tmp_path, final_path in pending:
                os.replace(tmp_path, final_path)

        self.load()

    def _stage_map(self, guion: Guion) -> tuple[Path, Path]:
        return self._stage(self.path,
                           json.dumps(to_dict(guion), ensure_ascii=False, indent=2))

    def annotate_sound_durations(self, settings: PauseSettings,
                                 chars_per_second: float) -> list[str]:
        """Recalcula `min_duration_ms` del catálogo y lo persiste (RF-23).

        Escribe **solo el mapa**, no los `.md`: el texto no cambió, y hacerlo
        pasar por `save()` reescribiría las 36 escenas para actualizar un
        número. La atomicidad del conjunto que cuida `save()` no aplica acá
        justamente porque el otro lado del conjunto no se toca.
        """
        if self._guion is None:
            return []

        changed = annotate(self._guion, settings, chars_per_second)
        if not changed:
            return []

        with self._lock:
            tmp_path, final_path = self._stage_map(self._guion)
            os.replace(tmp_path, final_path)

        return changed

    @staticmethod
    def _stage(destination: Path, content: str) -> tuple[Path, Path]:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = destination.with_suffix(destination.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        return tmp_path, destination

    # ── Validación ────────────────────────────────────────────────────────────

    def missing_audio_references(self) -> list[str]:
        """Dos casos distintos, y la diferencia importa: **sin asignar** es
        trabajo pendiente del usuario; un archivo **que no existe** es casi
        siempre un nombre mal escrito. Se reporta antes de sintetizar.

        Al código sin asignar se le agrega cuánto tiene que durar (RF-23): el
        `hint` dice qué buscar y la duración, cuál de los resultados sirve."""
        if self._guion is None:
            return []

        referenced = self._referenced_cues()

        problems: list[str] = []
        for cue in self._guion.sounds.values():
            if not cue.assigned:
                problems.append(f"{cue.code} ({cue.channel}): sin .mp3 asignado"
                                f"{self._wanted(cue, referenced)}")
                continue

            directory = _CHANNEL_DIRS.get(cue.channel)
            if directory is None:
                continue

            path = directory / cue.file
            if not path.exists() or path.stat().st_size == 0:
                event("audio.missing_file", level="warning",
                      code=cue.code, channel=cue.channel, file=cue.file)
                problems.append(
                    f"{cue.code} ({cue.channel}): falta {cue.file} en {directory.name}/")

        return problems

    def _referenced_cues(self) -> set[str]:
        """Los códigos de cama que alguna escena usa. No se deduce de
        `min_duration_ms == 0` porque un guion recién generado todavía no pasó
        por `annotate_sound_durations()` y ahí el 0 no significa nada."""
        return {code
                for scene in self.scenes
                for code in (scene.ambient_cue, scene.ost_cue)
                if code}

    @staticmethod
    def _wanted(cue, referenced: set[str]) -> str:
        detail = f" — {cue.hint}" if cue.hint else ""
        if cue.min_duration_ms > 0:
            return f"{detail} · conseguí uno de ≥ {format_ms(cue.min_duration_ms)}"
        if cue.channel != Channel.FX.value and cue.code not in referenced:
            return f"{detail} · [ninguna escena lo usa]"
        return detail


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split(PARAGRAPH_SEPARATOR) if p.strip()]
