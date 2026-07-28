"""
sound_list_parser.py — Parser y sincronizador de context/listado_sonidos_requeridos.md.

Lee la fuente de sonidos del usuario (listado_sonidos_requeridos.md),
extrae las asignaciones de Ambiente, OST y FX para cada escena,
y los descarga y guarda en /sounds/ambient, /sounds/ost y /sounds/fx.
"""
import re
from pathlib import Path
from typing import NamedTuple, Optional

from .config import BASE_DIR, AMBIENT_DIR, OST_DIR, FX_DIR
from .logging_util import log

URL_RE = re.compile(r"https?://[^\s\]\)\">]+")
SCENE_HEADER_RE = re.compile(r"^###\s+ESCENA\s+(\d+):", re.IGNORECASE)
FX_LINE_RE = re.compile(r"`(FX_\d+_\d+)`.*?:?\s*(https?://[^\s\]\)\">]+)", re.IGNORECASE)


class ParsedSoundItem(NamedTuple):
    scene_id: int
    channel: str       # "ambient" | "ost" | "fx"
    fx_code: str       # ej: "" o "FX_01_01"
    url: str
    target_path: Path


class SoundListParser:
    """Parsea context/listado_sonidos_requeridos.md y extrae asignaciones."""

    def __init__(self, manifest_path: Path | None = None):
        self.manifest_path = manifest_path or (BASE_DIR / "context" / "listado_sonidos_requeridos.md")

    def parse(self) -> list[ParsedSoundItem]:
        if not self.manifest_path.exists():
            log.warning("No se encontró el archivo de manifiesto de sonidos: %s", self.manifest_path)
            return []

        content = self.manifest_path.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines()

        items: list[ParsedSoundItem] = []
        current_scene_id: int | None = None
        current_channel: str | None = None

        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue

            # Detectar inicio de escena
            m_scene = SCENE_HEADER_RE.match(line_str)
            if m_scene:
                current_scene_id = int(m_scene.group(1))
                current_channel = None
                continue

            if current_scene_id is None:
                continue

            # Detectar bloque de canal
            if "* **Ambiente:**" in line_str:
                current_channel = "ambient"
            elif "* **OST:**" in line_str:
                current_channel = "ost"
            elif "* **FX" in line_str:
                current_channel = "fx"

            # Extraer URL de Ambiente u OST
            if current_channel in ("ambient", "ost") and "**Link YT / Pista:**" in line_str:
                m_url = URL_RE.search(line_str)
                if m_url:
                    url = m_url.group(0)
                    target_dir = AMBIENT_DIR if current_channel == "ambient" else OST_DIR
                    target_path = target_dir / f"scene_{current_scene_id:03d}_{current_channel}.mp3"
                    items.append(ParsedSoundItem(
                        scene_id=current_scene_id,
                        channel=current_channel,
                        fx_code="",
                        url=url,
                        target_path=target_path
                    ))

            # Extraer URL de FX (ej: `FX_01_01`: https://...)
            m_fx = FX_LINE_RE.search(line_str)
            if m_fx:
                fx_code = m_fx.group(1)
                url = m_fx.group(2)
                target_path = FX_DIR / f"{fx_code}.mp3"
                items.append(ParsedSoundItem(
                    scene_id=current_scene_id,
                    channel="fx",
                    fx_code=fx_code,
                    url=url,
                    target_path=target_path
                ))

        return items


def sync_sounds_from_manifest(yt_searcher, cache, manifest_path: Path | None = None,
                               download_missing: bool = True, progress_callback=None) -> dict:
    """
    Sincroniza context/listado_sonidos_requeridos.md con la caché y descarga
    los archivos de audio a sus respectivas carpetas en /sounds/* (ambient, ost, fx).
    """
    parser = SoundListParser(manifest_path)
    items = parser.parse()

    downloaded_count = 0
    updated_cache_count = 0

    for item in items:
        # Sincronizar en caché si es ambiente u ost
        if item.channel in ("ambient", "ost"):
            title = f"Escena {item.scene_id} {item.channel.upper()}"
            try:
                rel_path = str(item.target_path.relative_to(BASE_DIR))
            except ValueError:
                rel_path = str(item.target_path)

            cache.set_scene_audio(
                item.scene_id,
                item.channel,
                url=item.url,
                title=title,
                local_path=rel_path if item.target_path.exists() else None
            )
            updated_cache_count += 1

        # Descargar el archivo a /sounds/ si no existe
        if download_missing and yt_searcher and yt_searcher.is_available():
            if not item.target_path.exists() or item.target_path.stat().st_size == 0:
                if progress_callback:
                    name = item.fx_code if item.channel == "fx" else f"scene_{item.scene_id:03d}_{item.channel}"
                    progress_callback(name, item.url)
                dl = yt_searcher.download_audio(item.url, item.target_path)
                if dl:
                    downloaded_count += 1
                    if item.channel in ("ambient", "ost"):
                        try:
                            rel_path = str(dl.relative_to(BASE_DIR))
                        except ValueError:
                            rel_path = str(dl)
                        cache.set_scene_audio(
                            item.scene_id, item.channel, url=item.url,
                            title=f"Escena {item.scene_id} {item.channel.upper()}",
                            local_path=rel_path
                        )

    return {
        "total_items": len(items),
        "updated_cache": updated_cache_count,
        "downloaded": downloaded_count
    }
