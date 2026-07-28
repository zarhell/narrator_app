"""
yt_cache.py — Cache de resultados de YouTube y selecciones por escena.
Evita búsquedas repetidas y guarda las elecciones del usuario.

Estructura del cache:
{
  "scene_audio": {
    "scene_1_ambient": {"url": "...", "title": "...", "stream_url": "..."},
    "scene_1_ost":     {"url": "...", "title": "...", "stream_url": "..."},
  },
  "search_cache": {
    "medieval tavern ambience...": [{"title":..., "url":..., "duration_s":...}, ...]
  }
}
"""
import json
import os
import threading
import time
from pathlib import Path


CACHE_VERSION  = 2
STREAM_TTL_S   = 6 * 3600   # URLs de stream caducan en ~6h


class YTCache:
    def __init__(self, cache_path: Path):
        self.path = cache_path
        self._lock = threading.Lock()
        self._data: dict = self._load()

    # ── Persistencia ──────────────────────────────────────────────────────────

    def _load(self) -> dict:
        if self.path.exists():
            try:
                with open(self.path, encoding="utf-8") as f:
                    d = json.load(f)
                if d.get("version") == CACHE_VERSION:
                    return d
            except Exception:
                pass
        return {"version": CACHE_VERSION, "scene_audio": {}, "search_cache": {}}

    def save(self):
        """Escritura atómica bajo lock: escribe a tmp y renombra (mejora #7)."""
        with self._lock:
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)   # rename atómico en el mismo FS

    # ── Selecciones de escena ─────────────────────────────────────────────────

    def _key(self, scene_id: int, channel: str) -> str:
        return f"scene_{scene_id}_{channel}"

    def get_scene_audio(self, scene_id: int, channel: str) -> dict | None:
        """Devuelve la entrada guardada para (escena, canal) o None."""
        entry = self._data["scene_audio"].get(self._key(scene_id, channel))
        if not entry:
            return None
        # Verificar si la stream_url ha caducado
        saved_at   = entry.get("saved_at", 0)
        stream_url = entry.get("stream_url")
        if stream_url and (time.time() - saved_at) > STREAM_TTL_S:
            entry["stream_url"] = None  # Caduco, se necesitará re-extraer
        return entry

    def set_scene_audio(self, scene_id: int, channel: str, url: str,
                        title: str, stream_url: str | None = None,
                        local_path: str | None = None):
        key = self._key(scene_id, channel)
        existing = self._data["scene_audio"].get(key, {})
        self._data["scene_audio"][key] = {
            "url":        url,
            "title":      title,
            "stream_url": stream_url,
            "local_path": local_path or existing.get("local_path"),
            "saved_at":   time.time(),
        }
        self.save()

    def clear_scene_audio(self, scene_id: int, channel: str):
        key = self._key(scene_id, channel)
        self._data["scene_audio"].pop(key, None)
        self.save()

    def has_scene_audio(self, scene_id: int, channel: str) -> bool:
        return self._key(scene_id, channel) in self._data["scene_audio"]

    # ── Cache de búsquedas ────────────────────────────────────────────────────

    def get_search(self, query: str) -> list[dict] | None:
        entry = self._data["search_cache"].get(query)
        if not entry:
            return None
        # Cache de búsqueda válido por 24h
        if (time.time() - entry.get("ts", 0)) > 86400:
            return None
        return entry.get("results", [])

    def set_search(self, query: str, results: list[dict]):
        self._data["search_cache"][query] = {
            "results": results,
            "ts":      time.time(),
        }
        # Limpiar búsquedas viejas (mantener últimas 100)
        if len(self._data["search_cache"]) > 100:
            old_keys = sorted(
                self._data["search_cache"],
                key=lambda k: self._data["search_cache"][k].get("ts", 0)
            )[:20]
            for k in old_keys:
                del self._data["search_cache"][k]
        self.save()

    # ── Resumen ───────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        return {
            "scene_entries": len(self._data["scene_audio"]),
            "search_entries": len(self._data["search_cache"]),
        }
