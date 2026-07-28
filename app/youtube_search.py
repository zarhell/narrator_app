"""
youtube_search.py — Búsqueda en YouTube con yt-dlp.
Extrae URLs de stream de audio sin descargar archivos.
Soporta búsqueda por query y extracción de URL directa.
"""
import subprocess
import json
import re
from pathlib import Path
from dataclasses import dataclass

from .logging_util import log


@dataclass
class YTResult:
    title:       str
    url:         str          # URL de YouTube (watch?v=...)
    stream_url:  str | None   # URL directa de audio (caducable ~6h)
    duration_s:  int
    channel:     str
    thumbnail:   str | None = None

    @property
    def duration_str(self) -> str:
        m, s = divmod(self.duration_s, 60)
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

    def __str__(self) -> str:
        return f"{self.title} — {self.channel} [{self.duration_str}]"


class YouTubeSearcher:
    """Wrapper de yt-dlp para buscar y extraer URLs de audio de YouTube."""

    YT_SEARCH_URL = "ytsearch{n}:{query}"

    def __init__(self, audio_format: str = "bestaudio/best",
                 cookies_from_browser: str = "", cookies_file: str = ""):
        self.audio_format = audio_format
        self.cookies_from_browser = cookies_from_browser
        self.cookies_file = cookies_file
        self._ytdlp_ok: bool | None = None

    def _cookie_args(self) -> list[str]:
        """
        Esquiva el bloqueo anti-bot de YouTube reutilizando cookies de sesión.
        cookies_file (cookies.txt exportado manualmente) tiene prioridad porque
        Chrome/Edge modernos en Windows bloquean --cookies-from-browser vía
        Application-Bound Encryption (DPAPI falla).
        """
        if self.cookies_file:
            return ["--cookies", self.cookies_file]
        if self.cookies_from_browser:
            return ["--cookies-from-browser", self.cookies_from_browser]
        return []

    # ── Verificación ──────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        if self._ytdlp_ok is not None:
            return self._ytdlp_ok
        try:
            result = subprocess.run(
                ["yt-dlp", "--version"],
                capture_output=True, text=True, timeout=5
            )
            self._ytdlp_ok = result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            self._ytdlp_ok = False
        return self._ytdlp_ok

    # ── Búsqueda ──────────────────────────────────────────────────────────────

    def search(self, query: str, max_results: int = 5) -> list[YTResult]:
        """
        Busca en YouTube y devuelve resultados con metadatos.
        NO extrae stream_url todavía (más rápido para listar).
        """
        if not self.is_available():
            raise RuntimeError("yt-dlp no encontrado. Instálalo: pip install yt-dlp")

        search_url = f"ytsearch{max_results}:{query}"

        cmd = [
            "yt-dlp",
            "--dump-json",
            "--no-playlist",
            "--flat-playlist",
            "--skip-download",
            *self._cookie_args(),
            search_url,
        ]

        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=30, encoding="utf-8", errors="replace"
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Timeout buscando en YouTube. Verifica tu conexión.")

        results = []
        for line in proc.stdout.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                results.append(YTResult(
                    title=data.get("title", "Sin título"),
                    url=f"https://www.youtube.com/watch?v={data.get('id', '')}",
                    stream_url=None,  # Se extrae luego al reproducir
                    duration_s=int(data.get("duration") or 0),
                    channel=data.get("channel") or data.get("uploader", ""),
                    thumbnail=data.get("thumbnail"),
                ))
            except (json.JSONDecodeError, KeyError):
                continue

        return results

    # ── Extracción de stream URL ───────────────────────────────────────────────

    def get_stream_url(self, yt_url: str, format: str | None = None) -> str | None:
        """
        Extrae la URL directa del stream de audio para reproducción con mpv.
        La URL caduca en ~6 horas (limitación de YouTube).
        """
        if not self.is_available():
            return None

        fmt = format or self.audio_format
        cmd = [
            "yt-dlp",
            "-f", fmt,
            "--get-url",
            "--no-playlist",
            *self._cookie_args(),
            yt_url,
        ]

        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=20, encoding="utf-8", errors="replace"
            )
            url = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else None
            return url if url and url.startswith("http") else None
        except (subprocess.TimeoutExpired, IndexError):
            return None

    def get_full_result(self, yt_url: str) -> YTResult | None:
        """Obtiene metadatos completos + stream_url de una URL directa."""
        if not self.is_available():
            return None

        cmd = [
            "yt-dlp",
            "--dump-json",
            "--no-playlist",
            "-f", self.audio_format,
            *self._cookie_args(),
            yt_url,
        ]

        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=20, encoding="utf-8", errors="replace"
            )
            if not proc.stdout.strip():
                if proc.stderr.strip():
                    log.error("yt-dlp no devolvió datos para %s: %s", yt_url, proc.stderr.strip())
                return None
            data = json.loads(proc.stdout.strip().splitlines()[0])
            # Extraer stream url del JSON
            formats = data.get("formats", [])
            stream_url = None
            for f in reversed(formats):
                if f.get("acodec") != "none" and f.get("url"):
                    stream_url = f["url"]
                    break
            if not stream_url:
                stream_url = self.get_stream_url(yt_url)

            return YTResult(
                title=data.get("title", ""),
                url=yt_url,
                stream_url=stream_url,
                duration_s=int(data.get("duration") or 0),
                channel=data.get("channel") or data.get("uploader", ""),
                thumbnail=data.get("thumbnail"),
            )
        except Exception:
            return None

    def download_audio(self, yt_url: str, output_path: Path) -> Path | None:
        """
        Descarga el audio de una URL de YouTube a un archivo local en /sounds
        usando yt-dlp (youtube-dl).
        """
        if not self.is_available():
            log.error("yt-dlp no está disponible para descargar audio")
            return None

        output_path = Path(output_path)
        if output_path.exists() and output_path.stat().st_size > 0:
            return output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)
        stem_path = output_path.with_suffix("")

        cmd = [
            "yt-dlp",
            "-x",
            "--audio-format", "mp3",
            "--audio-quality", "0",
            "-o", f"{stem_path}.%(ext)s",
            "--no-playlist",
            *self._cookie_args(),
            yt_url,
        ]

        try:
            log.info("Descargando audio de YouTube (%s) -> %s", yt_url, output_path)
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=180, encoding="utf-8", errors="replace"
            )
            final_mp3 = output_path.with_suffix(".mp3")
            if final_mp3.exists() and final_mp3.stat().st_size > 0:
                return final_mp3

            for f in output_path.parent.glob(f"{output_path.stem}.*"):
                if f.is_file() and f.stat().st_size > 0:
                    return f
            log.error("yt-dlp no generó archivo para %s: %s", yt_url, proc.stderr)
        except Exception as e:
            log.error("Error al descargar audio de YouTube con yt-dlp: %s", e)
        return None

