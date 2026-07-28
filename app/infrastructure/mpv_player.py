"""
mpv_player.py — Controlador de mpv para reproducir archivos de audio locales.
Maneja procesos mpv independientes para voz, ambiente y OST.
Usa IPC socket para control en tiempo real (pause, volume, stop).
"""
import subprocess
import threading
import time
import os
import json
import tempfile
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class PlayerState:
    url:        str
    process:    subprocess.Popen | None = None
    volume:     float = 1.0
    paused:     bool  = False
    loop:       bool  = False
    ipc_path:   str   = ""
    _lock:      threading.Lock = field(default_factory=threading.Lock)


class MpvPlayer:
    """
    Controla tres instancias mpv simultáneas:
      - VOICE   : voz narrada (archivo local)
      - AMBIENT : efecto de ambiente (archivo local, loop)
      - OST     : música de fondo (archivo local, loop)
    """

    CHANNELS = ("voice", "ambient", "ost")

    def __init__(self, cfg: dict):
        self.cfg    = cfg
        self._procs: dict[str, PlayerState | None] = {ch: None for ch in self.CHANNELS}
        self._lock  = threading.Lock()
        self._mpv_ok: bool | None = None

        # Callback: se llama cuando la VOZ termina
        self.on_voice_end: callable | None = None

        # Directorio temporal para sockets IPC (Windows usa named pipes)
        self._tmp_dir = Path(tempfile.gettempdir()) / "narrator_mpv"
        self._tmp_dir.mkdir(exist_ok=True)

    # ── Verificación ──────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        if self._mpv_ok is not None:
            return self._mpv_ok
        try:
            r = subprocess.run(
                ["mpv", "--version"],
                capture_output=True, timeout=5
            )
            self._mpv_ok = r.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            self._mpv_ok = False
        return self._mpv_ok

    # ── Construcción del comando mpv ──────────────────────────────────────────

    def _build_cmd(self, url: str, volume: float, loop: bool, ipc_path: str) -> list[str]:
        vol_int  = max(0, min(100, int(volume * 100)))
        ipc_flag = f"--input-ipc-server={ipc_path}" if ipc_path else ""

        cmd = [
            "mpv",
            url,
            "--no-video",
            "--really-quiet",
            f"--volume={vol_int}",
            "--audio-buffer=5",          # buffer 5s para streams
            "--cache=yes",
            "--demuxer-max-bytes=50MiB",
        ]

        if loop:
            cmd.append("--loop=inf")

        if ipc_flag:
            cmd.append(ipc_flag)

        return cmd

    # ── Control de canales ────────────────────────────────────────────────────

    def play(self, channel: str, url: str, volume: float = 1.0,
             loop: bool = False) -> bool:
        """
        Inicia reproducción en el canal especificado.
        channel: 'voice' | 'ambient' | 'ost'
        """
        if not self.is_available():
            return False

        self.stop(channel)

        ipc_path = str(self._tmp_dir / f"{channel}.pipe")
        cmd = self._build_cmd(url, volume, loop, ipc_path)

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            state = PlayerState(
                url=url, process=proc,
                volume=volume, loop=loop,
                ipc_path=ipc_path,
            )
            with self._lock:
                self._procs[channel] = state

            # Monitor para voz (dispara callback al terminar)
            if channel == "voice":
                threading.Thread(
                    target=self._monitor_voice,
                    args=(proc,), daemon=True
                ).start()

            return True
        except Exception as e:
            return False

    def _monitor_voice(self, proc: subprocess.Popen):
        proc.wait()
        if self.on_voice_end:
            self.on_voice_end()

    def stop(self, channel: str | None = None):
        """Para uno o todos los canales."""
        targets = [channel] if channel else list(self.CHANNELS)
        with self._lock:
            for ch in targets:
                state = self._procs.get(ch)
                if state and state.process:
                    try:
                        state.process.terminate()
                        state.process.wait(timeout=2)
                    except Exception:
                        try:
                            state.process.kill()
                        except Exception:
                            pass
                self._procs[ch] = None

    def pause(self):
        """Pausa todos los canales activos via IPC."""
        for ch in self.CHANNELS:
            self._ipc_command(ch, {"command": ["set_property", "pause", True]})
        self._paused = True

    def resume(self):
        """Reanuda todos los canales activos via IPC."""
        for ch in self.CHANNELS:
            self._ipc_command(ch, {"command": ["set_property", "pause", False]})
        self._paused = False

    def is_paused(self) -> bool:
        return getattr(self, "_paused", False)

    def set_volume(self, channel: str, volume: float):
        """Ajusta volumen en tiempo real via IPC (0.0 - 1.0)."""
        vol_int = max(0, min(100, int(volume * 100)))
        self._ipc_command(channel, {"command": ["set_property", "volume", vol_int]})
        with self._lock:
            if self._procs.get(channel):
                self._procs[channel].volume = volume

    def _ipc_command(self, channel: str, payload: dict) -> bool:
        """Envía comando JSON via named pipe IPC a mpv (Windows)."""
        with self._lock:
            state = self._procs.get(channel)
        if not state or not state.ipc_path:
            return False

        pipe_path = state.ipc_path
        try:
            msg = json.dumps(payload) + "\n"
            # Windows named pipe
            if os.name == "nt":
                with open(pipe_path, "w", encoding="utf-8") as f:
                    f.write(msg)
            else:
                import socket
                with socket.socket(socket.AF_UNIX) as s:
                    s.connect(pipe_path)
                    s.sendall(msg.encode())
            return True
        except Exception:
            return False

    def is_playing(self, channel: str = "voice") -> bool:
        with self._lock:
            state = self._procs.get(channel)
            if not state or not state.process:
                return False
            return state.process.poll() is None

    def get_active_channels(self) -> list[str]:
        return [ch for ch in self.CHANNELS if self.is_playing(ch)]

    def quit(self):
        self.stop()
