"""
local_tts.py — Motores TTS locales que implementan el Protocol TTSEngine.

Cada motor:
  - Recibe la config y el EmotionMapper por inyección (DIP).
  - Cumple el contrato TTSEngine (synthesize/is_available/unload) (ISP).
  - Devuelve SynthesisResult en vez de bool desnudo (clean code).
  - Registra errores con el logger en vez de silenciarlos (clean code).

Añadir un motor nuevo = crear una clase aquí + registrarla en el
EngineRegistry. No se toca el Synthesizer (OCP).
"""
import gc
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from .config       import AppConfig
from ..domain.emotion_map  import EmotionMapper
from ..domain.enums        import Engine
from .logging_util import log, notify
from ..domain.scene_loader import Scene
from ..domain.tts_protocol import SynthesisResult


# ── Utilidades comunes ────────────────────────────────────────────────────────

def _to_mp3(wav_path: Path, mp3_path: Path) -> Path:
    """Convierte WAV a MP3 con ffmpeg. Lanza CalledProcessError si falla."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path),
         "-codec:a", "libmp3lame", "-qscale:a", "2", str(mp3_path)],
        check=True, capture_output=True,
    )
    return mp3_path


def resolve_device(device: str, gpu_id: int) -> str:
    """Valida CUDA; hace fallback a CPU registrando el motivo (sin print)."""
    if device == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                return f"cuda:{gpu_id}"
            notify("warning", "CUDA no disponible — usando CPU (más lento)")
        except ImportError:
            notify("warning", "torch no instalado — usando CPU")
    return "cpu"


def _free_vram() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    gc.collect()


def _build_text(scene: Scene) -> str:
    """Combina intro ambiental + texto principal."""
    parts = [p for p in (scene.ambient_intro_description, scene.original_text) if p]
    return "\n\n".join(parts)


# ── Base común (reduce duplicación entre motores) ─────────────────────────────

class _BaseEngine:
    name: str = "base"

    def __init__(self, cfg: AppConfig, mapper: EmotionMapper):
        self.cfg     = cfg
        self.mapper  = mapper
        self.device  = resolve_device(cfg.tts_device, cfg.tts_gpu_id)
        self._model  = None
        self._loaded = False

    def unload(self) -> None:
        if self._loaded:
            self._model  = None
            self._loaded = False
            _free_vram()
            log.info("%s descargado de memoria", self.name)


# ── IndexTTS2 ─────────────────────────────────────────────────────────────────

class IndexTTS2Engine(_BaseEngine):
    """Emoción por vector de 8 floats. Repo: https://github.com/index-tts/index-tts."""
    name = Engine.INDEXTTS2.value

    def _checkpoints_dir(self) -> Path:
        return Path(self.cfg.indextts2_repo) / "checkpoints"

    def is_available(self) -> bool:
        return (self._checkpoints_dir() / "config.yaml").exists()

    def _load(self) -> None:
        if self._loaded:
            return
        notify("info", "Cargando IndexTTS2...")
        repo = Path(self.cfg.indextts2_repo)
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        from indextts.infer_v2 import IndexTTS2
        checkpoints  = self._checkpoints_dir()
        self._model  = IndexTTS2(
            cfg_path=str(checkpoints / "config.yaml"),
            model_dir=str(checkpoints),
            use_fp16="cuda" in self.device,
        )
        self._loaded = True

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult:
        ref_audio = self.cfg.qwen3_ref_audio  # comparte referencia de voz
        if not ref_audio:
            return SynthesisResult.failure(
                "IndexTTS2 requiere audio de referencia (Ajustes)", self.name)
        try:
            self._load()
            params = self.mapper.get_indextts2(scene, scene.emotion_intensity)
            text   = _build_text(scene)
            tmp    = Path(tempfile.mktemp(suffix=".wav"))
            self._model.infer(
                spk_audio_prompt=ref_audio,
                text=text,
                output_path=str(tmp),
                emo_vector=params.to_emo_vector(),
                emo_alpha=min(1.0, max(0.0, scene.emotion_intensity)),
            )
            _to_mp3(tmp, output_path)
            tmp.unlink(missing_ok=True)
            return SynthesisResult.success(output_path, self.name)
        except Exception as exc:
            log.exception("IndexTTS2 falló en escena %s", scene.scene_id)
            return SynthesisResult.failure(str(exc), self.name)


# ── Qwen3 TTS ─────────────────────────────────────────────────────────────────

class Qwen3Engine(_BaseEngine):
    """Clonación estable, narración larga. HF: Qwen/Qwen3-TTS-12Hz-1.7B-Base."""
    name = Engine.QWEN3.value
    HF_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    def is_available(self) -> bool:
        repo = Path(self.cfg.qwen3_repo)
        if repo.exists() and any(repo.iterdir()):
            return True
        try:
            import qwen_tts  # noqa: F401
            return True
        except ImportError:
            return False

    def _load(self) -> None:
        if self._loaded:
            return
        notify("info", "Cargando Qwen3-TTS (puede tardar la primera vez)...")
        import torch
        from qwen_tts import Qwen3TTSModel

        repo = Path(self.cfg.qwen3_repo)
        model_id = str(repo) if (repo / "config.json").exists() else self.HF_MODEL_ID
        dtype = torch.bfloat16 if "cuda" in self.device else torch.float32

        self._model = Qwen3TTSModel.from_pretrained(
            model_id, device_map=self.device, dtype=dtype,
        )
        self._loaded = True

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult:
        try:
            self._load()
            import torch, torchaudio

            params = self.mapper.get_qwen3(scene, self.cfg.qwen3_seed)
            torch.manual_seed(params.seed)

            # generate_voice_clone (modelo Base) no acepta instrucciones de
            # texto como el modelo CustomVoice, así que params.voice_prompt
            # no aplica aquí: la emoción ya viene dada por el ref_audio.
            chunks = self._chunk(_build_text(scene), 450)

            audio_parts: list = []
            sr = 24000
            for chunk in chunks:
                wav, sr = self._model.generate_voice_clone(
                    text=chunk,
                    language="Spanish",
                    ref_audio=self.cfg.qwen3_ref_audio or None,
                    ref_text=self.cfg.qwen3_ref_text or None,
                )
                audio_parts.append(torch.as_tensor(wav).squeeze())

            silence  = torch.zeros(int(0.3 * sr))
            combined = torch.cat(
                [a for pair in zip(audio_parts, [silence] * len(audio_parts))
                 for a in pair][:-1]
            )
            tmp = Path(tempfile.mktemp(suffix=".wav"))
            torchaudio.save(str(tmp), combined.unsqueeze(0), sr)
            _to_mp3(tmp, output_path)
            tmp.unlink(missing_ok=True)
            return SynthesisResult.success(output_path, self.name)
        except Exception as exc:
            log.exception("Qwen3 falló en escena %s", scene.scene_id)
            return SynthesisResult.failure(str(exc), self.name)

    @staticmethod
    def _chunk(text: str, max_chars: int) -> list[str]:
        if len(text) <= max_chars:
            return [text]
        chunks, current = [], ""
        for sentence in text.replace(".\n", ". ").split(". "):
            sentence = sentence.strip() + ". "
            if len(current) + len(sentence) <= max_chars:
                current += sentence
            else:
                if current:
                    chunks.append(current.strip())
                current = sentence
        if current:
            chunks.append(current.strip())
        return chunks


# ── DIA ───────────────────────────────────────────────────────────────────────

class DIAEngine(_BaseEngine):
    """
    Diálogos y no verbales. Repo: nari-labs/dia.

    ⚠ Dia solo tiene soporte nativo de inglés (el workaround de audio de
    referencia + transcripción romanizada no es fiable para narración larga
    en español). Por eso está excluido de EngineRegistry.resolve() en modo
    auto — solo se usa si el usuario fuerza tts_engine=dia manualmente.
    """
    name = Engine.DIA.value

    def is_available(self) -> bool:
        repo = Path(self.cfg.dia_repo)
        return any((repo / p).exists() for p in ("dia", "setup.py", "pyproject.toml"))

    def _load(self) -> None:
        if self._loaded:
            return
        notify("info", "Cargando DIA (~10GB VRAM)...")
        repo = Path(self.cfg.dia_repo)
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from dia.model import Dia
        self._model = Dia.from_pretrained("nari-labs/Dia-1.6B")
        self._model.to(self.device)
        self._loaded = True

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult:
        notify("warning", "DIA no tiene soporte nativo de español — considera IndexTTS2 o Qwen3-TTS")
        try:
            self._load()
            params = self.mapper.get_dia(scene)
            text   = self.mapper.inject_dia_tags(_build_text(scene), scene)
            if "[S1]" not in text and "[S2]" not in text:
                text = "[S1] " + text

            tmp = Path(tempfile.mktemp(suffix=".wav"))
            output = self._model.generate(
                text, max_tokens=3072,
                cfg_scale=params.cfg_scale, temperature=params.temperature,
            )
            self._model.save_audio(str(tmp), output)
            _to_mp3(tmp, output_path)
            tmp.unlink(missing_ok=True)
            return SynthesisResult.success(output_path, self.name)
        except Exception as exc:
            log.exception("DIA falló en escena %s", scene.scene_id)
            return SynthesisResult.failure(str(exc), self.name)
