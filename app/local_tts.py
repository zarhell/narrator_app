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
from .emotion_map  import EmotionMapper, IndexTTS2Params, Qwen3Params, DIAParams
from .enums        import Engine
from .logging_util import log, notify
from .scene_loader import Scene
from .tts_protocol import SynthesisResult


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
    """Control de emoción por sliders. Repo: index-labs/IndexTTS2."""
    name = Engine.INDEXTTS2.value

    def is_available(self) -> bool:
        repo = Path(self.cfg.indextts2_repo)
        return any((repo / p).exists() for p in ("indextts", "index_tts", "model.py"))

    def _load(self) -> None:
        if self._loaded:
            return
        notify("info", "Cargando IndexTTS2...")
        repo = Path(self.cfg.indextts2_repo)
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        for class_name in ("IndexTTS", "IndexTTS2", "TTSModel"):
            try:
                mod = __import__("indextts.infer", fromlist=[class_name])
                self._model = getattr(mod, class_name)(device=self.device)
                self._loaded = True
                return
            except (ImportError, AttributeError):
                continue
        raise RuntimeError("No se encontró la clase principal de IndexTTS2")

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
            self._infer(text, params, ref_audio, tmp)
            _to_mp3(tmp, output_path)
            tmp.unlink(missing_ok=True)
            return SynthesisResult.success(output_path, self.name)
        except Exception as exc:
            log.exception("IndexTTS2 falló en escena %s", scene.scene_id)
            return SynthesisResult.failure(str(exc), self.name)

    def _infer(self, text, params: IndexTTS2Params, ref_audio: str, out: Path):
        try:
            self._model.synthesize(
                text=text, ref_audio=ref_audio, output=str(out),
                emotion_happy=params.happy, emotion_sad=params.sad,
                emotion_angry=params.angry, emotion_fearful=params.fearful,
                emotion_disgust=params.disgust,
                speed=params.speed, pitch=params.pitch,
            )
        except TypeError:
            self._model.infer(text=text, prompt_audio=ref_audio, output_path=str(out))


# ── Qwen3 TTS ─────────────────────────────────────────────────────────────────

class Qwen3Engine(_BaseEngine):
    """Clonación estable, narración larga. HF: Qwen/Qwen3-TTS-1.7B."""
    name = Engine.QWEN3.value
    HF_MODEL_ID = "Qwen/Qwen3-TTS-1.7B"

    def __init__(self, cfg: AppConfig, mapper: EmotionMapper):
        super().__init__(cfg, mapper)
        self._processor = None

    def is_available(self) -> bool:
        repo = Path(self.cfg.qwen3_repo)
        if repo.exists() and any(repo.iterdir()):
            return True
        try:
            import transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def _load(self) -> None:
        if self._loaded:
            return
        notify("info", "Cargando Qwen3 TTS (puede tardar la primera vez)...")
        from transformers import AutoProcessor, AutoModel
        import torch

        repo = Path(self.cfg.qwen3_repo)
        model_id = str(repo) if (repo / "config.json").exists() else self.HF_MODEL_ID
        dtype = torch.float16 if "cuda" in self.device else torch.float32

        self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=dtype
        ).to(self.device)
        self._model.eval()
        self._loaded = True

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult:
        try:
            self._load()
            import torch, torchaudio

            params = self.mapper.get_qwen3(scene, self.cfg.qwen3_seed)
            torch.manual_seed(params.seed)

            prompt = (f"<|voice_prompt|>{params.voice_prompt}<|/voice_prompt|>"
                      if params.voice_prompt else "")
            chunks = self._chunk(prompt + _build_text(scene), 450)

            audio_parts = []
            for chunk in chunks:
                inputs = self._processor(
                    text=chunk,
                    ref_audio=self.cfg.qwen3_ref_audio or None,
                    ref_text=self.cfg.qwen3_ref_text or None,
                    return_tensors="pt",
                ).to(self.device)
                with torch.no_grad():
                    audio_parts.append(self._model.generate(**inputs).cpu().squeeze())

            silence  = torch.zeros(int(0.3 * 24000))
            combined = torch.cat(
                [a for pair in zip(audio_parts, [silence] * len(audio_parts))
                 for a in pair][:-1]
            )
            tmp = Path(tempfile.mktemp(suffix=".wav"))
            torchaudio.save(str(tmp), combined.unsqueeze(0), 24000)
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

    def unload(self) -> None:
        self._processor = None
        super().unload()


# ── DIA ───────────────────────────────────────────────────────────────────────

class DIAEngine(_BaseEngine):
    """Diálogos y no verbales. Repo: nari-labs/dia."""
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
