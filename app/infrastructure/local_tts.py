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

from .config       import AppConfig
from ..domain.emotion_map  import EmotionMapper
from ..domain.enums        import Engine
from ..domain.fx_cues      import build_narration
from ..domain.prosody      import PauseSettings, Segment, split_for_prosody
from .logging_util import event, is_out_of_memory, log, notify
from .voice_assembly import BreathSettings, assemble, load_breath
from ..domain.scene_loader import Scene
from ..domain.tts_protocol import SynthesisResult

_OOM_HINT = ("VRAM insuficiente para cargar {engine}. Cerrá otras apps que usen la GPU, "
             "usá un motor más liviano, o poné tts_device=cpu en Configuración.")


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
    """
    Texto a sintetizar: intro ambiental + texto principal, sin los tags
    [FX:codigo] — si no se quitaran, el narrador los leería en voz alta.
    """
    return build_narration(scene.ambient_intro_description, scene.original_text).text


def _pause_settings(cfg: AppConfig, max_chars: int) -> PauseSettings:
    return PauseSettings(
        paragraph_ms=cfg.pause_paragraph_ms,
        ellipsis_ms=cfg.pause_ellipsis_ms,
        chunk_ms=cfg.pause_chunk_ms,
        sentence_ms=cfg.pause_sentence_ms,
        comma_ms=cfg.pause_comma_ms,
        max_chars=max_chars,
    )


def _breath(cfg: AppConfig) -> BreathSettings:
    return load_breath(cfg.breath_sample, cfg.breath_gain_db, cfg.breath_min_pause_ms)


def _wav_to_audio_segment(wav, sample_rate: int):
    """
    Pasa la salida del motor (tensor/array de floats) a un AudioSegment.

    Vía archivo temporal en vez de armar el PCM a mano: torchaudio ya sabe
    escribir el WAV con el header correcto, y pydub ya sabe leerlo.
    """
    import torch, torchaudio
    from pydub import AudioSegment

    tensor = torch.as_tensor(wav).squeeze().detach().cpu()
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)

    tmp = Path(tempfile.mktemp(suffix=".wav"))
    try:
        torchaudio.save(str(tmp), tensor, sample_rate)
        return AudioSegment.from_file(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _failure(exc: Exception, engine_name: str, scene: Scene) -> SynthesisResult:
    """
    Traduce una excepción de síntesis a SynthesisResult, distinguiendo el
    caso de VRAM agotada (RNF-08): se emite como evento observable con
    contexto y con un mensaje accionable, no como el error crudo de CUDA.
    """
    if is_out_of_memory(exc):
        event("tts.oom", level="error", engine=engine_name, scene_id=scene.scene_id)
        return SynthesisResult.failure(_OOM_HINT.format(engine=engine_name), engine_name)

    event("tts.failure", level="error", engine=engine_name, scene_id=scene.scene_id,
          error=type(exc).__name__)
    log.exception("%s falló en escena %s", engine_name, scene.scene_id)
    return SynthesisResult.failure(str(exc), engine_name)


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

    MAX_CHARS = 600

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult:
        ref_audio = self.cfg.qwen3_ref_audio  # comparte referencia de voz
        if not ref_audio:
            return SynthesisResult.failure(
                "IndexTTS2 requiere audio de referencia (Ajustes)", self.name)
        try:
            self._load()
            params = self.mapper.get_indextts2(scene, scene.emotion_intensity)
            emo_alpha = min(1.0, max(0.0, scene.emotion_intensity))
            segments = split_for_prosody(
                _build_text(scene), _pause_settings(self.cfg, self.MAX_CHARS))

            parts = [(self._render(segment, ref_audio, params, emo_alpha),
                      segment.pause_after_ms)
                     for segment in segments]
            assemble(parts, _breath(self.cfg)).export(output_path, format="mp3")
            return SynthesisResult.success(output_path, self.name)
        except Exception as exc:
            return _failure(exc, self.name, scene)

    def _render(self, segment: Segment, ref_audio: str, params, emo_alpha: float):
        """Sintetiza un segmento a un wav temporal y lo devuelve como AudioSegment."""
        from pydub import AudioSegment as PydubSegment

        tmp = Path(tempfile.mktemp(suffix=".wav"))
        try:
            self._model.infer(
                spk_audio_prompt=ref_audio,
                text=segment.text,
                output_path=str(tmp),
                emo_vector=params.to_emo_vector(),
                emo_alpha=emo_alpha,
            )
            return PydubSegment.from_file(tmp)
        finally:
            tmp.unlink(missing_ok=True)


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

    MAX_CHARS = 450   # la API no documenta límite; se mantiene por seguridad

    def synthesize(self, scene: Scene, output_path: Path) -> SynthesisResult:
        try:
            self._load()
            import torch

            params = self.mapper.get_qwen3(scene, self.cfg.qwen3_seed)
            torch.manual_seed(params.seed)

            # generate_voice_clone (modelo Base) no acepta instrucciones de
            # texto como el modelo CustomVoice, así que params.voice_prompt
            # no aplica aquí: la emoción ya viene dada por el ref_audio.
            segments = split_for_prosody(
                _build_text(scene), _pause_settings(self.cfg, self.MAX_CHARS))

            parts = [(self._render(segment), segment.pause_after_ms)
                     for segment in segments]
            assemble(parts, _breath(self.cfg)).export(output_path, format="mp3")
            return SynthesisResult.success(output_path, self.name)
        except Exception as exc:
            return _failure(exc, self.name, scene)

    def _render(self, segment: Segment):
        """Sintetiza un segmento y lo devuelve como AudioSegment de pydub."""
        wav, sample_rate = self._model.generate_voice_clone(
            text=segment.text,
            language="Spanish",
            ref_audio=self.cfg.qwen3_ref_audio or None,
            ref_text=self.cfg.qwen3_ref_text or None,
        )
        return _wav_to_audio_segment(wav, sample_rate)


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
            return _failure(exc, self.name, scene)
