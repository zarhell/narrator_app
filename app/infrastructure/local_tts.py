"""
local_tts.py — Motores TTS locales que implementan el Protocol TTSEngine.

Añadir un motor nuevo = crear una clase acá + registrarla en el
EngineRegistry. No se toca el Synthesizer (OCP).
"""
import gc
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .config       import AppConfig, pause_settings
from ..domain.emotion_map  import EmotionMapper
from ..domain.enums        import Engine
from ..domain.fx_cues      import build_narration, forced_pauses
from ..domain.prosody      import Segment, split_for_prosody
from .logging_util import event, is_out_of_memory, log, notify
from .voice_assembly import BreathSettings, assemble, load_breath
from ..domain.guion import Scene
from ..domain.tts_protocol import SynthesisResult

_OOM_HINT = ("VRAM insuficiente para cargar {engine}. Cerrá otras apps que usen la GPU, "
             "usá un motor más liviano, o poné tts_device=cpu en Configuración.")


# ── Utilidades comunes ────────────────────────────────────────────────────────

def _to_mp3(wav_path: Path, mp3_path: Path) -> Path:
    """Convierte WAV a MP3 con ffmpeg. Lanza CalledProcessError si falla."""
    tmp = mp3_path.with_suffix(".mp3.tmp")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path),
         "-codec:a", "libmp3lame", "-qscale:a", "2", str(tmp)],
        check=True, capture_output=True,
    )
    os.replace(tmp, mp3_path)
    return mp3_path


def _export_voice(audio, output_path: Path) -> None:
    """Entera o nada: el pipeline reutiliza el `.mp3` que ya existe, así que un
    Ctrl-C mientras se escribía dejaría una escena truncada para siempre."""
    tmp = output_path.with_suffix(".mp3.tmp")
    audio.export(tmp, format="mp3")
    os.replace(tmp, output_path)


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
    """Sin los tags [FX:codigo]: si no, el narrador los leería en voz alta."""
    return build_narration(scene.raw_text).text


def _segments(scene: Scene, cfg: AppConfig, max_chars: int) -> tuple[Segment, ...]:
    """Los trozos con su pausa, incluyendo el hueco que pide
    `[FX:codigo solo=N]` para que el efecto suene sin voz encima."""
    narration = build_narration(scene.raw_text)
    return split_for_prosody(
        narration.text,
        pause_settings(cfg, max_chars),
        forced_pauses(narration),
    )


def _breath(cfg: AppConfig) -> BreathSettings:
    return load_breath(cfg.breath_sample, cfg.breath_gain_db, cfg.breath_min_pause_ms)


# ── Chequeo del par (audio de referencia, su transcripción) ───────────────────

# Medida sobre las escenas de este proyecto, la narración va a unos 14
# caracteres por segundo. Fuera de esta franja el par no puede estar alineado.
_REF_MIN_CHARS_PER_SEC = 8.0
_REF_MAX_CHARS_PER_SEC = 22.0
_REF_MIN_SECONDS = 6.0


def check_voice_reference(audio_path: str, ref_text: str) -> list[str]:
    """Avisos sobre la voz de referencia, antes de sintetizar nada.

    Qwen3 clona en modo ICL: *continúa* el audio a partir de su transcripción.
    Si el texto dice más de lo que el audio pronuncia, el modelo completa lo que
    falta al principio de cada escena, con la voz perfecta y sin fallar nada.
    Descubrirlo cuesta una sesión entera de GPU.
    """
    if not audio_path:
        return []

    path = Path(audio_path)
    if not path.exists():
        return [f"No existe el audio de referencia: {path}"]

    from pydub import AudioSegment
    try:
        seconds = len(AudioSegment.from_file(path)) / 1000
    except Exception as exc:
        return [f"No se pudo leer {path.name}: {type(exc).__name__}"]

    avisos: list[str] = []
    if seconds < _REF_MIN_SECONDS:
        avisos.append(
            f"{path.name} dura {seconds:.1f} s. Para clonar hacen falta 6–15 s: "
            f"con menos, la voz sale menos parecida.")

    chars = len(ref_text.strip())
    if not chars:
        return avisos

    ritmo = chars / seconds
    if ritmo > _REF_MAX_CHARS_PER_SEC:
        avisos.append(
            f"La transcripción tiene {chars} caracteres para {seconds:.1f} s de audio "
            f"({ritmo:.0f} car/s, la narración va a ~14).\n"
            f"El texto dice más de lo que se escucha, y el modelo va a leer lo que "
            f"sobra al principio de cada escena.\n"
            f"[dim]Dejá en qwen3_ref_text exactamente las palabras del .wav.[/dim]")
    elif ritmo < _REF_MIN_CHARS_PER_SEC:
        avisos.append(
            f"La transcripción tiene {chars} caracteres para {seconds:.1f} s de audio "
            f"({ritmo:.0f} car/s, la narración va a ~14): parece incompleta.\n"
            f"[dim]Tiene que ser la transcripción exacta del .wav.[/dim]")

    return avisos


def _wav_to_audio_segment(wav, sample_rate: int):
    """Vía archivo temporal en vez de armar el PCM a mano: torchaudio ya sabe
    escribir el header correcto y pydub ya sabe leerlo."""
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
    """La VRAM agotada sale como evento observable y mensaje accionable, no como
    el error crudo de CUDA (RNF-08)."""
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
        self._device: str | None = None
        self._model  = None
        self._loaded = False

    @property
    def device(self) -> str:
        """Resuelto la primera vez que se usa. En `__init__` costaba un
        `import torch` por motor apenas se construía el registro, y en Windows
        eso carga las DLL de CUDA: varios segundos con la consola congelada
        antes de imprimir nada, solo para mirar si existe un archivo."""
        if self._device is None:
            self._device = resolve_device(self.cfg.tts_device, self.cfg.tts_gpu_id)
        return self._device

    def unload(self) -> None:
        if self._loaded:
            self._model  = None
            self._loaded = False
            _free_vram()
            log.info("%s descargado de memoria", self.name)


# ── IndexTTS2 ─────────────────────────────────────────────────────────────────

class IndexTTS2Engine(_BaseEngine):
    """Emoción por vector de 8 floats. https://github.com/index-tts/index-tts"""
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
            segments = _segments(scene, self.cfg, self.MAX_CHARS)

            parts = [(self._render(segment, ref_audio, params, emo_alpha),
                      segment.pause_after_ms)
                     for segment in segments]
            _export_voice(assemble(parts, _breath(self.cfg)), output_path)
            return SynthesisResult.success(output_path, self.name)
        except Exception as exc:
            return _failure(exc, self.name, scene)

    def _render(self, segment: Segment, ref_audio: str, params, emo_alpha: float):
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
    """Clonación estable para narración larga."""
    name = Engine.QWEN3.value
    HF_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    def is_available(self) -> bool:
        """Hay modelo local, o el paquete instalado (se baja de HuggingFace).

        Con `find_spec` y no `import`: importar qwen_tts arrastra torch, y el
        chequeo de arranque llama a esto para los tres motores."""
        repo = Path(self.cfg.qwen3_repo)
        if repo.exists() and any(repo.iterdir()):
            return True
        return importlib.util.find_spec("qwen_tts") is not None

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

            # El modelo Base no acepta instrucciones de texto: params.voice_prompt
            # no aplica, la emoción viene dada por el ref_audio.
            segments = _segments(scene, self.cfg, self.MAX_CHARS)

            parts = [(self._render(segment), segment.pause_after_ms)
                     for segment in segments]
            _export_voice(assemble(parts, _breath(self.cfg)), output_path)
            return SynthesisResult.success(output_path, self.name)
        except Exception as exc:
            return _failure(exc, self.name, scene)

    def _render(self, segment: Segment):
        wav, sample_rate = self._model.generate_voice_clone(
            text=segment.text,
            language="Spanish",
            ref_audio=self.cfg.qwen3_ref_audio or None,
            ref_text=self.cfg.qwen3_ref_text or None,
        )
        return _wav_to_audio_segment(wav, sample_rate)


# ── DIA ───────────────────────────────────────────────────────────────────────

class DIAEngine(_BaseEngine):
    """Diálogos y no verbales (nari-labs/dia).

    Solo soporta inglés de forma nativa, así que está excluido de la selección
    automática: se usa únicamente con tts_engine=dia.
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
