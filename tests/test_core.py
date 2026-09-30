"""
tests/test_core.py — Pruebas del núcleo desacoplado.

Demuestran que el refactor hizo la lógica testeable sin terminal ni GPU:
motores mock que cumplen el Protocol, registry con inyección, selección
automática y síntesis batch.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_core.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.infrastructure.config           import AppConfig
from app.domain.enums            import Engine, Emotion, STRONG_EMOTIONS
from app.domain.guion            import Scene
from app.domain.tts_protocol     import TTSEngine, SynthesisResult
from app.infrastructure.engine_registry  import EngineRegistry
from app.infrastructure.synthesizer      import Synthesizer
from app.domain.emotion_map      import EmotionMapper


class MockEngine:
    """Motor falso que cumple el Protocol TTSEngine."""
    name = "mock"

    def __init__(self):
        self.calls = 0
        self.unloaded = False

    def is_available(self) -> bool:
        return True

    def synthesize(self, scene, output_path):
        self.calls += 1
        output_path.write_bytes(b"fake")
        return SynthesisResult.success(output_path, self.name)

    def unload(self):
        self.unloaded = True


def test_protocol_conformance():
    assert isinstance(MockEngine(), TTSEngine)


def test_enums():
    assert Engine.from_str("qwen3") is Engine.QWEN3
    assert Engine.from_str("xxx") is Engine.AUTO
    assert Engine.DIA.is_local
    assert Emotion.from_str("épico") in STRONG_EMOTIONS


def test_config_dict_and_typed_access():
    cfg = AppConfig()
    assert cfg.get("qwen3_seed") == 42
    cfg["tts_device"] = "cpu"
    assert cfg.tts_device == "cpu"
    assert cfg.engine is Engine.AUTO
    roundtrip = AppConfig.from_dict(cfg.to_dict())
    assert roundtrip.tts_device == "cpu"


def test_emotion_mapper_typed_scene():
    m = EmotionMapper()
    sad = Scene(scene_id=1, emotion="tristeza")
    assert m.get_indextts2(sad).sad == 0.9
    assert m.get_qwen3(sad, seed=7).seed == 7
    assert m.has_dialogue(Scene(scene_id=2, paragraphs=['—Hola.']))


def test_registry_injection_and_swap():
    cfg = AppConfig()
    reg = EngineRegistry(cfg)
    m1, m2 = MockEngine(), MockEngine()
    reg._factories[Engine.QWEN3] = lambda: m1
    reg._factories[Engine.DIA]   = lambda: m2
    reg.activate(Engine.QWEN3)
    reg.activate(Engine.DIA)
    assert m1.unloaded and not m2.unloaded


def test_reference_text_longer_than_its_audio_is_reported():
    """
    Qwen3 clona en modo ICL: continúa el audio leyendo su transcripción. Con un
    texto más largo que el audio, el modelo completa lo que falta y esas
    palabras salen al principio de cada escena — y descubrirlo cuesta una sesión
    entera de GPU.
    """
    from pydub import AudioSegment

    from app.infrastructure.local_tts import check_voice_reference

    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "ref.wav"
        AudioSegment.silent(duration=8_000).export(ref, format="wav")

        # ~14 caracteres por segundo: el par está alineado.
        assert check_voice_reference(str(ref), "x" * 112) == []

        # El caso real: 3 s de audio con la transcripción de 7 s.
        corto = Path(tmp) / "corto.wav"
        AudioSegment.silent(duration=3_000).export(corto, format="wav")
        avisos = check_voice_reference(str(corto), "x" * 105)
        assert len(avisos) == 2                      # dura poco, y dice de más
        assert "al principio de cada escena" in avisos[1]

        assert "No existe" in check_voice_reference(str(Path(tmp) / "no.wav"), "x")[0]
        assert check_voice_reference("", "x" * 999) == []


def test_voice_export_is_all_or_nothing():
    """
    Cortar con Ctrl-C es parte del flujo (las voces hechas se reutilizan), así
    que un export a medias no puede dejar un `.mp3` truncado: la corrida
    siguiente lo daría por bueno y esa escena quedaría cortada en el capítulo.
    """
    from pydub import AudioSegment

    from app.infrastructure.local_tts import _export_voice

    class ExportInterrumpido:
        def export(self, path, format):          # noqa: A002 - firma de pydub
            Path(path).write_bytes(b"mp3 a medias")
            raise KeyboardInterrupt

    with tempfile.TemporaryDirectory() as tmp:
        destino = Path(tmp) / "scene_001.mp3"

        try:
            _export_voice(ExportInterrumpido(), destino)
            assert False, "debería haber propagado la interrupción"
        except KeyboardInterrupt:
            pass
        assert not destino.exists()

        _export_voice(AudioSegment.silent(duration=200), destino)
        assert len(AudioSegment.from_file(destino)) > 0


def test_availability_check_does_not_import_torch():
    """
    El chequeo de arranque mira el disco, no carga el stack de deep learning.

    Cuando `_BaseEngine.__init__` resolvía el dispositivo, construir el registro
    disparaba un `import torch` por motor: en Windows son varios segundos
    cargando DLL de CUDA con la consola en blanco, antes de imprimir nada. Si
    ahí se hace Ctrl-C, el traceback sale apuntando a `LoadLibraryExW`.
    """
    ya_estaba = "torch" in sys.modules

    EngineRegistry(AppConfig()).availability()   # motores reales, no mocks

    assert ya_estaba or "torch" not in sys.modules


def test_registry_auto_resolution():
    cfg = AppConfig()
    cfg.tts_engine = Engine.AUTO.value
    reg = EngineRegistry(cfg)
    for e in (Engine.INDEXTTS2, Engine.QWEN3, Engine.DIA):
        reg._factories[e] = lambda: MockEngine()
    # Diálogo (sin emoción fuerte) → IndexTTS2, validado en español
    assert reg.resolve(Scene(scene_id=1, paragraphs=["—Hola."])) is Engine.INDEXTTS2
    assert reg.resolve(Scene(scene_id=2, emotion="épico")) is Engine.INDEXTTS2
    assert reg.resolve(Scene(scene_id=3, emotion="calma")) is Engine.QWEN3


def test_dia_never_auto_selected():
    """DIA no tiene soporte nativo de español: nunca se elige en modo auto,
    ni siquiera con diálogo corto (antes el umbral dia_max_chars lo permitía)."""
    cfg = AppConfig()
    cfg.tts_engine = Engine.AUTO.value
    reg = EngineRegistry(cfg)
    for e in (Engine.INDEXTTS2, Engine.QWEN3, Engine.DIA):
        reg._factories[e] = lambda: MockEngine()

    short_dialogue = "—Corre —gritó."
    assert reg.resolve(Scene(scene_id=1, paragraphs=[short_dialogue])) is Engine.INDEXTTS2

    long_dialogue = "—" + ("Palabras de diálogo muy largas. " * 40)
    assert reg.resolve(Scene(scene_id=2, paragraphs=[long_dialogue])) is Engine.INDEXTTS2


def test_dia_manual_override_still_works():
    """DIA sigue disponible por selección manual (tts_engine='dia');
    solo se excluyó de la resolución automática."""
    cfg = AppConfig()
    cfg.tts_engine = Engine.DIA.value
    reg = EngineRegistry(cfg)
    reg._factories[Engine.DIA] = lambda: MockEngine()
    assert reg.resolve(Scene(scene_id=1)) is Engine.DIA


def test_synthesizer_batch():
    cfg = AppConfig()
    cfg.tts_engine = Engine.QWEN3.value
    reg = EngineRegistry(cfg)
    reg._factories[Engine.QWEN3] = lambda: MockEngine()

    with tempfile.TemporaryDirectory() as voice_dir:
        synth = Synthesizer(cfg, reg, Path(voice_dir))
        scenes = [Scene(scene_id=900 + i, emotion="calma") for i in range(3)]
        results = synth.synthesize_batch(scenes, force=True)
        assert all(r.ok for r in results)
        assert all(synth.voice_path(s).exists() for s in scenes)


def test_synthesizer_needs_a_voice_dir():
    """Sin sesión no hay dónde escribir: falla explícito en vez de adivinar."""
    synth = Synthesizer(AppConfig(), EngineRegistry(AppConfig()))
    try:
        synth.voice_path(Scene(scene_id=1))
        assert False, "debería haber lanzado ValueError"
    except ValueError as exc:
        assert "voice_dir" in str(exc)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        print(f"  OK {t.__name__}")
        passed += 1
    print(f"\n{passed}/{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
