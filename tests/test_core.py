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
from app.domain.scene_loader     import Scene
from app.domain.tts_protocol     import TTSEngine, SynthesisResult
from app.infrastructure.engine_registry  import EngineRegistry
from app.infrastructure.scene_map_repository import SceneMapRepository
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
    assert m.has_dialogue(Scene(scene_id=2, original_text='—Hola.'))


def test_registry_injection_and_swap():
    cfg = AppConfig()
    reg = EngineRegistry(cfg)
    m1, m2 = MockEngine(), MockEngine()
    reg._factories[Engine.QWEN3] = lambda: m1
    reg._factories[Engine.DIA]   = lambda: m2
    reg.activate(Engine.QWEN3)
    reg.activate(Engine.DIA)
    assert m1.unloaded and not m2.unloaded


def test_registry_auto_resolution():
    cfg = AppConfig()
    cfg.tts_engine = Engine.AUTO.value
    reg = EngineRegistry(cfg)
    for e in (Engine.INDEXTTS2, Engine.QWEN3, Engine.DIA):
        reg._factories[e] = lambda: MockEngine()
    # Diálogo (sin emoción fuerte) → IndexTTS2, validado en español
    assert reg.resolve(Scene(scene_id=1, original_text="—Hola.")) is Engine.INDEXTTS2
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
    assert reg.resolve(Scene(scene_id=1, original_text=short_dialogue)) is Engine.INDEXTTS2

    long_dialogue = "—" + ("Palabras de diálogo muy largas. " * 40)
    assert reg.resolve(Scene(scene_id=2, original_text=long_dialogue)) is Engine.INDEXTTS2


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


def test_first_chapter_takes_its_own_heading():
    """Si la primera escena ya es 'CAPÍTULO I', el capítulo no debe quedarse
    con el placeholder 'Prólogo / Inicio'."""
    scene_map = Path(tempfile.mktemp(suffix=".json"))
    try:
        repo = SceneMapRepository(scene_map)
        repo.save([
            Scene(scene_id=1, title="CAPÍTULO I — La partida"),
            Scene(scene_id=2, title="CAPÍTULO II — El regreso"),
        ])
        titles = [c.title for c in repo.chapters]
        assert titles == ["CAPÍTULO I — La partida", "CAPÍTULO II — El regreso"]
    finally:
        scene_map.unlink(missing_ok=True)


def test_chapter_placeholder_survives_without_headings():
    """Sin encabezados reconocibles se mantiene el nombre genérico."""
    scene_map = Path(tempfile.mktemp(suffix=".json"))
    try:
        repo = SceneMapRepository(scene_map)
        repo.save([Scene(scene_id=1, title="Una escena cualquiera")])
        assert repo.chapters[0].title == "Prólogo / Inicio"
    finally:
        scene_map.unlink(missing_ok=True)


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
        print(f"  ✓ {t.__name__}")
        passed += 1
    print(f"\n{passed}/{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
