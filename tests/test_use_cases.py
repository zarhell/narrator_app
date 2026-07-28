"""
tests/test_use_cases.py — Valida los casos de uso de context/casos-de-uso.md.

Igual que test_core.py: sin terminal, GPU ni red real. Ollama se reemplaza
por un FakeOllamaClient inyectado (DIP); los motores TTS por MockEngine.
ffmpeg sí se usa de verdad vía pydub (ya es un requisito de la app, RNF-03).

Ejecutar:  python -m pytest tests/  (o)  python tests/test_use_cases.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydub import AudioSegment

from app.infrastructure.chapter_exporter     import ChapterExporter, ChapterExportError
from app.infrastructure.config                import AMBIENT_DIR, AppConfig, FX_DIR, VOICE_DIR
from app.infrastructure.engine_registry       import EngineRegistry
from app.domain.enums                 import Engine
from app.application.narrator_service      import NarratorService
from app.infrastructure.ollama_scene_analyzer import OllamaSceneAnalyzer
from app.infrastructure.playback_controller   import PlaybackController
from app.domain.ports                 import ChapterNotFoundError, SceneAnalysisError
from app.domain.scene_loader          import Chapter, Scene
from app.infrastructure.scene_map_repository  import SceneMapRepository
from app.infrastructure.synthesizer           import Synthesizer
from app.domain.tts_protocol          import SynthesisResult
from app.application.use_cases.analyze_transcript  import AnalyzeTranscriptUseCase
from app.application.use_cases.assign_scene_audio  import AssignSceneAudioUseCase
from app.application.use_cases.export_chapter      import ExportChapterUseCase
from app.application.use_cases.play_chapter        import PlayChapterUseCase
from app.application.use_cases.synthesize_chapter  import SynthesizeChapterUseCase


class MockEngine:
    """Motor TTS falso que cumple el Protocol TTSEngine.

    Escribe un mp3 silencioso real (no bytes falsos) para que ChapterExporter
    pueda decodificarlo con ffmpeg de verdad en los tests de export (UC-E2E-05).
    """
    name = "mock"

    def is_available(self) -> bool:
        return True

    def synthesize(self, scene, output_path):
        AudioSegment.silent(duration=200).export(output_path, format="mp3")
        return SynthesisResult.success(output_path, self.name)

    def unload(self):
        pass


class FakeOllamaClient:
    """Devuelve JSON válido sin pegarle a un Ollama real (UC-INT-02/03)."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt: str, system: str) -> str:
        self.calls += 1
        return json.dumps({
            "title": f"Escena generada {self.calls}",
            "location": "Bosque",
            "time_of_day": "noche",
            "weather": "niebla",
            "atmosphere": "Aire denso y silencioso.",
            "emotion": "misterio",
            "emotion_intensity": 0.6,
            "ambient_file": None,
            "ost_file": None,
            "ambient_intro_description": "",
            "dialogue_tags": [],
        })


class FailingOllamaClient:
    """Simula Ollama caído (UC-INT-09)."""

    def generate(self, prompt: str, system: str) -> str:
        raise SceneAnalysisError("Ollama no disponible (simulado)")


def _tmp_text(content: str) -> Path:
    path = Path(tempfile.mktemp(suffix=".txt"))
    path.write_text(content, encoding="utf-8")
    return path


SAMPLE_TEXT = "Primer fragmento bien distinto.\n\nSegundo fragmento, también distinto."


# ── UC-E2E-01 / UC-INT-02 / UC-INT-03 ──────────────────────────────────────────

def test_analyze_transcript_uses_ollama_and_persists_scene_map():
    text_path = _tmp_text(SAMPLE_TEXT)
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    try:
        repository = SceneMapRepository(scene_map_path)
        analyzer = OllamaSceneAnalyzer(FakeOllamaClient(), chunk_chars=20)
        use_case = AnalyzeTranscriptUseCase(repository, analyzer)

        count = use_case.execute(text_path)

        assert count == 2
        assert scene_map_path.exists()
        reloaded = SceneMapRepository(scene_map_path)
        reloaded.load()
        assert len(reloaded.scenes) == 2
        assert reloaded.scenes[0].title == "Escena generada 1"
        assert reloaded.scenes[0].emotion == "misterio"
    finally:
        text_path.unlink(missing_ok=True)
        scene_map_path.unlink(missing_ok=True)


# ── UC-INT-09 ───────────────────────────────────────────────────────────────

def test_analyze_transcript_raises_when_ollama_unavailable():
    text_path = _tmp_text(SAMPLE_TEXT)
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    try:
        repository = SceneMapRepository(scene_map_path)
        analyzer = OllamaSceneAnalyzer(FailingOllamaClient(), chunk_chars=20)
        use_case = AnalyzeTranscriptUseCase(repository, analyzer)

        try:
            use_case.execute(text_path)
            assert False, "debería haber lanzado SceneAnalysisError"
        except SceneAnalysisError:
            pass

        assert not scene_map_path.exists()
    finally:
        text_path.unlink(missing_ok=True)
        scene_map_path.unlink(missing_ok=True)


# ── UC-E2E-02 / UC-INT-06 ───────────────────────────────────────────────────

def test_assign_scene_audio_persists_existing_file():
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    fx_name = "test_uc_fx.mp3"
    fx_path = FX_DIR / fx_name
    try:
        repository = SceneMapRepository(scene_map_path)
        repository.save([Scene(scene_id=1, title="Escena única")])
        fx_path.write_bytes(b"fake")

        use_case = AssignSceneAudioUseCase(repository)
        scene = use_case.execute(1, "fx", fx_name, fx_code="puerta")

        assert scene.fx_files["puerta"] == fx_name
        assert repository.get_scene(1).fx_files["puerta"] == fx_name
    finally:
        scene_map_path.unlink(missing_ok=True)
        fx_path.unlink(missing_ok=True)


# ── UC-INT-10 ───────────────────────────────────────────────────────────────

def test_assign_scene_audio_rejects_missing_file():
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    try:
        repository = SceneMapRepository(scene_map_path)
        repository.save([Scene(scene_id=1, title="Escena única")])

        use_case = AssignSceneAudioUseCase(repository)
        try:
            use_case.execute(1, "ambient", "no_existe_pc.mp3")
            assert False, "debería haber lanzado FileNotFoundError"
        except FileNotFoundError:
            pass

        assert repository.get_scene(1).ambient_file is None
    finally:
        scene_map_path.unlink(missing_ok=True)


# ── UC-E2E-03 / UC-INT-04 / UC-INT-05 ──────────────────────────────────────

def test_synthesize_chapter_resolves_engine_and_writes_voice_files():
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    scenes = [Scene(scene_id=1801 + i, title=f"Escena {i}", emotion="calma") for i in range(3)]
    try:
        repository = SceneMapRepository(scene_map_path)
        repository.save(scenes)
        chapter_number = repository.chapters[0].number

        cfg = AppConfig()
        cfg.tts_engine = Engine.QWEN3.value
        registry = EngineRegistry(cfg)
        registry._factories[Engine.QWEN3] = lambda: MockEngine()
        synthesizer = Synthesizer(cfg, registry)

        use_case = SynthesizeChapterUseCase(repository, synthesizer)
        results = use_case.execute(chapter_number, force=True)

        assert all(r.ok for r in results)
        for scene in scenes:
            assert (VOICE_DIR / f"scene_{scene.scene_id:03d}.mp3").exists()
    finally:
        scene_map_path.unlink(missing_ok=True)
        for scene in scenes:
            (VOICE_DIR / f"scene_{scene.scene_id:03d}.mp3").unlink(missing_ok=True)


def test_synthesize_chapter_raises_for_unknown_chapter():
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    try:
        repository = SceneMapRepository(scene_map_path)
        repository.save([Scene(scene_id=1)])
        synthesizer = Synthesizer(AppConfig(), EngineRegistry(AppConfig()))
        use_case = SynthesizeChapterUseCase(repository, synthesizer)
        try:
            use_case.execute(999)
            assert False, "debería haber lanzado ChapterNotFoundError"
        except ChapterNotFoundError:
            pass
    finally:
        scene_map_path.unlink(missing_ok=True)


# ── UC-E2E-04 / UC-INT-07 ───────────────────────────────────────────────────

def test_play_chapter_starts_navigation_over_local_scenes():
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    try:
        repository = SceneMapRepository(scene_map_path)
        repository.save([Scene(scene_id=1901), Scene(scene_id=1902)])
        chapter_number = repository.chapters[0].number

        playback = PlaybackController(AppConfig(), None, None)
        use_case = PlayChapterUseCase(repository, playback)
        chapter = use_case.execute(chapter_number)

        assert playback.has_more()
        assert playback.current_scene.scene_id == chapter.scenes[0].scene_id
    finally:
        scene_map_path.unlink(missing_ok=True)


# ── UC-E2E-05 / UC-INT-08 ───────────────────────────────────────────────────

def test_export_chapter_creates_navigable_file_with_metadata():
    scenes = [Scene(scene_id=2001, title="Escena A"), Scene(scene_id=2002, title="Escena B")]
    voice_paths = [VOICE_DIR / f"scene_{s.scene_id:03d}.mp3" for s in scenes]
    audio_path = None
    try:
        for path in voice_paths:
            AudioSegment.silent(duration=300).export(path, format="mp3")

        chapter = Chapter(number=77, title="Capítulo de prueba", scenes=scenes)
        exporter = ChapterExporter(AppConfig())
        audio_path = exporter.export(chapter)

        assert audio_path.exists()
        metadata = json.loads(audio_path.with_suffix(".json").read_text(encoding="utf-8"))
        assert metadata["chapter"] == 77
        assert [s["scene_id"] for s in metadata["scenes"]] == [2001, 2002]
        assert metadata["scenes"][0]["start_ms"] == 0
    finally:
        for path in voice_paths:
            path.unlink(missing_ok=True)
        if audio_path:
            audio_path.unlink(missing_ok=True)
            audio_path.with_suffix(".json").unlink(missing_ok=True)


def test_export_chapter_fails_when_voice_missing():
    chapter = Chapter(number=78, title="Sin voz", scenes=[Scene(scene_id=2099)])
    exporter = ChapterExporter(AppConfig())
    try:
        exporter.export(chapter)
        assert False, "debería haber lanzado ChapterExportError"
    except ChapterExportError:
        pass


# ── UC-E2E-06: pipeline completo vía NarratorService ───────────────────────

def test_full_pipeline_end_to_end():
    text_path = _tmp_text(SAMPLE_TEXT)
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    ambient_name = "test_uc_pipeline_ambient.mp3"
    ambient_path = AMBIENT_DIR / ambient_name
    voice_paths: list[Path] = []
    audio_path = None
    try:
        cfg = AppConfig()
        cfg.scene_map_path = str(scene_map_path)
        cfg.tts_engine = Engine.QWEN3.value

        repository  = SceneMapRepository(cfg.scene_map_path)
        analyzer    = OllamaSceneAnalyzer(FakeOllamaClient(), chunk_chars=20)
        registry    = EngineRegistry(cfg)
        registry._factories[Engine.QWEN3] = lambda: MockEngine()
        synthesizer = Synthesizer(cfg, registry)
        playback    = PlaybackController(cfg, None, None)
        exporter    = ChapterExporter(cfg)

        service = NarratorService(
            repository=repository,
            analyze=AnalyzeTranscriptUseCase(repository, analyzer),
            assign_audio=AssignSceneAudioUseCase(repository),
            synthesize_chapter=SynthesizeChapterUseCase(repository, synthesizer),
            play_chapter=PlayChapterUseCase(repository, playback),
            export_chapter=ExportChapterUseCase(repository, exporter),
            playback=playback,
        )

        scene_count = service.analyze(text_path)
        assert scene_count == 2

        AudioSegment.silent(duration=300).export(ambient_path, format="mp3")
        service.assign_audio(1, "ambient", ambient_name)
        assert repository.get_scene(1).ambient_file == ambient_name

        chapter_number = repository.chapters[0].number
        results = service.synthesize_chapter(chapter_number, force=True)
        assert all(r.ok for r in results)
        voice_paths = [VOICE_DIR / f"scene_{s.scene_id:03d}.mp3" for s in repository.scenes]
        assert all(p.exists() for p in voice_paths)

        audio_path = service.export_chapter(chapter_number)
        assert audio_path.exists()
    finally:
        text_path.unlink(missing_ok=True)
        scene_map_path.unlink(missing_ok=True)
        ambient_path.unlink(missing_ok=True)
        for path in voice_paths:
            path.unlink(missing_ok=True)
        if audio_path:
            audio_path.unlink(missing_ok=True)
            audio_path.with_suffix(".json").unlink(missing_ok=True)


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
