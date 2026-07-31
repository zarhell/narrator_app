"""
tests/test_use_cases.py — Valida los casos de uso de context/spec/casos-de-uso.md.

Sin GPU ni red real: Ollama se reemplaza por un FakeOllamaClient inyectado
(DIP) y los motores TTS por MockEngine. ffmpeg sí se usa de verdad vía pydub
(ya es un requisito de la app, RNF-03).

El pipeline completo y el aislamiento entre sesiones viven en
tests/test_sessions.py; acá se prueban los casos de uso por separado.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_use_cases.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydub import AudioSegment

from app.application.use_cases.analyze_transcript import AnalyzeTranscriptUseCase
from app.application.use_cases.build_audiobook import (
    BuildAudiobookUseCase, MissingTranscriptError,
)
from app.application.use_cases.export_chapter import ExportChapterUseCase
from app.application.use_cases.synthesize_chapter import SynthesizeChapterUseCase
from app.domain.enums import Engine
from app.domain.ports import ChapterNotFoundError, SceneAnalysisError
from app.domain.scene_loader import Chapter, Scene
from app.domain.tts_protocol import SynthesisResult
from app.infrastructure.chapter_exporter import ChapterExporter, ChapterExportError
from app.infrastructure.config import AMBIENT_DIR, AppConfig
from app.infrastructure.engine_registry import EngineRegistry
from app.infrastructure.ollama_scene_analyzer import OllamaSceneAnalyzer
from app.infrastructure.scene_map_repository import SceneMapRepository
from app.infrastructure.sessions import Session
from app.infrastructure.synthesizer import Synthesizer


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
            "location": "Bosque", "time_of_day": "noche", "weather": "niebla",
            "atmosphere": "Aire denso y silencioso.", "emotion": "misterio",
            "emotion_intensity": 0.6, "ambient_file": None, "ost_file": None,
            "ambient_intro_description": "", "dialogue_tags": [],
        })


class FailingOllamaClient:
    """Simula Ollama caído (UC-INT-09)."""

    def generate(self, prompt: str, system: str) -> str:
        raise SceneAnalysisError("Ollama no disponible (simulado)")


def _tmp_text(content: str) -> Path:
    path = Path(tempfile.mktemp(suffix=".txt"))
    path.write_text(content, encoding="utf-8")
    return path


def _mock_synthesizer(voice_dir: Path) -> Synthesizer:
    cfg = AppConfig()
    cfg.tts_engine = Engine.QWEN3.value
    registry = EngineRegistry(cfg)
    registry._factories[Engine.QWEN3] = lambda: MockEngine()
    return Synthesizer(cfg, registry, voice_dir)


SAMPLE_TEXT = "Primer fragmento bien distinto.\n\nSegundo fragmento, también distinto."


# ── UC-E2E-01 / UC-INT-02 / UC-INT-03 ──────────────────────────────────────────

def test_analyze_transcript_uses_ollama_and_persists_scene_map():
    text_path = _tmp_text(SAMPLE_TEXT)
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    try:
        repository = SceneMapRepository(scene_map_path)
        analyzer = OllamaSceneAnalyzer(FakeOllamaClient(), chunk_chars=20)

        count = AnalyzeTranscriptUseCase(repository, analyzer).execute(text_path)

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

        try:
            AnalyzeTranscriptUseCase(repository, analyzer).execute(text_path)
            assert False, "debería haber lanzado SceneAnalysisError"
        except SceneAnalysisError:
            pass

        assert not scene_map_path.exists()   # no queda a medio escribir
    finally:
        text_path.unlink(missing_ok=True)
        scene_map_path.unlink(missing_ok=True)


# ── UC-E2E-03 / UC-INT-04 / UC-INT-05 ──────────────────────────────────────

def test_synthesize_chapter_resolves_engine_and_writes_voice_files():
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    scenes = [Scene(scene_id=1801 + i, title=f"Escena {i}", emotion="calma")
              for i in range(3)]
    try:
        repository = SceneMapRepository(scene_map_path)
        repository.save(scenes)

        with tempfile.TemporaryDirectory() as voice_dir:
            synthesizer = _mock_synthesizer(Path(voice_dir))
            use_case = SynthesizeChapterUseCase(repository, synthesizer)

            results = use_case.execute(repository.chapters[0].number, force=True)

            assert all(r.ok for r in results)
            for scene in scenes:
                assert (Path(voice_dir) / f"scene_{scene.scene_id:03d}.mp3").exists()
    finally:
        scene_map_path.unlink(missing_ok=True)


def test_synthesize_chapter_raises_for_unknown_chapter():
    scene_map_path = Path(tempfile.mktemp(suffix=".json"))
    try:
        repository = SceneMapRepository(scene_map_path)
        repository.save([Scene(scene_id=1)])
        with tempfile.TemporaryDirectory() as voice_dir:
            use_case = SynthesizeChapterUseCase(
                repository, _mock_synthesizer(Path(voice_dir)))
            try:
                use_case.execute(999)
                assert False, "debería haber lanzado ChapterNotFoundError"
            except ChapterNotFoundError:
                pass
    finally:
        scene_map_path.unlink(missing_ok=True)


# ── UC-E2E-05 / UC-INT-08 ───────────────────────────────────────────────────

def test_export_chapter_creates_navigable_file_with_metadata():
    scenes = [Scene(scene_id=2001, title="Escena A"), Scene(scene_id=2002, title="Escena B")]
    with tempfile.TemporaryDirectory() as tmp:
        voice_dir, chapters_dir = Path(tmp) / "voice", Path(tmp) / "chapters"
        voice_dir.mkdir()
        for scene in scenes:
            AudioSegment.silent(duration=300).export(
                voice_dir / f"scene_{scene.scene_id:03d}.mp3", format="mp3")

        chapter = Chapter(number=77, title="Capítulo de prueba", scenes=scenes)
        audio_path = ChapterExporter(AppConfig(), voice_dir, chapters_dir).export(chapter)

        assert audio_path.exists()
        metadata = json.loads(audio_path.with_suffix(".json").read_text(encoding="utf-8"))
        assert metadata["chapter"] == 77
        assert [s["scene_id"] for s in metadata["scenes"]] == [2001, 2002]
        assert metadata["scenes"][0]["start_ms"] == 0


def test_export_chapter_fails_when_voice_missing():
    chapter = Chapter(number=78, title="Sin voz", scenes=[Scene(scene_id=2099)])
    with tempfile.TemporaryDirectory() as tmp:
        exporter = ChapterExporter(AppConfig(), Path(tmp) / "voice", Path(tmp) / "chapters")
        try:
            exporter.export(chapter)
            assert False, "debería haber lanzado ChapterExportError"
        except ChapterExportError:
            pass


# ── Conductas del pipeline (el flujo completo vive en test_sessions.py) ──────

def _pipeline(tmp: Path, scenes=None) -> BuildAudiobookUseCase:
    """Pipeline listo para usar, con la sesión apuntando a directorios temporales."""
    session = Session(
        name="tmp", transcript=tmp / "no_existe.md", scene_map=tmp / "scene_map.json",
        voice_dir=tmp / "voice", chapters_dir=tmp / "chapters",
    )
    repository = SceneMapRepository(session.scene_map)
    if scenes:
        repository.save(scenes)

    synthesizer = _mock_synthesizer(session.voice_dir)
    analyze = AnalyzeTranscriptUseCase(
        repository, OllamaSceneAnalyzer(FakeOllamaClient(), chunk_chars=20))
    export = ExportChapterUseCase(
        repository,
        ChapterExporter(AppConfig(), session.voice_dir, session.chapters_dir))

    return BuildAudiobookUseCase(repository, analyze, synthesizer, export, session)


def test_pipeline_reports_manual_audio_that_does_not_exist():
    """El usuario asigna los tracks editando scene_map.json a mano: un nombre
    mal escrito se avisa antes de sintetizar, no recién al exportar."""
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = _pipeline(Path(tmp), [
            Scene(scene_id=1, title="Con ambiente roto",
                  original_text="Texto.", ambient_file="no_existe.mp3"),
        ])

        report = pipeline.execute()

        assert report.missing_audio == ["escena 1 · ambient: falta no_existe.mp3"]
        assert report.ok   # es un aviso, no frena el export


def test_pipeline_fails_clearly_without_scene_map_or_transcript():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _pipeline(Path(tmp)).execute()
            assert False, "debería haber lanzado MissingTranscriptError"
        except MissingTranscriptError as exc:
            assert "transcripción" in str(exc)


def test_pipeline_skips_export_when_a_scene_fails():
    """Mejor no entregar nada que un capítulo mudo a mitad de camino."""
    class BrokenEngine(MockEngine):
        def synthesize(self, scene, output_path):
            return SynthesisResult.failure("motor roto", self.name)

    with tempfile.TemporaryDirectory() as tmp:
        pipeline = _pipeline(Path(tmp), [Scene(scene_id=1, original_text="Texto.")])
        pipeline.synthesizer.registry._factories[Engine.QWEN3] = lambda: BrokenEngine()
        pipeline.synthesizer.registry._instances.clear()

        report = pipeline.execute()

        assert report.failed_scenes
        assert report.exported == []
        assert not report.ok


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
