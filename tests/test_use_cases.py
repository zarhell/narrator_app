"""
tests/test_use_cases.py — Valida los casos de uso de context/spec/casos-de-uso.md.

Sin GPU ni red: los motores TTS son MockEngine inyectados (DIP). ffmpeg sí se
usa de verdad vía pydub (ya es un requisito de la app, RNF-03).

El guion ya viene hecho: producirlo es trabajo de `normalizar.py`, que se
prueba en tests/test_normalizer.py. El pipeline completo y el aislamiento entre
sesiones viven en tests/test_sessions.py; acá se prueban los casos de uso por
separado.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_use_cases.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydub import AudioSegment

from app.application.use_cases.build_audiobook import (
    BuildAudiobookUseCase, MissingGuionError,
)
from app.application.use_cases.export_chapter import ExportChapterUseCase
from app.application.use_cases.synthesize_chapter import SynthesizeChapterUseCase
from app.domain.enums import Engine
from app.domain.guion import Chapter, Guion, Scene, SoundCue
from app.domain.ports import ChapterNotFoundError
from app.domain.tts_protocol import SynthesisResult
from app.infrastructure.chapter_exporter import ChapterExporter, ChapterExportError
from app.infrastructure.config import AppConfig
from app.infrastructure.engine_registry import EngineRegistry
from app.infrastructure.guion_repository import GuionRepository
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


def _mock_synthesizer(voice_dir: Path) -> Synthesizer:
    cfg = AppConfig()
    cfg.tts_engine = Engine.QWEN3.value
    registry = EngineRegistry(cfg)
    registry._factories[Engine.QWEN3] = lambda: MockEngine()
    return Synthesizer(cfg, registry, voice_dir)


def _scenes(*ids: int, **kwargs) -> list[Scene]:
    return [Scene(scene_id=i, title=f"Escena {i}", paragraphs=["Texto."], **kwargs)
            for i in ids]


# ── UC-E2E-03 / UC-INT-04 / UC-INT-05 ──────────────────────────────────────

def test_synthesize_chapter_resolves_engine_and_writes_voice_files():
    with tempfile.TemporaryDirectory() as tmp:
        repository = GuionRepository(Path(tmp) / "guion.json")
        scenes = _scenes(1801, 1802, 1803, emotion="calma")
        repository.save(Guion(scenes=scenes))

        voice_dir = Path(tmp) / "voice"
        use_case = SynthesizeChapterUseCase(repository, _mock_synthesizer(voice_dir))

        results = use_case.execute(repository.chapters[0].number, force=True)

        assert all(r.ok for r in results)
        for scene in scenes:
            assert (voice_dir / f"scene_{scene.scene_id:03d}.mp3").exists()


def test_synthesize_chapter_raises_for_unknown_chapter():
    with tempfile.TemporaryDirectory() as tmp:
        repository = GuionRepository(Path(tmp) / "guion.json")
        repository.save(Guion(scenes=_scenes(1)))

        use_case = SynthesizeChapterUseCase(
            repository, _mock_synthesizer(Path(tmp) / "voice"))
        try:
            use_case.execute(999)
            assert False, "debería haber lanzado ChapterNotFoundError"
        except ChapterNotFoundError:
            pass


# ── UC-E2E-05 / UC-INT-08 ───────────────────────────────────────────────────

def test_export_chapter_creates_navigable_file_with_metadata():
    scenes = _scenes(2001, 2002)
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
    chapter = Chapter(number=78, title="Sin voz", scenes=_scenes(2099))
    with tempfile.TemporaryDirectory() as tmp:
        exporter = ChapterExporter(AppConfig(), Path(tmp) / "voice", Path(tmp) / "chapters")
        try:
            exporter.export(chapter)
            assert False, "debería haber lanzado ChapterExportError"
        except ChapterExportError:
            pass


# ── Conductas del pipeline (el flujo completo vive en test_sessions.py) ──────

def _pipeline(tmp: Path, guion: Guion | None = None) -> BuildAudiobookUseCase:
    """Pipeline listo para usar, con la sesión en directorios temporales."""
    session = Session(
        name="tmp", guion=tmp / "guion.json",
        voice_dir=tmp / "voice", chapters_dir=tmp / "chapters",
    )
    repository = GuionRepository(session.guion)
    if guion is not None:
        repository.save(guion)

    export = ExportChapterUseCase(
        repository,
        ChapterExporter(AppConfig(), session.voice_dir, session.chapters_dir))

    return BuildAudiobookUseCase(
        repository, _mock_synthesizer(session.voice_dir), export, session)


def test_pipeline_reports_audio_that_is_not_assigned_yet():
    """El catálogo del guion nace sin .mp3: se avisa qué falta conseguir, con
    la descripción que escribió el modelo **y cuánto tiene que durar** (RF-23),
    antes de gastar tiempo sintetizando."""
    with tempfile.TemporaryDirectory() as tmp:
        guion = Guion(
            sounds={"amb_taberna": SoundCue("amb_taberna", "ambient", None,
                                            "murmullo de taberna")},
            scenes=_scenes(1, ambient_cue="amb_taberna"),
        )
        report = _pipeline(Path(tmp), guion).execute()

        assert report.missing_audio == [
            "amb_taberna (ambient): sin .mp3 asignado — murmullo de taberna "
            "· conseguí uno de ≥ 0:01"]
        assert report.ok   # es un aviso, no frena el export


def test_pipeline_writes_the_recommended_duration_into_the_guion():
    """El campo es el entregable: `narrator.py` lo deja escrito en el catálogo
    para que el trabajo manual de conseguir el audio sea concreto (RF-23)."""
    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp)
        guion = Guion(
            sounds={"amb_taberna": SoundCue("amb_taberna", "ambient", None, "murmullo")},
            scenes=_scenes(1, ambient_cue="amb_taberna", ambient_solo_ms=4000),
        )
        _pipeline(session, guion).execute()

        catalogo = json.loads((session / "guion.json").read_text(encoding="utf-8"))

        # 4 s de solo + la narración: el solo es pista que suena, no un descuento.
        assert catalogo["sounds"]["amb_taberna"]["min_duration_ms"] == 5000


def test_pipeline_reports_a_filename_that_does_not_exist():
    """Un nombre mal escrito se avisa antes de sintetizar, no al exportar."""
    with tempfile.TemporaryDirectory() as tmp:
        guion = Guion(
            sounds={"amb_x": SoundCue("amb_x", "ambient", "no_existe.mp3")},
            scenes=_scenes(1, ambient_cue="amb_x"),
        )
        report = _pipeline(Path(tmp), guion).execute()

        assert report.missing_audio == ["amb_x (ambient): falta no_existe.mp3 en ambient/"]
        assert report.ok


def test_pipeline_fails_clearly_without_a_guion():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _pipeline(Path(tmp)).execute()
            assert False, "debería haber lanzado MissingGuionError"
        except MissingGuionError as exc:
            assert "normalizar.py" in str(exc)


def test_pipeline_skips_export_when_a_scene_fails():
    """Mejor no entregar nada que un capítulo mudo a mitad de camino."""
    class BrokenEngine(MockEngine):
        def synthesize(self, scene, output_path):
            return SynthesisResult.failure("motor roto", self.name)

    with tempfile.TemporaryDirectory() as tmp:
        pipeline = _pipeline(Path(tmp), Guion(scenes=_scenes(1)))
        pipeline.synthesizer.registry._factories[Engine.QWEN3] = lambda: BrokenEngine()
        pipeline.synthesizer.registry._instances.clear()

        report = pipeline.execute()

        assert report.failed_scenes
        assert report.exported == []
        assert not report.ok


def test_pipeline_reuses_voices_that_already_exist():
    with tempfile.TemporaryDirectory() as tmp:
        guion = Guion(scenes=_scenes(1, 2))

        first = _pipeline(Path(tmp), guion).execute()
        second = _pipeline(Path(tmp), guion).execute()

        assert first.synthesized == 2 and first.reused_voices == 0
        assert second.synthesized == 0 and second.reused_voices == 2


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
