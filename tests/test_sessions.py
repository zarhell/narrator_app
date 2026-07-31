"""
tests/test_sessions.py — Valida el soporte multi-sesión (RF-11).

Cada sesión trabaja aislada: su scene_map, sus voces y sus capítulos. Lo que
justifica todo el cambio es que dos sesiones con los mismos scene_id **no** se
pisen los archivos, y eso es lo que verifica test_two_sessions_do_not_collide.

Sin GPU, red ni audio real: Ollama y los motores TTS son fakes inyectados.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_sessions.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydub import AudioSegment

from app.application.narrator_service import NarratorService
from app.application.use_cases.analyze_transcript import AnalyzeTranscriptUseCase
from app.application.use_cases.build_audiobook import BuildAudiobookUseCase
from app.application.use_cases.export_chapter import ExportChapterUseCase
from app.domain.enums import Engine
from app.domain.tts_protocol import SynthesisResult
from app.infrastructure.chapter_exporter import ChapterExporter
from app.infrastructure.config import AppConfig
from app.infrastructure.engine_registry import EngineRegistry
from app.infrastructure.ollama_scene_analyzer import OllamaSceneAnalyzer
from app.infrastructure.scene_map_repository import SceneMapRepository
from app.infrastructure.sessions import (
    Session, SessionError, read_transcript,
)
from app.infrastructure.synthesizer import Synthesizer


class MockEngine:
    """Motor TTS falso: escribe un mp3 silencioso real (ffmpeg sí se usa)."""
    name = "mock"

    def is_available(self) -> bool:
        return True

    def synthesize(self, scene, output_path):
        AudioSegment.silent(duration=150).export(output_path, format="mp3")
        return SynthesisResult.success(output_path, self.name)

    def unload(self):
        pass


class FakeOllamaClient:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt: str, system: str) -> str:
        self.calls += 1
        return json.dumps({
            "title": f"Escena {self.calls}", "location": "Bosque",
            "time_of_day": "noche", "weather": "niebla",
            "atmosphere": "Denso.", "emotion": "misterio",
            "emotion_intensity": 0.5, "ambient_file": None, "ost_file": None,
            "ambient_intro_description": "", "dialogue_tags": [],
        })


def _make_session(root: Path, name: str, text: str,
                  encoding: str = "utf-8") -> Session:
    """Crea la carpeta de una sesión con su transcripción, como haría el usuario."""
    directory = root / "sessions" / name
    directory.mkdir(parents=True)
    (directory / "sesion.md").write_text(text, encoding=encoding)

    output = root / "output" / name
    return Session(
        name=name,
        transcript=directory / "sesion.md",
        scene_map=directory / "scene_map.json",
        voice_dir=output / "voice",
        chapters_dir=output / "chapters",
    )


def _build_service(session: Session) -> NarratorService:
    cfg = AppConfig()
    cfg.tts_engine = Engine.QWEN3.value

    repository = SceneMapRepository(session.scene_map)
    registry = EngineRegistry(cfg)
    registry._factories[Engine.QWEN3] = lambda: MockEngine()
    synthesizer = Synthesizer(cfg, registry, session.voice_dir)

    analyze = AnalyzeTranscriptUseCase(
        repository, OllamaSceneAnalyzer(FakeOllamaClient(), chunk_chars=40))
    export = ExportChapterUseCase(
        repository, ChapterExporter(cfg, session.voice_dir, session.chapters_dir))

    return NarratorService(
        build_audiobook=BuildAudiobookUseCase(
            repository, analyze, synthesizer, export, session),
        synthesizer=synthesizer,
    )


SAMPLE = "## CAPÍTULO I\n\nPrimer fragmento.\n\n## CAPÍTULO II\n\nSegundo fragmento."


# ── Descubrimiento y validación de carpetas ──────────────────────────────────

def test_session_resolves_all_its_paths():
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-la-caida", SAMPLE)
        assert session.name == "01-la-caida"
        assert session.transcript.name == "sesion.md"
        assert session.scene_map.parent == session.transcript.parent
        assert session.voice_dir.parent.name == "01-la-caida"


def test_session_without_transcript_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / "02-vacia"
        empty.mkdir()
        try:
            Session.from_directory(empty)
            assert False, "debería haber lanzado SessionError"
        except SessionError as exc:
            assert "02-vacia" in str(exc)   # nombra la carpeta problemática


def test_session_with_two_transcripts_is_rejected():
    """No adivina cuál usar: pide que dejes una sola."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "03-ambigua"
        directory.mkdir()
        (directory / "cruda.txt").write_text("a", encoding="utf-8")
        (directory / "normalizada.md").write_text("b", encoding="utf-8")
        try:
            Session.from_directory(directory)
            assert False, "debería haber lanzado SessionError"
        except SessionError as exc:
            assert "cruda.txt" in str(exc) and "normalizada.md" in str(exc)


# ── Encoding ─────────────────────────────────────────────────────────────────

def test_reads_utf8_transcript():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "utf8.md"
        path.write_text("La mañana comenzó despacio.", encoding="utf-8")
        assert read_transcript(path) == "La mañana comenzó despacio."


def test_reads_cp1252_transcript_without_mangling_accents():
    """Las transcripciones exportadas en Windows suelen venir en cp1252; leerlas
    como UTF-8 corrompería los acentos y esa basura llegaría al TTS."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "windows.txt"
        path.write_text("La mañana comenzó despacio.", encoding="cp1252")
        assert read_transcript(path) == "La mañana comenzó despacio."


# ── Aislamiento entre sesiones (la regresión que motivó el cambio) ───────────

def test_two_sessions_do_not_collide():
    """Ambas sesiones generan scene_id 1..N. Antes compartían output/voice y
    output/chapters, así que la segunda pisaba los archivos de la primera."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        first = _make_session(root, "01-primera", SAMPLE)
        second = _make_session(root, "02-segunda", SAMPLE)

        report_first = _build_service(first).build_audiobook()
        report_second = _build_service(second).build_audiobook()

        assert report_first.ok and report_second.ok
        assert report_first.session == "01-primera"
        assert report_second.session == "02-segunda"

        # Mismos scene_id, archivos distintos
        assert (first.voice_dir / "scene_001.mp3").exists()
        assert (second.voice_dir / "scene_001.mp3").exists()
        assert first.voice_dir != second.voice_dir

        # Cada sesión exportó a su propia carpeta
        assert all(p.parent == first.chapters_dir for p in report_first.exported)
        assert all(p.parent == second.chapters_dir for p in report_second.exported)


def test_second_run_reuses_voices_of_that_session_only():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        session = _make_session(root, "01-unica", SAMPLE)

        first = _build_service(session).build_audiobook()
        second = _build_service(session).build_audiobook()

        assert first.synthesized > 0
        assert second.synthesized == 0
        assert second.reused_voices == first.synthesized


# ── Aviso de estructura ──────────────────────────────────────────────────────

def test_warns_when_transcript_has_no_headings():
    """Sin encabezados los capítulos salen como bloques arbitrarios: se avisa,
    pero no se frena el proceso."""
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-sin-estructura",
                                "Prosa corrida sin encabezados.\n\nOtro párrafo.")
        report = _build_service(session).build_audiobook()

        assert any("encabezados" in w for w in report.warnings)
        assert report.ok   # es un aviso, no un error


def test_no_warning_when_transcript_has_headings():
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-estructurada", SAMPLE)
        report = _build_service(session).build_audiobook()
        assert report.warnings == []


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
