"""
tests/test_sessions.py — Valida el soporte multi-sesión (RF-11).

Cada sesión trabaja aislada: su guion, sus voces y sus capítulos. Lo que
justifica todo el cambio es que dos sesiones con los mismos scene_id **no** se
pisen los archivos, y eso es lo que verifica test_two_sessions_do_not_collide.

Sin GPU, red ni modelo: los motores TTS son fakes inyectados y el guion ya
viene hecho (lo produce `normalizar.py`, que se prueba aparte).

Ejecutar:  python -m pytest tests/  (o)  python tests/test_sessions.py
"""
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydub import AudioSegment
from pydub.generators import Sine

from app.application.narrator_service import NarratorService
from app.application.use_cases.build_audiobook import (
    BuildAudiobookUseCase, MissingGuionError,
)
from app.application.use_cases.export_chapter import ExportChapterUseCase
from app.application.use_cases.preview_scene import PreviewSceneUseCase
from app.domain.enums import Engine
from app.interface.cli import parse_args
from app.domain.ports import ChapterNotFoundError, SceneNotFoundError
from app.domain.tts_protocol import SynthesisResult
from app.infrastructure.chapter_exporter import ChapterExporter
from app.infrastructure.config import AMBIENT_DIR, AppConfig, FX_DIR
from app.infrastructure.engine_registry import EngineRegistry
from app.infrastructure.guion_repository import GuionRepository
from app.infrastructure.sessions import (
    GUION_FILENAME, TRANSCRIPT_ENCODINGS, Session, decode_transcript, rareza,
    read_transcript,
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


def _guion(chapters: int = 2) -> dict:
    return {
        "session": "test",
        "sounds": {},
        "scenes": [
            {"scene_id": n, "chapter": n, "chapter_title": f"CAPÍTULO {n}",
             "title": f"Escena {n}", "emotion": "misterio",
             "text": [f"Fragmento {n} de la sesión."]}
            for n in range(1, chapters + 1)
        ],
    }


def _guion_con_sonidos(ambient_file: str, fx_file: str) -> dict:
    """Una escena con ambiente y un FX en el texto, para el preview mezclado."""
    return {
        "session": "test",
        "sounds": {
            "amb_prueba": {"channel": "ambient", "file": ambient_file},
            "fx_prueba":  {"channel": "fx",      "file": fx_file},
        },
        "scenes": [
            {"scene_id": 1, "chapter": 1, "chapter_title": "CAPÍTULO 1",
             "title": "Con sonidos", "emotion": "misterio",
             "ambient": {"cue": "amb_prueba", "solo_ms": 0},
             "text": ["Primera mitad. [FX:fx_prueba] Segunda mitad."]},
        ],
    }


@contextmanager
def _sound_files():
    """Ambiente y FX audibles en `sounds/`, que es compartido y no temporal.

    Van con nombre `test_` y se borran al salir: el directorio es el real de la
    app porque las rutas de audio salen de `config.py`, no de la sesión.
    """
    ambient = AMBIENT_DIR / "test_preview_ambient.mp3"
    fx = FX_DIR / "test_preview_fx.mp3"
    try:
        Sine(440).to_audio_segment(duration=3_000).export(ambient, format="mp3")
        Sine(880).to_audio_segment(duration=200).export(fx, format="mp3")
        yield ambient.name, fx.name
    finally:
        ambient.unlink(missing_ok=True)
        fx.unlink(missing_ok=True)


def _make_session(root: Path, name: str, guion: dict | None = None) -> Session:
    """Crea la carpeta de una sesión con su guion, como la deja normalizar.py."""
    directory = root / "sessions" / name
    directory.mkdir(parents=True)

    if guion is not None:
        (directory / GUION_FILENAME).write_text(
            json.dumps(guion, ensure_ascii=False), encoding="utf-8")

    output = root / "output" / name
    return Session(
        name=name,
        guion=directory / GUION_FILENAME,
        voice_dir=output / "voice",
        chapters_dir=output / "chapters",
    )


def _build_service(session: Session) -> NarratorService:
    cfg = AppConfig()
    cfg.tts_engine = Engine.QWEN3.value

    repository = GuionRepository(session.guion)
    registry = EngineRegistry(cfg)
    registry._factories[Engine.QWEN3] = lambda: MockEngine()
    synthesizer = Synthesizer(cfg, registry, session.voice_dir)
    exporter = ChapterExporter(cfg, session.voice_dir, session.chapters_dir,
                               preview_dir=session.preview_dir)

    return NarratorService(
        build_audiobook=BuildAudiobookUseCase(
            repository, synthesizer, ExportChapterUseCase(repository, exporter),
            session),
        preview_scene=PreviewSceneUseCase(repository, synthesizer, session,
                                          exporter=exporter),
        synthesizer=synthesizer,
    )


# ── Rutas de la sesión ───────────────────────────────────────────────────────

def test_session_resolves_all_its_paths():
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-la-caida", _guion())

        assert session.name == "01-la-caida"
        assert session.guion.name == "guion.json"
        assert session.voice_dir.parent.name == "01-la-caida"
        assert session.chapters_dir.parent == session.voice_dir.parent


def test_a_session_without_guion_says_what_to_run():
    """La carpeta puede existir sin guion: el mensaje tiene que llevar al paso
    que falta, no a un error de archivo no encontrado."""
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "02-vacia", guion=None)
        try:
            _build_service(session).build_audiobook()
            assert False, "debería haber lanzado MissingGuionError"
        except MissingGuionError as exc:
            assert "normalizar.py" in str(exc)
            assert "02-vacia" in str(exc)


def test_hidden_folders_are_not_sessions():
    """Una carpeta con punto adelante es la forma de apartar una sesión sin
    sacarla de sessions/ — un guion a medias, una versión anterior — sin que
    `python narrator.py` la agarre y se ponga a sintetizarla."""
    from app.infrastructure import sessions as modulo

    with tempfile.TemporaryDirectory() as tmp:
        raiz = Path(tmp)
        for nombre in ("01-buena", ".01-parcial", "02-buena"):
            (raiz / nombre).mkdir()

        original = modulo.SESSIONS_DIR
        modulo.SESSIONS_DIR = raiz
        try:
            assert [s.name for s in modulo.discover_sessions()] == ["01-buena", "02-buena"]
        finally:
            modulo.SESSIONS_DIR = original


# ── Encoding del texto crudo ─────────────────────────────────────────────────

def test_reads_utf8_transcript():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "utf8.md"
        path.write_text("La mañana comenzó despacio.", encoding="utf-8")
        assert read_transcript(path) == "La mañana comenzó despacio."


def test_reads_cp1252_transcript_without_mangling_accents():
    """Las transcripciones exportadas en Windows suelen venir en cp1252; leerlas
    como UTF-8 corrompería los acentos y esa basura llegaría al modelo."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "windows.txt"
        path.write_text("La mañana comenzó despacio.", encoding="cp1252")
        assert read_transcript(path) == "La mañana comenzó despacio."


def test_reads_cp850_transcript():
    """`context/text/sesion dnd 1.txt` viene en cp850, la codepage DOS del
    español. Antes reventaba con un traceback: no era UTF-8 y cp1252 tampoco
    la decodifica (el byte 0x81 no existe en cp1252)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dos.txt"
        path.write_bytes("PRÓLOGO\nLa caída de Faerûn.".encode("cp850"))
        assert read_transcript(path) == "PRÓLOGO\nLa caída de Faerûn."


def test_the_plausible_decoding_wins_over_the_first_that_works():
    """El desempate que importa: cp1252 'funciona' sobre bytes cp850 y devuelve
    acentos equivocados sin fallar. Gana el texto que parece prosa."""
    crudo = "El niño miró la señal.".encode("cp850")

    assert crudo.decode("cp1252") != "El niño miró la señal."   # no falla, pero miente
    assert decode_transcript(crudo) == ("El niño miró la señal.", "cp850")


def test_decoding_never_raises_on_arbitrary_bytes():
    """Leer no puede tirar un traceback: siempre hay que poder decir qué pasó."""
    text, encoding = decode_transcript(bytes(range(256)))
    assert isinstance(text, str) and encoding in TRANSCRIPT_ENCODINGS


def test_rareza_counts_garbage_not_accents():
    assert rareza("Faerûn aún sangraba. ¿Y después? ¡Nada!") == 0
    assert rareza("Faer\x96n a\xa3n") > 0


# ── Aislamiento entre sesiones (la regresión que motivó el cambio) ───────────

def test_two_sessions_do_not_collide():
    """Ambas sesiones generan scene_id 1..N. Antes compartían output/voice y
    output/chapters, así que la segunda pisaba los archivos de la primera."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        first = _make_session(root, "01-primera", _guion())
        second = _make_session(root, "02-segunda", _guion())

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
        session = _make_session(Path(tmp), "01-unica", _guion())

        first = _build_service(session).build_audiobook()
        second = _build_service(session).build_audiobook()

        assert first.synthesized > 0
        assert second.synthesized == 0
        assert second.reused_voices == first.synthesized


# ── Capítulo suelto (RF-18) ──────────────────────────────────────────────────

def test_a_single_chapter_can_be_rebuilt_alone():
    """Es como se itera sobre el resultado sin rehacer la sesión entera."""
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-larga", _guion(chapters=3))

        report = _build_service(session).build_audiobook(chapter=2)

        assert len(report.exported) == 1
        assert report.exported[0].name == "chapter_02.mp3"
        # Solo se sintetizó la escena de ese capítulo
        assert report.synthesized == 1
        assert (session.voice_dir / "scene_002.mp3").exists()
        assert not (session.voice_dir / "scene_001.mp3").exists()


def test_chapter_zero_means_the_whole_session():
    """Es lo que uno escribe cuando el parámetro ya está en la línea de comandos."""
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-entera", _guion(chapters=3))

        report = _build_service(session).build_audiobook(chapter=0)

        assert len(report.exported) == 3
        assert [p.name for p in report.exported] == [
            "chapter_01.mp3", "chapter_02.mp3", "chapter_03.mp3"]


def test_an_unknown_chapter_lists_the_ones_that_exist():
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-corta", _guion(chapters=2))
        try:
            _build_service(session).build_audiobook(chapter=9)
            assert False, "debería haber lanzado ChapterNotFoundError"
        except ChapterNotFoundError as exc:
            assert "1, 2" in str(exc)


# ── Escena suelta (ciclo corto de la ambientación) ───────────────────────────

def test_a_single_scene_can_be_synthesized_without_touching_the_chapters():
    """Es como se prueba un cambio de voz sin gastar la sesión entera."""
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-prueba", _guion(chapters=3))

        report = _build_service(session).preview_scene(2)

        assert report.ok
        assert report.scene.scene_id == 2
        assert report.result.output_path == session.voice_dir / "scene_002.mp3"

        # Solo esa escena, y ningún capítulo exportado.
        assert not (session.voice_dir / "scene_001.mp3").exists()
        assert not session.chapters_dir.exists()


def test_a_previewed_scene_is_mixed_with_its_ambient_and_fx():
    """
    Lo que justifica el preview mezclado: antes `--escena` dejaba la voz sola y
    para oír la ambientación de una escena había que exportar su capítulo.
    """
    with _sound_files() as (ambient_name, fx_name):
        with tempfile.TemporaryDirectory() as tmp:
            session = _make_session(Path(tmp), "01-mezclada",
                                    _guion_con_sonidos(ambient_name, fx_name))

            report = _build_service(session).preview_scene(1)

            assert report.ok
            assert report.mixed_path == session.preview_dir / "scene_001.mp3"

            # La voz es silencio (MockEngine) y los sonidos son tonos: todo lo
            # que suene en la mezcla solo puede venir del ambiente y del FX.
            voz = AudioSegment.from_file(report.result.output_path)
            mezcla = AudioSegment.from_file(report.mixed_path)
            assert mezcla.dBFS > -50
            assert mezcla.dBFS > voz.dBFS + 20


def test_the_preview_says_which_sounds_went_into_the_mix():
    """Sin esto, una escena con el `.mp3` mal escrito en el guion suena igual
    que una sin sonidos: silencio encima de la voz, y ningún aviso."""
    with _sound_files() as (ambient_name, fx_name):
        with tempfile.TemporaryDirectory() as tmp:
            session = _make_session(Path(tmp), "01-reporta",
                                    _guion_con_sonidos(ambient_name, fx_name))

            report = _build_service(session).preview_scene(1)

            assert not report.silent
            assert f"ambient: {ambient_name}" in report.sounds
            assert f"fx: {fx_name}" in report.sounds


def test_a_scene_whose_sound_file_is_missing_previews_as_silent():
    """El código está en el catálogo pero el `.mp3` no está en `sounds/`: la
    mezcla sale igual (es la voz) y el reporte lo dice en vez de mentir."""
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-sin-audio",
                                _guion_con_sonidos("no_existe_amb.mp3",
                                                   "no_existe_fx.mp3"))

        report = _build_service(session).preview_scene(1)

        assert report.ok
        assert report.silent
        assert report.mixed_path.exists()


def test_rapido_reuses_the_voice_and_only_remixes():
    """
    El ciclo de iterar sonidos: lo que cambió es el `.mp3` del ambiente, no la
    voz, así que volver a pasar por la GPU es puro costo.

    La voz se reemplaza por una de otra duración: si se re-sintetizara, la
    mezcla volvería a durar lo que produce MockEngine y no lo que se puso.
    """
    with _sound_files() as (ambient_name, fx_name):
        with tempfile.TemporaryDirectory() as tmp:
            session = _make_session(Path(tmp), "01-rapida",
                                    _guion_con_sonidos(ambient_name, fx_name))
            service = _build_service(session)

            service.preview_scene(1)
            voz = session.voice_dir / "scene_001.mp3"
            AudioSegment.silent(duration=900).export(voz, format="mp3")

            report = service.preview_scene(1, force=False)

            assert report.ok
            assert report.reused_voice
            assert len(AudioSegment.from_file(report.mixed_path)) > 700


def test_rapido_still_synthesizes_when_there_is_no_voice_yet():
    """Reusar es «si está»: la primera corrida de una escena tiene que sonar
    igual, no fallar por no encontrar un mp3 que nunca existió."""
    with _sound_files() as (ambient_name, fx_name):
        with tempfile.TemporaryDirectory() as tmp:
            session = _make_session(Path(tmp), "01-primera",
                                    _guion_con_sonidos(ambient_name, fx_name))

            report = _build_service(session).preview_scene(1, force=False)

            assert report.ok
            assert not report.reused_voice
            assert (session.voice_dir / "scene_001.mp3").exists()
            assert report.mixed_path.exists()


def test_the_mixed_preview_does_not_land_in_the_chapters_folder():
    """Un `chapter_NN.mp3` armado con una escena sola pisaría el bueno."""
    with _sound_files() as (ambient_name, fx_name):
        with tempfile.TemporaryDirectory() as tmp:
            session = _make_session(Path(tmp), "01-aislada",
                                    _guion_con_sonidos(ambient_name, fx_name))

            _build_service(session).preview_scene(1)

            assert not session.chapters_dir.exists()
            assert session.preview_dir.name == "preview"
            assert session.preview_dir.parent == session.voice_dir.parent


def test_previewing_a_scene_always_resynthesizes_it():
    """
    Si respetara la caché, cambiar la voz de referencia y volver a correr
    devolvería el mp3 viejo — justo lo que se está tratando de comparar.
    """
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-repetida", _guion())
        service = _build_service(session)

        service.preview_scene(1)
        voz = session.voice_dir / "scene_001.mp3"
        voz.write_bytes(b"")                       # marca: si se reusa, queda vacío

        assert service.preview_scene(1).ok
        assert voz.stat().st_size > 0


def test_an_unknown_scene_says_which_ones_exist():
    with tempfile.TemporaryDirectory() as tmp:
        session = _make_session(Path(tmp), "01-corta", _guion(chapters=2))
        try:
            _build_service(session).preview_scene(77)
            assert False, "debería haber lanzado SceneNotFoundError"
        except SceneNotFoundError as exc:
            assert "de la 1 a la 2" in str(exc)


# ── Línea de comandos ────────────────────────────────────────────────────────

def test_rapido_is_off_unless_it_is_asked_for():
    """Re-sintetizar es el default de --escena: reusar la voz vieja sin que
    nadie lo pida es justo lo que arruina una comparación de voces."""
    assert not parse_args(["sesion", "--escena", "5"]).rapido
    assert parse_args(["sesion", "--escena", "5", "--rapido"]).rapido
    assert parse_args(["sesion", "-e", "5", "-r"]).rapido


def test_chapter_and_scene_are_mutually_exclusive():
    try:
        parse_args(["sesion", "--capitulo", "1", "--escena", "2"])
        assert False, "debería haber salido con error de argumentos"
    except SystemExit:
        pass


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
