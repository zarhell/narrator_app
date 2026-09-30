"""
tests/test_audio_mix.py — Valida el ducking y los solos (RF-17).

Antes la cama sonaba a volumen fijo debajo de la narración de punta a punta.
Acá se comprueba sobre audio real (pydub, sin GPU ni red) que sube en los
silencios de la voz y baja cuando el narrador habla.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_audio_mix.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydub import AudioSegment
from pydub.generators import Sine

from app.domain.guion import Chapter, Scene
from app.infrastructure.audio_mix import DuckSettings, duck, find_gaps, loop_to_length
from app.infrastructure.chapter_exporter import ChapterExporter
from app.infrastructure.config import AMBIENT_DIR, AppConfig

_SETTINGS = DuckSettings(under_voice_db=-20.0, solo_db=0.0,
                         fade_ms=100, min_gap_ms=500)


def _voice_with_gap() -> AudioSegment:
    """Habla 1s, calla 2s, habla 1s — el patrón de un corte de párrafo."""
    speech = Sine(220).to_audio_segment(duration=1_000)
    return speech + AudioSegment.silent(duration=2_000) + speech


def _bed(duration_ms: int) -> AudioSegment:
    return Sine(440).to_audio_segment(duration=duration_ms)


# ── Detección de huecos ──────────────────────────────────────────────────────

def test_finds_the_gap_between_two_phrases():
    gaps = find_gaps(_voice_with_gap(), _SETTINGS)

    assert len(gaps) == 1
    start, end = gaps[0]
    assert 900 < start < 1_200 and 2_900 < end < 3_200


def test_short_gaps_do_not_count():
    """Entre frase y frase el volumen estaría bombeando todo el tiempo."""
    speech = Sine(220).to_audio_segment(duration=1_000)
    voice = speech + AudioSegment.silent(duration=200) + speech

    assert find_gaps(voice, _SETTINGS) == []


def test_a_fully_silent_voice_is_one_big_gap():
    """Es el caso de `solo_ms`: la voz todavía no entró."""
    silence = AudioSegment.silent(duration=3_000)

    assert find_gaps(silence, _SETTINGS) == [(0, 3_000)]


# ── Ducking ──────────────────────────────────────────────────────────────────

def test_bed_is_louder_in_the_gap_than_under_the_voice():
    voice = _voice_with_gap()
    ducked = duck(_bed(len(voice)), voice, _SETTINGS)

    under_voice = ducked[200:800].dBFS
    in_the_gap = ducked[1_500:2_500].dBFS

    assert in_the_gap > under_voice + 10


def test_ducked_bed_keeps_the_original_length():
    """Si se corriera, los FX caerían fuera de lugar."""
    voice = _voice_with_gap()
    assert len(duck(_bed(len(voice)), voice, _SETTINGS)) == len(voice)


def test_without_gaps_the_bed_stays_under_the_voice():
    voice = Sine(220).to_audio_segment(duration=3_000)
    ducked = duck(_bed(3_000), voice, _SETTINGS)

    assert abs(ducked.dBFS - (_bed(3_000).dBFS + _SETTINGS.under_voice_db)) < 1.5


def test_equal_levels_disable_the_effect():
    """Igualar los dos volúmenes vuelve al comportamiento de volumen fijo."""
    flat = DuckSettings(under_voice_db=-10.0, solo_db=-10.0, fade_ms=100, min_gap_ms=500)
    voice = _voice_with_gap()
    ducked = duck(_bed(len(voice)), voice, flat)

    assert abs(ducked[200:800].dBFS - ducked[1_500:2_500].dBFS) < 1.5


# ── Loop de la cama ──────────────────────────────────────────────────────────

def test_loop_covers_a_scene_longer_than_the_track():
    assert len(loop_to_length(_bed(500), 2_000)) == 2_000


def test_loop_trims_a_track_longer_than_the_scene():
    assert len(loop_to_length(_bed(5_000), 1_000)) == 1_000


# ── Export: el solo del principio ────────────────────────────────────────────

def test_solo_ms_lets_the_ambient_be_heard_before_the_voice():
    ambient = AMBIENT_DIR / "test_mix_ambient.mp3"
    Sine(440).to_audio_segment(duration=2_000).export(ambient, format="mp3")
    try:
        scene = Scene(scene_id=2200, title="Con solo", paragraphs=["Texto."],
                      ambient_cue="amb", ambient_file=ambient.name,
                      ambient_solo_ms=2_000)

        with tempfile.TemporaryDirectory() as tmp:
            voice_dir = Path(tmp) / "voice"
            voice_dir.mkdir()
            # Voz discreta a propósito: si fuera a escala completa taparía al
            # ambiente y el test mediría la voz, no el ducking.
            (Sine(220).to_audio_segment(duration=2_000) - 25).export(
                voice_dir / f"scene_{scene.scene_id:03d}.mp3", format="mp3")

            exported = AudioSegment.from_file(ChapterExporter(
                AppConfig(), voice_dir, Path(tmp) / "chapters"
            ).export(Chapter(number=92, title="Cap", scenes=[scene])))

            # El capítulo dura el solo + la voz...
            assert 3_800 < len(exported) < 4_400
            # ...y el ambiente se escucha más fuerte antes de que entre la voz
            assert exported[500:1_500].dBFS > exported[2_500:3_500].dBFS + 5
    finally:
        ambient.unlink(missing_ok=True)


def test_scenes_do_not_overlap_and_offsets_point_at_the_real_start():
    """
    Antes las escenas se concatenaban con `crossfade=fade_ms`: 2,5 s de la voz
    de una escena sonando encima del arranque de la siguiente, y el offset del
    sidecar apuntando 2,5 s antes de que la escena empezara.
    """
    import json

    scenes = [Scene(scene_id=i, title=f"E{i}", paragraphs=["Texto."])
              for i in (2301, 2302)]
    cfg = AppConfig()

    with tempfile.TemporaryDirectory() as tmp:
        voice_dir = Path(tmp) / "voice"
        voice_dir.mkdir()
        for scene, freq in zip(scenes, (220, 440)):
            Sine(freq).to_audio_segment(duration=6_000).export(
                voice_dir / f"scene_{scene.scene_id:03d}.mp3", format="mp3")

        path = ChapterExporter(cfg, voice_dir, Path(tmp) / "chapters").export(
            Chapter(number=95, title="Cap", scenes=scenes))

        # Las dos voces enteras, más el silencio del corte: nada se solapa.
        esperado = 12_000 + cfg.scene_gap_ms
        assert abs(len(AudioSegment.from_file(path)) - esperado) < 200

        offsets = [s["start_ms"]
                   for s in json.loads(path.with_suffix(".json").read_text("utf-8"))["scenes"]]
        assert offsets[0] == 0
        assert abs(offsets[1] - (6_000 + cfg.scene_gap_ms)) < 200


def test_solo_ms_without_an_assigned_track_does_not_add_dead_air():
    """
    El guion sale del normalizador con `solo_ms` puesto y los `.mp3` se asignan
    después: sin cama que suene, ese hueco sería silencio a secas al principio
    de casi todas las escenas.
    """
    scene = Scene(scene_id=2201, title="Sin audio", paragraphs=["Texto."],
                  ambient_cue="amb_inexistente", ambient_file=None,
                  ambient_solo_ms=4_000)

    with tempfile.TemporaryDirectory() as tmp:
        voice_dir = Path(tmp) / "voice"
        voice_dir.mkdir()
        Sine(220).to_audio_segment(duration=2_000).export(
            voice_dir / f"scene_{scene.scene_id:03d}.mp3", format="mp3")

        exported = AudioSegment.from_file(ChapterExporter(
            AppConfig(), voice_dir, Path(tmp) / "chapters"
        ).export(Chapter(number=93, title="Cap", scenes=[scene])))

        assert len(exported) < 2_400, "el solo abrió silencio sin nada que sonar"


def test_solo_ms_with_a_missing_file_does_not_add_dead_air_either():
    """Un nombre mal escrito en el guion es el mismo caso: no hay qué escuchar."""
    scene = Scene(scene_id=2202, title="Archivo roto", paragraphs=["Texto."],
                  ambient_cue="amb", ambient_file="no_existe_este_ambiente.mp3",
                  ambient_solo_ms=4_000)

    with tempfile.TemporaryDirectory() as tmp:
        voice_dir = Path(tmp) / "voice"
        voice_dir.mkdir()
        Sine(220).to_audio_segment(duration=2_000).export(
            voice_dir / f"scene_{scene.scene_id:03d}.mp3", format="mp3")

        exported = AudioSegment.from_file(ChapterExporter(
            AppConfig(), voice_dir, Path(tmp) / "chapters"
        ).export(Chapter(number=94, title="Cap", scenes=[scene])))

        assert len(exported) < 2_400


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
