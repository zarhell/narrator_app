"""
tests/test_prosody.py — Valida las pausas y la respiración (RF-13).

Sin modelo TTS: la segmentación es texto puro y el ensamblado se prueba con
audio generado por pydub, midiendo las duraciones resultantes.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_prosody.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydub import AudioSegment
from pydub.generators import Sine

from app.domain.prosody import PauseSettings, split_for_prosody
from app.infrastructure.voice_assembly import BreathSettings, assemble, load_breath

DOS_PARRAFOS = "Primera frase. Segunda frase.\n\nOtro párrafo distinto."


def _pauses(text: str, settings: PauseSettings) -> list[int]:
    return [s.pause_after_ms for s in split_for_prosody(text, settings)]


def _texts(text: str, settings: PauseSettings) -> list[str]:
    return [s.text for s in split_for_prosody(text, settings)]


# ── Segmentación por defecto ─────────────────────────────────────────────────

def test_pauses_at_paragraph_ends():
    """Es la mejora que más se nota: el modelo no puede saber que el párrafo
    terminó, porque le pasamos un párrafo por vez."""
    settings = PauseSettings(paragraph_ms=900)
    assert _pauses(DOS_PARRAFOS, settings) == [900, 0]


def test_last_segment_has_no_pause():
    """El silencio del final lo pone el export al concatenar escenas."""
    assert _pauses(DOS_PARRAFOS, PauseSettings())[-1] == 0


def test_by_default_sentences_are_not_split():
    """Con los defaults el modelo entona la frase completa: una sola llamada
    por párrafo."""
    assert _texts(DOS_PARRAFOS, PauseSettings()) == [
        "Primera frase. Segunda frase.", "Otro párrafo distinto."]


def test_ellipsis_always_gets_its_beat():
    """Los puntos suspensivos son un beat que el autor escribió a propósito, y
    son raros: cortar ahí sale casi gratis."""
    pauses = _pauses("Esperó... nadie vino.", PauseSettings(ellipsis_ms=700))
    assert pauses[0] == 700


def test_ellipsis_can_be_disabled():
    settings = PauseSettings(ellipsis_ms=0)
    assert _texts("Esperó... nadie vino.", settings) == ["Esperó... nadie vino."]


def test_paragraph_pause_wins_over_ellipsis_at_the_end():
    """Si el párrafo cierra con puntos suspensivos, manda la pausa más larga."""
    settings = PauseSettings(paragraph_ms=900, ellipsis_ms=700)
    assert _pauses("Se fue...\n\nY volvió.", settings) == [900, 0]


# ── Límite de caracteres del motor ───────────────────────────────────────────

def test_respects_the_engine_character_limit():
    long_paragraph = " ".join(f"Palabra{i}" for i in range(200))
    settings = PauseSettings(max_chars=100)

    segments = split_for_prosody(long_paragraph, settings)

    assert len(segments) > 1
    assert all(len(s.text) <= 100 for s in segments)


def test_forced_cuts_use_chunk_pause_not_prosody_pause():
    """Un corte que pidió el motor no es una pausa narrativa: lleva chunk_ms."""
    long_paragraph = " ".join(f"Palabra{i}" for i in range(200))
    settings = PauseSettings(max_chars=100, chunk_ms=300, paragraph_ms=900)

    pauses = _pauses(long_paragraph, settings)

    assert pauses[0] == 300          # corte del motor
    assert pauses[-1] == 0           # último segmento del texto


def test_a_single_word_longer_than_the_limit_still_works():
    settings = PauseSettings(max_chars=10)
    segments = split_for_prosody("palabraextremadamentelarga", settings)
    assert segments   # no se cuelga ni pierde el texto


# ── Opt-in: frases y cláusulas ───────────────────────────────────────────────

def test_sentence_pauses_survive_the_merge():
    """Regresión: la primera versión agrupaba hasta max_chars y se comía las
    pausas de frase, dejando el opt-in sin efecto."""
    settings = PauseSettings(sentence_ms=400, max_chars=450)

    result = split_for_prosody("Primera frase. Segunda frase.", settings)

    assert [s.text for s in result] == ["Primera frase.", "Segunda frase."]
    assert result[0].pause_after_ms == 400


def test_comma_pauses_are_opt_in():
    text = "Entró, miró alrededor, y se sentó."
    assert len(split_for_prosody(text, PauseSettings())) == 1

    with_commas = split_for_prosody(text, PauseSettings(comma_ms=180, sentence_ms=400))
    assert len(with_commas) == 3
    assert with_commas[0].pause_after_ms == 180


def test_no_segment_is_empty_or_untrimmed():
    text = "Frase uno.\n\n\n  Frase dos...   \n\nFrase tres."
    for segment in split_for_prosody(text, PauseSettings(sentence_ms=300)):
        assert segment.text == segment.text.strip()
        assert segment.text


# ── Ensamblado del audio ─────────────────────────────────────────────────────

def _tone(ms: int) -> AudioSegment:
    return Sine(440).to_audio_segment(duration=ms)


def test_assemble_inserts_the_requested_silence():
    parts = [(_tone(200), 500), (_tone(200), 0)]

    combined = assemble(parts)

    assert abs(len(combined) - (200 + 500 + 200)) < 30   # tolerancia de códec


def test_assemble_without_pauses_is_just_concatenation():
    combined = assemble([(_tone(200), 0), (_tone(300), 0)])
    assert abs(len(combined) - 500) < 30


def test_assemble_handles_a_single_part():
    combined = assemble([(_tone(250), 0)])
    assert abs(len(combined) - 250) < 30


def test_assemble_of_nothing_is_empty():
    assert len(assemble([])) == 0


# ── Respiración ──────────────────────────────────────────────────────────────

def test_breath_fills_long_pauses_instead_of_silence():
    breath = _tone(300)
    settings = BreathSettings(sample=breath, min_pause_ms=700)

    combined = assemble([(_tone(200), 900), (_tone(200), 0)], settings)

    # la pausa mantiene su duración: la respiración la ocupa, no la alarga
    assert abs(len(combined) - (200 + 900 + 200)) < 40
    # y suena algo en el hueco (silencio puro sería -inf dBFS)
    gap = combined[250:1050]
    assert gap.dBFS > -50


def test_short_pauses_stay_silent():
    """Respirar en cada micro-pausa sonaría ridículo."""
    settings = BreathSettings(sample=_tone(300), min_pause_ms=700)

    combined = assemble([(_tone(200), 300), (_tone(200), 0)], settings)

    gap = combined[210:490]
    assert gap.dBFS < -50     # silencio de verdad


def test_breath_longer_than_the_pause_is_trimmed():
    settings = BreathSettings(sample=_tone(2_000), min_pause_ms=500)

    combined = assemble([(_tone(200), 800), (_tone(200), 0)], settings)

    assert abs(len(combined) - (200 + 800 + 200)) < 40


def test_missing_breath_sample_falls_back_to_silence():
    settings = load_breath("no_existe_jamas.mp3")
    assert settings.sample is None

    combined = assemble([(_tone(200), 900), (_tone(200), 0)], settings)
    assert abs(len(combined) - 1_300) < 40


def test_no_breath_configured_means_silence():
    assert load_breath("").sample is None
    assert load_breath(None).sample is None


def test_loads_a_real_breath_sample():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "respiracion.mp3"
        _tone(400).export(path, format="mp3")

        settings = load_breath(path, gain_db=-6.0, min_pause_ms=800)

        assert settings.sample is not None
        assert settings.min_pause_ms == 800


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
