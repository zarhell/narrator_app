"""
tests/test_sound_duration.py — Duración recomendada de cada sonido (RF-23).

El catálogo del guion decía qué buscar (`hint`) pero no de qué largo, y el
exportador repite la cama sin crossfade cuando el archivo se queda corto. Acá
se cubre el cálculo (texto → ms), la regla de agregación por código, y que
`narrator.py` lo escriba en el guion antes de pedir el audio.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_sound_duration.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.domain.guion import Guion, Scene, SoundCue, parse, to_dict
from app.domain.prosody import PauseSettings
from app.domain.sound_duration import (
    annotate, estimate_narration_ms, format_ms, required_durations,
)
from app.infrastructure.config import AppConfig, pause_settings
from app.infrastructure.guion_repository import GuionRepository

SIN_PAUSAS = PauseSettings(paragraph_ms=0, ellipsis_ms=0)


def _scene(scene_id: int, chars: int, **overrides) -> Scene:
    """Escena de `chars` caracteres en un solo párrafo, sin cortes por límite
    de motor (max_chars alto en las settings de cada test)."""
    return Scene(scene_id=scene_id, paragraphs=["a" * chars], **overrides)


# ── Estimación sobre el texto ────────────────────────────────────────────────

def test_speech_time_follows_the_characters():
    """140 caracteres a 14 chars/s son 10 segundos."""
    settings = PauseSettings(paragraph_ms=0, ellipsis_ms=0, max_chars=1000)
    assert estimate_narration_ms("a" * 140, settings, chars_per_second=14.0) == 10_000


def test_the_pauses_are_counted_not_estimated():
    """Los silencios de prosody son tiempo real de la pista: en una escena de
    veinte párrafos son casi veinte segundos que la cama tiene que cubrir."""
    settings = PauseSettings(paragraph_ms=1000, ellipsis_ms=0, max_chars=1000)
    un_parrafo = "a" * 140
    tres = f"{un_parrafo}\n\n{un_parrafo}\n\n{un_parrafo}"

    # 3 × 10 s de habla + 2 cortes de párrafo (el último no lleva pausa).
    assert estimate_narration_ms(tres, settings, 14.0) == 30_000 + 2_000


def test_fx_tags_do_not_count_as_narrated_text():
    """El narrador nunca los pronuncia, así que no suman tiempo de habla."""
    settings = PauseSettings(paragraph_ms=0, ellipsis_ms=0, max_chars=1000)
    limpio = estimate_narration_ms("a" * 140, settings, 14.0)
    con_tag = estimate_narration_ms("a" * 140 + "[FX:puerta]", settings, 14.0)

    assert con_tag == limpio


def test_a_solo_fx_adds_its_gap():
    """`solo=N` abre un hueco real en la voz: la cama sigue sonando ahí."""
    settings = PauseSettings(paragraph_ms=0, ellipsis_ms=0, max_chars=1000)
    texto = "a" * 70 + "[FX:golpe solo=2000]" + "a" * 70

    assert estimate_narration_ms(texto, settings, 14.0) == 10_000 + 2_000


def test_empty_text_needs_no_audio():
    assert estimate_narration_ms("", PauseSettings(), 14.0) == 0


def test_the_estimate_rounds_up_to_whole_seconds():
    """Un archivo un pelo más corto que la escena igual se repite."""
    assert estimate_narration_ms("a" * 141, SIN_PAUSAS, 14.0) % 1000 == 0
    assert estimate_narration_ms("a" * 141, SIN_PAUSAS, 14.0) == 11_000


def test_an_absurd_speed_falls_back_to_the_default():
    """Un 0 en config no puede volver una división por cero."""
    assert estimate_narration_ms("a" * 140, SIN_PAUSAS, chars_per_second=0) > 0


# ── Agregación por código ────────────────────────────────────────────────────

def test_a_shared_bed_takes_the_longest_scene_not_the_sum():
    """Cada escena arranca la cama desde el ms 0 del archivo, así que un
    ambiente en cinco escenas no necesita durar las cinco."""
    settings = PauseSettings(paragraph_ms=0, ellipsis_ms=0, max_chars=1000)
    scenes = [_scene(1, 140, ambient_cue="amb_taberna"),
              _scene(2, 280, ambient_cue="amb_taberna"),
              _scene(3, 140, ambient_cue="amb_taberna")]

    assert required_durations(scenes, settings, 14.0) == {"amb_taberna": 20_000}


def test_the_solo_adds_to_the_scene_it_belongs_to():
    """La cama suena `solo_ms` antes de que entre la voz: es largo de pista."""
    settings = PauseSettings(paragraph_ms=0, ellipsis_ms=0, max_chars=1000)
    scenes = [_scene(1, 140, ambient_cue="amb_x", ambient_solo_ms=4000)]

    assert required_durations(scenes, settings, 14.0) == {"amb_x": 14_000}


def test_ambient_and_ost_are_measured_separately():
    settings = PauseSettings(paragraph_ms=0, ellipsis_ms=0, max_chars=1000)
    scenes = [_scene(1, 140, ambient_cue="amb_x", ost_cue="ost_y", ost_solo_ms=3000)]

    assert required_durations(scenes, settings, 14.0) == {
        "amb_x": 10_000, "ost_y": 13_000}


# ── Escritura en el catálogo ─────────────────────────────────────────────────

def _guion() -> Guion:
    return Guion(
        sounds={
            "amb_taberna": SoundCue("amb_taberna", "ambient", None, "murmullo"),
            "ost_kael":    SoundCue("ost_kael", "ost", None, "tema de Kael"),
            "fx_puerta":   SoundCue("fx_puerta", "fx", None, "puerta pesada"),
        },
        scenes=[_scene(1, 140, ambient_cue="amb_taberna")],
    )


def test_annotate_writes_the_duration_of_each_bed():
    guion = _guion()
    changed = annotate(guion, PauseSettings(max_chars=1000), 14.0)

    assert "amb_taberna" in changed
    assert guion.sounds["amb_taberna"].min_duration_ms == 10_000


def test_a_one_shot_fx_has_no_minimum_length():
    """Se superpone entero y nunca se repite: no hay largo que cumplir."""
    guion = _guion()
    annotate(guion, PauseSettings(max_chars=1000), 14.0)

    assert guion.sounds["fx_puerta"].min_duration_ms == 0


def test_a_cue_no_scene_references_stays_at_zero():
    """`ost_kael` está en el catálogo pero ninguna escena lo usa: un 0 acá es
    la señal de que el guion quedó con un código huérfano."""
    guion = _guion()
    annotate(guion, PauseSettings(max_chars=1000), 14.0)

    assert guion.sounds["ost_kael"].min_duration_ms == 0


def test_annotating_twice_reports_no_change():
    """El aviso al usuario tiene que ser sobre lo que cambió de verdad."""
    guion = _guion()
    settings = PauseSettings(max_chars=1000)

    annotate(guion, settings, 14.0)
    assert annotate(guion, settings, 14.0) == []


def test_a_shorter_text_lowers_the_number_it_does_not_only_grow():
    """El texto se edita a mano en los .md: un estimado viejo que sobrevive es
    peor que ninguno, porque nadie lo mira dos veces."""
    guion = _guion()
    settings = PauseSettings(max_chars=1000)
    annotate(guion, settings, 14.0)

    guion.scenes[0].paragraphs = ["a" * 70]
    annotate(guion, settings, 14.0)

    assert guion.sounds["amb_taberna"].min_duration_ms == 5_000


def test_the_duration_survives_the_json_round_trip():
    guion = _guion()
    annotate(guion, PauseSettings(max_chars=1000), 14.0)

    recovered = parse(json.loads(json.dumps(to_dict(guion))))

    assert recovered.sounds["amb_taberna"].min_duration_ms == 10_000


def test_a_guion_without_the_field_loads_at_zero():
    """Retrocompatibilidad: los guiones generados antes de RF-23 no lo traen."""
    raw = {"sounds": {"amb_x": {"channel": "ambient", "file": None, "hint": "h"}},
           "scenes": [{"scene_id": 1, "text": ["Hola."]}]}

    assert parse(raw).sounds["amb_x"].min_duration_ms == 0


def test_a_hand_written_garbage_value_does_not_break_the_load():
    """El campo se edita a mano justamente cuando el estimado no convence."""
    raw = {"sounds": {"amb_x": {"channel": "ambient", "file": None,
                                "min_duration_ms": "tres minutos"}},
           "scenes": [{"scene_id": 1, "text": ["Hola."]}]}

    assert parse(raw).sounds["amb_x"].min_duration_ms == 0


# ── Persistencia (narrator.py lo escribe antes de sintetizar) ────────────────

def test_the_repository_persists_the_duration_without_touching_the_texts():
    """Actualizar un número no puede reescribir las 36 escenas: el `.md` no
    cambió, y su mtime es lo que le dice al usuario qué tocó él."""
    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp)
        repo = GuionRepository(session / "guion.json")
        repo.save(_guion())

        texto = session / "texto" / "escena-001.md"
        antes = texto.read_bytes()

        changed = repo.annotate_sound_durations(PauseSettings(max_chars=1000), 14.0)

        assert "amb_taberna" in changed
        assert texto.read_bytes() == antes
        assert list(session.rglob("*.tmp")) == []

        # Y quedó en disco, no solo en memoria.
        reloaded = GuionRepository(session / "guion.json")
        reloaded.load()
        assert reloaded.guion.sounds["amb_taberna"].min_duration_ms == 10_000


def test_the_missing_audio_report_says_how_long_it_has_to_be():
    """Con el hint sabés qué buscar; con esto, cuál de los resultados sirve."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = GuionRepository(Path(tmp) / "guion.json")
        repo.save(_guion())
        repo.annotate_sound_durations(PauseSettings(max_chars=1000), 14.0)

        problems = "\n".join(repo.missing_audio_references())

        assert "amb_taberna" in problems and "≥ 0:10" in problems
        assert "murmullo" in problems                  # el hint sigue estando
        assert "ost_kael" in problems and "ninguna escena lo usa" in problems


def test_config_feeds_the_estimate_from_the_same_pauses_as_the_synthesis():
    """Regresión de RF-19: el mapeo AppConfig → PauseSettings vive en un solo
    lugar, así no puede divergir entre la síntesis y la estimación."""
    cfg = AppConfig(pause_paragraph_ms=1234, pause_ellipsis_ms=77)
    settings = pause_settings(cfg)

    assert settings.paragraph_ms == 1234
    assert settings.ellipsis_ms == 77
    assert settings.max_chars == PauseSettings.max_chars


def test_format_ms_reads_like_a_track_length():
    assert format_ms(214_000) == "3:34"
    assert format_ms(9_000) == "0:09"
    assert format_ms(0) == "0:00"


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
