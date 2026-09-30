"""
tests/test_fx_cues.py — Valida RF-08 (FX puntuales).

Los tests de dominio son texto puro. El del export usa audio real generado
con pydub (silencio + un tono), como ya hace tests/test_use_cases.py.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_fx_cues.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydub import AudioSegment
from pydub.generators import Sine

from app.domain.fx_cues import (
    build_narration, estimate_cue_times, forced_pauses, parse_fx_cues, strip_cue_tags,
)
from app.domain.guion import Chapter, Scene
from app.domain.prosody import PauseSettings, split_for_prosody
from app.infrastructure.chapter_exporter import ChapterExporter
from app.infrastructure.config import AppConfig, FX_DIR
from app.infrastructure.fx_resolver import resolve_fx_cues
from app.infrastructure.local_tts import _build_text


def _scene(text: str, **kwargs) -> Scene:
    return Scene(scene_id=kwargs.pop("scene_id", 1),
                 paragraphs=[text], **kwargs)


# ── Dominio: parseo y limpieza ────────────────────────────────────────────────

def test_strip_cue_tags_removes_markers():
    assert strip_cue_tags("Abrió la [FX:puerta]puerta.") == "Abrió la puerta."


def test_text_without_tags_is_untouched():
    text = "No hay efectos aquí."
    assert strip_cue_tags(text) == text
    assert parse_fx_cues(text) == ()


def test_cue_offset_is_measured_on_clean_text():
    """El offset ignora los tags previos: el narrador nunca los pronuncia."""
    cues = parse_fx_cues("[FX:uno]AB[FX:dos]CD")
    assert [(c.code, c.char_offset) for c in cues] == [("uno", 0), ("dos", 2)]


def test_build_narration_joins_paragraphs_without_tags():
    scene = Scene(scene_id=1, paragraphs=["Intro ambiental.",
                                          "Cuerpo con [FX:golpe]efecto."])
    narration = build_narration(scene.raw_text)

    assert narration.text == "Intro ambiental.\n\nCuerpo con efecto."
    assert [c.code for c in narration.cues] == ["golpe"]
    assert 0 < narration.cues[0].char_offset < len(narration.text)


def test_synthesis_text_never_contains_tags():
    """Si el tag llegara al TTS, el narrador leería 'corchete FX dos puntos'."""
    scene = Scene(scene_id=1, paragraphs=["Llueve.", "Sonó un [FX:trueno]trueno."])
    assert "[FX:" not in _build_text(scene)


def test_scene_shows_narrated_text_without_tags():
    scene = _scene("Sonó un [FX:trueno]trueno.")
    assert scene.narrated_text == "Sonó un trueno."
    assert "[FX:" not in scene.narrated_text


# ── Dominio: el atributo solo= ───────────────────────────────────────────────

def test_solo_attribute_is_parsed_and_stripped():
    cues = parse_fx_cues("Golpe [FX:puerta solo=1500]seco.")
    assert cues[0].code == "puerta"
    assert cues[0].solo_ms == 1500
    assert strip_cue_tags("Golpe [FX:puerta solo=1500]seco.") == "Golpe seco."


def test_a_cue_without_solo_asks_for_no_pause():
    assert forced_pauses(build_narration("A[FX:x]B")) == ()


def test_solo_opens_a_real_gap_in_the_narration():
    """El hueco es lo que hace que el efecto se escuche sin voz encima."""
    narration = build_narration("Primera parte. [FX:golpe solo=1500]Segunda parte.")
    segments = split_for_prosody(narration.text, PauseSettings(),
                                 forced_pauses(narration))

    assert len(segments) == 2
    assert segments[0].pause_after_ms == 1500
    assert "".join(s.text for s in segments).replace(" ", "") \
        == narration.text.replace(" ", "")


# ── Dominio: estimación de tiempos ───────────────────────────────────────────

def test_estimate_places_cue_proportionally():
    narration = build_narration("AAAAA[FX:medio]BBBBB")   # 10 chars limpios
    assert estimate_cue_times(narration, duration_ms=10_000) == (("medio", 5_000),)


def test_estimate_at_start_and_end():
    assert estimate_cue_times(build_narration("[FX:ini]texto"), 4_000)[0][1] == 0
    assert estimate_cue_times(build_narration("texto[FX:fin]"), 4_000)[0][1] == 4_000


def test_estimate_without_duration_or_text_falls_back_to_zero():
    assert estimate_cue_times(build_narration("AA[FX:x]BB"), 0) == (("x", 0),)
    assert estimate_cue_times(build_narration("[FX:x]"), 5_000) == (("x", 0),)


# ── Resolución contra sounds/fx ──────────────────────────────────────────────

def test_resolve_skips_unknown_code_and_missing_file():
    scene = _scene("A[FX:desconocido]B[FX:sin_archivo]C",
                   fx_files={"sin_archivo": "no_existe_fx_test.mp3"})
    assert resolve_fx_cues(scene, 1_000) == []


def test_resolve_returns_path_and_offset():
    fx_name = "test_fx_resolver.mp3"
    fx_path = FX_DIR / fx_name
    fx_path.write_bytes(b"fake")
    try:
        scene = _scene("AAAAA[FX:golpe]BBBBB", fx_files={"golpe": fx_name})
        assert resolve_fx_cues(scene, 10_000) == [(fx_path, 5_000)]
    finally:
        fx_path.unlink(missing_ok=True)


# ── Export con FX (RF-07 + RF-08) ────────────────────────────────────────────

def test_exported_chapter_includes_fx():
    """El mp3 exportado lleva los FX incrustados en la posición del tag."""
    scene = _scene("AAAAA[FX:golpe]BBBBB", scene_id=2100, title="Con FX",
                   fx_files={"golpe": "test_fx_export.mp3"})
    fx_path = FX_DIR / "test_fx_export.mp3"
    try:
        # El FX es un tono audible: sobre una voz en silencio, lo que suene
        # en el export solo puede venir del FX.
        Sine(440).to_audio_segment(duration=200).export(fx_path, format="mp3")

        with tempfile.TemporaryDirectory() as tmp:
            voice_dir = Path(tmp) / "voice"
            chapters_dir = Path(tmp) / "chapters"
            voice_dir.mkdir()
            AudioSegment.silent(duration=1_000).export(
                voice_dir / f"scene_{scene.scene_id:03d}.mp3", format="mp3")

            chapter = Chapter(number=91, title="Cap con FX", scenes=[scene])
            audio_path = ChapterExporter(AppConfig(), voice_dir, chapters_dir).export(chapter)

            assert audio_path.exists()
            exported = AudioSegment.from_file(audio_path)
            assert exported.dBFS > -50   # hay señal: el FX quedó incrustado

            # y cae en la segunda mitad (el tag está a mitad del texto)
            assert exported[:400].dBFS < exported[400:800].dBFS
    finally:
        fx_path.unlink(missing_ok=True)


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
