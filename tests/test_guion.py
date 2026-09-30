"""
tests/test_guion.py — Valida el guion como fuente única de verdad (RF-16).

El guion reemplazó al par «.md normalizado + scene_map.json». Acá se cubre el
round-trip, la resolución de códigos contra el catálogo de sonidos, y que el
capítulo explícito haya cerrado la clase de bug de BUG-R-03.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_guion.py
"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.domain.guion import (
    Guion, GuionError, Scene, SoundCue, generate_text_filename, parse,
    rebalance_chapters, to_dict,
)
from app.infrastructure.config import AMBIENT_DIR
from app.infrastructure.guion_repository import GuionRepository


def _raw(**overrides) -> dict:
    data = {
        "session": "test",
        "sounds": {
            "amb_taberna": {"channel": "ambient", "file": "taberna.mp3",
                            "hint": "murmullo de taberna"},
            "fx_puerta":   {"channel": "fx", "file": "puerta.mp3",
                            "hint": "puerta de madera"},
            "ost_kael":    {"channel": "ost", "file": None, "hint": "tema de Kael"},
        },
        "scenes": [
            {"scene_id": 1, "chapter": 1, "chapter_title": "CAPÍTULO 1 — La Taberna",
             "title": "La llegada", "emotion": "misterio", "emotion_intensity": 0.8,
             "ambient": {"cue": "amb_taberna", "solo_ms": 4000},
             "ost": None,
             "text": ["El olor a cerveza rancia.", "Se cerró la [FX:fx_puerta]puerta."]},
            {"scene_id": 2, "chapter": 1, "chapter_title": "CAPÍTULO 1 — La Taberna",
             "title": "La pelea", "emotion": "acción", "emotion_intensity": 1.0,
             "ambient": {"cue": "amb_taberna", "solo_ms": 0},
             "ost": {"cue": "ost_kael", "solo_ms": 3000},
             "text": ["Kael desenvainó."]},
        ],
    }
    data.update(overrides)
    return data


# ── Parseo ───────────────────────────────────────────────────────────────────

def test_parse_resolves_codes_to_files():
    """La escena queda con el archivo puesto: el exportador no consulta el catálogo."""
    guion = parse(_raw())
    scene = guion.scenes[0]

    assert scene.ambient_cue == "amb_taberna"
    assert scene.ambient_file == "taberna.mp3"
    assert scene.ambient_solo_ms == 4000
    assert scene.fx_files == {"fx_puerta": "puerta.mp3"}


def test_a_cue_without_file_resolves_to_none_without_failing():
    """El guion se genera antes de que existan los .mp3: no es un error."""
    guion = parse(_raw())
    scene = guion.scenes[1]

    assert scene.ost_cue == "ost_kael"
    assert scene.ost_file is None
    assert [c.code for c in guion.unassigned_cues()] == ["ost_kael"]


def test_a_code_pointing_to_the_wrong_channel_is_ignored():
    raw = _raw()
    raw["scenes"][0]["ambient"] = {"cue": "fx_puerta"}

    assert parse(raw).scenes[0].ambient_file is None


def test_fx_only_resolves_codes_that_the_text_names():
    """Un FX del catálogo que ninguna escena marca no se cuela en la mezcla."""
    raw = _raw()
    raw["sounds"]["fx_trueno"] = {"channel": "fx", "file": "trueno.mp3", "hint": "trueno"}

    assert parse(raw).scenes[0].fx_files == {"fx_puerta": "puerta.mp3"}


def test_unknown_emotion_falls_back_to_calma():
    raw = _raw()
    raw["scenes"][0]["emotion"] = "melancolía interplanetaria"

    assert parse(raw).scenes[0].emotion == "calma"


def test_intensity_is_clamped():
    raw = _raw()
    raw["scenes"][0]["emotion_intensity"] = 7.5

    assert parse(raw).scenes[0].emotion_intensity == 1.0


def test_a_legacy_scene_map_list_fails_with_a_pointer_to_the_migration():
    try:
        parse([{"scene_id": 1}])
        assert False, "debería haber lanzado GuionError"
    except GuionError as exc:
        assert "migrar.py" in str(exc)


def test_a_guion_without_scenes_fails():
    try:
        parse({"sounds": {}, "scenes": []})
        assert False, "debería haber lanzado GuionError"
    except GuionError:
        pass


# ── Capítulos ────────────────────────────────────────────────────────────────

def test_chapters_group_by_the_explicit_field():
    raw = _raw()
    raw["scenes"][1]["chapter"] = 2
    raw["scenes"][1]["chapter_title"] = "CAPÍTULO 2 — El camino"

    chapters = parse(raw).chapters

    assert [(c.number, c.title, len(c.scenes)) for c in chapters] == [
        (1, "CAPÍTULO 1 — La Taberna", 1),
        (2, "CAPÍTULO 2 — El camino", 1),
    ]


def test_a_short_title_no_longer_breaks_the_chapters():
    """Regresión de BUG-R-03: antes el capítulo se infería del título, así que
    un título corto del modelo partía la sesión en bloques arbitrarios."""
    raw = _raw()
    for scene in raw["scenes"]:
        scene["title"] = "La Taberna Dos Monedas"    # sin la marca 'CAPÍTULO'

    chapters = parse(raw).chapters

    assert len(chapters) == 1
    assert len(chapters[0].scenes) == 2


# ── Reparto de capítulos ─────────────────────────────────────────────────────

def _escenas(chapters: list[int]) -> list[Scene]:
    return [Scene(scene_id=i, chapter=c, chapter_title=f"CAPÍTULO {c} — Título {c}",
                  title=f"Escena {i}", paragraphs=["Texto."])
            for i, c in enumerate(chapters, 1)]


def test_a_session_in_one_chapter_gets_split():
    """El caso real: 42 escenas en un único capítulo exportan un mp3 con la
    sesión entera y dejan `--capitulo N` sin nada que elegir."""
    escenas = rebalance_chapters(_escenas([1] * 42), min_scenes=3, max_scenes=12)

    por_capitulo = Counter(s.chapter for s in escenas)
    assert len(por_capitulo) == 4
    assert max(por_capitulo.values()) <= 12
    assert min(por_capitulo.values()) >= 3
    # y en tramos parejos, no doce-doce-doce-seis
    assert max(por_capitulo.values()) - min(por_capitulo.values()) <= 1


def test_chapters_of_one_scene_get_merged():
    """El otro extremo real: 19 de 29 capítulos con una sola escena."""
    escenas = rebalance_chapters(_escenas([1, 2, 3, 4, 5, 6]), min_scenes=3, max_scenes=12)

    assert len({s.chapter for s in escenas}) == 1


def test_good_breaks_are_left_alone():
    """Donde el modelo cortó bien, el corte queda: no se re-reparte porque sí."""
    original = [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3]
    escenas = rebalance_chapters(_escenas(original), min_scenes=3, max_scenes=12)

    assert [s.chapter for s in escenas] == original
    assert escenas[0].chapter_title == "CAPÍTULO 1 — Título 1"


def test_a_split_chapter_gets_a_title_from_its_first_scene():
    """Los tramos nuevos heredarían el título del capítulo partido, que ya no
    los describe. Mejor el de su primera escena."""
    escenas = _escenas([1] * 24)
    for s in escenas:
        s.chapter_title = "Capítulo 1"          # genérico, como el default
    escenas[12].title = "La emboscada"

    rebalance_chapters(escenas, min_scenes=3, max_scenes=12)

    assert escenas[0].chapter != escenas[12].chapter
    assert "La emboscada" in escenas[12].chapter_title


def test_split_chapters_do_not_all_inherit_the_same_title():
    """Los tramos de un capítulo partido heredaban todos el nombre del padre:
    la sesión real salió con sus cuatro capítulos llamados igual."""
    escenas = _escenas([1] * 42)
    for i, s in enumerate(escenas, 1):
        s.chapter_title = "CAPÍTULO 1 — Los Juegos del Sol"
        s.title = f"Escena {i}"

    rebalance_chapters(escenas, min_scenes=3, max_scenes=12)

    titulos = {s.chapter: s.chapter_title for s in escenas}
    assert len(set(titulos.values())) == len(titulos), f"títulos repetidos: {titulos}"
    assert titulos[1] == "CAPÍTULO 1 — Los Juegos del Sol"   # el primero lo conserva


def test_rebalancing_never_loses_or_reorders_scenes():
    escenas = _escenas([1, 1, 5, 5, 5, 5, 9] + [9] * 30)
    ids = [s.scene_id for s in escenas]

    resultado = rebalance_chapters(escenas, min_scenes=3, max_scenes=12)

    assert [s.scene_id for s in resultado] == ids
    numeros = [s.chapter for s in resultado]
    assert numeros == sorted(numeros) and numeros[0] == 1


# ── Round-trip ───────────────────────────────────────────────────────────────

def test_to_dict_and_parse_round_trip():
    original = parse(_raw())
    reloaded = parse(to_dict(original))

    assert [s.scene_id for s in reloaded.scenes] == [s.scene_id for s in original.scenes]
    assert [s.paragraphs for s in reloaded.scenes] == [s.paragraphs for s in original.scenes]
    assert reloaded.sounds == original.sounds
    assert reloaded.scenes[0].ambient_solo_ms == 4000


def test_paragraphs_survive_without_escaping():
    """El texto viaja como lista justamente para no depender del escapado."""
    guion = parse(_raw())
    written = json.dumps(to_dict(guion), ensure_ascii=False)

    assert "\\n" not in written
    assert parse(json.loads(written)).scenes[0].paragraphs[0] == "El olor a cerveza rancia."


# ── Repositorio ──────────────────────────────────────────────────────────────

def test_repository_saves_and_reloads():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "guion.json"
        repo = GuionRepository(path)

        assert repo.load() is False          # todavía no existe
        repo.save(parse(_raw()))

        assert path.exists()
        assert GuionRepository(path).load() is True
        assert len(repo.scenes) == 2
        assert repo.get_scene(2).title == "La pelea"
        assert repo.get_chapter(1) is not None
        assert repo.get_chapter(99) is None


def test_missing_audio_reports_unassigned_and_broken_names():
    """Dos problemas distintos: falta conseguir el audio, o el nombre está mal."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = GuionRepository(Path(tmp) / "guion.json")
        repo.save(parse(_raw()))

        problems = "\n".join(repo.missing_audio_references())

        assert "ost_kael" in problems and "sin .mp3 asignado" in problems
        assert "tema de Kael" in problems            # el hint dice qué conseguir
        assert "amb_taberna" in problems and "falta taberna.mp3" in problems


def test_an_assigned_and_present_file_is_not_reported():
    real = AMBIENT_DIR / "test_guion_ambient.mp3"
    real.write_bytes(b"no esta vacio")
    try:
        raw = _raw()
        raw["sounds"] = {"amb_x": {"channel": "ambient", "file": real.name, "hint": ""}}
        raw["scenes"] = [{"scene_id": 1, "chapter": 1, "title": "X",
                          "ambient": {"cue": "amb_x"}, "text": ["Texto."]}]

        with tempfile.TemporaryDirectory() as tmp:
            repo = GuionRepository(Path(tmp) / "guion.json")
            repo.save(parse(raw))
            assert repo.missing_audio_references() == []
    finally:
        real.unlink(missing_ok=True)


# ── Texto en archivos aparte (RF-21) ─────────────────────────────────────────

def test_the_map_stops_carrying_the_prose():
    """Es el punto del cambio: el 82% del guion era prosa entre comillas JSON."""
    guion = parse(_raw())
    guion.scenes[0].text_file = "texto/escena-001.md"

    escena = to_dict(guion)["scenes"][0]

    assert escena["text_file"] == "texto/escena-001.md"
    assert "text" not in escena, "la prosa no puede quedar duplicada en el mapa"
    assert "text" in to_dict(guion)["scenes"][1], "sin text_file, sigue inline"


def test_the_filename_depends_only_on_the_id():
    """Estable a propósito: si dependiera del título, renombrar una escena
    dejaría el .md viejo como huérfano con pinta de ser la fuente."""
    assert generate_text_filename(3) == "texto/escena-003.md"
    assert generate_text_filename(42) == "texto/escena-042.md"


def test_save_writes_one_markdown_per_scene_and_reloads_it():
    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp)
        repo = GuionRepository(session / "guion.json")
        repo.save(parse(_raw()))

        escritos = sorted(p.name for p in (session / "texto").glob("*.md"))
        assert escritos == ["escena-001.md", "escena-002.md"]

        # el .md es prosa limpia, sin comillas ni corchetes
        crudo = (session / "texto" / "escena-001.md").read_text(encoding="utf-8")
        assert crudo.startswith("El olor a cerveza rancia.")
        assert '"' not in crudo and "[" not in crudo.replace("[FX:fx_puerta]", "")

        recargado = GuionRepository(session / "guion.json")
        recargado.load()
        assert recargado.scenes[0].paragraphs == parse(_raw()).scenes[0].paragraphs


def test_fx_survive_the_round_trip_through_the_markdown():
    """La trampa del cambio: `parse()` calcula `fx_files` desde los párrafos, así
    que si el texto se inyectara después de parsear los FX quedarían vacíos y
    desaparecerían del export sin que nada avise."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = GuionRepository(Path(tmp) / "guion.json")
        repo.save(parse(_raw()))

        recargado = GuionRepository(Path(tmp) / "guion.json")
        recargado.load()

        assert recargado.scenes[0].fx_files == {"fx_puerta": "puerta.mp3"}
        assert "[FX:" not in recargado.scenes[0].narrated_text


def test_an_inline_guion_still_loads():
    """Retrocompatibilidad: un guion sin migrar tiene que seguir funcionando."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "guion.json"
        path.write_text(json.dumps(_raw(), ensure_ascii=False), encoding="utf-8")

        repo = GuionRepository(path)
        assert repo.load() is True
        assert repo.scenes[0].paragraphs[0] == "El olor a cerveza rancia."


def test_a_missing_text_file_fails_naming_the_scene():
    """Nunca sintetizar una escena muda en silencio."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "guion.json"
        raw = _raw()
        raw["scenes"][0].pop("text")
        raw["scenes"][0]["text_file"] = "texto/escena-001.md"
        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

        try:
            GuionRepository(path).load()
            assert False, "debería haber lanzado GuionError"
        except GuionError as exc:
            assert "escena 1" in str(exc).lower() or "1" in str(exc)
            assert "escena-001.md" in str(exc)


def test_a_text_file_cannot_escape_the_session_folder():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "guion.json"
        raw = _raw()
        raw["scenes"][0].pop("text")
        raw["scenes"][0]["text_file"] = "../../secreto.md"
        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

        try:
            GuionRepository(path).load()
            assert False, "debería haber lanzado GuionError"
        except GuionError as exc:
            assert "fuera de la sesión" in str(exc)


def test_save_leaves_no_temporary_files_behind():
    """La atomicidad es del conjunto: todo a .tmp y recién después el rename."""
    with tempfile.TemporaryDirectory() as tmp:
        session = Path(tmp)
        GuionRepository(session / "guion.json").save(parse(_raw()))

        assert list(session.rglob("*.tmp")) == []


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
