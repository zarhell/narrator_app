"""
tests/test_normalizer.py — Valida transcripción → guion (RF-12, RF-16).

El modelo es un fake inyectado: los tests verifican el troceado, la continuidad
entre fragmentos, la acumulación del catálogo de sonidos, las guardas y que el
archivo original nunca se toque — no la calidad de la prosa, que depende del
modelo real.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_normalizer.py
"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.application.use_cases.normalize_transcript import (
    NormalizationTargetExists, NormalizeTranscriptUseCase,
)
from app.interface.normalize_cli import parse_source
from app.domain.guion import parse
from app.domain.ports import SceneAnalysisError, TruncatedResponseError
from app.infrastructure.transcript_normalizer import (
    _continuity,
    GUION_SCHEMA, OllamaTranscriptNormalizer, split_into_fragments,
    _MIN_SCENES_PER_CHAPTER as MIN_SCENES_PER_CHAPTER,
    _MAX_SCENES_PER_CHAPTER as MAX_SCENES_PER_CHAPTER,
)


class FakeNormalizerClient:
    """Devuelve un guion JSON y registra el contexto que recibió."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []   # (system, prompt)

    def generate(self, prompt: str, system: str, as_json: bool = True, **kwargs) -> str:
        assert as_json is True, "armar el guion pide JSON"
        self.calls.append((system, prompt))
        n = len(self.calls)
        fragment = prompt.split("guion:\n\n", 1)[-1]

        return json.dumps({
            "sounds": {f"amb_{n}": {"channel": "ambient", "hint": f"ambiente {n}"}},
            "scenes": [{
                "chapter": n,
                "chapter_title": f"CAPÍTULO {n} — Título {n}",
                "title": f"Escena {n}",
                "emotion": "misterio",
                "emotion_intensity": 0.7,
                "ambient": {"cue": f"amb_{n}", "solo_ms": 3000},
                "text": ["El aire huele a madera húmeda y se oye lluvia lejana.",
                         fragment],
            }],
        }, ensure_ascii=False)


class EmptyClient:
    def generate(self, prompt: str, system: str, as_json: bool = True, **kwargs) -> str:
        return "   "


class ShrinkingClient:
    """Simula un modelo que resume en vez de enriquecer."""

    def generate(self, prompt: str, system: str, as_json: bool = True, **kwargs) -> str:
        return json.dumps({
            "sounds": {},
            "scenes": [{"chapter": 1, "title": "Corto", "text": ["Resumen."]}],
        })


def _long_text(paragraphs: int = 6) -> str:
    return "\n\n".join(f"Párrafo {i} con bastante texto para llenar el fragmento. " * 4
                       for i in range(paragraphs))


def _normalize(client, chunk_chars=200, text=None):
    return OllamaTranscriptNormalizer(client, chunk_chars).normalize(text or _long_text())


# ── Troceado ─────────────────────────────────────────────────────────────────

def test_splits_on_single_newlines():
    """Las transcripciones reales separan párrafos con un solo \\n. Partir solo
    por \\n\\n dejaba fragmentos de ~16k caracteres, fuera del contexto útil."""
    text = "\n".join(f"Línea {i} con texto de relleno suficiente." for i in range(50))

    fragments = split_into_fragments(text, max_chars=300)

    assert len(fragments) > 5
    assert all(len(f) <= 300 for f in fragments)


def test_splits_a_paragraph_that_alone_exceeds_the_limit():
    huge = " ".join(f"Oración número {i} del párrafo enorme." for i in range(200))

    fragments = split_into_fragments(huge, max_chars=400)

    assert len(fragments) > 1
    assert all(len(f) <= 400 for f in fragments)


def test_keeps_short_text_in_one_fragment():
    assert split_into_fragments("Una sola línea corta.", 5_000) == ["Una sola línea corta."]


# ── Continuidad entre fragmentos ─────────────────────────────────────────────

def test_splits_long_text_into_several_fragments():
    client = FakeNormalizerClient()
    _, report = _normalize(client)

    assert report.fragments > 1
    assert len(client.calls) == report.fragments


def test_first_fragment_is_told_it_is_the_beginning():
    client = FakeNormalizerClient()
    _normalize(client)

    assert "comienzo de la sesión" in client.calls[0][0]


def test_later_fragments_receive_the_current_chapter_and_scene():
    """Sin esto el modelo reinicia la numeración en cada llamada."""
    client = FakeNormalizerClient()
    _normalize(client)

    second_system = client.calls[1][0]
    assert "CAPÍTULO 1 — Título 1" in second_system
    assert "Escena 1" in second_system


def test_known_sound_codes_travel_to_the_next_fragment():
    """Sin esto el ambiente de la taberna se llama distinto en cada llamada."""
    client = FakeNormalizerClient()
    _normalize(client)

    assert "amb_1" in client.calls[1][0]
    assert "ninguno todavía" in client.calls[0][0]


def test_scene_ids_are_sequential_across_fragments():
    """El modelo pierde la cuenta entre llamadas y dos escenas con el mismo id
    compartirían archivo de voz."""
    guion, _ = _normalize(FakeNormalizerClient())

    assert [s.scene_id for s in guion.scenes] == list(range(1, len(guion.scenes) + 1))


def test_chapter_never_goes_backwards_or_skips():
    """El capítulo se acepta del modelo pero acotado: avanza de a uno."""
    class JumpyClient:
        def __init__(self):
            self.chapters = iter([1, 9, 2, 3])

        def generate(self, prompt, system, as_json=True, **kwargs):
            return json.dumps({"sounds": {}, "scenes": [{
                "chapter": next(self.chapters, 1), "title": "X",
                "text": ["Un párrafo bastante largo para no marcarse como corto. " * 3],
            }]})

    guion, _ = _normalize(JumpyClient())
    numbers = [s.chapter for s in guion.scenes]

    assert numbers == sorted(numbers)
    assert all(b - a <= 1 for a, b in zip(numbers, numbers[1:]))


class EagerChapterClient:
    """Un modelo que quiere abrir un capítulo nuevo en cada escena.

    No es hipotético: es lo que hizo `qwen3:14b` sobre la sesión real — 29
    capítulos para 49 escenas, 19 de ellos con una sola.
    """

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, system, as_json=True, **kwargs):
        self.calls += 1
        return json.dumps({"sounds": {}, "scenes": [{
            "chapter": self.calls,
            "chapter_title": f"CAPÍTULO {self.calls} — inventado {self.calls}",
            "title": f"Escena {self.calls}",
            "text": ["Un párrafo bastante largo para no marcarse como corto. " * 3],
        }]})


def test_a_chapter_cannot_close_before_gathering_enough_scenes():
    """La garantía es del código, no del prompt: con 4.000 caracteres a la vista
    el modelo no puede juzgar si una escena cierra un capítulo."""
    guion, _ = _normalize(EagerChapterClient())

    por_capitulo = Counter(s.chapter for s in guion.scenes)
    assert len(guion.scenes) >= 6, "hacen falta varias escenas para que el test diga algo"
    assert min(por_capitulo.values()) >= MIN_SCENES_PER_CHAPTER or len(por_capitulo) == 1
    assert len(por_capitulo) < len(guion.scenes), "no puede haber un capítulo por escena"


class LazyChapterClient:
    """Un modelo que nunca abre capítulo nuevo.

    Tampoco es hipotético: tras endurecer el prompt contra los capítulos sueltos,
    la sesión 2 salió con **42 escenas en un único capítulo** — un mp3 de la
    sesión entera y `--capitulo N` sin nada que elegir.
    """

    def generate(self, prompt, system, as_json=True, **kwargs):
        return json.dumps({"sounds": {}, "scenes": [{
            "chapter": 1, "chapter_title": "CAPÍTULO 1 — Todo junto",
            "title": "Escena",
            "text": ["Un párrafo bastante largo para no marcarse como corto. " * 3],
        }]})


def test_a_chapter_cannot_swallow_the_whole_session():
    """El piso solo no alcanza: hace falta también un techo. Los dos límites
    existen porque el modelo ve un fragmento por vez y no puede juzgar el largo
    del conjunto."""
    guion, _ = _normalize(LazyChapterClient(), chunk_chars=120,
                          text=_long_text(30))

    por_capitulo = Counter(s.chapter for s in guion.scenes)
    assert len(guion.scenes) > MAX_SCENES_PER_CHAPTER, "el texto tiene que dar de sobra"
    assert len(por_capitulo) > 1, "una sesión entera en un capítulo no sirve"
    assert max(por_capitulo.values()) <= MAX_SCENES_PER_CHAPTER


def test_the_advice_changes_with_how_long_the_chapter_is():
    """Decirle siempre «quedate donde estás» fue lo que produjo el capítulo
    único; decirle siempre «cerrá» produce el problema opuesto."""
    corto = _continuity([{"chapter": 1, "chapter_title": "C", "title": "E"}])
    assert "recién arranca" in corto

    largo = _continuity([{"chapter": 1, "chapter_title": "C", "title": "E"}]
                        * MAX_SCENES_PER_CHAPTER)
    assert "cerralo" in largo


def test_the_chapter_title_stays_the_one_it_opened_with():
    """El modelo propone un título nuevo en cada escena; el capítulo conserva el
    suyo. Sin esto el mismo número terminaba con títulos distintos."""
    guion, _ = _normalize(EagerChapterClient())

    for chapter in guion.chapters:
        titulos = {s.chapter_title for s in chapter.scenes}
        assert len(titulos) == 1, f"capítulo {chapter.number} con títulos mezclados: {titulos}"


def test_the_model_is_told_how_many_scenes_the_chapter_has():
    """Es el dato que le faltaba para decidir si ya es hora de cerrar."""
    client = FakeNormalizerClient()
    _normalize(client)

    assert "ya lleva" in client.calls[1][0]


def test_the_schema_lets_scenes_reference_their_audio():
    """Regresión cara: un esquema sin `ambient`/`ost` no los deja libres, hace
    que el modelo **deje de emitirlos**. Medido sobre la sesión real, las 39
    escenas salieron con `ambient: null` aunque el catálogo pedía 11 ambientes,
    así que ningún .mp3 asignado habría llegado a sonar."""
    escena = GUION_SCHEMA["properties"]["scenes"]["items"]

    assert "ambient" in escena["properties"], "sin esto el audio no se referencia"
    assert "ost" in escena["properties"]
    assert "ambient" in escena["required"]
    # Mismo motivo: sin required, el capítulo cae al default genérico.
    assert "chapter_title" in escena["required"]
    # Admite null: no toda escena lleva ambiente, y la OST casi nunca.
    assert "null" in escena["properties"]["ost"]["type"]


def test_counts_chapters_scenes_and_sounds():
    guion, report = _normalize(FakeNormalizerClient())

    assert report.chapters == len(guion.chapters)
    assert report.scenes == len(guion.scenes)
    assert report.sounds == len(guion.sounds)
    assert report.chapters >= 1 and report.scenes >= 1


def test_sounds_start_unassigned():
    """El modelo pide sonidos; los .mp3 los pone después una persona."""
    guion, report = _normalize(FakeNormalizerClient())

    assert report.unassigned == report.sounds
    assert all(cue.hint for cue in guion.sounds.values())


# ── Tolerancia con la respuesta del modelo ───────────────────────────────────

def test_strips_code_fences_the_model_may_add():
    class FencedClient:
        def generate(self, prompt, system, as_json=True, **kwargs):
            payload = json.dumps({"sounds": {}, "scenes": [
                {"chapter": 1, "title": "X", "text": ["Texto enriquecido y largo."]}]})
            return f"```json\n{payload}\n```"

    guion, _ = _normalize(FencedClient(), 5_000, "Hola.")
    assert len(guion.scenes) == 1


def test_recovers_json_wrapped_in_prose():
    """Cortar el fragmento 19 de 28 por una línea de cortesía obligaría a
    rehacer los 18 anteriores."""
    class ChattyClient:
        def generate(self, prompt, system, as_json=True, **kwargs):
            payload = json.dumps({"sounds": {}, "scenes": [
                {"chapter": 1, "title": "X", "text": ["Texto enriquecido y largo."]}]})
            return f"Claro, acá va el guion:\n{payload}\nEspero que sirva."

    guion, _ = _normalize(ChattyClient(), 5_000, "Hola.")
    assert len(guion.scenes) == 1


def test_text_as_a_plain_string_is_accepted():
    """El formato pide lista de párrafos, pero un modelo chico manda un string."""
    class StringTextClient:
        def generate(self, prompt, system, as_json=True, **kwargs):
            return json.dumps({"sounds": {}, "scenes": [
                {"chapter": 1, "title": "X", "text": "Uno.\nDos."}]})

    guion, _ = _normalize(StringTextClient(), 5_000, "Hola.")
    assert guion.scenes[0].paragraphs == ["Uno.", "Dos."]


# ── Guardas ──────────────────────────────────────────────────────────────────

def test_empty_response_fails_loudly():
    try:
        _normalize(EmptyClient(), 5_000, "Texto.")
        assert False, "debería haber lanzado SceneAnalysisError"
    except SceneAnalysisError as exc:
        assert "vacío" in str(exc)


def test_invalid_json_fails_with_an_actionable_message():
    class BrokenClient:
        def generate(self, prompt, system, as_json=True, **kwargs):
            return "{esto no es json,,,"

    try:
        _normalize(BrokenClient(), 5_000, "Texto.")
        assert False, "debería haber lanzado SceneAnalysisError"
    except SceneAnalysisError as exc:
        mensaje = str(exc)
        # Lo que falta cuando esto pasa es poder mirar qué devolvió el modelo.
        assert "normalize-debug" in mensaje, "tiene que decir dónde quedó el volcado"
        assert "llm_num_predict" in mensaje or "normalize_chunk_chars" in mensaje


def test_the_raw_response_is_dumped_for_inspection():
    """Sin volcado, «JSON inválido» no deja nada que mirar: había que rehacer
    media hora de modelo para ver qué había contestado."""
    class BrokenClient:
        def generate(self, prompt, system, as_json=True, **kwargs):
            return "{esto no es json,,, y es largo para reconocerlo"

    try:
        _normalize(BrokenClient(), 5_000, "Texto.")
    except SceneAnalysisError as exc:
        ruta = Path(str(exc).split("quedó en ")[1].split(" para")[0])
        assert ruta.exists(), f"no se escribió el volcado en {ruta}"
        assert "esto no es json" in ruta.read_text(encoding="utf-8")
        ruta.unlink()


def test_a_truncated_response_says_to_ask_for_less_not_for_more():
    """Se arregla al revés que un JSON malformado: el modelo no falló, escribió
    de más para el presupuesto que le dimos. Un modelo más grande empeora."""
    class TruncatingClient:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, system, as_json=True, **kwargs):
            self.calls += 1
            raise TruncatedResponseError("llegó al tope de 4096 tokens")

    client = TruncatingClient()
    try:
        _normalize(client, 5_000, "Texto.")
        assert False, "debería haber lanzado TruncatedResponseError"
    except TruncatedResponseError as exc:
        mensaje = str(exc)
        assert "normalize_chunk_chars" in mensaje and "llm_num_predict" in mensaje
        assert "más grande" in mensaje, "tiene que desaconsejar el reflejo habitual"

    assert client.calls == 2, "reintenta una vez: el largo varía entre corridas"


def test_a_response_without_scenes_fails():
    class NoScenesClient:
        def generate(self, prompt, system, as_json=True, **kwargs):
            return json.dumps({"sounds": {}, "scenes": []})

    try:
        _normalize(NoScenesClient(), 5_000, "Texto.")
        assert False, "debería haber lanzado SceneAnalysisError"
    except SceneAnalysisError:
        pass


def test_an_empty_first_fragment_fails_fast_and_says_to_retry():
    """El `{}` intermitente de `BUG-A-04`: medido, 3 de cada 6 corridas sobre el
    mismo texto. Dos cosas importan acá. Que corte en el primer fragmento, porque
    seguir los 27 restantes para llegar al mismo error cuesta media hora. Y que
    el mensaje diga **reintentar**, que es lo que de verdad cambia el resultado:
    mandar a cambiar de modelo sería el consejo equivocado."""
    class EmptyObjectClient:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, system, as_json=True, **kwargs):
            self.calls += 1
            return "{}"

    client = EmptyObjectClient()
    try:
        _normalize(client, 200)          # el texto largo da varios fragmentos
        assert False, "debería haber lanzado SceneAnalysisError"
    except SceneAnalysisError as exc:
        mensaje = str(exc)
        assert "intermitente" in mensaje and "Volvé a intentar" in mensaje
        assert "normalize_chunk_chars" in mensaje

    assert client.calls == 1, "no debe seguir gastando llamadas del modelo"


def test_fragment_retries_on_failure_and_succeeds_on_second_attempt():
    """RF-20: si un fragmento falla, se realiza un reintento por variación de sampling."""
    class FlakyClient:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, system, as_json=True, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return "{esto no es json"
            return json.dumps({
                "sounds": {},
                "scenes": [{"chapter": 1, "title": "T", "text": ["Un párrafo con suficiente texto. " * 3]}],
            })

    client = FlakyClient()
    guion, report = _normalize(client, 5_000, "Texto corto.")
    assert len(guion.scenes) == 1
    assert client.calls == 2


def test_partial_save_when_later_fragment_fails_after_retries():
    """RF-20: si el fragmento 2 falla tras reintentar, se conserva lo producido en el fragmento 1."""
    class FailingSecondFragmentClient:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, system, as_json=True, **kwargs):
            self.calls += 1
            if "Párrafo 0" in prompt:
                return json.dumps({
                    "sounds": {},
                    "scenes": [{"chapter": 1, "title": "Sc 1", "text": ["Párrafo 0 con texto suficiente." * 3]}],
                })
            return "{invalid json"

    client = FailingSecondFragmentClient()
    guion, report = _normalize(client, 200, _long_text(4))

    assert report.failed_fragment is not None
    assert report.completed_fragments >= 1
    assert len(guion.scenes) >= 1


def test_flags_fragments_that_came_back_shorter():
    """Enriquecer debe agregar texto; si sale más corto, el modelo resumió."""
    _, report = _normalize(ShrinkingClient(), 5_000, _long_text(2))
    assert report.shrunk


def test_normalizer_passes_guion_schema_to_client():
    """Garantiza que se pase `schema=GUION_SCHEMA` al generador para evitar
    respuestas vacías `{}` (BUG-A-04)."""
    class SchemaCapturingClient:
        def __init__(self):
            self.received_schema = None

        def generate(self, prompt: str, system: str, as_json: bool = True, schema: dict | None = None) -> str:
            self.received_schema = schema
            return json.dumps({
                "sounds": {},
                "scenes": [{"chapter": 1, "title": "T", "text": ["Un párrafo con suficiente texto. " * 3]}],
            })

    client = SchemaCapturingClient()
    _normalize(client, 5_000, "Texto corto.")
    assert client.received_schema == GUION_SCHEMA


# ── Argumentos de la línea de comandos ───────────────────────────────────────

def test_an_unquoted_path_with_spaces_is_rejoined():
    """Las transcripciones se llaman «sesion dnd 2.txt» y en PowerShell una ruta
    sin comillas llega partida. Antes se usaba solo el primer pedazo y el error
    decía que no existía «context\\text\\sesion»."""
    assert parse_source([r"context\text\sesion", "dnd", "1.txt"]) == \
        r"context\text\sesion dnd 1.txt"


def test_a_quoted_path_is_untouched():
    assert parse_source([r"context\text\sesion dnd 1.txt"]) == r"context\text\sesion dnd 1.txt"


def test_without_arguments_it_falls_back_to_the_config():
    assert parse_source([]) == ""


# ── Escritura del archivo ────────────────────────────────────────────────────

def test_writes_a_new_file_and_leaves_the_original_untouched():
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "sesion dnd 2.txt"
        original = _long_text(3)
        source.write_text(original, encoding="utf-8")

        use_case = NormalizeTranscriptUseCase(
            OllamaTranscriptNormalizer(FakeNormalizerClient(), 5_000))
        result = use_case.execute(source, Path(tmp) / "sessions")

        assert result.target.exists()
        assert result.target != source
        assert source.read_text(encoding="utf-8") == original   # intacto

        guion = parse(json.loads(result.target.read_text(encoding="utf-8")))
        assert guion.scenes and guion.session == "sesion-dnd-2"


def test_target_is_a_session_folder_ready_for_the_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "Sesion DnD 2.txt"
        source.write_text("Texto.", encoding="utf-8")

        use_case = NormalizeTranscriptUseCase(
            OllamaTranscriptNormalizer(FakeNormalizerClient(), 5_000))
        result = use_case.execute(source, Path(tmp) / "sessions")

        # <output>/<slug>/guion.json — lo que `python narrator.py <slug>` espera
        assert result.target.parent.name == "sesion-dnd-2"
        assert result.target.name == "guion.json"


def test_does_not_overwrite_an_existing_target():
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "sesion.txt"
        source.write_text("Texto.", encoding="utf-8")
        use_case = NormalizeTranscriptUseCase(
            OllamaTranscriptNormalizer(FakeNormalizerClient(), 5_000))

        use_case.execute(source, Path(tmp) / "sessions")
        try:
            use_case.execute(source, Path(tmp) / "sessions")
            assert False, "debería haber lanzado NormalizationTargetExists"
        except NormalizationTargetExists:
            pass


def test_missing_source_fails_before_calling_the_model():
    use_case = NormalizeTranscriptUseCase(
        OllamaTranscriptNormalizer(FakeNormalizerClient(), 5_000))
    try:
        use_case.execute(Path("no_existe_jamas.txt"), Path("sessions"))
        assert False, "debería haber lanzado FileNotFoundError"
    except FileNotFoundError:
        pass


def test_reads_cp1252_source():
    """El crudo exportado en Windows viene en cp1252."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "windows.txt"
        source.write_text("La mañana comenzó despacio.", encoding="cp1252")

        client = FakeNormalizerClient()
        NormalizeTranscriptUseCase(
            OllamaTranscriptNormalizer(client, 5_000)
        ).execute(source, Path(tmp) / "sessions")

        assert "mañana comenzó" in client.calls[0][1]   # llegó bien al modelo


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
