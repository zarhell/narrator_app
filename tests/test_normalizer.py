"""
tests/test_normalizer.py — Valida la normalización + enriquecido (RF-12).

Ollama es un fake inyectado: los tests verifican el troceado, la continuidad
entre fragmentos, las guardas y que el archivo original nunca se toque — no la
calidad de la prosa, que depende del modelo real.

Ejecutar:  python -m pytest tests/  (o)  python tests/test_normalizer.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.application.use_cases.normalize_transcript import (
    NormalizationTargetExists, NormalizeTranscriptUseCase,
)
from app.domain.ports import SceneAnalysisError
from app.infrastructure.transcript_normalizer import (
    OllamaTranscriptNormalizer, split_into_fragments,
)


class FakeNormalizerClient:
    """Devuelve Markdown estructurado y registra el contexto que recibió."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []   # (system, prompt)

    def generate(self, prompt: str, system: str, as_json: bool = True) -> str:
        assert as_json is False, "normalizar pide Markdown, no JSON"
        self.calls.append((system, prompt))
        n = len(self.calls)
        return (f"## CAPÍTULO {n} — Título {n}\n\n"
                f"### ESCENA — Escena {n}\n\n"
                f"El aire huele a madera húmeda y se oye lluvia lejana.\n\n"
                f"{prompt}")


class EmptyClient:
    def generate(self, prompt: str, system: str, as_json: bool = True) -> str:
        return "   "


class ShrinkingClient:
    """Simula un modelo que resume en vez de enriquecer."""

    def generate(self, prompt: str, system: str, as_json: bool = True) -> str:
        return "## CAPÍTULO 1 — Corto\n\nResumen."


def _long_text(paragraphs: int = 6) -> str:
    return "\n\n".join(f"Párrafo {i} con bastante texto para llenar el fragmento. " * 4
                       for i in range(paragraphs))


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


# ── Continuidad ──────────────────────────────────────────────────────────────

def test_splits_long_text_into_several_fragments():
    client = FakeNormalizerClient()
    normalizer = OllamaTranscriptNormalizer(client, chunk_chars=200)

    _, report = normalizer.normalize(_long_text())

    assert report.fragments > 1
    assert len(client.calls) == report.fragments


def test_first_fragment_is_told_it_is_the_beginning():
    client = FakeNormalizerClient()
    OllamaTranscriptNormalizer(client, chunk_chars=200).normalize(_long_text())

    first_system = client.calls[0][0]
    assert "comienzo de la sesión" in first_system


def test_later_fragments_receive_the_current_chapter():
    """Sin esto el modelo reinicia la numeración en cada llamada."""
    client = FakeNormalizerClient()
    OllamaTranscriptNormalizer(client, chunk_chars=200).normalize(_long_text())

    second_system = client.calls[1][0]
    assert "CAPÍTULO 1 — Título 1" in second_system
    assert "Escena 1" in second_system


def test_counts_chapters_and_scenes_of_the_result():
    client = FakeNormalizerClient()
    normalizer = OllamaTranscriptNormalizer(client, chunk_chars=200)

    result, report = normalizer.normalize(_long_text())

    assert report.chapters == result.count("## CAPÍTULO")
    assert report.scenes == result.count("### ESCENA")
    assert report.chapters >= 1 and report.scenes >= 1


def test_strips_code_fences_the_model_may_add():
    class FencedClient:
        def generate(self, prompt, system, as_json=True):
            return "```markdown\n## CAPÍTULO 1 — X\n\nTexto enriquecido y largo.\n```"

    result, _ = OllamaTranscriptNormalizer(FencedClient(), 5_000).normalize("Hola.")
    assert "```" not in result


# ── Guardas ──────────────────────────────────────────────────────────────────

def test_empty_response_fails_loudly():
    try:
        OllamaTranscriptNormalizer(EmptyClient(), 5_000).normalize("Texto.")
        assert False, "debería haber lanzado SceneAnalysisError"
    except SceneAnalysisError as exc:
        assert "vacío" in str(exc)


def test_flags_fragments_that_came_back_shorter():
    """Enriquecer debe agregar texto; si sale más corto, el modelo resumió."""
    _, report = OllamaTranscriptNormalizer(ShrinkingClient(), 5_000).normalize(_long_text(2))
    assert report.shrunk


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
        assert "## CAPÍTULO" in result.target.read_text(encoding="utf-8")


def test_target_is_a_session_folder_ready_for_the_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "Sesion DnD 2.txt"
        source.write_text("Texto.", encoding="utf-8")

        use_case = NormalizeTranscriptUseCase(
            OllamaTranscriptNormalizer(FakeNormalizerClient(), 5_000))
        result = use_case.execute(source, Path(tmp) / "sessions")

        # <output>/<slug>/<slug>.md — el único .md de su carpeta, como pide Session
        assert result.target.parent.name == "sesion-dnd-2"
        assert result.target.name == "sesion-dnd-2.md"
        assert list(result.target.parent.glob("*.md")) == [result.target]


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
