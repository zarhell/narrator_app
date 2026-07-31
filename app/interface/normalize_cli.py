"""
normalize_cli.py — Interfaz del normalizador de transcripciones (RF-12).

Capa de interfaz: solo presentación. Lee la config, corre
`NormalizeTranscriptUseCase` y muestra el avance. No decide nada del flujo.
"""
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.rule import Rule

from ..application.use_cases.normalize_transcript import (
    NormalizationTargetExists, NormalizeTranscriptUseCase,
)
from ..domain.ports import SceneAnalysisError
from ..infrastructure.config import CONFIG_FILE, load_config
from ..infrastructure.llm import build_text_generator, llm_status
from ..infrastructure.transcript_normalizer import OllamaTranscriptNormalizer

console = Console()


def run(source_override: str | None = None) -> int:
    console.print(Rule("[bold gold1]Normalizar y enriquecer transcripción[/bold gold1]",
                       style="gold1"))

    cfg = load_config()
    source = Path(source_override or cfg.normalize_input)
    if not source_override and not cfg.normalize_input:
        _fail("Falta indicar qué normalizar",
              f"Poné la ruta del .txt/.md crudo en [bold]normalize_input[/bold] "
              f"dentro de {CONFIG_FILE},\no pasala como argumento:\n\n"
              f"  python normalizar.py \"context/text/sesion dnd 2.txt\"")
        return 1

    # Normalizar siempre necesita el modelo: si falta, mejor saberlo ahora que
    # a mitad de los 28 fragmentos.
    status = llm_status(cfg, normalization=True)
    if not status.ready:
        _fail("Sin modelo de lenguaje", f"{status.detail}\n\n{status.fix}")
        return 1

    normalizer = OllamaTranscriptNormalizer(
        build_text_generator(cfg, timeout_s=600.0, normalization=True),
        cfg.normalize_chunk_chars,
    )

    console.print(f"  [dim]origen : {source}[/dim]")
    console.print(f"  [dim]modelo : {status.detail}[/dim]")
    console.print(f"  [dim]destino: {cfg.normalize_output_dir}[/dim]\n")

    try:
        result = _execute(NormalizeTranscriptUseCase(normalizer), source, cfg)
    except FileNotFoundError as exc:
        _fail("No se encontró el archivo", str(exc))
        return 1
    except NormalizationTargetExists as exc:
        _fail("El destino ya existe", str(exc))
        return 1
    except SceneAnalysisError as exc:
        _fail("El modelo falló", f"{exc}\n\n[dim]{status.fix or status.detail}[/dim]")
        return 1

    _print_summary(result)
    return 0


def _execute(use_case: NormalizeTranscriptUseCase, source: Path, cfg):
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                  BarColumn(), TextColumn("{task.completed}/{task.total}"),
                  TimeElapsedColumn(), console=console) as progress:
        task = progress.add_task("Normalizando...", total=1)

        def on_progress(done: int, total: int) -> None:
            progress.update(task, completed=done, total=total,
                            description=f"[cyan]fragmento {done}/{total}[/cyan]")

        return use_case.execute(source, Path(cfg.normalize_output_dir), on_progress)


def _print_summary(result) -> None:
    report = result.report
    lines = [
        f"Fragmentos procesados: {report.fragments}",
        f"Capítulos detectados : {report.chapters}",
        f"Escenas detectadas   : {report.scenes}",
        "",
        f"[bold]{result.target}[/bold]",
        "",
        "[dim]El original quedó intacto. Leé el resultado antes de sintetizar:[/dim]",
        "[dim]las descripciones de ambiente las inventó el modelo y el narrador[/dim]",
        "[dim]las va a leer en voz alta.[/dim]",
    ]
    console.print(Panel("\n".join(lines), title="[bold gold1]Listo[/bold gold1]",
                        border_style="gold1"))

    if report.shrunk:
        console.print(Panel(
            "\n".join(report.shrunk) +
            "\n\n[dim]Salieron más cortos que el original: puede que el modelo "
            "haya resumido en vez de enriquecer. Revisá esas partes.[/dim]",
            title="[yellow]Fragmentos sospechosos[/yellow]", border_style="yellow"))

    console.print(f"\n[dim]Ya podés correr:[/dim] python narrator.py "
                  f"{result.target.parent.name}")


def _fail(title: str, detail: str) -> None:
    console.print(Panel(detail, title=f"[red]{title}[/red]", border_style="red"))


if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else None))
