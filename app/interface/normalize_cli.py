"""
normalize_cli.py — Interfaz del normalizador (RF-12, RF-16).

Solo presentación: lee la config, corre el caso de uso y muestra el avance.
"""
import argparse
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


def parse_source(argv: list[str] | None = None) -> str:
    """La ruta del texto crudo, tolerando que venga sin comillas.

    En PowerShell una ruta con espacios sin entrecomillar llega partida en
    varios argumentos, y leer solo el primero daba «no existe
    context\\text\\sesion». Como el único posicional es una ruta, juntarlos con
    espacios es inequívoco.
    """
    parser = argparse.ArgumentParser(
        prog="normalizar.py",
        description="Convierte una transcripción cruda en el guion.json de una sesión.")
    parser.add_argument("source", nargs="*",
                        help="ruta del .txt/.md crudo (por defecto, normalize_input)")
    return " ".join(parser.parse_args(argv).source).strip()


def run(argv: list[str] | None = None) -> int:
    console.print(Rule("[bold gold1]Transcripción → guion[/bold gold1]", style="gold1"))

    source_override = parse_source(argv)
    cfg = load_config()
    if not source_override and not cfg.normalize_input:
        _fail("Falta indicar qué normalizar",
              f"Poné la ruta del .txt/.md crudo en [bold]normalize_input[/bold] "
              f"dentro de {CONFIG_FILE},\no pasala como argumento:\n\n"
              f"  python normalizar.py \"context/text/sesion dnd 2.txt\"")
        return 1

    source = Path(source_override or cfg.normalize_input)

    # Si el modelo falta, mejor saberlo ahora que a mitad de los 28 fragmentos.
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
        task = progress.add_task("Armando el guion...", total=1)

        def on_progress(done: int, total: int) -> None:
            progress.update(task, completed=done, total=total,
                            description=f"[cyan]fragmento {done}/{total}[/cyan]")

        return use_case.execute(source, Path(cfg.normalize_output_dir), on_progress)


def _print_summary(result) -> None:
    report = result.report
    lines = [
        f"Fragmentos procesados: {report.fragments}",
        f"Capítulos            : {report.chapters}",
        f"Escenas              : {report.scenes}",
        f"Sonidos pedidos      : {report.sounds}",
        "",
        f"[bold]{result.target}[/bold]",
        "",
        "[dim]El original quedó intacto. Leé el guion antes de sintetizar:[/dim]",
        "[dim]las descripciones de ambiente las inventó el modelo y el narrador[/dim]",
        "[dim]las va a leer en voz alta.[/dim]",
    ]
    console.print(Panel("\n".join(lines), title="[bold gold1]Listo[/bold gold1]",
                        border_style="gold1"))

    if report.unassigned:
        console.print(Panel(
            f"{report.unassigned} de {report.sounds} sonidos todavía no tienen .mp3.\n\n"
            f"[dim]Abrí el guion, mirá el 'hint' de cada código en \"sounds\", poné el "
            f"archivo en sounds/ambient|ost|fx/ y escribí su nombre en \"file\".[/dim]",
            title="[yellow]Audio por asignar[/yellow]", border_style="yellow"))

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
    sys.exit(run(sys.argv[1:]))
