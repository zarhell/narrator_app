"""
cli.py — Interfaz no interactiva: corre el pipeline y muestra el avance.

Capa de interfaz (Clean Architecture): solo presentación. No decide nada del
flujo — llama a `NarratorService.build_audiobook()` por cada sesión y traduce
sus callbacks a salida por consola. Sin menús ni prompts: se ejecuta y termina.

    python narrator.py                  → procesa todas las sesiones
    python narrator.py 01-la-caida      → procesa solo esa
"""
import shutil
import sys

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from ..application.narrator_service import NarratorService
from ..application.use_cases.build_audiobook import AudiobookReport, MissingTranscriptError
from ..domain.ports import SceneAnalysisError
from ..infrastructure.chapter_exporter import ChapterExportError
from ..infrastructure.config import SESSIONS_DIR, load_config
from ..infrastructure.llm import llm_status
from ..infrastructure.sessions import Session, SessionError, discover_sessions, find_session

console = Console()

HEADER = """[bold gold1]
 ░█▄░█░█▀▀▒█▀▄░█▀▄░█▒▄▀▄░█▀▄░█▀█░█▀▄
 ░█▒▀█▒▄▄▀░█▀▄▒█▀▄▒█░█▀█▒█▀▄▒█ █░█▀▄
 ░▀░░▀░▀▀▀░▀░▀░▀░▀░▀░▀░▀░▀░▀░▀▀▀░▀░▀
 [dim]Narrador Cinematográfico — genera el audiolibro por capítulos[/dim]
[/bold gold1]"""


def run(session_name: str | None = None) -> int:
    """Punto de entrada. Devuelve el código de salida del proceso."""
    console.print(HEADER)
    console.print(Rule(style="gold1"))

    cfg = load_config()
    if not _check_ffmpeg():
        return 1

    try:
        sessions = [find_session(session_name)] if session_name else discover_sessions()
    except SessionError as exc:
        _fail("Sesión inválida", str(exc))
        return 1

    if not sessions:
        _no_sessions()
        return 1

    reports: list[AudiobookReport] = []
    for session in sessions:
        report = _process(cfg, session)
        if report is None:
            return 1
        reports.append(report)

    _print_totals(reports)
    return 0 if all(r.ok for r in reports) else 1


# ── Proceso de una sesión ─────────────────────────────────────────────────────

def _process(cfg, session: Session) -> AudiobookReport | None:
    console.print()
    console.print(Rule(f"[bold cyan]{session.name}[/bold cyan]", style="cyan"))

    try:
        service = NarratorService.build(cfg, session)
    except SessionError as exc:
        _fail(f"Sesión '{session.name}' inválida", str(exc))
        return None

    if not _check_llm(cfg, session) or not _check_engines(cfg, service):
        return None

    try:
        report = service.build_audiobook(
            on_step=lambda message: console.print(f"[cyan]›[/cyan] {message}"),
            on_scene=_print_scene,
        )
    except MissingTranscriptError as exc:
        _fail("Falta la transcripción", str(exc))
        return None
    except SceneAnalysisError as exc:
        status = llm_status(cfg)
        _fail("No se pudo analizar el texto",
              f"{exc}\n\n[dim]{status.fix or status.detail}[/dim]")
        return None
    except ChapterExportError as exc:
        _fail("No se pudo exportar el capítulo", str(exc))
        return None

    _print_summary(report, session)
    return report


# ── Salida ────────────────────────────────────────────────────────────────────

def _check_ffmpeg() -> bool:
    if shutil.which("ffmpeg"):
        return True
    _fail("Falta ffmpeg",
          "Se usa para mezclar y exportar el audio.\n"
          "Instalalo desde https://ffmpeg.org/download.html y agregalo al PATH.\n"
          "[dim]Si lo instalaste recién, reabrí la terminal.[/dim]")
    return False


def _check_llm(cfg, session: Session) -> bool:
    """El modelo de lenguaje solo hace falta para generar el scene_map.json.

    Con el mapa ya hecho, la sesión se sintetiza y exporta sin tocar el LLM, así
    que no tiene sentido bloquear: se avisa y se sigue.
    """
    status = llm_status(cfg)
    if status.ready:
        console.print(f"  [dim]LLM: {status.detail}[/dim]")
        return True

    if session.scene_map.exists():
        console.print(f"  [dim]LLM no disponible ({status.detail}) — no hace "
                      f"falta: {session.scene_map.name} ya existe[/dim]")
        return True

    _fail("Sin modelo de lenguaje",
          f"{status.detail}\n\nHace falta para analizar {session.transcript.name} "
          f"y generar {session.scene_map.name}.\n\n{status.fix}")
    return False


def _check_engines(cfg, service: NarratorService) -> bool:
    engines = service.engine_availability()
    if not any(engines.values()):
        _fail("Sin motor TTS disponible",
              "No se detectó IndexTTS2, Qwen3 ni DIA.\n"
              "Revisá las rutas de modelos en config.json "
              "(indextts2_repo / qwen3_repo) o instalá un motor.")
        return False

    active = ", ".join(name for name, ok in engines.items() if ok)
    console.print(f"  [dim]TTS disponible: {active} | motor: {cfg.tts_engine}[/dim]")
    return True


def _no_sessions() -> None:
    _fail("No hay sesiones para procesar",
          f"Creá una carpeta dentro de [bold]{SESSIONS_DIR}[/bold] y poné adentro "
          f"el .md/.txt de la sesión.\n\n"
          f"[dim]Por ejemplo:[/dim]\n"
          f"  sessions/01-la-caida/sesion.md\n\n"
          f"[dim]Al correr, se genera ahí mismo el scene_map.json y el audio "
          f"va a output/01-la-caida/[/dim]")


def _print_scene(scene, ok: bool) -> None:
    mark = "[green]✓[/green]" if ok else "[red]✗[/red]"
    console.print(f"    {mark} escena {scene.scene_id:>3} · {scene.title[:48]}")


def _print_summary(report: AudiobookReport, session: Session) -> None:
    for warning in report.warnings:
        console.print(Panel(warning, title="[yellow]Estructura del texto[/yellow]",
                            border_style="yellow"))

    if report.missing_audio:
        console.print(Panel(
            "\n".join(report.missing_audio),
            title="[yellow]Audio manual faltante[/yellow]",
            subtitle="[dim]esas escenas se exportan sin ese track[/dim]",
            border_style="yellow",
        ))

    if report.failed_scenes:
        console.print(Panel(
            "\n".join(report.failed_scenes),
            title="[red]Escenas que fallaron[/red]",
            subtitle="[dim]el export se omitió: primero resolvé esto[/dim]",
            border_style="red",
        ))
        return

    lines = [f"Voces sintetizadas  : {report.synthesized}"]
    if report.reused_voices:
        lines.append(f"Voces reutilizadas  : {report.reused_voices}")
    if report.analyzed_scenes:
        lines.append(f"Escenas analizadas  : {report.analyzed_scenes}")
    lines.append(f"Capítulos exportados: {len(report.exported)}")
    lines.append("")
    lines.append(f"[bold]{session.chapters_dir}[/bold]")
    for path in report.exported:
        lines.append(f"  • {path.name}")

    console.print(Panel("\n".join(lines),
                        title=f"[bold gold1]{session.name}[/bold gold1]",
                        border_style="gold1"))


def _print_totals(reports: list[AudiobookReport]) -> None:
    if len(reports) < 2:
        return
    chapters = sum(len(r.exported) for r in reports)
    voices = sum(r.synthesized for r in reports)
    console.print()
    console.print(Panel(
        f"{len(reports)} sesiones · {voices} voces nuevas · {chapters} capítulos exportados",
        title="[bold gold1]Total[/bold gold1]", border_style="gold1"))


def _fail(title: str, detail: str) -> None:
    console.print(Panel(detail, title=f"[red]{title}[/red]", border_style="red"))


if __name__ == "__main__":
    sys.exit(run(sys.argv[1] if len(sys.argv) > 1 else None))
