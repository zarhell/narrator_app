"""
cli.py — Interfaz no interactiva: solo presentación.

No decide nada del flujo: llama al facade por cada sesión y traduce sus
callbacks a salida por consola. Sin menús ni prompts.

    python narrator.py                        → procesa todas las sesiones
    python narrator.py 01-la-caida            → procesa solo esa
    python narrator.py 01-la-caida --capitulo 3   → solo ese capítulo
    python narrator.py 01-la-caida --capitulo 0   → todos los capítulos
    python narrator.py 01-la-caida --escena 5     → solo esa escena, ya mezclada
"""
import argparse
import shutil
import sys

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from ..application.narrator_service import NarratorService
from ..application.use_cases.build_audiobook import AudiobookReport, MissingGuionError
from ..domain.guion import GuionError
from ..domain.ports import ChapterNotFoundError, SceneNotFoundError
from ..infrastructure.chapter_exporter import ChapterExportError
from ..infrastructure.config import SESSIONS_DIR, load_config
from ..infrastructure.local_tts import check_voice_reference
from ..infrastructure.sessions import Session, SessionError, discover_sessions, find_session

console = Console()

HEADER = """[bold gold1]
 ░█▄░█░█▀▀▒█▀▄░█▀▄░█▒▄▀▄░█▀▄░█▀█░█▀▄
 ░█▒▀█▒▄▄▀░█▀▄▒█▀▄▒█░█▀█▒█▀▄▒█ █░█▀▄
 ░▀░░▀░▀▀▀░▀░▀░▀░▀░▀░▀░▀░▀░▀░▀▀▀░▀░▀
 [dim]Narrador Cinematográfico — genera el audiolibro por capítulos[/dim]
[/bold gold1]"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="narrator.py",
        description="Genera el audiolibro de una sesión a partir de su guion.json.")
    parser.add_argument("session", nargs="?",
                        help="nombre de la carpeta en sessions/ (por defecto, todas)")

    # Excluyentes: uno pide el audiolibro y el otro solo una voz de prueba.
    alcance = parser.add_mutually_exclusive_group()
    alcance.add_argument("--capitulo", "-c", type=int, default=0,
                         help="exportar solo este capítulo; 0 = todos (default)")
    alcance.add_argument("--escena", "-e", type=int, default=0,
                         help="sintetizar y mezclar solo esta escena, para "
                              "escucharla sin rehacer el capítulo")

    parser.add_argument("--rapido", "-r", action="store_true",
                        help="con --escena: reusar la voz ya sintetizada y "
                             "volver a mezclar nomás (no toca la GPU)")
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    """Punto de entrada. Devuelve el código de salida del proceso."""
    try:
        return _run(parse_args(argv))
    except KeyboardInterrupt:
        # Cortar a mitad de una sesión es parte del flujo normal: las voces ya
        # sintetizadas se reutilizan al volver.
        console.print()
        console.print(Panel(
            "Las voces ya sintetizadas quedaron guardadas.\n"
            "[dim]Volvé a correr el mismo comando para seguir donde quedaste.[/dim]",
            title="[yellow]Interrumpido[/yellow]", border_style="yellow"))
        return 130


def _run(args: argparse.Namespace) -> int:
    """El pipeline propiamente dicho, una sesión por vez."""
    console.print(HEADER)
    console.print(Rule(style="gold1"))

    cfg = load_config()
    if not _check_ffmpeg():
        return 1

    try:
        sessions = [find_session(args.session)] if args.session else discover_sessions()
    except SessionError as exc:
        _fail("Sesión inválida", str(exc))
        return 1

    if not sessions:
        _no_sessions()
        return 1

    if args.escena:
        return _preview(cfg, sessions, args.escena, args.rapido)

    if args.rapido:
        # Silencioso sería peor que un error: `--capitulo` ya reusa las voces
        # que existan, así que quien escribe esto espera algo que no va a pasar.
        _fail("--rapido solo aplica a --escena",
              "Reusar la voz ya sintetizada es lo que hace [bold]--capitulo[/bold] "
              "de por sí: solo sintetiza las escenas que falten.\n\n"
              "[dim]--rapido existe porque --escena, al revés, re-sintetiza "
              "siempre.[/dim]")
        return 1

    reports: list[AudiobookReport] = []
    for session in sessions:
        report = _process(cfg, session, args.capitulo)
        if report is None:
            return 1
        reports.append(report)

    _print_totals(reports)
    return 0 if all(r.ok for r in reports) else 1


# ── Una escena suelta (ciclo corto de la voz) ─────────────────────────────────

def _preview(cfg, sessions: list[Session], scene_id: int,
             rapido: bool = False) -> int:
    """Sintetiza y mezcla una escena, y termina. No exporta ningún capítulo.

    Con `rapido`, reusa la voz que ya esté: es el ciclo para probar sonidos,
    donde volver a pasar por la GPU no cambia nada de lo que se está comparando.
    """
    if len(sessions) > 1:
        _fail("Falta decir de qué sesión",
              f"--escena {scene_id} trabaja sobre una sola sesión, y hay "
              f"{len(sessions)}.\n\n"
              f"[dim]Nombrala:[/dim]\n"
              f"  python narrator.py {sessions[0].name} --escena {scene_id}")
        return 1

    session = sessions[0]
    console.print()
    console.print(Rule(f"[bold cyan]{session.name}[/bold cyan]", style="cyan"))

    service = NarratorService.build(cfg, session)
    # Con --rapido la falta de motor no es fatal: si la voz ya está, la GPU no
    # hace falta y ese es justamente el caso de uso. Si no está, la síntesis
    # falla sola y el reporte lo dice.
    if not _check_engines(cfg, service, fatal=not rapido) and not rapido:
        return 1

    try:
        report = service.preview_scene(scene_id, force=not rapido)
    except MissingGuionError as exc:
        _fail("Falta el guion", str(exc))
        return 1
    except SceneNotFoundError as exc:
        _fail("Escena inexistente", str(exc))
        return 1
    except GuionError as exc:
        _fail("El guion está mal formado", str(exc))
        return 1

    _print_preview(report, session)
    return 0 if report.ok else 1


def _print_preview(report, session: Session) -> None:
    scene = report.scene
    if not report.ok:
        _fail(f"No se pudo sintetizar la escena {scene.scene_id}",
              report.result.error or "sin detalle")
        return

    texto = scene.narrated_text.strip().replace("\n", " ")
    escuchable = report.mixed_path or report.result.output_path

    voz = ("voz reusada del mp3 anterior" if report.reused_voice
           else f"motor: {report.result.engine_used}")

    lines = [
        f"[bold]{scene.title}[/bold]  [dim]· capítulo {scene.chapter} · "
        f"{scene.emotion} {scene.emotion_intensity:g}[/dim]",
        f"[dim]{voz} · {_duration(escuchable)}[/dim]",
        "",
        f"[dim]«{texto[:160]}…»[/dim]",
        "",
    ]
    lines += _preview_sounds(report)
    lines.append("")
    lines.append(f"[bold]{escuchable}[/bold]")
    if report.mixed_path:
        lines.append(f"[dim]voz sola: {report.result.output_path}[/dim]")

    subtitulo = ("[dim]solo se re-mezcló; los capítulos no se tocaron[/dim]"
                 if report.reused_voice else
                 "[dim]se re-sintetizó la voz; los capítulos no se tocaron[/dim]")

    console.print(Panel("\n".join(lines),
                        title=f"[bold gold1]Escena {scene.scene_id}[/bold gold1]",
                        subtitle=subtitulo,
                        border_style="gold1"))


def _preview_sounds(report) -> list[str]:
    """Qué entró en la mezcla. Sin esto, una escena a la que le falta el `.mp3`
    suena igual que una sin sonidos y no hay forma de distinguirlas."""
    if report.mixed_path is None:
        return ["[dim]voz sola (sin mezcla)[/dim]"]

    if report.silent:
        return ["[yellow]Sin sonidos:[/yellow] [dim]la escena no tiene ambiente, "
                "OST ni FX asignados en el guion — la mezcla es la voz sola[/dim]"]

    return ["[green]Mezclado con:[/green]"] + [f"  [dim]· {s}[/dim]"
                                               for s in report.sounds]


def _duration(path) -> str:
    try:
        from pydub import AudioSegment
        seconds = len(AudioSegment.from_file(path)) / 1000
    except Exception:
        return "duración desconocida"
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


# ── Proceso de una sesión ─────────────────────────────────────────────────────

def _process(cfg, session: Session, chapter: int | None) -> AudiobookReport | None:
    console.print()
    console.print(Rule(f"[bold cyan]{session.name}[/bold cyan]", style="cyan"))

    service = NarratorService.build(cfg, session)
    if not _check_engines(cfg, service):
        return None

    try:
        report = service.build_audiobook(
            on_step=lambda message: console.print(f"[cyan]›[/cyan] {message}"),
            on_scene=_print_scene,
            chapter=chapter,
        )
    except MissingGuionError as exc:
        _fail("Falta el guion", str(exc))
        return None
    except ChapterNotFoundError as exc:
        _fail("Capítulo inexistente", str(exc))
        return None
    except GuionError as exc:
        _fail("El guion está mal formado", str(exc))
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


def _check_engines(cfg, service: NarratorService, fatal: bool = True) -> bool:
    engines = service.engine_availability()
    if not any(engines.values()):
        if not fatal:
            # Con --rapido no se sintetiza nada: avisar en rojo que falta un
            # motor sería alarmar por algo que no se va a usar.
            console.print("  [dim]sin motor TTS: se reusa la voz ya "
                          "sintetizada[/dim]")
            return False
        _fail("Sin motor TTS disponible",
              "No se detectó IndexTTS2, Qwen3 ni DIA.\n"
              "Revisá las rutas de modelos en config.json "
              "(indextts2_repo / qwen3_repo) o instalá un motor.")
        return False

    active = ", ".join(name for name, ok in engines.items() if ok)
    console.print(f"  [dim]TTS disponible: {active} | motor: {cfg.tts_engine}[/dim]")

    for aviso in check_voice_reference(cfg.qwen3_ref_audio, cfg.qwen3_ref_text):
        console.print(Panel(aviso, title="[yellow]Voz de referencia[/yellow]",
                            border_style="yellow"))
    return True


def _no_sessions() -> None:
    _fail("No hay sesiones para procesar",
          f"Las sesiones viven en [bold]{SESSIONS_DIR}[/bold] y las crea el "
          f"normalizador.\n\n"
          f"[dim]Generá una con:[/dim]\n"
          f"  python normalizar.py \"context/text/sesion dnd 2.txt\"\n\n"
          f"[dim]Eso deja sessions/<nombre>/guion.json y después el audio va "
          f"a output/<nombre>/[/dim]")


def _print_scene(scene, ok: bool) -> None:
    mark = "[green]✓[/green]" if ok else "[red]✗[/red]"
    console.print(f"    {mark} escena {scene.scene_id:>3} · {scene.title[:48]}")


def _print_summary(report: AudiobookReport, session: Session) -> None:
    for warning in report.warnings:
        console.print(Panel(warning, title="[yellow]Aviso[/yellow]",
                            border_style="yellow"))

    if report.missing_audio:
        console.print(Panel(
            "\n".join(report.missing_audio),
            title="[yellow]Audio sin asignar[/yellow]",
            subtitle="[dim]poné el .mp3 en sounds/ y su nombre en el guion · "
                     "«≥» es el largo que evita repetir la pista[/dim]",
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
    sys.exit(run())
