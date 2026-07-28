"""
ui.py — Interfaz de terminal con Rich.

Capa de interfaz (Clean Architecture): solo presentación. Toda la lógica de
negocio vive detrás de NarratorService (Facade) — este módulo no conoce
Ollama, motores TTS, ni el formato de scene_map.json (RNF-07, UC-INT-01).
"""
import shutil
import sys
import time
from pathlib import Path

from rich.console  import Console
from rich.panel    import Panel
from rich.table    import Table
from rich.text     import Text
from rich.prompt   import Prompt, Confirm
from rich.rule     import Rule
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from ..infrastructure.chapter_exporter import ChapterExportError
from ..infrastructure.config        import (load_config, save_config, list_audio_files,
                             AMBIENT_DIR, OST_DIR, FX_DIR, BASE_DIR)
from ..infrastructure.logging_util  import set_ui_sink
from ..application.narrator_service import NarratorService
from ..infrastructure.playback_controller import AudioSource, ScenePlan
from ..domain.ports          import ChapterNotFoundError, SceneAnalysisError
from ..domain.scene_loader   import Chapter, Scene


console = Console()

EMOTION_COLORS = {
    "tensión":    "bold red",
    "misterio":   "bold magenta",
    "alegría":    "bold yellow",
    "tristeza":   "steel_blue1",
    "acción":     "bold orange1",
    "calma":      "bold green",
    "épico":      "bold gold1",
    "peligro":    "bold red1",
    "revelación": "bold cyan",
}

HEADER = """[bold gold1]
 ░█▄░█░█▀▀▒█▀▄░█▀▄░█▒▄▀▄░█▀▄░█▀█░█▀▄
 ░█▒▀█▒▄▄▀░█▀▄▒█▀▄▒█░█▀█▒█▀▄▒█ █░█▀▄
 ░▀░░▀░▀▀▀░▀░▀░▀░▀░▀░▀░▀░▀░▀░▀▀▀░▀░▀
 [dim]Narrador Cinematográfico[/dim]
[/bold gold1]"""

_AUDIO_CHANNEL_DIRS = {"ambient": AMBIENT_DIR, "ost": OST_DIR, "fx": FX_DIR}


class NarratorApp:
    def __init__(self):
        self.cfg = load_config()
        self.service = NarratorService.build(self.cfg)
        self.repository = self.service.repository

        self._scene_map_loaded = False

        self.service.playback.mpv.on_voice_end = self._on_voice_end
        self.service.playback.pygame.on_scene_end = self._on_voice_end

    # ── Ciclo principal ───────────────────────────────────────────────────────

    def run(self):
        self._print_header()
        self._check_tools()
        self._try_load_scene_map()

        while True:
            choice = self._main_menu()
            if   choice == "1": self._menu_chapters()
            elif choice == "2": self._menu_assign_audio()
            elif choice == "3": self._menu_settings()
            elif choice == "4": self._menu_synthesize()
            elif choice == "5": self._menu_volumes()
            elif choice == "6": self._menu_about()
            elif choice == "7": self._menu_analyze_text()
            elif choice == "8": self._menu_export_chapter()
            elif choice == "0": self._quit(); break

    # ── Checks de herramientas ────────────────────────────────────────────────

    def _check_tools(self):
        issues = []
        if not shutil.which("ffmpeg"):
            issues.append("[yellow]⚠ ffmpeg no encontrado en PATH[/yellow] → https://ffmpeg.org/download.html")
        if not self.service.playback.mpv.is_available():
            issues.append("[yellow]⚠ mpv no encontrado[/yellow] → https://mpv.io/installation/")

        tts = self.service.engine_availability()
        if not any(tts.values()):
            issues.append("[yellow]⚠ Sin motor TTS configurado[/yellow] → Sintetizar voz → Instalar motores locales")
        else:
            active = [name for name, ok in tts.items() if ok]
            console.print(f"  [dim]TTS: {', '.join(active)} | motor activo: {self.cfg.tts_engine}[/dim]")

        for msg in issues:
            console.print(f"  {msg}")
        if issues:
            console.print()

    def _print_header(self):
        console.clear()
        console.print(HEADER)
        console.print(Rule(style="gold1"))

    def _try_load_scene_map(self):
        path = Path(self.cfg.scene_map_path)
        if path.exists() and self.repository.load():
            self._scene_map_loaded = True
            console.print(
                f"[green]✓[/green] scene_map.json: "
                f"[bold]{len(self.repository.scenes)}[/bold] escenas / "
                f"[bold]{len(self.repository.chapters)}[/bold] capítulos"
            )

    # ── Menú principal ────────────────────────────────────────────────────────

    def _main_menu(self) -> str:
        console.print()
        table = Table(box=None, show_header=False, padding=(0, 2))
        table.add_column(style="bold cyan", no_wrap=True, width=4)
        table.add_column(style="white")

        rows = [
            ("1", "▶  Capítulos — explorar y reproducir"),
            ("2", "🔊  Asignar audio manual — ambiente / OST / FX"),
            ("3", "⚙  Configuración"),
            ("4", "🎙  Sintetizar voz"),
            ("5", "🎚  Volúmenes"),
            ("6", "ℹ  Acerca de"),
            ("7", "🤖  Analizar texto (Ollama) — genera scene_map.json"),
            ("8", "📦  Exportar capítulo — mp3 navegable"),
            ("0", "✗  Salir"),
        ]
        for k, v in rows:
            table.add_row(f"[{k}]", v)

        console.print(Panel(table, title="[bold gold1]MENÚ PRINCIPAL[/bold gold1]", border_style="gold1"))
        return Prompt.ask("[cyan]Opción[/cyan]",
                           choices=["0","1","2","3","4","5","6","7","8"], default="1")

    # ─────────────────────────────────────────────────────────────────────────
    # ASIGNAR AUDIO MANUAL (RF-03/RF-06)
    # ─────────────────────────────────────────────────────────────────────────

    def _menu_assign_audio(self):
        if not self._scene_map_loaded:
            console.print("[red]Primero carga un scene_map.json.[/red]")
            time.sleep(1.5)
            return

        while True:
            self._print_header()
            console.print(Panel(
                "[bold]Asignar audio manual[/bold]\n"
                "[dim]Coloca tus .mp3 en sounds/ambient, sounds/ost o sounds/fx "
                "y asignalos por escena.[/dim]",
                border_style="cyan"
            ))
            self._print_audio_assignments()
            console.print()
            console.print("  [1] Asignar ambiente a una escena")
            console.print("  [2] Asignar OST a una escena")
            console.print("  [3] Asignar FX a una escena")
            console.print("  [0] Volver")
            console.print()

            choice = Prompt.ask("[cyan]Opción[/cyan]", choices=["0", "1", "2", "3"])
            if choice == "0":
                return
            channel = {"1": "ambient", "2": "ost", "3": "fx"}[choice]
            self._assign_audio_for_channel(channel)

    def _print_audio_assignments(self):
        table = Table(title="[bold]Asignaciones actuales[/bold]", border_style="dim", show_lines=True)
        table.add_column("Escena",   style="bold cyan", width=6, justify="right")
        table.add_column("Título",   style="white",     width=26)
        table.add_column("Ambiente", style="green",      width=20)
        table.add_column("OST",      style="magenta",    width=20)
        table.add_column("FX",       style="yellow",     width=20)

        for scene in self.repository.scenes:
            fx = ", ".join(scene.fx_files.keys()) if scene.fx_files else "[dim]—[/dim]"
            table.add_row(
                str(scene.scene_id), scene.title[:25],
                scene.ambient_file or "[dim]—[/dim]",
                scene.ost_file or "[dim]—[/dim]",
                fx,
            )
        console.print(table)

    def _assign_audio_for_channel(self, channel: str):
        directory = _AUDIO_CHANNEL_DIRS[channel]
        available = list_audio_files(directory)
        if not available:
            console.print(f"[yellow]No hay archivos en {directory}. Coloca tus .mp3 ahí primero.[/yellow]")
            time.sleep(1.8)
            return

        console.print(f"\n[bold]Archivos disponibles en sounds/{channel}/[/bold]")
        for name in available:
            console.print(f"  • {name}")

        total = len(self.repository.scenes)
        try:
            scene_id = int(Prompt.ask(f"\nNúmero de escena (1-{total})"))
        except ValueError:
            return

        filename = Prompt.ask("Nombre del archivo")
        fx_code = ""
        if channel == "fx":
            fx_code = Prompt.ask("Código del FX", default=Path(filename).stem)

        try:
            self.service.assign_audio(scene_id, channel, filename, fx_code)
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]{exc}[/red]")
            time.sleep(1.8)
            return

        console.print(f"[green]✓ Asignado a la escena {scene_id}.[/green]")
        time.sleep(1.2)

    # ─────────────────────────────────────────────────────────────────────────
    # REPRODUCCIÓN DE CAPÍTULOS
    # ─────────────────────────────────────────────────────────────────────────

    def _menu_chapters(self):
        if not self._scene_map_loaded:
            console.print("[red]Primero carga un scene_map.json.[/red]")
            time.sleep(1.5)
            return

        while True:
            self._print_header()
            self._print_chapter_list()
            console.print()
            total  = len(self.repository.chapters)
            choice = Prompt.ask(f"[cyan]Capítulo (1-{total}) o [0] volver[/cyan]", default="0")
            if choice == "0":
                self.service.playback.stop()
                return
            try:
                chapter_number = int(choice)
            except ValueError:
                continue
            if self.repository.get_chapter(chapter_number):
                self._play_chapter(chapter_number)

    def _print_chapter_list(self):
        table = Table(title="[bold gold1]CAPÍTULOS[/bold gold1]",
                      border_style="dim", show_lines=True)
        table.add_column("#",        style="bold cyan",  width=4,  justify="right")
        table.add_column("Título",   style="bold white", width=30)
        table.add_column("Escenas",  style="dim",        width=8,  justify="center")
        table.add_column("Emoción",  style="italic",     width=12)
        table.add_column("Voz",      style="green",      width=8,  justify="center")
        table.add_column("Audio",    style="cyan",       width=8,  justify="center")

        for ch in self.repository.chapters:
            voice_ok = sum(1 for s in ch.scenes if self.service.voice_file_exists(s))
            audio_ok = sum(1 for s in ch.scenes if s.ambient_file or s.ost_file)
            em = ch.emotion_summary
            table.add_row(
                str(ch.number), ch.title[:28], str(ch.scene_count),
                Text(em, style=EMOTION_COLORS.get(em, "white")),
                f"{voice_ok}/{ch.scene_count}", f"{audio_ok}/{ch.scene_count}",
            )
        console.print(table)

    def _play_chapter(self, chapter_number: int):
        chapter  = self.service.play_chapter(chapter_number)
        playback = self.service.playback

        while playback.has_more():
            scene  = playback.current_scene
            action = self._play_scene_interactive(scene, chapter)

            if action == "next":
                playback.next_scene()
            elif action == "prev":
                playback.prev_scene()
            elif action in ("chapter", "quit"):
                playback.stop()
                if action == "quit":
                    sys.exit(0)
                return

        playback.stop()
        console.print(f"\n[bold gold1]✓ Fin: {chapter.title}[/bold gold1]")
        time.sleep(1.5)

    def _play_scene_interactive(self, scene: Scene, chapter: Chapter) -> str:
        self._print_header()
        self._print_scene_panel(scene, chapter)

        plan = self.service.playback.build_plan(scene)
        self.service.playback.play(plan)
        self._print_audio_status(plan)

        return self._scene_controls(scene, chapter)

    def _print_audio_status(self, plan: ScenePlan):
        if plan.source is AudioSource.PREMIXED:
            console.print("[dim]  ▶ Audio pre-mezclado[/dim]")
            return
        if plan.source is AudioSource.LAYERED:
            if plan.voice_path:
                console.print("[dim]  ▶ Voz local[/dim]")
            if plan.ambient_path:
                console.print(f"[dim]  🔊 Ambiente: {plan.ambient_path.name}[/dim]")
            if plan.ost_path:
                console.print(f"[dim]  🎵 OST: {plan.ost_path.name}[/dim]")
            if not (plan.voice_path or plan.ambient_path or plan.ost_path):
                console.print("[yellow]  ⚠ Sin audio para esta escena.[/yellow]")
            return
        console.print("[yellow]  ⚠ Sin audio para esta escena.[/yellow]")

    def _print_scene_panel(self, scene: Scene, chapter: Chapter):
        em_color = EMOTION_COLORS.get(scene.emotion, "white")
        console.print(
            Text.assemble(
                (f"  {chapter.title}  ", "bold dim"),
                ("›", "dim"),
                (f"  Escena {scene.scene_id}: {scene.title}", "bold white"),
            )
        )
        console.print(Rule(style="dim"))

        meta = Table(box=None, show_header=False, padding=(0, 3))
        meta.add_column(style="dim", no_wrap=True)
        meta.add_column(style="white")
        meta.add_row(f"{scene.time_icon} Hora",    scene.time_of_day.capitalize())
        meta.add_row(f"{scene.weather_icon} Clima", scene.weather.capitalize())
        meta.add_row("📍 Lugar",                    scene.location)
        if scene.ambient_file: meta.add_row("🔊 Ambiente", f"[dim]{scene.ambient_file}[/dim]")
        if scene.ost_file:     meta.add_row("🎵 OST",      f"[dim]{scene.ost_file}[/dim]")
        console.print(meta)
        console.print()

        if scene.atmosphere:
            console.print(Panel(
                f"[italic dim]{scene.atmosphere}[/italic dim]",
                title=f"[{em_color}]{scene.emotion_icon} {scene.emotion.upper()}[/{em_color}]",
                border_style=em_color, padding=(0, 2),
            ))
            console.print()

        if scene.ambient_intro_description:
            console.print(f"[dim italic]  « {scene.ambient_intro_description} »[/dim italic]")
            console.print()

        text = scene.original_text or ""
        if len(text) > 600:
            text = text[:600] + "\n[dim]... (continúa)[/dim]"
        console.print(Panel(text, border_style="dim", padding=(1, 2)))

    def _scene_controls(self, scene: Scene, chapter: Chapter) -> str:
        idx   = chapter.scenes.index(scene) + 1
        total = len(chapter.scenes)

        table = Table(box=None, show_header=False, padding=(0, 2))
        table.add_column(style="bold cyan", no_wrap=True)
        table.add_column(style="white")
        table.add_row("[N]",     "Siguiente escena")
        table.add_row("[P]",     "Escena anterior")
        table.add_row("[SPACE]", "Pausar / Reanudar")
        table.add_row("[C]",     "Volver a capítulos")
        table.add_row("[Q]",     "Salir")

        console.print()
        console.print(Panel(table, title=f"[dim]{idx}/{total}[/dim]", border_style="dim"))

        playback = self.service.playback
        while True:
            key = Prompt.ask("[cyan]>[/cyan]",
                              choices=["n", "p", "space", " ", "c", "q"],
                              default="n", show_choices=False).lower().strip()

            if key in ("n", ""):
                playback.stop()
                return "next"
            elif key == "p":
                playback.stop()
                return "prev"
            elif key in ("space", " "):
                if playback.is_paused():
                    playback.resume()
                    console.print("[green]▶ Reanudado[/green]")
                else:
                    playback.pause()
                    console.print("[yellow]⏸ Pausado[/yellow]")
            elif key == "c":
                playback.stop()
                return "chapter"
            elif key == "q":
                playback.stop()
                return "quit"

    # ─────────────────────────────────────────────────────────────────────────
    # ANÁLISIS DE TEXTO (Ollama)
    # ─────────────────────────────────────────────────────────────────────────

    def _menu_analyze_text(self):
        self._print_header()
        console.print(Panel(
            "[bold]Analizar texto[/bold] — vía Ollama\n"
            "[dim]Genera scene_map.json a partir de una transcripción (.txt/.md)[/dim]",
            border_style="cyan"
        ))
        console.print(f"[dim]Ollama: {self.cfg.ollama_host} · modelo {self.cfg.ollama_model}[/dim]")

        default_path = self.cfg.text_file_path
        text_path = Prompt.ask("  Ruta al archivo de texto", default=default_path)
        if not text_path or not Path(text_path).exists():
            console.print("[red]Archivo no encontrado.[/red]")
            time.sleep(1.5)
            return

        out_path = Path(self.cfg.scene_map_path)
        if out_path.exists() and not Confirm.ask(
                f"  {out_path.name} ya existe. ¿Sobrescribir?", default=False):
            return

        self.cfg.text_file_path = text_path
        save_config(self.cfg)

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      BarColumn(), TextColumn("{task.completed}/{task.total}"),
                      TimeElapsedColumn(), console=console) as progress:
            task = progress.add_task("Analizando con Ollama...", total=1)

            def on_progress(scene_id: int, total: int, title: str):
                if progress.tasks[task].total != total:
                    progress.update(task, total=total)
                progress.update(task, completed=scene_id,
                                 description=f"[cyan]{title[:32] or f'Escena {scene_id}'}[/cyan]")

            try:
                count = self.service.analyze(text_path, on_progress=on_progress)
            except SceneAnalysisError as exc:
                console.print(f"\n[red]No se pudo analizar el texto: {exc}[/red]")
                time.sleep(2)
                return

        console.print(f"\n[green]✓ scene_map.json generado con {count} escenas.[/green]")
        self._try_load_scene_map()
        time.sleep(1.5)

    # ─────────────────────────────────────────────────────────────────────────
    # EXPORTAR CAPÍTULO (RF-07)
    # ─────────────────────────────────────────────────────────────────────────

    def _menu_export_chapter(self):
        if not self._scene_map_loaded:
            console.print("[red]Primero carga un scene_map.json.[/red]")
            time.sleep(1.5)
            return

        self._print_header()
        total = len(self.repository.chapters)
        try:
            chapter_number = int(Prompt.ask(f"Capítulo a exportar (1-{total})"))
        except ValueError:
            return

        try:
            with console.status("[cyan]Exportando capítulo...[/cyan]"):
                audio_path = self.service.export_chapter(chapter_number)
        except (ChapterNotFoundError, ChapterExportError) as exc:
            console.print(f"[red]No se pudo exportar: {exc}[/red]")
            time.sleep(2)
            return

        console.print(f"[green]✓ Capítulo exportado:[/green] {audio_path}")
        time.sleep(1.5)

    # ─────────────────────────────────────────────────────────────────────────
    # OTROS MENÚS
    # ─────────────────────────────────────────────────────────────────────────

    def _menu_synthesize(self):
        if not self._scene_map_loaded:
            console.print("[red]Primero carga un scene_map.json.[/red]"); time.sleep(1.5); return

        while True:
            self._print_header()
            tts = self.service.engine_availability()

            status_table = Table(box=None, show_header=False, padding=(0, 2))
            status_table.add_column(style="dim", width=14)
            status_table.add_column(width=40)

            engines = [
                ("IndexTTS2", tts["indextts2"], "Emoción por sliders"),
                ("Qwen3 TTS", tts["qwen3"],     "Clonación de voz, narración"),
                ("DIA",       tts["dia"],        "Diálogos EN — no recomendado en ES"),
            ]
            for name, ok, desc in engines:
                icon = "[green]✓[/green]" if ok else "[red]✗[/red]"
                status_table.add_row(name, f"{icon} {desc}")

            console.print(Panel(
                status_table,
                title=f"[bold]Motores TTS[/bold] — activo: [cyan]{self.cfg.tts_engine}[/cyan]",
                border_style="cyan"
            ))
            console.print()
            console.print("  [1] Sintetizar un capítulo")
            console.print("  [2] Sintetizar todo (solo escenas sin audio)")
            console.print("  [3] Re-sintetizar escena específica")
            console.print("  [4] Instalar motores locales")
            console.print("  [0] Volver")
            console.print()

            choice = Prompt.ask("[cyan]Opción[/cyan]", choices=["0", "1", "2", "3", "4"])
            if choice == "0":
                return
            if choice == "4":
                self._menu_install_tts()
                continue

            scenes_to_process: list[Scene] = []
            force = False

            if choice == "1":
                total = len(self.repository.chapters)
                ch = self.repository.get_chapter(int(Prompt.ask(f"Capítulo (1-{total})")))
                if ch:
                    scenes_to_process = [s for s in ch.scenes if not self.service.voice_file_exists(s)]
            elif choice == "2":
                scenes_to_process = [s for s in self.repository.scenes if not self.service.voice_file_exists(s)]
            elif choice == "3":
                total = len(self.repository.scenes)
                scene = self.repository.get_scene(int(Prompt.ask(f"Escena (1-{total})")))
                if scene:
                    scenes_to_process = [scene]
                    force = True

            if not scenes_to_process:
                console.print("[green]✓ Todas las escenas ya tienen audio.[/green]"); time.sleep(1.5); continue

            log_lines: list[str] = []
            set_ui_sink(lambda level, msg: log_lines.append(msg))

            with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                          BarColumn(), TextColumn("{task.completed}/{task.total}"),
                          TimeElapsedColumn(), console=console) as progress:
                task = progress.add_task("Sintetizando...", total=len(scenes_to_process))

                def on_done(scene, result):
                    progress.advance(task)

                for scene in scenes_to_process:
                    progress.update(task, description=f"[cyan]{scene.title[:32]}[/cyan]")

                self.service.synthesize_scenes(scenes_to_process, force=force, on_done=on_done)

            set_ui_sink(None)
            console.print("[green]✓ Síntesis completada.[/green]")
            if log_lines:
                console.print("[dim]" + " | ".join(log_lines[-3:]) + "[/dim]")
            time.sleep(1.5)

    def _menu_install_tts(self):
        """Instrucciones y comandos de instalación para cada motor local."""
        self._print_header()
        models_dir = str(BASE_DIR / "models")

        install_info = [
            ("IndexTTS2",
             "Emoción por vector de 8 floats, validado en español | VRAM: 4GB+",
             [
                f"git clone https://github.com/index-tts/index-tts {models_dir}/IndexTTS2",
                f"cd {models_dir}/IndexTTS2 && git lfs pull",
                "pip install -U uv",
                f"cd {models_dir}/IndexTTS2 && uv sync --all-extras",
                "[dim]Solo soporta instalación con uv (no pip/conda) según su propia documentación.[/dim]",
             ]),
            ("Qwen3-TTS (Base, clonación de voz)",
             "Narración larga con ref_audio+ref_text, soporta español | VRAM: 10GB+",
             [
                "pip install -U qwen-tts",
                "[dim]El proyecto recomienda Python 3.12; verifica compatibilidad con el venv 3.11 de esta app.[/dim]",
                "[dim]Descarga el modelo automáticamente (Qwen/Qwen3-TTS-12Hz-1.7B-Base) si qwen3_repo está vacío.[/dim]",
             ]),
            ("DIA 1.6B — no recomendado para español",
             "Diálogos EN + no verbales | VRAM: 10GB+ | solo selección manual",
             [
                f"git clone https://github.com/nari-labs/dia {models_dir}/DIA",
                f"cd {models_dir}/DIA && pip install -e .",
                "[dim]Solo soporta inglés nativamente; usa IndexTTS2 o Qwen3-TTS para español.[/dim]",
             ]),
        ]

        for name, desc, cmds in install_info:
            console.print(f"\n[bold cyan]{name}[/bold cyan] — [dim]{desc}[/dim]")
            for cmd in cmds:
                if cmd.startswith("[dim]"):
                    console.print(f"  {cmd}")
                else:
                    console.print(f"  [dim]$[/dim] [white]{cmd}[/white]")

        console.print()
        console.print("[dim]Después de instalar, configura las rutas en Configuración → TTS Local[/dim]")
        console.print("[dim]Requiere Python 3.11 (evitar 3.12+ por compatibilidad general de la app)[/dim]")
        Prompt.ask("\n[dim]Enter para volver[/dim]", default="")

    def _menu_settings(self):
        self._print_header()
        while True:
            table = Table(box=None, show_header=False, padding=(0, 2))
            table.add_column(style="bold cyan", width=4)
            table.add_column(style="dim",       width=26)
            table.add_column(style="white")

            rows = [
                ("1", "Ollama Host / Model",       f"{self.cfg.ollama_host} / {self.cfg.ollama_model}"),
                ("2", "Ruta scene_map.json",       self.cfg.scene_map_path),
                ("─", "── TTS Local ──",           ""),
                ("3", "Motor TTS activo",          self.cfg.tts_engine),
                ("4", "Dispositivo (cuda/cpu)",    self.cfg.tts_device),
                ("5", "Ruta IndexTTS2",            self.cfg.indextts2_repo),
                ("6", "Ruta Qwen3 TTS",             self.cfg.qwen3_repo),
                ("7", "Ruta DIA (no recomendado ES)", self.cfg.dia_repo),
                ("8", "Audio referencia Qwen3",    self.cfg.qwen3_ref_audio or "[dim]no configurado[/dim]"),
                ("9", "Transcripción referencia",  (self.cfg.qwen3_ref_text or "")[:40] or "[dim]no configurado[/dim]"),
                ("A", "Semilla Qwen3",              str(self.cfg.qwen3_seed)),
                ("─", "── Análisis (Ollama) ──",   ""),
                ("B", "Caracteres por fragmento",  str(self.cfg.analysis_chunk_chars)),
                ("C", "Ruta texto a analizar",     self.cfg.text_file_path or "[dim]no configurado[/dim]"),
                ("0", "Volver",                     ""),
            ]
            for k, label, val in rows:
                table.add_row(f"[{k}]", label, str(val))

            console.print(Panel(table, title="[bold]Configuración[/bold]", border_style="cyan"))
            valid = [r[0] for r in rows if r[0] != "─"]
            choice = Prompt.ask("[cyan]Opción[/cyan]", default="0")
            if choice.upper() not in valid:
                continue
            choice = choice.upper() if choice.upper() in ("A", "B", "C") else choice

            if choice == "0":
                save_config(self.cfg)
                self._try_load_scene_map()
                return

            field_map = {
                "2": "scene_map_path",
                "4": "tts_device",
                "5": "indextts2_repo",
                "6": "qwen3_repo",
                "7": "dia_repo",
                "8": "qwen3_ref_audio",
                "9": "qwen3_ref_text",
                "A": "qwen3_seed",
                "B": "analysis_chunk_chars",
                "C": "text_file_path",
            }
            if choice == "1":
                self.cfg.ollama_host  = Prompt.ask("  Ollama Host",  default=self.cfg.ollama_host)
                self.cfg.ollama_model = Prompt.ask("  Ollama Model", default=self.cfg.ollama_model)
                save_config(self.cfg)
                self.service = NarratorService.build(self.cfg)
                self.repository = self.service.repository
                self._try_load_scene_map()
                console.print("  [green]✓ Guardado[/green]")
            elif choice == "3":
                console.print("  Opciones: [cyan]auto[/cyan] | indextts2 | qwen3 | dia")
                self.cfg.tts_engine = Prompt.ask("  Motor TTS", default=self.cfg.tts_engine)
                save_config(self.cfg)
                console.print(f"  [green]✓ Motor: {self.cfg.tts_engine}[/green]")
            elif choice in field_map:
                key = field_map[choice]
                val = Prompt.ask(f"  {key}", default=str(self.cfg.get(key, "")))
                if key in ("analysis_chunk_chars", "qwen3_seed"):
                    try:
                        val = int(val)
                    except ValueError:
                        console.print("  [red]Debe ser un número entero.[/red]")
                        time.sleep(1.2)
                        continue
                self.cfg[key] = val
                save_config(self.cfg)
                console.print("  [green]✓ Guardado[/green]")

    def _menu_volumes(self):
        self._print_header()
        playback = self.service.playback
        channel_map = {
            "1": ("vol_narrator", "narrator", "Voz narradora"),
            "2": ("vol_ambient",  "ambient",  "Sonido ambiente"),
            "3": ("vol_ost",      "ost",      "OST / Música"),
        }
        while True:
            table = Table(box=None, show_header=False, padding=(0, 2))
            table.add_column(style="bold cyan", width=4)
            table.add_column(style="white", width=20)
            table.add_column(style="green", width=24)
            for k, (cfg_key, _, label) in channel_map.items():
                val = float(self.cfg.get(cfg_key, 0.5))
                bar = "█" * int(val * 20) + "░" * (20 - int(val * 20))
                table.add_row(f"[{k}]", label, f"{bar} {val:.2f}")
            table.add_row("[0]", "Volver", "")
            console.print(table)
            choice = Prompt.ask("[cyan]Canal[/cyan]", choices=["0", "1", "2", "3"])
            if choice == "0":
                save_config(self.cfg)
                return
            cfg_key, channel, label = channel_map[choice]
            val = float(Prompt.ask(f"  {label} (0.0-1.0)",
                                    default=str(round(float(self.cfg.get(cfg_key, 0.5)), 2))))
            val = max(0.0, min(1.0, val))
            self.cfg[cfg_key] = val
            playback.pygame.set_volume(channel, val)
            playback.mpv.set_volume(channel, val)
            console.print(f"  [green]✓ {label}: {val:.2f}[/green]")

    def _menu_about(self):
        self._print_header()
        mpv_ok = "✓" if self.service.playback.mpv.is_available() else "✗"
        ffmpeg_ok = "✓" if shutil.which("ffmpeg") else "✗"
        console.print(Panel(
            f"[bold]Narrador Cinematográfico Local[/bold]\n\n"
            f"[dim]Herramientas:[/dim]\n"
            f"  ffmpeg : {ffmpeg_ok}\n"
            f"  mpv    : {mpv_ok}\n"
            f"  Ollama : {self.cfg.ollama_host} ({self.cfg.ollama_model})\n\n"
            f"[dim]Escenas cargadas : {len(self.repository.scenes)}[/dim]\n"
            f"[dim]Capítulos        : {len(self.repository.chapters)}[/dim]",
            title="[bold gold1]ACERCA DE[/bold gold1]",
            border_style="gold1",
        ))
        Prompt.ask("\n[dim]Enter para volver[/dim]", default="")

    # ── Utilidades ────────────────────────────────────────────────────────────

    def _on_voice_end(self):
        pass

    def _quit(self):
        playback = self.service.playback
        playback.stop()
        playback.mpv.quit()
        playback.pygame.quit()
        save_config(self.cfg)
        console.print("\n[bold gold1]Hasta la próxima aventura.[/bold gold1]\n")
