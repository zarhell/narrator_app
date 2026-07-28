"""
ui.py — Interfaz de terminal con Rich.
Versión 2: integra YouTube search + Ollama + mpv player.
"""
import os
import sys
import time
import threading
from pathlib import Path

from rich.console  import Console
from rich.panel    import Panel
from rich.table    import Table
from rich.text     import Text
from rich.prompt   import Prompt, Confirm
from rich.rule     import Rule
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.columns  import Columns
from rich          import print as rprint

from .config        import (load_config, save_config, list_audio_files,
                             AMBIENT_DIR, OST_DIR, BASE_DIR, YT_CACHE_FILE)
from .scene_loader  import SceneLoader, Chapter, Scene
from .audio_engine  import AudioEngine
from .synthesizer   import Synthesizer
from .engine_registry import EngineRegistry
from .playback_controller import PlaybackController
from .mpv_player    import MpvPlayer
from .youtube_search import YouTubeSearcher, YTResult
from .ai_query      import OllamaQueryGenerator
from .yt_cache      import YTCache
from .logging_util  import set_ui_sink
from .enums         import Channel, Engine
from .scene_analyzer import SceneAnalyzer
from .sound_list_parser import SoundListParser, sync_sounds_from_manifest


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
 [dim]Narrador Cinematográfico — v2 YouTube Edition[/dim]
[/bold gold1]"""


class NarratorApp:
    def __init__(self):
        self.cfg      = load_config()
        self.loader   = SceneLoader(self.cfg.get("scene_map_path", ""))
        self.engine   = AudioEngine(self.cfg)       # pygame (archivos locales)
        self.mpv      = MpvPlayer(self.cfg)         # mpv (streams YouTube)
        self.registry = EngineRegistry(self.cfg)
        self.synth    = Synthesizer(self.cfg, self.registry)
        self.analyzer = SceneAnalyzer(self.cfg)
        self.yt       = YouTubeSearcher(cookies_from_browser=self.cfg.yt_cookies_from_browser,
                                         cookies_file=self.cfg.yt_cookies_file)
        self.ai       = OllamaQueryGenerator(
                            model=self.cfg.get("ollama_model", "llama3"),
                            host=self.cfg.get("ollama_host",  "http://localhost:11434"),
                        )
        self.cache    = YTCache(YT_CACHE_FILE)

        # Controlador de reproducción sin UI (SRP)
        self.playback = PlaybackController(
            self.cfg, self.engine, self.mpv, self.yt, self.cache
        )

        self._scene_map_loaded  = False
        self._current_chapter: Chapter | None = None
        self._current_scene_idx = 0
        self._yt_mode = self.cfg.get("yt_audio_mode", "stream") == "stream"

        self.mpv.on_voice_end = self._on_voice_end
        self.engine.on_scene_end = self._on_voice_end

    # ── Ciclo principal ───────────────────────────────────────────────────────

    def run(self):
        self._print_header()
        self._check_tools()
        self._try_load_scene_map()

        while True:
            choice = self._main_menu()
            if   choice == "1": self._menu_chapters()
            elif choice == "2": self._menu_yt_manager()
            elif choice == "3": self._menu_settings()
            elif choice == "4": self._menu_synthesize()
            elif choice == "5": self._menu_volumes()
            elif choice == "6": self._menu_about()
            elif choice == "7": self._menu_analyze_text()
            elif choice == "0": self._quit(); break

    # ── Checks de herramientas ────────────────────────────────────────────────

    def _check_tools(self):
        issues = []
        if not self.yt.is_available():
            issues.append("[yellow]⚠ yt-dlp no encontrado[/yellow] → pip install yt-dlp")
        if not self.mpv.is_available():
            issues.append("[yellow]⚠ mpv no encontrado[/yellow] → descarga mpv.io y agrégalo al PATH")
        if not self.ai.is_available():
            issues.append("[dim]ℹ Ollama no detectado — usando heurísticas de búsqueda[/dim]")
        tts = self.synth.engine_availability()
        active = self.cfg.get("tts_engine", "auto")
        if not any([tts["indextts2"], tts["qwen3"], tts["dia"], tts["azure"]]):
            issues.append("[yellow]⚠ Sin motor TTS configurado[/yellow] → Configuración → TTS Local")
        else:
            parts = []
            if tts["indextts2"]: parts.append("IndexTTS2")
            if tts["qwen3"]:     parts.append("Qwen3")
            if tts["dia"]:       parts.append("DIA")
            if tts["azure"]:     parts.append("Azure")
            console.print(f"  [dim]TTS: {', '.join(parts)} | motor activo: {active}[/dim]")
        for msg in issues:
            console.print(f"  {msg}")
        if issues:
            console.print()

    def _print_header(self):
        console.clear()
        console.print(HEADER)
        console.print(Rule(style="gold1"))

    def _try_load_scene_map(self):
        path = Path(self.cfg.get("scene_map_path", ""))
        if path.exists():
            ok = self.loader.load()
            if ok:
                self._scene_map_loaded = True
                console.print(
                    f"[green]✓[/green] scene_map.json: "
                    f"[bold]{len(self.loader.scenes)}[/bold] escenas / "
                    f"[bold]{len(self.loader.chapters)}[/bold] capítulos"
                )
                cache = self.cache.summary()
                console.print(
                    f"[dim]   Cache YouTube: {cache['scene_entries']} entradas guardadas[/dim]"
                )

    # ── Menú principal ────────────────────────────────────────────────────────

    def _main_menu(self) -> str:
        console.print()
        yt_status  = "[green]mpv+yt-dlp[/green]" if (self.yt.is_available() and self.mpv.is_available()) else "[yellow]sin YouTube[/yellow]"
        ai_status  = f"[green]{self.cfg.get('ollama_model')}[/green]" if self.ai.is_available() else "[dim]heurísticas[/dim]"

        table = Table(box=None, show_header=False, padding=(0, 2))
        table.add_column(style="bold cyan", no_wrap=True, width=4)
        table.add_column(style="white")

        rows = [
            ("1", "▶  Capítulos — explorar y reproducir"),
            ("2", f"🎵  YouTube Manager — buscar audio ({yt_status} / AI: {ai_status})"),
            ("3", "⚙  Configuración"),
            ("4", "🎙  Sintetizar voz"),
            ("5", "🔊  Volúmenes"),
            ("6", "ℹ  Acerca de"),
            ("7", "🤖  Analizar texto (Claude) — genera scene_map.json"),
            ("0", "✗  Salir"),
        ]
        for k, v in rows:
            table.add_row(f"[{k}]", v)

        console.print(Panel(table, title="[bold gold1]MENÚ PRINCIPAL[/bold gold1]", border_style="gold1"))
        return Prompt.ask("[cyan]Opción[/cyan]", choices=["0","1","2","3","4","5","6","7"], default="1")

    # ─────────────────────────────────────────────────────────────────────────
    # MENÚ YOUTUBE MANAGER
    # ─────────────────────────────────────────────────────────────────────────

    def _menu_yt_manager(self):
        if not self._scene_map_loaded:
            console.print("[red]Primero carga un scene_map.json.[/red]")
            time.sleep(1.5)
            return

        while True:
            self._print_header()
            console.print(Panel(
                "[bold]YouTube Audio Manager[/bold]\n"
                "[dim]Busca y asigna música/efectos de YouTube a cada escena[/dim]",
                border_style="cyan"
            ))
            console.print()
            console.print("  [1] Buscar audio para una escena específica")
            console.print("  [2] Auto-buscar con IA para todas las escenas sin audio")
            console.print("  [3] Ver asignaciones guardadas")
            console.print("  [4] Búsqueda manual libre")
            console.print("  [5] Probar reproducción de una URL")
            console.print("  [6] Asignar URL directa a una escena")
            console.print("  [7] Descargar audios asignados a carpeta local /sounds (yt-dlp)")
            console.print(f"  [8] Cambiar modo de audio (Actual: [bold]{self.cfg.get('yt_audio_mode', 'stream')}[/bold])")
            console.print("  [9] Sincronizar sonidos desde listado_sonidos_requeridos.md")
            console.print("  [0] Volver")
            console.print()

            choice = Prompt.ask("[cyan]Opción[/cyan]", choices=["0","1","2","3","4","5","6","7","8","9"])

            if   choice == "0": return
            elif choice == "1": self._yt_search_for_scene()
            elif choice == "2": self._yt_auto_search_all()
            elif choice == "3": self._yt_show_assignments()
            elif choice == "4": self._yt_free_search()
            elif choice == "5": self._yt_test_url()
            elif choice == "6": self._yt_assign_direct_url()
            elif choice == "7": self._yt_download_all_assigned()
            elif choice == "8": self._yt_toggle_audio_mode()
            elif choice == "9": self._yt_sync_sound_manifest()

    # ── Buscar audio para una escena ─────────────────────────────────────────

    def _yt_search_for_scene(self):
        total = len(self.loader.scenes)
        sid   = int(Prompt.ask(f"Número de escena (1-{total})"))
        scene = self.loader.get_scene(sid)
        if not scene:
            console.print("[red]Escena no encontrada.[/red]")
            return

        console.print(f"\n[bold]Escena {sid}: {scene.title}[/bold]")
        console.print(f"Lugar: {scene.location} | Hora: {scene.time_of_day} | Emoción: {scene.emotion}")

        # Generar queries con IA
        with console.status("[cyan]Generando queries con IA...[/cyan]"):
            queries = self.ai.generate_queries(scene.__dict__)

        console.print(f"\n[dim]Razón: {queries.rationale}[/dim]")

        # Buscar ambiente
        console.print("\n[bold cyan]── AMBIENTE ──[/bold cyan]")
        ambient_result = self._yt_search_and_pick(
            queries.ambient_queries, scene.scene_id, "ambient",
            current=self.cache.get_scene_audio(sid, "ambient")
        )

        # Buscar OST
        console.print("\n[bold cyan]── OST / MÚSICA ──[/bold cyan]")
        ost_result = self._yt_search_and_pick(
            queries.ost_queries, scene.scene_id, "ost",
            current=self.cache.get_scene_audio(sid, "ost")
        )

        if ambient_result or ost_result:
            console.print("\n[green]✓ Asignaciones guardadas en cache.[/green]")
        time.sleep(1.2)

    def _yt_search_and_pick(self, queries: list[str], scene_id: int,
                             channel: str, current: dict | None = None) -> bool:
        """
        Muestra queries, busca resultados, deja al usuario elegir.
        Devuelve True si se guardó una selección.
        """
        if current:
            console.print(f"  [dim]Actual: {current.get('title','?')}[/dim]")
            if not Confirm.ask("  ¿Cambiar?", default=False):
                return False

        # Mostrar queries sugeridas
        console.print("  Queries sugeridas:")
        for i, q in enumerate(queries, 1):
            console.print(f"    [{i}] {q}")
        console.print(f"    [M] Escribir query manualmente")
        console.print(f"    [0] Omitir este canal")

        q_choice = Prompt.ask("  Elige query o escribe una nueva",
                               default="1")

        if q_choice == "0":
            return False

        if q_choice.upper() == "M":
            query = Prompt.ask("  Query")
        else:
            try:
                idx   = int(q_choice) - 1
                query = queries[idx]
            except (ValueError, IndexError):
                query = q_choice  # tratar como query libre

        return self._yt_execute_search_and_pick(query, scene_id, channel)

    def _yt_execute_search_and_pick(self, query: str, scene_id: int,
                                     channel: str) -> bool:
        """Ejecuta la búsqueda, muestra resultados y guarda la elección."""
        max_r = int(self.cfg.get("yt_max_results", 5))

        # Usar cache de búsqueda si existe
        cached = self.cache.get_search(query)
        if cached:
            results_raw = cached
            console.print(f"  [dim](desde cache)[/dim]")
        else:
            with console.status(f"  [cyan]Buscando: {query[:60]}...[/cyan]"):
                try:
                    results = self.yt.search(query, max_results=max_r)
                    results_raw = [
                        {"title": r.title, "url": r.url,
                         "duration_s": r.duration_s, "channel": r.channel}
                        for r in results
                    ]
                    self.cache.set_search(query, results_raw)
                except Exception as e:
                    console.print(f"  [red]Error: {e}[/red]")
                    return False

        if not results_raw:
            console.print("  [yellow]Sin resultados.[/yellow]")
            return False

        # Mostrar tabla de resultados
        table = Table(box=None, show_header=True, padding=(0, 1))
        table.add_column("#",        style="bold cyan", width=3,  justify="right")
        table.add_column("Título",   style="white",     width=50)
        table.add_column("Canal",    style="dim",        width=22)
        table.add_column("Duración", style="green",      width=9,  justify="right")

        for i, r in enumerate(results_raw, 1):
            dur = r.get("duration_s", 0)
            m, s = divmod(dur, 60)
            h, m = divmod(m, 60)
            dur_str = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
            table.add_row(str(i), r["title"][:49], r.get("channel","")[:21], dur_str)

        console.print(table)
        console.print("  [dim][0] Omitir | [P] Probar antes de elegir[/dim]")

        choice = Prompt.ask("  Selección", default="1")

        if choice == "0":
            return False

        if choice.upper() == "P":
            preview_idx = int(Prompt.ask("  Número a probar", default="1")) - 1
            if 0 <= preview_idx < len(results_raw):
                self._preview_yt_url(results_raw[preview_idx]["url"],
                                      results_raw[preview_idx]["title"])
            choice = Prompt.ask("  ¿Cuál elegir? (0 para omitir)", default="1")
            if choice == "0":
                return False

        try:
            idx = int(choice) - 1
            if not (0 <= idx < len(results_raw)):
                return False
        except ValueError:
            return False

        selected = results_raw[idx]
        self.cache.set_scene_audio(
            scene_id, channel,
            url=selected["url"],
            title=selected["title"],
        )
        console.print(f"  [green]✓ Guardado:[/green] {selected['title'][:60]}")
        return True

    def _preview_yt_url(self, url: str, title: str):
        """Reproduce 15 segundos de preview con mpv."""
        if not self.mpv.is_available():
            console.print("  [yellow]mpv no disponible para preview.[/yellow]")
            return

        with console.status(f"  [cyan]Extrayendo stream: {title[:40]}...[/cyan]"):
            stream_url = self.yt.get_stream_url(url)

        if not stream_url:
            console.print("  [red]No se pudo extraer stream.[/red]")
            return

        console.print(f"  [dim]▶ Preview 15s: {title[:50]}[/dim]")
        self.mpv.play("ambient", stream_url, volume=0.7, loop=False)
        time.sleep(15)
        self.mpv.stop("ambient")
        console.print("  [dim]Preview finalizado.[/dim]")

    # ── Auto-búsqueda con IA para todas las escenas ──────────────────────────

    def _yt_auto_search_all(self):
        pending = [
            s for s in self.loader.scenes
            if not self.cache.has_scene_audio(s.scene_id, "ambient")
            or not self.cache.has_scene_audio(s.scene_id, "ost")
        ]

        if not pending:
            console.print("[green]✓ Todas las escenas ya tienen audio asignado.[/green]")
            time.sleep(1.5)
            return

        console.print(f"\nEscenas sin audio completo: [bold]{len(pending)}[/bold]")
        if not Confirm.ask("¿Iniciar búsqueda automática?", default=True):
            return

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task = progress.add_task("Buscando...", total=len(pending) * 2)

            for scene in pending:
                with console.status(""):
                    queries = self.ai.generate_queries(scene.__dict__)

                for channel, q_list in [("ambient", queries.ambient_queries),
                                         ("ost",     queries.ost_queries)]:
                    if self.cache.has_scene_audio(scene.scene_id, channel):
                        progress.advance(task)
                        continue

                    progress.update(task,
                        description=f"[cyan]{scene.title[:30]}[/cyan] → {channel}")

                    for query in q_list:
                        cached = self.cache.get_search(query)
                        if cached:
                            results_raw = cached
                        else:
                            try:
                                results = self.yt.search(query, max_results=3)
                                results_raw = [
                                    {"title": r.title, "url": r.url,
                                     "duration_s": r.duration_s, "channel": r.channel}
                                    for r in results
                                ]
                                self.cache.set_search(query, results_raw)
                                time.sleep(0.5)
                            except Exception:
                                results_raw = []

                        if results_raw:
                            # Auto-elegir el resultado más largo (mejor para loop)
                            best = max(results_raw,
                                       key=lambda r: r.get("duration_s", 0))
                            self.cache.set_scene_audio(
                                scene.scene_id, channel,
                                url=best["url"], title=best["title"]
                            )
                            break

                    progress.advance(task)

        console.print("[green]✓ Auto-búsqueda completada.[/green]")
        time.sleep(1.5)

    # ── Ver asignaciones guardadas ────────────────────────────────────────────

    def _yt_show_assignments(self):
        self._print_header()
        table = Table(
            title="[bold]Asignaciones de audio YouTube[/bold]",
            border_style="dim", show_lines=True
        )
        table.add_column("Escena", style="bold cyan",  width=6,  justify="right")
        table.add_column("Título", style="white",       width=28)
        table.add_column("Ambiente", style="green",    width=40)
        table.add_column("OST",      style="magenta",  width=40)

        for scene in self.loader.scenes:
            sid = scene.scene_id
            amb = self.cache.get_scene_audio(sid, "ambient")
            ost = self.cache.get_scene_audio(sid, "ost")
            table.add_row(
                str(sid),
                scene.title[:27],
                (amb["title"][:38] if amb else "[dim]—[/dim]"),
                (ost["title"][:38] if ost else "[dim]—[/dim]"),
            )

        console.print(table)
        Prompt.ask("\n[dim]Enter para volver[/dim]", default="")

    # ── Búsqueda manual libre ─────────────────────────────────────────────────

    def _yt_free_search(self):
        query = Prompt.ask("[cyan]Query de búsqueda[/cyan]")
        max_r = int(self.cfg.get("yt_max_results", 5))

        with console.status(f"[cyan]Buscando: {query}...[/cyan]"):
            try:
                results = self.yt.search(query, max_results=max_r)
            except Exception as e:
                console.print(f"[red]{e}[/red]")
                return

        if not results:
            console.print("[yellow]Sin resultados.[/yellow]")
            return

        table = Table(box=None, show_header=True, padding=(0, 1))
        table.add_column("#",        style="bold cyan", width=3)
        table.add_column("Título",   style="white",     width=55)
        table.add_column("Canal",    style="dim",        width=22)
        table.add_column("Duración", style="green",      width=9)

        for i, r in enumerate(results, 1):
            m, s = divmod(r.duration_s, 60)
            h, m = divmod(m, 60)
            table.add_row(str(i),
                          r.title[:54],
                          r.channel[:21],
                          f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}")

        console.print(table)

        choice = Prompt.ask("[dim][#] Probar URL | [0] Volver[/dim]", default="0")
        if choice != "0":
            try:
                r = results[int(choice) - 1]
                self._preview_yt_url(r.url, r.title)
            except (ValueError, IndexError):
                pass

    # ── Asignar una URL exacta a una escena (curación manual) ────────────────

    def _yt_assign_direct_url(self):
        total = len(self.loader.scenes)
        sid = int(Prompt.ask(f"[cyan]Número de escena (1-{total})[/cyan]"))
        scene = self.loader.get_scene(sid)
        if not scene:
            console.print("[red]Escena no encontrada.[/red]")
            time.sleep(1.2)
            return

        channel = Prompt.ask("¿Ambiente u OST?", choices=["ambient", "ost"], default="ambient")
        current = self.cache.get_scene_audio(sid, channel)
        if current:
            console.print(f"  [dim]Actual: {current.get('title','?')}[/dim]")

        url = Prompt.ask("[cyan]URL de YouTube[/cyan]")
        if "youtube.com" not in url and "youtu.be" not in url:
            console.print("[red]URL no válida.[/red]")
            time.sleep(1.2)
            return

        with console.status("[cyan]Extrayendo metadatos...[/cyan]"):
            result = self.yt.get_full_result(url)

        if not result:
            console.print("[red]No se pudo extraer la URL (yt-dlp).[/red]")
            time.sleep(1.5)
            return

        console.print(f"\n[bold]{result.title}[/bold]")
        console.print(f"Canal: {result.channel} | Duración: {result.duration_str}")

        if not Confirm.ask(f"  ¿Asignar a escena {sid} ({scene.title[:40]}) como {channel}?", default=True):
            return

        self.cache.set_scene_audio(sid, channel, url=result.url,
                                    title=result.title, stream_url=result.stream_url)
        console.print(f"[green]✓ Asignado a escena {sid} ({channel}).[/green]")
        time.sleep(1.2)

    # ── Descarga de audios a local /sounds ───────────────────────────────────

    def _yt_download_all_assigned(self):
        """Descarga todos los audios asignados en la caché de YouTube a la carpeta /sounds con yt-dlp."""
        scene_audio = self.cache._data.get("scene_audio", {})
        if not scene_audio:
            console.print("[yellow]No hay audios asignados en la caché de YouTube.[/yellow]")
            time.sleep(1.5)
            return

        console.print(f"\n[bold]Descargando audios asignados a local (/sounds) con yt-dlp...[/bold]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task = progress.add_task("Descargando...", total=len(scene_audio))

            for key, entry in list(scene_audio.items()):
                title = entry.get("title", "Desconocido")
                url = entry.get("url")
                progress.update(task, description=f"[cyan]{title[:35]}[/cyan]")

                if url:
                    parts = key.split("_")
                    if len(parts) >= 3 and parts[0] == "scene":
                        try:
                            sid = int(parts[1])
                            ch = parts[2]
                            target_dir = AMBIENT_DIR if ch == "ambient" else OST_DIR
                            target_file = target_dir / f"scene_{sid:03d}_{ch}.mp3"
                            dl = self.yt.download_audio(url, target_file)
                            if dl:
                                try:
                                    rel_p = str(dl.relative_to(BASE_DIR))
                                except ValueError:
                                    rel_p = str(dl)
                                self.cache.set_scene_audio(
                                    sid, ch, url=url, title=title,
                                    stream_url=entry.get("stream_url"), local_path=rel_p
                                )
                        except ValueError:
                            pass
                progress.advance(task)

        console.print("\n[green]✓ Todos los audios disponibles se han guardado en /sounds[/green]")
        time.sleep(2)

    def _yt_sync_sound_manifest(self):
        """
        Parsea context/listado_sonidos_requeridos.md (ambiente/OST/FX por
        escena, curados a mano por el usuario), asigna las URLs en la caché
        de YouTube y descarga a /sounds/ambient, /sounds/ost y /sounds/fx
        lo que falte, usando sound_list_parser.sync_sounds_from_manifest().
        """
        manifest_path = BASE_DIR / "context" / "listado_sonidos_requeridos.md"
        if not manifest_path.exists():
            console.print(f"[red]No se encontró {manifest_path}[/red]")
            time.sleep(1.5)
            return

        items = SoundListParser(manifest_path).parse()
        if not items:
            console.print("[yellow]El manifiesto no tiene URLs asignadas todavía "
                          "(siguen como placeholder [ ]).[/yellow]")
            time.sleep(1.5)
            return

        by_channel: dict[str, int] = {}
        for it in items:
            by_channel[it.channel] = by_channel.get(it.channel, 0) + 1
        console.print(f"[dim]{len(items)} ítems en el manifiesto — "
                      f"{by_channel.get('ambient', 0)} ambiente, "
                      f"{by_channel.get('ost', 0)} OST, "
                      f"{by_channel.get('fx', 0)} FX.[/dim]")

        if not (self.cfg.get("yt_cookies_file") or self.cfg.get("yt_cookies_from_browser")):
            console.print("[yellow]⚠ Sin yt_cookies_file/yt_cookies_from_browser configurado — "
                          "yt-dlp puede fallar por bloqueo anti-bot de YouTube al descargar.[/yellow]")

        if not Confirm.ask("  ¿Sincronizar caché y descargar lo que falte?", default=True):
            return

        with console.status("[cyan]Sincronizando sonidos...[/cyan]") as status:
            def on_progress(name: str, url: str):
                status.update(f"[cyan]Descargando {name}...[/cyan]")

            result = sync_sounds_from_manifest(
                self.yt, self.cache, manifest_path, progress_callback=on_progress
            )

        console.print(
            f"[green]✓[/green] {result['total_items']} ítems procesados | "
            f"{result['updated_cache']} asignados en caché | "
            f"{result['downloaded']} descargados a /sounds"
        )
        if result["downloaded"] < result["total_items"]:
            console.print("[dim]Revisá narrator.log si esperabas más descargas exitosas.[/dim]")
        time.sleep(2)

    def _yt_toggle_audio_mode(self):
        """Alterna el modo de audio de YouTube entre 'stream' y 'local'."""
        curr = self.cfg.get("yt_audio_mode", "stream")
        new_mode = "local" if curr == "stream" else "stream"
        self.cfg["yt_audio_mode"] = new_mode
        save_config(self.cfg)
        console.print(f"[green]✓ Modo de audio YouTube actualizado a:[/green] [bold]{new_mode}[/bold]")
        time.sleep(1.5)

    # ── Probar URL directa ────────────────────────────────────────────────────

    def _yt_test_url(self):
        url = Prompt.ask("[cyan]URL de YouTube[/cyan]")
        if "youtube.com" not in url and "youtu.be" not in url:
            console.print("[red]URL no válida.[/red]")
            return

        with console.status("[cyan]Extrayendo stream...[/cyan]"):
            result = self.yt.get_full_result(url)

        if not result:
            console.print("[red]No se pudo extraer la URL.[/red]")
            return

        console.print(f"\n[bold]{result.title}[/bold]")
        console.print(f"Canal: {result.channel} | Duración: {result.duration_str}")

        channel = Prompt.ask("¿Reproducir como?",
                              choices=["ambient","ost","ninguno"], default="ambient")
        if channel != "ninguno":
            ok = self.mpv.play(channel, result.stream_url or url,
                                volume=self.cfg.get(f"vol_{channel}", 0.18),
                                loop=True)
            if ok:
                console.print(f"[green]▶ Reproduciendo en canal {channel}[/green]")
                Prompt.ask("[dim]Enter para detener[/dim]", default="")
                self.mpv.stop(channel)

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
            total   = len(self.loader.chapters)
            choice  = Prompt.ask(
                f"[cyan]Capítulo (1-{total}) o [0] volver[/cyan]", default="0")
            if choice == "0":
                self._stop_all()
                return
            try:
                ch = self.loader.get_chapter(int(choice))
                if ch:
                    self._play_chapter(ch)
            except ValueError:
                pass

    def _print_chapter_list(self):
        table = Table(title="[bold gold1]CAPÍTULOS[/bold gold1]",
                      border_style="dim", show_lines=True)
        table.add_column("#",        style="bold cyan",  width=4,  justify="right")
        table.add_column("Título",   style="bold white", width=30)
        table.add_column("Escenas",  style="dim",        width=8,  justify="center")
        table.add_column("Emoción",  style="italic",     width=12)
        table.add_column("Voz",      style="green",      width=8,  justify="center")
        table.add_column("YouTube",  style="cyan",       width=10, justify="center")

        for ch in self.loader.chapters:
            voice_ok = sum(
                1 for s in ch.scenes
                if (VOICE_DIR / f"scene_{s.scene_id:03d}.mp3").exists()
            )
            yt_ok = sum(
                1 for s in ch.scenes
                if self.cache.has_scene_audio(s.scene_id, "ambient")
                or self.cache.has_scene_audio(s.scene_id, "ost")
            )
            total_sc = ch.scene_count
            em       = ch.emotion_summary
            table.add_row(
                str(ch.number),
                ch.title[:28],
                str(total_sc),
                Text(em, style=EMOTION_COLORS.get(em, "white")),
                f"{voice_ok}/{total_sc}",
                f"{yt_ok}/{total_sc}",
            )
        console.print(table)

    def _play_chapter(self, chapter: Chapter):
        self._current_chapter   = chapter
        self._current_scene_idx = 0

        while self._current_scene_idx < len(chapter.scenes):
            scene  = chapter.scenes[self._current_scene_idx]
            action = self._play_scene_interactive(scene, chapter)

            if   action == "next":    self._current_scene_idx += 1
            elif action == "prev":    self._current_scene_idx = max(0, self._current_scene_idx - 1)
            elif action in ("chapter", "quit"):
                self._stop_all()
                if action == "quit":
                    sys.exit(0)
                return

        self._stop_all()
        console.print(f"\n[bold gold1]✓ Fin: {chapter.title}[/bold gold1]")
        time.sleep(1.5)

    def _play_scene_interactive(self, scene: Scene, chapter: Chapter) -> str:
        self._print_header()
        self._print_scene_panel(scene, chapter)

        # ── Iniciar audio ─────────────────────────────────────────────────────
        voice_path = BASE_DIR / "output" / "voice"  / f"scene_{scene.scene_id:03d}.mp3"
        mixed_path = BASE_DIR / "output" / "scenes" / f"scene_{scene.scene_id:03d}_mixed.mp3"

        self._stop_all()

        if mixed_path.exists():
            # Mezcla pre-renderizada de Colab → pygame
            self.engine.play_scene(scene.__dict__, use_premixed=True)
            console.print("[dim]  ▶ Audio pre-mezclado (Colab)[/dim]")
        else:
            # Modo YouTube: voz local + streams de YouTube
            voice_started = False
            if voice_path.exists():
                ok = self.mpv.play("voice", str(voice_path),
                                    volume=self.cfg.get("vol_narrator", 1.0))
                if ok:
                    voice_started = True
                    console.print("[dim]  ▶ Voz: mpv (local)[/dim]")

            # Iniciar ambiente YouTube
            amb_entry = self.cache.get_scene_audio(scene.scene_id, "ambient")
            if amb_entry:
                stream_url = self._resolve_stream(amb_entry, scene.scene_id, "ambient")
                if stream_url:
                    self.mpv.play("ambient", stream_url,
                                   volume=self.cfg.get("vol_ambient", 0.18), loop=True)
                    console.print(f"[dim]  🔊 Ambiente: {amb_entry['title'][:45]}[/dim]")

            # Iniciar OST YouTube
            ost_entry = self.cache.get_scene_audio(scene.scene_id, "ost")
            if ost_entry:
                stream_url = self._resolve_stream(ost_entry, scene.scene_id, "ost")
                if stream_url:
                    self.mpv.play("ost", stream_url,
                                   volume=self.cfg.get("vol_ost", 0.12), loop=True)
                    console.print(f"[dim]  🎵 OST: {ost_entry['title'][:45]}[/dim]")

            if not voice_started and not amb_entry:
                console.print("[yellow]  ⚠ Sin audio. Ve a YouTube Manager.[/yellow]")

        return self._scene_controls(scene, chapter)

    def _resolve_stream(self, entry: dict, scene_id: int, channel: str) -> str | None:
        """Devuelve stream_url del cache o la extrae si caducó."""
        stream_url = entry.get("stream_url")
        if stream_url:
            return stream_url
        # Re-extraer
        yt_url = entry.get("url")
        if not yt_url:
            return None
        with console.status(f"  [dim]Extrayendo stream {channel}...[/dim]"):
            stream_url = self.yt.get_stream_url(yt_url)
        if stream_url:
            self.cache.set_scene_audio(scene_id, channel,
                                        url=yt_url,
                                        title=entry.get("title",""),
                                        stream_url=stream_url)
        return stream_url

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

        # Mostrar audio YT asignado
        amb = self.cache.get_scene_audio(scene.scene_id, "ambient")
        ost = self.cache.get_scene_audio(scene.scene_id, "ost")
        if amb: meta.add_row("🔊 Ambiente YT", f"[dim]{amb['title'][:40]}[/dim]")
        if ost: meta.add_row("🎵 OST YT",      f"[dim]{ost['title'][:40]}[/dim]")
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
        table.add_row("[Y]",     "Buscar audio YT para esta escena")
        table.add_row("[C]",     "Volver a capítulos")
        table.add_row("[Q]",     "Salir")

        console.print()
        console.print(Panel(table, title=f"[dim]{idx}/{total}[/dim]", border_style="dim"))

        while True:
            key = Prompt.ask("[cyan]>[/cyan]",
                              choices=["n","p","space"," ","y","c","q"],
                              default="n", show_choices=False).lower().strip()

            if key in ("n", ""):
                self._stop_all()
                return "next"
            elif key == "p":
                self._stop_all()
                return "prev"
            elif key in ("space", " "):
                if self.mpv.is_playing("voice") or self.mpv.is_playing("ambient"):
                    self.mpv.pause()
                    self.engine.pause()
                    console.print("[yellow]⏸ Pausado[/yellow]")
                else:
                    self.mpv.resume()
                    self.engine.resume()
                    console.print("[green]▶ Reanudado[/green]")
            elif key == "y":
                self._stop_all()
                self._yt_search_for_scene_by_id(scene.scene_id)
                return "prev"  # Volver a reproducir la misma escena
            elif key == "c":
                self._stop_all()
                return "chapter"
            elif key == "q":
                self._stop_all()
                return "quit"

    def _yt_search_for_scene_by_id(self, scene_id: int):
        scene = self.loader.get_scene(scene_id)
        if scene:
            with console.status("[cyan]Generando queries...[/cyan]"):
                queries = self.ai.generate_queries(scene.__dict__)
            console.print(f"\n[bold cyan]── AMBIENTE ──[/bold cyan]")
            self._yt_search_and_pick(queries.ambient_queries, scene_id, "ambient",
                                      current=self.cache.get_scene_audio(scene_id, "ambient"))
            console.print(f"\n[bold cyan]── OST ──[/bold cyan]")
            self._yt_search_and_pick(queries.ost_queries, scene_id, "ost",
                                      current=self.cache.get_scene_audio(scene_id, "ost"))

    # ─────────────────────────────────────────────────────────────────────────
    # ANÁLISIS DE TEXTO (Claude) — reemplaza la fase 1 del notebook de Colab
    # ─────────────────────────────────────────────────────────────────────────

    def _menu_analyze_text(self):
        self._print_header()
        claude_mode = self.analyzer.is_available()
        mode_label  = ("[green]Claude[/green] (con API, metadatos enriquecidos)"
                       if claude_mode else
                       "[yellow]heurístico[/yellow] (sin API, divide por encabezados ## / ###)")
        console.print(Panel(
            f"[bold]Analizar texto[/bold] — modo: {mode_label}\n"
            "[dim]Genera scene_map.json a partir de una transcripción (.txt/.md)[/dim]",
            border_style="cyan"
        ))
        if not claude_mode:
            console.print("[dim]Sin Anthropic API Key configurada → atmósfera/SSML/sonidos "
                          "sugeridos quedarán vacíos (asignalos luego a mano o vía YouTube Manager).[/dim]")

        default_path = self.cfg.get("text_file_path", "")
        text_path = Prompt.ask("  Ruta al archivo de texto", default=default_path)
        if not text_path or not Path(text_path).exists():
            console.print("[red]Archivo no encontrado.[/red]")
            time.sleep(1.5)
            return

        out_path = Path(self.cfg.get("scene_map_path", ""))
        if out_path.exists():
            if not Confirm.ask(f"  {out_path.name} ya existe. ¿Sobrescribir?", default=False):
                return

        self.cfg["text_file_path"] = text_path
        save_config(self.cfg)

        chars = len(Path(text_path).read_text(encoding="utf-8", errors="replace"))
        chunk_chars = self.cfg.get("analysis_chunk_chars", 6000)
        est_scenes = max(1, chars // chunk_chars)
        console.print(f"\n  [dim]{chars:,} caracteres ≈ {est_scenes} escenas a analizar[/dim]")
        confirm_msg = "  ¿Continuar? (llama a la API de Claude)" if claude_mode else "  ¿Continuar?"
        if not Confirm.ask(confirm_msg, default=True):
            return

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      BarColumn(), TextColumn("{task.completed}/{task.total}"),
                      TimeElapsedColumn(), console=console) as progress:
            task = progress.add_task("Analizando...", total=est_scenes)

            def on_progress(scene_id: int, total: int, title: str):
                if progress.tasks[task].total != total:
                    progress.update(task, total=total)
                progress.update(task, completed=scene_id,
                                 description=f"[cyan]{title[:32] or f'Escena {scene_id}'}[/cyan]")

            try:
                count = self.analyzer.analyze(text_path, on_progress=on_progress)
            except Exception as e:
                console.print(f"\n[red]Error: {e}[/red]")
                time.sleep(2)
                return

        console.print(f"\n[green]✓ scene_map.json generado con {count} escenas.[/green]")
        self._try_load_scene_map()
        time.sleep(1.5)

    # ─────────────────────────────────────────────────────────────────────────
    # OTROS MENÚS
    # ─────────────────────────────────────────────────────────────────────────

    def _menu_synthesize(self):
        if not self._scene_map_loaded:
            console.print("[red]Primero carga un scene_map.json.[/red]"); time.sleep(1.5); return

        while True:
            self._print_header()
            tts = self.synth.engine_availability()

            # Panel de estado de motores
            status_table = Table(box=None, show_header=False, padding=(0, 2))
            status_table.add_column(style="dim", width=14)
            status_table.add_column(width=40)
            status_table.add_column(style="dim", width=20)

            engines = [
                ("IndexTTS2", tts["indextts2"], "Emoción por sliders"),
                ("Qwen3 TTS", tts["qwen3"],     "Clonación de voz, narración"),
                ("DIA",       tts["dia"],        "Diálogos EN — no recomendado en ES"),
                ("Azure TTS", tts["azure"],      "Fallback en la nube"),
            ]
            for name, ok, desc in engines:
                icon = "[green]✓[/green]" if ok else "[red]✗[/red]"
                status_table.add_row(name, f"{icon} {desc}", "")

            active_engine = self.cfg.get("tts_engine", "auto")
            console.print(Panel(
                status_table,
                title=f"[bold]Motores TTS[/bold] — activo: [cyan]{active_engine}[/cyan]",
                border_style="cyan"
            ))
            console.print()
            console.print("  [1] Sintetizar un capítulo")
            console.print("  [2] Sintetizar todo (solo escenas sin audio)")
            console.print("  [3] Re-sintetizar escena específica")
            console.print("  [4] Instalar motores locales")
            console.print("  [0] Volver")
            console.print()

            choice = Prompt.ask("[cyan]Opción[/cyan]", choices=["0","1","2","3","4"])
            if choice == "0": return

            if choice == "4":
                self._menu_install_tts()
                continue

            scenes_to_process = []
            force = False

            if choice == "1":
                total = len(self.loader.chapters)
                ch_num = int(Prompt.ask(f"Capítulo (1-{total})"))
                ch = self.loader.get_chapter(ch_num)
                if ch: scenes_to_process = [s for s in ch.scenes if not self.synth.voice_file_exists(s)]
            elif choice == "2":
                scenes_to_process = [s for s in self.loader.scenes if not self.synth.voice_file_exists(s)]
            elif choice == "3":
                total = len(self.loader.scenes)
                sid = int(Prompt.ask(f"Escena (1-{total})"))
                scene = self.loader.get_scene(sid)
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

                self.synth.synthesize_batch(scenes_to_process, force=force, on_done=on_done)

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

            def masked(v): return ("*" * min(len(v), 8) + "...") if v else "[red]no configurada[/red]"

            rows = [
                ("1",  "Anthropic API Key",        masked(self.cfg.get("anthropic_api_key",""))),
                ("2",  "Azure Speech Key",          masked(self.cfg.get("azure_speech_key",""))),
                ("3",  "Azure Region / Voz Azure",  self.cfg.get("azure_region","eastus") + " / " + self.cfg.get("narrator_voice","es-ES-AlvaroNeural")),
                ("4",  "Ollama Host / Model",       self.cfg.get("ollama_host","") + " / " + self.cfg.get("ollama_model","llama3")),
                ("5",  "Resultados YouTube",        str(self.cfg.get("yt_max_results",5))),
                ("6",  "Ruta scene_map.json",       self.cfg.get("scene_map_path","")),
                ("─",  "── TTS Local ──",          ""),
                ("7",  "Motor TTS activo",          self.cfg.get("tts_engine","auto")),
                ("8",  "Dispositivo (cuda/cpu)",    self.cfg.get("tts_device","cuda")),
                ("9",  "Ruta IndexTTS2",            self.cfg.get("indextts2_repo","")),
                ("A",  "Ruta Qwen3 TTS",            self.cfg.get("qwen3_repo","")),
                ("B",  "Ruta DIA (no recomendado ES)", self.cfg.get("dia_repo","")),
                ("C",  "Audio referencia Qwen3",    self.cfg.get("qwen3_ref_audio","") or "[dim]no configurado[/dim]"),
                ("D",  "Transcripción referencia",  (self.cfg.get("qwen3_ref_text","") or "")[:40] or "[dim]no configurado[/dim]"),
                ("E",  "Semilla Qwen3",             str(self.cfg.get("qwen3_seed",42))),
                ("─",  "── Análisis (Claude) ──",  ""),
                ("F",  "Modelo Claude",             self.cfg.get("claude_model","claude-sonnet-5")),
                ("G",  "Caracteres por fragmento",  str(self.cfg.get("analysis_chunk_chars",6000))),
                ("H",  "Ruta texto a analizar",     self.cfg.get("text_file_path","") or "[dim]no configurado[/dim]"),
                ("0",  "Volver",                    ""),
            ]
            for k, label, val in rows:
                table.add_row(f"[{k}]", label, str(val))

            console.print(Panel(table, title="[bold]Configuración[/bold]", border_style="cyan"))
            valid = [r[0] for r in rows if r[0] not in ("─",)]
            choice = Prompt.ask("[cyan]Opción[/cyan]", default="0")
            if choice.upper() not in [v.upper() for v in valid]:
                continue
            choice = choice.upper() if choice.upper() in ("A","B","C","D","E","F","G","H") else choice

            if choice == "0":
                save_config(self.cfg)
                self.ai = OllamaQueryGenerator(
                    model=self.cfg.get("ollama_model","llama3"),
                    host=self.cfg.get("ollama_host","http://localhost:11434"),
                )
                self._try_load_scene_map()
                return



            field_map = {
                "1": "anthropic_api_key",
                "2": "azure_speech_key",
                "5": "yt_max_results",
                "6": "scene_map_path",
                "7": "tts_engine",
                "8": "tts_device",
                "9": "indextts2_repo",
                "A": "qwen3_repo",
                "B": "dia_repo",
                "C": "qwen3_ref_audio",
                "D": "qwen3_ref_text",
                "E": "qwen3_seed",
                "F": "claude_model",
                "G": "analysis_chunk_chars",
                "H": "text_file_path",
            }
            if choice == "3":
                r = Prompt.ask("  Azure Region", default=self.cfg.get("azure_region","eastus"))
                v = Prompt.ask("  Voz Azure",    default=self.cfg.get("narrator_voice","es-ES-AlvaroNeural"))
                self.cfg["azure_region"] = r; self.cfg["narrator_voice"] = v
                save_config(self.cfg); console.print("  [green]✓ Guardado[/green]")
            elif choice == "4":
                h = Prompt.ask("  Ollama Host",  default=self.cfg.get("ollama_host","http://localhost:11434"))
                m = Prompt.ask("  Ollama Model", default=self.cfg.get("ollama_model","llama3"))
                self.cfg["ollama_host"] = h; self.cfg["ollama_model"] = m
                save_config(self.cfg); console.print("  [green]✓ Guardado[/green]")
            elif choice == "7":
                console.print("  Opciones: [cyan]auto[/cyan] | indextts2 | qwen3 | dia | azure")
                val = Prompt.ask("  Motor TTS", default=self.cfg.get("tts_engine","auto"))
                self.cfg["tts_engine"] = val; save_config(self.cfg)
                console.print(f"  [green]✓ Motor: {val}[/green]")
            elif choice in field_map:
                key = field_map[choice]
                val = Prompt.ask(f"  {key}", default=str(self.cfg.get(key,"")))
                # Campos enteros: coerción para respetar el tipado de AppConfig
                if key in ("analysis_chunk_chars", "qwen3_seed", "yt_max_results", "tts_gpu_id", "synth_workers"):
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
            choice = Prompt.ask("[cyan]Canal[/cyan]", choices=["0","1","2","3"])
            if choice == "0":
                save_config(self.cfg)
                return
            cfg_key, channel, label = channel_map[choice]
            val = float(Prompt.ask(f"  {label} (0.0-1.0)",
                                    default=str(round(float(self.cfg.get(cfg_key,0.5)),2))))
            val = max(0.0, min(1.0, val))
            self.cfg[cfg_key] = val
            self.engine.set_volume(channel, val)
            self.mpv.set_volume(channel, val)
            console.print(f"  [green]✓ {label}: {val:.2f}[/green]")

    def _menu_about(self):
        self._print_header()
        yt_ok  = "✓" if self.yt.is_available()  else "✗"
        mpv_ok = "✓" if self.mpv.is_available() else "✗"
        ai_ok  = f"✓ ({self.cfg.get('ollama_model')})" if self.ai.is_available() else "✗ (heurísticas)"
        cache  = self.cache.summary()
        console.print(Panel(
            f"[bold]Narrador Cinematográfico Local v2[/bold]\n\n"
            f"[dim]Herramientas:[/dim]\n"
            f"  yt-dlp : {yt_ok}\n"
            f"  mpv    : {mpv_ok}\n"
            f"  Ollama : {ai_ok}\n\n"
            f"[dim]Cache YouTube:[/dim]\n"
            f"  Escenas con audio : {cache['scene_entries']}\n"
            f"  Búsquedas cacheadas: {cache['search_entries']}\n\n"
            f"[dim]Escenas cargadas : {len(self.loader.scenes)}[/dim]\n"
            f"[dim]Capítulos        : {len(self.loader.chapters)}[/dim]",
            title="[bold gold1]ACERCA DE[/bold gold1]",
            border_style="gold1",
        ))
        Prompt.ask("\n[dim]Enter para volver[/dim]", default="")

    # ── Utilidades ────────────────────────────────────────────────────────────

    def _stop_all(self):
        self.mpv.stop()
        self.engine.stop()

    def _on_voice_end(self):
        pass

    def _quit(self):
        self._stop_all()
        self.mpv.quit()
        self.engine.quit()
        save_config(self.cfg)
        console.print("\n[bold gold1]Hasta la próxima aventura.[/bold gold1]\n")
