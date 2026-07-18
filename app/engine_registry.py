"""
engine_registry.py — Registro de motores TTS (mejoras #1 OCP + DIP).

Reemplaza las cadenas if/elif de choose_engine() y _switch_engine() por
un registro basado en datos. Añadir un motor nuevo es registrar una
factory aquí; el Synthesizer no cambia.

Responsabilidades:
  - Instanciación lazy de cada motor (se crea al primer uso).
  - Swap de VRAM: descarga el motor activo antes de cargar otro.
  - Selección automática (modo auto) según reglas declarativas.
"""
from typing import Callable, Optional

from .azure_tts    import AzureEngine
from .config       import AppConfig
from .emotion_map  import EmotionMapper
from .enums        import Engine
from .local_tts    import IndexTTS2Engine, Qwen3Engine, DIAEngine
from .logging_util import notify
from .scene_loader import Scene
from .tts_protocol import TTSEngine


class EngineRegistry:
    """Crea, cachea y selecciona motores TTS bajo demanda."""

    def __init__(self, cfg: AppConfig, mapper: Optional[EmotionMapper] = None):
        self.cfg    = cfg
        self.mapper = mapper or EmotionMapper()

        # Factories: Engine → callable que construye el motor.
        # Registrar un motor nuevo = añadir una línea aquí (OCP).
        self._factories: dict[Engine, Callable[[], TTSEngine]] = {
            Engine.INDEXTTS2: lambda: IndexTTS2Engine(self.cfg, self.mapper),
            Engine.QWEN3:     lambda: Qwen3Engine(self.cfg, self.mapper),
            Engine.DIA:       lambda: DIAEngine(self.cfg, self.mapper),
            Engine.AZURE:     lambda: AzureEngine(self.cfg),
        }

        self._instances: dict[Engine, TTSEngine] = {}
        self._active: Optional[Engine] = None

    # ── Acceso a motores ──────────────────────────────────────────────────────

    def get(self, engine: Engine) -> Optional[TTSEngine]:
        """Devuelve la instancia del motor, creándola si hace falta."""
        if engine not in self._factories:
            return None
        if engine not in self._instances:
            self._instances[engine] = self._factories[engine]()
        return self._instances[engine]

    def availability(self) -> dict[Engine, bool]:
        """Estado de disponibilidad de cada motor registrado."""
        return {eng: self.get(eng).is_available() for eng in self._factories}

    # ── Selección automática (datos, no if/elif encadenados) ─────────────────

    def resolve(self, scene: Scene) -> Engine:
        """
        Determina qué motor usar para una escena.
        Respeta la config manual; en 'auto' aplica reglas declarativas.
        """
        configured = self.cfg.engine
        if configured is not Engine.AUTO:
            return configured

        avail = self.availability()

        # DIA es de pago: en modo auto solo se enruta a él cuando el
        # fragmento es corto (< dia_max_chars) y el umbral está habilitado.
        # Así se evita cualquier costo accidental en narraciones largas.
        text_len   = len(scene.original_text or "")
        dia_ok     = (
            self.cfg.dia_max_chars > 0
            and text_len < self.cfg.dia_max_chars
            and self.mapper.has_dialogue(scene)
            and avail[Engine.DIA]
        )

        # Reglas en orden de prioridad: (condición, motor)
        rules: list[tuple[bool, Engine]] = [
            (dia_ok,                                                          Engine.DIA),
            (self.mapper.is_strong_emotion(scene) and avail[Engine.INDEXTTS2], Engine.INDEXTTS2),
            (avail[Engine.QWEN3],                                              Engine.QWEN3),
            (avail[Engine.AZURE],                                              Engine.AZURE),
        ]
        for condition, engine in rules:
            if condition:
                return engine
        return Engine.NONE

    # ── Swap de VRAM ──────────────────────────────────────────────────────────

    def activate(self, engine: Engine) -> Optional[TTSEngine]:
        """
        Marca un motor como activo, descargando el anterior de VRAM.
        Evita OOM en GPUs con poca memoria.
        """
        if self._active is not None and self._active is not engine:
            previous = self._instances.get(self._active)
            if previous is not None:
                notify("info", f"Descargando {self._active.value} de VRAM...")
                previous.unload()

        self._active = engine
        return self.get(engine)

    def unload_all(self) -> None:
        for eng in self._instances.values():
            eng.unload()
        self._active = None
