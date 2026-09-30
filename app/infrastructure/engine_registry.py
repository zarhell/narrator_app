"""
engine_registry.py — Crea, cachea y selecciona motores TTS bajo demanda.

Registro basado en datos, no cadenas if/elif: añadir un motor es registrar una
factory acá; el Synthesizer no cambia (OCP + DIP).
"""
from typing import Callable, Optional

from .config       import AppConfig
from ..domain.emotion_map  import EmotionMapper
from ..domain.enums        import Engine
from .local_tts    import IndexTTS2Engine, Qwen3Engine, DIAEngine
from .logging_util import notify
from ..domain.guion import Scene
from ..domain.tts_protocol import TTSEngine


class EngineRegistry:
    def __init__(self, cfg: AppConfig, mapper: Optional[EmotionMapper] = None):
        self.cfg    = cfg
        self.mapper = mapper or EmotionMapper()

        # Registrar un motor nuevo = añadir una línea acá (OCP).
        self._factories: dict[Engine, Callable[[], TTSEngine]] = {
            Engine.INDEXTTS2: lambda: IndexTTS2Engine(self.cfg, self.mapper),
            Engine.QWEN3:     lambda: Qwen3Engine(self.cfg, self.mapper),
            Engine.DIA:       lambda: DIAEngine(self.cfg, self.mapper),
        }

        self._instances: dict[Engine, TTSEngine] = {}
        self._active: Optional[Engine] = None

    # ── Acceso a motores ──────────────────────────────────────────────────────

    def get(self, engine: Engine) -> Optional[TTSEngine]:
        if engine not in self._factories:
            return None
        if engine not in self._instances:
            self._instances[engine] = self._factories[engine]()
        return self._instances[engine]

    def availability(self) -> dict[Engine, bool]:
        return {eng: self.get(eng).is_available() for eng in self._factories}

    # ── Selección automática ─────────────────────────────────────────────────

    def resolve(self, scene: Scene) -> Engine:
        """Respeta la config manual; en 'auto' aplica reglas declarativas.

        DIA no tiene soporte nativo de español, así que nunca se elige acá.
        Emoción fuerte o diálogo van a IndexTTS2 (validado en español); el resto
        de la narración, a Qwen3. Sin motor local no hay fallback de nube
        (RF-05): Engine.NONE.
        """
        configured = self.cfg.engine
        if configured is not Engine.AUTO:
            return configured

        avail = self.availability()

        rules: list[tuple[bool, Engine]] = [
            (self.mapper.is_strong_emotion(scene) and avail[Engine.INDEXTTS2], Engine.INDEXTTS2),
            (self.mapper.has_dialogue(scene) and avail[Engine.INDEXTTS2],      Engine.INDEXTTS2),
            (avail[Engine.QWEN3],                                              Engine.QWEN3),
        ]
        for condition, engine in rules:
            if condition:
                return engine
        return Engine.NONE

    # ── Swap de VRAM ──────────────────────────────────────────────────────────

    def activate(self, engine: Engine) -> Optional[TTSEngine]:
        """Descarga el motor anterior antes de cargar el nuevo, para no agotar
        la VRAM en GPUs con poca memoria."""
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
