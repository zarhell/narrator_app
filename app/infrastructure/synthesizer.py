"""
synthesizer.py — Orquestador delgado de síntesis de voz.

No conoce los motores concretos: delega la selección y el swap de VRAM al
EngineRegistry (OCP + DIP). Solo coordina: resolver motor → activar →
sintetizar → reportar.

Incluye síntesis batch con concurrencia opcional: synth_workers=1 mantiene
el comportamiento seguro para GPU; valores mayores paralelizan escenas
independientes.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from .config         import AppConfig
from ..domain.emotion_map    import EmotionMapper
from .engine_registry import EngineRegistry
from ..domain.enums          import Engine
from .logging_util   import notify
from ..domain.scene_loader   import Scene
from ..domain.tts_protocol   import SynthesisResult


class Synthesizer:
    def __init__(self, cfg: AppConfig, registry: Optional[EngineRegistry] = None,
                 voice_dir: Optional[Path] = None):
        self.cfg       = cfg
        self.mapper    = EmotionMapper()
        self.registry  = registry or EngineRegistry(cfg, self.mapper)
        self.voice_dir = Path(voice_dir) if voice_dir else None

    # ── API pública ───────────────────────────────────────────────────────────

    def voice_path(self, scene: Scene) -> Path:
        """Ruta de la voz de la escena, dentro del output de su sesión."""
        if self.voice_dir is None:
            raise ValueError("Synthesizer necesita voice_dir para resolver rutas de voz")
        return self.voice_dir / f"scene_{scene.scene_id:03d}.mp3"

    def voice_file_exists(self, scene: Scene) -> bool:
        return self.voice_path(scene).exists()

    def synthesize_scene(self, scene: Scene, force: bool = False) -> SynthesisResult:
        """Sintetiza una escena. Delega la selección de motor al registry."""
        out_path = self.voice_path(scene)
        if out_path.exists() and not force:
            return SynthesisResult.success(out_path, "cache")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        engine_id = self.registry.resolve(scene)
        if engine_id is Engine.NONE:
            msg = "Sin motor TTS disponible. Configura uno en Ajustes."
            notify("warning", msg)
            return SynthesisResult.failure(msg, Engine.NONE.value)

        notify("info", f"[{engine_id.value}] escena {scene.scene_id}: {scene.title[:35]}")
        engine = self.registry.activate(engine_id)
        if engine is None:
            return SynthesisResult.failure(f"Motor {engine_id.value} no instanciable",
                                            engine_id.value)

        result = engine.synthesize(scene, out_path)
        if not result.ok:
            notify("error", f"{engine_id.value}: {result.error}")
        return result

    def synthesize_batch(
        self,
        scenes: list[Scene],
        force: bool = False,
        on_done=None,
    ) -> list[SynthesisResult]:
        """
        Sintetiza varias escenas. Usa concurrencia si synth_workers > 1.

        Con modelos locales en una sola GPU, synth_workers debe ser 1
        (el swap de VRAM no es thread-safe). Con Azure o multi-GPU,
        subir workers acelera el batch.
        on_done(scene, result) — callback opcional por escena completada.
        """
        workers = max(1, int(self.cfg.synth_workers))
        if workers == 1:
            return self._batch_sequential(scenes, force, on_done)
        return self._batch_concurrent(scenes, force, workers, on_done)

    def engine_availability(self) -> dict[str, bool]:
        """Estado de cada motor, con claves string para la UI."""
        return {eng.value: ok for eng, ok in self.registry.availability().items()}

    def unload_all(self) -> None:
        self.registry.unload_all()

    # ── Estrategias de batch ──────────────────────────────────────────────────

    def _batch_sequential(self, scenes, force, on_done) -> list[SynthesisResult]:
        results = []
        for scene in scenes:
            result = self.synthesize_scene(scene, force=force)
            results.append(result)
            if on_done:
                on_done(scene, result)
        return results

    def _batch_concurrent(self, scenes, force, workers, on_done) -> list[SynthesisResult]:
        notify("info", f"Síntesis concurrente con {workers} workers")
        results: list[SynthesisResult] = [None] * len(scenes)  # type: ignore
        index = {id(s): i for i, s in enumerate(scenes)}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.synthesize_scene, s, force): s for s in scenes}
            for future in as_completed(futures):
                scene  = futures[future]
                result = future.result()
                results[index[id(scene)]] = result
                if on_done:
                    on_done(scene, result)
        return results
