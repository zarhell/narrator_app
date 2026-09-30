"""
preview_scene.py — Caso de uso: una escena suelta, sintetizada y mezclada.

Es el ciclo corto: **re-sintetiza siempre** (respetar la caché devolvería el mp3
viejo, que es justo lo que se está comparando) y **no exporta el capítulo** (uno
armado con una sola escena pisaría el `chapter_NN.mp3` bueno).

Deja dos archivos: la voz sola en `voice/` —que el capítulo va a reusar— y la
mezcla con ambiente, OST y FX en `preview/`. Antes solo dejaba la voz, y para
oír la ambientación de una escena había que exportar su capítulo entero.

Con `force=False` reusa la voz que ya esté y solo vuelve a mezclar: es el ciclo
para iterar sobre **qué `.mp3` le va a la escena**, donde re-sintetizar es puro
costo porque la voz no es lo que cambió.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ...domain.guion import Scene
from ...domain.ports import SceneNotFoundError, SceneRepository, ScenePreviewPort
from ...domain.tts_protocol import SynthesisResult
from ...infrastructure.sessions import Session
from ...infrastructure.synthesizer import CACHED, Synthesizer
from .build_audiobook import MissingGuionError


@dataclass
class PreviewReport:
    scene:  Scene
    result: SynthesisResult
    mixed_path: Optional[Path] = None
    sounds:     tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.result.ok

    @property
    def silent(self) -> bool:
        """La mezcla salió igual que la voz: la escena no tiene ningún sonido
        asignado en el guion, o el `.mp3` que nombra no está en `sounds/`."""
        return not self.sounds

    @property
    def reused_voice(self) -> bool:
        """La voz salió del mp3 que ya estaba, sin pasar por la GPU."""
        return self.result.engine_used == CACHED


class PreviewSceneUseCase:
    def __init__(self, repository: SceneRepository, synthesizer: Synthesizer,
                 session: Session, exporter: Optional[ScenePreviewPort] = None):
        self.repository = repository
        self.synthesizer = synthesizer
        self.session = session
        # Opcional para poder pedir solo la voz (y para los tests que no llegan
        # a mezclar). Sin él, el reporte no trae `mixed_path` y se comporta
        # como antes de que el preview mezclara.
        self.exporter = exporter

    def execute(self, scene_id: int, force: bool = True) -> PreviewReport:
        if not self.repository.load():
            raise MissingGuionError(
                f"La sesión '{self.session.name}' no tiene {self.session.guion.name}.\n"
                f"Generalo con: python normalizar.py \"<ruta del texto crudo>\""
            )

        scene = self.repository.get_scene(scene_id)
        if scene is None:
            raise SceneNotFoundError(
                f"La escena {scene_id} no existe en '{self.session.name}'. "
                f"{_available(self.repository)}")

        result = self.synthesizer.synthesize_scene(scene, force=force)

        # Sin voz no hay nada sobre lo que mezclar: el ambiente se recorta a lo
        # que ella dura y el ducking la necesita para saber dónde hay huecos.
        if not result.ok or self.exporter is None:
            return PreviewReport(scene, result)

        return PreviewReport(scene, result,
                             mixed_path=self.exporter.export_scene(scene),
                             sounds=self.exporter.scene_sounds(scene))


def _available(repository: SceneRepository) -> str:
    ids = [scene.scene_id for scene in repository.scenes]
    if not ids:
        return "El guion no tiene escenas."
    return f"Van de la {min(ids)} a la {max(ids)}."
