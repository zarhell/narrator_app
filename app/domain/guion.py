"""
guion.py — El guion de una sesión: texto narrado y dirección de audio (RF-16).

Un archivo por sesión, que escribe `normalizar.py` y lee `narrator.py`.
`sounds` es el catálogo de audio (el modelo pone el código y el `hint`, el
usuario el `.mp3`) y `scenes` referencia esos códigos.

El capítulo viene explícito en cada escena: inferirlo del título con una regex
partía la sesión en bloques arbitrarios en cuanto el modelo devolvía un título
corto (BUG-R-03).
"""
from dataclasses import dataclass, field

from .enums import Channel, Emotion
from .fx_cues import parse_fx_cues, strip_cue_tags

# Los párrafos se guardan como lista y se unen con esto: un modelo local
# escapando \n dentro de un string JSON largo se equivoca seguido.
PARAGRAPH_SEPARATOR = "\n\n"

TEXT_DIR = "texto"

_VALID_CHANNELS = {Channel.AMBIENT.value, Channel.OST.value, Channel.FX.value}


class GuionError(Exception):
    """El guion no se puede interpretar: falta estructura o está mal formado."""


@dataclass(frozen=True)
class SoundCue:
    """`file` en None = el modelo pidió el sonido y todavía no tiene `.mp3`.
    No es un error: el guion se genera antes de que los archivos existan.

    `min_duration_ms` es lo que tiene que durar ese archivo para cubrir la
    escena más larga que lo usa sin que el exportador tenga que repetirlo
    (RF-23). Lo calcula `sound_duration.annotate()` desde el texto, no el
    modelo; en 0 significa «no aplica»: un FX, o un código que ninguna escena
    referencia.
    """
    code:    str
    channel: str
    file:    str | None = None
    hint:    str = ""
    min_duration_ms: int = 0

    @property
    def assigned(self) -> bool:
        return bool(self.file)


@dataclass
class Scene:
    scene_id:          int
    chapter:           int = 1
    chapter_title:     str = "Capítulo 1"
    title:             str = "Sin título"
    emotion:           str = Emotion.CALMA.value
    emotion_intensity: float = 1.0
    paragraphs:        list[str] = field(default_factory=list)

    text_file: str | None = None

    ambient_cue:     str = ""
    ambient_file:    str | None = None
    ambient_solo_ms: int = 0
    ost_cue:         str = ""
    ost_file:        str | None = None
    ost_solo_ms:     int = 0
    fx_files:        dict[str, str] = field(default_factory=dict)

    dialogue_tags: list = field(default_factory=list)   # solo los usa DIA

    @property
    def raw_text(self) -> str:
        return PARAGRAPH_SEPARATOR.join(p for p in self.paragraphs if p)

    @property
    def narrated_text(self) -> str:
        """Lo que se escucha: sin los tags `[FX:...]` (RF-08)."""
        return strip_cue_tags(self.raw_text)


def generate_text_filename(scene_id: int) -> str:
    """Solo el id, nada mutable: con el título en el nombre, renombrar una
    escena dejaría el `.md` viejo con pinta de fuente y sin que nadie lo lea."""
    return f"{TEXT_DIR}/escena-{scene_id:03d}.md"


@dataclass
class Chapter:
    number: int
    title:  str
    scenes: list[Scene] = field(default_factory=list)


def rebalance_chapters(scenes: list[Scene], min_scenes: int = 3,
                       max_scenes: int = 12) -> list[Scene]:
    """Reparte las escenas en capítulos utilizables **respetando los cortes que
    ya estén bien**.

    El modelo decide capítulo mirando un fragmento por vez y no puede juzgar el
    largo del conjunto: una sesión salió con 29 capítulos para 49 escenas y la
    siguiente con 42 escenas en uno solo. Solo se toca lo que viola los límites.
    """
    if not scenes:
        return scenes

    groups = _merge_short(_split_long(_current_groups(scenes), max_scenes), min_scenes)

    used: set[str] = set()
    for number, group in enumerate(groups, start=1):
        title = _group_title(group, number, used)
        used.add(title)
        for scene in group:
            scene.chapter = number
            scene.chapter_title = title

    return scenes


def _current_groups(scenes: list[Scene]) -> list[list[Scene]]:
    groups: list[list[Scene]] = []
    for scene in scenes:
        if groups and groups[-1][-1].chapter == scene.chapter:
            groups[-1].append(scene)
        else:
            groups.append([scene])
    return groups


def _split_long(groups: list[list[Scene]], max_scenes: int) -> list[list[Scene]]:
    result: list[list[Scene]] = []
    for group in groups:
        if len(group) <= max_scenes:
            result.append(group)
            continue

        # Tramos parejos: cortar de a `max_scenes` deja el último corto
        # (42 en 12 da 12/12/12/6), repartir el resto da 11/11/10/10.
        parts = -(-len(group) // max_scenes)
        base, extra = divmod(len(group), parts)

        start = 0
        for index in range(parts):
            size = base + (1 if index < extra else 0)
            result.append(group[start:start + size])
            start += size
    return result


def _merge_short(groups: list[list[Scene]], min_scenes: int) -> list[list[Scene]]:
    result: list[list[Scene]] = []
    for group in groups:
        if result and len(group) < min_scenes:
            result[-1].extend(group)
        else:
            result.append(group)

    # El primero puede haber quedado corto sin nadie delante con quien fundirse.
    if len(result) > 1 and len(result[0]) < min_scenes:
        result[1] = result[0] + result[1]
        result.pop(0)
    return result


def _group_title(group: list[Scene], number: int, used: set[str]) -> str:
    """Prefiere el título que ya tenía, salvo que sea un genérico numerado o
    que **ya lo use otro capítulo**: al partir uno largo, todos los tramos
    heredan el nombre del padre y salían llamándose igual."""
    actual = group[0].chapter_title.strip()
    generico = actual.lower().startswith("capítulo") and "—" not in actual

    if actual and not generico and actual not in used:
        return actual
    return f"CAPÍTULO {number} — {group[0].title}"


@dataclass
class Guion:
    session: str = ""
    source:  str = ""
    sounds:  dict[str, SoundCue] = field(default_factory=dict)
    scenes:  list[Scene] = field(default_factory=list)

    @property
    def chapters(self) -> list[Chapter]:
        chapters: list[Chapter] = []
        by_number: dict[int, Chapter] = {}

        for scene in self.scenes:
            chapter = by_number.get(scene.chapter)
            if chapter is None:
                chapter = Chapter(number=scene.chapter, title=scene.chapter_title)
                by_number[scene.chapter] = chapter
                chapters.append(chapter)
            chapter.scenes.append(scene)

        return chapters

    def cue(self, code: str) -> SoundCue | None:
        return self.sounds.get(code)

    def unassigned_cues(self) -> list[SoundCue]:
        return [cue for cue in self.sounds.values() if not cue.assigned]


# ── Lectura ───────────────────────────────────────────────────────────────────

def parse(data: dict) -> Guion:
    """dict → Guion, con los códigos del catálogo ya resueltos a nombre de
    archivo, así el exportador y el resolvedor de FX no tienen que consultarlo."""
    if not isinstance(data, dict):
        raise GuionError(
            "El guion debe ser un objeto JSON con 'sounds' y 'scenes'. "
            "Si es una lista, es un scene_map.json viejo: convertilo con migrar.py.")

    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise GuionError("El guion no tiene escenas ('scenes' vacío o ausente).")

    sounds = _parse_sounds(data.get("sounds") or {})
    scenes = [_parse_scene(raw, index, sounds) for index, raw in enumerate(raw_scenes, 1)]

    return Guion(
        session=str(data.get("session") or ""),
        source=str(data.get("source") or ""),
        sounds=sounds,
        scenes=scenes,
    )


def _parse_sounds(raw: dict) -> dict[str, SoundCue]:
    sounds: dict[str, SoundCue] = {}
    for code, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        channel = str(entry.get("channel") or "").lower()
        if channel not in _VALID_CHANNELS:
            continue
        file = entry.get("file") or None
        sounds[code] = SoundCue(
            code=code,
            channel=channel,
            file=str(file) if file else None,
            hint=str(entry.get("hint") or ""),
            min_duration_ms=_duration_ms(entry.get("min_duration_ms")),
        )
    return sounds


def _duration_ms(raw) -> int:
    """Tolerante a mano: un guion viejo no lo trae, y editarlo a ojo es
    justamente lo que se espera si el estimado no convence."""
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def _parse_scene(raw: dict, fallback_id: int, sounds: dict[str, SoundCue]) -> Scene:
    paragraphs = _paragraphs(raw.get("text"))
    ambient_cue, ambient_solo = _audio_ref(raw.get("ambient"))
    ost_cue, ost_solo = _audio_ref(raw.get("ost"))
    chapter = int(raw.get("chapter") or 1)

    return Scene(
        scene_id=int(raw.get("scene_id") or fallback_id),
        chapter=chapter,
        # El default lleva **su** número: con un literal "Capítulo 1", el
        # capítulo 3 sin título se llamaba "Capítulo 1".
        chapter_title=str(raw.get("chapter_title") or f"Capítulo {chapter}"),
        title=str(raw.get("title") or "Sin título"),
        emotion=Emotion.from_str(str(raw.get("emotion") or "")).value,
        emotion_intensity=_intensity(raw.get("emotion_intensity")),
        paragraphs=paragraphs,
        text_file=str(raw["text_file"]) if raw.get("text_file") else None,
        ambient_cue=ambient_cue,
        ambient_file=_file_for(ambient_cue, sounds, Channel.AMBIENT.value),
        ambient_solo_ms=ambient_solo,
        ost_cue=ost_cue,
        ost_file=_file_for(ost_cue, sounds, Channel.OST.value),
        ost_solo_ms=ost_solo,
        fx_files=_fx_files(paragraphs, sounds),
        dialogue_tags=list(raw.get("dialogue_tags") or []),
    )


def _paragraphs(raw) -> list[str]:
    """Tolera que el modelo devuelva un string en vez de la lista pedida."""
    if isinstance(raw, str):
        return [p.strip() for p in raw.split("\n") if p.strip()]
    if isinstance(raw, list):
        return [str(p).strip() for p in raw if str(p).strip()]
    return []


def _audio_ref(raw) -> tuple[str, int]:
    """`{"cue": ..., "solo_ms": N}`, o un string suelto con el código."""
    if isinstance(raw, str):
        return raw.strip(), 0
    if isinstance(raw, dict):
        code = str(raw.get("cue") or "").strip()
        try:
            solo = max(0, int(raw.get("solo_ms") or 0))
        except (TypeError, ValueError):
            solo = 0
        return code, solo
    return "", 0


def _intensity(raw) -> float:
    try:
        return min(1.0, max(0.0, float(raw)))
    except (TypeError, ValueError):
        return 1.0


def _file_for(code: str, sounds: dict[str, SoundCue], channel: str) -> str | None:
    cue = sounds.get(code)
    if cue is None or cue.channel != channel:
        return None
    return cue.file


def _fx_files(paragraphs: list[str], sounds: dict[str, SoundCue]) -> dict[str, str]:
    text = PARAGRAPH_SEPARATOR.join(paragraphs)
    resolved: dict[str, str] = {}
    for cue in parse_fx_cues(text):
        entry = sounds.get(cue.code)
        if entry is not None and entry.channel == Channel.FX.value and entry.file:
            resolved[cue.code] = entry.file
    return resolved


# ── Escritura ─────────────────────────────────────────────────────────────────

def to_dict(guion: Guion) -> dict:
    return {
        "session": guion.session,
        "source":  guion.source,
        "sounds": {
            code: {"channel": cue.channel, "file": cue.file, "hint": cue.hint,
                   "min_duration_ms": cue.min_duration_ms}
            for code, cue in guion.sounds.items()
        },
        "scenes": [_scene_to_dict(scene) for scene in guion.scenes],
    }


def _scene_to_dict(scene: Scene) -> dict:
    """Con `text_file` puesto, el mapa guarda solo la referencia: la prosa vive
    en su `.md` (RF-21). Quien lo persiste es `GuionRepository`; el dominio no
    toca disco, así que `parse(to_dict(g))` conserva la referencia y no los
    párrafos."""
    data = {
        "scene_id":          scene.scene_id,
        "chapter":           scene.chapter,
        "chapter_title":     scene.chapter_title,
        "title":             scene.title,
        "emotion":           scene.emotion,
        "emotion_intensity": scene.emotion_intensity,
        "ambient":           _ref_to_dict(scene.ambient_cue, scene.ambient_solo_ms),
        "ost":               _ref_to_dict(scene.ost_cue, scene.ost_solo_ms),
    }
    if scene.text_file:
        data["text_file"] = scene.text_file
    else:
        data["text"] = scene.paragraphs
    if scene.dialogue_tags:
        data["dialogue_tags"] = scene.dialogue_tags
    return data


def _ref_to_dict(code: str, solo_ms: int) -> dict | None:
    if not code:
        return None
    return {"cue": code, "solo_ms": solo_ms}
