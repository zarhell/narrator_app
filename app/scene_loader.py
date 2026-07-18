"""
scene_loader.py — Carga y organiza el scene_map.json por capítulos.
"""
import json
import re
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class Scene:
    scene_id:                 int
    title:                    str    = "Sin título"
    location:                 str    = ""
    time_of_day:              str    = ""
    weather:                  str    = ""
    atmosphere:               str    = ""
    emotion:                  str    = ""
    ambient_file:             str | None = None
    ost_file:                 str | None = None
    ambient_intro_description: str   = ""
    original_text:            str    = ""
    ssml:                     str    = ""
    emotion_intensity:        float  = 1.0
    dialogue_tags:            list   = field(default_factory=list)
    chapter:                  int    = 1
    chapter_title:            str    = "Capítulo 1"

    # Íconos por emoción
    EMOTION_ICONS = {
        "tensión":    "⚡",
        "misterio":   "🌫",
        "alegría":    "☀",
        "tristeza":   "🌧",
        "acción":     "⚔",
        "calma":      "🌿",
        "épico":      "🔥",
        "peligro":    "💀",
        "revelación": "✨",
    }

    TIME_ICONS = {
        "amanecer":   "🌅",
        "mañana":     "🌤",
        "tarde":      "🌇",
        "noche":      "🌙",
        "medianoche": "🌑",
    }

    WEATHER_ICONS = {
        "claro":      "☀",
        "nublado":    "☁",
        "lluvia":     "🌧",
        "tormenta":   "⛈",
        "niebla":     "🌫",
        "nieve":      "❄",
    }

    @property
    def emotion_icon(self) -> str:
        return self.EMOTION_ICONS.get(self.emotion.lower(), "◆")

    @property
    def time_icon(self) -> str:
        return self.TIME_ICONS.get(self.time_of_day.lower(), "◷")

    @property
    def weather_icon(self) -> str:
        return self.WEATHER_ICONS.get(self.weather.lower(), "~")

    @property
    def text_preview(self) -> str:
        text = self.original_text or self.ssml or ""
        # Limpiar tags SSML para preview
        text = re.sub(r"<[^>]+>", "", text)
        return text[:200].strip() + ("..." if len(text) > 200 else "")


@dataclass
class Chapter:
    number:  int
    title:   str
    scenes:  list[Scene] = field(default_factory=list)

    @property
    def scene_count(self) -> int:
        return len(self.scenes)

    @property
    def text_length(self) -> int:
        return sum(len(s.original_text) for s in self.scenes)

    @property
    def emotion_summary(self) -> str:
        emotions = [s.emotion for s in self.scenes if s.emotion]
        if not emotions:
            return ""
        from collections import Counter
        return Counter(emotions).most_common(1)[0][0]


class SceneLoader:
    def __init__(self, scene_map_path: str | Path):
        self.path     = Path(scene_map_path)
        self.scenes:   list[Scene]   = []
        self.chapters: list[Chapter] = []

    def load(self) -> bool:
        if not self.path.exists():
            return False
        with open(self.path, encoding="utf-8") as f:
            raw = json.load(f)
        self.scenes   = [self._parse_scene(d) for d in raw]
        self.chapters = self._group_chapters()
        return True

    def _parse_scene(self, data: dict) -> Scene:
        return Scene(
            scene_id=data.get("scene_id", 0),
            title=data.get("title", "Sin título"),
            location=data.get("location", ""),
            time_of_day=data.get("time_of_day", ""),
            weather=data.get("weather", ""),
            atmosphere=data.get("atmosphere", ""),
            emotion=data.get("emotion", ""),
            ambient_file=data.get("ambient_file"),
            ost_file=data.get("ost_file"),
            ambient_intro_description=data.get("ambient_intro_description", ""),
            original_text=data.get("original_text", ""),
            ssml=data.get("ssml", ""),
            emotion_intensity=float(data.get("emotion_intensity", 1.0)),
            dialogue_tags=data.get("dialogue_tags", []),
        )

    def _group_chapters(self) -> list[Chapter]:
        """
        Detecta capítulos por patrones de título en las escenas.
        Si no hay patrón claro, agrupa en bloques de 5 escenas.
        """
        CHAPTER_RE = re.compile(
            r"(prólogo|capítulo\s+\w+|cap[.\s]+\d+|chapter\s+\w+|parte\s+\w+)",
            re.IGNORECASE,
        )

        chapters: list[Chapter] = []
        current_chapter_num   = 1
        current_chapter_title = "Prólogo / Inicio"
        current_scenes: list[Scene] = []

        for scene in self.scenes:
            title_lower = scene.title.lower()
            m = CHAPTER_RE.search(title_lower)
            if m and current_scenes:
                # Guardar capítulo anterior
                ch = Chapter(current_chapter_num, current_chapter_title, current_scenes)
                for s in current_scenes:
                    s.chapter       = current_chapter_num
                    s.chapter_title = current_chapter_title
                chapters.append(ch)
                current_chapter_num  += 1
                current_chapter_title = scene.title
                current_scenes        = [scene]
            else:
                current_scenes.append(scene)

        if current_scenes:
            ch = Chapter(current_chapter_num, current_chapter_title, current_scenes)
            for s in current_scenes:
                s.chapter       = current_chapter_num
                s.chapter_title = current_chapter_title
            chapters.append(ch)

        # Si solo hay un capítulo y muchas escenas → dividir en bloques de 5
        if len(chapters) == 1 and len(self.scenes) > 8:
            chapters = self._split_into_blocks(self.scenes, block_size=5)

        return chapters

    def _split_into_blocks(self, scenes: list[Scene], block_size: int) -> list[Chapter]:
        chapters = []
        for i in range(0, len(scenes), block_size):
            block  = scenes[i:i + block_size]
            num    = i // block_size + 1
            title  = f"Capítulo {num}"
            for s in block:
                s.chapter       = num
                s.chapter_title = title
            chapters.append(Chapter(num, title, block))
        return chapters

    def get_chapter(self, number: int) -> Chapter | None:
        for ch in self.chapters:
            if ch.number == number:
                return ch
        return None

    def get_scene(self, scene_id: int) -> Scene | None:
        for s in self.scenes:
            if s.scene_id == scene_id:
                return s
        return None
