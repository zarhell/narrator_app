"""
analyze_transcript.py — Caso de uso: transcripción cruda → scene_map.json (RF-01).
"""
from pathlib import Path
from typing import Optional

from ...domain.ports import ProgressCallback, SceneAnalyzer, SceneRepository


class AnalyzeTranscriptUseCase:
    def __init__(self, repository: SceneRepository, analyzer: SceneAnalyzer):
        self.repository = repository
        self.analyzer = analyzer

    def execute(self, text_path: str | Path,
                on_progress: Optional[ProgressCallback] = None) -> int:
        text = Path(text_path).read_text(encoding="utf-8", errors="replace")
        scenes = self.analyzer.analyze(text, on_progress)
        self.repository.save(scenes)
        return len(scenes)
