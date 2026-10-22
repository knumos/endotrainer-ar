"""Interfaz comun para trackers de punta de instrumento."""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TipDetection:
    name: str
    x: int
    y: int
    confidence: float = 1.0
    area: float = 0.0


class InstrumentTracker:
    """Implementa update(frame) -> lista de TipDetection. Futuro: ML (YOLO/keypoints), optical flow."""

    def update(self, frame) -> List[TipDetection]:
        raise NotImplementedError

    def draw(self, frame, detections, trail: Optional[list] = None):
        return frame
