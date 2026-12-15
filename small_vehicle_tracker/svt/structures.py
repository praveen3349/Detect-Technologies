from dataclasses import dataclass
import numpy as np


@dataclass
class Detections:
    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray

    @classmethod
    def empty(cls):
        return cls(
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    def __len__(self):
        return int(self.boxes.shape[0])

    def select(self, mask):
        return Detections(self.boxes[mask], self.scores[mask], self.classes[mask])


@dataclass
class Observation:
    frame: int
    box: np.ndarray
    score: float
    moving: bool


@dataclass
class TrackOutput:
    track_id: int
    box: np.ndarray
    score: float
    class_id: int
    observed: bool
    moving: bool
