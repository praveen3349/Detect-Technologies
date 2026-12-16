from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

TWO_WHEELER_CLASSES = (1, 3)
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
SMALL_MAX_SIDE = 40.0
TARGET_SIZE = (1280, 720)
TARGET_FPS = 10.0


@dataclass
class DetectorConfig:
    weights: str = "yolo11s.pt"
    device: str = "auto"
    half: bool = True
    classes: Tuple[int, ...] = TWO_WHEELER_CLASSES
    conf_floor: float = 0.15
    model_nms_iou: float = 0.6
    full_frame_size: int = 1280
    use_tiles: bool = True
    tile_size: int = 512
    tile_overlap: float = 0.25
    tile_infer_size: int = 800
    tile_edge_margin: int = 3
    merge_iou: float = 0.5
    merge_containment: float = 0.85
    min_box_side: float = 6.0


@dataclass
class EgoConfig:
    enabled: bool = True
    work_scale: float = 0.5
    max_corners: int = 300
    min_distance: int = 8
    min_points: int = 30
    min_inliers: int = 25
    min_inlier_ratio: float = 0.4
    ransac_px: float = 2.0
    mask_padding: int = 6
    snap_translation: float = 0.5
    snap_scale: float = 0.003
    snap_rotation: float = 0.003
    max_translation: float = 80.0
    max_scale_change: float = 0.2


@dataclass
class TrackerConfig:
    high_conf: float = 0.35
    low_conf: float = 0.15
    min_scale: float = 16.0
    gate_known: float = 1.0
    gate_new: float = 3.0
    gate_sigma: float = 3.0
    gate_growth: float = 0.2
    low_stage_gate: float = 0.8
    max_cost: float = 0.6
    low_stage_max_cost: float = 0.5
    size_ratio_limit: float = 2.5
    weight_distance: float = 0.5
    weight_size: float = 0.15
    weight_appearance: float = 0.15
    weight_iou: float = 0.1
    weight_direction: float = 0.1
    direction_min_speed: float = 2.0
    direction_min_disp: float = 1.5
    accel_frac: float = 0.12
    size_drift_frac: float = 0.03
    measure_pos_frac: float = 0.08
    measure_size_frac: float = 0.12
    measure_min_px: float = 1.5
    init_pos_frac: float = 0.15
    init_size_frac: float = 0.15
    init_vel_frac: float = 1.0
    coast_damping: float = 0.95
    feature_momentum: float = 0.8
    duplicate_iou: float = 0.5
    motion_window: int = 8
    motion_min_points: int = 5
    move_min_px: float = 8.0
    move_scale_frac: float = 0.3
    move_path_ratio: float = 0.5
    min_hits: int = 4
    min_moving_streak: int = 2
    backfill_frames: int = 8
    tentative_max_lost: int = 2
    static_max_lost: int = 20
    max_lost: int = 10
    border_margin: float = 25.0
    emit_paused: bool = True
    interpolate_gap: int = 6


@dataclass
class PipelineConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    ego: EgoConfig = field(default_factory=EgoConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)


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
