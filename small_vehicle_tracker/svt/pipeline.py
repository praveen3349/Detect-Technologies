import math
from collections import defaultdict
from time import perf_counter

import cv2
import numpy as np

from .tracker import MotionTracker


HIST_BINS = (8, 4)
FEATURE_SIZE = HIST_BINS[0] * HIST_BINS[1]
CORE_FRACTION = 0.1


def uniform_feature():
    return np.full(FEATURE_SIZE, 1.0 / FEATURE_SIZE, dtype=np.float64)


def box_feature(hsv_frame, box):
    height, width = hsv_frame.shape[:2]
    box_w = box[2] - box[0]
    box_h = box[3] - box[1]
    x1 = int(np.floor(max(box[0] + CORE_FRACTION * box_w, 0)))
    y1 = int(np.floor(max(box[1] + CORE_FRACTION * box_h, 0)))
    x2 = int(np.ceil(min(box[2] - CORE_FRACTION * box_w, width)))
    y2 = int(np.ceil(min(box[3] - CORE_FRACTION * box_h, height)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return uniform_feature()
    crop = hsv_frame[y1:y2, x1:x2]
    hist = cv2.calcHist([crop], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256])
    hist = hist.reshape(-1).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return uniform_feature()
    return hist / total


def extract_features(frame_bgr, boxes):
    if len(boxes) == 0:
        return np.zeros((0, FEATURE_SIZE), dtype=np.float64)
    hsv_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return np.stack([box_feature(hsv_frame, box) for box in boxes])


class EgoMotion:
    def __init__(self, config):
        self.config = config
        self.previous_gray = None
        self.prev_to_cur = np.eye(3)
        self.cur_to_ref = np.eye(3)

    def update(self, frame, exclude_boxes=None):
        scale = self.config.work_scale
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        step = np.eye(3)
        if self.config.enabled and self.previous_gray is not None:
            step = self.estimate(self.previous_gray, gray, exclude_boxes)
        self.previous_gray = gray
        self.prev_to_cur = step
        self.cur_to_ref = self.cur_to_ref @ np.linalg.inv(step)
        return self.prev_to_cur, self.cur_to_ref

    def build_mask(self, shape, exclude_boxes):
        mask = np.full(shape, 255, dtype=np.uint8)
        if exclude_boxes is None:
            return mask
        scale = self.config.work_scale
        pad = self.config.mask_padding
        for box in exclude_boxes:
            x1 = int(box[0] * scale) - pad
            y1 = int(box[1] * scale) - pad
            x2 = int(box[2] * scale) + pad
            y2 = int(box[3] * scale) + pad
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)
        return mask

    def estimate(self, previous, current, exclude_boxes):
        cfg = self.config
        identity = np.eye(3)
        mask = self.build_mask(previous.shape, exclude_boxes)
        points = cv2.goodFeaturesToTrack(
            previous,
            maxCorners=cfg.max_corners,
            qualityLevel=0.01,
            minDistance=cfg.min_distance,
            mask=mask,
            blockSize=5,
        )
        if points is None or len(points) < cfg.min_points:
            return identity
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, winSize=(21, 21), maxLevel=3)
        if moved is None or status is None:
            return identity
        good = status.reshape(-1) == 1
        if int(good.sum()) < cfg.min_points:
            return identity
        source = points.reshape(-1, 2)[good]
        target = moved.reshape(-1, 2)[good]
        matrix, inliers = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=cfg.ransac_px,
            maxIters=2000,
            confidence=0.99,
        )
        if matrix is None or inliers is None:
            return identity
        inlier_count = int(inliers.sum())
        if inlier_count < cfg.min_inliers or inlier_count / len(inliers) < cfg.min_inlier_ratio:
            return identity
        full = np.eye(3)
        full[:2, :2] = matrix[:, :2]
        full[:2, 2] = matrix[:, 2] / cfg.work_scale
        zoom = math.hypot(matrix[0, 0], matrix[1, 0])
        rotation = math.atan2(matrix[1, 0], matrix[0, 0])
        shift = math.hypot(full[0, 2], full[1, 2])
        if shift > cfg.max_translation or abs(zoom - 1.0) > cfg.max_scale_change:
            return identity
        if shift < cfg.snap_translation and abs(zoom - 1.0) < cfg.snap_scale and abs(rotation) < cfg.snap_rotation:
            return identity
        return full


class TrackingPipeline:
    def __init__(self, config, frame_shape=(720, 1280), detector=None):
        if detector is None:
            from .detector import SmallObjectDetector

            detector = SmallObjectDetector(config.detector)
        self.detector = detector
        self.ego = EgoMotion(config.ego)
        self.tracker = MotionTracker(config.tracker, frame_shape)
        self.previous_boxes = None
        self.frame_idx = 0
        self.timings = defaultdict(list)

    def process(self, frame):
        start = perf_counter()
        step, cur_to_ref = self.ego.update(frame, self.previous_boxes)
        after_ego = perf_counter()
        detections = self.detector.detect(frame)
        after_detect = perf_counter()
        features = extract_features(frame, detections.boxes)
        after_features = perf_counter()
        self.tracker.step(self.frame_idx, detections, features, step, cur_to_ref)
        end = perf_counter()
        self.previous_boxes = detections.boxes
        self.frame_idx += 1
        self.timings["ego_ms"].append((after_ego - start) * 1000.0)
        self.timings["detect_ms"].append((after_detect - after_ego) * 1000.0)
        self.timings["features_ms"].append((after_features - after_detect) * 1000.0)
        self.timings["track_ms"].append((end - after_features) * 1000.0)
        self.timings["total_ms"].append((end - start) * 1000.0)
        return detections

    def reset_timings(self):
        self.timings = defaultdict(list)

    def timing_summary(self, skip=0):
        summary = {}
        for name, values in self.timings.items():
            trimmed = values[skip:] if len(values) > skip else values
            summary[name] = float(np.mean(trimmed)) if trimmed else 0.0
        total = summary.get("total_ms", 0.0)
        summary["fps"] = 1000.0 / total if total > 0 else 0.0
        return summary

    def results(self):
        return self.tracker.results()
