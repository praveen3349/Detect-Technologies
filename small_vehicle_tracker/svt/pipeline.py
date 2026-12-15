from collections import defaultdict
from time import perf_counter

import numpy as np

from .appearance import extract_features
from .ego_motion import EgoMotion
from .tracker import MotionTracker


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
