import math

import cv2
import numpy as np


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
