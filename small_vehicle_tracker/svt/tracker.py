from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Observation, TrackOutput


def xyxy_to_cxcywh(boxes):
    boxes = np.asarray(boxes, dtype=np.float64)
    width = boxes[..., 2] - boxes[..., 0]
    height = boxes[..., 3] - boxes[..., 1]
    cx = boxes[..., 0] + width / 2.0
    cy = boxes[..., 1] + height / 2.0
    return np.stack([cx, cy, width, height], axis=-1)


def cxcywh_to_xyxy(values):
    values = np.asarray(values, dtype=np.float64)
    half_w = values[..., 2] / 2.0
    half_h = values[..., 3] / 2.0
    return np.stack(
        [values[..., 0] - half_w, values[..., 1] - half_h, values[..., 0] + half_w, values[..., 1] + half_h],
        axis=-1,
    )


def iou_matrix(first, second):
    first = np.asarray(first, dtype=np.float64).reshape(-1, 4)
    second = np.asarray(second, dtype=np.float64).reshape(-1, 4)
    if len(first) == 0 or len(second) == 0:
        return np.zeros((len(first), len(second)))
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    overlap = np.clip(bottom_right - top_left, 0.0, None)
    inter = overlap[..., 0] * overlap[..., 1]
    area_first = np.clip(first[:, 2] - first[:, 0], 0, None) * np.clip(first[:, 3] - first[:, 1], 0, None)
    area_second = np.clip(second[:, 2] - second[:, 0], 0, None) * np.clip(second[:, 3] - second[:, 1], 0, None)
    union = area_first[:, None] + area_second[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def apply_affine(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    single = points.ndim == 1
    flat = points.reshape(-1, 2)
    moved = flat @ matrix[:2, :2].T + matrix[:2, 2]
    return moved[0] if single else moved


def translation_matrix(dx, dy):
    matrix = np.eye(3)
    matrix[0, 2] = dx
    matrix[1, 2] = dy
    return matrix


class BoxKalman:
    def __init__(self, config):
        self.config = config
        self.transition = np.eye(6)
        self.transition[0, 4] = 1.0
        self.transition[1, 5] = 1.0
        self.observation = np.zeros((4, 6))
        self.observation[:4, :4] = np.eye(4)

    def initiate(self, measurement, scale):
        cfg = self.config
        mean = np.zeros(6)
        mean[:4] = measurement
        sigmas = np.array(
            [
                cfg.init_pos_frac * scale,
                cfg.init_pos_frac * scale,
                cfg.init_size_frac * scale,
                cfg.init_size_frac * scale,
                cfg.init_vel_frac * scale,
                cfg.init_vel_frac * scale,
            ]
        )
        return mean, np.diag(np.square(sigmas))

    def process_noise(self, scale):
        cfg = self.config
        accel_var = (cfg.accel_frac * scale) ** 2
        noise = np.zeros((6, 6))
        for axis in range(2):
            noise[axis, axis] = 0.25 * accel_var
            noise[axis, axis + 4] = 0.5 * accel_var
            noise[axis + 4, axis] = 0.5 * accel_var
            noise[axis + 4, axis + 4] = accel_var
        size_var = (cfg.size_drift_frac * scale) ** 2
        noise[2, 2] = size_var
        noise[3, 3] = size_var
        return noise

    def measurement_noise(self, scale, score):
        cfg = self.config
        confidence_factor = 1.0 + max(0.0, 1.0 - float(score))
        pos_sigma = max(cfg.measure_pos_frac * scale, cfg.measure_min_px) * confidence_factor
        size_sigma = max(cfg.measure_size_frac * scale, cfg.measure_min_px) * confidence_factor
        return np.diag(np.square([pos_sigma, pos_sigma, size_sigma, size_sigma]))

    def predict(self, mean, cov, scale):
        mean = self.transition @ mean
        cov = self.transition @ cov @ self.transition.T + self.process_noise(scale)
        return mean, 0.5 * (cov + cov.T)

    def update(self, mean, cov, measurement, scale, score):
        noise = self.measurement_noise(scale, score)
        innovation_cov = self.observation @ cov @ self.observation.T + noise
        gain = np.linalg.solve(innovation_cov, self.observation @ cov).T
        residual = np.asarray(measurement, dtype=np.float64) - self.observation @ mean
        new_mean = mean + gain @ residual
        identity = np.eye(6)
        joseph_left = identity - gain @ self.observation
        new_cov = joseph_left @ cov @ joseph_left.T + gain @ noise @ gain.T
        return new_mean, 0.5 * (new_cov + new_cov.T)


BLOCKED_COST = 1.0e6


class Track:
    def __init__(self, internal_id, box, score, class_id, feature, frame_idx, centre_ref, kalman, config):
        values = xyxy_to_cxcywh(box)
        self.config = config
        self.internal_id = internal_id
        self.scale = max(float(np.sqrt(values[2] * values[3])), config.min_scale)
        self.mean, self.cov = kalman.initiate(values, self.scale)
        self.hits = 1
        self.time_since_update = 0
        self.confirmed = False
        self.public_id = None
        self.moving = False
        self.moving_streak = 0
        self.feature = np.asarray(feature, dtype=np.float64).copy()
        self.class_votes = {int(class_id): float(score)}
        self.ref_history = deque([np.asarray(centre_ref, dtype=np.float64)], maxlen=config.motion_window)
        self.last_centre = values[:2].copy()
        self.pending = deque(maxlen=config.backfill_frames)
        self.pending.append(Observation(frame_idx, np.asarray(box, dtype=np.float64), float(score), False))
        self.emitted = []

    def position_sigma(self):
        return float(np.sqrt(max(self.cov[0, 0] + self.cov[1, 1], 0.0) / 2.0))

    def warp(self, matrix):
        self.mean[:2] = apply_affine(self.mean[:2], matrix)
        linear = matrix[:2, :2]
        self.mean[4:6] = linear @ self.mean[4:6]
        self.mean[2:4] *= float(np.sqrt(abs(np.linalg.det(linear))))
        self.last_centre = apply_affine(self.last_centre, matrix)

    def predict(self, kalman):
        if self.time_since_update > 0:
            self.mean[4:6] *= self.config.coast_damping
        self.mean, self.cov = kalman.predict(self.mean, self.cov, self.scale)
        self.time_since_update += 1

    def predicted_box(self):
        return cxcywh_to_xyxy(self.mean[:4])

    def update(self, kalman, box, score, class_id, feature, frame_idx, cur_to_ref):
        values = xyxy_to_cxcywh(box)
        self.mean, self.cov = kalman.update(self.mean, self.cov, values, self.scale, score)
        self.mean[2:4] = np.maximum(self.mean[2:4], 2.0)
        self.scale = max(float(np.sqrt(self.mean[2] * self.mean[3])), self.config.min_scale)
        self.hits += 1
        self.time_since_update = 0
        self.last_centre = self.mean[:2].copy()
        self.ref_history.append(apply_affine(self.mean[:2], cur_to_ref))
        if score >= self.config.high_conf:
            momentum = self.config.feature_momentum
            self.feature = momentum * self.feature + (1.0 - momentum) * np.asarray(feature)
            self.feature /= max(self.feature.sum(), 1e-9)
        self.class_votes[int(class_id)] = self.class_votes.get(int(class_id), 0.0) + float(score)
        self.moving = self.motion_test()
        self.moving_streak = self.moving_streak + 1 if self.moving else 0
        observation = Observation(frame_idx, np.asarray(box, dtype=np.float64), float(score), self.moving)
        if self.confirmed:
            self.emitted.append(observation)
        else:
            self.pending.append(observation)

    def motion_test(self):
        cfg = self.config
        if len(self.ref_history) < cfg.motion_min_points:
            return False
        points = np.asarray(self.ref_history)
        head = points[:2].mean(axis=0)
        tail = points[-2:].mean(axis=0)
        net = float(np.linalg.norm(tail - head))
        path = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        threshold = max(cfg.move_min_px, cfg.move_scale_frac * self.scale)
        return net >= threshold and net / max(path, 1e-6) >= cfg.move_path_ratio

    def label(self):
        return max(self.class_votes.items(), key=lambda item: item[1])[0]


class MotionTracker:
    def __init__(self, config, frame_shape):
        self.config = config
        self.kalman = BoxKalman(config)
        self.frame_height, self.frame_width = frame_shape
        self.tracks = []
        self.finished = []
        self.next_internal_id = 1
        self.next_public_id = 1

    def step(self, frame_idx, detections, features, prev_to_cur, cur_to_ref):
        cfg = self.config
        for track in self.tracks:
            track.warp(prev_to_cur)
            track.predict(self.kalman)

        scores = detections.scores
        high_ids = np.flatnonzero(scores >= cfg.high_conf).tolist()
        low_ids = np.flatnonzero((scores >= cfg.low_conf) & (scores < cfg.high_conf)).tolist()

        all_tracks = list(range(len(self.tracks)))
        first_matches, left_tracks, left_high = self.associate(
            all_tracks, high_ids, detections, features, 1.0, cfg.max_cost
        )
        matched_boxes = []
        for track_idx, det_idx in first_matches:
            self.apply_match(track_idx, det_idx, detections, features, frame_idx, cur_to_ref)
            matched_boxes.append(detections.boxes[det_idx])

        second_pool = [i for i in left_tracks if self.tracks[i].confirmed or self.tracks[i].hits >= 2]
        second_matches, _, _ = self.associate(
            second_pool, low_ids, detections, features, cfg.low_stage_gate, cfg.low_stage_max_cost
        )
        for track_idx, det_idx in second_matches:
            self.apply_match(track_idx, det_idx, detections, features, frame_idx, cur_to_ref)
            matched_boxes.append(detections.boxes[det_idx])

        self.spawn(left_high, matched_boxes, detections, features, frame_idx, cur_to_ref)
        self.prune()

    def apply_match(self, track_idx, det_idx, detections, features, frame_idx, cur_to_ref):
        track = self.tracks[track_idx]
        track.update(
            self.kalman,
            detections.boxes[det_idx],
            detections.scores[det_idx],
            detections.classes[det_idx],
            features[det_idx],
            frame_idx,
            cur_to_ref,
        )
        self.try_confirm(track)

    def try_confirm(self, track):
        cfg = self.config
        if track.confirmed:
            return
        if track.hits >= cfg.min_hits and track.moving_streak >= cfg.min_moving_streak:
            track.confirmed = True
            track.public_id = self.next_public_id
            self.next_public_id += 1
            for observation in track.pending:
                observation.moving = True
            track.emitted = list(track.pending)
            track.pending.clear()

    def spawn(self, det_ids, matched_boxes, detections, features, frame_idx, cur_to_ref):
        cfg = self.config
        for det_idx in det_ids:
            box = detections.boxes[det_idx]
            if matched_boxes:
                overlaps = iou_matrix(box[None, :], np.asarray(matched_boxes))
                if overlaps.max() > cfg.duplicate_iou:
                    continue
            centre = (box[:2] + box[2:]) / 2.0
            track = Track(
                self.next_internal_id,
                box,
                detections.scores[det_idx],
                detections.classes[det_idx],
                features[det_idx],
                frame_idx,
                apply_affine(centre, cur_to_ref),
                self.kalman,
                cfg,
            )
            self.next_internal_id += 1
            self.tracks.append(track)
            matched_boxes.append(box)

    def prune(self):
        survivors = []
        for track in self.tracks:
            if self.should_remove(track):
                if track.confirmed:
                    self.finished.append(track)
            else:
                survivors.append(track)
        self.tracks = survivors

    def should_remove(self, track):
        cfg = self.config
        lost = track.time_since_update
        if lost == 0:
            return False
        cx, cy = track.mean[0], track.mean[1]
        margin = cfg.border_margin
        outside = cx < -margin or cy < -margin or cx > self.frame_width + margin or cy > self.frame_height + margin
        if outside:
            return True
        if track.confirmed:
            return lost > cfg.max_lost
        if track.hits < cfg.min_hits:
            return lost > cfg.tentative_max_lost
        return lost > cfg.static_max_lost

    def associate(self, track_ids, det_ids, detections, features, gate_scale, max_cost):
        if len(track_ids) == 0 or len(det_ids) == 0:
            return [], list(track_ids), list(det_ids)
        cost = self.cost_matrix(track_ids, det_ids, detections, features, gate_scale)
        rows, cols = linear_sum_assignment(cost)
        matches = []
        used_rows = set()
        used_cols = set()
        for row, col in zip(rows, cols):
            if cost[row, col] <= max_cost:
                matches.append((track_ids[row], det_ids[col]))
                used_rows.add(row)
                used_cols.add(col)
        left_tracks = [track_ids[r] for r in range(len(track_ids)) if r not in used_rows]
        left_dets = [det_ids[c] for c in range(len(det_ids)) if c not in used_cols]
        return matches, left_tracks, left_dets

    def cost_matrix(self, track_ids, det_ids, detections, features, gate_scale):
        cfg = self.config
        tracks = [self.tracks[i] for i in track_ids]
        boxes = detections.boxes[det_ids].astype(np.float64)
        det_values = xyxy_to_cxcywh(boxes)
        det_centre = det_values[:, :2]
        det_size = np.maximum(det_values[:, 2:], 1.0)

        states = np.stack([t.mean for t in tracks])
        pred_centre = states[:, :2]
        pred_size = np.maximum(states[:, 2:4], 1.0)
        velocity = states[:, 4:6]
        scales = np.array([t.scale for t in tracks])
        sigmas = np.array([t.position_sigma() for t in tracks])
        hits = np.array([t.hits for t in tracks])
        missed = np.array([max(t.time_since_update - 1, 0) for t in tracks], dtype=np.float64)

        base = np.where(hits >= 2, cfg.gate_known, cfg.gate_new) * scales
        gate = (base + cfg.gate_sigma * sigmas) * (1.0 + cfg.gate_growth * missed) * gate_scale
        gate = gate[:, None]

        offset = det_centre[None, :, :] - pred_centre[:, None, :]
        distance = np.linalg.norm(offset, axis=2)
        inside = distance <= gate
        distance_cost = np.clip(distance / gate, 0.0, 1.0)

        size_gap = 0.5 * (
            np.abs(np.log(det_size[None, :, 0] / pred_size[:, None, 0]))
            + np.abs(np.log(det_size[None, :, 1] / pred_size[:, None, 1]))
        )
        size_cost = np.clip(size_gap / np.log(cfg.size_ratio_limit), 0.0, 1.0)

        iou_cost = 1.0 - iou_matrix(cxcywh_to_xyxy(states[:, :4]), boxes)

        track_features = np.stack([t.feature for t in tracks])
        overlap = np.sqrt(track_features) @ np.sqrt(np.asarray(features)[det_ids]).T
        appearance_cost = np.sqrt(np.clip(1.0 - overlap, 0.0, 1.0))

        last_centre = np.stack([t.last_centre for t in tracks])
        displacement = det_centre[None, :, :] - last_centre[:, None, :]
        displacement_norm = np.linalg.norm(displacement, axis=2)
        speed = np.linalg.norm(velocity, axis=1)
        denominator = np.maximum(speed[:, None] * displacement_norm, 1e-6)
        cosine = (velocity[:, None, :] * displacement).sum(axis=2) / denominator
        direction_valid = (speed[:, None] >= cfg.direction_min_speed) & (displacement_norm >= cfg.direction_min_disp)
        direction_cost = np.where(direction_valid, (1.0 - np.clip(cosine, -1.0, 1.0)) / 2.0, 0.0)

        total = (
            cfg.weight_distance * distance_cost
            + cfg.weight_size * size_cost
            + cfg.weight_appearance * appearance_cost
            + cfg.weight_iou * iou_cost
            + cfg.weight_direction * direction_cost
        )
        return np.where(inside, total, BLOCKED_COST)

    def all_confirmed_tracks(self):
        return self.finished + [t for t in self.tracks if t.confirmed]

    def results(self):
        cfg = self.config
        by_frame = {}
        for track in self.all_confirmed_tracks():
            class_id = track.label()
            observations = [o for o in track.emitted if o.moving or cfg.emit_paused]
            for index, observation in enumerate(observations):
                self.add_output(by_frame, track.public_id, observation, class_id, True)
                if index + 1 < len(observations):
                    following = observations[index + 1]
                    gap = following.frame - observation.frame
                    if 1 < gap <= cfg.interpolate_gap + 1:
                        for step in range(1, gap):
                            ratio = step / gap
                            box = (1.0 - ratio) * observation.box + ratio * following.box
                            filler = Observation(observation.frame + step, box, observation.score, observation.moving)
                            self.add_output(by_frame, track.public_id, filler, class_id, False)
        return by_frame

    @staticmethod
    def add_output(by_frame, track_id, observation, class_id, observed):
        entry = TrackOutput(track_id, observation.box, observation.score, class_id, observed, observation.moving)
        by_frame.setdefault(observation.frame, []).append(entry)
