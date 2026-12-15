import numpy as np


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
