import numpy as np

from .config import TWO_WHEELER_CLASSES
from .structures import Detections


def family_of(class_id):
    return 0 if int(class_id) in TWO_WHEELER_CLASSES else int(class_id) + 100


def greedy_suppress(boxes, scores, iou_threshold, containment_threshold):
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        best = order[0]
        keep.append(int(best))
        if order.size == 1:
            break
        rest = order[1:]
        top_left = np.maximum(boxes[best, :2], boxes[rest, :2])
        bottom_right = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        overlap = np.clip(bottom_right - top_left, 0.0, None)
        inter = overlap[:, 0] * overlap[:, 1]
        area_best = max((boxes[best, 2] - boxes[best, 0]) * (boxes[best, 3] - boxes[best, 1]), 1e-9)
        area_rest = np.maximum((boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]), 1e-9)
        iou = inter / (area_best + area_rest - inter + 1e-9)
        containment = inter / np.minimum(area_best, area_rest)
        drop = (iou > iou_threshold) | (containment > containment_threshold)
        order = rest[~drop]
    return np.array(keep, dtype=np.int64)


def merge_detections(boxes, scores, classes, config, frame_width, frame_height):
    if len(boxes) == 0:
        return Detections.empty()
    boxes = np.asarray(boxes, dtype=np.float32).copy()
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int64)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, frame_width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, frame_height)
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    valid = (widths >= config.min_box_side) & (heights >= config.min_box_side)
    boxes, scores, classes = boxes[valid], scores[valid], classes[valid]
    if len(boxes) == 0:
        return Detections.empty()
    families = np.array([family_of(c) for c in classes])
    kept = []
    for family in np.unique(families):
        members = np.flatnonzero(families == family)
        chosen = greedy_suppress(boxes[members], scores[members], config.merge_iou, config.merge_containment)
        kept.extend(members[chosen].tolist())
    kept = np.array(sorted(kept), dtype=np.int64)
    return Detections(boxes[kept], scores[kept], classes[kept])
