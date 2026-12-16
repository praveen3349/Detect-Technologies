import numpy as np

from .config import TWO_WHEELER_CLASSES, Detections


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


def resolve_device(requested):
    if requested != "auto":
        return requested
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def axis_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    stride = max(int(tile * (1.0 - overlap)), 1)
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def half_precision_args(enabled):
    
    if not enabled:
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT

    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


class SmallObjectDetector:
    def __init__(self, config):
        from ultralytics import YOLO

        self.config = config
        self.device = resolve_device(config.device)
        self.half = bool(config.half and self.device not in ("cpu", "mps"))
        self.precision = half_precision_args(self.half)
        self.model = YOLO(config.weights)
        self.classes = [int(c) for c in config.classes]
        self.origins = None
        self.origin_shape = None

    def tile_origins(self, width, height):
        if self.origin_shape != (width, height):
            tile = self.config.tile_size
            xs = axis_starts(width, tile, self.config.tile_overlap)
            ys = axis_starts(height, tile, self.config.tile_overlap)
            self.origins = [(x, y) for y in ys for x in xs]
            self.origin_shape = (width, height)
        return self.origins

    def run_model(self, images, image_size):
        return self.model.predict(
            images,
            imgsz=image_size,
            conf=self.config.conf_floor,
            iou=self.config.model_nms_iou,
            classes=self.classes,
            device=self.device,
            verbose=False,
            max_det=300,
            **self.precision,
        )

    @staticmethod
    def unpack(result):
        if result.boxes is None or len(result.boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = result.boxes.conf.cpu().numpy().astype(np.float32)
        classes = result.boxes.cls.cpu().numpy().astype(np.int64)
        return boxes, scores, classes

    def drop_truncated(self, boxes, origin, tile_w, tile_h, frame_w, frame_h):
        margin = self.config.tile_edge_margin
        x0, y0 = origin
        keep = np.ones(len(boxes), dtype=bool)
        if x0 > 0:
            keep &= boxes[:, 0] >= margin
        if y0 > 0:
            keep &= boxes[:, 1] >= margin
        if x0 + tile_w < frame_w:
            keep &= boxes[:, 2] <= tile_w - margin
        if y0 + tile_h < frame_h:
            keep &= boxes[:, 3] <= tile_h - margin
        return keep

    def detect(self, frame):
        frame_h, frame_w = frame.shape[:2]
        all_boxes, all_scores, all_classes = [], [], []

        full_result = self.run_model([frame], self.config.full_frame_size)[0]
        boxes, scores, classes = self.unpack(full_result)
        all_boxes.append(boxes)
        all_scores.append(scores)
        all_classes.append(classes)

        if self.config.use_tiles:
            tile = self.config.tile_size
            tile_w = min(tile, frame_w)
            tile_h = min(tile, frame_h)
            origins = self.tile_origins(frame_w, frame_h)
            crops = [np.ascontiguousarray(frame[y : y + tile_h, x : x + tile_w]) for x, y in origins]
            results = self.run_model(crops, self.config.tile_infer_size)
            for origin, result in zip(origins, results):
                boxes, scores, classes = self.unpack(result)
                if len(boxes) == 0:
                    continue
                keep = self.drop_truncated(boxes, origin, tile_w, tile_h, frame_w, frame_h)
                boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
                boxes[:, [0, 2]] += origin[0]
                boxes[:, [1, 3]] += origin[1]
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_classes.append(classes)

        return merge_detections(
            np.concatenate(all_boxes, axis=0),
            np.concatenate(all_scores, axis=0),
            np.concatenate(all_classes, axis=0),
            self.config,
            frame_w,
            frame_h,
        )
