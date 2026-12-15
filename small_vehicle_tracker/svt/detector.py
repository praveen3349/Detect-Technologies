import numpy as np

from .suppression import merge_detections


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


class SmallObjectDetector:
    def __init__(self, config):
        from ultralytics import YOLO

        self.config = config
        self.device = resolve_device(config.device)
        self.half = bool(config.half and self.device not in ("cpu", "mps"))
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
            half=self.half,
            verbose=False,
            max_det=300,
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
