import cv2
import numpy as np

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
