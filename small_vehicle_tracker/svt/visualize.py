import colorsys
import os
from collections import defaultdict, deque

import cv2
import numpy as np

from .config import CLASS_NAMES, SMALL_MAX_SIDE, TARGET_FPS
from .video_io import encode_h264, iter_conformed_frames

PAUSED_COLOR = (150, 150, 150)
SHORT_NAMES = {1: "bike", 3: "moto"}


def color_for(track_id):
    hue = (track_id * 0.61803398875) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(blue * 255), int(green * 255), int(red * 255)


def draw_label(image, text, origin, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, 0.45, 1)
    x, y = origin
    top = y - text_h - baseline - 2
    if top < 0:
        top = y + 2
    cv2.rectangle(image, (x, top), (x + text_w + 4, top + text_h + baseline + 2), color, -1)
    cv2.putText(image, text, (x + 2, top + text_h + 1), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def render_video(video_path, results, output_path, fps=TARGET_FPS, trail_length=12, max_frames=None, on_frame=None,
                 should_cancel=None):
    raw_path = output_path + ".raw.mp4"
    writer = None
    trails = defaultdict(lambda: deque(maxlen=trail_length))
    frame_idx = 0
    seen_ids = set()
    try:
        for frame in iter_conformed_frames(video_path):
            if max_frames is not None and frame_idx >= max_frames:
                break
            if should_cancel is not None and should_cancel():
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            items = results.get(frame_idx, [])
            for item in items:
                seen_ids.add(item.track_id)
                x1, y1, x2, y2 = [int(round(v)) for v in item.box]
                centre = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                trails[item.track_id].append(centre)
                color = color_for(item.track_id) if item.moving else PAUSED_COLOR
                if len(trails[item.track_id]) > 1:
                    cv2.polylines(frame, [np.array(trails[item.track_id], dtype=np.int32)], False, color, 1, cv2.LINE_AA)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if item.observed else 1)
                name = SHORT_NAMES.get(item.class_id, CLASS_NAMES.get(item.class_id, str(item.class_id)))
                draw_label(frame, f"{item.track_id} {name}", (x1, y1), color)
            draw_status(frame, f"frame {frame_idx + 1}   active {len(items)}   total ids {len(seen_ids)}")
            writer.write(frame)
            frame_idx += 1
            if on_frame is not None:
                on_frame(frame_idx)
        if writer is not None:
            writer.release()
            writer = None
            encode_h264(raw_path, output_path)
    finally:
        if writer is not None:
            writer.release()
        if os.path.exists(raw_path):
            os.remove(raw_path)
    return frame_idx


def draw_status(image, text):
    height = image.shape[0]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, 0.55, 1)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, height - text_h - baseline - 14), (text_w + 24, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, dst=image)
    cv2.putText(image, text, (12, height - baseline - 6), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def small_target_statistics(results):
    sizes = defaultdict(list)
    for items in results.values():
        for item in items:
            if item.observed:
                width = item.box[2] - item.box[0]
                height = item.box[3] - item.box[1]
                sizes[item.track_id].append(max(width, height))
    if not sizes:
        return {"tracks": 0, "small_tracks": 0, "small_box_fraction": 0.0, "median_max_side_px": 0.0}
    small_tracks = [tid for tid, values in sizes.items() if np.median(values) < SMALL_MAX_SIDE]
    all_sizes = np.concatenate([np.array(v) for v in sizes.values()])
    return {
        "tracks": len(sizes),
        "small_tracks": len(small_tracks),
        "small_box_fraction": float((all_sizes < SMALL_MAX_SIDE).mean()),
        "median_max_side_px": float(np.median(all_sizes)),
    }
