import math
import os
import shutil
import subprocess

import cv2
import numpy as np

from .config import TARGET_FPS, TARGET_SIZE

FPS_TOLERANCE = 0.5


class VideoError(Exception):
    pass


def open_video(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoError("This file could not be opened as a video. It may be corrupt or in an unsupported format.")
    return capture


def video_properties(capture):
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    return {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": fps if math.isfinite(fps) and fps > 0 else 0.0,
        "frames": max(frames, 0),
    }


def probe_video(path):
    capture = open_video(path)
    try:
        properties = video_properties(capture)
        readable, frame = capture.read()
    finally:
        capture.release()
    if not readable or frame is None:
        raise VideoError("The video has no readable frames.")
    if properties["width"] <= 0 or properties["height"] <= 0:
        properties["height"], properties["width"] = frame.shape[:2]
    known = properties["fps"] > 0 and properties["frames"] > 0
    properties["duration"] = properties["frames"] / properties["fps"] if known else 0.0
    return properties


def sampling_step(source_fps):
    if source_fps <= 0 or abs(source_fps - TARGET_FPS) <= FPS_TOLERANCE:
        return 1.0
    return max(1.0, source_fps / TARGET_FPS)


def effective_fps(source_fps):
    if 0 < source_fps < TARGET_FPS - FPS_TOLERANCE:
        return float(source_fps)
    return float(TARGET_FPS)


def expected_frames(properties):
    if properties["frames"] <= 0:
        return None
    return max(1, math.ceil(properties["frames"] / sampling_step(properties["fps"])))


def input_notes(properties):
    notes = []
    width, height = properties["width"], properties["height"]
    if (width, height) != TARGET_SIZE:
        same_shape = abs(width / height - TARGET_SIZE[0] / TARGET_SIZE[1]) < 0.01
        suffix = "" if same_shape else ", with black bars to keep the aspect ratio"
        notes.append(f"{width}x{height} is scaled to {TARGET_SIZE[0]}x{TARGET_SIZE[1]}{suffix}.")
    fps = properties["fps"]
    if fps <= 0:
        notes.append("The frame rate is unknown, so frames are used as if the video were 10 FPS.")
    elif fps < TARGET_FPS - FPS_TOLERANCE:
        notes.append(f"{fps:.1f} FPS is below the 10 FPS the tracker is tuned for, so tracking may be less stable.")
    elif abs(fps - TARGET_FPS) > FPS_TOLERANCE:
        notes.append(f"{fps:.1f} FPS is resampled to {TARGET_FPS:.0f} FPS.")
    return notes


def conform_frame(frame):
    height, width = frame.shape[:2]
    target_w, target_h = TARGET_SIZE
    if (width, height) == TARGET_SIZE:
        return frame
    scale = min(target_w / width, target_h / height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    method = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=method)
    if (new_w, new_h) == TARGET_SIZE:
        return resized
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    left = (target_w - new_w) // 2
    top = (target_h - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def iter_conformed_frames(path):
    capture = open_video(path)
    try:
        step = sampling_step(float(capture.get(cv2.CAP_PROP_FPS)))
        position = 0
        output_index = 0
        while True:
            wanted = int(round(output_index * step))
            readable = True
            while position < wanted:
                readable = capture.grab()
                if not readable:
                    break
                position += 1
            if not readable:
                break
            readable, frame = capture.read()
            if not readable or frame is None:
                break
            position += 1
            output_index += 1
            yield conform_frame(frame)
    finally:
        capture.release()


def find_ffmpeg():
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def encode_h264(raw_path, final_path):
    executable = find_ffmpeg()
    if executable is None:
        raise RuntimeError("ffmpeg was not found, so the result cannot be made playable. Run: pip install imageio-ffmpeg")
    command = [
        executable, "-y", "-loglevel", "error", "-i", raw_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", final_path,
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0 or not os.path.exists(final_path):
        detail = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "unknown error"
        raise RuntimeError(f"The result video could not be encoded: {detail}")
