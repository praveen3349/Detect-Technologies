import shutil
import subprocess

import cv2

from .config import TARGET_FPS, TARGET_SIZE


def open_video(path):
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    return capture


def video_properties(capture):
    return {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }


def check_input_spec(properties):
    warnings = []
    if (properties["width"], properties["height"]) != TARGET_SIZE:
        warnings.append(
            f"input is {properties['width']}x{properties['height']}, frames will be resized to {TARGET_SIZE[0]}x{TARGET_SIZE[1]}"
        )
    if abs(properties["fps"] - TARGET_FPS) > 0.5:
        warnings.append(f"input is {properties['fps']:.2f} FPS, the tracker is tuned for {TARGET_FPS:.0f} FPS")
    return warnings


def conform_frame(frame):
    if (frame.shape[1], frame.shape[0]) != TARGET_SIZE:
        return cv2.resize(frame, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    return frame


def iter_conformed_frames(path):
    capture = open_video(path)
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0 or abs(source_fps - TARGET_FPS) <= 0.5:
        source_fps = TARGET_FPS
    step = source_fps / TARGET_FPS
    position = 0
    output_index = 0
    while True:
        wanted = int(round(output_index * step))
        ok = True
        while position < wanted:
            ok = capture.grab()
            if not ok:
                break
            position += 1
        if not ok:
            break
        ok, frame = capture.read()
        if not ok:
            break
        position += 1
        output_index += 1
        yield conform_frame(frame)
    capture.release()


def reencode_h264(raw_path, final_path):
    if shutil.which("ffmpeg") is None:
        shutil.move(raw_path, final_path)
        return False
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", raw_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", final_path,
    ]
    completed = subprocess.run(command)
    if completed.returncode != 0:
        shutil.move(raw_path, final_path)
        return False
    return True
