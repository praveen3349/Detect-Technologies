import json
import os
import platform
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .config import CLASS_NAMES, PipelineConfig, SMALL_MAX_SIDE, TARGET_FPS
from .pipeline import TrackingPipeline
from .video_io import VideoError, effective_fps, expected_frames, input_notes, iter_conformed_frames, probe_video
from .visualize import render_video, small_target_statistics


def write_mot_file(path, results, observed_only=False):
    with open(path, "w") as handle:
        for frame in sorted(results):
            for item in sorted(results[frame], key=lambda o: o.track_id):
                if observed_only and not item.observed:
                    continue
                x1, y1, x2, y2 = item.box
                handle.write(
                    f"{frame + 1},{item.track_id},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{item.score:.3f},-1,-1,-1\n"
                )


def cpu_name():
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def memory_gb():
    try:
        with open("/proc/meminfo") as handle:
            match = re.search(r"MemTotal:\s+(\d+)", handle.read())
            if match:
                return round(int(match.group(1)) / 1024 / 1024, 1)
    except OSError:
        pass
    return None


def hardware_report():
    report = {"cpu": cpu_name(), "ram_gb": memory_gb(), "platform": platform.platform(), "gpu": None}
    try:
        import torch

        report["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["gpu"] = f"{props.name} ({props.total_memory / 1024 ** 3:.1f} GB)"
    except ImportError:
        report["torch"] = None
    return report


def gpu_available():
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


DETECTORS = {}
TRACKING_SHARE = 0.9
RUNS_KEPT = 10
TRACK_TABLE_HEADERS = ["ID", "Type", "Start", "End", "Seconds", "Size (px)", "Small"]


class RunCancelled(Exception):
    pass


@dataclass
class RunOptions:
    use_tiles: bool = True
    show_paused: bool = True
    max_seconds: float = 0.0


def get_detector(config):
    from .detector import SmallObjectDetector

    key = (config.weights, config.device)
    if key not in DETECTORS:
        DETECTORS[key] = SmallObjectDetector(config)
    DETECTORS[key].config = config
    return DETECTORS[key]


def new_output_dir(root):
    os.makedirs(root, exist_ok=True)
    runs = sorted(name for name in os.listdir(root) if name.startswith("run_"))
    for name in runs[: max(0, len(runs) - RUNS_KEPT + 1)]:
        shutil.rmtree(os.path.join(root, name), ignore_errors=True)
    base = os.path.join(root, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    path, suffix = base, 1
    while os.path.exists(path):
        suffix += 1
        path = f"{base}_{suffix}"
    os.makedirs(path)
    return path


def track_table(results):
    tracks = {}
    for frame in sorted(results):
        for item in results[frame]:
            if item.observed:
                tracks.setdefault(item.track_id, []).append((frame, item))
    rows = []
    for track_id in sorted(tracks):
        entries = tracks[track_id]
        sizes = [max(i.box[2] - i.box[0], i.box[3] - i.box[1]) for _, i in entries]
        typical = float(np.median(sizes))
        first, last = entries[0][0], entries[-1][0]
        rows.append([
            track_id,
            CLASS_NAMES.get(entries[0][1].class_id, str(entries[0][1].class_id)),
            first + 1,
            last + 1,
            round((last - first + 1) / TARGET_FPS, 1),
            round(typical, 1),
            "yes" if typical < SMALL_MAX_SIDE else "no",
        ])
    return rows


def run_video(video_path, options, output_root="outputs", report=None, should_cancel=None):
    def notify(fraction, text):
        if report is not None:
            report(min(max(fraction, 0.0), 1.0), text)

    def check_cancel():
        if should_cancel is not None and should_cancel():
            raise RunCancelled()

    properties = probe_video(video_path)
    limit = int(options.max_seconds * TARGET_FPS) if options.max_seconds > 0 else None
    expected = expected_frames(properties)
    total = min(expected, limit) if expected and limit else expected or limit

    notify(0.0, "Loading detector")
    config = PipelineConfig()
    config.detector.use_tiles = options.use_tiles
    config.tracker.emit_paused = options.show_paused
    pipeline = TrackingPipeline(config, detector=get_detector(config.detector))

    started = time.perf_counter()
    processed = 0
    for frame in iter_conformed_frames(video_path):
        if limit is not None and processed >= limit:
            break
        check_cancel()
        pipeline.process(frame)
        processed += 1
        share = min(processed / total, 1.0) if total else 0.0
        notify(TRACKING_SHARE * share, f"Tracking frame {processed}" + (f" of {total}" if total else ""))
    if processed == 0:
        raise VideoError("No frames could be read from this video.")
    wall_seconds = time.perf_counter() - started

    results = pipeline.results()
    output_dir = new_output_dir(output_root)
    try:
        tracks_path = os.path.join(output_dir, "tracks.txt")
        write_mot_file(tracks_path, results)
        video_out = os.path.join(output_dir, "annotated.mp4")
        render_video(
            video_path, results, video_out, effective_fps(properties["fps"]), max_frames=processed,
            on_frame=lambda index: notify(TRACKING_SHARE + (1 - TRACKING_SHARE) * index / processed, "Rendering video"),
            should_cancel=lambda: should_cancel is not None and should_cancel(),
        )
        check_cancel()
        timing = pipeline.timing_summary(skip=2 if processed > 4 else 0)
        summary = {
            "input": {key: properties[key] for key in ("width", "height", "fps", "duration")},
            "notes": input_notes(properties),
            "frames_processed": processed,
            "wall_seconds": round(wall_seconds, 2),
            "timing_ms_per_frame": {name: round(value, 2) for name, value in timing.items()},
            "targets": small_target_statistics(results),
            "hardware": hardware_report(),
            "settings": {"weights": config.detector.weights, "tiled_detection": options.use_tiles,
                         "show_paused": options.show_paused},
        }
        summary_path = os.path.join(output_dir, "summary.json")
        with open(summary_path, "w") as handle:
            json.dump(summary, handle, indent=2)
    except BaseException:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise
    notify(1.0, "Done")
    return {
        "output_dir": output_dir,
        "video_path": video_out,
        "tracks_path": tracks_path,
        "summary_path": summary_path,
        "summary": summary,
        "table": track_table(results),
    }
