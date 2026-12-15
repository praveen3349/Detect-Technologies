import argparse
import glob
import json
import os
import time

from svt.config import PipelineConfig, TARGET_FPS
from svt.metrics import write_mot_file
from svt.pipeline import TrackingPipeline
from svt.system_info import hardware_report
from svt.video_io import iter_conformed_frames, open_video, video_properties, check_input_spec
from svt.visualize import render_video, small_target_statistics


VIDEO_EXTENSIONS = ("mp4", "avi", "mov", "mkv", "m4v", "webm")


def find_video():
    base = os.path.dirname(os.path.abspath(__file__))
    found = []
    for folder in (base, os.path.join(base, "videos")):
        for extension in VIDEO_EXTENSIONS:
            found.extend(glob.glob(os.path.join(folder, f"*.{extension}")))
            found.extend(glob.glob(os.path.join(folder, f"*.{extension.upper()}")))
    found = [path for path in found if os.path.basename(path) != "VNTraffic_Original-video.mp4"]
    if found:
        chosen = max(found, key=os.path.getmtime)
        print(f"using video: {chosen}")
        return chosen
    entered = input("No video found in this folder. Enter the path to your video: ").strip().strip('"').strip("'")
    if not os.path.isfile(entered):
        raise SystemExit(f"file not found: {entered}")
    return entered


def parse_args():
    parser = argparse.ArgumentParser(description="Detect and track small moving vehicles in video")
    parser.add_argument("--video", default=None, help="path to the input video, optional")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--weights", default=None, help="YOLO weights, default yolo11s.pt")
    parser.add_argument("--device", default=None, help="cpu, 0, etc. Default picks the GPU if present")
    parser.add_argument("--no-tiles", action="store_true", help="faster, but weaker on tiny objects")
    parser.add_argument("--hide-paused", action="store_true", help="hide vehicles that stopped after moving")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


def build_config(args):
    config = PipelineConfig()
    if args.weights:
        config.detector.weights = args.weights
    if args.device:
        config.detector.device = args.device
    if args.no_tiles:
        config.detector.use_tiles = False
    if args.hide_paused:
        config.tracker.emit_paused = False
    return config


def main():
    args = parse_args()
    if args.video is None:
        args.video = find_video()
    config = build_config(args)
    os.makedirs(args.output_dir, exist_ok=True)

    probe = open_video(args.video)
    for warning in check_input_spec(video_properties(probe)):
        print("note:", warning)
    probe.release()

    pipeline = TrackingPipeline(config)
    started = time.perf_counter()
    processed = 0
    for frame in iter_conformed_frames(args.video):
        if args.max_frames is not None and processed >= args.max_frames:
            break
        pipeline.process(frame)
        processed += 1
        if processed % 20 == 0:
            print(f"processed {processed} frames, {pipeline.timing_summary(skip=2)['fps']:.1f} FPS")
    wall_seconds = time.perf_counter() - started

    results = pipeline.results()
    write_mot_file(os.path.join(args.output_dir, "tracks.txt"), results)
    render_video(args.video, results, os.path.join(args.output_dir, "annotated.mp4"), TARGET_FPS, max_frames=args.max_frames)

    summary = {
        "frames_processed": processed,
        "wall_seconds": round(wall_seconds, 2),
        "timing_ms_per_frame": pipeline.timing_summary(skip=2),
        "targets": small_target_statistics(results),
        "hardware": hardware_report(),
        "tiles_enabled": config.detector.use_tiles,
        "weights": config.detector.weights,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
