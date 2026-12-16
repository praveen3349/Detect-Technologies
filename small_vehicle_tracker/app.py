import argparse
import asyncio
import html
import logging
import os
import sys
import threading

import gradio as gr

from svt.config import SMALL_MAX_SIDE
from svt.runner import TRACK_TABLE_HEADERS, RunCancelled, RunOptions, run_video
from svt.runner import gpu_available
from svt.video_io import VideoError, input_notes, probe_video

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(BASE_DIR, "videos")
OUTPUT_ROOT = os.path.join(BASE_DIR, "outputs")
MODES = ["Accurate (tiled detection)", "Fast (full frame only)"]
STOP_REQUESTED = threading.Event()
LOG = logging.getLogger("svt.app")

VIDEO_TYPES = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")

FORCE_LIGHT_JS = """
() => {
    const url = new URL(window.location.href);
    if (url.searchParams.get("__theme") !== "light") {
        url.searchParams.set("__theme", "light");
        window.location.replace(url.toString());
    }
}
"""

PAGE_CSS = """
.gradio-container {max-width: 1250px !important; margin: 0 auto !important; background: rgb(247, 249, 252) !important;}
.app-title {font-size: 1.7rem; font-weight: 700; margin: 4px 0 0; color: rgb(24, 34, 52);}
.app-subtitle {color: rgb(86, 98, 118); margin: 2px 0 14px;}
.step {font-weight: 600; color: rgb(24, 34, 52); margin: 2px 0 6px;}
.stat-grid {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 6px 0 8px;}
@media (max-width: 1000px) {.stat-grid {grid-template-columns: repeat(2, minmax(0, 1fr));}}
.stat-card {border: 1px solid rgb(220, 227, 238); border-radius: 12px; padding: 14px 16px; background: white;}
.stat-value {font-size: 1.6rem; font-weight: 700; line-height: 1.2; color: rgb(24, 34, 52);}
.stat-label {font-size: 0.85rem; color: rgb(86, 98, 118);}
.hint {color: rgb(86, 98, 118); padding: 8px 2px;}
.upload-info {color: rgb(86, 98, 118); font-size: 0.9rem;}
.gradio-container table th, .gradio-container table th * {white-space: nowrap !important; font-family: inherit !important;}
.gradio-container table td {font-family: inherit !important;}
"""

THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate").set(
    body_background_fill="rgb(247, 249, 252)",
    block_background_fill="white",
    block_border_color="rgb(220, 227, 238)",
    body_text_color="rgb(24, 34, 52)",
)

HEADER = """
<div class="app-title">Small Vehicle Tracker</div>
<div class="app-subtitle">Find and follow small moving two-wheelers in a traffic video. Parked vehicles are ignored.</div>
"""

WAITING = '<div class="hint">Results will appear here after tracking finishes.</div>'


def stat_card(value, label):
    return f'<div class="stat-card"><div class="stat-value">{value}</div><div class="stat-label">{label}</div></div>'


def render_stats(summary):
    targets = summary["targets"]
    hardware = summary["hardware"]
    device = html.escape(hardware["gpu"] or f"CPU, {hardware['cpu']}")
    cards = [
        stat_card(targets["tracks"], "vehicles tracked"),
        stat_card(targets["small_tracks"], f"small (under {int(SMALL_MAX_SIDE)} px)"),
        stat_card(f"{summary['timing_ms_per_frame']['fps']:.1f}", "frames per second"),
        stat_card(f"{summary['wall_seconds']:.0f} s", f"for {summary['frames_processed']} frames"),
    ]
    text = f'<div class="stat-grid">{"".join(cards)}</div><div class="hint">Run on {device}.</div>'
    if targets["tracks"] == 0:
        text += '<div class="hint">No moving two-wheelers were found. Try the accurate mode or a clearer clip.</div>'
    return text


def describe_upload(path):
    if not path:
        return ""
    try:
        info = probe_video(path)
    except VideoError as error:
        return f"**{error}**"
    parts = [f"{info['width']}x{info['height']}", f"{info['fps']:.1f} FPS" if info["fps"] else "unknown FPS"]
    if info["duration"]:
        parts.append(f"{info['duration']:.1f} s")
    return " | ".join(parts) + "\n\n" + "\n".join(f"- {note}" for note in input_notes(info))


def idle(outcome=None):
    run = gr.update(interactive=True)
    stop = gr.update(interactive=False)
    if outcome is None:
        return run, stop, None, WAITING, [], None
    files = [outcome["video_path"], outcome["tracks_path"], outcome["summary_path"]]
    return run, stop, outcome["video_path"], render_stats(outcome["summary"]), outcome["table"], files


def process(video_path, mode, seconds, show_paused, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Please upload a video first.")
    STOP_REQUESTED.clear()
    options = RunOptions(use_tiles=mode == MODES[0], show_paused=bool(show_paused), max_seconds=float(seconds or 0))
    yield (gr.update(interactive=False), gr.update(interactive=True), None, WAITING, [], None)
    try:
        outcome = run_video(video_path, options, OUTPUT_ROOT, lambda fraction, text: progress(fraction, desc=text),
                            STOP_REQUESTED.is_set)
    except RunCancelled:
        gr.Info("Stopped.")
        yield idle()
        return
    except (VideoError, RuntimeError) as error:
        yield idle()
        raise gr.Error(str(error))
    except Exception:
        LOG.exception("tracking failed")
        yield idle()
        raise gr.Error("Something went wrong while processing this video. The details are in the console.")
    yield idle(outcome)


def sample_videos():
    if not os.path.isdir(VIDEO_DIR):
        return []
    return [os.path.join(VIDEO_DIR, name) for name in sorted(os.listdir(VIDEO_DIR)) if name.lower().endswith(VIDEO_TYPES)]


def build_interface():
    with gr.Blocks(title="Small Vehicle Tracker") as demo:
        gr.HTML(HEADER)
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=320):
                gr.HTML('<div class="step">1. Add a video</div>')
                video_in = gr.Video(label="Input video", sources=["upload"], height=260)
                upload_info = gr.Markdown(elem_classes="upload-info")
                samples = sample_videos()
                if samples:
                    gr.Examples(examples=[[path] for path in samples], inputs=[video_in], label="Or try the sample video")
                gr.HTML('<div class="step">2. Choose settings</div>')
                mode = gr.Radio(MODES, value=MODES[0] if gpu_available() else MODES[1], label="Detection mode",
                                info="Accurate finds tinier vehicles but is slow without a GPU.")
                with gr.Accordion("More options", open=False):
                    seconds = gr.Number(value=0, minimum=0, precision=0, label="Only process the first N seconds",
                                        info="0 means the whole video.")
                    show_paused = gr.Checkbox(value=True, label="Show vehicles that stopped after moving (grey)")
                gr.HTML('<div class="step">3. Run</div>')
                with gr.Row():
                    run_button = gr.Button("Run tracking", variant="primary", scale=3)
                    stop_button = gr.Button("Stop", scale=1, interactive=False)
            with gr.Column(scale=3):
                video_out = gr.Video(label="Annotated video", interactive=False, height=430, autoplay=True)
                stats = gr.HTML(WAITING)
                with gr.Tabs():
                    with gr.Tab("Tracks"):
                        gr.Markdown("Start and End are frame numbers. Size is the typical longest side of the box. "
                                    f"Small means under {int(SMALL_MAX_SIDE)} px.", elem_classes="upload-info")
                        table = gr.Dataframe(headers=TRACK_TABLE_HEADERS, interactive=False, wrap=False, max_height=420,
                                             column_widths=["8%", "20%", "13%", "13%", "16%", "17%", "13%"])
                    with gr.Tab("Downloads"):
                        files = gr.File(label="Annotated video, tracks (MOT format) and summary", file_count="multiple")
        video_in.change(describe_upload, inputs=video_in, outputs=upload_info)
        run_button.click(process, inputs=[video_in, mode, seconds, show_paused],
                         outputs=[run_button, stop_button, video_out, stats, table, files])
        stop_button.click(STOP_REQUESTED.set, queue=False)
    return demo


def quiet_windows_resets():
    
    if sys.platform == "win32" and sys.version_info < (3, 14):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    class DropConnectionReset(logging.Filter):
        def filter(self, record):
            error = record.exc_info[1] if record.exc_info else None
            return not isinstance(error, ConnectionResetError)

    logging.getLogger("asyncio").addFilter(DropConnectionReset())


def run_headless(video_path, fast, seconds):
    options = RunOptions(use_tiles=not fast, max_seconds=float(seconds))
    outcome = run_video(video_path, options, OUTPUT_ROOT,
                        lambda fraction, text: print(f"{fraction * 100:5.1f}%  {text}", end="\r"))
    summary = outcome["summary"]
    print()
    print(f"{summary['targets']['tracks']} vehicles tracked, {summary['targets']['small_tracks']} of them small")
    print(f"{summary['frames_processed']} frames in {summary['wall_seconds']} s "
          f"({summary['timing_ms_per_frame']['fps']:.1f} FPS)")
    print("results saved in", outcome["output_dir"])


def main():
    parser = argparse.ArgumentParser(description="Small vehicle detection and tracking")
    parser.add_argument("--video", help="process this video without opening the web page")
    parser.add_argument("--fast", action="store_true", help="skip tiled detection (default on CPU-only machines)")
    parser.add_argument("--seconds", type=float, default=0.0, help="only process the first N seconds")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    if args.video:
        try:
            run_headless(args.video, args.fast, args.seconds)
        except (VideoError, RuntimeError) as error:
            raise SystemExit(f"Error: {error}")
        return
    quiet_windows_resets()
    demo = build_interface()
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_port=args.port, inbrowser=True, css=PAGE_CSS, theme=THEME, js=FORCE_LIGHT_JS,
                allowed_paths=[OUTPUT_ROOT, VIDEO_DIR])


if __name__ == "__main__":
    main()
