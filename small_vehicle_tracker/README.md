# Small Vehicle Detection and Tracking

Finds small moving two-wheelers (bikes and motorbikes) in a traffic video, gives each one a stable ID, and writes an annotated video. Parked vehicles never get an ID.

<p align="center">
  <img width="1804" height="888" alt="Screenshot (226)" src="https://github.com/user-attachments/assets/9d1b032d-3cc7-485c-8643-18fb1cebcd0a" />
</p>

## Workflow

<p align="center">
  <img width="793" height="950" alt="architecture (2)" src="https://github.com/user-attachments/assets/8e4aa71b-0c7a-4cb9-98da-797c46b89e4c" />
</p>

## Run it

You need Python 3.10 or newer. A GPU makes it much faster but is not required.

```bash
pip install -r requirements.txt
python app.py
```

A browser tab opens at http://127.0.0.1:7860. If it does not, open that address yourself. The page always opens in the light theme.

## Using the web page

1. **Add a video.** Drop a file into the Input video box, or click the sample clip under "Or try the sample video". The page shows its size, frame rate and length.
2. **Choose settings.** Pick a detection mode. *Fast* uses the full frame only. *Accurate* also scans overlapping tiles, so it finds smaller vehicles but is slow without a GPU. Under "More options" you can limit the run to the first N seconds, which is handy for a quick test.
3. **Run.** Press **Run tracking** and wait. A progress bar shows how far along it is. **Stop** cancels the run.

When it finishes you get:

- the annotated video, which plays on the page
- four summary cards: vehicles tracked, how many are small, processing speed and total time
- a **Tracks** table with one row per vehicle: ID, type, start and end frame, seconds on screen, typical size in pixels and whether it counts as small
- a **Downloads** tab with the annotated video, a MOT-format `tracks.txt` and `summary.json`

Each run is also saved in `outputs/` (the last 10 are kept).

On a CPU, expect about 3 minutes for the 17 second sample in Fast mode. Accurate mode is several times slower, so try a short run first with "Only process the first N seconds".

Without the page: `python app.py --video clip.mp4 [--fast] [--seconds 10]`.

Any resolution and frame rate is accepted. Frames are resampled to 10 FPS and scaled to 1280x720, with black bars if the aspect ratio differs. The first run downloads YOLO weights if `yolo11s.pt` is missing.

## Data

`SOURCE: <where the clip came from, licence, start time>` (fill in before submitting).

The sample in `videos/` is a 1920x1080, 30 FPS, 17 s traffic clip. It is only a demo and is shorter than the 30 s the brief asks for. The submission clip should be at least 30 s, with many bikes under 40x40 px and some occlusion or crossing.

## Assumptions

- **Small:** longest box side under 40 px.
- **Moving:** after removing camera motion, the centre moves at least max(8 px, 0.3 x object size) over 8 detections along a mostly straight path. Detector jitter on a parked bike stays below this. Anything slower than about 1 px per frame counts as stationary.
- The camera is roughly fixed. Small shake is corrected, a large pan is not.

## Files

| File | Purpose |
|---|---|
| `app.py` | Web page and command line |
| `svt/config.py` | Settings and shared data classes |
| `svt/detector.py` | YOLO detection, tiling and box merging |
| `svt/pipeline.py` | Camera motion, colour features and the per-frame pipeline |
| `svt/tracker.py` | Kalman filter, matching and track logic |
| `svt/video_io.py`, `svt/visualize.py`, `svt/runner.py` | Video reading, drawing and running a job |
| `yolo11s.pt`, `videos/` | Model weights and a sample clip |

## Detection

YOLO11s, pretrained on COCO and limited to the bicycle and motorcycle classes. I picked it because it is fast enough for a single consumer GPU, the classes already exist, and the weights come with `ultralytics`. It is not fine-tuned, since I had no labelled data. The two classes are treated as one family because the model confuses them at this size.

Small objects: the frame is run once at 1280 px and again as six overlapping 512 px tiles upscaled to 800 px, so a 25 px bike reaches the network at about 39 px. Boxes cut by a tile edge are dropped, and the rest are merged with a custom non-maximum suppression that also removes boxes contained in a larger one.

## Tracker (numpy and scipy only)

- **Motion model:** constant-velocity Kalman filter on centre, size and velocity, with noise proportional to object size.
- **Camera motion:** optical flow on background points gives a similarity transform per frame, and track positions are corrected with it.
- **Association:** Hungarian matching on a cost of 0.5 distance to the prediction, 0.15 size, 0.15 colour histogram, 0.1 IoU and 0.1 heading. The distance gate scales with object size and widens with each missed frame. IoU is a small term because at 10 FPS a bike often moves farther than its own width between frames. A second pass lets low-confidence detections extend existing tracks but never start one.
- **Birth:** a track is confirmed after 4 hits including 2 consecutive moving frames. Its earlier frames are then added back.
- **Death:** unconfirmed tracks die after 2 misses. Confirmed ones die after 10 misses (1 s) or when they leave the frame. Gaps up to 6 frames are interpolated.

## Throughput

Measured on a 1080p / 30 FPS clip converted to 1280x720 at 10 FPS. Hardware: 1 vCPU Intel Xeon at 2.3 GHz, 4 GB RAM, no GPU.

| Mode | Speed | Per frame |
|---|---|---|
| Fast (full frame) | 1.6 FPS | detector 599 ms, camera motion 7 ms, colour features 2 ms, tracker 3 ms |
| Accurate (tiled) | 0.3 FPS | detector dominates |

The tracking code costs about 12 ms per frame. The detector is the bottleneck. I did not have a GPU, so there is no GPU figure and no 10 FPS claim. Replace this table with your own machine's numbers.
