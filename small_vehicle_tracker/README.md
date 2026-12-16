# Small Vehicle Detection and Tracking

Finds small moving two-wheelers (bikes, motorbikes) in traffic video, gives each one a stable ID, and writes an annotated video. Parked vehicles never get an ID.

## Run

```
pip install -r requirements.txt
python app.py
```

This opens a web page at http://127.0.0.1:7860. Upload a video, press **Run tracking**, and the annotated video plays on the page. A table lists every track, and the video, a MOT-format `tracks.txt` and `summary.json` can be downloaded. Each run is also saved in `outputs/` (the last 10 are kept).

Without the page: `python app.py --video clip.mp4 [--fast] [--seconds 10]`.

Any resolution and frame rate is accepted. Frames are resampled to 10 FPS and scaled to 1280x720, with black bars if the aspect ratio differs. The first run downloads YOLO weights if `yolo11s.pt` is missing.

## Data

`SOURCE: <where the clip came from, licence, start time>` (fill in before submitting).

The sample in `videos/` is a 1920x1080, 30 FPS, 17 s traffic clip. It is only a demo: it is shorter than the 30 s the brief asks for. The submission clip should be at least 30 s, with many bikes under 40x40 px and some occlusion or crossing.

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

## Where it fails

Seen on the sample clip in Fast mode (27 tracks in 80 frames):

1. **Occlusion by large vehicles.** One bike goes behind a truck for 10 frames and comes back 318 px away, about twice its earlier speed, so the ID may have passed to a different bike.
2. **Tiny distant bikes.** Riders of 10 to 15 px far from the camera are mostly missed in Fast mode. I did not measure how many tiling recovers.
3. **Dense queues.** Bikes packed at a stop line are detected inconsistently from frame to frame, so some tracks break and restart.
4. **No accuracy number.** I have no hand labels for a real clip, so I judged quality by eye and with a synthetic test, not with IDF1 or HOTA.

## With another week

Label a few hundred frames from this camera and fine-tune the detector on rider-plus-bike boxes. Score the tracker with IDF1 or HOTA and tune thresholds on that score instead of by eye. Then add appearance re-identification so IDs survive occlusions longer than about 1 s.
