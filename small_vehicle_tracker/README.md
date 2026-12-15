# Small Vehicle Detection and Tracking

Detects and tracks small moving two-wheelers (bikes, motorbikes) in traffic video and writes an annotated video with stable track IDs. Parked vehicles never get an ID.

## Run

```
pip install -r requirements.txt
python app.py
```

Put your video (mp4, avi, mov, mkv, m4v or webm) in the same folder as `app.py`, or in a `videos` folder next to it. `app.py` picks it up automatically. If it finds none, it asks you to type the path. You can still pass a path directly with `python app.py --video path/to/video.mp4`.

Any input video works. If it is not 1280x720 at 10 FPS, `app.py` resizes it and resamples it to 1280x720 at 10 FPS before processing.

Outputs go to `outputs/`:
- `annotated.mp4` boxes, track IDs and short trails
- `tracks.txt` tracks in MOT format (frame, id, x, y, w, h, score)
- `summary.json` frames processed, speed per stage, hardware, and how many targets are under 40x40 px

Options:
- `--device cpu` or `--device 0` to choose the hardware (default uses the GPU if present)
- `--no-tiles` is faster but weaker on tiny objects
- `--weights yolo11m.pt` uses a larger detector
- `--hide-paused` hides vehicles that stopped after moving
- `--max-frames 100` processes only the first frames

The YOLO weights download automatically on first run.

## Approach

Detection. YOLO11s (COCO bicycle and motorcycle classes). It runs on the full frame and on overlapping 512 px tiles upscaled to 800 px, so a 25 px bike reaches the network at about 39 px. Boxes cut off by a tile edge are dropped, and the results are merged with a custom non-maximum suppression. Bicycle and motorcycle are treated as one two-wheeler family, since the detector confuses them.

Tracker (written from scratch with numpy and scipy).
- Motion model: constant-velocity Kalman filter on box centre, size and velocity, with noise scaled to object size.
- Camera motion: optical flow on background features plus a robust similarity fit. Track positions are corrected for it, so a shaking camera does not make parked vehicles look like they move.
- Association: Hungarian matching on a cost made mostly of normalised distance to the predicted position, plus size, colour histogram, IoU and heading consistency. IoU is a small term because tiny fast objects rarely overlap their own previous box at 10 FPS.
- Two stages: confident detections match first, then leftover tracks try low-confidence detections.
- Birth: a new object becomes a track only after at least 4 hits and 2 consecutive frames of real movement. Its first frames are added back to the output once confirmed.
- Death: unconfirmed tracks die after 2 missed frames, confirmed tracks after 10 (1 second) or when they leave the frame. Gaps of up to 6 frames are interpolated.

Definitions. Small means longest box side under 40 px. Moving means the camera-corrected centre travels at least max(8 px, 0.3 x object size) over an 8-frame window along a mostly straight path, which rejects detector jitter on parked vehicles.

## Known limits

- Riders close together at similar speed and colour can swap IDs.
- Occlusions longer than about 1 second end the track, and the vehicle returns with a new ID.
- Very slow vehicles (under about 1.5 px per frame) are treated as stationary.
- Tiny, blurred or low-contrast bikes can be missed by the detector.
- Thresholds are in `svt/config.py`.
