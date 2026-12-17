# Detect Technologies
 
Two small computer vision projects, each with a web page you can run locally. Open a project folder for its full README with the setup steps, design notes and test results.
 
| | Project | What it does | Details |
|---|---|---|---|
| 1 | **ViT Heatmap** | Shows which parts of a photo a Vision Transformer used to make its prediction | [Open the folder](vit_%20image) |
| 2 | **Small Vehicle Tracker** | Finds small moving bikes in a traffic video and follows each one with an ID | [Open the folder](small_vehicle_tracker) |
 
## 1. ViT Heatmap
 
- Method: gradient-weighted attention rollout, written from scratch with PyTorch hooks. No Grad-CAM or interpretability library.
- Shown next to two baselines: plain attention rollout and Grad-CAM on tokens.
- Tested with deletion and insertion curves, a four-object grid test, a class-sensitivity check and a model-randomisation test.
- Run: `pip install -r requirements.txt`, then `python app.py`, then open http://127.0.0.1:5000
 
Open [`vit_ image`](vit_%20image) to see the full README.
 
## 2. Small Vehicle Tracker
 
Upload a traffic video, press **Run tracking**, and get back an annotated video, a table of every track and downloadable result files. Parked vehicles never get an ID.
 
- Detection: YOLO11s on bicycle and motorcycle classes, with an optional tiled pass for tiny vehicles.
- Tracking: Kalman filter, Hungarian matching, camera-motion correction and a check that a vehicle really moves.
- Outputs: annotated video, `tracks.txt` in MOT format and `summary.json`.
- Run: `pip install -r requirements.txt`, then `python app.py`, then open http://127.0.0.1:7860
 
Open [`small_vehicle_tracker`](small_vehicle_tracker) to see the full README.
  
## Requirements
 
Python 3.10 or newer for both projects. A GPU is optional. Each project has its own `requirements.txt`, so install them separately, ideally in separate virtual environments.
 
