# Task 4: Object Detection & Tracking
### YOLOv8 + SORT (Kalman Filter + Hungarian Algorithm)

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run
```bash
# Webcam (live)
python object_tracking.py --source 0

# Video file
python object_tracking.py --source your_video.mp4

# Save output video
python object_tracking.py --source your_video.mp4 --save

# Track only people (class 0) and cars (class 2)
python object_tracking.py --source your_video.mp4 --classes 0 2 --save

# Use medium model (more accurate, slower)
python object_tracking.py --source 0 --model m
```

## All Options
| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `0` | `0` = webcam, or path to video file |
| `--conf` | `0.45` | Detection confidence threshold |
| `--classes` | all | COCO class IDs to track (e.g. `0 2 7`) |
| `--model` | `n` | YOLOv8 size: n / s / m / l / x |
| `--save` | off | Save annotated output to `output_tracked.mp4` |
| `--no-trails` | off | Disable motion trail visualization |
| `--trail-len` | `30` | Trail length in frames |

## Common COCO Class IDs
| ID | Class | ID | Class |
|----|-------|----|-------|
| 0  | person | 2 | car |
| 1  | bicycle | 3 | motorcycle |
| 5  | bus | 7 | truck |
| 15 | cat | 16 | dog |

## Files
- `object_tracking.py` — Main pipeline (YOLO detection + SORT tracking + visualization)
- `sort.py` — SORT tracker implementation (Kalman Filter + Hungarian Algorithm)
- `requirements.txt` — Python dependencies
