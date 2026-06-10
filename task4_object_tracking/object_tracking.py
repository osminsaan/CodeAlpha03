"""
Task 4: Object Detection and Tracking
======================================
- Real-time video input via webcam OR video file (OpenCV)
- YOLOv8 (pre-trained) for object detection
- SORT (Kalman Filter + Hungarian Algorithm) for multi-object tracking
- Bounding boxes with class labels and persistent track IDs
- On-screen FPS, object count, and per-track trail visualization
"""

import cv2
import numpy as np
import time
import sys
import os
import argparse
from collections import defaultdict
from ultralytics import YOLO

# Add local sort module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sort import Sort, KalmanBoxTracker


# ── Colour palette (one vibrant colour per track ID) ──────────────────────────
PALETTE = [
    (0, 255, 200), (123, 104, 238), (255, 99, 160), (255, 165, 0),
    (0, 200, 255), (180, 255, 50),  (255, 80,  80), (50, 220, 180),
    (200, 100, 255),(255, 220, 0),  (0, 180, 255),  (255, 130, 50),
]

def track_color(track_id: int):
    return PALETTE[int(track_id) % len(PALETTE)]


# ── Drawing helpers ────────────────────────────────────────────────────────────
def draw_box(frame, x1, y1, x2, y2, track_id, label, conf):
    color = track_color(track_id)
    # Filled header bar
    header_h = 22
    cv2.rectangle(frame, (x1, y1 - header_h), (x2, y1), color, -1)
    # Border box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    # Corner accents
    corner = 12
    thick = 3
    for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx + dx*corner, cy), color, thick)
        cv2.line(frame, (cx, cy), (cx, cy + dy*corner), color, thick)
    # Label text
    text = f"#{track_id} {label} {conf:.0%}"
    cv2.putText(frame, text, (x1 + 4, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (10, 10, 10), 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x1 + 4, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)


def draw_trail(frame, trail, color):
    pts = list(trail)
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        c = tuple(int(v * alpha) for v in color)
        cv2.line(frame, pts[i-1], pts[i], c, max(1, int(alpha * 3)), cv2.LINE_AA)


def draw_hud(frame, fps, total_objects, frame_num, source_label):
    h, w = frame.shape[:2]
    # Dark top HUD bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    # HUD text
    cv2.putText(frame, f"FPS: {fps:5.1f}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Objects: {total_objects}", (140, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 160, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Frame: {frame_num}", (295, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, source_label, (w - 220, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1, cv2.LINE_AA)
    # Accent line
    cv2.line(frame, (0, 42), (w, 42), (0, 255, 200), 1)


# ── Main pipeline ──────────────────────────────────────────────────────────────
def run(source=0, conf_threshold=0.45, classes=None, save_output=False,
        show_trails=True, trail_len=30, model_size='n'):
    """
    source        : 0 for webcam, or path to a video file
    conf_threshold: minimum YOLO confidence to pass to tracker
    classes       : list of COCO class IDs to keep (None = all)
    save_output   : write annotated video to disk
    show_trails   : draw motion trails behind tracked objects
    trail_len     : number of past centroids to draw
    model_size    : 'n'(nano) | 's'(small) | 'm'(medium) — speed vs accuracy
    """

    print(f"\n{'='*55}")
    print("  Task 4 — Object Detection & Tracking")
    print(f"  Model : YOLOv8{model_size}   |   SORT tracker")
    print(f"  Source: {'Webcam' if source == 0 else source}")
    print(f"  Conf  : {conf_threshold}   |   Trails: {show_trails}")
    print(f"{'='*55}\n")

    # ── Load YOLOv8 ──
    print("[INFO] Loading YOLOv8 model …")
    model = YOLO(f"yolov8{model_size}.pt")
    class_names = model.names
    print(f"[INFO] Model loaded — {len(class_names)} COCO classes\n")

    # ── Reset SORT tracker ID counter ──
    KalmanBoxTracker.count = 0
    tracker = Sort(max_age=5, min_hits=2, iou_threshold=0.3)

    # ── Open video source ──
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    source_label = "WEBCAM" if source == 0 else os.path.basename(str(source))
    print(f"[INFO] Stream: {W}x{H} @ {fps_src:.1f} fps")

    # ── Optional video writer ──
    writer = None
    out_path = None
    if save_output:
        out_path = "output_tracked.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps_src, (W, H))
        print(f"[INFO] Saving output to: {out_path}")

    # ── State ──
    trails      = defaultdict(lambda: [])   # track_id → list of (cx,cy)
    fps_smooth  = fps_src
    frame_count = 0
    t_start     = time.time()
    t_frame     = time.time()

    print("[INFO] Running — press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream.")
            break

        frame_count += 1

        # ── 1. YOLO Detection ──────────────────────────────────────
        results = model(frame, verbose=False, conf=conf_threshold,
                        classes=classes)[0]

        dets = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf  = float(box.conf[0])
            cls   = int(box.cls[0])
            dets.append([x1, y1, x2, y2, conf, cls])

        # ── 2. SORT Tracking ───────────────────────────────────────
        if dets:
            det_arr = np.array([[d[0],d[1],d[2],d[3],d[4]] for d in dets])
            tracks  = tracker.update(det_arr)           # (M, 5) → x1,y1,x2,y2,id
        else:
            tracks = tracker.update(np.empty((0, 5)))

        # Map detected boxes → class names by centroid proximity
        def closest_class(tx1,ty1,tx2,ty2):
            tcx, tcy = (tx1+tx2)/2, (ty1+ty2)/2
            best_cls, best_conf, best_d = 'object', 0., 1e9
            for d in dets:
                dcx, dcy = (d[0]+d[2])/2, (d[1]+d[3])/2
                dist = (tcx-dcx)**2 + (tcy-dcy)**2
                if dist < best_d:
                    best_d, best_cls, best_conf = dist, class_names[d[5]], d[4]
            return best_cls, best_conf

        # ── 3. Draw trails ─────────────────────────────────────────
        if show_trails:
            # Prune old trails
            active_ids = set(int(t[4]) for t in tracks)
            for tid in list(trails.keys()):
                if tid not in active_ids:
                    del trails[tid]

            for trk in tracks:
                x1,y1,x2,y2,tid = map(int, trk)
                cx, cy = (x1+x2)//2, (y1+y2)//2
                trails[tid].append((cx, cy))
                if len(trails[tid]) > trail_len:
                    trails[tid].pop(0)
                draw_trail(frame, trails[tid], track_color(tid))

        # ── 4. Draw bounding boxes ─────────────────────────────────
        for trk in tracks:
            x1,y1,x2,y2,tid = map(int, trk)
            label, conf = closest_class(x1,y1,x2,y2)
            draw_box(frame, x1, y1, x2, y2, tid, label, conf)

        # ── 5. HUD overlay ─────────────────────────────────────────
        now = time.time()
        inst_fps = 1.0 / max(now - t_frame, 1e-6)
        fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps
        t_frame = now
        draw_hud(frame, fps_smooth, len(tracks), frame_count, source_label)

        # ── 6. Display ─────────────────────────────────────────────
        cv2.imshow("Object Detection & Tracking — Task 4  [Q to quit]", frame)

        if writer:
            writer.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

        # Optional: slow down for file playback to match source FPS
        if source != 0:
            elapsed = time.time() - now
            wait = max(0, 1./fps_src - elapsed)
            time.sleep(wait)

    # ── Cleanup ──────────────────────────────────────────────────
    elapsed_total = time.time() - t_start
    avg_fps = frame_count / max(elapsed_total, 1e-6)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\n{'='*55}")
    print(f"  Processed : {frame_count} frames in {elapsed_total:.1f}s")
    print(f"  Avg FPS   : {avg_fps:.1f}")
    if out_path:
        print(f"  Saved to  : {out_path}")
    print(f"{'='*55}\n")


# ── CLI entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLOv8 + SORT — Object Detection & Tracking (Task 4)"
    )
    parser.add_argument(
        "--source", default="0",
        help="Video source: '0' for webcam, or path to video file (default: 0)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.45,
        help="YOLO confidence threshold (default: 0.45)"
    )
    parser.add_argument(
        "--classes", nargs="+", type=int, default=None,
        help="COCO class IDs to track, e.g. --classes 0 2 7 (person car truck). "
             "Default: all classes."
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save annotated output video to output_tracked.mp4"
    )
    parser.add_argument(
        "--no-trails", action="store_true",
        help="Disable motion trail visualization"
    )
    parser.add_argument(
        "--trail-len", type=int, default=30,
        help="Trail length in frames (default: 30)"
    )
    parser.add_argument(
        "--model", default="n", choices=["n","s","m","l","x"],
        help="YOLOv8 model size: n=nano(fastest), s, m, l, x=xlarge (default: n)"
    )
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    run(
        source       = source,
        conf_threshold = args.conf,
        classes      = args.classes,
        save_output  = args.save,
        show_trails  = not args.no_trails,
        trail_len    = args.trail_len,
        model_size   = args.model,
    )
