"""Ball detection using YOLOv8.

Replaces the previous HSV-based pipeline.  Loads a trained YOLOv8 model
and returns detections as 7-tuples:
    (x, y, w, h, crop, class_id, confidence)

The first 5 elements match the old format for backward compatibility.
"""

import json
import os

import cv2
import numpy as np

# Kept for run.py obstruction check and capture.py calibration.
FELT_HSV_LOW = np.array([96, 49, 63])
FELT_HSV_HIGH = np.array([114, 175, 255])

# Output crop size (same as old pipeline).
CROP_SIZE = 96

# YOLO model path.
_MODEL_PATH = os.path.join("models", "yolo_balls.pt")

# Minimum confidence to accept a detection.
CONF_THRESHOLD = 0.5

# Minimum bounding box dimension in pixels (filters stick tips, chalk, etc).
# Real balls are 38-56px diameter; stick tips are ~20px.
MIN_DETECT_DIM = 28

# Module-level cached model (loaded once on first call).
_model = None

# Cached rail boundary polygon for filtering detections.
_rail_polygon = None


def _load_rail_polygon():
    """Load and cache rail boundary polygon from config/table.json."""
    global _rail_polygon
    if _rail_polygon is not None:
        return _rail_polygon

    config_path = os.path.join("config", "table.json")
    if not os.path.exists(config_path):
        return None

    with open(config_path) as f:
        config = json.load(f)
    corners = config["rail_corners"]
    _rail_polygon = np.array(
        [(c["x"], c["y"]) for c in corners], dtype=np.float32
    ).reshape(-1, 1, 2)
    return _rail_polygon


def _load_model():
    """Load the YOLO model, caching at module level."""
    global _model
    if _model is not None:
        return _model

    if not os.path.exists(_MODEL_PATH):
        raise FileNotFoundError(
            f"YOLO model not found at {_MODEL_PATH}. "
            "Run train_yolo.py first."
        )

    from ultralytics import YOLO
    _model = YOLO(_MODEL_PATH)
    print(f"Loaded YOLO model from {_MODEL_PATH}")
    return _model


def _is_white_ball(crop):
    """Check if a crop is predominantly white (cue ball).

    Uses a circular mask to sample only the ball center, then checks
    if most pixels are high-value and low-saturation.
    """
    h, w = crop.shape[:2]
    # Circular mask covering inner 60% of crop (ball region).
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(w * 0.3), 255, -1)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # White = low saturation + high value.
    white = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 60, 255]))
    white_in_ball = cv2.bitwise_and(white, mask)

    ball_pixels = cv2.countNonZero(mask)
    white_pixels = cv2.countNonZero(white_in_ball)

    return ball_pixels > 0 and (white_pixels / ball_pixels) > 0.6


def detect_balls(frame, **kwargs):
    """Detect balls using YOLOv8.

    Args:
        frame: BGR image from webcam.
        **kwargs: Silently accepts old HSV params for backward compat.

    Returns:
        List of (x, y, w, h, crop, class_id, confidence) tuples.
        x, y is top-left of bounding box; w, h are dimensions;
        crop is 96x96 BGR image; class_id is string; confidence is float.
    """
    model = _load_model()
    rail_poly = _load_rail_polygon()

    results = model(frame, verbose=False, imgsz=1280)

    detections = []
    h_frame, w_frame = frame.shape[:2]

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for i in range(len(boxes)):
            # Bounding box in xyxy format.
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)

            # Clamp to frame bounds.
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w_frame, x2)
            y2 = min(h_frame, y2)

            w = x2 - x1
            h = y2 - y1
            if w <= 0 or h <= 0:
                continue

            # Filter by minimum size (rejects stick tips, chalk, etc).
            if w < MIN_DETECT_DIM or h < MIN_DETECT_DIM:
                continue

            # Extract crop (padded square around detection center).
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Reject detections outside the rail boundary.
            if rail_poly is not None:
                if cv2.pointPolygonTest(rail_poly, (float(cx), float(cy)), False) < 0:
                    continue
            half_side = max(w, h) // 2 + 5  # small padding

            crop_x1 = max(0, cx - half_side)
            crop_y1 = max(0, cy - half_side)
            crop_x2 = min(w_frame, cx + half_side)
            crop_y2 = min(h_frame, cy + half_side)

            crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            if crop.size == 0:
                continue
            crop_resized = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))

            confidence = float(boxes.conf[i].item())
            if confidence < CONF_THRESHOLD:
                continue

            class_id = str(int(boxes.cls[i].item()))
            # Remap class 10 → cue ball (0).  The model confuses them
            # because the class 10 training crops were mostly white blobs.
            if class_id == "10":
                class_id = "0"

            # Override: if the crop is predominantly white, it's the cue ball.
            # The cue ball is the only all-white ball on the table.
            if class_id != "0" and _is_white_ball(crop_resized):
                class_id = "0"

            detections.append((x1, y1, w, h, crop_resized, class_id, confidence))

    return detections
