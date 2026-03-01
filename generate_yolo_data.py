"""Generate synthetic YOLO training data from existing ball crops.

Composites 96x96 ball crops onto an empty-table background extracted via
median filtering of training videos.  Bounding boxes are generated
automatically since we control placement.

Usage:
    python generate_yolo_data.py
"""

import json
import os
import random

import cv2
import numpy as np


# --- Paths ---
CROPS_DIR = "data/crops"
VIDEOS_DIR = "data/videos"
OUTPUT_DIR = "data/yolo"
TABLE_CONFIG_PATH = os.path.join("config", "table.json")
BACKGROUND_PATH = os.path.join(OUTPUT_DIR, "background.png")

# --- Dataset sizes ---
NUM_TRAIN = 1500
NUM_VAL = 300

# --- Ball sizing (derived from real ball areas 359-2697 sq px) ---
MIN_BALL_DIAMETER = 38
MAX_BALL_DIAMETER = 56

# --- Image dimensions (match camera) ---
IMG_W, IMG_H = 1920, 1080

# --- Crop original size ---
CROP_SIZE = 96

# --- CROP_PADDING from detect.py: crop is 1 + 2*0.4 = 1.8x ball diameter,
#     so ball is ~1/1.8 ≈ 55.6% of crop width.  Visible circle ≈ 71% of crop
#     when measured as diameter/crop_size for tight framing. ---
BALL_FRACTION = 1.0 / 1.8  # fraction of crop that is actual ball


def load_table_config():
    """Load rail boundary polygon from config/table.json."""
    with open(TABLE_CONFIG_PATH) as f:
        config = json.load(f)
    corners = config["rail_corners"]
    return np.array([(c["x"], c["y"]) for c in corners], dtype=np.int32)


def extract_background(num_frames=30):
    """Build empty-table background via median of random video frames."""
    if os.path.exists(BACKGROUND_PATH):
        print(f"Background already exists at {BACKGROUND_PATH}, reusing.")
        return cv2.imread(BACKGROUND_PATH)

    videos = [os.path.join(VIDEOS_DIR, f) for f in os.listdir(VIDEOS_DIR)
              if f.endswith(".mp4") and not f.startswith("_")]
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found in {VIDEOS_DIR}")

    # Sample frames from random videos.
    frames = []
    for _ in range(num_frames):
        vid_path = random.choice(videos)
        cap = cv2.VideoCapture(vid_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, random.randint(0, total - 1))
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            frames.append(frame)

    if len(frames) < 5:
        raise RuntimeError(f"Could only read {len(frames)} frames, need at least 5")

    print(f"Computing median background from {len(frames)} frames...")
    stack = np.stack(frames, axis=0)
    background = np.median(stack, axis=0).astype(np.uint8)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cv2.imwrite(BACKGROUND_PATH, background)
    print(f"Saved background to {BACKGROUND_PATH}")
    return background


def load_all_crops():
    """Load all crops organized by class. Returns dict: class_id -> list of BGR images."""
    crops_by_class = {}
    for class_name in sorted(os.listdir(CROPS_DIR)):
        class_dir = os.path.join(CROPS_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        try:
            class_id = int(class_name)
        except ValueError:
            continue
        images = []
        for fname in os.listdir(class_dir):
            fpath = os.path.join(class_dir, fname)
            img = cv2.imread(fpath)
            if img is not None:
                images.append(img)
        if images:
            crops_by_class[class_id] = images
            print(f"  Class {class_id}: {len(images)} crops")
    return crops_by_class


def make_circular_mask(diameter):
    """Create a soft circular alpha mask for ball compositing."""
    mask = np.zeros((diameter, diameter), dtype=np.float32)
    center = diameter / 2.0
    radius = diameter / 2.0
    y, x = np.ogrid[:diameter, :diameter]
    dist = np.sqrt((x - center + 0.5) ** 2 + (y - center + 0.5) ** 2)
    mask[dist <= radius] = 1.0
    # Gaussian blur for soft edges.
    blur_k = max(3, int(diameter * 0.15) | 1)
    mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
    return mask


def prepare_ball(crop_bgr, target_diameter):
    """Resize crop, extract ball region, apply circular mask.

    Returns (ball_bgr, alpha_mask) both of shape (target_diameter, target_diameter).
    """
    # Random rotation (balls are spheres, any orientation is valid).
    angle = random.uniform(0, 360)
    h, w = crop_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(crop_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # The ball occupies BALL_FRACTION of the crop.  Extract center region
    # corresponding to ball diameter, then resize.
    ball_px = int(w * BALL_FRACTION)
    margin = (w - ball_px) // 2
    ball_region = rotated[margin:margin + ball_px, margin:margin + ball_px]

    ball_resized = cv2.resize(ball_region, (target_diameter, target_diameter))
    alpha = make_circular_mask(target_diameter)
    return ball_resized, alpha


def composite_ball(canvas, ball_bgr, alpha, cx, cy):
    """Alpha-composite a ball onto the canvas at center (cx, cy)."""
    d = ball_bgr.shape[0]
    r = d // 2

    # Compute ROI with bounds checking.
    x1 = cx - r
    y1 = cy - r
    x2 = x1 + d
    y2 = y1 + d

    # Clip to canvas bounds.
    src_x1 = max(0, -x1)
    src_y1 = max(0, -y1)
    src_x2 = d - max(0, x2 - canvas.shape[1])
    src_y2 = d - max(0, y2 - canvas.shape[0])

    dst_x1 = max(0, x1)
    dst_y1 = max(0, y1)
    dst_x2 = min(canvas.shape[1], x2)
    dst_y2 = min(canvas.shape[0], y2)

    if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
        return

    ball_roi = ball_bgr[src_y1:src_y2, src_x1:src_x2]
    alpha_roi = alpha[src_y1:src_y2, src_x1:src_x2, np.newaxis]
    canvas_roi = canvas[dst_y1:dst_y2, dst_x1:dst_x2]

    blended = (ball_roi.astype(np.float32) * alpha_roi +
               canvas_roi.astype(np.float32) * (1.0 - alpha_roi))
    canvas[dst_y1:dst_y2, dst_x1:dst_x2] = blended.astype(np.uint8)


def random_point_in_polygon(polygon, inset=0):
    """Sample a random point inside a polygon, inset by given pixels."""
    # Shrink polygon inward.
    if inset > 0:
        centroid = polygon.mean(axis=0)
        directions = polygon.astype(np.float64) - centroid
        lengths = np.linalg.norm(directions, axis=1, keepdims=True)
        lengths = np.maximum(lengths, 1e-6)
        shrunk = polygon.astype(np.float64) - directions / lengths * inset
        polygon = shrunk.astype(np.int32)

    # Rejection sampling within bounding rect.
    x_min, y_min = polygon.min(axis=0)
    x_max, y_max = polygon.max(axis=0)

    for _ in range(1000):
        px = random.randint(int(x_min), int(x_max))
        py = random.randint(int(y_min), int(y_max))
        if cv2.pointPolygonTest(polygon.reshape(-1, 1, 2).astype(np.float32),
                                (float(px), float(py)), False) >= 0:
            return px, py

    # Fallback to centroid.
    c = polygon.mean(axis=0).astype(int)
    return int(c[0]), int(c[1])


def augment_image(image):
    """Apply random brightness/contrast jitter, Gaussian noise, hue shift."""
    img = image.astype(np.float32)

    # Brightness/contrast jitter.
    alpha = random.uniform(0.85, 1.15)  # contrast
    beta = random.uniform(-15, 15)      # brightness
    img = np.clip(alpha * img + beta, 0, 255)

    # Gaussian noise.
    if random.random() < 0.5:
        noise = np.random.normal(0, random.uniform(2, 8), img.shape).astype(np.float32)
        img = np.clip(img + noise, 0, 255)

    img = img.astype(np.uint8)

    # Slight hue shift.
    if random.random() < 0.4:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-5, 5)) % 180
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return img


def generate_image(background, crops_by_class, rail_polygon):
    """Generate one synthetic training image with YOLO labels.

    Returns (image, labels) where labels is list of (class_id, cx_norm, cy_norm, w_norm, h_norm).
    """
    canvas = background.copy()

    # Decide ball count distribution: 1-3 (10%), 4-7 (40%), 8-11 (40%), 12-15 (10%).
    r = random.random()
    if r < 0.10:
        num_balls = random.randint(1, 3)
    elif r < 0.50:
        num_balls = random.randint(4, 7)
    elif r < 0.90:
        num_balls = random.randint(8, 11)
    else:
        num_balls = random.randint(12, 15)

    available_classes = list(crops_by_class.keys())
    labels = []
    placed_centers = []  # (cx, cy, radius) for overlap checking

    # Decide how many touching clusters (30-50% of balls).
    cluster_fraction = random.uniform(0.30, 0.50)
    num_in_clusters = int(num_balls * cluster_fraction)
    num_isolated = num_balls - num_in_clusters

    def place_ball(cx, cy):
        """Place a single ball at (cx, cy). Returns label or None."""
        class_id = random.choice(available_classes)
        crop = random.choice(crops_by_class[class_id])
        diameter = random.randint(MIN_BALL_DIAMETER, MAX_BALL_DIAMETER)
        radius = diameter // 2

        ball_bgr, alpha = prepare_ball(crop, diameter)
        composite_ball(canvas, ball_bgr, alpha, cx, cy)

        # YOLO format: class cx cy w h (all normalized).
        cx_norm = cx / IMG_W
        cy_norm = cy / IMG_H
        w_norm = diameter / IMG_W
        h_norm = diameter / IMG_H
        labels.append((class_id, cx_norm, cy_norm, w_norm, h_norm))
        placed_centers.append((cx, cy, radius))

    # Place isolated balls.
    for _ in range(num_isolated):
        diameter = random.randint(MIN_BALL_DIAMETER, MAX_BALL_DIAMETER)
        radius = diameter // 2
        cx, cy = random_point_in_polygon(rail_polygon, inset=radius)
        place_ball(cx, cy)

    # Place touching clusters (2-4 balls per cluster).
    remaining = num_in_clusters
    while remaining > 0:
        cluster_size = min(random.randint(2, 4), remaining)
        remaining -= cluster_size

        diameter = random.randint(MIN_BALL_DIAMETER, MAX_BALL_DIAMETER)
        radius = diameter // 2

        # Anchor ball.
        anchor_cx, anchor_cy = random_point_in_polygon(rail_polygon, inset=radius * 2)
        place_ball(anchor_cx, anchor_cy)

        # Satellite balls placed touching the anchor.
        for _ in range(cluster_size - 1):
            angle = random.uniform(0, 2 * np.pi)
            offset = diameter * random.uniform(0.7, 1.1)
            sat_cx = int(anchor_cx + offset * np.cos(angle))
            sat_cy = int(anchor_cy + offset * np.sin(angle))
            # Clamp to image bounds.
            sat_cx = max(radius, min(IMG_W - radius, sat_cx))
            sat_cy = max(radius, min(IMG_H - radius, sat_cy))
            place_ball(sat_cx, sat_cy)

    # Apply augmentation.
    canvas = augment_image(canvas)

    return canvas, labels


def write_yolo_label(label_path, labels):
    """Write YOLO-format label file."""
    with open(label_path, "w") as f:
        for class_id, cx, cy, w, h in labels:
            f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def write_dataset_yaml(output_dir, class_names):
    """Write dataset.yaml for ultralytics."""
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    abs_path = os.path.abspath(output_dir).replace("\\", "/")
    with open(yaml_path, "w") as f:
        f.write(f"path: {abs_path}\n")
        f.write("train: train/images\n")
        f.write("val: val/images\n")
        f.write(f"nc: {len(class_names)}\n")
        f.write(f"names: {class_names}\n")
    print(f"Wrote {yaml_path}")


def main():
    print("=== YOLO Synthetic Data Generator ===\n")

    # Load table config.
    rail_polygon = load_table_config()
    print(f"Rail boundary: {len(rail_polygon)} corners")

    # Extract background.
    background = extract_background()
    print(f"Background: {background.shape[1]}x{background.shape[0]}")

    # Load crops.
    print("\nLoading crops...")
    crops_by_class = load_all_crops()
    num_classes = len(crops_by_class)
    total_crops = sum(len(v) for v in crops_by_class.values())
    print(f"Loaded {total_crops} crops across {num_classes} classes\n")

    # Class names list (sorted by ID for YOLO).
    max_class_id = max(crops_by_class.keys())
    class_names = [str(i) for i in range(max_class_id + 1)]

    # Create output directories.
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUTPUT_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, "labels"), exist_ok=True)

    # Generate images.
    for split, count in [("train", NUM_TRAIN), ("val", NUM_VAL)]:
        print(f"Generating {count} {split} images...")
        for i in range(count):
            img, labels = generate_image(background, crops_by_class, rail_polygon)

            img_name = f"{split}_{i:04d}"
            img_path = os.path.join(OUTPUT_DIR, split, "images", f"{img_name}.jpg")
            lbl_path = os.path.join(OUTPUT_DIR, split, "labels", f"{img_name}.txt")

            cv2.imwrite(img_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_yolo_label(lbl_path, labels)

            if (i + 1) % 100 == 0:
                print(f"  {split}: {i + 1}/{count}")

    # Write dataset.yaml.
    write_dataset_yaml(OUTPUT_DIR, class_names)

    print(f"\nDone! Dataset at {OUTPUT_DIR}/")
    print(f"  Train: {NUM_TRAIN} images")
    print(f"  Val:   {NUM_VAL} images")
    print(f"  Classes: {class_names}")


if __name__ == "__main__":
    main()
