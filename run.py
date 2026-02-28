"""Real-time pool ball detection and classification.

Opens the webcam, detects balls on the blue felt, classifies them using
the trained model, and displays labeled overlays with temporal smoothing.

Usage:
    python run.py [--camera 0]
"""

import argparse
import json
import os
from collections import deque

import cv2
import numpy as np
import torch
from torchvision import transforms

from detect import detect_balls


def load_table_config():
    """Load table geometry from config/table.json if it exists."""
    config_path = os.path.join("config", "table.json")
    if not os.path.exists(config_path):
        return None
    with open(config_path) as f:
        return json.load(f)


_obstruction_cache = {}


def is_table_obstructed(frame, table_config):
    """Check if a person/arm/cue is over the playing surface.

    Compares blue felt coverage within the rail boundary against a
    threshold.  If significantly less felt is visible than expected,
    something is blocking the view.
    """
    if table_config is None or frame is None:
        return False

    # Build and cache the rail boundary mask.
    if "rail_mask" not in _obstruction_cache:
        corners = table_config["rail_corners"]
        pts = np.array([(c["x"], c["y"]) for c in corners], dtype=np.int32)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        _obstruction_cache["rail_mask"] = mask
        _obstruction_cache["rail_total"] = cv2.countNonZero(mask)

    from detect import FELT_HSV_LOW, FELT_HSV_HIGH
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    felt = cv2.inRange(hsv, FELT_HSV_LOW, FELT_HSV_HIGH)
    felt = cv2.bitwise_and(felt, _obstruction_cache["rail_mask"])
    felt_pixels = cv2.countNonZero(felt)

    felt_ratio = felt_pixels / _obstruction_cache["rail_total"]
    return felt_ratio < 0.85


class BallTracker:
    """Simple centroid-based tracker with classification smoothing."""

    def __init__(self, buffer_size=15, min_confirm=5, max_disappeared=30):
        self.next_id = 0
        self.tracked = {}  # id -> {cx, cy, predictions, disappeared}
        self.buffer_size = buffer_size
        self.min_confirm = min_confirm
        self.max_disappeared = max_disappeared

    def update(self, detections, predictions):
        """Update tracked balls with new detections and predictions.

        Args:
            detections: List of (x, y, w, h, crop) from detect_balls.
            predictions: List of (class_name, confidence) for each detection.

        Returns:
            List of (x, y, w, h, label, confidence, track_id) for display.
        """
        # Compute centroids of new detections.
        new_centroids = []
        for (x, y, w, h, _) in detections:
            new_centroids.append((x + w // 2, y + h // 2))

        # If no existing tracks, register all.
        if not self.tracked:
            results = []
            for i, (cx, cy) in enumerate(new_centroids):
                tid = self._register(cx, cy, predictions[i])
                label, conf = self._get_label(tid)
                x, y, w, h = detections[i][:4]
                results.append((x, y, w, h, label, conf, tid))
            return results

        # If no new detections, mark all as disappeared.
        if not new_centroids:
            to_remove = []
            for tid in self.tracked:
                self.tracked[tid]["disappeared"] += 1
                if self.tracked[tid]["disappeared"] > self.max_disappeared:
                    to_remove.append(tid)
            for tid in to_remove:
                del self.tracked[tid]
            return []

        # Match existing tracks to new detections by closest centroid.
        track_ids = list(self.tracked.keys())
        track_centroids = [(self.tracked[t]["cx"], self.tracked[t]["cy"]) for t in track_ids]

        # Distance matrix.
        dists = np.zeros((len(track_centroids), len(new_centroids)))
        for i, (tx, ty) in enumerate(track_centroids):
            for j, (nx, ny) in enumerate(new_centroids):
                dists[i, j] = np.sqrt((tx - nx) ** 2 + (ty - ny) ** 2)

        # Greedy matching.
        used_tracks = set()
        used_dets = set()
        matches = []

        for _ in range(min(len(track_ids), len(new_centroids))):
            min_val = dists.min()
            if min_val > 400:  # Max matching distance.
                break
            idx = np.unravel_index(dists.argmin(), dists.shape)
            ti, di = idx
            matches.append((track_ids[ti], di))
            used_tracks.add(ti)
            used_dets.add(di)
            dists[ti, :] = float("inf")
            dists[:, di] = float("inf")

        results = []

        # Update matched tracks.
        for tid, di in matches:
            cx, cy = new_centroids[di]
            self.tracked[tid]["cx"] = cx
            self.tracked[tid]["cy"] = cy
            self.tracked[tid]["disappeared"] = 0
            self.tracked[tid]["predictions"].append(predictions[di])

            label, conf = self._get_label(tid)
            x, y, w, h = detections[di][:4]
            results.append((x, y, w, h, label, conf, tid))

        # Register unmatched detections.
        for di in range(len(new_centroids)):
            if di not in used_dets:
                cx, cy = new_centroids[di]
                tid = self._register(cx, cy, predictions[di])
                label, conf = self._get_label(tid)
                x, y, w, h = detections[di][:4]
                results.append((x, y, w, h, label, conf, tid))

        # Handle disappeared tracks.
        to_remove = []
        for ti_idx in range(len(track_ids)):
            if ti_idx not in used_tracks:
                tid = track_ids[ti_idx]
                self.tracked[tid]["disappeared"] += 1
                if self.tracked[tid]["disappeared"] > self.max_disappeared:
                    to_remove.append(tid)
        for tid in to_remove:
            del self.tracked[tid]

        return results

    def _register(self, cx, cy, prediction):
        tid = self.next_id
        self.next_id += 1
        self.tracked[tid] = {
            "cx": cx,
            "cy": cy,
            "predictions": deque([prediction], maxlen=self.buffer_size),
            "disappeared": 0,
        }
        return tid

    def _get_label(self, tid):
        """Get smoothed label via majority vote."""
        preds = self.tracked[tid]["predictions"]
        if len(preds) < self.min_confirm:
            return "?", 0.0

        # Majority vote on class name.
        names = [p[0] for p in preds]
        counts = {}
        for name in names:
            counts[name] = counts.get(name, 0) + 1

        best_name = max(counts, key=counts.get)
        vote_ratio = counts[best_name] / len(names)

        # Average confidence for the winning class.
        confs = [p[1] for p in preds if p[0] == best_name]
        avg_conf = sum(confs) / len(confs)

        return best_name, avg_conf * vote_ratio

    def get_confirmed_labels(self):
        """Return set of confirmed ball labels (excluding '?')."""
        labels = set()
        for tid in self.tracked:
            label, _ = self._get_label(tid)
            if label != "?":
                labels.add(label)
        return labels

    def get_confirmed_positions(self):
        """Return dict of confirmed label -> (cx, cy)."""
        positions = {}
        for tid in self.tracked:
            label, _ = self._get_label(tid)
            if label != "?":
                positions[label] = (self.tracked[tid]["cx"], self.tracked[tid]["cy"])
        return positions


class GameState:
    """Manages scoring, turns, and shot detection via snapshot comparison."""

    def __init__(self, table_config):
        self.table_config = table_config
        self.current_player = "A"
        self.scores = {"A": [], "B": []}  # lists of pocketed ball labels
        self.ball_status = {}  # label -> ("on_table" | "pocketed", player_or_None)
        self.state = "idle"  # "idle" | "shooting" | "settling"
        self.before_balls = set()  # ball labels snapshot before shot
        self.before_positions = {}  # positions snapshot before shot
        self.last_positions = {}  # label -> (cx, cy) for last known position
        self.settle_count = 0
        self.settle_threshold = 30  # ~1s at 30fps
        self.prev_positions = {}  # for stability check
        self.motion_threshold = 20  # px movement to consider "in motion"
        self.last_event = ""

    def update(self, tracker, frame):
        """Run the shot detection state machine each frame.

        Args:
            tracker: BallTracker instance (for confirmed labels/positions).
            frame: Current BGR frame (for obstruction check).
        """
        current_labels = tracker.get_confirmed_labels()
        current_positions = tracker.get_confirmed_positions()
        obstructed = is_table_obstructed(frame, self.table_config)

        # Update last known positions for all visible balls.
        for label, pos in current_positions.items():
            self.last_positions[label] = pos

        # Mark newly-seen balls as on_table if not already tracked.
        for label in current_labels:
            if label not in self.ball_status:
                self.ball_status[label] = ("on_table", None)

        if self.state == "idle":
            balls_missing = self.before_balls and (self.before_balls - current_labels)
            balls_moving = self._check_motion(current_positions)

            if obstructed or balls_missing or balls_moving:
                # Shot detected — lock in before snapshot, transition.
                if obstructed:
                    self.state = "shooting"
                else:
                    # No obstruction but balls moved or vanished — skip to settling.
                    self.state = "settling"
                    self.settle_count = 0
                    self.prev_positions = {}
            else:
                # Table is quiet — keep updating the "before" snapshot.
                self.before_balls = set(current_labels)
                self.before_positions = dict(current_positions)

        elif self.state == "shooting":
            if not obstructed:
                self.state = "settling"
                self.settle_count = 0
                self.prev_positions = {}

        elif self.state == "settling":
            if obstructed:
                # Player leaned back over table.
                self.state = "shooting"
                return

            if self._check_stable(current_positions):
                self.settle_count += 1
            else:
                self.settle_count = 0

            self.prev_positions = dict(current_positions)

            if self.settle_count >= self.settle_threshold:
                self._process_shot(current_labels)
                # Reset snapshots to post-shot table state so we don't
                # re-trigger on the same pocketed balls.
                self.before_balls = set(current_labels)
                self.before_positions = dict(current_positions)
                self.state = "idle"

    def _check_motion(self, current_positions):
        """Return True if any ball moved significantly from the before snapshot."""
        if not self.before_positions:
            return False

        for label, (cx, cy) in current_positions.items():
            if label in self.before_positions:
                bx, by = self.before_positions[label]
                if np.sqrt((cx - bx) ** 2 + (cy - by) ** 2) >= self.motion_threshold:
                    return True
        return False

    def _check_stable(self, current_positions):
        """Return True if all tracked balls moved < 5px from last frame."""
        if not self.prev_positions:
            return False

        for label, (cx, cy) in current_positions.items():
            if label in self.prev_positions:
                px, py = self.prev_positions[label]
                if np.sqrt((cx - px) ** 2 + (cy - py) ** 2) >= 5:
                    return False
        return True

    def _process_shot(self, current_balls):
        """Compare before/after snapshots, update scores, switch turns."""
        after_balls = set(current_balls)
        pocketed = self.before_balls - after_balls

        # Determine pocket names for pocketed balls (best-effort).
        pocketed_info = []
        for label in pocketed:
            pocket_name = self._nearest_pocket(label)
            pocketed_info.append((label, pocket_name))

        is_scratch = "0" in pocketed
        # Filter out cue ball from scored pockets.
        scored = [(l, p) for l, p in pocketed_info if l != "0"]

        if scored:
            for label, pocket_name in scored:
                self.scores[self.current_player].append(label)
                self.ball_status[label] = ("pocketed", self.current_player)
                pname = self._format_pocket(pocket_name)
                print(f"Player {self.current_player} pocketed Ball {label}{pname}")

            labels_str = ", ".join(l for l, _ in scored)
            self.last_event = f"Player {self.current_player} pocketed Ball {labels_str}"

            if is_scratch:
                self.last_event += " (scratch!)"
                self.ball_status["0"] = ("on_table", None)  # cue ball returns
                print(f"Scratch! Turn switches.")
                self._switch_player()
        elif is_scratch:
            self.last_event = f"Player {self.current_player} scratched"
            self.ball_status["0"] = ("on_table", None)
            print(f"Scratch! Turn switches.")
            self._switch_player()
        else:
            self.last_event = f"Player {self.current_player} missed"
            print(f"Player {self.current_player} missed. Turn switches.")
            self._switch_player()

    def _nearest_pocket(self, label):
        """Find the nearest pocket to a ball's last known position."""
        if self.table_config is None or label not in self.last_positions:
            return "undetermined"

        cx, cy = self.last_positions[label]
        radius = self.table_config["pocket_radius"] * 2.5
        best_name = "undetermined"
        best_dist = float("inf")

        for pocket in self.table_config["pockets"]:
            px, py = pocket["x"], pocket["y"]
            dist = np.sqrt((cx - px) ** 2 + (cy - py) ** 2)
            if dist <= radius and dist < best_dist:
                best_dist = dist
                best_name = pocket["name"]

        return best_name

    def _format_pocket(self, pocket_name):
        """Format pocket name for display."""
        if pocket_name == "undetermined":
            return ""
        return f" in {pocket_name.replace('_', ' ').title()}"

    def _switch_player(self):
        self.current_player = "B" if self.current_player == "A" else "A"

    def reset(self):
        """Reset for a new game."""
        self.current_player = "A"
        self.scores = {"A": [], "B": []}
        self.ball_status = {}
        self.state = "idle"
        self.before_balls = set()
        self.before_positions = {}
        self.last_positions = {}
        self.settle_count = 0
        self.prev_positions = {}
        self.last_event = "New game started"
        # Clear the obstruction cache so it rebuilds.
        _obstruction_cache.clear()
        print("--- New game started ---")


def load_model(device):
    """Load the trained classifier and class mapping."""
    model_path = "models/ball_classifier.pth"
    classes_path = "models/classes.json"

    if not os.path.exists(model_path) or not os.path.exists(classes_path):
        print("Error: Model not found. Run train.py first.")
        return None, None

    with open(classes_path) as f:
        class_mapping = json.load(f)

    num_classes = len(class_mapping)
    from torchvision import models
    import torch.nn as nn

    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    return model, class_mapping


def classify_crop(crop_bgr, model, class_mapping, device, transform):
    """Classify a single ball crop.

    Args:
        crop_bgr: 96x96 BGR crop from detect_balls.
        model: Loaded PyTorch model.
        class_mapping: Dict mapping index to class name.
        device: torch device.
        transform: Preprocessing transform.

    Returns:
        (class_name, confidence) tuple.
    """
    # Convert BGR to RGB PIL-like tensor.
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    from PIL import Image
    pil_img = Image.fromarray(crop_rgb)
    tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        conf, pred = probs.max(1)

    class_name = class_mapping[str(pred.item())]
    return class_name, conf.item()


def draw_ball_status_panel(frame, game):
    """Draw ball status panel in the top-right corner."""
    fh, fw = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    line_height = 20
    padding = 10

    # Sort ball labels numerically.
    labels = sorted(game.ball_status.keys(), key=lambda x: int(x) if x.isdigit() else 999)
    if not labels:
        return

    # Calculate panel dimensions.
    title = "BALL STATUS"
    max_text_w = cv2.getTextSize(title, font, font_scale, thickness)[0][0]
    for label in labels:
        status, player = game.ball_status[label]
        if status == "pocketed" and player:
            entry = f"{label}: pocketed ({player})"
        else:
            entry = f"{label}: on table"
        tw = cv2.getTextSize(entry, font, font_scale, thickness)[0][0]
        max_text_w = max(max_text_w, tw)

    panel_w = max_text_w + padding * 2
    panel_h = line_height * (len(labels) + 1) + padding * 2
    x0 = fw - panel_w - 10
    y0 = 10

    # Semi-transparent background.
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title.
    ty = y0 + padding + 14
    cv2.putText(frame, title, (x0 + padding, ty), font, font_scale, (255, 255, 255), thickness)
    ty += line_height

    # Ball entries.
    GREEN = (0, 220, 0)
    RED = (0, 0, 220)
    for label in labels:
        status, player = game.ball_status[label]
        if status == "pocketed":
            color = RED
            text = f"{label}: pocketed ({player})" if player else f"{label}: pocketed"
        else:
            color = GREEN
            text = f"{label}: on table"
        cv2.putText(frame, text, (x0 + padding, ty), font, font_scale, color, thickness)
        ty += line_height


def draw_bottom_bar(frame, game):
    """Draw player scores, turn indicator, and last event at bottom."""
    fh, fw = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    bar_h = 50
    y0 = fh - bar_h

    # Semi-transparent background.
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y0), (fw, fh), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Turn indicator.
    turn_text = f">> Player {game.current_player}'s Turn"
    cv2.putText(frame, turn_text, (15, y0 + 22), font, 0.6, (0, 255, 255), 2)

    # Scores.
    a_count = len(game.scores["A"])
    b_count = len(game.scores["B"])
    score_text = f"A: {a_count} pocketed  |  B: {b_count} pocketed"
    cv2.putText(frame, score_text, (320, y0 + 22), font, 0.6, (255, 255, 255), 1)

    # State indicator.
    state_colors = {"idle": (0, 200, 0), "shooting": (0, 165, 255), "settling": (0, 255, 255)}
    state_text = f"[{game.state.upper()}]"
    cv2.putText(frame, state_text, (fw - 150, y0 + 22), font, 0.5,
                state_colors.get(game.state, (200, 200, 200)), 1)

    # Last event.
    if game.last_event:
        cv2.putText(frame, game.last_event, (15, y0 + 42), font, 0.5, (200, 200, 200), 1)


def main():
    parser = argparse.ArgumentParser(description="Real-time ball detection + classification")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, class_mapping = load_model(device)
    if model is None:
        return

    print(f"Loaded model with classes: {list(class_mapping.values())}")

    transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}")
        return

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, test_frame = cap.read()
    if not ret:
        print("Error: Camera opened but cannot read frames.")
        cap.release()
        return

    # Load table calibration if available.
    table_config = load_table_config()
    if table_config:
        print(f"Loaded table config: {len(table_config['pockets'])} pockets, "
              f"radius={table_config['pocket_radius']}")
    else:
        print("No table config found. Run calibrate.py to set up pocket detection.")

    tracker = BallTracker()
    game = GameState(table_config)

    # Colors for display.
    BOX_COLOR = (0, 255, 0)
    TEXT_BG = (0, 0, 0)
    POCKET_COLOR = (0, 0, 255)
    RAIL_COLOR = (0, 255, 255)

    print("\nRunning... Press Q to quit, N for new game.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect balls.
        detections = detect_balls(frame)

        # Classify each detection.
        predictions = []
        for _, _, _, _, crop in detections:
            name, conf = classify_crop(crop, model, class_mapping, device, transform)
            predictions.append((name, conf))

        # Update tracker.
        tracked = tracker.update(detections, predictions)

        # Update game state machine.
        game.update(tracker, frame)

        # Draw ball overlays.
        for (x, y, w, h, label, conf, tid) in tracked:
            cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR, 2)

            if label != "?":
                text = f"Ball {label} ({conf:.0%})"
            else:
                text = "..."

            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y - th - 10), (x + tw + 4, y - 2), TEXT_BG, -1)
            cv2.putText(frame, text, (x + 2, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Draw table geometry overlay.
        if table_config:
            overlay = frame.copy()
            for pocket in table_config["pockets"]:
                px, py = pocket["x"], pocket["y"]
                cv2.circle(overlay, (px, py), table_config["pocket_radius"],
                           POCKET_COLOR, -1)
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            for pocket in table_config["pockets"]:
                px, py = pocket["x"], pocket["y"]
                cv2.circle(frame, (px, py), table_config["pocket_radius"],
                           POCKET_COLOR, 2)

            corners = table_config["rail_corners"]
            pts = np.array([(c["x"], c["y"]) for c in corners], dtype=np.int32)
            cv2.polylines(frame, [pts], True, RAIL_COLOR, 2)

        # Draw scoring UI.
        draw_ball_status_panel(frame, game)
        draw_bottom_bar(frame, game)

        cv2.imshow("Pool Ball Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("n"), ord("N")):
            game.reset()
            tracker = BallTracker()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
