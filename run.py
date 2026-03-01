"""Real-time pool ball detection and tracking.

Opens the webcam, detects and classifies balls using YOLOv8, and
displays labeled overlays with temporal smoothing.

Usage:
    python run.py [--camera 0]
"""

import argparse
import copy
import json
import os
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np
import sounddevice as sd
from datetime import datetime

from detect import detect_balls


class ReplayBuffer:
    """Rolling frame buffer that saves replays around shot events."""

    def __init__(self, max_frames=300):
        self.buffer = deque(maxlen=max_frames)

    def add_frame(self, frame):
        self.buffer.append(frame.copy())

    def save(self, path, fps=30):
        """Save buffer contents to AVI in a background thread."""
        frames = list(self.buffer)
        if not frames:
            return

        def _write():
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
            for f in frames:
                writer.write(f)
            writer.release()
            print(f"Replay saved: {path}")

        threading.Thread(target=_write, daemon=True).start()


def load_table_config():
    """Load table geometry from config/table.json if it exists."""
    config_path = os.path.join("config", "table.json")
    if not os.path.exists(config_path):
        return None
    with open(config_path) as f:
        return json.load(f)


_person_model = None
_rail_polygon_cache = None
_rail_mask_cache = None


def _get_person_model():
    """Load COCO-pretrained YOLOv8n for person detection (cached)."""
    global _person_model
    if _person_model is None:
        from ultralytics import YOLO
        _person_model = YOLO("yolov8n.pt")  # downloads automatically if missing
        print("Loaded person detection model (yolov8n COCO)")
    return _person_model


def _get_rail_polygon(table_config):
    """Get cached rail boundary polygon for overlap checks."""
    global _rail_polygon_cache
    if _rail_polygon_cache is None and table_config is not None:
        corners = table_config["rail_corners"]
        _rail_polygon_cache = np.array(
            [(c["x"], c["y"]) for c in corners], dtype=np.int32
        )
    return _rail_polygon_cache


def _get_rail_mask(table_config, shape):
    """Get cached rail boundary mask for felt coverage check."""
    global _rail_mask_cache
    if _rail_mask_cache is None and table_config is not None:
        corners = table_config["rail_corners"]
        pts = np.array([(c["x"], c["y"]) for c in corners], dtype=np.int32)
        mask = np.zeros(shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        _rail_mask_cache = (mask, cv2.countNonZero(mask))
    return _rail_mask_cache


def detect_persons(frame, table_config):
    """Detect persons overlapping the table. Returns list of (x1, y1, x2, y2, conf, overlaps_table)."""
    if table_config is None or frame is None:
        return []

    model = _get_person_model()
    rail_poly = _get_rail_polygon(table_config)
    if rail_poly is None:
        return []

    rail_poly_f = rail_poly.reshape(-1, 1, 2).astype(np.float32)
    results = model(frame, verbose=False, classes=[0], conf=0.25)

    persons = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
            conf = float(boxes.conf[i].item())
            # Check if person bbox overlaps the rail boundary.
            overlaps = False
            for px, py in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]:
                if cv2.pointPolygonTest(rail_poly_f, (float(px), float(py)), False) >= 0:
                    overlaps = True
                    break
            if not overlaps:
                for rx, ry in rail_poly:
                    if x1 <= rx <= x2 and y1 <= ry <= y2:
                        overlaps = True
                        break
            persons.append((x1, y1, x2, y2, conf, overlaps))

    return persons


def check_felt_coverage(frame, table_config):
    """Fallback obstruction check via felt color coverage. Returns felt ratio."""
    if table_config is None or frame is None:
        return 1.0
    mask_data = _get_rail_mask(table_config, frame.shape)
    if mask_data is None:
        return 1.0
    mask, total = mask_data
    from detect import FELT_HSV_LOW, FELT_HSV_HIGH
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    felt = cv2.inRange(hsv, FELT_HSV_LOW, FELT_HSV_HIGH)
    felt = cv2.bitwise_and(felt, mask)
    return cv2.countNonZero(felt) / total


def is_table_obstructed(frame, table_config, person_detections=None):
    """Check if the table is obstructed by a person or large occlusion.

    Uses YOLO person detection as primary, felt coverage as fallback.
    """
    if table_config is None or frame is None:
        return False

    # Primary: YOLO person detection.
    if person_detections is None:
        person_detections = detect_persons(frame, table_config)
    if any(overlaps for _, _, _, _, _, overlaps in person_detections):
        return True

    # Fallback: felt coverage (catches arms/cues that YOLO misses from overhead).
    felt_ratio = check_felt_coverage(frame, table_config)
    return felt_ratio < 0.80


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
        for det in detections:
            x, y, w, h = det[:4]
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

    def get_confirmed_labels(self, min_confidence=0.5):
        """Return set of confirmed ball labels (excluding '?' and low-conf)."""
        labels = set()
        for tid in self.tracked:
            label, conf = self._get_label(tid)
            if label != "?" and conf >= min_confidence:
                labels.add(label)
        return labels

    def get_confirmed_positions(self, min_confidence=0.5):
        """Return dict of confirmed label -> (cx, cy)."""
        positions = {}
        for tid in self.tracked:
            label, conf = self._get_label(tid)
            if label != "?" and conf >= min_confidence:
                positions[label] = (self.tracked[tid]["cx"], self.tracked[tid]["cy"])
        return positions


class GameState:
    """9-ball game engine with identity resolution and proper rules.

    Identity resolution: detections of already-pocketed balls are remapped
    to their most likely actual identity (e.g., ball 1 pocketed → a "1"
    detection is actually ball 9, since both are yellow).

    9-ball rules:
    - Balls 1-9, pocketed in any order as long as lowest is contacted first.
    - Make a ball (no scratch) → keep shooting.
    - Miss → turn switches.
    - Scratch → turn switches, ball in hand for opponent.
    - Scratch + pocketed 9 → 9 is spotted back, other balls stay down.
    - Pocket the 9 legally → current player wins.
    """

    # Balls that YOLO commonly confuses (same base color).
    CONFUSED_PAIRS = {
        "1": "9", "9": "1",  # both yellow
        "3": "7", "7": "3",  # both dark red/maroon
    }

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
        self.settle_threshold = 45  # ~1.5s at 30fps
        self.prev_positions = {}  # for stability check
        self.motion_threshold = 20  # px movement to consider "in motion"
        self.last_event = ""
        self.ball_in_hand = False
        self._undo_stack = []  # list of state snapshots, max 5
        self._ghost_balls = set()  # balls logically on-table but invisible to tracker
        self.clear_count = 0  # consecutive frames with no obstruction
        self.clear_threshold = 30  # ~1s at 30fps before leaving "shooting"
        self.game_over = False
        self.winner = None
        # Per-shot tracking (reset each shot cycle).
        self.first_contact = None       # first non-cue ball to move
        self._prev_shot_labels = None   # labels from previous frame during shot
        self.mid_shot_pocketed = set()  # balls pocketed mid-shot (real-time)
        self.pending_events = []        # events for main loop (sounds/announcements)
        self.foul_type = None           # "wrong_ball" if wrong ball contacted first

    def _reset_shot_tracking(self):
        """Reset per-shot tracking fields."""
        self.first_contact = None
        self._prev_shot_labels = None
        self.mid_shot_pocketed = set()
        self.foul_type = None

    # --- Identity Resolution ---

    def _resolve_label(self, label):
        """Correct a single ball label against known game state.

        Returns corrected label, or None if the detection should be dropped.
        """
        if label in ("?", "0"):
            return label

        pocketed = {l for l, (s, _) in self.ball_status.items() if s == "pocketed"}
        if label not in pocketed:
            return label  # Label is valid, no correction needed.

        # This label is already pocketed. Check confused pair.
        alt = self.CONFUSED_PAIRS.get(label)
        if alt:
            alt_status = self.ball_status.get(alt)
            if not alt_status or alt_status[0] == "on_table":
                return alt  # Swap to the confused pair.

        return None  # No valid alternative — drop this detection.

    def resolve_tracked(self, tracked):
        """Correct labels in tracker output for display and game logic.

        Returns corrected list + a remap dict {old_label: new_label}.
        """
        resolved = []
        seen_labels = {}  # label -> index in resolved list

        for (x, y, w, h, label, conf, tid) in tracked:
            new_label = self._resolve_label(label)
            if new_label is None:
                continue

            # Deduplicate: if we already have this label, keep higher confidence.
            if new_label in seen_labels:
                prev_idx = seen_labels[new_label]
                prev_conf = resolved[prev_idx][5]
                if conf > prev_conf:
                    resolved[prev_idx] = None  # remove the weaker one
                    seen_labels[new_label] = len(resolved)
                else:
                    continue  # this one is weaker, drop it

            seen_labels[new_label] = len(resolved)
            resolved.append((x, y, w, h, new_label, conf, tid))

        return [r for r in resolved if r is not None]

    def _resolve_labels_and_positions(self, labels, positions):
        """Resolve identity conflicts in labels/positions from tracker."""
        pocketed = {l for l, (s, _) in self.ball_status.items() if s == "pocketed"}
        resolved_labels = set()
        resolved_positions = {}

        for label in labels:
            new_label = self._resolve_label(label)
            if new_label is not None and new_label not in resolved_labels:
                resolved_labels.add(new_label)
                if label in positions:
                    resolved_positions[new_label] = positions[label]

        return resolved_labels, resolved_positions

    @property
    def target_ball(self):
        """Lowest numbered ball still on the table (the required contact ball)."""
        on_table = [
            int(l) for l, (s, _) in self.ball_status.items()
            if s == "on_table" and l != "0" and l.isdigit()
        ]
        return str(min(on_table)) if on_table else None

    # --- Real-Time Shot Event Detection ---

    def _detect_shot_events(self, current_labels, current_positions):
        """Detect first contact and mid-shot pocketing in real-time.

        Called each frame during "shooting" and "settling" states.
        Only performs actual detection during settling — during shooting the
        person's body occludes the table making detections unreliable.
        """
        if self.state != "settling":
            return

        # --- First contact detection ---
        # Consider both balls that moved AND balls that disappeared (pocketed
        # fast) as candidates.  Use distance-to-cue from before_positions as
        # tiebreaker since that's the ball the cue most likely struck first.
        if self.first_contact is None and self.before_positions:
            cue_before = self.before_positions.get("0")
            candidates = []

            # Balls still visible but moved from before-shot position.
            for label, (cx, cy) in current_positions.items():
                if label == "0":
                    continue
                if label in self.before_positions:
                    bx, by = self.before_positions[label]
                    dist = np.sqrt((cx - bx) ** 2 + (cy - by) ** 2)
                    if dist >= self.motion_threshold:
                        candidates.append(label)

            # Balls that disappeared entirely (pocketed before settling).
            already_pocketed = {l for l, (s, _) in self.ball_status.items() if s == "pocketed"}
            for label in self.before_positions:
                if label == "0":
                    continue
                if label not in current_labels and label not in already_pocketed and label not in candidates:
                    candidates.append(label)

            if candidates:
                if cue_before and len(candidates) > 1:
                    # Tiebreaker: ball closest to where the cue ball started.
                    cbx, cby = cue_before
                    def dist_to_cue(lbl):
                        bx, by = self.before_positions[lbl]
                        return np.sqrt((bx - cbx) ** 2 + (by - cby) ** 2)
                    self.first_contact = min(candidates, key=dist_to_cue)
                else:
                    self.first_contact = candidates[0]

                target = self.target_ball
                print(f"First contact: Ball {self.first_contact} (target: {target})")

                if target and self.first_contact != target:
                    self.foul_type = "wrong_ball"
                    self.pending_events.append("wrong_ball_foul")
                    print(f"FOUL — Hit Ball {self.first_contact} instead of Ball {target}")

        # --- Mid-shot pocketing detection ---
        # Track balls disappearing frame-to-frame during settling.
        if self._prev_shot_labels is not None:
            pocketed_set = {l for l, (s, _) in self.ball_status.items() if s == "pocketed"}
            just_gone = self._prev_shot_labels - current_labels - pocketed_set - self.mid_shot_pocketed
            for label in just_gone:
                if label == "0":
                    continue  # Scratch handled separately in _process_shot.
                self.mid_shot_pocketed.add(label)
                if self.first_contact and label != self.first_contact:
                    self.pending_events.append(("combo", label))
                    print(f"COMBO — Ball {label} pocketed off Ball {self.first_contact}")

        self._prev_shot_labels = set(current_labels)

    def handle_voice_command(self, command):
        """Dispatch a voice/keyboard command. Returns description string."""
        if command == "foul":
            self._save_undo_snapshot()
            self._switch_player()
            self.ball_in_hand = True
            self.state = "idle"
            self.settle_count = 0
            msg = f"FOUL — Player {self.current_player} ball in hand"
            self.last_event = msg
            print(msg)
            return msg
        elif command == "ball_in_hand":
            self.ball_in_hand = True
            self.state = "idle"
            self.settle_count = 0
            msg = f"Ball in hand — Player {self.current_player}"
            self.last_event = msg
            print(msg)
            return msg
        elif command == "new_game":
            self._save_undo_snapshot()
            self.reset()
            return "NEW GAME"
        elif command == "undo":
            if self._undo():
                msg = f"UNDO — Player {self.current_player}'s turn"
                self.last_event = msg
                print(msg)
                return msg
            return "Nothing to undo"
        return ""

    def _save_undo_snapshot(self):
        """Deep-copy current state onto the undo stack (max 5)."""
        snapshot = {
            "current_player": self.current_player,
            "scores": copy.deepcopy(self.scores),
            "ball_status": copy.deepcopy(self.ball_status),
            "state": self.state,
            "before_balls": set(self.before_balls),
            "before_positions": dict(self.before_positions),
            "last_positions": dict(self.last_positions),
            "last_event": self.last_event,
            "ball_in_hand": self.ball_in_hand,
        }
        self._undo_stack.append(snapshot)
        if len(self._undo_stack) > 5:
            self._undo_stack.pop(0)

    def _undo(self):
        """Pop and restore last snapshot. Returns True if successful."""
        if not self._undo_stack:
            return False
        snapshot = self._undo_stack.pop()
        prev_ball_status = self.ball_status
        self.current_player = snapshot["current_player"]
        self.scores = snapshot["scores"]
        self.ball_status = snapshot["ball_status"]
        self.state = "idle"
        self.before_balls = set()
        self.before_positions = {}
        self.last_positions = snapshot["last_positions"]
        self.last_event = snapshot["last_event"]
        self.ball_in_hand = snapshot["ball_in_hand"]
        self.settle_count = 0
        self.prev_positions = {}
        # Track balls that were pocketed but are now restored to on_table.
        # These are invisible to the tracker (hanging in pocket) but should
        # count as pocketed when the next real shot is processed.
        self._ghost_balls = set()
        for label, (status, _) in self.ball_status.items():
            if status == "on_table":
                prev = prev_ball_status.get(label)
                if prev and prev[0] == "pocketed":
                    self._ghost_balls.add(label)
        if self._ghost_balls:
            # Undoing a false pocket means the shot was actually a miss —
            # switch turns so the other player is up.
            self._switch_player()
            print(f"Ghost balls (on-table but invisible): {self._ghost_balls}")
        return True

    def update(self, tracker, frame, person_detections=None):
        """Run the shot detection state machine each frame.

        Args:
            tracker: BallTracker instance (for confirmed labels/positions).
            frame: Current BGR frame (for obstruction check).
            person_detections: Pre-computed person detections (avoids re-running).
        """
        current_labels = tracker.get_confirmed_labels()
        current_positions = tracker.get_confirmed_positions()

        # Resolve identity conflicts (e.g., pocketed ball 1 detected = actually ball 9).
        current_labels, current_positions = self._resolve_labels_and_positions(
            current_labels, current_positions
        )

        # Ball-in-hand mode: ignore cue ball for all comparisons.
        if self.ball_in_hand:
            cue_pos = current_positions.get("0")  # save before filtering
            current_labels = current_labels - {"0"}
            current_positions = {k: v for k, v in current_positions.items() if k != "0"}
            # Check if non-cue balls moved (= real shot taken).
            if self._check_motion(current_positions):
                self.ball_in_hand = False
                self.state = "settling"
                self.settle_count = 0
                self.prev_positions = {}
                self._reset_shot_tracking()
                # Inject cue ball position for first-contact tiebreaker.
                if cue_pos:
                    self.before_positions["0"] = cue_pos
                    self.before_balls.add("0")
                print("Ball in hand ended — shot detected")
            # While in ball-in-hand, skip normal state machine.
            for label, pos in current_positions.items():
                self.last_positions[label] = pos
            for label in current_labels:
                if label not in self.ball_status:
                    self.ball_status[label] = ("on_table", None)
            if self.ball_in_hand:
                # Keep updating before snapshot so we don't false-trigger.
                self.before_balls = set(current_labels)
                self.before_positions = dict(current_positions)
                return

        obstructed = is_table_obstructed(frame, self.table_config, person_detections)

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

            if self.before_balls and (obstructed or balls_missing or balls_moving):
                # Shot detected — lock in before snapshot, transition.
                self._reset_shot_tracking()
                if obstructed:
                    self.state = "shooting"
                else:
                    # No obstruction but balls moved or vanished — skip to settling.
                    self.state = "settling"
                    self.settle_count = 0
                    self.prev_positions = {}
            else:
                # Table is quiet — keep updating the "before" snapshot.
                # Exclude balls already marked as pocketed (prevents re-pocketing
                # from tracker flicker / false positives).
                pocketed_labels = {l for l, (s, _) in self.ball_status.items() if s == "pocketed"}
                self.before_balls = set(current_labels) - pocketed_labels
                self.before_positions = {k: v for k, v in current_positions.items() if k not in pocketed_labels}
                # If a ghost ball reappeared to the tracker, it's no longer a ghost.
                self._ghost_balls -= current_labels

        elif self.state == "shooting":
            if obstructed:
                self.clear_count = 0  # reset — still obstructed
            else:
                self.clear_count += 1
                if self.clear_count >= self.clear_threshold:
                    # Sustained clear for ~1s — safe to transition.
                    self.state = "settling"
                    self.settle_count = 0
                    self.prev_positions = {}
                    self.clear_count = 0

        elif self.state == "settling":
            if obstructed:
                # Player leaned back over table.
                self.state = "shooting"
                self.clear_count = 0
                return

            # Detect first contact + mid-shot pocketing in real-time.
            self._detect_shot_events(current_labels, current_positions)

            if self._check_stable(current_positions):
                self.settle_count += 1
            else:
                self.settle_count = 0

            self.prev_positions = dict(current_positions)

            if self.settle_count >= self.settle_threshold:
                # Check if anything changed from the before snapshot.
                # If no balls missing and none moved, this was a false
                # trigger (player got down and back up without shooting).
                balls_missing = self.before_balls - set(current_labels)
                balls_moved = self._check_motion(current_positions)
                if not balls_missing and not balls_moved:
                    print("False trigger — no balls moved or missing, ignoring.")
                    self.before_balls = set(current_labels)
                    self.before_positions = dict(current_positions)
                    self.state = "idle"
                    self.settle_count = 0
                    self.prev_positions = {}
                    self._reset_shot_tracking()
                    return

                self._save_undo_snapshot()
                self._process_shot(current_labels)
                # Reset snapshots to post-shot table state so we don't
                # re-trigger on the same pocketed balls.
                self.before_balls = set(current_labels)
                self.before_positions = dict(current_positions)
                self.state = "idle"
                self._reset_shot_tracking()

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
        """Return True if no balls disappeared and all moved < 3px from last frame."""
        if not self.prev_positions and not current_positions:
            return True  # No balls visible in either frame — table is empty, that's stable.
        if not self.prev_positions:
            return False

        # A ball that was visible last frame is now gone — likely pocketed mid-settle.
        if set(self.prev_positions.keys()) - set(current_positions.keys()):
            return False

        for label, (cx, cy) in current_positions.items():
            if label in self.prev_positions:
                px, py = self.prev_positions[label]
                if np.sqrt((cx - px) ** 2 + (cy - py) ** 2) >= 3:
                    return False
        return True

    def _process_shot(self, current_balls):
        """Process a completed shot under 9-ball rules.

        Rules applied:
        1. Make a ball, no scratch → keep shooting.
        2. Miss (nothing pocketed) → turn switches.
        3. Scratch (cue ball pocketed) → turn switches, ball in hand.
        4. Scratch + 9-ball pocketed → 9-ball spotted back, turn switches.
        5. 9-ball pocketed legally → current player wins.
        """
        after_balls = set(current_balls)
        pocketed = self.before_balls - after_balls

        # Never re-pocket balls already marked as pocketed.
        already_pocketed = {l for l, (s, _) in self.ball_status.items() if s == "pocketed"}
        pocketed = pocketed - already_pocketed

        # Ghost balls: restored by undo but still invisible to tracker.
        if self._ghost_balls:
            still_missing = self._ghost_balls - after_balls
            pocketed = pocketed | still_missing
            self._ghost_balls.clear()

        is_scratch = "0" in pocketed
        is_foul = is_scratch or self.foul_type == "wrong_ball"
        scored = pocketed - {"0"}

        # --- 9-ball specific logic ---

        if is_foul:
            if is_scratch:
                self.ball_status["0"] = ("on_table", None)

            if "9" in scored:
                # 9-ball pocketed on a foul → 9 gets spotted back.
                scored = scored - {"9"}
                self.ball_status["9"] = ("on_table", None)
                print("9-ball pocketed on foul — spotted back.")

            # Other balls pocketed on a foul stay down (9-ball rules).
            for label in sorted(scored, key=lambda x: int(x)):
                self.scores[self.current_player].append(label)
                self.ball_status[label] = ("pocketed", self.current_player)
                pname = self._format_pocket(self._nearest_pocket(label))
                print(f"Player {self.current_player} pocketed Ball {label}{pname} (on foul)")

            if self.foul_type == "wrong_ball":
                foul_reason = "wrong ball first"
            else:
                foul_reason = "scratch"
            self.last_event = f"FOUL ({foul_reason}) — Player {self.current_player}"
            if scored:
                self.last_event += f" — Ball {', '.join(sorted(scored, key=lambda x: int(x)))} stay down"
            print(f"FOUL ({foul_reason})! Ball in hand for opponent.")
            self._switch_player()
            self.ball_in_hand = True

        elif scored:
            # Balls pocketed, no scratch.
            for label in sorted(scored, key=lambda x: int(x)):
                self.scores[self.current_player].append(label)
                self.ball_status[label] = ("pocketed", self.current_player)
                pname = self._format_pocket(self._nearest_pocket(label))
                print(f"Player {self.current_player} pocketed Ball {label}{pname}")

            if "9" in scored:
                # 9-ball pocketed legally — game over!
                labels_str = ", ".join(sorted(scored, key=lambda x: int(x)))
                self.last_event = f"Player {self.current_player} WINS! (9-ball pocketed)"
                self.game_over = True
                self.winner = self.current_player
                print(f"*** GAME OVER — Player {self.current_player} wins! ***")
            else:
                labels_str = ", ".join(sorted(scored, key=lambda x: int(x)))
                self.last_event = f"Player {self.current_player} pocketed Ball {labels_str}"
                # 9-ball rule: make a ball, keep shooting (no turn switch).
        else:
            # Nothing pocketed, no scratch — miss.
            self.last_event = f"Player {self.current_player} missed"
            print(f"Player {self.current_player} missed. Turn switches.")
            self._switch_player()

    def _nearest_pocket(self, label):
        """Find the nearest pocket to a ball's last known position."""
        if self.table_config is None or label not in self.last_positions:
            return "undetermined"

        cx, cy = self.last_positions[label]
        radius = self.table_config["pocket_radius"] * 3.0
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
        self.ball_in_hand = False
        self._undo_stack = []
        self._ghost_balls = set()
        self.clear_count = 0
        self.game_over = False
        self.winner = None
        self._reset_shot_tracking()
        self.pending_events = []
        # Clear the obstruction caches so they rebuild.
        global _rail_polygon_cache, _rail_mask_cache
        _rail_polygon_cache = None
        _rail_mask_cache = None
        print("--- New game started ---")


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

    # Turn indicator / game over.
    if game.game_over:
        turn_text = f"** Player {game.winner} WINS! **"
        cv2.putText(frame, turn_text, (15, y0 + 22), font, 0.6, (0, 255, 0), 2)
    else:
        target = game.target_ball
        target_str = f"  (shoot at {target})" if target else ""
        turn_text = f">> Player {game.current_player}'s Turn{target_str}"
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

    # Ball-in-hand indicator.
    if game.ball_in_hand:
        bih_text = "[BALL IN HAND]"
        cv2.putText(frame, bih_text, (fw - 350, y0 + 22), font, 0.6, (0, 0, 255), 2)

    # Last event.
    if game.last_event:
        cv2.putText(frame, game.last_event, (15, y0 + 42), font, 0.5, (200, 200, 200), 1)


def draw_flash_overlay(frame, text, elapsed, duration=2.0):
    """Draw centered fading text overlay for command confirmation."""
    if elapsed >= duration:
        return
    alpha = max(0.0, 1.0 - elapsed / duration)
    fh, fw = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 3
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = (fw - tw) // 2
    y = (fh + th) // 2

    overlay = frame.copy()
    pad = 20
    cv2.rectangle(overlay, (x - pad, y - th - pad), (x + tw + pad, y + pad), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6 * alpha, frame, 1.0 - 0.6 * alpha, 0, frame)
    color = (0, 255, 255)
    # Modulate text brightness by alpha.
    color = tuple(int(c * alpha) for c in color)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness)


tts_enabled = True


def announce(text):
    """Speak text via Windows SAPI in a daemon thread (non-blocking)."""
    if not tts_enabled:
        return

    def _speak():
        try:
            import pythoncom
            pythoncom.CoInitialize()
            import win32com.client
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            voice.Rate = 3  # slightly faster
            voice.Speak(text, 1)  # SVSFlagsAsync
            # Wait for speech to finish before thread exits and COM uninits.
            voice.WaitUntilDone(-1)
            pythoncom.CoUninitialize()
        except Exception:
            pass  # TTS failure is non-critical.

    threading.Thread(target=_speak, daemon=True).start()


def play_beep(freq=880, duration_ms=150, volume=0.3):
    """Play a short beep via sounddevice, non-blocking."""
    def _beep():
        try:
            sr = 44100
            t = np.linspace(0, duration_ms / 1000, int(sr * duration_ms / 1000), False)
            tone = volume * np.sin(2 * np.pi * freq * t).astype(np.float32)
            sd.play(tone, sr)
        except Exception:
            pass  # Audio failure is non-critical.
    threading.Thread(target=_beep, daemon=True).start()


def main():
    global tts_enabled
    parser = argparse.ArgumentParser(description="Real-time ball detection + classification")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--mic", type=int, default=None, help="Audio input device index for voice commands")
    args = parser.parse_args()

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

    # Voice command setup.
    voice_queue = queue.Queue()
    voice_listener = None
    try:
        from voice import VoiceCommandListener
        voice_listener = VoiceCommandListener(voice_queue, model_size="base", device="cuda",
                                                mic_device=args.mic)
        if not voice_listener.start():
            print("Voice commands disabled (mic/model issue). Keyboard fallbacks active.")
            voice_listener = None
    except Exception as e:
        print(f"Voice commands disabled ({e}). Keyboard fallbacks active.")

    # Colors for display.
    BOX_COLOR = (0, 255, 0)
    TEXT_BG = (0, 0, 0)
    POCKET_COLOR = (0, 0, 255)
    RAIL_COLOR = (0, 255, 255)

    # Flash overlay state.
    flash_text = ""
    flash_start = 0.0

    prev_last_event = ""

    # Replay buffer setup.
    replay_buffer = ReplayBuffer(max_frames=300)
    replay_countdown = -1
    prev_game_state = game.state
    os.makedirs("replays", exist_ok=True)

    print("\nRunning... Press Q to quit, N for new game, F for foul, B for ball-in-hand, U for undo, T for announcer toggle.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect balls (YOLO returns class + confidence in each detection).
        detections = detect_balls(frame)

        # Extract predictions from YOLO detections.
        predictions = [(det[5], det[6]) for det in detections]

        # Update tracker.
        tracked = tracker.update(detections, predictions)

        # Detect persons over the table (run once, reuse for drawing + game logic).
        persons = detect_persons(frame, table_config)

        # Update game state machine.
        prev_game_state = game.state
        game.update(tracker, frame, person_detections=persons)

        # Process real-time shot events (foul buzzer, combo announcements).
        for event in game.pending_events:
            if event == "wrong_ball_foul":
                play_beep(freq=220, duration_ms=500, volume=0.5)
                flash_text = f"FOUL — Wrong ball! Hit {game.first_contact}, target was {game.target_ball}"
                flash_start = time.time()
                announce(f"Foul! Wrong ball. Hit {game.first_contact} instead of {game.target_ball}")
            elif isinstance(event, tuple) and event[0] == "combo":
                combo_label = event[1]
                play_beep(freq=660, duration_ms=200, volume=0.3)
                flash_text = f"COMBO — Ball {combo_label}!"
                flash_start = time.time()
                announce(f"Combo! Ball {combo_label}")
        game.pending_events.clear()

        # Detect shot completion (settling -> idle) and start replay countdown.
        if prev_game_state == "settling" and game.state == "idle":
            replay_countdown = 90  # ~3s of aftermath at 30fps

        # Poll voice commands.
        while True:
            try:
                vcmd = voice_queue.get_nowait()
                cmd_str = vcmd.command.value
                if cmd_str == "announcer":
                    tts_enabled = not tts_enabled
                    state_str = "Announcer on" if tts_enabled else "Announcer off"
                    flash_text = state_str
                    flash_start = time.time()
                    play_beep()
                    announce(state_str)
                    print(f"Voice: [{cmd_str}] \"{vcmd.raw_text}\" -> {state_str}")
                    continue
                msg = game.handle_voice_command(cmd_str)
                if cmd_str == "new_game":
                    tracker = BallTracker()
                if msg:
                    flash_text = msg
                    flash_start = time.time()
                    play_beep()
                    announce(msg)
                    print(f"Voice: [{cmd_str}] \"{vcmd.raw_text}\"")
            except queue.Empty:
                break

        # Announce shot events detected by the state machine.
        if game.last_event != prev_last_event:
            prev_last_event = game.last_event
            # Only announce if the change wasn't already triggered by a voice/key command
            # (those set flash_text, so if flash just fired this frame, skip).
            if flash_text == "" or (time.time() - flash_start) > 0.5:
                announce(game.last_event)

        # Draw person detection overlays.
        for (x1, y1, x2, y2, conf, overlaps) in persons:
            color = (0, 0, 255) if overlaps else (0, 140, 255)  # red if over table, orange if not
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label_text = f"PERSON ({conf:.0%})"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 4, y1 - 2), (0, 0, 0), -1)
            cv2.putText(frame, label_text, (x1 + 2, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Draw ball overlays (with identity resolution applied).
        display_tracked = game.resolve_tracked(tracked)
        for (x, y, w, h, label, conf, tid) in display_tracked:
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

        # Draw flash overlay if active.
        if flash_text:
            elapsed = time.time() - flash_start
            if elapsed < 2.0:
                draw_flash_overlay(frame, flash_text, elapsed)
            else:
                flash_text = ""

        # Add frame to replay buffer (after all overlays are drawn).
        replay_buffer.add_frame(frame)

        # Replay countdown: save buffer when it hits zero.
        if replay_countdown > 0:
            replay_countdown -= 1
        elif replay_countdown == 0:
            replay_countdown = -1
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            replay_buffer.save(f"replays/shot_{ts}.avi")

        cv2.imshow("Pool Ball Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("n"), ord("N")):
            msg = game.handle_voice_command("new_game")
            tracker = BallTracker()
            flash_text = msg
            flash_start = time.time()
            play_beep()
            announce(msg)
        elif key in (ord("f"), ord("F")):
            msg = game.handle_voice_command("foul")
            flash_text = msg
            flash_start = time.time()
            play_beep()
            announce(msg)
        elif key in (ord("b"), ord("B")):
            msg = game.handle_voice_command("ball_in_hand")
            flash_text = msg
            flash_start = time.time()
            play_beep()
            announce(msg)
        elif key in (ord("u"), ord("U")):
            msg = game.handle_voice_command("undo")
            flash_text = msg
            flash_start = time.time()
            play_beep()
            announce(msg)
        elif key in (ord("t"), ord("T")):
            tts_enabled = not tts_enabled
            state_str = "Announcer on" if tts_enabled else "Announcer off"
            flash_text = state_str
            flash_start = time.time()
            play_beep()
            announce(state_str)

    if voice_listener:
        voice_listener.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
