"""Interactive table geometry calibration tool.

Opens the camera, captures a frame, and lets the user click to define:
  1. Six pocket centers (top-left, top-center, top-right,
     bottom-right, bottom-center, bottom-left)
  2. Four rail cushion corners (top-left, top-right,
     bottom-right, bottom-left)
  3. Pocket detection radius (adjustable with +/- keys)

Saves the result to config/table.json.

Usage:
    python calibrate.py [--camera 0]
"""

import argparse
import json
import os

import cv2
import numpy as np

POCKET_NAMES = [
    "top_left", "top_center", "top_right",
    "bottom_right", "bottom_center", "bottom_left",
]

RAIL_CORNER_NAMES = [
    "top_left", "top_right", "bottom_right", "bottom_left",
]

CONFIG_PATH = os.path.join("config", "table.json")
WINDOW_NAME = "Table Calibration"

# Colors (BGR).
POCKET_COLOR = (0, 0, 255)       # Red
RAIL_COLOR = (0, 255, 255)       # Yellow
RADIUS_COLOR = (0, 165, 255)     # Orange
TEXT_COLOR = (255, 255, 255)      # White
TEXT_BG = (0, 0, 0)               # Black


class Calibrator:
    """State machine for the calibration workflow."""

    def __init__(self, frame):
        self.original = frame.copy()
        self.frame = frame.copy()
        self.pockets = []          # List of (x, y) tuples.
        self.rail_corners = []     # List of (x, y) tuples.
        self.pocket_radius = 40
        self.step = "pockets"      # "pockets" -> "rails" -> "radius"

    def reset(self):
        self.pockets.clear()
        self.rail_corners.clear()
        self.pocket_radius = 40
        self.step = "pockets"
        self.frame = self.original.copy()

    def handle_click(self, x, y):
        if self.step == "pockets" and len(self.pockets) < 6:
            self.pockets.append((x, y))
            if len(self.pockets) == 6:
                self.step = "rails"
        elif self.step == "rails" and len(self.rail_corners) < 4:
            self.rail_corners.append((x, y))
            if len(self.rail_corners) == 4:
                self.step = "radius"

    def adjust_radius(self, delta):
        if self.step == "radius":
            self.pocket_radius = max(10, self.pocket_radius + delta)

    def prompt_text(self):
        if self.step == "pockets":
            idx = len(self.pockets)
            if idx < 6:
                name = POCKET_NAMES[idx].replace("_", " ").title()
                return f"Click pocket {idx + 1}/6: {name}"
            return "All pockets placed"
        elif self.step == "rails":
            idx = len(self.rail_corners)
            if idx < 4:
                name = RAIL_CORNER_NAMES[idx].replace("_", " ").title()
                return f"Click rail corner {idx + 1}/4: {name}"
            return "All rail corners placed"
        else:
            return (
                f"Pocket radius: {self.pocket_radius}  "
                "(+/- to adjust, S to save, R to restart)"
            )

    def redraw(self):
        self.frame = self.original.copy()

        # Draw pockets.
        for i, (px, py) in enumerate(self.pockets):
            cv2.circle(self.frame, (px, py), 8, POCKET_COLOR, -1)
            cv2.circle(self.frame, (px, py), 10, POCKET_COLOR, 2)
            label = POCKET_NAMES[i].replace("_", " ").upper()
            cv2.putText(self.frame, label, (px - 30, py - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, POCKET_COLOR, 1)

        # Draw pocket radius circles in radius step.
        if self.step == "radius":
            overlay = self.frame.copy()
            for px, py in self.pockets:
                cv2.circle(overlay, (px, py), self.pocket_radius, RADIUS_COLOR, -1)
            cv2.addWeighted(overlay, 0.3, self.frame, 0.7, 0, self.frame)
            # Redraw solid pocket dots on top.
            for px, py in self.pockets:
                cv2.circle(self.frame, (px, py), 8, POCKET_COLOR, -1)
                cv2.circle(self.frame, (px, py), self.pocket_radius, RADIUS_COLOR, 2)

        # Draw rail corners and edges.
        for i, (rx, ry) in enumerate(self.rail_corners):
            cv2.circle(self.frame, (rx, ry), 6, RAIL_COLOR, -1)
            if i > 0:
                prev = self.rail_corners[i - 1]
                cv2.line(self.frame, prev, (rx, ry), RAIL_COLOR, 2)
        if len(self.rail_corners) == 4:
            cv2.line(self.frame, self.rail_corners[3], self.rail_corners[0],
                     RAIL_COLOR, 2)

        # Draw prompt text with background.
        prompt = self.prompt_text()
        (tw, th), _ = cv2.getTextSize(prompt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(self.frame, (0, 0), (tw + 20, th + 20), TEXT_BG, -1)
        cv2.putText(self.frame, prompt, (10, th + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)

        # Bottom help text.
        help_text = "R: Restart | S: Save | Q: Quit"
        (hw, hh), _ = cv2.getTextSize(help_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        h, w = self.frame.shape[:2]
        cv2.rectangle(self.frame, (0, h - hh - 20), (hw + 20, h), TEXT_BG, -1)
        cv2.putText(self.frame, help_text, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)

    def save(self):
        if len(self.pockets) != 6 or len(self.rail_corners) != 4:
            print("Cannot save: calibration incomplete.")
            return False

        data = {
            "pockets": [
                {"name": POCKET_NAMES[i], "x": p[0], "y": p[1]}
                for i, p in enumerate(self.pockets)
            ],
            "pocket_radius": self.pocket_radius,
            "rail_corners": [
                {"name": RAIL_CORNER_NAMES[i], "x": c[0], "y": c[1]}
                for i, c in enumerate(self.rail_corners)
            ],
        }

        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        with open(CONFIG_PATH, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Saved calibration to {CONFIG_PATH}")
        return True


def mouse_callback(event, x, y, flags, param):
    cal = param
    if event == cv2.EVENT_LBUTTONDOWN:
        cal.handle_click(x, y)


def main():
    parser = argparse.ArgumentParser(description="Table geometry calibration")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}")
        return

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("Capturing frame...")
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("Error: Could not capture frame.")
        return

    print(f"Captured {frame.shape[1]}x{frame.shape[0]} frame.")

    cal = Calibrator(frame)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback, cal)

    print("Click the 6 pocket centers in order:")
    print("  1) Top-left  2) Top-center  3) Top-right")
    print("  4) Bottom-right  5) Bottom-center  6) Bottom-left")
    print()
    print("Then click the 4 rail cushion corners:")
    print("  1) Top-left  2) Top-right  3) Bottom-right  4) Bottom-left")
    print()
    print("Keys: +/- adjust pocket radius, S save, R restart, Q quit")

    while True:
        cal.redraw()
        cv2.imshow(WINDOW_NAME, cal.frame)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("r"), ord("R")):
            cal.reset()
            print("Reset calibration.")
        elif key in (ord("s"), ord("S")):
            if cal.save():
                break
        elif key in (ord("+"), ord("="), 43):
            cal.adjust_radius(5)
        elif key in (ord("-"), ord("_"), 45):
            cal.adjust_radius(-5)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
