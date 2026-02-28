"""Debug ball detection - visualize each step on a frame from a video."""

import glob
import cv2
import numpy as np
from detect import FELT_HSV_LOW, FELT_HSV_HIGH, detect_balls

# Grab a frame from the first video.
videos = sorted(glob.glob("data/videos/*.mp4"))
if not videos:
    print("No videos found")
    exit()

cap = cv2.VideoCapture(videos[0])
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Could not read frame")
    exit()

print(f"Frame shape: {frame.shape}")
print(f"Felt HSV low:  {FELT_HSV_LOW}")
print(f"Felt HSV high: {FELT_HSV_HIGH}")

# Reproduce the new detect.py logic step by step for visualization.
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
felt_mask = cv2.inRange(hsv, FELT_HSV_LOW, FELT_HSV_HIGH)

# Find table surface (largest felt contour).
felt_contours, _ = cv2.findContours(felt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
table_contour = max(felt_contours, key=cv2.contourArea)
table_area = cv2.contourArea(table_contour)
print(f"\nFelt mask coverage: {100*np.count_nonzero(felt_mask)/felt_mask.size:.1f}%")
print(f"Table contour area: {table_area:.0f} pixels")

# Table-only mask.
table_mask = np.zeros(felt_mask.shape, dtype=np.uint8)
cv2.drawContours(table_mask, [table_contour], -1, 255, -1)

# Balls = non-felt within table.
ball_mask = cv2.bitwise_and(cv2.bitwise_not(felt_mask), table_mask)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
cleaned = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN, kernel, iterations=2)
cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"Ball candidates (contours within table): {len(contours)}")

print(f"\nAll contours (sorted by area):")
for i, c in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:20]):
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    circ = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
    x, y, w, h = cv2.boundingRect(c)
    status = "PASS" if (400 <= area <= 8000 and circ >= 0.7) else "FAIL"
    print(f"  #{i}: area={area:.0f}, circ={circ:.2f}, bbox=({x},{y},{w}x{h}) [{status}]")

# Also test detect_balls() directly.
results = detect_balls(frame)
print(f"\ndetect_balls() returned: {len(results)} balls")

# Save debug images.
cv2.imwrite("debug_original.png", frame)
cv2.imwrite("debug_felt_mask.png", felt_mask)
cv2.imwrite("debug_table_mask.png", table_mask)
cv2.imwrite("debug_ball_mask.png", cleaned)

debug_frame = frame.copy()
cv2.drawContours(debug_frame, [table_contour], -1, (255, 0, 0), 2)
for c in contours:
    area = cv2.contourArea(c)
    x, y, w, h = cv2.boundingRect(c)
    perimeter = cv2.arcLength(c, True)
    circ = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
    color = (0, 255, 0) if (400 <= area <= 8000 and circ >= 0.7) else (0, 0, 255)
    cv2.drawContours(debug_frame, [c], -1, color, 2)
    cv2.putText(debug_frame, f"a={area:.0f} c={circ:.2f}", (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
cv2.imwrite("debug_contours.png", debug_frame)

print("\nSaved: debug_original.png, debug_felt_mask.png, debug_table_mask.png, debug_ball_mask.png, debug_contours.png")
