"""Shared ball detection utility using HSV-based blue felt masking."""

import cv2
import numpy as np

# Default HSV range for blue pool table felt.
# Tune these for your specific table and lighting conditions.
FELT_HSV_LOW = np.array([96, 49, 63])
FELT_HSV_HIGH = np.array([114, 175, 255])

# Ball size constraints (in pixels) - adjust for your camera resolution/distance.
MIN_BALL_AREA = 400
MAX_BALL_AREA = 8000
MIN_CIRCULARITY = 0.7

# Padding around detected ball for crop (as fraction of ball radius).
CROP_PADDING = 0.4

# Output crop size.
CROP_SIZE = 96


def detect_balls(frame, felt_low=None, felt_high=None, min_area=None, max_area=None):
    """Detect balls on a blue felt pool table.

    Args:
        frame: BGR image from webcam.
        felt_low: Lower HSV bound for felt color.
        felt_high: Upper HSV bound for felt color.
        min_area: Minimum contour area for a ball.
        max_area: Maximum contour area for a ball.

    Returns:
        List of (x, y, w, h, cropped_image) tuples where x,y is top-left
        of the bounding box, w,h are dimensions, and cropped_image is the
        96x96 resized crop.
    """
    if felt_low is None:
        felt_low = FELT_HSV_LOW
    if felt_high is None:
        felt_high = FELT_HSV_HIGH
    if min_area is None:
        min_area = MIN_BALL_AREA
    if max_area is None:
        max_area = MAX_BALL_AREA

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Mask the blue felt.
    felt_mask = cv2.inRange(hsv, felt_low, felt_high)

    # Find the table surface: largest felt contour.
    felt_contours, _ = cv2.findContours(felt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not felt_contours:
        return []

    table_contour = max(felt_contours, key=cv2.contourArea)

    # Create a mask for only the table region.
    table_mask = np.zeros(felt_mask.shape, dtype=np.uint8)
    cv2.drawContours(table_mask, [table_contour], -1, 255, -1)

    # Find balls: non-felt pixels WITHIN the table region only.
    ball_mask = cv2.bitwise_and(cv2.bitwise_not(felt_mask), table_mask)

    # Clean up noise.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    results = []
    h_frame, w_frame = frame.shape[:2]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        # Circularity check - but be lenient for partial detections
        # (e.g. blue-striped balls whose stripe blends into felt).
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)

        # Use min enclosing circle to check if this could be part of a ball.
        # A crescent/oval from a stripe ball will have a reasonable enclosing
        # circle even though its contour circularity is low.
        (ec_x, ec_y), ec_radius = cv2.minEnclosingCircle(contour)
        enclosing_area = np.pi * ec_radius * ec_radius
        fill_ratio = area / enclosing_area if enclosing_area > 0 else 0

        # Accept if: good circularity OR partial fill of a ball-sized circle.
        if circularity < MIN_CIRCULARITY and fill_ratio < 0.35:
            continue

        # Also reject if enclosing circle is way too big or small for a ball.
        if enclosing_area < min_area * 0.5 or enclosing_area > max_area * 2:
            continue

        # Use enclosing circle center for more stable crops.
        cx, cy = int(ec_x), int(ec_y)
        radius_int = int(ec_radius)

        # Bounding box from enclosing circle.
        x = max(0, cx - radius_int)
        y = max(0, cy - radius_int)
        w = min(w_frame, cx + radius_int) - x
        h = min(h_frame, cy + radius_int) - y

        # Make square crop with padding.
        pad = int(ec_radius * CROP_PADDING)
        half_side = radius_int + pad

        x1 = max(0, cx - half_side)
        y1 = max(0, cy - half_side)
        x2 = min(w_frame, cx + half_side)
        y2 = min(h_frame, cy + half_side)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_resized = cv2.resize(crop, (CROP_SIZE, CROP_SIZE))
        results.append((x, y, w, h, crop_resized))

    return results
