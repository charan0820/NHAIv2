import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import os
import logging

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# EXIF extraction
# --------------------------------------------------------------------------

def get_exif_data(image_path: str) -> tuple:
    try:
        img = Image.open(image_path)
        exif_raw = img._getexif()
    except Exception as exc:
        logger.debug(f"Could not open image for EXIF: {exc}")
        return None, None, None

    if not exif_raw:
        return None, None, None

    exif = {TAGS.get(k, k): v for k, v in exif_raw.items()}

    lat, lon = None, None
    gps_raw = exif.get("GPSInfo")
    if gps_raw:
        gps = {GPSTAGS.get(k, k): v for k, v in gps_raw.items()}
        try:
            def dms_to_dd(dms):
                d, m, s = [float(x) for x in dms]
                return d + m / 60.0 + s / 3600.0
            lat = dms_to_dd(gps["GPSLatitude"])
            if gps.get("GPSLatitudeRef", "N") == "S":
                lat = -lat
            lon = dms_to_dd(gps["GPSLongitude"])
            if gps.get("GPSLongitudeRef", "E") == "W":
                lon = -lon
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug(f"GPS decode failed: {exc}")
            lat, lon = None, None

    timestamp = exif.get("DateTimeOriginal") or exif.get("DateTime")
    return lat, lon, timestamp


# --------------------------------------------------------------------------
# Environmental condition inference
# --------------------------------------------------------------------------

def infer_environmental_conditions(image: np.ndarray) -> tuple[str, str, float]:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L   = lab[:, :, 0].astype(np.float32)
    mean_L   = float(np.mean(L))
    contrast = float(np.std(L))

    hsv             = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mean_saturation = float(np.mean(hsv[:, :, 1]))

    if mean_L > 100:
        time_of_day = "day";       env_factor = 1.0
    elif mean_L > 60:
        time_of_day = "day";       env_factor = 0.95
    elif mean_L > 40:
        time_of_day = "dusk/dawn"; env_factor = 0.88
    else:
        time_of_day = "night";     env_factor = 0.70

    if contrast < 25 and mean_saturation < 40:
        weather     = "heavy fog/rain"; env_factor *= 0.60
    elif contrast < 35 and mean_saturation < 55:
        weather     = "fog/rain";       env_factor *= 0.75
    elif contrast < 45 and mean_saturation < 70:
        weather     = "overcast";       env_factor *= 0.90
    else:
        weather = "clear"

    return time_of_day, weather, float(np.clip(env_factor, 0.1, 1.0))


# --------------------------------------------------------------------------
# Lane marking detection — road surface only, vehicles/sky/poles excluded
# --------------------------------------------------------------------------

def detect_lane_markings(
    image: np.ndarray,
    min_length: int = 40,
    max_gap: int    = 30,
    nms_dist: int   = 40,
) -> list[tuple[int, int, int, int]]:
    """
    Detect white/yellow lane markings strictly on the road surface.

    Returns bounding boxes in FULL image coordinates.
    Each returned box tightly wraps a distinct lane-marking segment.

    Key fixes vs. previous version
    --------------------------------
    * x-coordinates are now correctly offset back to full-image space
      (the old code forgot to add roi_x_offset — there was none, but the
      local x1/x2 were already full-width so that was fine; the real bug
      was that the boxes were the raw line endpoints, not padded segments).
    * Boxes are padded around the line so they represent the physical
      marking width (~8 px each side) rather than a 1-px hairline.
    * Aspect-ratio guard relaxed: dashed lane markings are often taller
      than wide when viewed head-on (bh > bw), so we only reject lines
      that are *extremely* steep (bh > bw * 3.0).
    * min_length lowered to 40 px so shorter dashes are not dropped.
    * NMS distance increased to 40 px to better merge nearby parallels.
    * Angle filter unchanged: 20°–80° and 100°–160°.
    """
    h, w = image.shape[:2]

    # 1. Road-surface ROI: bottom 45 % (slightly more road captured)
    roi_top = int(h * 0.55)
    roi     = image[roi_top:h, 0:w]

    # 2. White + yellow colour mask (slightly relaxed thresholds)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    white_mask = cv2.inRange(hsv,
        np.array([0,   0, 160], dtype=np.uint8),   # was 180 — catches off-white
        np.array([180, 50, 255], dtype=np.uint8))

    yellow_mask = cv2.inRange(hsv,
        np.array([15,  60,  80], dtype=np.uint8),   # slightly wider sat/val
        np.array([38, 255, 255], dtype=np.uint8))

    colour_mask = cv2.bitwise_or(white_mask, yellow_mask)

    # 3. Remove small speckles (headlights, reflections)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    colour_mask = cv2.morphologyEx(colour_mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    colour_mask = cv2.morphologyEx(colour_mask, cv2.MORPH_DILATE, kernel, iterations=1)

    # Edge detection only on colour-masked pixels
    gray        = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    masked_gray = cv2.bitwise_and(gray, gray, mask=colour_mask)
    blur        = cv2.GaussianBlur(masked_gray, (5, 5), 0)
    edges       = cv2.Canny(blur, 40, 120)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=40,
        minLineLength=min_length,
        maxLineGap=max_gap,
    )

    if lines is None:
        return []

    PAD = 8   # physical half-width of a lane marking in pixels

    accepted: list[tuple[int, int, int, int]] = []
    midpoints: list[tuple[float, float]]       = []

    for line in lines:
        x1, y1, x2, y2 = [int(v) for v in line[0]]
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_length:
            continue

        angle = float(abs(np.degrees(np.arctan2(dy, dx))))

        # 4. Angle filter — keep diagonal/horizontal lane marks, reject near-vertical
        is_lane_angle = (20.0 < angle < 80.0) or (100.0 < angle < 160.0)
        if not is_lane_angle:
            continue

        # 5. Relaxed aspect-ratio guard: only drop near-vertical segments
        bw = max(abs(dx), 1)
        bh = max(abs(dy), 1)
        if bh > bw * 3.0:   # was 1.5 — dashed marks can be taller than wide
            continue

        # Convert to full-image coordinates
        fy1 = y1 + roi_top
        fy2 = y2 + roi_top

        # Build padded bounding box around the line segment
        lx1 = int(max(0, min(x1, x2) - PAD))
        lx2 = int(min(w, max(x1, x2) + PAD))
        ly1 = int(max(0, min(fy1, fy2) - PAD))
        ly2 = int(min(h, max(fy1, fy2) + PAD))

        mx = (lx1 + lx2) / 2.0
        my = (ly1 + ly2) / 2.0

        # 6. NMS — suppress near-duplicate detections
        too_close = any(
            abs(mx - pmx) < nms_dist and abs(my - pmy) < nms_dist
            for pmx, pmy in midpoints
        )
        if too_close:
            continue

        accepted.append((lx1, ly1, lx2, ly2))
        midpoints.append((mx, my))

    return accepted


# --------------------------------------------------------------------------
# Road sign detection  — triangular + rectangular + circular
# --------------------------------------------------------------------------

def detect_circular_signs(
    image: np.ndarray,
) -> list[tuple[int, int, int, int, str]]:
    """
    Detect circular road signs (speed-limit / prohibitory) via
    red/blue colour mask + Hough circles.

    Works in the upper 75 % of the frame (where signs live).
    Returns list of (x1, y1, x2, y2, label).
    """
    h, w = image.shape[:2]
    sign_bottom = int(h * 0.75)
    roi = image[0:sign_bottom, 0:w]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Red (two HSV ranges because hue wraps)
    r1 = cv2.inRange(hsv, np.array([0,   100, 60]), np.array([12,  255, 255]))
    r2 = cv2.inRange(hsv, np.array([158, 100, 60]), np.array([180, 255, 255]))
    red_mask  = cv2.bitwise_or(r1, r2)

    # Blue
    blue_mask = cv2.inRange(hsv, np.array([95, 100, 60]), np.array([135, 255, 255]))

    detections: list[tuple[int, int, int, int, str]] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for mask, label in [(red_mask, "speed_limit_sign"), (blue_mask, "prohibitory_sign")]:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        gray_r  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        masked  = cv2.bitwise_and(gray_r, gray_r, mask=closed)
        blurred = cv2.GaussianBlur(masked, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=25,
            param1=50,
            param2=22,
            minRadius=12,
            maxRadius=min(w, sign_bottom) // 4,
        )

        if circles is not None:
            for cx, cy, r in np.round(circles[0]).astype(int):
                pad = int(r * 0.20)
                x1  = int(max(0, cx - r - pad))
                y1  = int(max(0, cy - r - pad))
                x2  = int(min(w, cx + r + pad))
                y2  = int(min(sign_bottom, cy + r + pad))
                if x2 > x1 and y2 > y1:
                    detections.append((x1, y1, x2, y2, label))

    return detections


def detect_triangular_signs(
    image: np.ndarray,
) -> list[tuple[int, int, int, int, str]]:
    """
    Detect triangular warning signs (red-bordered triangle on white/yellow).

    Strategy:
    1. Build red colour mask in upper 80 % of the frame.
    2. Find contours; filter by:
       - area (sign must be reasonably large)
       - approximated polygon with 3 vertices → triangle
       - aspect ratio close to 1 (equilateral-ish)
    Returns list of (x1, y1, x2, y2, 'warning_sign').
    """
    h, w = image.shape[:2]
    sign_bottom = int(h * 0.80)
    roi = image[0:sign_bottom, 0:w]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    r1 = cv2.inRange(hsv, np.array([0,   80, 50]), np.array([14,  255, 255]))
    r2 = cv2.inRange(hsv, np.array([155, 80, 50]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(r1, r2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE,  kernel, iterations=3)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_DILATE, kernel, iterations=1)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections: list[tuple[int, int, int, int, str]] = []
    min_area = (min(h, w) * 0.03) ** 2   # ~3 % of shorter dimension squared

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.06 * peri, True)

        # Accept triangles (3 vertices) or near-triangles (4 vertices due to noise)
        if len(approx) not in (3, 4):
            continue

        x, y, bw, bh = cv2.boundingRect(approx)
        aspect = bw / max(bh, 1)
        if not (0.5 < aspect < 2.0):
            continue

        pad = int(max(bw, bh) * 0.08)
        x1 = int(max(0, x - pad))
        y1 = int(max(0, y - pad))
        x2 = int(min(w, x + bw + pad))
        y2 = int(min(sign_bottom, y + bh + pad))

        if x2 > x1 and y2 > y1:
            detections.append((x1, y1, x2, y2, "warning_sign"))

    return detections


def detect_rectangular_signs(
    image: np.ndarray,
) -> list[tuple[int, int, int, int, str]]:
    """
    Detect rectangular road signs — primarily blue/green direction boards
    and white regulatory signs.

    Strategy:
    1. Build blue/green/white colour masks in upper 85 % of the frame.
    2. Find contours; filter by:
       - area threshold
       - approximated polygon with 4 vertices → quadrilateral
       - aspect ratio: wider than tall (direction boards are landscape)
       - solidity (filled area / convex hull area) > 0.7
    Returns list of (x1, y1, x2, y2, label).
    """
    h, w = image.shape[:2]
    sign_bottom = int(h * 0.85)
    roi = image[0:sign_bottom, 0:w]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Blue direction boards (Indian highways: deep blue)
    blue_mask = cv2.inRange(hsv,
        np.array([95,  60, 40]),
        np.array([135, 255, 255]))

    # Green direction boards
    green_mask = cv2.inRange(hsv,
        np.array([40,  50, 40]),
        np.array([90, 255, 200]))

    # White regulatory boards (very low saturation, high value)
    white_mask = cv2.inRange(hsv,
        np.array([0,   0, 180]),
        np.array([180, 40, 255]))

    combined = cv2.bitwise_or(blue_mask, cv2.bitwise_or(green_mask, white_mask))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE,  kernel, iterations=3)
    combined = cv2.morphologyEx(combined, cv2.MORPH_DILATE, kernel, iterations=1)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections: list[tuple[int, int, int, int, str]] = []
    min_area = (min(h, w) * 0.04) ** 2

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / max(hull_area, 1)
        if solidity < 0.60:
            continue

        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)

        # Accept quadrilaterals (4 vertices); also 5 for slightly irregular boards
        if len(approx) not in (4, 5):
            continue

        x, y, bw, bh = cv2.boundingRect(approx)
        aspect = bw / max(bh, 1)
        # Direction boards: landscape (wider than tall); skip portrait regions
        if aspect < 0.8:
            continue
        # Skip very large blobs that are the entire sky/road
        if bw > w * 0.80 or bh > sign_bottom * 0.50:
            continue

        # Determine label from dominant colour
        roi_patch = image[y:y+bh, x:x+bw]
        if roi_patch.size == 0:
            continue
        hsv_patch = cv2.cvtColor(roi_patch, cv2.COLOR_BGR2HSV)
        b_px = int(np.sum(cv2.inRange(hsv_patch, np.array([95,60,40]), np.array([135,255,255]))))
        g_px = int(np.sum(cv2.inRange(hsv_patch, np.array([40,50,40]),  np.array([90,255,200]))))
        if b_px >= g_px:
            label = "direction_sign"
        else:
            label = "direction_sign_green"

        pad = int(max(bw, bh) * 0.04)
        x1 = int(max(0, x - pad))
        y1 = int(max(0, y - pad))
        x2 = int(min(w, x + bw + pad))
        y2 = int(min(sign_bottom, y + bh + pad))

        if x2 > x1 and y2 > y1:
            detections.append((x1, y1, x2, y2, label))

    return detections


# --------------------------------------------------------------------------
# RA proxy computation  (recalibrated scaling)
# --------------------------------------------------------------------------

def compute_ra_proxy(
    roi: np.ndarray,
    bbox_height_px: int,
    env_factor: float = 1.0,
) -> float:
    """
    Estimate a retroreflectivity proxy score in [0, 100].

    Recalibrated so a well-lit daytime sign at typical camera distance
    scores ~55–85 rather than always < 15.
    """
    if roi is None or roi.size == 0 or bbox_height_px <= 0:
        return 0.0

    try:
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    except cv2.error:
        return 0.0

    L     = lab[:, :, 0].astype(np.float32)
    mu    = float(np.mean(L)) + 1e-6
    sigma = float(np.std(L))

    B = mu / 255.0 * 100.0
    C = float(np.clip(sigma / mu * 30.0, 0.1, 50.0))
    S = float(np.clip(float(np.max(L)) / mu, 1.0, 4.0))

    sx = cv2.Sobel(L, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(L, cv2.CV_64F, 0, 1, ksize=3)
    E  = float(np.clip(float(np.mean(np.hypot(sx, sy))) / 50.0, 0.1, 5.0))

    d = float(np.clip(300.0 / (bbox_height_px + 1e-6), 0.5, 10.0))

    raw        = (B * C * S * E) / (d ** 2 + 1e-6)
    normalized = raw * 0.18 * env_factor

    return float(np.clip(normalized, 0.0, 100.0))


# --------------------------------------------------------------------------
# Condition / recommendation helpers
# --------------------------------------------------------------------------

def condition_from_ra(ra_score: float) -> str:
    if ra_score > 70:
        return "Good"
    elif ra_score >= 40:
        return "Moderate"
    return "Poor"


def recommendation_from_ra(ra_score: float, asset_class: str) -> str:
    if ra_score > 70:
        return "No action required"
    elif ra_score >= 40:
        return f"Schedule maintenance for {asset_class} within 3 months"
    return f"Immediate repair / replacement required for {asset_class}"
