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
    min_length: int = 60,
    max_gap: int    = 20,
    nms_dist: int   = 25,
) -> list[tuple[int, int, int, int]]:
    """
    Detect white/yellow lane markings strictly on the road surface.

    Approach:
    1. Bottom 40 % ROI only → eliminates sky, signs, and most vehicles.
    2. White + yellow HSV mask applied BEFORE edge detection so vehicle
       bodies (grey/dark) and poles are suppressed at the pixel level.
    3. Morphological open removes small colour speckles (headlights, reflections).
    4. Strict angle filter: keeps only 20°–80° and 100°–160° lines —
       near-vertical lines (poles, car sides) are rejected.
    5. Aspect-ratio guard: segment bounding box must be wider than tall.
    6. NMS on midpoints to merge duplicate nearby detections.
    """
    h, w = image.shape[:2]

    # 1. Road-surface ROI: bottom 40 % only
    roi_top = int(h * 0.60)
    roi     = image[roi_top:h, 0:w]

    # 2. White + yellow colour mask
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    white_mask = cv2.inRange(hsv,
        np.array([0,   0, 180], dtype=np.uint8),
        np.array([180, 40, 255], dtype=np.uint8))

    yellow_mask = cv2.inRange(hsv,
        np.array([15,  80, 100], dtype=np.uint8),
        np.array([35, 255, 255], dtype=np.uint8))

    colour_mask = cv2.bitwise_or(white_mask, yellow_mask)

    # 3. Remove small speckles
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    colour_mask = cv2.morphologyEx(colour_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Edge detection only on colour-masked pixels
    gray        = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    masked_gray = cv2.bitwise_and(gray, gray, mask=colour_mask)
    blur        = cv2.GaussianBlur(masked_gray, (5, 5), 0)
    edges       = cv2.Canny(blur, 50, 150)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=50,
        minLineLength=min_length,
        maxLineGap=max_gap,
    )

    if lines is None:
        return []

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

        # 4. Angle filter — keep diagonal/horizontal lane marks, reject vertical
        is_lane_angle = (20.0 < angle < 80.0) or (100.0 < angle < 160.0)
        if not is_lane_angle:
            continue

        # 5. Aspect-ratio guard: bbox must be wider than tall
        bw = max(abs(x2 - x1), 1)
        bh = max(abs(y2 - y1), 1)
        if bh > bw * 1.5:
            continue

        # Offset y back to full-image coordinates
        fy1 = y1 + roi_top
        fy2 = y2 + roi_top
        mx  = (x1 + x2) / 2.0
        my  = (fy1 + fy2) / 2.0

        # 6. NMS
        too_close = any(
            abs(mx - pmx) < nms_dist and abs(my - pmy) < nms_dist
            for pmx, pmy in midpoints
        )
        if too_close:
            continue

        accepted.append((x1, fy1, x2, fy2))
        midpoints.append((mx, my))

    return accepted


# --------------------------------------------------------------------------
# Circular sign detection (speed-limit / prohibitory signs)
# --------------------------------------------------------------------------

def detect_circular_signs(
    image: np.ndarray,
) -> list[tuple[int, int, int, int, str]]:
    """
    Find circular road signs via red/blue colour mask + Hough circles.
    Works in the upper 70 % of the frame (where signs live).

    Returns list of (x1, y1, x2, y2, label).
    Labels: 'speed_limit_sign' (red border) | 'prohibitory_sign' (blue fill).
    """
    h, w = image.shape[:2]
    sign_bottom = int(h * 0.70)
    roi = image[0:sign_bottom, 0:w]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Red (two HSV ranges because hue wraps around 0/180)
    r1 = cv2.inRange(hsv, np.array([0,  120, 80]), np.array([10, 255, 255]))
    r2 = cv2.inRange(hsv, np.array([160, 120, 80]), np.array([180, 255, 255]))
    red_mask  = cv2.bitwise_or(r1, r2)

    # Blue
    blue_mask = cv2.inRange(hsv, np.array([100, 120, 80]), np.array([130, 255, 255]))

    detections: list[tuple[int, int, int, int, str]] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for mask, label in [(red_mask, "speed_limit_sign"), (blue_mask, "prohibitory_sign")]:
        mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        gray_r  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        masked  = cv2.bitwise_and(gray_r, gray_r, mask=mask)
        blurred = cv2.GaussianBlur(masked, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=30,
            param1=60,
            param2=25,
            minRadius=15,
            maxRadius=min(w, sign_bottom) // 4,
        )

        if circles is not None:
            for cx, cy, r in np.round(circles[0]).astype(int):
                pad = int(r * 0.15)
                x1  = int(max(0, cx - r - pad))
                y1  = int(max(0, cy - r - pad))
                x2  = int(min(w, cx + r + pad))
                y2  = int(min(sign_bottom, cy + r + pad))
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
    normalized = raw * 0.18 * env_factor          # was 0.022 — recalibrated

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
