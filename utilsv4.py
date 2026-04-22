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
    """
    Extract GPS coordinates and capture timestamp from EXIF.

    Returns
    -------
    (lat, lon, timestamp)  where any field is None if unavailable.
    """
    try:
        img = Image.open(image_path)
        exif_raw = img._getexif()
    except Exception as exc:
        logger.debug(f"Could not open image for EXIF: {exc}")
        return None, None, None

    if not exif_raw:
        return None, None, None

    exif = {TAGS.get(k, k): v for k, v in exif_raw.items()}

    # GPS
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

    # Timestamp
    timestamp = exif.get("DateTimeOriginal") or exif.get("DateTime")

    return lat, lon, timestamp


# --------------------------------------------------------------------------
# Environmental condition inference
# --------------------------------------------------------------------------

def infer_environmental_conditions(image: np.ndarray) -> tuple[str, str, float]:
    """
    Heuristically estimate time-of-day, weather, and an env_factor ∈ (0,1].

    env_factor adjusts the RA proxy score to account for reduced visibility.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L   = lab[:, :, 0].astype(np.float32)
    mean_L    = float(np.mean(L))
    contrast  = float(np.std(L))

    hsv            = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mean_saturation = float(np.mean(hsv[:, :, 1]))

    # --- Time of day ---
    if mean_L > 100:
        time_of_day = "day"
        env_factor  = 1.0
    elif mean_L > 60:
        time_of_day = "day"
        env_factor  = 0.95
    elif mean_L > 40:
        time_of_day = "dusk/dawn"
        env_factor  = 0.88
    else:
        time_of_day = "night"
        env_factor  = 0.70

    # --- Weather ---
    if contrast < 25 and mean_saturation < 40:
        weather     = "heavy fog/rain"
        env_factor *= 0.60
    elif contrast < 35 and mean_saturation < 55:
        weather     = "fog/rain"
        env_factor *= 0.75
    elif contrast < 45 and mean_saturation < 70:
        weather     = "overcast"
        env_factor *= 0.90
    else:
        weather = "clear"

    return time_of_day, weather, float(np.clip(env_factor, 0.1, 1.0))


# --------------------------------------------------------------------------
# Lane marking detection
# --------------------------------------------------------------------------

def detect_lane_markings(
    image: np.ndarray,
    min_angle: float = 15.0,
    max_angle: float = 165.0,
    min_length: int  = 80,
    max_gap: int     = 50,
) -> list[tuple[int, int, int, int]]:
    """
    Detect lane line segments via Canny edge detection + HoughLinesP.

    Returns a list of (x1, y1, x2, y2) tuples.
    """
    gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 130)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=40,
        minLineLength=min_length,
        maxLineGap=max_gap,
    )

    if lines is None:
        return []

    lane_rois: list[tuple[int, int, int, int]] = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 3 and abs(dy) < 3:
            continue
        angle = abs(np.degrees(np.arctan2(dy, dx)))
        if min_angle < angle < max_angle:
            lane_rois.append((x1, y1, x2, y2))

    return lane_rois


# --------------------------------------------------------------------------
# RA proxy computation
# --------------------------------------------------------------------------

def compute_ra_proxy(
    roi: np.ndarray,
    bbox_height_px: int,
    env_factor: float = 1.0,
) -> float:
    """
    Estimate a retroreflectivity proxy score in [0, 100].

    The formula combines:
      B — luminance (brightness)
      C — contrast (coefficient of variation)
      S — highlight ratio (max / mean)
      E — edge sharpness (mean Sobel magnitude)
      d — estimated distance from camera (heuristic via bbox height)

    This is NOT a calibrated retroreflectometer reading.
    It is a relative ranking metric suitable for change-detection and
    prioritising maintenance.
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

    B = mu / 255.0 * 100.0                         # normalised brightness
    C = sigma / mu * 30.0                           # contrast ratio
    S = float(np.max(L)) / mu                       # highlight peak

    sx = cv2.Sobel(L, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(L, cv2.CV_64F, 0, 1, ksize=3)
    E  = float(np.mean(np.hypot(sx, sy))) / 50.0   # edge sharpness

    # Distance heuristic: real sign height ≈ 0.6 m; farther → smaller bbox
    d = 300.0 / (bbox_height_px + 1e-6)

    raw        = (B * C * S * E) / (d ** 2 + 1e-6)
    normalized = raw * 0.022 * env_factor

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
