import cv2
import numpy as np
from ultralytics import YOLO
from utils import (
    detect_lane_markings, compute_ra_proxy, infer_environmental_conditions,
    condition_from_ra, recommendation_from_ra, get_exif_data
)
import os
import logging

logger = logging.getLogger(__name__)

# COCO class IDs — only genuine road sign classes
# 11 = stop sign,  9 = traffic light
SIGN_CLASS_IDS = {11, 9}

# RA thresholds (mcd/lx/m²) — loosely based on MUTCD minimums
RA_GOOD     = 70
RA_MODERATE = 40

COLOR_GOOD     = (0, 200, 80)    # green
COLOR_MODERATE = (0, 200, 220)   # yellow-cyan
COLOR_POOR     = (30, 30, 240)   # red


def _to_py_int(v) -> int:
    """Convert any numpy integer type to a plain Python int."""
    return int(v)


def _color_for_ra(ra: float):
    if ra > RA_GOOD:
        return COLOR_GOOD
    elif ra >= RA_MODERATE:
        return COLOR_MODERATE
    return COLOR_POOR


class RetroReflectivityEngine:
    """
    Processes road images/video to estimate retroreflectivity (RA) of:
      - Traffic signs (YOLO class 11 = stop sign, 9 = traffic light)
      - Lane markings (Canny + HoughLinesP, bottom-half ROI only)

    RA proxy is computed from luminance statistics and bbox size; it is
    a relative indicator, not a calibrated photometric measurement.
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.4):
        self.conf_threshold = conf_threshold
        if not os.path.exists(model_path):
            logger.warning(
                f"Model not found at {model_path!r}; ultralytics will attempt to download it."
            )
        self.model = YOLO(model_path)
        logger.info(f"YOLOv8 model loaded from {model_path!r}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_image(
        self,
        image_bgr: np.ndarray,
        image_path: str | None = None,
        mock_gps: bool = False,
        detect_lanes: bool = True,
    ) -> tuple[list[dict], dict, np.ndarray]:
        """
        Process a single BGR image.

        Returns
        -------
        detections : list[dict]
            Each item: class, bbox, ra_score, condition, recommendation, confidence.
            All numeric values are plain Python ints/floats (JSON-safe).
        metadata : dict
        annotated : np.ndarray  (BGR)
        """
        h, w = image_bgr.shape[:2]
        detections: list[dict] = []

        time_of_day, weather, env_factor = infer_environmental_conditions(image_bgr)

        lat, lon, timestamp = None, None, None
        if image_path:
            try:
                lat, lon, timestamp = get_exif_data(image_path)
            except Exception as exc:
                logger.debug(f"EXIF extraction failed: {exc}")
        if mock_gps and lat is None:
            lat, lon = 17.3850, 78.4867  # Hyderabad default

        # ---- 1. YOLO Detection ----------------------------------------
        try:
            yolo_results = self.model(image_bgr, verbose=False)[0]
        except Exception as exc:
            logger.error(f"YOLO inference failed: {exc}")
            yolo_results = None

        if yolo_results is not None and yolo_results.boxes is not None:
            for box in yolo_results.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                if conf < self.conf_threshold:
                    continue
                if cls_id not in SIGN_CLASS_IDS:
                    continue

                # Explicit Python int conversion — prevents numpy intc JSON error
                x1 = _to_py_int(max(0, box.xyxy[0][0]))
                y1 = _to_py_int(max(0, box.xyxy[0][1]))
                x2 = _to_py_int(min(w, box.xyxy[0][2]))
                y2 = _to_py_int(min(h, box.xyxy[0][3]))
                if x2 <= x1 or y2 <= y1:
                    continue

                roi    = image_bgr[y1:y2, x1:x2]
                bbox_h = y2 - y1
                ra     = compute_ra_proxy(roi, bbox_h, env_factor)

                detections.append({
                    "class":          "traffic_sign",
                    "bbox":           [x1, y1, x2, y2],   # plain Python ints
                    "confidence":     round(float(conf), 3),
                    "ra_score":       round(float(ra), 1),
                    "condition":      condition_from_ra(ra),
                    "recommendation": recommendation_from_ra(ra, "traffic_sign"),
                })

        # ---- 2. Lane Markings -----------------------------------------
        if detect_lanes:
            lane_segments = detect_lane_markings(image_bgr)
            for x1r, y1r, x2r, y2r in lane_segments:
                x1c = _to_py_int(max(0, min(x1r, x2r)))
                x2c = _to_py_int(min(w, max(x1r, x2r)))
                y1c = _to_py_int(max(0, min(y1r, y2r)))
                y2c = _to_py_int(min(h, max(y1r, y2r)))
                if x2c <= x1c or y2c <= y1c:
                    continue

                roi    = image_bgr[y1c:y2c, x1c:x2c]
                bbox_h = y2c - y1c
                if roi.size == 0 or bbox_h == 0:
                    continue

                ra = compute_ra_proxy(roi, bbox_h, env_factor)
                detections.append({
                    "class":          "lane_marking",
                    "bbox":           [x1c, y1c, x2c, y2c],
                    "confidence":     None,
                    "ra_score":       round(float(ra), 1),
                    "condition":      condition_from_ra(ra),
                    "recommendation": recommendation_from_ra(ra, "lane_marking"),
                })

        # ---- Metadata -------------------------------------------------
        metadata = {
            "time_of_day": time_of_day,
            "weather":     weather,
            "env_factor":  round(float(env_factor), 3),
            "location":    f"{lat:.4f}, {lon:.4f}" if (lat and lon) else "unknown",
            "timestamp":   timestamp or "unknown",
            "source":      os.path.basename(image_path) if image_path else "in-memory",
        }

        annotated = self._annotate(image_bgr.copy(), detections)
        return detections, metadata, annotated

    def process_video_frame(
        self,
        frame_bgr: np.ndarray,
        env_factor: float | None = None,
        detect_lanes: bool = True,
    ) -> list[dict]:
        """Lightweight per-frame processing (no EXIF, no copy)."""
        if env_factor is None:
            _, _, env_factor = infer_environmental_conditions(frame_bgr)

        h, w = frame_bgr.shape[:2]
        detections: list[dict] = []

        try:
            results = self.model(frame_bgr, verbose=False)[0]
        except Exception:
            return detections

        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                if conf < self.conf_threshold:
                    continue
                if cls_id not in SIGN_CLASS_IDS:
                    continue

                x1 = _to_py_int(max(0, box.xyxy[0][0]))
                y1 = _to_py_int(max(0, box.xyxy[0][1]))
                x2 = _to_py_int(min(w, box.xyxy[0][2]))
                y2 = _to_py_int(min(h, box.xyxy[0][3]))
                if x2 <= x1 or y2 <= y1:
                    continue

                roi    = frame_bgr[y1:y2, x1:x2]
                bbox_h = y2 - y1
                ra     = compute_ra_proxy(roi, bbox_h, env_factor)

                detections.append({
                    "class":          "traffic_sign",
                    "bbox":           [x1, y1, x2, y2],
                    "confidence":     round(float(conf), 3),
                    "ra_score":       round(float(ra), 1),
                    "condition":      condition_from_ra(ra),
                    "recommendation": recommendation_from_ra(ra, "traffic_sign"),
                })

        if detect_lanes:
            for x1r, y1r, x2r, y2r in detect_lane_markings(frame_bgr):
                x1c = _to_py_int(max(0, min(x1r, x2r)))
                x2c = _to_py_int(min(w, max(x1r, x2r)))
                y1c = _to_py_int(max(0, min(y1r, y2r)))
                y2c = _to_py_int(min(h, max(y1r, y2r)))
                roi    = frame_bgr[y1c:y2c, x1c:x2c]
                bbox_h = y2c - y1c
                if roi.size == 0 or bbox_h == 0:
                    continue
                ra = compute_ra_proxy(roi, bbox_h, env_factor)
                detections.append({
                    "class":          "lane_marking",
                    "bbox":           [x1c, y1c, x2c, y2c],
                    "confidence":     None,
                    "ra_score":       round(float(ra), 1),
                    "condition":      condition_from_ra(ra),
                    "recommendation": recommendation_from_ra(ra, "lane_marking"),
                })

        return detections

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _annotate(self, img: np.ndarray, detections: list[dict]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            ra    = det["ra_score"]
            color = _color_for_ra(ra)

            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            label = f"{det['class']} RA:{ra:.1f}"
            if det["confidence"] is not None:
                label += f" ({det['confidence']:.0%})"

            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ly = max(y1 - 4, lh + 4)
            cv2.rectangle(img, (x1, ly - lh - 4), (x1 + lw + 6, ly + 2), (0, 0, 0), -1)
            cv2.putText(img, label, (x1 + 3, ly - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        return img
