import cv2
import numpy as np
from ultralytics import YOLO
from utils import (
    detect_lane_markings,
    detect_circular_signs,
    compute_ra_proxy,
    infer_environmental_conditions,
    condition_from_ra,
    recommendation_from_ra,
    get_exif_data,
)
import os
import logging

logger = logging.getLogger(__name__)

# ── COCO class IDs that are genuine road signs ─────────────────────────────
# 11 = stop sign   |   9 = traffic light
# Everything else (cars, trucks, persons…) is intentionally ignored.
SIGN_CLASS_IDS = {11, 9}

COCO_SIGN_LABELS = {
    11: "stop_sign",
    9:  "traffic_light",
}

# RA thresholds (mcd/lx/m²)
RA_GOOD     = 70
RA_MODERATE = 40

COLOR_GOOD     = (0, 200, 80)    # green
COLOR_MODERATE = (0, 200, 220)   # yellow-cyan
COLOR_POOR     = (30, 30, 240)   # red (BGR)


def _to_int(v) -> int:
    """Safely convert any numpy scalar to a plain Python int."""
    return int(v)


def _color_for_ra(ra: float) -> tuple:
    if ra > RA_GOOD:
        return COLOR_GOOD
    elif ra >= RA_MODERATE:
        return COLOR_MODERATE
    return COLOR_POOR


def _iou(a: list, b: list) -> float:
    """Intersection-over-Union for two [x1,y1,x2,y2] boxes."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    union  = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class RetroReflectivityEngine:
    """
    Detects road signs and lane markings; estimates RA proxy scores.

    Sign detection pipeline (two stages, merged with NMS):
      Stage 1 — YOLOv8n COCO: catches stop signs (class 11) and traffic
                lights (class 9) with high confidence.
      Stage 2 — Colour + Hough circles (detect_circular_signs): catches
                speed-limit and prohibitory signs that COCO-trained YOLO
                misses, using red/blue colour masks.

    Lane detection:
      White/yellow colour-masked Canny + HoughLinesP restricted to the
      bottom 40 % of the frame; vehicle bodies and poles are suppressed
      before line fitting.
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.4):
        self.conf_threshold = conf_threshold
        if not os.path.exists(model_path):
            logger.warning(
                f"Model not found at {model_path!r}; ultralytics will download it."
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
        detections : list[dict]  — all values are plain Python types (JSON-safe)
        metadata   : dict
        annotated  : np.ndarray  (BGR)
        """
        h, w = image_bgr.shape[:2]
        detections: list[dict] = []

        time_of_day, weather, env_factor = infer_environmental_conditions(image_bgr)

        # GPS / timestamp
        lat, lon, timestamp = None, None, None
        if image_path:
            try:
                lat, lon, timestamp = get_exif_data(image_path)
            except Exception as exc:
                logger.debug(f"EXIF extraction failed: {exc}")
        if mock_gps and lat is None:
            lat, lon = 17.3850, 78.4867

        # ── Stage 1: YOLO road-sign detection ─────────────────────────
        sign_boxes: list[dict] = []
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
                    continue          # skip ALL non-sign classes

                x1 = _to_int(max(0, box.xyxy[0][0]))
                y1 = _to_int(max(0, box.xyxy[0][1]))
                x2 = _to_int(min(w, box.xyxy[0][2]))
                y2 = _to_int(min(h, box.xyxy[0][3]))
                if x2 <= x1 or y2 <= y1:
                    continue

                roi    = image_bgr[y1:y2, x1:x2]
                bbox_h = y2 - y1
                ra     = compute_ra_proxy(roi, bbox_h, env_factor)
                label  = COCO_SIGN_LABELS.get(cls_id, "traffic_sign")

                sign_boxes.append({
                    "class":          label,
                    "bbox":           [x1, y1, x2, y2],
                    "confidence":     round(float(conf), 3),
                    "ra_score":       round(float(ra), 1),
                    "condition":      condition_from_ra(ra),
                    "recommendation": recommendation_from_ra(ra, label),
                    "_source":        "yolo",
                })

        # ── Stage 2: Colour + Hough circle signs ──────────────────────
        circle_boxes: list[dict] = []
        for x1, y1, x2, y2, label in detect_circular_signs(image_bgr):
            roi    = image_bgr[y1:y2, x1:x2]
            bbox_h = y2 - y1
            ra     = compute_ra_proxy(roi, bbox_h, env_factor)
            circle_boxes.append({
                "class":          label,
                "bbox":           [x1, y1, x2, y2],
                "confidence":     None,
                "ra_score":       round(float(ra), 1),
                "condition":      condition_from_ra(ra),
                "recommendation": recommendation_from_ra(ra, label),
                "_source":        "hough",
            })

        # ── Merge: add circle detections that don't overlap YOLO boxes ─
        all_sign_boxes = list(sign_boxes)
        for cb in circle_boxes:
            if not any(_iou(cb["bbox"], sb["bbox"]) > 0.35 for sb in all_sign_boxes):
                all_sign_boxes.append(cb)

        # Strip internal key and add to detections
        for sb in all_sign_boxes:
            sb.pop("_source", None)
            detections.append(sb)

        # ── Lane markings ──────────────────────────────────────────────
        if detect_lanes:
            for x1r, y1r, x2r, y2r in detect_lane_markings(image_bgr):
                x1c = _to_int(max(0, min(x1r, x2r)))
                x2c = _to_int(min(w, max(x1r, x2r)))
                y1c = _to_int(max(0, min(y1r, y2r)))
                y2c = _to_int(min(h, max(y1r, y2r)))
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

        # ── Metadata ───────────────────────────────────────────────────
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

        # YOLO signs
        try:
            results = self.model(frame_bgr, verbose=False)[0]
        except Exception:
            results = None

        sign_boxes: list[dict] = []
        if results is not None and results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                if conf < self.conf_threshold:
                    continue
                if cls_id not in SIGN_CLASS_IDS:
                    continue

                x1 = _to_int(max(0, box.xyxy[0][0]))
                y1 = _to_int(max(0, box.xyxy[0][1]))
                x2 = _to_int(min(w, box.xyxy[0][2]))
                y2 = _to_int(min(h, box.xyxy[0][3]))
                if x2 <= x1 or y2 <= y1:
                    continue

                roi    = frame_bgr[y1:y2, x1:x2]
                bbox_h = y2 - y1
                ra     = compute_ra_proxy(roi, bbox_h, env_factor)
                label  = COCO_SIGN_LABELS.get(cls_id, "traffic_sign")
                sign_boxes.append({
                    "class":          label,
                    "bbox":           [x1, y1, x2, y2],
                    "confidence":     round(float(conf), 3),
                    "ra_score":       round(float(ra), 1),
                    "condition":      condition_from_ra(ra),
                    "recommendation": recommendation_from_ra(ra, label),
                    "_source":        "yolo",
                })

        # Hough-circle signs
        all_sign_boxes = list(sign_boxes)
        for x1, y1, x2, y2, label in detect_circular_signs(frame_bgr):
            cb = {"class": label, "bbox": [x1, y1, x2, y2]}
            if not any(_iou(cb["bbox"], sb["bbox"]) > 0.35 for sb in all_sign_boxes):
                roi    = frame_bgr[y1:y2, x1:x2]
                bbox_h = y2 - y1
                ra     = compute_ra_proxy(roi, bbox_h, env_factor)
                all_sign_boxes.append({
                    "class":          label,
                    "bbox":           [x1, y1, x2, y2],
                    "confidence":     None,
                    "ra_score":       round(float(ra), 1),
                    "condition":      condition_from_ra(ra),
                    "recommendation": recommendation_from_ra(ra, label),
                    "_source":        "hough",
                })

        for sb in all_sign_boxes:
            sb.pop("_source", None)
            detections.append(sb)

        # Lane markings
        if detect_lanes:
            for x1r, y1r, x2r, y2r in detect_lane_markings(frame_bgr):
                x1c = _to_int(max(0, min(x1r, x2r)))
                x2c = _to_int(min(w, max(x1r, x2r)))
                y1c = _to_int(max(0, min(y1r, y2r)))
                y2c = _to_int(min(h, max(y1r, y2r)))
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
    # Annotation
    # ------------------------------------------------------------------

    def _annotate(self, img: np.ndarray, detections: list[dict]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            ra    = det["ra_score"]
            color = _color_for_ra(ra)

            # Thicker box for signs, thinner for lane markings
            thickness = 1 if det["class"] == "lane_marking" else 2
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

            # Only draw text labels for signs (lane marking labels clutter the image)
            if det["class"] != "lane_marking":
                label = f"{det['class']}  RA:{ra:.0f}"
                if det.get("confidence") is not None:
                    label += f"  ({det['confidence']:.0%})"

                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ly = max(y1 - 4, lh + 6)
                cv2.rectangle(img, (x1, ly - lh - 5), (x1 + lw + 8, ly + 3), (0, 0, 0), -1)
                cv2.putText(img, label, (x1 + 4, ly - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        return img
