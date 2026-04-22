"""
Road Asset Retroreflectivity Estimator — Streamlit App
Run: streamlit run app.py
"""
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import json
import time
from PIL import Image
import tempfile
import os
import logging

from engine import RetroReflectivityEngine

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="RA Estimator",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background: #0d0f14; }
    .block-container { padding-top: 1.5rem; }
    h1 { font-size: 1.25rem !important; font-weight: 600; }
    .metric-good  { color: #22c55e; }
    .metric-mod   { color: #f59e0b; }
    .metric-poor  { color: #ef4444; }
    .stDataFrame  { font-size: 12px; }
</style>
""", unsafe_allow_html=True)

# ── Engine (cached across reruns) ──────────────────────────────────────────
@st.cache_resource
def load_engine(conf: float) -> RetroReflectivityEngine:
    return RetroReflectivityEngine(model_path="yolov8n.pt", conf_threshold=conf)


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    input_type    = st.radio("Input type", ["Image", "Video"], horizontal=True)
    conf_thresh   = st.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)
    show_heatmap  = st.toggle("Risk heatmap overlay", value=False)
    mock_gps      = st.toggle("Mock GPS (if EXIF missing)", value=True)
    detect_lanes  = st.toggle("Detect lane markings", value=True)

    st.markdown("---")
    st.markdown("**RA Score Guide**")
    st.markdown("🟢 **>70** — Good, no action")
    st.markdown("🟡 **40–70** — Moderate, schedule maint.")
    st.markdown("🔴 **<40** — Poor, immediate repair")
    st.markdown("---")
    st.caption("YOLOv8n · OpenCV · Streamlit")

engine = load_engine(conf_thresh)

# ── Title ──────────────────────────────────────────────────────────────────
st.title("🛣️ Road Asset Retroreflectivity Estimator")
st.caption("Detect traffic signs, road boards and lane markings — estimate RA proxy scores.")

# ═══════════════════════════════════════════════════════════════════════════
# IMAGE mode
# ═══════════════════════════════════════════════════════════════════════════
if input_type == "Image":
    uploaded = st.file_uploader("Upload road image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        try:
            image    = Image.open(tmp_path).convert("RGB")
            img_bgr  = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except Exception as e:
            st.error(f"Could not read image: {e}")
            os.unlink(tmp_path)
            st.stop()

        with st.spinner("Running analysis…"):
            detections, metadata, annotated = engine.process_image(
                img_bgr, tmp_path, mock_gps=mock_gps, detect_lanes=detect_lanes
            )

        os.unlink(tmp_path)

        # ── Metric row ──────────────────────────────────────────────────
        good = sum(1 for d in detections if d["ra_score"] > 70)
        mod  = sum(1 for d in detections if 40 <= d["ra_score"] <= 70)
        poor = sum(1 for d in detections if d["ra_score"] < 40)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total assets",   len(detections))
        c2.metric("Good ✅",         good)
        c3.metric("Moderate ⚠️",     mod)
        c4.metric("Poor ❌",          poor, delta=f"-{poor} need action" if poor else None,
                  delta_color="inverse")

        # ── Main display ────────────────────────────────────────────────
        col_img, col_info = st.columns([2, 1])

        with col_img:
            # Optional heatmap
            display = annotated.copy()
            if show_heatmap:
                overlay = display.copy()
                for det in detections:
                    if det["ra_score"] < 40:
                        x1, y1, x2, y2 = det["bbox"]
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
                display = cv2.addWeighted(overlay, 0.35, display, 0.65, 0)

            st.image(
                cv2.cvtColor(display, cv2.COLOR_BGR2RGB),
                caption="Green=Good · Yellow=Moderate · Red=Poor",
                use_container_width=True,
            )

        with col_info:
            st.subheader("Environment")
            st.json(metadata)

            if detections:
                st.subheader("Detections")
                df = pd.DataFrame([{
                    "class":     d["class"],
                    "RA score":  d["ra_score"],
                    "condition": d["condition"],
                    "conf":      d.get("confidence", "—"),
                    "action":    d["recommendation"],
                } for d in detections])
                st.dataframe(df, hide_index=True, use_container_width=True)

                # Downloads
                col_dl1, col_dl2 = st.columns(2)
                json_out = json.dumps({"detections": detections, "metadata": metadata}, indent=2)
                col_dl1.download_button("⬇ JSON", json_out, "ra_results.json", "application/json")

                csv_out = df.to_csv(index=False)
                col_dl2.download_button("⬇ CSV", csv_out, "ra_results.csv", "text/csv")
            else:
                st.info("No road assets detected in this image.")

# ═══════════════════════════════════════════════════════════════════════════
# VIDEO mode
# ═══════════════════════════════════════════════════════════════════════════
else:
    uploaded_vid = st.file_uploader("Upload road video", type=["mp4", "mov", "avi", "mkv"])

    if uploaded_vid is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_vid.read())
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        if not cap.isOpened():
            st.error("Could not open video file.")
            os.unlink(tfile.name)
            st.stop()

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps    = cap.get(cv2.CAP_PROP_FPS) or 25

        # Compute env_factor from first frame only
        ret, first_frame = cap.read()
        if ret:
            _, _, env_factor = engine.process_image(first_frame)[1].values()  # type: ignore
            env_factor = env_factor if isinstance(env_factor, float) else 1.0
        else:
            env_factor = 1.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        st.info(f"Video: {total_frames} frames @ {video_fps:.0f} fps | env_factor={env_factor:.2f}")

        col_feed, col_stat = st.columns([3, 1])
        frame_ph   = col_feed.empty()
        status_ph  = col_stat.empty()
        metrics_ph = col_stat.empty()
        progress   = st.progress(0.0, text="Processing…")

        frame_count  = 0
        start_time   = time.time()
        all_dets: list[dict] = []
        frame_skip   = max(1, int(video_fps / 10))  # process ~10 fps max

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            if frame_count % frame_skip == 0:
                dets = engine.process_video_frame(frame, env_factor, detect_lanes=detect_lanes)
                all_dets.extend(dets)
            else:
                dets = []

            # Annotate current frame
            ann = frame.copy()
            for det in dets:
                x1, y1, x2, y2 = det["bbox"]
                ra    = det["ra_score"]
                color = (0,200,80) if ra>70 else (0,200,220) if ra>=40 else (30,30,240)
                cv2.rectangle(ann, (x1,y1),(x2,y2), color, 2)
                cv2.putText(ann, f"{det['class'][0].upper()} {ra:.0f}",
                            (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

            if show_heatmap:
                ov = ann.copy()
                for det in dets:
                    if det["ra_score"] < 40:
                        x1,y1,x2,y2 = det["bbox"]
                        cv2.rectangle(ov,(x1,y1),(x2,y2),(0,0,255),-1)
                ann = cv2.addWeighted(ov, 0.35, ann, 0.65, 0)

            frame_ph.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), channels="RGB",
                           use_container_width=True)

            elapsed = time.time() - start_time
            fps_val = frame_count / elapsed
            progress.progress(
                min(frame_count / max(total_frames,1), 1.0),
                text=f"Frame {frame_count}/{total_frames} | {fps_val:.1f} fps"
            )
            status_ph.metric("Processing FPS", f"{fps_val:.1f}")
            metrics_ph.metric("Detections so far", len(all_dets))

        cap.release()
        os.unlink(tfile.name)
        progress.progress(1.0, text="Complete!")
        st.success(f"✅ Processed {frame_count} frames — {len(all_dets)} total detections.")

        if all_dets:
            df = pd.DataFrame(all_dets)
            st.subheader("Aggregate results")
            st.dataframe(df[["class","ra_score","condition","recommendation"]]
                         .sort_values("ra_score"),
                         hide_index=True, use_container_width=True)
            json_out = json.dumps({"detections": all_dets}, indent=2)
            st.download_button("⬇ Download JSON", json_out, "video_ra_results.json", "application/json")
