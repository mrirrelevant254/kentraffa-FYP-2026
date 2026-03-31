import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")

import base64
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from collections import deque

from ultralytics import YOLO
from utils.zone_counter import ZoneCounter
from control.signal_controller import AdaptiveSignalController, GREEN, YELLOW, RED

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KenTraffa — Adaptive Traffic Control",
    page_icon="🚦",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .signal-green  { background:#1a472a; border:2px solid #2ecc71;
                     border-radius:10px; padding:12px; text-align:center; }
    .signal-red    { background:#4a1010; border:2px solid #e74c3c;
                     border-radius:10px; padding:12px; text-align:center; }
    .signal-yellow { background:#4a3810; border:2px solid #f39c12;
                     border-radius:10px; padding:12px; text-align:center; }
    .metric-box    { background:#1e2130; border-radius:10px;
                     padding:14px; text-align:center; margin:4px; }
    h1 { color: #2ecc71 !important; }
    .stMetric label { color: #aaa !important; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
VEHICLE_CLASS_IDS = {2, 3, 5, 7}
VEHICLE_CLASSES = {
    'car': 'car', 'motorcycle': 'boda-boda',
    'bus': 'matatu', 'truck': 'truck', 'bicycle': 'bicycle',
}
HISTORY_LEN = 60

# ── Session state init ────────────────────────────────────────────────────────
if 'running'          not in st.session_state: st.session_state.running          = False
if 'emerg_triggered'  not in st.session_state: st.session_state.emerg_triggered  = False
if 'count_history'    not in st.session_state: st.session_state.count_history    = {
    d: deque(maxlen=HISTORY_LEN) for d in ['NORTH', 'SOUTH', 'EAST', 'WEST']}


# ── Helper: signal colour card ────────────────────────────────────────────────
def signal_card(direction: str, colour: str, count: int):
    css   = f"signal-{colour.lower()}"
    emoji = "🟢" if colour == GREEN else "🟡" if colour == YELLOW else "🔴"
    st.markdown(f"""
    <div class="{css}">
        <h3 style="margin:0;color:white">{emoji} {direction}</h3>
        <p style="margin:4px 0;color:#ccc;font-size:0.85rem">{colour}</p>
        <p style="margin:0;color:white;font-size:1.4rem;font-weight:bold">{count} vehicles</p>
    </div>""", unsafe_allow_html=True)


# ── UI Layout ─────────────────────────────────────────────────────────────────
st.title("🚦 KenTraffa — Adaptive Traffic Management System")
st.caption("Computer Vision · YOLOv8 · Real-time Adaptive Signal Control · Nairobi, Kenya")

# Sidebar
with st.sidebar:
    st.header("⚙️ Controls")
    source_type = st.radio("Video Source", ["Video File", "Webcam"])

    video_path = ""
    if source_type == "Video File":
        video_path = st.text_input("Video path", value="data/raw/nairobi_test.mp4")
    else:
        video_path = "0"

    confidence = st.slider("Detection Confidence", 0.2, 0.9, 0.4, 0.05)
    show_zones = st.checkbox("Show Zone Overlays", value=True)
    show_boxes = st.checkbox("Show Bounding Boxes", value=True)

    st.divider()
    col1, col2 = st.columns(2)
    start_btn = col1.button("▶ Start", use_container_width=True, type="primary")
    stop_btn  = col2.button("⏹ Stop",  use_container_width=True)

    st.divider()
    st.subheader("🚨 Emergency Pre-emption")
    emerg_dir = st.selectbox("Direction", ["NORTH", "SOUTH", "EAST", "WEST"])
    emerg_btn = st.button("🚨 Trigger Emergency", use_container_width=True)

    st.divider()
    st.markdown("**KenTraffa FYP 2026**")
    st.markdown("Geofry Mwangi Burugu")
    st.markdown("Murang'a University of Technology")

# Handle button state
if start_btn:
    st.session_state.running         = True
    st.session_state.emerg_triggered = False
if stop_btn:
    st.session_state.running = False
if emerg_btn:
    st.session_state.emerg_triggered = False  # reset so next click works

# ── Main content ──────────────────────────────────────────────────────────────
vid_col, sig_col = st.columns([3, 1])

with vid_col:
    st.subheader("📹 Live Detection Feed")
    frame_placeholder = st.empty()

with sig_col:
    st.subheader("🚦 Signal States")
    n_card    = st.empty()
    s_card    = st.empty()
    e_card    = st.empty()
    w_card    = st.empty()
    st.divider()
    timer_box = st.empty()

st.subheader("📊 Live Metrics")
m1, m2, m3, m4, m5 = st.columns(5)
met_north = m1.empty()
met_south = m2.empty()
met_east  = m3.empty()
met_west  = m4.empty()
met_total = m5.empty()

chart_col, log_col = st.columns([2, 1])
with chart_col:
    st.subheader("📈 Vehicle Count History")
    chart_placeholder = st.empty()
with log_col:
    st.subheader("📋 Phase Log")
    log_placeholder = st.empty()


# ── Processing loop ───────────────────────────────────────────────────────────
if st.session_state.running:

    @st.cache_resource
    def load_model():
        return YOLO('models/yolov8n.pt')

    model  = load_model()
    source = int(video_path) if video_path == "0" else video_path
    cap    = cv2.VideoCapture(source)

    if not cap.isOpened():
        st.error(f"❌ Cannot open video source: {video_path}")
        st.stop()

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    zone_counter = ZoneCounter(width, height)
    controller   = AdaptiveSignalController()
    count_hist   = {d: deque(maxlen=HISTORY_LEN)
                    for d in ['NORTH', 'SOUTH', 'EAST', 'WEST']}

    frame_idx  = 0
    start_time = time.time()

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            st.info("✅ Video ended.")
            break

        # ── Detection ─────────────────────────────────────────────────────
        results    = model(frame, conf=confidence, verbose=False)[0]
        detections = []

        for box in results.boxes:
            class_id   = int(box.cls[0])
            class_name = model.names[class_id]
            if class_id not in VEHICLE_CLASS_IDS:
                continue
            conf_val        = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label           = VEHICLE_CLASSES.get(class_name, class_name)
            detections.append({
                'label':      label,
                'confidence': conf_val,
                'bbox':       (x1, y1, x2, y2),
                'center':     ((x1 + x2) // 2, (y1 + y2) // 2),
            })
            if show_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf_val:.2f}",
                            (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # ── Zone counting ──────────────────────────────────────────────────
        counts = zone_counter.count_vehicles(detections)
        if show_zones:
            frame = zone_counter.draw_zones(frame)

        # ── Signal control ─────────────────────────────────────────────────
        if emerg_btn and not st.session_state.emerg_triggered:
            controller.report_emergency(emerg_dir)
            st.session_state.emerg_triggered = True

        signals = controller.update(counts)
        status  = controller.get_status()

        # Update count history
        for d in ['NORTH', 'SOUTH', 'EAST', 'WEST']:
            count_hist[d].append(counts.get(d, 0))

        # ── Signal cards ───────────────────────────────────────────────────
        with n_card: signal_card("NORTH", signals["NORTH"], counts["NORTH"])
        with s_card: signal_card("SOUTH", signals["SOUTH"], counts["SOUTH"])
        with e_card: signal_card("EAST",  signals["EAST"],  counts["EAST"])
        with w_card: signal_card("WEST",  signals["WEST"],  counts["WEST"])

        timer_colour = "#2ecc71" if not controller.in_yellow else "#f39c12"
        timer_box.markdown(f"""
        <div class="metric-box">
            <p style="color:#aaa;margin:0">⏱ Remaining</p>
            <h2 style="color:{timer_colour};margin:0">{status['remaining']}s</h2>
            <p style="color:#aaa;margin:0;font-size:0.8rem">
                Phase: {' & '.join(status['active_directions'])}</p>
        </div>""", unsafe_allow_html=True)

        # ── Metrics ────────────────────────────────────────────────────────
        elapsed  = time.time() - start_time
        fps_live = (frame_idx + 1) / elapsed if elapsed > 0 else 0

        met_north.metric("🔼 NORTH", counts["NORTH"], "vehicles")
        met_south.metric("🔽 SOUTH", counts["SOUTH"], "vehicles")
        met_east.metric( "▶ EAST",  counts["EAST"],  "vehicles")
        met_west.metric( "◀ WEST",  counts["WEST"],  "vehicles")
        met_total.metric("📦 Total", len(detections), f"{fps_live:.1f} FPS")

        # ── Count history chart ────────────────────────────────────────────
        chart_data = pd.DataFrame(
            {d: list(count_hist[d]) for d in ['NORTH', 'SOUTH', 'EAST', 'WEST']})
        chart_placeholder.line_chart(chart_data, height=200)

        # ── Phase log ──────────────────────────────────────────────────────
        if controller.log:
            log_df = pd.DataFrame(controller.log[-10:])
            log_df = log_df[['timestamp', 'directions',
                              'green_duration', 'actual_elapsed']]
            log_df.columns = ['Time', 'Phase', 'Green(s)', 'Actual(s)']
            log_df['Phase'] = log_df['Phase'].apply(lambda x: ' & '.join(x))
            log_placeholder.dataframe(log_df, hide_index=True)

        # ── Video frame via base64 (avoids Streamlit media storage crash) ──
        try:
            _, buffer = cv2.imencode('.jpg', frame,
                                     [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64 = base64.b64encode(buffer).decode('utf-8')
            frame_placeholder.markdown(
                f'<img src="data:image/jpeg;base64,{b64}" '
                f'style="width:100%;border-radius:8px;">',
                unsafe_allow_html=True
            )
        except Exception:
            pass

        frame_idx += 1

    cap.release()
    st.session_state.running = False
    st.success("✅ Processing complete!")

    # Final phase log
    if 'controller' in dir() and controller.log:
        st.subheader("📋 Final Signal Log")
        final_df = pd.DataFrame(controller.log)
        final_df['Phase'] = final_df['directions'].apply(lambda x: ' & '.join(x))
        st.dataframe(
            final_df[['timestamp', 'Phase', 'green_duration', 'actual_elapsed']],
            hide_index=True)

else:
    # Placeholder when not running
    frame_placeholder.markdown("""
    <div style="background:#1e2130;border-radius:12px;padding:60px;
                text-align:center;color:#aaa;">
        <h2>📹 Feed will appear here</h2>
        <p>Configure settings in the sidebar and press ▶ Start</p>
    </div>""", unsafe_allow_html=True)

    empty_df = pd.DataFrame(
        {d: [0] * 10 for d in ['NORTH', 'SOUTH', 'EAST', 'WEST']})
    chart_placeholder.line_chart(empty_df, height=200)