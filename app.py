# app.py
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import os
import datetime
import tempfile
from io import BytesIO

# Detection & tracker
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Optional OCR
OCR_AVAILABLE = True
try:
    import easyocr
except Exception:
    OCR_AVAILABLE = False

# PDF generation
try:
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, Image as RLImage
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.pagesizes import A4
except Exception:
    # We'll still allow CSV-only if reportlab missing
    pass

# ---------- CONFIG ----------
CONFIRM_FRAMES = 3
DEEP_SORT_MAX_AGE = 30
SNAPSHOT_DIR = "violations"
LOG_CSV = "violations_log.csv"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
if not os.path.exists(LOG_CSV):
    pd.DataFrame(columns=["Date","Time","Vehicle","Image","Plate","Violation"]).to_csv(LOG_CSV, index=False)

VEHICLE_CLASSES = {"car","bus","truck","motorcycle","motorbike"}

# Load models
model = YOLO("yolov8n.pt")  # change if you want a different model
# DeepSORT instance will be created on run

# ---------- Helper functions ----------
def point_side(x1,y1,x2,y2, px,py):
    """Signed cross product: >0 -> one side, <0 -> other side, 0 -> on line"""
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)

def save_snapshot_crop(frame, bbox, track_id, out_dir=SNAPSHOT_DIR):
    """Save cropped bbox image and return path"""
    x1,y1,x2,y2 = bbox
    os.makedirs(out_dir, exist_ok=True)
    # clamp
    h, w = frame.shape[:2]
    x1c = max(0, min(w-1, x1))
    x2c = max(0, min(w-1, x2))
    y1c = max(0, min(h-1, y1))
    y2c = max(0, min(h-1, y2))
    crop = frame[y1c:y2c, x1c:x2c].copy()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = os.path.join(out_dir, f"violation_{track_id}_{timestamp}.jpg")
    if crop.size == 0:
        # fallback to full frame
        cv2.imwrite(fname, frame)
    else:
        cv2.imwrite(fname, crop)
    return fname

def append_csv(row_dict):
    df = pd.read_csv(LOG_CSV)
    row_df = pd.DataFrame([row_dict])
    df = pd.concat([df, row_df], ignore_index=True)
    df.to_csv(LOG_CSV, index=False)


def generate_pdf_for_day(df_day, selected_date, include_images=False):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph(f"Violation Report - {selected_date}", styles['Title']))
    story.append(Spacer(1,8))
    story.append(Paragraph(f"Total Violations: {len(df_day)}", styles['Normal']))
    story.append(Spacer(1,8))
    table_data = [df_day.columns.tolist()] + df_day.values.tolist()
    story.append(Table(table_data))
    story.append(Spacer(1,12))
    if include_images:
        for img in df_day["Image"].head(6):
            if isinstance(img, str) and os.path.exists(img):
                try:
                    story.append(RLImage(img, width=200, height=150))
                    story.append(Spacer(1,8))
                except Exception:
                    pass
    doc.build(story)
    return buffer.getvalue()

# ---------- Streamlit UI ----------
st.set_page_config(layout="wide")
st.title("🚦 Wrong-Way Detection Dashboard (YOLOv8 + DeepSORT)")

# Sidebar inputs
st.sidebar.header("Input & Options")
video_file = st.sidebar.file_uploader("Upload a video", type=["mp4","avi","mov"], key="uploader_video")
detection_cb = st.sidebar.checkbox("Enable detection", value=True, key="cb_det")
wrongway_cb = st.sidebar.checkbox("Enable wrong-way detection", value=True, key="cb_wrong")
ocr_cb = st.sidebar.checkbox("Enable OCR (EasyOCR)", value=False, key="cb_ocr")
save_snap_cb = st.sidebar.checkbox("Save violation snapshots", True, key="cb_save")
log_csv_cb = st.sidebar.checkbox("Log violations to CSV", True, key="cb_log")

st.sidebar.markdown("---")
st.sidebar.subheader("Define two angled lines (Green = Entry, Red = Exit)")
# Green line sliders
g_x1 = st.sidebar.slider("Green x1", 0, 1920, 100, key="g_x1")
g_y1 = st.sidebar.slider("Green y1", 0, 1080, 300, key="g_y1")
g_x2 = st.sidebar.slider("Green x2", 0, 1920, 600, key="g_x2")
g_y2 = st.sidebar.slider("Green y2", 0, 1080, 200, key="g_y2")
st.sidebar.markdown("Green line is the 'entry' line (normal flow).")

# Red line sliders
r_x1 = st.sidebar.slider("Red x1", 0, 1920, 200, key="r_x1")
r_y1 = st.sidebar.slider("Red y1", 0, 1080, 600, key="r_y1")
r_x2 = st.sidebar.slider("Red x2", 0, 1920, 800, key="r_x2")
r_y2 = st.sidebar.slider("Red y2", 0, 1080, 400, key="r_y2")
st.sidebar.markdown("Red line is the 'exit' line. Wrong-way = Red → Green crossing.")

st.sidebar.markdown("---")
start_btn = st.sidebar.button("▶️ Run Detection", key="start_btn")
stop_btn  = st.sidebar.button("⏹ Stop", key="stop_btn")

# Live metrics placeholders
st.sidebar.subheader("Live Metrics")
total_metric_ph = st.sidebar.empty()
viol_metric_ph = st.sidebar.empty()

# Live gallery placeholder
st.sidebar.subheader("Violations (latest)")
gallery_ph = st.sidebar.empty()

# Main layout: video | reports
video_col, report_col = st.columns([2,1])
video_display = video_col.empty()

report_col.header("Reports & Exports")
report_date = report_col.date_input("Select date for report", datetime.date.today(), key="report_date")
show_report = report_col.button("📑 Show Report", key="show_report_btn")
report_expander_ph = report_col.empty()

# ---------- Run detection ----------
if start_btn:
    if video_file is None:
        st.warning("Please upload a video first.")
    elif not detection_cb:
        st.warning("Enable detection checkbox first.")
    else:
        # Save uploaded to temp file
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(video_file.read())
        tmp.close()
        vid_path = tmp.name

        # init tracker
        tracker = DeepSort(max_age=DEEP_SORT_MAX_AGE)

        # optional OCR reader
        ocr_reader = None
        if ocr_cb and OCR_AVAILABLE:
            ocr_reader = easyocr.Reader(['en'], gpu=False)

        cap = cv2.VideoCapture(vid_path)
        if not cap.isOpened():
            st.error("Failed to open video.")
        else:
            # state variables
            meta = {}  # tid -> dict {counted, violated, last_green_side, last_red_side, temp counters}
            violation_images = []  # newest first
            total_count = 0
            violation_count = 0

            # Draw grid scale once or per frame: we'll draw per frame
            while cap.isOpened():
                # allow stop (Streamlit buttons rerun; check session_state)
                if st.session_state.get("stop_btn", False):
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                h, w = frame.shape[:2]

                # draw coordinate grid for slider guidance
                step_x = max(100, w // 8)
                step_y = max(100, h // 6)
                color_grid = (200,200,200)
                for x in range(0, w, step_x):
                    cv2.line(frame, (x,0), (x,h), color_grid, 1)
                    cv2.putText(frame, str(x), (x+3,18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_grid, 1)
                for y in range(0, h, step_y):
                    cv2.line(frame, (0,y), (w,y), color_grid, 1)
                    cv2.putText(frame, str(y), (3,y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_grid, 1)

                # draw angled lines
                green_p1 = (int(g_x1), int(g_y1)); green_p2 = (int(g_x2), int(g_y2))
                red_p1   = (int(r_x1), int(r_y1));   red_p2   = (int(r_x2), int(r_y2))
                cv2.line(frame, green_p1, green_p2, (0,255,0), 3)
                cv2.line(frame, red_p1, red_p2, (0,0,255), 3)

                # YOLO detection
                results = model(frame, verbose=False)
                dets = []
                for r in results:
                    for box in r.boxes:
                        try:
                            cls_id = int(box.cls[0])
                            label = model.names[cls_id]
                        except Exception:
                            continue
                        if label not in VEHICLE_CLASSES:
                            continue
                        xyxy = box.xyxy[0]
                        x1 = int(xyxy[0]); y1 = int(xyxy[1]); x2 = int(xyxy[2]); y2 = int(xyxy[3])
                        wbox = max(1, x2-x1); hbox = max(1, y2-y1)
                        conf = float(box.conf[0]) if hasattr(box, "conf") else 0.5
                        dets.append(([x1,y1,wbox,hbox], conf, label))

                # update DeepSORT
                tracks = tracker.update_tracks(dets, frame=frame)

                # process tracks
                for tr in tracks:
                    if not tr.is_confirmed():
                        continue
                    tid = tr.track_id
                    left, top, right, bottom = map(int, tr.to_ltrb())
                    cx = int((left + right) / 2); cy = int((top + bottom) / 2)
                    label = tr.get_det_class() if hasattr(tr, "get_det_class") else "vehicle"

                    # draw bbox & id
                    cv2.rectangle(frame, (left, top), (right, bottom), (255,0,0), 2)
                    cv2.putText(frame, f"{label} ID:{tid}", (left, top-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
                    cv2.circle(frame, (cx,cy), 4, (255,0,0), -1)

                    # init meta
                    if tid not in meta:
                        meta[tid] = {
                            "counted": False,
                            "violated": False,
                            "last_green_side": None,
                            "temp_green_side": None,
                            "temp_green_cnt": 0,
                            "last_red_side": None,
                            "temp_red_side": None,
                            "temp_red_cnt": 0
                        }

                    # count once per track when first seen
                    if not meta[tid]["counted"]:
                        total_count += 1
                        meta[tid]["counted"] = True

                    # compute signed side values
                    sg = point_side(g_x1, g_y1, g_x2, g_y2, cx, cy)
                    sr = point_side(r_x1, r_y1, r_x2, r_y2, cx, cy)

                    # ignore if too close to either line (buffer zone)
                    BUFFER = 5
                    if abs(sg) < BUFFER or abs(sr) < BUFFER:
                        # do not update temp counters; just draw and continue
                        continue

                    # convert to simple labels for confirmation logic
                    def lab(val):
                        return "left" if val > 0 else "right"

                    cur_green_lab = lab(sg)
                    cur_red_lab = lab(sr)

                    # green confirmation
                    if meta[tid]["temp_green_side"] != cur_green_lab:
                        meta[tid]["temp_green_side"] = cur_green_lab
                        meta[tid]["temp_green_cnt"] = 1
                    else:
                        meta[tid]["temp_green_cnt"] += 1

                    if meta[tid]["temp_green_cnt"] >= CONFIRM_FRAMES and meta[tid]["last_green_side"] != meta[tid]["temp_green_side"]:
                        meta[tid]["last_green_side"] = meta[tid]["temp_green_side"]
                        meta[tid]["temp_green_cnt"] = 0

                    # red confirmation
                    if meta[tid]["temp_red_side"] != cur_red_lab:
                        meta[tid]["temp_red_side"] = cur_red_lab
                        meta[tid]["temp_red_cnt"] = 1
                    else:
                        meta[tid]["temp_red_cnt"] += 1

                    if meta[tid]["temp_red_cnt"] >= CONFIRM_FRAMES and meta[tid]["last_red_side"] != meta[tid]["temp_red_side"]:
                        meta[tid]["last_red_side"] = meta[tid]["temp_red_side"]
                        meta[tid]["temp_red_cnt"] = 0

                    # check violation: previously on red side AND now on green side -> wrong-way
                    # Strict Wrong-Way Check
                    if wrongway_cb and not meta[tid]["violated"]:
                        prev_red = meta[tid]["last_red_side"]
                        cur_red = meta[tid]["temp_red_side"]
                        prev_green = meta[tid]["last_green_side"]
                        cur_green = meta[tid]["temp_green_side"]

                        # Ensure both sides have history
                        if prev_red is not None and prev_green is not None and cur_red is not None and cur_green is not None:
                            
                            # Case: vehicle was clearly on Red side before, now it's clearly on Green side
                            if prev_red != cur_red and prev_green != cur_green:
                                # This means it crossed lines
                                meta[tid]["violated"] = True
                                violation_count += 1

                                # Save snapshot
                                fname = ""
                                if save_snap_cb:
                                    fname = save_snapshot_crop(frame, (left, top, right, bottom), tid)

                                # OCR if enabled
                                plate_text = ""
                                if ocr_cb and OCR_AVAILABLE and fname:
                                    try:
                                        reader = easyocr.Reader(['en'], gpu=False)
                                        ocr_res = reader.readtext(fname)
                                        if ocr_res:
                                            plate_text = max(ocr_res, key=lambda x: x[2])[1]
                                    except Exception:
                                        plate_text = ""

                                # Log CSV
                                if log_csv_cb:
                                    date_s = datetime.date.today().strftime("%Y-%m-%d")
                                    time_s = datetime.datetime.now().strftime("%H:%M:%S")
                                    newrow = {"Date": date_s, "Time": time_s, "Vehicle": label,
                                            "Image": fname, "Plate": plate_text,
                                            "Violation": "Wrong-Way (Red→Green)"}
                                    df = pd.read_csv(LOG_CSV)
                                    newrow_df = pd.DataFrame([newrow])
                                    df = pd.concat([df, newrow_df], ignore_index=True)
                                    df.to_csv(LOG_CSV, index=False)

                                if fname:
                                    violation_images.insert(0, fname)

                                cv2.putText(frame, "🚨 WRONG WAY!", (left, top-28),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)

                # update live UI
                total_metric_ph.metric("🚗 Total Vehicles", total_count)
                viol_metric_ph.metric("❌ Violations", violation_count)
                if len(violation_images) > 0:
                    gallery_ph.image(violation_images[:8], width=150)
                else:
                    gallery_ph.info("No violations yet")

                video_display.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

            cap.release()
            st.success("Processing finished.")

# ---------- Report & downloads ----------
if show_report:
    if os.path.exists(LOG_CSV):
        df_all = pd.read_csv(LOG_CSV)
        df_all['Date'] = pd.to_datetime(df_all['Date']).dt.date
        day_df = df_all[df_all['Date'] == report_date]
        with report_expander_ph.expander(f"📅 Violation Summary for {report_date}", expanded=True):
            if day_df.empty:
                st.warning("No violations for selected date.")
            else:
                st.markdown(f"**Total Violations:** {len(day_df)}")
                st.dataframe(day_df)
                csv_bytes = day_df.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Download CSV", csv_bytes, f"violation_report_{report_date}.csv", "text/csv", key="dl_csv_report")
                include_imgs = st.checkbox("Include images in PDF", value=False, key="pdf_include_imgs")
                try:
                    pdf_bytes = generate_pdf_for_day(day_df, report_date, include_images=include_imgs)
                    st.download_button("📥 Download PDF", pdf_bytes, f"violation_report_{report_date}.pdf", "application/pdf", key="dl_pdf")
                except Exception:
                    st.info("PDF generation not available (reportlab missing or failed).")
                st.subheader("Sample Images")
                for img_path in day_df["Image"].head(6):
                    if isinstance(img_path, str) and os.path.exists(img_path):
                        st.image(img_path, width=250)
    else:
        st.warning("No CSV log found yet. Run detection first.")
