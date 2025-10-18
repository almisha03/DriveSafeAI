import streamlit as st
import cv2
import tempfile
import os
import datetime
import json
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from fpdf import FPDF
from PIL import Image

# ----------------------------
# App constants & paths
# ----------------------------
CONFIG_FILE = "config.json"
BASE_DATA_DIR = "data"
VIOLATIONS_DIRNAME = "snapshots"

# ----------------------------
# Utilities
# ----------------------------
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    # default config
    cfg = {
        "line": {"x1": 200, "y1": 300, "x2": 1000, "y2": 300},
        "last_model": "yolov8l.pt"
    }
    save_config(cfg)
    return cfg

def save_config(cfg):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)

def today_folder():
    date_str = datetime.date.today().strftime("%Y-%m-%d")
    folder = os.path.join(BASE_DATA_DIR, date_str)
    ensure_dir(folder)
    snap_dir = os.path.join(folder, VIOLATIONS_DIRNAME)
    ensure_dir(snap_dir)
    return folder, snap_dir

def save_snapshot_to_disk(crop, tid, snap_dir):
    fname = f"{tid}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    path = os.path.join(snap_dir, fname)
    cv2.imwrite(path, crop)
    return path

def append_csv_log(folder, row_dict):
    csv_path = os.path.join(folder, "violations.csv")
    header = ["Date", "Time", "VehicleID", "Direction", "Image"]
    import pandas as pd
    if not os.path.exists(csv_path):
        df = pd.DataFrame([row_dict])
        df.to_csv(csv_path, index=False, columns=header)
    else:
        df = pd.read_csv(csv_path)
        row_df = pd.DataFrame([row_dict])
        df = pd.concat([df, row_df], ignore_index=True)
        df.to_csv(csv_path, index=False, columns=header)

def generate_pdf_report(folder, log, include_images=True):
    # simple pdf generator using fpdf (latin-1 safe since arrows replaced)
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "DriveSafe - Violation Report", ln=True, align="C")
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 8, f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(4)
    pdf.cell(0, 8, f"Total Violations: {len(log)}", ln=True)
    pdf.ln(6)
    for v in log:
        direction = v.get("direction", "").replace("→", "->")
        pdf.cell(0, 8, f"Time:{v.get('time','')} | ID:{v.get('tid','')} | Dir:{direction}", ln=True)
        if include_images and v.get("img") and os.path.exists(v["img"]):
            try:
                pdf.image(v["img"], w=60)
            except Exception:
                pass
            pdf.ln(4)
    out_path = os.path.join(folder, "report.pdf")
    pdf.output(out_path)
    return out_path

# ----------------------------
# Login (Option 1, simple)
# ----------------------------
USER_CREDENTIALS = {
    "admin": {"password": "admin123", "role": "admin"},
    "user": {"password": "user123", "role": "user"}
}

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "username" not in st.session_state:
    st.session_state.username = None
if "role" not in st.session_state:
    st.session_state.role = None

def login_page():
    st.title("🔐 Welcome to DriveSafe Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if username in USER_CREDENTIALS and USER_CREDENTIALS[username]["password"] == password:
            st.session_state.authenticated = True
            st.session_state.username = username
            st.session_state.role = USER_CREDENTIALS[username]["role"]
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid username or password")

def logout_user():
    for k in ["authenticated", "username", "role"]:
        if k in st.session_state:
            del st.session_state[k]
    st.rerun()

# ----------------------------
# Detection core (shared)
# ----------------------------
def point_side(x1, y1, x2, y2, px, py):
    return (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)

def run_detection_ui(model_path, line_p1, line_p2, allow_direction, debug_mode, video_file_obj):
    # model: path string
    model = YOLO(model_path)
    tracker = DeepSort(max_age=30)

    # Prepare UI placeholders
    stframe = st.empty()
    folder, snap_dir = today_folder()
    if "violations_live" not in st.session_state:
        st.session_state.violations_live = []
    if "meta" not in st.session_state:
        st.session_state.meta = {}
    if "violation_count" not in st.session_state:
        st.session_state.violation_count = 0
    if "violations_log" not in st.session_state:
        st.session_state.violations_log = []

    cap = cv2.VideoCapture(video_file_obj)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Shade sides for visualization
        overlay = frame.copy()
        h, w, _ = frame.shape
        mask = np.zeros_like(frame, dtype=np.uint8)
        # build two polygons based on the dividing line
        p1 = line_p1
        p2 = line_p2
        # polygon A - take line and bottom edge
        pts_A = np.array([p1, p2, (w, h), (0, h)], np.int32)
        pts_B = np.array([p1, p2, (w, 0), (0, 0)], np.int32)
        cv2.fillPoly(mask, [pts_A], (0, 255, 0))
        cv2.fillPoly(mask, [pts_B], (0, 0, 255))
        frame = cv2.addWeighted(frame, 1, mask, 0.12, 0)

        # Detect
        results = model(frame, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if conf > 0.4 and model.names[cls] in ["car", "bus", "truck", "motorcycle", "motorbike"]:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w_box, h_box = x2 - x1, y2 - y1
                    # optional tiny filter (commented by default)
                    # if w_box < 30 or h_box < 30: continue
                    detections.append(([x1, y1, w_box, h_box], conf, cls))

        tracks = tracker.update_tracks(detections, frame=frame)

        for trk in tracks:
            if not trk.is_confirmed():
                continue
            tid = trk.track_id
            l, t, r, b = trk.to_ltrb()
            left, top, right, bottom = int(l), int(t), int(r), int(b)
            cx, cy = int((left + right) // 2), int((top + bottom) // 2)

            if tid not in st.session_state.meta:
                st.session_state.meta[tid] = {"side_history": [], "violated": False}

            meta = st.session_state.meta[tid]
            side = "A" if point_side(*line_p1, *line_p2, cx, cy) > 0 else "B"
            meta["side_history"].append(side)
            if len(meta["side_history"]) > 6:
                meta["side_history"].pop(0)

            # Check 3-frame stable transition
            if not meta["violated"] and len(meta["side_history"]) >= 3:
                first_side = meta["side_history"][0]
                last3 = meta["side_history"][-3:]
                # A -> B movement
                if all(s == "B" for s in last3) and first_side == "A":
                    # if allowed direction is B->A then A->B is violation
                    if allow_direction == "Side B → Side A":
                        meta["violated"] = True
                        st.session_state.violation_count += 1
                        crop = frame[top:bottom, left:right]
                        img_path = save_snapshot_to_disk(crop, tid, snap_dir)
                        # display immediately from memory
                        img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        snapshots_placeholder = st.sidebar.empty()
                        snapshots_placeholder.image(Image.fromarray(img_rgb), width=200)
                        # log
                        st.session_state.violations_live.insert(0, img_path)
                        st.session_state.violations_log.append({
                            "time": datetime.datetime.now().strftime("%H:%M:%S"),
                            "img": img_path, "tid": tid, "direction": "A -> B"
                        })
                        append_csv_log(folder, {
                            "Date": datetime.date.today().strftime("%Y-%m-%d"),
                            "Time": datetime.datetime.now().strftime("%H:%M:%S"),
                            "VehicleID": tid,
                            "Direction": "A -> B",
                            "Image": img_path
                        })
                # B -> A movement
                elif all(s == "A" for s in last3) and first_side == "B":
                    if allow_direction == "Side A → Side B":
                        meta["violated"] = True
                        st.session_state.violation_count += 1
                        crop = frame[top:bottom, left:right]
                        img_path = save_snapshot_to_disk(crop, tid, snap_dir)
                        img_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        snapshots_placeholder = st.sidebar.empty()
                        snapshots_placeholder.image(Image.fromarray(img_rgb), width=200)
                        st.session_state.violations_live.insert(0, img_path)
                        st.session_state.violations_log.append({
                            "time": datetime.datetime.now().strftime("%H:%M:%S"),
                            "img": img_path, "tid": tid, "direction": "B -> A"
                        })
                        append_csv_log(folder, {
                            "Date": datetime.date.today().strftime("%Y-%m-%d"),
                            "Time": datetime.datetime.now().strftime("%H:%M:%S"),
                            "VehicleID": tid,
                            "Direction": "B -> A",
                            "Image": img_path
                        })

            # draw bounding box and center point
            color = (255, 0, 0) if not meta["violated"] else (0, 165, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            if debug_mode:
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
                cv2.putText(frame, f"ID:{tid} Side:{side}", (left, bottom + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # draw dividing line & counters
        cv2.line(frame, line_p1, line_p2, (0, 255, 0), 3)
        cv2.putText(frame, f"Violations: {st.session_state.violation_count}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        stframe.image(frame, channels="BGR")

    cap.release()
    return

# ----------------------------
# Admin and User dashboards
# ----------------------------
def admin_dashboard():
    st.title("👨‍💻 DriveSafe - Admin Dashboard")
    st.sidebar.header(f"Admin: {st.session_state.username}")
    if st.sidebar.button("Logout"):
        logout_user()

    cfg = load_config()


#--------------------------------------
    # model selector
    models_list = [
        "yolov8n.pt (nano)",
        "yolov8s.pt (small)",
        "yolov8m.pt (medium)",
        "yolov8l.pt (large)",
        "yolov8x.pt (xlarge)"
    ]

    # Find matching model by filename (fallback to yolov8l.pt)
    default_model = next((m for m in models_list if cfg.get("last_model", "") in m), "yolov8l.pt (large)")

    model_choice = st.selectbox("Select YOLO model", models_list, index=models_list.index(default_model))
#-----------------------------------------------


    # line configuration (admin editable)
    st.subheader("Dividing Line Configuration (Admin)")
    col1, col2 = st.columns(2)
    with col1:
        x1 = st.text_input("X1", str(cfg["line"]["x1"]))
        y1 = st.text_input("Y1", str(cfg["line"]["y1"]))
    with col2:
        x2 = st.text_input("X2", str(cfg["line"]["x2"]))
        y2 = st.text_input("Y2", str(cfg["line"]["y2"]))

    save_btn = st.button("Save Configuration")
    if save_btn:
        try:
            cfg["line"]["x1"] = int(x1)
            cfg["line"]["y1"] = int(y1)
            cfg["line"]["x2"] = int(x2)
            cfg["line"]["y2"] = int(y2)
            cfg["last_model"] = model_choice.split(" ")[0]
            save_config(cfg)
            st.success("Configuration saved")
            st.rerun()
        except Exception as e:
            st.error("Invalid input - please enter integer coordinates")





    # run detection controls
    st.subheader("Detection Controls")
    video_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"], key="admin_video")
    debug_mode = st.checkbox("Enable Debug View", value=True)
    allow_direction = st.radio("Allowed Direction", ["Side A → Side B", "Side B → Side A"])

    if video_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())
        line = cfg["line"]
        line_p1 = (int(line["x1"]), int(line["y1"]))
        line_p2 = (int(line["x2"]), int(line["y2"]))
        model_path = model_choice.split(" ")[0]
        run_detection_ui(model_path, line_p1, line_p2, allow_direction, debug_mode, tfile.name)

    st.sidebar.subheader("Reports & Logs")
    folder, snap_dir = today_folder()
    if st.sidebar.button("Download PDF Report"):
        report_path = generate_pdf_report(folder, st.session_state.get("violations_log", []), include_images=True)
        with open(report_path, "rb") as f:
            st.sidebar.download_button("Download report.pdf", f, file_name="violations_report.pdf")

    st.sidebar.subheader("Snapshots (Recent)")
    for img in st.session_state.get("violations_live", [])[:8]:
        try:
            st.sidebar.image(img, width=150)
        except Exception:
            pass

def user_dashboard():
    st.title("🚗 DriveSafe - User Panel")
    st.sidebar.header(f"User: {st.session_state.username}")
    if st.sidebar.button("Logout"):
        logout_user()

    cfg = load_config()

    # model selector (user can choose model)
    model_choice = st.selectbox("Select YOLO model", [
        "yolov8n.pt (nano)", "yolov8s.pt (small)", "yolov8m.pt (medium)",
        "yolov8l.pt (large)", "yolov8x.pt (xlarge)"
    ], index=0)

    # show current line (read-only)
    line = cfg["line"]
    st.subheader("Current Dividing Line")
    st.text(f"X1: {line['x1']}  Y1: {line['y1']}  X2: {line['x2']}  Y2: {line['y2']}")

    allow_direction = st.radio("Allowed Direction", ["Side A → Side B", "Side B → Side A"])
    debug_mode = False  # users don't get debug visuals

    video_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"], key="user_video")
    if video_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())
        line_p1 = (int(line["x1"]), int(line["y1"]))
        line_p2 = (int(line["x2"]), int(line["y2"]))
        model_path = model_choice.split(" ")[0]
        run_detection_ui(model_path, line_p1, line_p2, allow_direction, debug_mode, tfile.name)

    st.sidebar.subheader("Snapshots (Recent)")
    for img in st.session_state.get("violations_live", [])[:8]:
        try:
            st.sidebar.image(img, width=150)
        except Exception:
            pass

# ----------------------------
# Main
# ----------------------------
def main():
    if not st.session_state.get("authenticated", False):
        login_page()
    else:
        role = st.session_state.get("role", "user")
        if role == "admin":
            admin_dashboard()
        else:
            user_dashboard()

if __name__ == "__main__":
    main()
