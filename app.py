import cv2, time, os, tempfile, numpy as np, streamlit as st
from collections import defaultdict, deque
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Proctor", layout="wide")
WINDOW, RATIO, MIN_SAMPLES, MIN_STD = 30, 0.7, 100, 0.05

# ألوان OpenCV (BGR)
TEAL, AMBER, RED, GRAY = (191, 212, 45), (11, 158, 245), (68, 68, 239), (139, 116, 100)

# ================= التصميم =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; max-width: 1400px; }

.topbar { display:flex; align-items:center; justify-content:space-between; margin-bottom:1.2rem; }
.brand { font-size:1.5rem; font-weight:700; letter-spacing:-0.02em; color:#E6EDF7; }
.brand span { color:#2DD4BF; }
.sub { color:#7B8AA5; font-size:0.85rem; margin-top:2px; }
.pill { padding:5px 14px; border-radius:999px; font-size:0.72rem; font-weight:600;
        letter-spacing:0.08em; border:1px solid #243049; color:#7B8AA5; }
.pill.live { color:#2DD4BF; border-color:#14504a; background:rgba(45,212,191,0.08); }

.cards { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:1rem; }
.card { background:#111A2E; border:1px solid #1C2840; border-radius:14px; padding:14px 18px; }
.card .k { color:#7B8AA5; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.08em; }
.card .v { font-size:1.9rem; font-weight:700; margin-top:4px; color:#E6EDF7; }

.panel { background:#111A2E; border:1px solid #1C2840; border-radius:14px; padding:16px 18px; }
.panel h4 { margin:0 0 12px 0; font-size:0.78rem; color:#7B8AA5;
            text-transform:uppercase; letter-spacing:0.08em; font-weight:600; }
.row { display:flex; align-items:center; gap:10px; padding:9px 0; border-bottom:1px solid #1C2840; }
.row:last-child { border-bottom:none; }
.tag { font-size:0.65rem; font-weight:700; padding:3px 8px; border-radius:6px; letter-spacing:0.06em; }
.tag.head { background:rgba(245,158,11,0.14); color:#F59E0B; }
.tag.phone { background:rgba(239,68,68,0.14); color:#EF4444; }
.who { color:#E6EDF7; font-size:0.9rem; flex:1; }
.t { color:#7B8AA5; font-size:0.78rem; font-variant-numeric:tabular-nums; }
.empty { color:#4B5B78; font-size:0.88rem; padding:6px 0; }

.idle { background:#111A2E; border:1px dashed #243049; border-radius:14px; padding:90px 20px;
        text-align:center; color:#7B8AA5; }
.idle b { display:block; color:#E6EDF7; font-size:1.05rem; margin-bottom:6px; }

[data-testid="stSidebar"] { border-right:1px solid #1C2840; }
.sec { color:#7B8AA5; font-size:0.72rem; text-transform:uppercase;
       letter-spacing:0.1em; font-weight:600; margin:1.2rem 0 0.4rem; }
[data-testid="stImage"] img { border-radius:14px; border:1px solid #1C2840; }
</style>
""", unsafe_allow_html=True)

# ================= دوال مساعدة =================
@st.cache_resource
def load_models():
    return YOLO(str(BASE_DIR / "models" / "best.pt")), YOLO(str(BASE_DIR / "yolo11n-pose.pt"))

def head_offset(kp, cf):
    if min(cf[0], cf[1], cf[2]) < 0.5:
        return None
    mid = (kp[1] + kp[2]) / 2
    d = np.linalg.norm(kp[1] - kp[2]) + 1e-6
    return float((kp[0][0] - mid[0]) / d)

def inside(b, z):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return z[0] <= cx <= z[2] and z[1] <= cy <= z[3]

def draw(frame, b, color, text):
    x1, y1, x2, y2 = map(int, b)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
    cv2.putText(frame, text, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 18, 25), 1, cv2.LINE_AA)

def banner(frame, text):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (16, 16), (16 + tw + 24, 16 + th + 20), RED, -1)
    cv2.putText(frame, text, (28, 16 + th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

def cards_html(students, heads, phones, fps):
    items = [("Students tracked", students), ("Head flags", heads),
             ("Phone alerts", phones), ("Processing FPS", f"{fps:.0f}")]
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in items) + "</div>"

def log_html(log):
    if not log:
        return '<div class="panel"><h4>Incidents</h4><div class="empty">No incidents yet</div></div>'
    rows = "".join(
        f'<div class="row"><span class="tag {k.lower()}">{k}</span>'
        f'<span class="who">{who}</span><span class="t">{t}</span></div>'
        for t, k, who in log[:12])
    return f'<div class="panel"><h4>Incidents</h4>{rows}</div>'

# ================= الشريط الجانبي =================
with st.sidebar:
    st.markdown('<div class="sec">Source</div>', unsafe_allow_html=True)
    source = st.radio("Input", ["Webcam", "Video file"], label_visibility="collapsed")
    video_file = st.file_uploader("Video", type=["mp4", "avi", "mov"],
                                  label_visibility="collapsed") if source == "Video file" else None

    st.markdown('<div class="sec">Detection</div>', unsafe_allow_html=True)
    calib_s = st.slider("Calibration (sec)", 5, 60, 30)
    dev_thresh = st.slider("Head turn threshold", 1.0, 8.0, 3.0, 0.5)
    phone_conf = st.slider("Phone confidence", 0.2, 0.9, 0.4, 0.05)

    st.markdown('<div class="sec">Proctor separation</div>', unsafe_allow_html=True)
    proctor_text = st.text_input("Proctor IDs", placeholder="e.g. 3 or 3,5")
    use_zone = st.checkbox("Limit to student zone")
    x_rng = st.slider("Zone X (%)", 0, 100, (0, 100))
    y_rng = st.slider("Zone Y (%)", 0, 100, (0, 100))

    st.markdown('<div class="sec">Session</div>', unsafe_allow_html=True)
    run = st.toggle("Run monitoring")

proctor_ids = {int(x) for x in proctor_text.replace(" ", "").split(",") if x.isdigit()}

# ================= الهيكل =================
status_ph = st.empty()
cards_ph = st.empty()
col_v, col_l = st.columns([3, 1.1])
frame_ph = col_v.empty()
log_ph = col_l.empty()

def header(live):
    pill = '<span class="pill live">LIVE</span>' if live else '<span class="pill">IDLE</span>'
    status_ph.markdown(
        f'<div class="topbar"><div><div class="brand">Exam<span>Guard</span></div>'
        f'<div class="sub">Automated proctoring assistant</div></div>{pill}</div>',
        unsafe_allow_html=True)

if not run:
    header(False)
    cards_ph.markdown(cards_html(0, 0, 0, 0), unsafe_allow_html=True)
    frame_ph.markdown('<div class="idle"><b>Monitoring is off</b>Enable "Run monitoring" in the sidebar. '
                      'Check the ID shown above each person; if one is a proctor, enter it in Proctor IDs.</div>',
                      unsafe_allow_html=True)
    log_ph.markdown(log_html([]), unsafe_allow_html=True)
    st.stop()

header(True)
phone_model, pose_model = load_models()
pose_model.predictor = None

src = 0
if source == "Video file":
    if video_file is None:
        st.warning("Upload a video first.")
        st.stop()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(video_file.read())
    src = tmp.name

cap = cv2.VideoCapture(src)
os.makedirs("flags", exist_ok=True)

first_seen, baseline, std = {}, {}, {}
calib = defaultdict(list)
recent = defaultdict(lambda: deque(maxlen=WINDOW))
phone_hist = deque(maxlen=WINDOW)
log, last_event = [], {}
head_count = phone_count = frame_i = 0
fps, t_prev = 0.0, time.time()

# ================= اللوب الرئيسي =================
try:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        frame_i += 1
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
        t_prev = now
        H, W = frame.shape[:2]

        if use_zone:
            zone = (W * x_rng[0] / 100, H * y_rng[0] / 100, W * x_rng[1] / 100, H * y_rng[1] / 100)
            cv2.rectangle(frame, (int(zone[0]), int(zone[1])), (int(zone[2]), int(zone[3])), TEAL, 1)
        else:
            zone = (0, 0, W, H)

        events, ignored, students = [], [], 0

        # --- الراس ---
        r = pose_model.track(frame, persist=True, verbose=False)[0]
        if r.keypoints is not None and r.boxes.id is not None:
            kps = r.keypoints.xy.cpu().numpy()
            cfs = r.keypoints.conf.cpu().numpy()
            ids = r.boxes.id.int().cpu().tolist()
            boxes = r.boxes.xyxy.cpu().numpy()

            for pid, kp, cf, b in zip(ids, kps, cfs, boxes):
                if pid in proctor_ids or not inside(b, zone):
                    ignored.append(b)
                    draw(frame, b, GRAY, f"ID{pid}  PROCTOR")
                    continue
                students += 1
                off = head_offset(kp, cf)
                first_seen.setdefault(pid, now)
                status, dev = "ok", None

                if pid not in baseline:
                    status = "calib"
                    if off is not None:
                        calib[pid].append(off)
                    if now - first_seen[pid] >= calib_s:
                        if len(calib[pid]) >= MIN_SAMPLES:
                            baseline[pid] = float(np.median(calib[pid]))
                            std[pid] = max(float(np.std(calib[pid])), MIN_STD)
                        else:
                            calib[pid].clear()
                            first_seen[pid] = now
                elif off is not None:
                    dev = (off - baseline[pid]) / std[pid]
                    recent[pid].append(abs(dev) > dev_thresh)
                    q = recent[pid]
                    if len(q) == WINDOW and sum(q) / WINDOW > RATIO:
                        status = "flag"
                        events.append(("HEAD", f"Student ID{pid}"))

                color = {"calib": AMBER, "ok": TEAL, "flag": RED}[status]
                if status == "calib":
                    label = f"ID{pid}  calibrating {max(0, int(calib_s - (now - first_seen[pid])))}s"
                else:
                    label = f"ID{pid}" + (f"  {dev:+.1f}" if dev is not None else "")
                draw(frame, b, color, label)

        # --- التليفون ---
        pr = phone_model(frame, conf=phone_conf, verbose=False)[0]
        phone_now = False
        for b in pr.boxes.xyxy.cpu().numpy():
            if not inside(b, zone) or any(inside(b, ib) for ib in ignored):
                continue
            phone_now = True
            draw(frame, b, RED, "phone")
        phone_hist.append(phone_now)
        if len(phone_hist) == WINDOW and sum(phone_hist) / WINDOW > RATIO:
            events.append(("PHONE", "Phone in room"))
            banner(frame, "PHONE DETECTED")

        # --- تسجيل الحوادث (cooldown 10 ثواني) ---
        for kind, who in events:
            key = (kind, who)
            if now - last_event.get(key, 0) > 10:
                last_event[key] = now
                stamp = time.strftime("%H:%M:%S")
                cv2.imwrite(f"flags/{stamp.replace(':', '-')}_{kind}_{who.replace(' ', '_')}.jpg", frame)
                log.insert(0, (stamp, kind, who))
                head_count += kind == "HEAD"
                phone_count += kind == "PHONE"
                log_ph.markdown(log_html(log), unsafe_allow_html=True)

        if frame_i % 8 == 0:
            cards_ph.markdown(cards_html(students, head_count, phone_count, fps), unsafe_allow_html=True)

        frame_ph.image(frame, channels="BGR", use_container_width=True)
finally:
    cap.release()
