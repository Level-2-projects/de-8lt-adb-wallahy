import cv2, time, numpy as np
from collections import defaultdict, deque
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

phone_model = YOLO(str(BASE_DIR / "models" / "best.pt"))
pose_model = YOLO(str(BASE_DIR / "yolo11n-pose.pt"))

CALIB_SECONDS = 30      # مدة الـ Calibration (أول دقيقة لكل طالب)
MIN_SAMPLES = 100       # أقل عدد قراءات صالحة عشان الـ baseline يتعمل
MIN_STD = 0.05          # حد أدنى للانحراف المعياري (عشان الـ threshold ما يبقاش حساس زيادة)
DEV_THRESH = 3.0        # الانحراف المسموح بعدد "أضعاف الـ std"
WINDOW, RATIO = 30, 0.7

first_seen = {}                       # pid -> وقت أول ظهور
calib = defaultdict(list)             # pid -> قراءات الـ offset
baseline, std = {}, {}                # الوسيط والانحراف المعياري لكل طالب
recent = defaultdict(lambda: deque(maxlen=WINDOW))
phone_hist = deque(maxlen=WINDOW)

def head_offset(kp, cf):
    if min(cf[0], cf[1], cf[2]) < 0.5:
        return None
    mid = (kp[1] + kp[2]) / 2
    d = np.linalg.norm(kp[1] - kp[2]) + 1e-6
    return float((kp[0][0] - mid[0]) / d)

def head_status(pid, off, now):
    """ترجع (الحالة, الانحراف dev): الحالة = 'calib' أو 'ok' أو 'flag'"""
    first_seen.setdefault(pid, now)

    # --- مرحلة الـ Calibration ---
    if pid not in baseline:
        if off is not None:
            calib[pid].append(off)
        if now - first_seen[pid] >= CALIB_SECONDS:
            if len(calib[pid]) >= MIN_SAMPLES:
                baseline[pid] = float(np.median(calib[pid]))
                std[pid] = max(float(np.std(calib[pid])), MIN_STD)
            else:
                # قراءات قليلة (الطالب مش واضح): ابدأ من الأول
                calib[pid].clear()
                first_seen[pid] = now
        return "calib", None

    # --- مرحلة المراقبة ---
    if off is None:
        return "ok", None
    dev = (off - baseline[pid]) / std[pid]
    recent[pid].append(abs(dev) > DEV_THRESH)
    flagged = len(recent[pid]) == WINDOW and sum(recent[pid]) / WINDOW > RATIO
    return ("flag" if flagged else "ok"), dev

cap = cv2.VideoCapture(0)   # أو "my_video.mp4"
while True:
    ok, frame = cap.read()
    if not ok:
        break
    now = time.time()

    # 1) التليفون
    pr = phone_model(frame, conf=0.4, verbose=False)[0]
    phone_hist.append(len(pr.boxes) > 0)
    phone_flag = len(phone_hist) == WINDOW and sum(phone_hist) / WINDOW > RATIO
    for b in pr.boxes.xyxy.cpu().numpy():
        cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)

    # 2) الراس
    r = pose_model.track(frame, persist=True, verbose=False)[0]
    if r.keypoints is not None and r.boxes.id is not None:
        kps = r.keypoints.xy.cpu().numpy()
        cfs = r.keypoints.conf.cpu().numpy()
        ids = r.boxes.id.int().cpu().tolist()
        boxes = r.boxes.xyxy.cpu().numpy()
        for pid, kp, cf, b in zip(ids, kps, cfs, boxes):
            status, dev = head_status(pid, head_offset(kp, cf), now)
            color = {"calib": (0, 200, 255), "ok": (0, 255, 0), "flag": (0, 0, 255)}[status]
            if status == "calib":
                left = max(0, int(CALIB_SECONDS - (now - first_seen[pid])))
                label = f"ID{pid} calib {left}s"
            else:
                label = f"ID{pid} dev={dev:+.1f}" if dev is not None else f"ID{pid}"
            cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 2)
            cv2.putText(frame, label, (int(b[0]), int(b[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if phone_flag:
        cv2.putText(frame, "PHONE!", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("proctoring", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
