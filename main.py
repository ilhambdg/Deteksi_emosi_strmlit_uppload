"""
Emotion Analyzer – CPU-Optimized
Detektor : YuNet (OpenCV 4.8+, bawaan, 5-15ms/frame)
           → fallback OpenCV DNN SSD
           → fallback Haar Cascade
Emosi     : mini-Xception + temporal smoothing
Tracking  : IoU tracker (stable face_id, anti-flicker)
Output    : data.csv + video anotasi (8 fps, hemat memori)

PERUBAHAN v2:
- Video output dikunci 8 fps (hemat storage & RAM)
- Downscale frame deteksi (default 240p) → proses jauh lebih cepat
- Downscale video output (default 360p) → file lebih kecil
- Fix OOM: VideoWriter langsung ke disk, tidak tumpuk frame di RAM
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import csv
import io
import time
from collections import deque, Counter
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────
#  KONFIGURASI
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "fer2013_mini_XCEPTION.99-0.65.hdf5")

EMOTIONS = ["Marah", "Jijik", "Takut", "Senang", "Sedih", "Terkejut", "Netral"]

EMOTION_COLORS_BGR = {
    "Marah":    (0,   40,  210),
    "Jijik":    (0,   160, 30 ),
    "Takut":    (160, 0,   160),
    "Senang":   (0,   200, 230),
    "Sedih":    (200, 100, 0  ),
    "Terkejut": (0,   210, 210),
    "Netral":   (140, 140, 140),
}

OUTPUT_FPS         = 8          # fps video output (dikunci)
DEFAULT_SKIP       = 3
DEFAULT_SMOOTH     = 8
DEFAULT_CONF       = 0.55
DEFAULT_FACE_CONF  = 0.70
IOU_THRESH         = 0.30
MIN_FACE_PX        = 36
FACE_PAD           = 0.18
MAX_LOST_FRAMES    = 12
PEAK_THRESHOLD_PCT = 65

# Pilihan resolusi downscale
DETECT_RES_OPTIONS = {
    "240p (426×240)": (426, 240),
    "360p (640×360)": (640, 360),
    "480p (854×480)": (854, 480),
    "Asli (tidak di-downscale)": None,
}
OUTPUT_RES_OPTIONS = {
    "240p (426×240)": (426, 240),
    "360p (640×360)": (640, 360),
    "480p (854×480)": (854, 480),
    "720p (1280×720)": (1280, 720),
    "Asli": None,
}

# ─────────────────────────────────────────────
#  LOAD EMOTION MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_emotion_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model tidak ditemukan: {MODEL_PATH}")
        return None, 64
    mdl      = load_model(MODEL_PATH, compile=False)
    img_size = mdl.input_shape[1]
    return mdl, img_size


# ─────────────────────────────────────────────
#  FACE DETECTOR  (YuNet → DNN SSD → Haar)
# ─────────────────────────────────────────────
class FaceDetector:
    def __init__(self, min_conf: float = DEFAULT_FACE_CONF):
        self.min_conf = min_conf
        self.backend  = None
        self._init()

    def _init(self):
        yunet_path = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
        if not os.path.exists(yunet_path):
            try:
                import urllib.request
                url = (
                    "https://raw.githubusercontent.com/opencv/opencv_zoo/main/"
                    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
                )
                urllib.request.urlretrieve(url, yunet_path)
            except Exception:
                pass

        if os.path.exists(yunet_path):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    yunet_path, "", (320, 320),
                    score_threshold=self.min_conf,
                    nms_threshold=0.3,
                    top_k=5000,
                )
                self.backend = "yunet"
                return
            except Exception:
                pass

        proto      = os.path.join(BASE_DIR, "deploy.prototxt")
        caffemodel = os.path.join(BASE_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
        if os.path.exists(proto) and os.path.exists(caffemodel):
            self._dnn = cv2.dnn.readNetFromCaffe(proto, caffemodel)
            self._dnn.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._dnn.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.backend = "dnn"
            return

        haar       = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(haar)
        self.backend = "haar"

    def set_input_size(self, w: int, h: int):
        if self.backend == "yunet":
            self._yunet.setInputSize((w, h))

    def detect(self, frame_bgr) -> list:
        if self.backend == "yunet":
            return self._detect_yunet(frame_bgr)
        if self.backend == "dnn":
            return self._detect_dnn(frame_bgr)
        return self._detect_haar(frame_bgr)

    def _detect_yunet(self, frame):
        _, faces = self._yunet.detect(frame)
        if faces is None:
            return []
        return [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in faces]

    def _detect_dnn(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)), 1.0,
            (300, 300), (104.0, 177.0, 123.0),
        )
        self._dnn.setInput(blob)
        det   = self._dnn.forward()
        boxes = []
        for i in range(det.shape[2]):
            if float(det[0, 0, i, 2]) < self.min_conf:
                continue
            b = det[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = b.astype(int)
            bw, bh = x2 - x1, y2 - y1
            if bw > 0 and bh > 0:
                boxes.append((x1, y1, bw, bh))
        return boxes

    def _detect_haar(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cv2.equalizeHist(gray, gray)
        faces = self._haar.detectMultiScale(
            gray, scaleFactor=1.07, minNeighbors=5,
            minSize=(MIN_FACE_PX, MIN_FACE_PX),
        )
        return [tuple(map(int, f)) for f in faces] if len(faces) > 0 else []

# ─────────────────────────────────────────────
#  IOu TRACKER
# ─────────────────────────────────────────────
def _iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class FaceTracker:
    def __init__(self, smooth_window: int = DEFAULT_SMOOTH):
        self.smooth_window = smooth_window
        self.tracks  = {}
        self.next_id = 0
        self.lost    = {}

    def _new_track(self, box):
        fid = self.next_id
        self.next_id += 1
        self.tracks[fid] = {
            "box":          box,
            "buf":          deque(maxlen=self.smooth_window),
            "last_emotion": None,
            "last_conf":    0.0,
        }
        self.lost[fid] = 0
        return fid

    def update(self, detections: list):
        matched = set()
        result  = []
        for box in detections:
            best_fid, best_score = None, IOU_THRESH
            for fid, tr in self.tracks.items():
                s = _iou(box, tr["box"])
                if s > best_score:
                    best_score, best_fid = s, fid
            if best_fid is not None:
                self.tracks[best_fid]["box"] = box
                self.lost[best_fid] = 0
                matched.add(best_fid)
                result.append((best_fid, box, self.tracks[best_fid]["buf"]))
            else:
                fid = self._new_track(box)
                matched.add(fid)
                result.append((fid, box, self.tracks[fid]["buf"]))

        for fid in list(self.tracks):
            if fid not in matched:
                self.lost[fid] = self.lost.get(fid, 0) + 1
                if self.lost[fid] > MAX_LOST_FRAMES:
                    del self.tracks[fid]
                    del self.lost[fid]
        return result

    def set_emotion(self, fid, emotion, conf):
        if fid in self.tracks:
            self.tracks[fid]["last_emotion"] = emotion
            self.tracks[fid]["last_conf"]    = conf

    def all_active(self):
        for fid, tr in self.tracks.items():
            yield fid, tr["box"], tr["last_emotion"], tr["last_conf"]


# ─────────────────────────────────────────────
#  PREPROCESSING + BATCH PREDICT
# ─────────────────────────────────────────────
def preprocess_face(frame_bgr, x, y, w, h, img_size: int):
    H, W = frame_bgr.shape[:2]
    px   = int(w * FACE_PAD);  py = int(h * FACE_PAD)
    x1   = max(0, x - px);    y1 = max(0, y - py)
    x2   = min(W, x + w + px); y2 = min(H, y + h + py)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    cv2.equalizeHist(gray, gray)
    gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return gray.astype("float32") / 255.0


def batch_predict(model, blobs: list):
    if not blobs:
        return []
    batch = np.stack([b[..., np.newaxis] for b in blobs], axis=0)
    preds = model.predict(batch, verbose=0)
    return [(int(np.argmax(p)), float(np.max(p)), p) for p in preds]


def smooth_prediction(buf: deque, raw_probs):
    buf.append(raw_probs)
    avg  = np.mean(list(buf), axis=0)
    idx  = int(np.argmax(avg))
    conf = float(avg[idx])
    return idx, conf


# ─────────────────────────────────────────────
#  DRAW BOX
# ─────────────────────────────────────────────
def draw_box(frame, x, y, w, h, fid, emotion, conf_pct):
    color = EMOTION_COLORS_BGR.get(emotion, (160, 160, 160))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    arm = min(w, h) // 5
    for (px, py_), (dx1, dy1), (dx2, dy2) in [
        ((x,     y    ), ( arm, 0),   (0,  arm)),
        ((x + w, y    ), (-arm, 0),   (0,  arm)),
        ((x,     y + h), ( arm, 0),   (0, -arm)),
        ((x + w, y + h), (-arm, 0),   (0, -arm)),
    ]:
        cv2.line(frame, (px, py_), (px + dx1, py_ + dy1), color, 3)
        cv2.line(frame, (px, py_), (px + dx2, py_ + dy2), color, 3)

    label = f"#{fid} {emotion}  {conf_pct:.0f}%"
    font  = cv2.FONT_HERSHEY_SIMPLEX
    fsc   = 0.48
    (tw, th), _ = cv2.getTextSize(label, font, fsc, 1)
    lx = x
    ly = y - 10 if y - 10 - th - 4 >= 0 else y + h + th + 10
    cv2.rectangle(frame, (lx, ly - th - 4), (lx + tw + 8, ly + 2), color, -1)
    cv2.putText(frame, label, (lx + 4, ly - 2), font, fsc,
                (255, 255, 255), 1, cv2.LINE_AA)


def fmt_time(sec: float) -> str:
    m = int(sec) // 60
    s = sec - m * 60
    return f"{m:02d}:{s:06.3f}"


# ─────────────────────────────────────────────
#  PROSES VIDEO  (hemat memori – tulis langsung ke disk)
# ─────────────────────────────────────────────
def process_video(video_path, model, img_size, detector,
                  fps_video, skip_n, smooth_w, conf_thr,
                  peak_thr, progress_cb,
                  out_path,           # path file output video
                  detect_res,         # (w,h) downscale deteksi, atau None
                  output_res):        # (w,h) downscale output video, atau None
    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Tentukan resolusi output
    if output_res is not None:
        out_w, out_h = _fit_resolution(vid_w, vid_h, output_res)
    else:
        out_w, out_h = vid_w, vid_h

    # Tentukan resolusi frame untuk deteksi
    if detect_res is not None:
        det_w, det_h = _fit_resolution(vid_w, vid_h, detect_res)
    else:
        det_w, det_h = vid_w, vid_h

    detector.set_input_size(det_w, det_h)

    # VideoWriter langsung ke disk — TIDAK ada list frames_out di RAM
    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        OUTPUT_FPS,          # dikunci 8 fps
        (out_w, out_h),
    )

    tracker   = FaceTracker(smooth_window=smooth_w)
    face_data = {}
    frame_idx = 0

    # Rasio skala: koordinat deteksi → koordinat frame asli
    sx = vid_w / det_w
    sy = vid_h / det_h

    # while True:
    #     ret, frame = cap.read()
    #     if not ret:
    #         break

    #     ts_sec = frame_idx / fps_video

    #     if frame_idx % skip_n == 0:
    #         # Downscale hanya untuk deteksi (tidak ubah frame asli)
    #         if detect_res is not None:
    #             det_frame = cv2.resize(frame, (det_w, det_h),
    #                                    interpolation=cv2.INTER_AREA)
    #         else:
    #             det_frame = frame

    #         raw_boxes = detector.detect(det_frame)

    #         # Skalakan koordinat balik ke resolusi asli
    #         if detect_res is not None:
    #             raw_boxes = [
    #                 (int(x * sx), int(y * sy), int(w * sx), int(h * sy))
    #                 for x, y, w, h in raw_boxes
    #             ]

    #         raw_boxes = [(x, y, w, h) for x, y, w, h in raw_boxes
    #                      if w >= MIN_FACE_PX and h >= MIN_FACE_PX]
    #         tracks = tracker.update(raw_boxes)

    #         batch_items = []
    #         for fid, box, buf in tracks:
    #             x, y, w, h = box
    #             blob = preprocess_face(frame, x, y, w, h, img_size)
    #             if blob is not None:
    #                 batch_items.append((fid, box, buf, blob))

    #         if batch_items:
    #             blobs   = [b[3] for b in batch_items]
    #             results = batch_predict(model, blobs)
    #             # for (fid, box, buf, _), (idx, _, raw_probs) in \
    #             #         zip(batch_items, results):
    #             #     s_idx, conf = smooth_prediction(buf, raw_probs)
    #             #     if conf >= conf_thr:
    #             #         emotion = EMOTIONS[s_idx]
    #             #         tracker.set_emotion(fid, emotion, conf)
    #             #         face_data.setdefault(fid, []).append(
    #             #             (emotion, conf, ts_sec)
    #             #         )

    #             # Kode modifikasi
    #             for (fid, box, buf, _), (idx, _, raw_probs) in zip(batch_items, results):
    #                 s_idx, conf = smooth_prediction(buf, raw_probs)
                    
    #                 if conf >= conf_thr:
    #                     emotion = EMOTIONS[s_idx]
    #                 else:
    #                     # Jika di bawah threshold N, paksa jadi Netral
    #                     emotion = "Netral"
                    
    #                 tracker.set_emotion(fid, emotion, conf)
    #                 face_data.setdefault(fid, []).append((emotion, conf, ts_sec))


    #     # Anotasi pada frame asli
    #     for fid, (x, y, w, h), emotion, conf in tracker.all_active():
    #         if emotion is None:
    #             continue
    #         draw_box(frame, x, y, w, h, fid, emotion, conf * 100)

    #     # Resize ke resolusi output lalu tulis langsung ke disk
    #     if output_res is not None:
    #         out_frame = cv2.resize(frame, (out_w, out_h),
    #                                interpolation=cv2.INTER_AREA)
    #     else:
    #         out_frame = frame
    #     writer.write(out_frame)

    #     frame_idx += 1
    #     if frame_idx % 15 == 0:
    #         progress_cb(min(frame_idx / max(total_frames, 1), 1.0))

    # cap.release()
    # writer.release()   # flush & tutup file — tidak ada RAM tersisa

    # # ── CSV rows ──
    # csv_rows = []
    # for fid, records in sorted(face_data.items()):
    #     if not records:
    #         continue
    #     segments = []
    #     seg_em, seg_start = records[0][0], records[0][2]
    #     seg_confs, seg_rec = [records[0][1]], [records[0]]

    #     for em, cf, ts in records[1:]:
    #         if em == seg_em:
    #             seg_confs.append(cf); seg_rec.append((em, cf, ts))
    #         else:
    #             segments.append((seg_em, seg_start, seg_rec[-1][2],
    #                               seg_confs, seg_rec))
    #             seg_em, seg_start = em, ts
    #             seg_confs, seg_rec = [cf], [(em, cf, ts)]
    #     segments.append((seg_em, seg_start, seg_rec[-1][2],
    #                       seg_confs, seg_rec))

    #     for seg_em, t_start, t_end, confs, recs in segments:
    #         peak_idx = int(np.argmax([c for _, c, _ in recs]))
    #         csv_rows.append({
    #             "face_id":         fid,
    #             "dari":            fmt_time(t_start),
    #             "sampai":          fmt_time(t_end),
    #             "durasi_dtk":      round(t_end - t_start, 3),
    #             "emosi":           seg_em,
    #             "conf_rata_pct":   round(float(np.mean(confs)) * 100, 1),
    #             "conf_puncak_pct": round(float(max(confs)) * 100, 1),
    #             "waktu_puncak":    fmt_time(recs[peak_idx][2]),
    #             "n_frame":         len(recs),
    #             "event":           "puncak" if max(confs) * 100 >= peak_thr else "",
    #         })

    while True:
                # --- Di dalam loop while cap.isOpened() ---
        ret, frame = cap.read()
        if not ret:
            break

        # Pastikan ts_sec menggunakan fps_video asli
        ts_sec = frame_idx / fps_video

        if frame_idx % skip_n == 0:
            if detect_res is not None:
                det_frame = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
            else:
                det_frame = frame

            raw_boxes = detector.detect(det_frame)

            if detect_res is not None:
                raw_boxes = [(int(x * sx), int(y * sy), int(w * sx), int(h * sy)) for x, y, w, h in raw_boxes]

            raw_boxes = [(x, y, w, h) for x, y, w, h in raw_boxes if w >= MIN_FACE_PX and h >= MIN_FACE_PX]
            tracks = tracker.update(raw_boxes)

            batch_items = []
            for fid, box, buf in tracks:
                x, y, w, h = box
                blob = preprocess_face(frame, x, y, w, h, img_size)
                if blob is not None:
                    batch_items.append((fid, box, buf, blob))

            if batch_items:
                blobs   = [b[3] for b in batch_items]
                results = batch_predict(model, blobs)

                for (fid, box, buf, _), (idx, _, raw_probs) in zip(batch_items, results):
                    s_idx, conf = smooth_prediction(buf, raw_probs)
                    
                    # Logika Threshold N -> Netral
                    if conf >= conf_thr:
                        emotion = EMOTIONS[s_idx]
                    else:
                        emotion = "Netral"
                    
                    tracker.set_emotion(fid, emotion, conf)
                    # Simpan data: (emosi, confidence, timestamp)
                    face_data.setdefault(fid, []).append((emotion, conf, ts_sec))

        # Anotasi & Penulisan Frame
        for fid, (x, y, w, h), emotion, conf in tracker.all_active():
            if emotion is None: continue
            draw_box(frame, x, y, w, h, fid, emotion, conf * 100)

        out_frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA) if output_res else frame
        writer.write(out_frame)

        frame_idx += 1
        if frame_idx % 15 == 0:
            progress_cb(min(frame_idx / max(total_frames, 1), 1.0))

    cap.release()
    writer.release()

    # ── CSV rows ──
    csv_rows = []
    for fid, records in sorted(face_data.items()):
        if not records: continue
        
        segments = []
        # records format: (emotion, confidence, timestamp)
        seg_em, seg_start = records[0][0], records[0][2]
        seg_confs, seg_recs = [records[0][1]], [records[0]]

        for em, cf, ts in records[1:]:
            if em == seg_em:
                seg_confs.append(cf)
                seg_recs.append((em, cf, ts))
            else:
                # Tutup segmen: (emosi, start, end, list_conf, list_records)
                segments.append((seg_em, seg_start, seg_recs[-1][2], seg_confs, seg_recs))
                seg_em, seg_start = em, ts
                seg_confs, seg_recs = [cf], [(em, cf, ts)]
        
        # Tambah segmen terakhir
        segments.append((seg_em, seg_start, seg_recs[-1][2], seg_confs, seg_recs))

        for s_em, t_start, t_end, confs, recs in segments:
            # Cari index puncak berdasarkan confidence di dalam record segmen ini
            peak_idx = int(np.argmax([r[1] for r in recs]))
            t_puncak = recs[peak_idx][2] # Timestamp asli saat puncak terjadi
            val_puncak = max(confs) * 100
            
            csv_rows.append({
                "face_id":         fid,
                "dari":            fmt_time(t_start),
                "sampai":          fmt_time(t_end),
                "durasi_dtk":      round(t_end - t_start, 3),
                "emosi":           s_em,
                "conf_rata_pct":   round(float(np.mean(confs)) * 100, 1),
                "conf_puncak_pct": round(val_puncak, 1),
                "waktu_puncak":    fmt_time(t_puncak),
                "n_frame":         len(recs),
                "event":           "puncak" if val_puncak >= peak_thr else "",
            })

    all_emotions = [r[0] for recs in face_data.values() for r in recs]
    summary = {
        "total_wajah":   len(face_data),
        "total_frame":   frame_idx,
        "emosi_dominan": Counter(all_emotions).most_common(1)[0][0]
                         if all_emotions else "-",
        "distribusi":    dict(Counter(all_emotions)),
    }
    return csv_rows, summary, (out_w, out_h)


def _fit_resolution(orig_w, orig_h, target_wh):
    """Scale down menjaga aspek rasio, tidak pernah upscale."""
    tw, th = target_wh
    scale  = min(tw / orig_w, th / orig_h, 1.0)   # max scale = 1 (tidak upscale)
    nw     = max(2, int(orig_w * scale) & ~1)      # bulatkan ke genap (codec)
    nh     = max(2, int(orig_h * scale) & ~1)
    return nw, nh


# ─────────────────────────────────────────────
#  HELPER CSV
# ─────────────────────────────────────────────
def rows_to_csv_bytes(rows):
    if not rows:
        return b""
    buf    = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


# ─────────────────────────────────────────────
#  STREAMLIT UI
# ─────────────────────────────────────────────
st.set_page_config(page_title="Emotion Analyzer", page_icon="🎭", layout="wide")
st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 700; }
.stDownloadButton > button { width:100%; border-radius:8px;
    font-weight:600; padding:0.55rem 1rem; }
</style>
""", unsafe_allow_html=True)

st.title("🎭 Emotion Analyzer · CPU Edition")
st.caption("YuNet + mini-Xception + IoU tracker · output 8 fps · hemat RAM")

# ── Sidebar ──
with st.sidebar:
    st.header("Pengaturan")

    st.subheader("⚡ Performa")
    skip_n        = st.slider("Proses tiap N frame", 1, 15, DEFAULT_SKIP,
                               help="3–5 = keseimbangan baik di CPU")
    smooth_w      = st.slider("Smoothing window (frame)", 1, 15, DEFAULT_SMOOTH)
    conf_thr_pct  = st.slider("Min. confidence emosi (%)", 10, 90,
                               int(DEFAULT_CONF * 100))
    face_conf_pct = st.slider("Min. confidence wajah (%)", 40, 95,
                               int(DEFAULT_FACE_CONF * 100))
    peak_thr      = st.slider("Threshold 'puncak' (%)", 50, 99, PEAK_THRESHOLD_PCT)

    st.divider()
    st.subheader("🖼️ Resolusi Deteksi")
    detect_res_label = st.selectbox(
        "Downscale frame sebelum deteksi",
        list(DETECT_RES_OPTIONS.keys()),
        index=0,   # default: 240p
        help="Lebih kecil = lebih cepat. Koordinat wajah otomatis diskalakan balik.",
    )
    detect_res = DETECT_RES_OPTIONS[detect_res_label]

    st.divider()
    st.subheader("💾 Resolusi Video Output")
    output_res_label = st.selectbox(
        "Resolusi video anotasi yang disimpan",
        list(OUTPUT_RES_OPTIONS.keys()),
        index=1,   # default: 360p
        help="Tidak mempengaruhi akurasi. Hanya ukuran file output.",
    )
    output_res = OUTPUT_RES_OPTIONS[output_res_label]

    st.divider()
    st.info(f"**Output FPS:** {OUTPUT_FPS} fps (dikunci)\n\n"
            "**Tips CPU:**\n"
            "- Deteksi 240p + skip 4–5 → ~3× lebih cepat\n"
            "- Output 360p → file ~60% lebih kecil dari 720p\n"
            "- Smoothing 5–9 untuk emosi stabil")

# ── Load model ──
model, IMG_SIZE = load_emotion_model()
if model is None:
    st.stop()

# ── Init detector ──
face_conf = face_conf_pct / 100
if ("detector" not in st.session_state
        or st.session_state.get("det_conf") != face_conf):
    with st.spinner("Inisialisasi face detector..."):
        st.session_state.detector = FaceDetector(min_conf=face_conf)
        st.session_state.det_conf = face_conf
detector = st.session_state.detector

backend_label = {
    "yunet": "YuNet ✓ — terbaik untuk CPU",
    "dnn":   "OpenCV DNN SSD",
    "haar":  "Haar Cascade (fallback)",
}.get(detector.backend, detector.backend)
st.sidebar.info(f"Detektor: **{backend_label}**\nModel input: **{IMG_SIZE}×{IMG_SIZE}**")

# backend_label = {
#     "retinaface": "RetinaFace R18 (ONNX)",
# }.get(detector.backend, detector.backend)

# ── Upload ──
uploaded = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])

# Tambahkan ini tepat setelah baris uploaded_file = st.sidebar.file_uploader(...)
# if uploaded:
#     # Reset memori jika user ganti video baru
#     if 'hasil_analisis' in st.session_state:
#         for key in list(st.session_state.keys()):
#             if key.startswith('res_'):
#                 del st.session_state[key]
#         del st.session_state['hasil_analisis']


# if uploaded is None:
#     st.session_state.pop("video_path", None)
#     st.info("Upload video untuk memulai.")
#     st.stop()

if uploaded:
    # Cek apakah file yang diupload berbeda dengan yang sebelumnya dianalisis
    current_file_id = f"{uploaded.name}_{uploaded.size}"
    
    if st.session_state.get('last_uploaded_id') != current_file_id:
        # Hapus memori hanya jika FILE BERBEDA
        for key in list(st.session_state.keys()):
            if key.startswith('res_'):
                del st.session_state[key]
        st.session_state.pop('hasil_analisis', None)
        
        # Simpan ID file baru sebagai acuan
        st.session_state['last_uploaded_id'] = current_file_id

if uploaded is None:
    # Bersihkan semuanya jika file dihapus dari uploader
    for key in ['video_path', 'hasil_analisis', 'last_uploaded_id']:
        st.session_state.pop(key, None)
    st.info("Upload video untuk memulai.")
    st.stop()


file_key = f"{uploaded.name}_{uploaded.size}"
if st.session_state.get("video_key") != file_key:
    old_path = st.session_state.get("video_path")
    if old_path and os.path.exists(old_path):
        try:
            os.unlink(old_path)
        except Exception:
            pass
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4",
                                        dir=tempfile.gettempdir())
    CHUNK = 8 * 1024 * 1024
    while True:
        chunk = uploaded.read(CHUNK)
        if not chunk:
            break
        tfile.write(chunk)
    tfile.flush()
    tfile.close()
    st.session_state["video_path"] = tfile.name
    st.session_state["video_key"]  = file_key

video_path = st.session_state["video_path"]

cap_info  = cv2.VideoCapture(video_path)
fps_vid   = cap_info.get(cv2.CAP_PROP_FPS) or 25.0
total_f   = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
vid_w     = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
vid_h     = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap_info.release()

# Hitung resolusi efektif setelah downscale
if detect_res:
    eff_det_w, eff_det_h = _fit_resolution(vid_w, vid_h, detect_res)
    det_info = f"{eff_det_w}×{eff_det_h}"
else:
    det_info = f"{vid_w}×{vid_h} (asli)"

if output_res:
    eff_out_w, eff_out_h = _fit_resolution(vid_w, vid_h, output_res)
    out_info = f"{eff_out_w}×{eff_out_h}"
else:
    out_info = f"{vid_w}×{vid_h} (asli)"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Resolusi asli",      f"{vid_w}×{vid_h}")
c2.metric("FPS video",          f"{fps_vid:.1f}")
c3.metric("Durasi",             f"{total_f/max(fps_vid,1):.1f} dtk")
c4.metric("Total frame",        total_f)

c5, c6, c7 = st.columns(3)
c5.metric("Resolusi deteksi",   det_info)
c6.metric("Resolusi output",    out_info)
c7.metric("FPS output",         f"{OUTPUT_FPS} fps")

est_sec = (total_f / skip_n) * 0.012   # 240p ~2× lebih cepat dari 480p
st.caption(f"Estimasi waktu: **~{est_sec:.0f} dtk** "
           f"({total_f//skip_n} frame diproses, skip={skip_n}, "
           f"deteksi {det_info})")


# button

# if st.button("▶ Mulai Analisis", type="primary", use_container_width=True):
#     prog = st.progress(0.0, text="Menganalisis...")
#     t0   = time.time()

#     # Siapkan file output sementara di disk
#     tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4",
#                                           dir=tempfile.gettempdir())
#     tmp_out.close()

#     csv_rows, summary, (out_w, out_h) = process_video(
#         video_path  = video_path,
#         model       = model,
#         img_size    = IMG_SIZE,
#         detector    = detector,
#         fps_video   = fps_vid,
#         skip_n      = skip_n,
#         smooth_w    = smooth_w,
#         conf_thr    = conf_thr_pct / 100,
#         peak_thr    = peak_thr,
#         progress_cb = lambda v: prog.progress(
#             v, text=f"Menganalisis... {v*100:.0f}%"),
#         out_path    = tmp_out.name,
#         detect_res  = detect_res,
#         output_res  = output_res,
#     )
#     elapsed = time.time() - t0
#     prog.progress(1.0, text="Selesai!")

#     st.success(
#         f"Selesai dalam **{elapsed:.1f} dtk** · "
#         f"{total_f/elapsed:.1f} fps proses"
#     )

#     # Ringkasan
#     st.subheader("Ringkasan")
#     m1, m2, m3 = st.columns(3)
#     m1.metric("Wajah terdeteksi", summary["total_wajah"])
#     m2.metric("Emosi dominan",    summary["emosi_dominan"])
#     m3.metric("Frame diproses",   summary["total_frame"])
#     if summary["distribusi"]:
#         st.bar_chart(summary["distribusi"])

#     # Tabel + download CSV
#     if csv_rows:
#         st.subheader("Data Emosi")
#         import pandas as pd
#         st.dataframe(pd.DataFrame(csv_rows), use_container_width=True, height=300)
#         st.download_button("⬇ Download data.csv",
#                            data=rows_to_csv_bytes(csv_rows),
#                            file_name="data.csv", mime="text/csv",
#                            use_container_width=True)
#     else:
#         st.warning("Tidak ada wajah terdeteksi. Coba turunkan threshold wajah.")

#     # Video anotasi — baca dari disk lalu hapus file sementara
#     if os.path.exists(tmp_out.name) and os.path.getsize(tmp_out.name) > 0:
#         st.subheader("Video Anotasi")
#         with open(tmp_out.name, "rb") as fh:
#             vid_bytes = fh.read()
#         try:
#             os.unlink(tmp_out.name)
#         except Exception:
#             pass

#         file_size_mb = len(vid_bytes) / 1024 / 1024
#         st.download_button(
#             f"⬇ Download video_annotated.mp4  ({file_size_mb:.1f} MB · "
#             f"{out_w}×{out_h} · {OUTPUT_FPS} fps)",
#             data=vid_bytes,
#             file_name="video_annotated.mp4",
#             mime="video/mp4",
#             use_container_width=True,
#         )
#         # Preview frame tengah
#         cap_prev = cv2.VideoCapture(video_path)
#         cap_prev.set(cv2.CAP_PROP_POS_FRAMES, total_f // 2)
#         ret_p, mid = cap_prev.read()
#         cap_prev.release()
#         if ret_p:
#             if output_res is not None:
#                 mid = cv2.resize(mid, (out_w, out_h), interpolation=cv2.INTER_AREA)
#             st.image(cv2.cvtColor(mid, cv2.COLOR_BGR2RGB),
#                      caption=f"Preview – frame tengah ({out_w}×{out_h})",
#                      use_container_width=True)
#     else:
#         st.warning("Video output tidak dapat dibuat.")

if st.button("▶ Mulai Analisis", type="primary", use_container_width=True):
    prog = st.progress(0.0, text="Menganalisis...")
    t0   = time.time()

    # Siapkan file output sementara di disk
    tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4",
                                          dir=tempfile.gettempdir())
    tmp_out.close()

    csv_rows, summary, (out_w, out_h) = process_video(
        video_path  = video_path,
        model       = model,
        img_size    = IMG_SIZE,
        detector    = detector,
        fps_video   = fps_vid,
        skip_n      = skip_n,
        smooth_w    = smooth_w,
        conf_thr    = conf_thr_pct / 100,
        peak_thr    = peak_thr,
        progress_cb = lambda v: prog.progress(
            v, text=f"Menganalisis... {v*100:.0f}%"),
        out_path    = tmp_out.name,
        detect_res  = detect_res,
        output_res  = output_res,
    )
    elapsed = time.time() - t0
    prog.progress(1.0, text="Selesai!")

    # SIMPAN SEMUA HASIL KE SESSION STATE
    st.session_state.res_summary = summary
    st.session_state.res_elapsed = elapsed
    st.session_state.res_total_f = total_f
    st.session_state.res_out_w = out_w
    st.session_state.res_out_h = out_h

    if csv_rows:
        st.session_state.res_csv_data = rows_to_csv_bytes(csv_rows)
        import pandas as pd
        st.session_state.res_csv_df = pd.DataFrame(csv_rows)

    if os.path.exists(tmp_out.name) and os.path.getsize(tmp_out.name) > 0:
        with open(tmp_out.name, "rb") as fh:
            st.session_state.res_vid_bytes = fh.read()
        try:
            os.unlink(tmp_out.name)
        except: pass
    
    st.session_state.hasil_analisis = True
    st.rerun() # Refresh agar tombol muncul di luar blok button

# --- TAMPILAN HASIL (DI LUAR BLOK BUTTON) ---
if st.session_state.get('hasil_analisis'):
    summary = st.session_state.res_summary
    elapsed = st.session_state.res_elapsed
    total_f = st.session_state.res_total_f
    out_w   = st.session_state.res_out_w
    out_h   = st.session_state.res_out_h

    st.success(f"Selesai dalam **{elapsed:.1f} dtk** · {total_f/elapsed:.1f} fps proses")

    # Ringkasan
    st.subheader("Ringkasan")
    m1, m2, m3 = st.columns(3)
    m1.metric("Wajah terdeteksi", summary["total_wajah"])
    m2.metric("Emosi dominan",    summary["emosi_dominan"])
    m3.metric("Frame diproses",   summary["total_frame"])
    
    if summary["distribusi"]:
        st.bar_chart(summary["distribusi"])

    # Download Section
    st.divider()
    col_csv, col_vid = st.columns(2)

    with col_csv:
        if 'res_csv_df' in st.session_state:
            st.subheader("Data Emosi")
            st.dataframe(st.session_state.res_csv_df, use_container_width=True, height=250)
            st.download_button("⬇ Download data.csv",
                               data=st.session_state.res_csv_data,
                               file_name="data_emosi.csv", mime="text/csv",
                               use_container_width=True, key="dl_csv")
        else:
            st.warning("Tidak ada wajah terdeteksi.")

    with col_vid:
        if 'res_vid_bytes' in st.session_state:
            st.subheader("Video Anotasi")
            file_size_mb = len(st.session_state.res_vid_bytes) / 1024 / 1024
            st.download_button(
                f"⬇ Download Video ({file_size_mb:.1f} MB)",
                data=st.session_state.res_vid_bytes,
                file_name="video_annotated.mp4",
                mime="video/mp4",
                use_container_width=True, key="dl_vid"
            )
            st.info(f"Resolusi: {out_w}×{out_h} | FPS: {OUTPUT_FPS}")
