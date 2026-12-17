import os
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "fflags;nobuffer|flags;low_delay|user_agent;Mozilla/5.0",
)

import math
import time
import threading
import importlib
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from dataclasses import dataclass, field
from collections import deque

try:
    cv2 = importlib.import_module("cv2")
except ImportError as exc:
    raise ImportError(
        "OpenCV tidak terpasang pada interpreter Python yang digunakan. "
        "Pasang dengan: py -m pip install opencv-python"
    ) from exc

try:
    np = importlib.import_module("numpy")
except ImportError as exc:
    raise ImportError(
        "NumPy tidak terpasang pada interpreter Python yang digunakan. "
        "Pasang dengan: py -m pip install numpy"
    ) from exc

try:
    torch = importlib.import_module("torch")
except ImportError as exc:
    raise ImportError(
        "PyTorch tidak terpasang pada interpreter Python yang digunakan. "
        "Pasang dengan: py -m pip install torch"
    ) from exc

try:
    Image = importlib.import_module("PIL.Image")
    ImageTk = importlib.import_module("PIL.ImageTk")
except ImportError as exc:
    raise ImportError(
        "Pillow tidak terpasang pada interpreter Python yang digunakan. "
        "Pasang dengan: py -m pip install Pillow"
    ) from exc

try:
    YOLO = importlib.import_module("ultralytics").YOLO
except ImportError as exc:
    raise ImportError(
        "Ultralytics tidak terpasang pada interpreter Python yang digunakan. "
        "Pasang dengan: py -m pip install ultralytics"
    ) from exc

DEFAULT_SOURCES = {
    "FE Unud": "https://atcs.denpasarkota.go.id/stream/A019FEUNUDPTZ/index.m3u8",
    "Puputan": "https://atcs.denpasarkota.go.id/stream/A017PUPUTANPTZ/index.m3u8",
    "Nusa Indah": "https://atcs.denpasarkota.go.id/stream/A048NUSAINDAHPTZ/stream.m3u8",
    "Kapten Japa": "https://atcs.denpasarkota.go.id/stream/A014KAPTENJAPAPTZ/stream.m3u8",
    "Pulau Galang": "https://atcs.denpasarkota.go.id/stream/A028PULAUGALANGPTZ/index.m3u8",
    "Gunung Agung": "https://atcs.denpasarkota.go.id/stream/A001GUNUNGAGUNGPTZ/stream.m3u8",
    "Gunung Salak": "https://atcs.denpasarkota.go.id/stream/A003GUNUNGSALAKPTZ/stream.m3u8",
    "Sidakarya": "https://atcs.denpasarkota.go.id/stream/A013SIDAKARYAPTZ/stream.m3u8",
    "Permata Hijau": "https://atcs.denpasarkota.go.id/stream/A010PERMATAHIJAUPTZ/index.m3u8",
    "Sedap Malam": "https://atcs.denpasarkota.go.id/stream/A042SEDAPMALAMPTZ/stream.m3u8",
    "Batu": "https://stream.batukota.go.id/WebRTCApp/streams/csC0gk1uL2aCzbWM1710472601306.m3u8",
    "Jakarta1": "https://dki-jkt.balitower.co.id:7028/502160_JKP_POLDA_JL.-GERBANG-PEMUDA-C03_CCTV-02/index.m3u8",
    "Jakarta2": "https://dki-jkt.balitower.co.id:7028/502540_JKB_SATPOL-PP_SIMPANG-JL.-LETJEN.-S.-PARMAN-C02_CCTV-02/tracks-v1/mono.ts.m3u8",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = {
    "stls": {
        "pt": os.path.join(BASE_DIR, "stls.pt"),
        "openvino": [
            os.path.join(BASE_DIR, "stls_openvino_model"),
        ],
    },
    "stln": {
        "pt": os.path.join(BASE_DIR, "stln.pt"),
        "openvino": [
            os.path.join(BASE_DIR, "stln_openvino_model"),
        ],
    },
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

VEHICLE_CLASSES = {0: "Bus", 1: "Mobil", 2: "Motor", 3: "Truk"}
CLASS_ALIAS = {
    "bus": 0, "buses": 0,
    "car": 1, "cars": 1, "mobil": 1,
    "motorcycle": 2, "motorcycles": 2, "motorbike": 2, "motor": 2, "sepeda motor": 2,
    "truck": 3, "trucks": 3, "lorry": 3, "truk": 3,
}
PCE = {0: 2.0, 1: 1.0, 2: 0.4, 3: 2.5}

CONFIDENCE = 0.28
CLASS_CONF = {0: 0.32, 1: 0.30, 2: 0.25, 3: 0.32}
NMS_IOU = 0.45
INFERENCE_INTERVAL = 0.08
FRAME_MAX_WIDTH = 1280
STALE_SECONDS = 6.0
TRACK_MAX_AGE = 1.0

MIN_GREEN = 7.0
MAX_GREEN = 45.0
YELLOW_TIME = 3.0
ALL_RED_TIME = 2.0
STARVATION_TIME = 60.0
EMPTY_CUTOFF_DELAY = 2.5
SECONDS_PER_PCE = 1.6


def is_image_file(path):
    return (
        isinstance(path, str)
        and os.path.isfile(path)
        and os.path.splitext(path)[1].lower() in IMAGE_EXTS
    )


def ensure_openvino_export(pt_path, ov_dir, imgsz=640):
    if os.path.isdir(ov_dir) and any(f.endswith(".xml") for f in os.listdir(ov_dir)):
        return ov_dir
    if not os.path.isfile(pt_path):
        return None
    try:
        importlib.import_module("openvino")
    except ImportError:
        return None

    exporter = YOLO(pt_path)
    exported = exporter.export(format="openvino", imgsz=imgsz)
    exported_path = str(exported)
    if os.path.isdir(exported_path) and os.path.abspath(exported_path) != os.path.abspath(ov_dir):
        if os.path.exists(ov_dir):
            import shutil
            shutil.rmtree(ov_dir, ignore_errors=True)
        os.replace(exported_path, ov_dir)
    return ov_dir if os.path.isdir(ov_dir) else None


class StreamReader(threading.Thread):
    def __init__(self, source):
        super().__init__(daemon=True)
        self.source = int(source) if str(source).strip().isdigit() else source
        self.lock = threading.Lock()
        self.frame = None
        self.timestamp = 0.0
        self.error = "Menghubungkan..."
        self.stop_event = threading.Event()

    def _resize_frame(self, frame):
        h, w = frame.shape[:2]
        if w > FRAME_MAX_WIDTH:
            scale = FRAME_MAX_WIDTH / w
            frame = cv2.resize(frame, (FRAME_MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
        return frame

    def run(self):
        if is_image_file(self.source):
            img = cv2.imread(self.source)
            if img is None:
                self.error = "Foto tidak dapat dibuka"
                return
            img = self._resize_frame(img)
            while not self.stop_event.is_set():
                with self.lock:
                    self.frame = img
                    self.timestamp = time.time()
                    self.error = ""
                self.stop_event.wait(0.25)
            return

        cap = None
        next_frame_at = 0.0
        frame_interval = 1.0 / 25.0
        is_file = isinstance(self.source, str) and os.path.isfile(self.source)

        while not self.stop_event.is_set():
            if cap is None:
                backend = cv2.CAP_ANY if isinstance(self.source, int) else cv2.CAP_FFMPEG
                cap = cv2.VideoCapture(self.source, backend)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass

                if not cap.isOpened():
                    self.error = "Sumber tidak dapat dibuka"
                    cap.release()
                    cap = None
                    self.stop_event.wait(2.0)
                    continue

                if is_file:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    fps = fps if 1 <= fps <= 120 else 25.0
                    frame_interval = 1.0 / fps
                    next_frame_at = time.monotonic()

            if is_file:
                wait = next_frame_at - time.monotonic()
                if wait > 0 and self.stop_event.wait(wait):
                    break

            started = time.monotonic()
            ok, frame = cap.read()

            if is_file and ok:
                next_frame_at = max(next_frame_at + frame_interval, started + frame_interval * 0.15)

            if not ok or frame is None:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    next_frame_at = time.monotonic()
                    self.stop_event.wait(0.03)
                    continue

                self.error = "Stream terputus, menyambungkan ulang..."
                cap.release()
                cap = None
                self.stop_event.wait(1.0)
                continue

            frame = self._resize_frame(frame)

            with self.lock:
                self.frame = frame
                self.timestamp = time.time()
                self.error = ""

        if cap is not None:
            cap.release()

    def latest(self):
        with self.lock:
            return self.frame, self.timestamp, self.error

    def stop(self):
        self.stop_event.set()


@dataclass
class VehicleTrack:
    track_id: int
    box: tuple
    cls: int
    confidence: float
    center: tuple
    last_seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=8))
    direction: str = "Terdeteksi"
    speed: float = 0.0
    class_history: deque = field(default_factory=lambda: deque(maxlen=7))


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def extrapolate_box(track, now, shape):
    if len(track.history) < 2:
        return track.box
    prev, curr = track.history[-2], track.history[-1]
    dt = curr[0] - prev[0]
    if dt < 0.05:
        return track.box

    gap = max(0.0, min(0.9, now - track.last_seen))
    dx = max(-120.0, min(120.0, ((curr[1] - prev[1]) / dt) * gap))
    dy = max(-120.0, min(120.0, ((curr[2] - prev[2]) / dt) * gap))
    h, w = shape[:2]
    x1, y1, x2, y2 = track.box
    return (
        max(0.0, min(float(w), x1 + dx)),
        max(0.0, min(float(h), y1 + dy)),
        max(0.0, min(float(w), x2 + dx)),
        max(0.0, min(float(h), y2 + dy)),
    )


def point_in_poly(polygon, pt):
    poly = np.asarray(polygon, dtype=np.float32)
    return cv2.pointPolygonTest(poly, pt, False) >= 0


class CameraUnit:
    def __init__(self, index, source):
        self.index = index
        self.source = source
        self.reader = StreamReader(source)
        self.reader.start()
        self.lock = threading.Lock()
        self.tracks = {}
        self.next_id = 1
        self.smoothed_pce = 0.0
        self.last_snapshot = time.time()

        self.direction_points = []
        self.direction_vector = None
        self.direction_calibrating = False
        self.roi_points = []
        self.roi_polygon = None
        self.roi_calibrating = False

    def change_source(self, source):
        self.reader.stop()
        self.source = int(source) if str(source).strip().isdigit() else source
        self.reader = StreamReader(source)
        self.reader.start()
        with self.lock:
            self.tracks.clear()
            self.smoothed_pce = 0.0
            self.roi_points.clear()
            self.roi_polygon = None
            self.roi_calibrating = False
        self.direction_points.clear()
        self.direction_vector = None
        self.direction_calibrating = False

    def clear_tracks(self):
        with self.lock:
            self.tracks.clear()
            self.smoothed_pce = 0.0

    def set_direction_line(self, points):
        p0, p1 = points
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 0.01:
            return False
        self.direction_points = list(points)
        self.direction_vector = (dx / length, dy / length)
        self.direction_calibrating = False
        with self.lock:
            for t in self.tracks.values():
                t.direction = "Terdeteksi"
        return True

    def _resolve_class(self, label, cls_id):
        norm = " ".join(label.lower().replace("_", " ").replace("-", " ").split())
        if norm in CLASS_ALIAS:
            return CLASS_ALIAS[norm]
        for key, val in CLASS_ALIAS.items():
            if key in norm:
                return val
        return cls_id if cls_id in VEHICLE_CLASSES else None

    def update_detections(self, raw_preds, frame_shape, now, roi_polygon=None, offset=(0, 0)):
        h, w = frame_shape[:2]
        detections = []

        for item in raw_preds:
            cls = self._resolve_class(item["class"], item["class_id"])
            conf = item["confidence"]
            if cls is None or conf < CLASS_CONF.get(cls, CONFIDENCE):
                continue

            x1 = max(0.0, item["x1"] + offset[0])
            y1 = max(0.0, item["y1"] + offset[1])
            x2 = min(float(w), item["x2"] + offset[0])
            y2 = min(float(h), item["y2"] + offset[1])
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue

            foot = ((x1 + x2) / (2.0 * max(1, w)), y2 / max(1, h))
            if roi_polygon is not None and not point_in_poly(roi_polygon, foot):
                continue

            cand = {
                "box": (x1, y1, x2, y2),
                "cls": cls,
                "conf": conf,
                "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            }
            merged = False
            for saved in detections:
                if saved["cls"] == cls and box_iou(saved["box"], cand["box"]) >= 0.65:
                    merged = True
                    if conf > saved["conf"]:
                        saved.update(cand)
                    break
            if not merged:
                detections.append(cand)

        with self.lock:
            old_tracks = [t for t in self.tracks.values() if now - t.last_seen <= TRACK_MAX_AGE]
            candidates = []
            scale = max(w, h)

            for di, det in enumerate(detections):
                for trk in old_tracks:
                    age = now - trk.last_seen
                    if len(trk.history) >= 2:
                        p0, p1 = trk.history[-2], trk.history[-1]
                        dt = max(0.001, p1[0] - p0[0])
                        pred_c = (
                            trk.center[0] + ((p1[1] - p0[1]) / dt) * min(age, 1.2),
                            trk.center[1] + ((p1[2] - p0[2]) / dt) * min(age, 1.2),
                        )
                    else:
                        pred_c = trk.center

                    dist = math.dist(det["center"], pred_c)
                    iou = box_iou(det["box"], trk.box)
                    diag = math.hypot(trk.box[2] - trk.box[0], trk.box[3] - trk.box[1])
                    gate = max(22.0, diag * 0.70 + trk.speed * scale * min(age, 0.6))

                    if (trk.cls != det["cls"] and iou < 0.30) or (dist > gate and iou < 0.15):
                        continue

                    cost = 0.62 * min(2.0, dist / max(1.0, gate)) + 0.38 * (1.0 - iou)
                    if trk.cls != det["cls"]:
                        cost += 0.22
                    candidates.append((cost, di, trk.track_id))

            candidates.sort(key=lambda x: x[0])
            used_d, used_t = set(), set()

            for cost, di, tid in candidates:
                if di in used_d or tid in used_t or cost > 1.35:
                    continue
                det = detections[di]
                trk = self.tracks[tid]
                trk.box = det["box"]
                trk.class_history.append((det["cls"], det["conf"]))

                scores = {}
                for cid, cval in trk.class_history:
                    scores[cid] = scores.get(cid, 0.0) + cval
                trk.cls = max(scores, key=scores.get)

                trk.center = det["center"]
                trk.confidence = det["conf"]
                trk.last_seen = now
                trk.history.append((now, *det["center"]))
                self._update_direction(trk, w, h)
                used_d.add(di)
                used_t.add(tid)

            for di, det in enumerate(detections):
                if di in used_d:
                    continue
                trk = VehicleTrack(self.next_id, det["box"], det["cls"], det["conf"], det["center"], now)
                trk.history.append((now, *det["center"]))
                trk.class_history.append((det["cls"], det["conf"]))
                self.tracks[self.next_id] = trk
                self.next_id += 1

            self.tracks = {tid: t for tid, t in self.tracks.items() if now - t.last_seen <= TRACK_MAX_AGE}

    def _update_direction(self, track, width, height):
        if len(track.history) < 3 or self.direction_vector is None:
            return
        first = track.history[max(0, len(track.history) - 5)]
        last = track.history[-1]
        elapsed = last[0] - first[0]
        if elapsed < 0.15:
            return

        dx = (last[1] - first[1]) / max(1, width)
        dy = (last[2] - first[2]) / max(1, height)
        vx, vy = self.direction_vector
        proj = (dx * vx + dy * vy) / elapsed
        track.speed = math.hypot(dx, dy) / elapsed

        if proj > 0.008:
            track.direction = "Mendekat"
        elif proj < -0.008:
            track.direction = "Menjauh"
        else:
            track.direction = "Terdeteksi"

    def snapshot(self, now):
        frame, stamp, err = self.reader.latest()
        online = frame is not None and (now - stamp) <= STALE_SECONDS

        with self.lock:
            active_tracks = [t for t in self.tracks.values() if now - t.last_seen <= TRACK_MAX_AGE]
            fh = frame.shape[0] if frame is not None else 1
            fw = frame.shape[1] if frame is not None else 1

            roi_tracks = []
            for t in active_tracks:
                foot = (((t.box[0] + t.box[2]) / 2.0) / max(1, fw), t.box[3] / max(1, fh))
                if self.roi_polygon is None or point_in_poly(self.roi_polygon, foot):
                    roi_tracks.append(t)

            if self.direction_vector is not None:
                demand_tracks = [t for t in roi_tracks if t.direction != "Menjauh"]
            else:
                demand_tracks = roi_tracks

            raw_pce = sum(PCE[t.cls] for t in demand_tracks)
            dt = max(0.01, min(0.5, now - self.last_snapshot))
            alpha = 1.0 - math.exp(-dt / 1.0)
            self.smoothed_pce += alpha * (raw_pce - self.smoothed_pce)
            if raw_pce == 0 and self.smoothed_pce < 0.15:
                self.smoothed_pce = 0.0
            self.last_snapshot = now

            return {
                "frame": frame,
                "online": online,
                "error": err,
                "count": len(demand_tracks),
                "pce": self.smoothed_pce,
                "roi_polygon": list(self.roi_polygon) if self.roi_polygon else None,
                "roi_calibrating": self.roi_calibrating,
                "roi_points": list(self.roi_points),
                "direction_points": list(self.direction_points),
                "direction_calibrating": self.direction_calibrating,
            }

    def stop(self):
        self.reader.stop()


class JunctionController:
    """
    Pengatur lampu dengan antrean round-robin dinamis.

    Fase yang tidak memiliki kendaraan dilewati. Fase tersebut otomatis
    masuk kembali ke antrean ketika kendaraan terdeteksi.
    """

    DEMAND_THRESHOLD = 0.2

    def __init__(self, cameras, phase_mode="2 jalur"):
        self.n = len(cameras)
        self.phase_mode = phase_mode
        self.phases = self._build_phases()
        self.phase = "ALL_RED"
        self.active_pair = ()
        self.phase_started = time.time()
        self.green_started = 0.0
        self.green_duration = MIN_GREEN

        # Indeks fase terakhir yang dilayani. Pemilihan berikutnya dimulai
        # dari fase setelah indeks ini, sehingga giliran berputar dengan adil.
        self.last_pair_idx = -1
        self.empty_since = None

    def _build_phases(self):
        if self.phase_mode == "1 jalur":
            return tuple((i,) for i in range(self.n))

        # Mode 2 jalur: jalur bernomor ganjil/genap berjalan berpasangan.
        p1 = tuple(range(0, self.n, 2))
        p2 = tuple(range(1, self.n, 2))
        return tuple(p for p in (p1, p2) if p)

    def set_phase_mode(self, mode):
        if mode == self.phase_mode:
            return

        self.phase_mode = mode
        self.phases = self._build_phases()
        self.phase = "ALL_RED"
        self.active_pair = ()
        self.phase_started = time.time()
        self.empty_since = None
        self.last_pair_idx = -1

    def _demand(self, pair, states):
        return sum(
            max(0.0, states[i]["pce"])
            for i in pair
            if i < len(states) and states[i]["online"]
        )

    def _phase_has_queue(self, pair, states):
        # Kamera harus online dan benar-benar memiliki kendaraan.
        return self._demand(pair, states) >= self.DEMAND_THRESHOLD

    def _next_phase(self, states, now):
        if not self.phases:
            return None, ()

        # Periksa fase secara melingkar mulai dari fase setelah giliran
        # terakhir. Fase kosong dilewati tanpa menghapusnya dari urutan.
        phase_count = len(self.phases)
        for step in range(1, phase_count + 1):
            idx = (self.last_pair_idx + step) % phase_count
            pair = self.phases[idx]

            if self._phase_has_queue(pair, states):
                self.last_pair_idx = idx
                return idx, pair

        # Tidak ada antrean pada semua jalur.
        return None, ()

    def calculate_green(self, pair, states):
        demand = self._demand(pair, states)
        if demand < self.DEMAND_THRESHOLD:
            return MIN_GREEN

        other_demands = [
            self._demand(other_pair, states)
            for other_pair in self.phases
            if other_pair != pair and self._phase_has_queue(other_pair, states)
        ]
        other_demand = max(other_demands) if other_demands else 0.0

        ratio = demand / max(0.5, demand + other_demand)
        proportional = MIN_GREEN + (MAX_GREEN - MIN_GREEN) * ratio
        load_based = MIN_GREEN + demand * SECONDS_PER_PCE

        return float(np.clip(
            min(proportional, load_based),
            MIN_GREEN,
            MAX_GREEN
        ))

    def remaining(self, now):
        elapsed = max(0.0, now - self.phase_started)

        if self.phase == "GREEN":
            duration = self.green_duration
        elif self.phase == "YELLOW":
            duration = YELLOW_TIME
        else:
            duration = ALL_RED_TIME

        return max(0, int(math.ceil(duration - elapsed)))

    def tick(self, states, now):
        elapsed = now - self.phase_started

        if self.phase == "GREEN":
            current_demand = self._demand(self.active_pair, states)

            # Cek apakah ada fase lain yang benar-benar memiliki antrean.
            other_has_demand = any(
                self._phase_has_queue(pair, states)
                for pair in self.phases
                if pair != self.active_pair
            )

            if current_demand < self.DEMAND_THRESHOLD:
                if self.empty_since is None:
                    self.empty_since = now
            else:
                self.empty_since = None

            empty_long_enough = (
                self.empty_since is not None
                and now - self.empty_since >= EMPTY_CUTOFF_DELAY
            )

            green_elapsed = now - self.green_started

            # Jika jalur aktif kosong dan jalur lain memiliki kendaraan,
            # pindah setelah waktu hijau minimum. Jika tidak ada antrean
            # lain, tetap akhiri fase kosong setelah jeda singkat.
            should_skip_empty = (
                empty_long_enough
                and (
                    other_has_demand
                    or green_elapsed >= MIN_GREEN
                )
            )

            if (
                green_elapsed >= self.green_duration
                or should_skip_empty
            ):
                self.phase = "YELLOW"
                self.phase_started = now
                self.empty_since = None

            return

        if self.phase == "YELLOW" and elapsed >= YELLOW_TIME:
            self.phase = "ALL_RED"
            self.phase_started = now
            return

        if self.phase == "ALL_RED" and elapsed >= ALL_RED_TIME:
            idx, pair = self._next_phase(states, now)

            if idx is None:
                # Semua jalur kosong: tetap merah dan periksa kembali
                # pada tick berikutnya. Kendaraan baru akan masuk antrean.
                self.active_pair = ()
                self.phase_started = now
                return

            self.active_pair = pair
            self.phase = "GREEN"
            self.phase_started = now
            self.green_started = now
            self.empty_since = None
            self.green_duration = self.calculate_green(pair, states)


def fit_canvas(frame, width, height):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if frame is None:
        return canvas
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def draw_traffic_lamp(canvas, phase, active, remaining):
    palette = {"RED": (35, 45, 255), "YELLOW": (0, 235, 255), "GREEN": (40, 235, 40)}
    lit_state = phase if (active and phase in ("GREEN", "YELLOW")) else "RED"

    x, y, w, h = 12, 40, 46, 112
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (43, 47, 53), -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (105, 110, 118), 1, cv2.LINE_AA)

    cx = x + w // 2
    for name, cy in (("RED", y + 20), ("YELLOW", y + 56), ("GREEN", y + 92)):
        cv2.circle(canvas, (cx, cy), 13, (24, 27, 31), -1, cv2.LINE_AA)
        if name == lit_state:
            cv2.circle(canvas, (cx, cy), 13, palette[name], -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 13, (225, 230, 235), 1, cv2.LINE_AA)
            txt = str(remaining)
            sc = 0.34 if len(txt) == 1 else 0.28
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
            cv2.putText(canvas, txt, (cx - tw // 2, cy + th // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            dim = tuple(max(18, int(c * 0.22)) for c in palette[name])
            cv2.circle(canvas, (cx, cy), 12, dim, -1, cv2.LINE_AA)


class SmartTrafficApp:
    def __init__(self, root):
        self.root = root
        root.title("Smart Traffic Light")
        root.geometry("1600x900")
        root.minsize(1120, 700)

        self.running = True
        self.use_cuda = torch.cuda.is_available()
        self.device = 0 if self.use_cuda else "cpu"
        self.infer_size = 640
        self.is_openvino = False
        self.active_model_key = "stls"
        self.load_seq = 0

        self.model = None
        self.model_ready = False
        self.model_lock = threading.Lock()
        self.infer_lock = threading.Lock()
        self.workers_started = False

        self.camera_count = 4
        self.count_var = tk.StringVar(value="4")
        self.phase_mode_var = tk.StringVar(value="2 jalur")
        self.model_var = tk.StringVar(value="stls")
        self.source_vars = []
        self.preview_labels = []
        self.info_vars = []
        self.last_infer = [0.0] * self.camera_count

        self.header_var = tk.StringVar(value="Total Beban: 0.0 PCE  |  Memuat Model...")

        sources = list(DEFAULT_SOURCES.values())
        self.cameras = [CameraUnit(i, sources[i]) for i in range(self.camera_count)]
        self.controller = JunctionController(self.cameras, self.phase_mode_var.get())

        self._setup_ui()
        self._load_model(self.model_var.get())
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(80, self.refresh)

    def _setup_ui(self):
        style = ttk.Style()
        style.configure("Info.TLabel", font=("Segoe UI", 9, "bold"))

        top = ttk.Frame(self.root, padding=(10, 7))
        top.pack(fill="x")
        ttk.Label(top, textvariable=self.header_var, font=("Segoe UI", 10, "bold")).pack(side="right")

        ttk.Label(top, text="Model:").pack(side="left", padx=(0, 4))
        model_combo = ttk.Combobox(
            top,
            textvariable=self.model_var,
            values=("stls", "stln"),
            state="readonly",
            width=4,
        )
        model_combo.pack(side="left")
        model_combo.bind("<<ComboboxSelected>>", self._on_model_change)

        ttk.Label(top, text="Jumlah kamera:").pack(side="left", padx=(16, 4))
        combo = ttk.Combobox(top, textvariable=self.count_var, values=("2", "3", "4"), state="readonly", width=2)
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", self._on_camera_count_change)

        ttk.Label(top, text="Mode fase:").pack(side="left", padx=(16, 4))
        phase_combo = ttk.Combobox(
            top,
            textvariable=self.phase_mode_var,
            values=("2 jalur", "1 jalur"),
            state="readonly",
            width=7,
        )
        phase_combo.pack(side="left")
        phase_combo.bind("<<ComboboxSelected>>", self._on_phase_mode_change)

        self.grid_frame = ttk.Frame(self.root, padding=(5, 2, 5, 5))
        self.grid_frame.pack(fill="both", expand=True)
        self._build_grid()

    def _build_grid(self):
        for w in self.grid_frame.winfo_children():
            w.destroy()
        self.source_vars.clear()
        self.preview_labels.clear()
        self.info_vars.clear()

        cols = 2
        rows = math.ceil(self.camera_count / cols)
        for c in range(4):
            self.grid_frame.columnconfigure(c, weight=0, uniform="")
            self.grid_frame.rowconfigure(c, weight=0, uniform="")
        for c in range(cols):
            self.grid_frame.columnconfigure(c, weight=1, uniform="col")
        for r in range(rows):
            self.grid_frame.rowconfigure(r, weight=1, uniform="row")

        names = list(DEFAULT_SOURCES.keys())
        for i in range(self.camera_count):
            panel = ttk.Frame(self.grid_frame, padding=1, relief="solid")
            panel.grid(row=i // cols, column=i % cols, padx=4, pady=4, sticky="nsew")
            panel.columnconfigure(0, weight=1)
            panel.rowconfigure(0, weight=1)

            preview = ttk.Label(panel, anchor="center", text=f"JALUR {i + 1} - Menghubungkan...")
            preview.grid(row=0, column=0, sticky="nsew")

            bar = ttk.Frame(preview)
            bar.place(x=6, y=6)

            src_var = tk.StringVar(value=names[i])
            src_box = ttk.Combobox(
                bar,
                textvariable=src_var,
                values=names + ["Pilih File"],
                state="readonly",
                width=22,
            )
            src_box.pack(side="left")

            ttk.Button(bar, text="Atur arah", command=lambda idx=i: self._start_direction(idx)).pack(side="left", padx=(4, 0))
            ttk.Button(bar, text="Atur area", command=lambda idx=i: self._start_roi(idx)).pack(side="left", padx=(4, 0))

            def on_select(_, idx=i):
                val = self.source_vars[idx].get()
                if val == "Pilih File":
                    self._pick_media(idx)
                else:
                    self._apply_source(idx)

            src_box.bind("<<ComboboxSelected>>", on_select)
            preview.bind("<Button-1>", lambda e, idx=i: self._on_canvas_click(idx, e))
            preview.bind("<Button-3>", lambda _, idx=i: self._finish_roi(idx))

            info_var = tk.StringVar(value=f"Jalur {i + 1} | 0.0 PCE")
            ttk.Label(preview, textvariable=info_var, style="Info.TLabel").place(relx=1.0, rely=1.0, x=-8, y=-8, anchor="se")

            self.source_vars.append(src_var)
            self.preview_labels.append(preview)
            self.info_vars.append(info_var)

    def _on_phase_mode_change(self, _=None):
        self.controller.set_phase_mode(self.phase_mode_var.get())

    def _on_model_change(self, _=None):
        chosen = self.model_var.get()
        if chosen == self.active_model_key and self.model_ready:
            return
        self._load_model(chosen)

    def _on_camera_count_change(self, _=None):
        new_count = max(2, min(4, int(self.count_var.get())))
        if new_count == self.camera_count:
            return
        for cam in self.cameras:
            cam.stop()

        sources = list(DEFAULT_SOURCES.values())
        self.camera_count = new_count
        self.cameras = [CameraUnit(i, sources[i]) for i in range(new_count)]
        self.controller = JunctionController(self.cameras, self.phase_mode_var.get())
        self.last_infer = [0.0] * new_count
        self._build_grid()

    def _start_direction(self, idx):
        cam = self.cameras[idx]
        cam.direction_points.clear()
        cam.direction_calibrating = True
        self.info_vars[idx].set("Klik titik awal, lalu titik tujuan arah kendaraan")

    def _start_roi(self, idx):
        cam = self.cameras[idx]
        with cam.lock:
            cam.roi_points.clear()
            cam.roi_polygon = None
            cam.roi_calibrating = True
        self.info_vars[idx].set("Klik titik area; klik kanan selesai")

    def _map_click(self, idx, event):
        frame, _, _ = self.cameras[idx].reader.latest()
        if frame is None:
            return None
        fh, fw = frame.shape[:2]
        lbl = self.preview_labels[idx]
        lw, lh = max(1, lbl.winfo_width()), max(1, lbl.winfo_height())
        tw = min(max(320, lw - 4), int(max(180, lh - 4) * 16 / 9))
        th = int(tw * 9 / 16)
        scale = min(tw / fw, th / fh)
        sw, sh = fw * scale, fh * scale
        left = (lw - tw) / 2 + (tw - sw) / 2
        top = (lh - th) / 2 + (th - sh) / 2
        x, y = event.x - left, event.y - top
        if x < 0 or y < 0 or x >= sw or y >= sh:
            return None
        return (x / sw, y / sh)

    def _on_canvas_click(self, idx, event):
        cam = self.cameras[idx]
        pt = self._map_click(idx, event)
        if pt is None:
            return

        if cam.direction_calibrating:
            cam.direction_points.append(pt)
            if len(cam.direction_points) == 1:
                self.info_vars[idx].set("Klik titik tujuan arah kendaraan")
            elif not cam.set_direction_line(cam.direction_points[:2]):
                self.info_vars[idx].set("Garis terlalu pendek, ulangi")
                cam.direction_calibrating = False
            return

        if not cam.roi_calibrating:
            return
        with cam.lock:
            cam.roi_points.append(pt)
            total = len(cam.roi_points)
        self.info_vars[idx].set(f"Area: {total} titik | klik kanan selesai")

    def _finish_roi(self, idx):
        cam = self.cameras[idx]
        with cam.lock:
            if len(cam.roi_points) < 3:
                self.info_vars[idx].set("Minimal 3 titik untuk area")
                return
            cam.roi_polygon = list(cam.roi_points)
            cam.roi_calibrating = False

    def _pick_media(self, idx):
        path = filedialog.askopenfilename(
            title=f"Pilih foto atau video Jalur {idx + 1}",
            filetypes=[
                ("Foto & Video", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff *.mp4 *.avi *.mov *.mkv *.m4v *.mpeg *.mpg *.wmv"),
                ("Video", "*.mp4 *.avi *.mov *.mkv *.m4v *.mpeg *.mpg *.wmv"),
                ("Foto", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("Semua", "*.*"),
            ],
        )
        if not path:
            self.source_vars[idx].set(list(DEFAULT_SOURCES.keys())[idx])
            return
        self.cameras[idx].change_source(path)
        self.last_infer[idx] = 0.0
        name = os.path.basename(path)
        prefix = "Foto" if is_image_file(path) else "Video"
        self.source_vars[idx].set(f"{prefix}: {name}")

    def _apply_source(self, idx):
        choice = self.source_vars[idx].get()
        src = DEFAULT_SOURCES.get(choice)
        if not src:
            return
        self.cameras[idx].change_source(src)
        self.last_infer[idx] = 0.0

    def _load_model(self, model_key):
        self.load_seq += 1
        seq = self.load_seq
        prev_key = self.active_model_key

        def worker():
            try:
                spec = MODEL_FILES.get(model_key)
                if not spec:
                    raise ValueError(f"Model tidak dikenal: {model_key}")

                pt_path = spec["pt"]
                target_ov = spec["openvino"][0]
                ov_dir = next((d for d in spec["openvino"] if os.path.isdir(d)), None)

                if not self.use_cuda:
                    if ov_dir is None:
                        self.root.after(0, lambda k=model_key: self.header_var.set(
                            f"Mengekspor {k} ke OpenVINO..."
                        ))
                        ov_dir = ensure_openvino_export(pt_path, target_ov, imgsz=self.infer_size)

                if not self.use_cuda and ov_dir is not None:
                    model = YOLO(ov_dir, task="detect")
                    is_ov = True
                elif os.path.isfile(pt_path):
                    model = YOLO(pt_path)
                    is_ov = False
                else:
                    raise FileNotFoundError(f"File model tidak ditemukan: {pt_path}")

                if seq != self.load_seq:
                    return

                with self.infer_lock:
                    with self.model_lock:
                        self.model = model
                        self.is_openvino = is_ov
                        self.active_model_key = model_key
                        self.model_ready = True

                for i, cam in enumerate(self.cameras):
                    cam.clear_tracks()
                    if i < len(self.last_infer):
                        self.last_infer[i] = 0.0

                self._start_workers()
            except Exception as exc:
                if seq != self.load_seq:
                    return
                self.root.after(0, lambda: self.model_var.set(prev_key))
                self.root.after(0, lambda e=str(exc): messagebox.showerror("Error Model", e))

        threading.Thread(target=worker, daemon=True).start()

    def _start_workers(self):
        if self.workers_started:
            return
        self.workers_started = True
        for i in range(self.camera_count):
            threading.Thread(target=self._worker_loop, args=(i,), daemon=True).start()

    def _worker_loop(self, idx):
        while self.running:
            if not self.model_ready or idx >= len(self.cameras):
                time.sleep(0.25)
                continue

            cam = self.cameras[idx]
            now = time.time()
            frame, stamp, _ = cam.reader.latest()
            if frame is None or (now - stamp) > STALE_SECONDS:
                time.sleep(0.4)
                continue
            if (now - self.last_infer[idx]) < INFERENCE_INTERVAL:
                time.sleep(0.05)
                continue

            self.last_infer[idx] = now
            self._run_inference(cam, frame.copy())

    def _run_inference(self, cam, frame):
        with self.model_lock:
            model = self.model
            is_ov = self.is_openvino
        if model is None:
            return

        with cam.lock:
            roi = list(cam.roi_polygon) if cam.roi_polygon else None

        offset = (0, 0)
        target = frame
        if roi is not None:
            h, w = frame.shape[:2]
            poly = np.asarray([[int(x * w), int(y * h)] for x, y in roi], dtype=np.int32)
            rx, ry, rw, rh = cv2.boundingRect(poly)
            crop = frame[ry:min(h, ry + rh), rx:min(w, rx + rw)]
            if crop.size:
                mask = np.zeros(crop.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [poly - np.array([rx, ry], dtype=np.int32)], 255)
                target = cv2.bitwise_and(crop, crop, mask=mask)
                offset = (rx, ry)

        try:
            kwargs = {
                "source": target,
                "imgsz": self.infer_size,
                "conf": CONFIDENCE,
                "iou": NMS_IOU,
                "max_det": 150,
                "agnostic_nms": False,
                "verbose": False,
            }
            if not is_ov:
                kwargs["device"] = self.device
                kwargs["half"] = self.use_cuda

            with self.infer_lock:
                results = model.predict(**kwargs)

            preds = []
            if results and results[0].boxes is not None:
                res = results[0]
                names = res.names
                for box in res.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    cid = int(box.cls[0].item())
                    cname = names.get(cid, str(cid)) if isinstance(names, dict) else names[cid]
                    preds.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "class": str(cname), "class_id": cid,
                        "confidence": float(box.conf[0].item()),
                    })

            cam.update_detections(preds, frame.shape, time.time(), roi_polygon=roi, offset=offset)
        except Exception:
            pass

    def _draw_overlays(self, vis, cam, state, now):
        roi = state["roi_polygon"]
        if roi and len(roi) >= 3:
            poly = np.asarray([[int(x * vis.shape[1]), int(y * vis.shape[0])] for x, y in roi], dtype=np.int32)
            mask = np.zeros(vis.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [poly], 255)
            vis[mask == 0] = (vis[mask == 0] * 0.35).astype(np.uint8)

            overlay = vis.copy()
            cv2.fillPoly(overlay, [poly], (0, 115, 70))
            vis = cv2.addWeighted(overlay, 0.22, vis, 0.78, 0)
            cv2.polylines(vis, [poly], True, (0, 220, 0), 2)

        d_pts = state["direction_points"]
        if len(d_pts) == 2:
            p0 = (int(d_pts[0][0] * vis.shape[1]), int(d_pts[0][1] * vis.shape[0]))
            p1 = (int(d_pts[1][0] * vis.shape[1]), int(d_pts[1][1] * vis.shape[0]))
            cv2.arrowedLine(vis, p0, p1, (255, 190, 0), 3, tipLength=0.12)
        elif state["direction_calibrating"] and d_pts:
            cv2.circle(vis, (int(d_pts[0][0] * vis.shape[1]), int(d_pts[0][1] * vis.shape[0])), 7, (255, 190, 0), -1)

        if state["roi_calibrating"] and state["roi_points"]:
            pts = np.asarray([[int(x * vis.shape[1]), int(y * vis.shape[0])] for x, y in state["roi_points"]], dtype=np.int32)
            for px, py in pts:
                cv2.circle(vis, (px, py), 6, (0, 220, 255), -1)
            if len(pts) > 1:
                cv2.polylines(vis, [pts], False, (0, 220, 255), 2)

        with cam.lock:
            tracks = list(cam.tracks.values())

        for trk in tracks:
            if now - trk.last_seen > TRACK_MAX_AGE:
                continue
            x1, y1, x2, y2 = map(int, extrapolate_box(trk, now, vis.shape))
            if roi is not None:
                foot = (((x1 + x2) / 2.0) / max(1, vis.shape[1]), y2 / max(1, vis.shape[0]))
                if not point_in_poly(roi, foot):
                    continue

            color = (0, 230, 0) if trk.direction == "Mendekat" else (
                (0, 165, 255) if trk.direction == "Menjauh" else (0, 220, 255)
            )
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            caption = VEHICLE_CLASSES[trk.cls]
            cv2.putText(vis, caption, (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

        return vis

    def _density_label(self, pce):
        if pce < 0.2:
            return "Kosong"
        if pce < 5.0:
            return "Lengang"
        if pce < 12.0:
            return "Sedang"
        return "Padat"

    def refresh(self):
        if not self.running:
            return

        now = time.time()
        states = [cam.snapshot(now) for cam in self.cameras]
        self.controller.tick(states, now)

        if not self.model_ready:
            self.root.after(80, self.refresh)
            return

        total_pce = sum(s["pce"] for s in states if s["online"])
        green_s = int(round(self.controller.green_duration)) if self.controller.phase == "GREEN" else 0
        if green_s > 0:
            self.header_var.set(f"Total Beban: {total_pce:.1f} PCE  |  Alokasi Hijau: {green_s} dtk")
        else:
            self.header_var.set(f"Total Beban: {total_pce:.1f} PCE  |  Transisi Lampu")

        for i, (cam, st) in enumerate(zip(self.cameras, states)):
            lbl = self.preview_labels[i]
            lbl.update_idletasks()
            aw = max(320, lbl.winfo_width() - 4)
            ah = max(180, lbl.winfo_height() - 4)
            tw = min(aw, int(ah * 16 / 9))
            th = int(tw * 9 / 16)

            if st["frame"] is None or not st["online"]:
                canvas = np.zeros((th, tw, 3), dtype=np.uint8)
                msg = st["error"] or "Menghubungkan..."
                cv2.putText(canvas, msg[:75], (18, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
            else:
                vis = self._draw_overlays(st["frame"].copy(), cam, st, now)
                canvas = fit_canvas(vis, tw, th)

            active = i in self.controller.active_pair
            phase = self.controller.phase
            draw_traffic_lamp(canvas, phase, active, self.controller.remaining(now))

            border = (0, 200, 0) if (phase == "GREEN" and active) else (
                (0, 210, 255) if (phase == "YELLOW" and active) else (0, 0, 170)
            )
            cv2.rectangle(canvas, (1, 1), (tw - 2, th - 2), border, 3)

            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
            lbl.configure(image=photo, text="")
            lbl.image = photo

            if not st["roi_calibrating"] and not st["direction_calibrating"]:
                status = self._density_label(st["pce"])
                self.info_vars[i].set(f"Jalur {i + 1}: {st['pce']:.1f} PCE ({status}) - {st['count']} unit")

        self.root.after(80, self.refresh)

    def close(self):
        if not self.running:
            return
        self.running = False
        for cam in self.cameras:
            cam.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SmartTrafficApp(root)
    root.mainloop()