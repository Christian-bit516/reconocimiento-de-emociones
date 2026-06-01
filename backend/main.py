"""
Detector de Emociones v4.1
- Malla Delaunay triangulada moderna
- Deteccion geometrica con calibracion automatica mejorada
- Smile direction corregida, brow tilt para tristeza
"""

import os, cv2, mediapipe as mp, numpy as np, time, warnings
from collections import deque
from typing import List, Tuple, Optional

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "face_landmarker.task")

if not os.path.exists(MODEL_PATH):
    import urllib.request
    print("Descargando modelo..."); 
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        MODEL_PATH)
    print("Modelo descargado.")

EMOTION_COLORS = {
    "FELIZ":    (0,   220, 255),
    "TRISTE":   (220,  80,  30),
    "MOLESTO":  (40,   40, 255),
    "SORPRESA": (0,   255, 150),
    "MIEDO":    (180,  40, 255),
    "ASCO":     (0,   180,  80),
    "NEUTRAL":  (140, 190, 255),
}


# ─── MediaPipe detector ───────────────────────────────────────────────────────

class FaceDetector:
    def __init__(self):
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        base = python.BaseOptions(model_asset_path=MODEL_PATH)
        opts = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._det = vision.FaceLandmarker.create_from_options(opts)

    def detect(self, bgr: np.ndarray, ts_ms: int) -> List[Tuple[int, int]]:
        rgb    = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res    = self._det.detect_for_video(mp_img, ts_ms)
        if not res.face_landmarks:
            return []
        ih, iw = bgr.shape[:2]
        return [(int(np.clip(lm.x*iw, 0, iw-1)),
                 int(np.clip(lm.y*ih, 0, ih-1)))
                for lm in res.face_landmarks[0]]


# ─── Emotion Classifier (geometría calibrada) ─────────────────────────────────

class MLClassifier:
    """Clasificador KNN entrenado con los datos de emotion_data.json"""
    def __init__(self, data_path="emotion_data.json", k=7):
        self.X = []
        self.y = []
        self.k = k
        self._emo = "NEUTRAL"
        self._conf = 0.0
        self._hist = deque(maxlen=10)
        self.dbg = {}
        
        full_path = os.path.join(SCRIPT_DIR, data_path)
        if os.path.exists(full_path):
            import json
            with open(full_path, 'r') as f:
                dataset = json.load(f)
                for emo, feats in dataset.items():
                    for feat in feats:
                        self.X.append(feat)
                        self.y.append(emo)
            self.X = np.array(self.X)
            self.y = np.array(self.y)
            print(f"[INFO] Modelo cargado con {len(self.X)} caras grabadas.")
        else:
            print("[WARN] No se encontró emotion_data.json, graba caras primero.")

    @property
    def calibrated(self): 
        return len(self.X) > 0

    def _extract(self, lm):
        """Usa EXACTAMENTE las mismas features de train_emotions.py"""
        def d(a, b): return float(np.hypot(lm[a][0]-lm[b][0], lm[a][1]-lm[b][1]))
        face_h = d(10, 152) + 1e-6
        face_w = d(234, 454) + 1e-6
        interoc = d(133, 362) + 1e-6

        ear_l = (d(160, 144) + d(158, 153)) / (2.0 * d(33, 133) + 1e-6)
        ear_r = (d(385, 380) + d(387, 373)) / (2.0 * d(362, 263) + 1e-6)
        ear = (ear_l + ear_r) / 2.0

        mar = d(13, 14) / (d(61, 291) + 1e-6)
        mwr = d(61, 291) / face_w

        corner_y = (lm[61][1] + lm[291][1]) / 2.0
        lipctr_y = (lm[13][1] + lm[14][1]) / 2.0
        smile = (lipctr_y - corner_y) / face_h

        brow_raise_l = (lm[159][1] - lm[105][1]) / face_h
        brow_raise_r = (lm[386][1] - lm[334][1]) / face_h
        brow_raise = (brow_raise_l + brow_raise_r) / 2.0
        brow_dist = d(107, 336) / interoc
        
        inner_brow_y = (lm[107][1] + lm[336][1]) / 2.0
        outer_brow_y = (lm[46][1] + lm[276][1]) / 2.0
        brow_tilt = (outer_brow_y - inner_brow_y) / face_h

        return [ear, mar, mwr, smile, brow_raise, brow_dist, brow_tilt]

    def update(self, lm):
        if len(self.X) == 0 or len(lm) < 468:
            return self._emo, self._conf
            
        f = self._extract(lm)
        x = np.array(f)
        
        # Distancia euclidiana (KNN)
        dists = np.linalg.norm(self.X - x, axis=1)
        nearest_idx = np.argsort(dists)[:self.k]
        nearest_labels = self.y[nearest_idx]
        
        probs = {emo: 0.0 for emo in EMOTION_COLORS}
        for label in nearest_labels:
            if label in probs:
                probs[label] += 1.0 / self.k
                
        self._hist.append(probs)
        
        # Suavizado temporal
        avg = {emo: 0.0 for emo in EMOTION_COLORS}
        for p in self._hist:
            for k, v in p.items():
                avg[k] += v / len(self._hist)
                
        best = max(avg, key=avg.get)
        conf = avg[best]
        
        if conf > 0.35 and best != self._emo:
            self._emo = best
        self._conf = avg.get(self._emo, 0.0)
        
        return self._emo, self._conf


# ─── Rendering ────────────────────────────────────────────────────────────────

def draw_mesh_modern(img, pts, color, alpha_fill=0.18):
    if len(pts) < 10:
        return
    h, w  = img.shape[:2]
    arr   = np.array(pts, np.float32)
    hull  = cv2.convexHull(arr.astype(np.int32))

    rect   = (0, 0, w, h)
    subdiv = cv2.Subdiv2D(rect)
    for px, py in pts:
        if 1 < px < w-2 and 1 < py < h-2:
            try: subdiv.insert((float(px), float(py)))
            except: pass

    tris = subdiv.getTriangleList()

    ov_fill = img.copy()
    fill_c  = (int(color[0]*.35), int(color[1]*.35), int(color[2]*.35))

    valid = []
    for t in tris:
        p1 = (int(t[0]), int(t[1]))
        p2 = (int(t[2]), int(t[3]))
        p3 = (int(t[4]), int(t[5]))
        if not (0<p1[0]<w and 0<p1[1]<h and
                0<p2[0]<w and 0<p2[1]<h and
                0<p3[0]<w and 0<p3[1]<h):
            continue
        cx = (p1[0]+p2[0]+p3[0])//3
        cy = (p1[1]+p2[1]+p3[1])//3
        if cv2.pointPolygonTest(hull, (float(cx), float(cy)), False) < 0:
            continue
        valid.append((p1, p2, p3))
        cv2.fillConvexPoly(ov_fill, np.array([p1,p2,p3], np.int32), fill_c)

    cv2.addWeighted(ov_fill, alpha_fill, img, 1-alpha_fill, 0, img)

    for p1, p2, p3 in valid:
        cv2.line(img, p1, p2, color, 1, cv2.LINE_AA)
        cv2.line(img, p2, p3, color, 1, cv2.LINE_AA)
        cv2.line(img, p3, p1, color, 1, cv2.LINE_AA)

    KEY = {33,133,362,263,61,291,0,17,94,4,1,107,336,159,386,145,374,13,14,152,10}
    bright = (min(color[0]+80,255), min(color[1]+80,255), min(color[2]+80,255))
    for idx, (px, py) in enumerate(pts):
        if idx in KEY:
            cv2.circle(img, (px,py), 4, (255,255,255), -1, cv2.LINE_AA)
            cv2.circle(img, (px,py), 3, bright,        -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (px,py), 1, color,         -1, cv2.LINE_AA)


def lerp_color(cur, tgt, spd=0.07):
    for i in range(3):
        cur[i] += (tgt[i]-cur[i]) * spd
    return (int(cur[0]), int(cur[1]), int(cur[2]))


def draw_hud(img, emotion, conf, fps, color, calibrated, show_debug, dbg):
    h, w = img.shape[:2]

    if not calibrated:
        txt = "Faltan datos en emotion_data.json"
        (tw,_),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.putText(img, txt, ((w-tw)//2, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0),     4, cv2.LINE_AA)
        cv2.putText(img, txt, ((w-tw)//2, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60,100,255),1, cv2.LINE_AA)
        return

    # Emoción
    cv2.putText(img, emotion, (24, 64),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, (0,0,0), 8, cv2.LINE_AA)
    cv2.putText(img, emotion, (24, 64),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, color,   2, cv2.LINE_AA)

    s = f"{int(conf*100)}%"
    cv2.putText(img, s, (26, 96),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0,0,0), 4, cv2.LINE_AA)
    cv2.putText(img, s, (26, 96),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, color,  1, cv2.LINE_AA)

    fps_s = f"{fps:.0f} fps"
    (tw,_),_ = cv2.getTextSize(fps_s, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    cv2.putText(img, fps_s, (w-tw-10, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,0,0),     3, cv2.LINE_AA)
    cv2.putText(img, fps_s, (w-tw-10, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80,110,140),1, cv2.LINE_AA)

    hint = "Q=Salir  M=Malla  R=Recalibrar  D=Debug"
    cv2.putText(img, hint, (10, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,0,0),    3, cv2.LINE_AA)
    cv2.putText(img, hint, (10, h-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (70,90,110),1, cv2.LINE_AA)

    # Debug overlay (presiona D para ver features en tiempo real)
    if show_debug and dbg:
        items = [
            (f"smile  {dbg.get('ds', 0):+.3f}", dbg.get('ds', 0)),
            (f"eyes   {dbg.get('de', 0):+.3f}", dbg.get('de', 0)),
            (f"mouth  {dbg.get('dm', 0):+.3f}", dbg.get('dm', 0)),
            (f"brow^  {dbg.get('dbr', 0):+.3f}", dbg.get('dbr', 0)),
            (f"b.fwn  {dbg.get('dbd', 0):+.3f}", dbg.get('dbd', 0)),
            (f"b.tlt  {dbg.get('dbt', 0):+.3f}", dbg.get('dbt', 0)),
        ]
        for i, (label, val) in enumerate(items):
            c = (0, 255, 80) if val > 0.005 else (80, 80, 255) if val < -0.005 else (180,180,180)
            cv2.putText(img, label, (w-200, 30 + i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(img, label, (w-200, 30 + i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    detector   = FaceDetector()
    classifier = MLClassifier(data_path="emotion_data.json", k=7)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    win = "Detector de Emociones  —  Q para salir"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    anim      = list(EMOTION_COLORS["NEUTRAL"])
    show_mesh = True
    show_dbg  = False
    fps_buf   = deque(maxlen=30)
    prev_t    = time.time()
    cur_emo   = "NEUTRAL"
    cur_conf  = 0.0

    print("[INFO] Sistema listo. Controles: Q=Salir  M=Malla  R=Recalibrar  D=Debug")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        ts_ms = int(time.time() * 1000)

        pts = detector.detect(frame, ts_ms)
        if pts:
            cur_emo, cur_conf = classifier.update(pts)

        target = EMOTION_COLORS.get(cur_emo, EMOTION_COLORS["NEUTRAL"])
        color  = lerp_color(anim, target, spd=0.07)

        if show_mesh and pts:
            draw_mesh_modern(frame, pts, color)

        now = time.time(); dt = max(now-prev_t, 1e-6)
        fps_buf.append(1/dt); fps = float(np.mean(fps_buf)); prev_t = now

        draw_hud(frame, cur_emo, cur_conf, fps, color,
                 classifier.calibrated, show_dbg, classifier.dbg)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if   key in (ord("q"), ord("Q"), 27): break
        elif key in (ord("m"), ord("M")):      show_mesh = not show_mesh
        elif key in (ord("d"), ord("D")):      show_dbg  = not show_dbg
        elif key in (ord("r"), ord("R")):
            # Recargar el modelo JSON por si grabaron más datos
            classifier = MLClassifier(data_path="emotion_data.json", k=7)
            print("[INFO] Modelo recargado.")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Cerrado.")


if __name__ == "__main__":
    main()
