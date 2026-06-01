import os, cv2, mediapipe as mp, numpy as np, time, json
from typing import List, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "face_landmarker.task")
DATA_PATH = os.path.join(SCRIPT_DIR, "emotion_data.json")

EMOTIONS = ["NEUTRAL", "FELIZ", "TRISTE", "MOLESTO", "SORPRESA", "MIEDO", "ASCO"]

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
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._det.detect_for_video(mp_img, ts_ms)
        if not res.face_landmarks: return []
        ih, iw = bgr.shape[:2]
        return [(int(np.clip(lm.x*iw, 0, iw-1)), int(np.clip(lm.y*ih, 0, ih-1))) for lm in res.face_landmarks[0]]

def get_features(lm: List[Tuple[int, int]]) -> List[float]:
    """Extrae distancias normalizadas de la cara."""
    def d(a, b): return float(np.hypot(lm[a][0]-lm[b][0], lm[a][1]-lm[b][1]))
    
    face_h = d(10, 152) + 1e-6
    face_w = d(234, 454) + 1e-6
    interoc = d(133, 362) + 1e-6

    # Ojos (EAR)
    ear_l = (d(160, 144) + d(158, 153)) / (2.0 * d(33, 133) + 1e-6)
    ear_r = (d(385, 380) + d(387, 373)) / (2.0 * d(362, 263) + 1e-6)
    ear = (ear_l + ear_r) / 2.0

    # Boca
    mar = d(13, 14) / (d(61, 291) + 1e-6)
    mwr = d(61, 291) / face_w

    # Sonrisa (comisuras vs centro del labio)
    corner_y = (lm[61][1] + lm[291][1]) / 2.0
    lipctr_y = (lm[13][1] + lm[14][1]) / 2.0
    smile = (lipctr_y - corner_y) / face_h

    # Cejas
    brow_raise_l = (lm[159][1] - lm[105][1]) / face_h
    brow_raise_r = (lm[386][1] - lm[334][1]) / face_h
    brow_raise = (brow_raise_l + brow_raise_r) / 2.0
    brow_dist = d(107, 336) / interoc
    
    # Inclinación cejas (tristeza)
    inner_brow_y = (lm[107][1] + lm[336][1]) / 2.0
    outer_brow_y = (lm[46][1] + lm[276][1]) / 2.0
    brow_tilt = (outer_brow_y - inner_brow_y) / face_h

    return [ear, mar, mwr, smile, brow_raise, brow_dist, brow_tilt]

class SimpleKNN:
    """Clasificador KNN básico usando numpy puro (sin sklearn)"""
    def __init__(self, k=3):
        self.k = k
        self.X = []
        self.y = []
    
    def fit(self, X, y):
        self.X = np.array(X)
        self.y = np.array(y)
        
    def predict(self, x):
        if len(self.X) == 0: return "NEUTRAL"
        x = np.array(x)
        dists = np.linalg.norm(self.X - x, axis=1)
        nearest_idx = np.argsort(dists)[:self.k]
        nearest_labels = self.y[nearest_idx]
        
        # Voto mayoritario
        unique, counts = np.unique(nearest_labels, return_counts=True)
        return unique[np.argmax(counts)]

def main():
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    dataset = {emo: [] for emo in EMOTIONS}
    if os.path.exists(DATA_PATH):
        try:
            with open(DATA_PATH, 'r') as f:
                dataset = json.load(f)
                print("Dataset cargado exitosamente.")
        except: pass

    knn = SimpleKNN(k=3)
    def update_model():
        X, y = [], []
        for emo, feats in dataset.items():
            for f in feats:
                X.append(f)
                y.append(emo)
        if len(X) > 0:
            knn.fit(X, y)
    
    update_model()
    
    mode = "RECORD" # o "PREDICT"
    current_emo_idx = 0
    
    cv2.namedWindow("Entrenamiento", cv2.WINDOW_NORMAL)
    
    print("\n--- MODO ENTRENAMIENTO ---")
    print("Manten presionada la BARRA ESPACIADORA para grabar ejemplos de la emocion actual.")
    print("Usa las flechas IZQ/DER para cambiar la emocion a grabar.")
    print("Presiona ENTER para cambiar al modo de PRUEBA (PREDICT).")
    print("Presiona Q para salir.\n")

    while True:
        ok, frame = cap.read()
        if not ok: continue
        frame = cv2.flip(frame, 1)
        ts_ms = int(time.time() * 1000)
        
        pts = detector.detect(frame, ts_ms)
        features = None
        if pts:
            features = get_features(pts)
            # Dibujar malla basica
            for px, py in pts:
                cv2.circle(frame, (px, py), 1, (0, 255, 0), -1)
                
        key = cv2.waitKey(1) & 0xFF
        
        if mode == "RECORD":
            target_emo = EMOTIONS[current_emo_idx]
            
            # Grabar si se presiona espacio
            if key == 32 and features: # Espacio
                dataset[target_emo].append(features)
                print(f"Grabado: {target_emo} (Total: {len(dataset[target_emo])})")
                
            # Cambiar emocion con flechas (opencv windows a veces usa 'a'/'d' como fallback si las flechas no van)
            elif key == ord('d'): 
                current_emo_idx = (current_emo_idx + 1) % len(EMOTIONS)
            elif key == ord('a'): 
                current_emo_idx = (current_emo_idx - 1) % len(EMOTIONS)
            elif key == 13: # Enter
                print("\nGuardando dataset y entrenando...")
                with open(DATA_PATH, 'w') as f: json.dump(dataset, f)
                update_model()
                mode = "PREDICT"
                print("Cambiado a modo PRUEBA.\n")
                
            # Interfaz de grabacion
            cv2.putText(frame, f"MODO GRABACION", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, f"Emocion actual (Usa A/D para cambiar): {target_emo}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            cv2.putText(frame, f"Ejemplos guardados: {len(dataset[target_emo])}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            cv2.putText(frame, "Manten ESPACIO haciendo la cara para grabar", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "Presiona ENTER para probar", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # Mostrar resumen de datos
            for i, emo in enumerate(EMOTIONS):
                c = (0, 255, 0) if i == current_emo_idx else (200, 200, 200)
                cv2.putText(frame, f"{emo}: {len(dataset[emo])}", (20, 300 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 1)

        elif mode == "PREDICT":
            prediction = "NEUTRAL"
            if features:
                prediction = knn.predict(features)
                
            cv2.putText(frame, f"MODO PRUEBA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Detectado: {prediction}", (20, 100), cv2.FONT_HERSHEY_DUPLEX, 2, (0, 255, 255), 3)
            cv2.putText(frame, "Presiona ENTER para volver a grabar", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            
            if key == 13: # Enter
                mode = "RECORD"

        if key in [ord('q'), ord('Q'), 27]: # Q o ESC
            break
            
        cv2.imshow("Entrenamiento", frame)

    cap.release()
    cv2.destroyAllWindows()
    # Guardar al salir
    with open(DATA_PATH, 'w') as f: json.dump(dataset, f)

if __name__ == "__main__":
    main()
