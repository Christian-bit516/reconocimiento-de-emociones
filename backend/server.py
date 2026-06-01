import base64
import cv2
import numpy as np
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from main import FaceDetector, MLClassifier

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector   = FaceDetector()
classifier = MLClassifier(data_path="emotion_data.json", k=7)


@app.get("/")
def read_root():
    return {"status": "ok"}


@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()

            # Decode base64 image
            base64_str = data.split(",")[1] if data.startswith("data:image") else data
            img_data   = base64.b64decode(base64_str)
            nparr      = np.frombuffer(img_data, np.uint8)
            frame      = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                await websocket.send_json({"error": "Invalid frame"})
                continue

            ih, iw = frame.shape[:2]
            ts_ms  = int(time.time() * 1000)
            pts    = detector.detect(frame, ts_ms)

            emo  = "NEUTRAL"
            conf = 0.0
            if pts:
                emo, conf = classifier.update(pts)

            # Return NORMALIZED coordinates (0-1) so the frontend can
            # map them to whatever display size it has — no resolution mismatch.
            normalized = [[x / iw, y / ih] for x, y in pts]

            await websocket.send_json({
                "emotion":    emo,
                "confidence": float(conf),
                "landmarks":  normalized,   # values in [0, 1]
            })

    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        print("[WS] Error:", e)
