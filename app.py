import base64
from contextlib import asynccontextmanager
import os
from threading import Lock
from time import perf_counter

import cv2
from fastapi import FastAPI, Form, HTTPException, UploadFile
import numpy as np
import torch
import uvicorn

from src.pipeline import BoxDamagePipeline, DEFAULT_THRESHOLD


@asynccontextmanager
async def lifespan(app):
    start = perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = BoxDamagePipeline(device=device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    loaded = perf_counter()
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    model.detector.predict([dummy])
    model.assessor.predict([dummy], return_heatmaps=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    app.state.pipeline = model
    app.state.info = {
        "pid": os.getpid(), "device": device,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "load_s": loaded - start, "warmup_s": perf_counter() - loaded,
        "allocated_mib": torch.cuda.memory_allocated() / 2**20 if device.startswith("cuda") else 0,
    }
    yield
    del app.state.pipeline


app = FastAPI(lifespan=lifespan)
inference_lock = Lock()


@app.get("/health")
def health():
    return {"status": "ready", **app.state.info}


def encode(image, ext):
    ok, data = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError("Image encoding failed")
    return base64.b64encode(data).decode("ascii")


@app.post("/predict")
def predict(image: UploadFile, threshold: float = Form(DEFAULT_THRESHOLD, ge=0, le=1),
            conf: float = Form(0.25, ge=0, le=1), return_heatmap: bool = Form(True),
            return_visualization: bool = Form(True)):
    data = image.file.read(16 * 1024**2 + 1)
    if len(data) > 16 * 1024**2:
        raise HTTPException(413, "Image exceeds 16 MiB")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if frame is None:
        raise HTTPException(400, "Invalid image")
    h, w = frame.shape[:2]
    with inference_lock:
        result = app.state.pipeline.predict([frame], conf=conf, threshold=threshold,
                                            return_heatmaps=return_heatmap)[0]
    detections = []
    heat = np.zeros((h, w), np.float32) if return_heatmap else None
    for i, box in enumerate(result.boxes):
        cls = int(box.cls.item())
        x, y, right, bottom = box.xyxy[0].tolist()
        x, y = max(0, int(x)), max(0, int(y))
        right, bottom = min(w, int(np.ceil(right))), min(h, int(np.ceil(bottom)))
        detections.append({"id": i, "bbox": [x, y, right, bottom], "confidence": box.conf.item(),
                           "class_id": cls, "label": result.names[cls], "anomaly_score": result.anomaly_scores[i]})
        if return_heatmap:
            region = heat[y:bottom, x:right]
            values = cv2.resize(result.anomaly_heatmaps[i], (right - x, bottom - y))
            np.maximum(region, values, out=region)
    damaged = sum(d["class_id"] == 0 for d in detections)
    images = {}
    if return_visualization:
        images["detection"] = encode(result.plot(), ".jpg")
    if return_heatmap:
        intensity = np.clip(heat * 255, 0, 255).astype(np.uint8)
        colors = cv2.applyColorMap(intensity, cv2.COLORMAP_JET)
        colors[intensity == 0] = 0
        images["heatmap"] = encode(colors, ".png")
        if return_visualization:
            overlay = cv2.addWeighted(frame, 0.6, colors, 0.4, 0)
            overlay[intensity == 0] = frame[intensity == 0]
            images["overlay"] = encode(overlay, ".jpg")
    return {"image": {"width": w, "height": h}, "detections": detections,
            "summary": {"total": len(detections), "damaged": damaged, "normal": len(detections) - damaged,
                        "has_damage": damaged > 0, "threshold": threshold},
            "images": images, "timing_ms": result.timing_ms}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
