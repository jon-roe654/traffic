"""
ATIS-XAI FastAPI Backend
Run with:  uvicorn api:app --host 0.0.0.0 --port 8000 --reload
Install:   pip install fastapi uvicorn python-multipart
"""

from __future__ import annotations

import base64
import time
import traceback
from typing import Dict, List

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="ATIS-XAI API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Maps hero UI engine names → detection_engines YOLO variants
_ENGINE_YOLO = {
    "YOLOv8n": "YOLOv8n-VisDrone",
    "YOLOv8s": "YOLOv8s-VisDrone",
    "YOLOv8m": "YOLOv8m-VisDrone",
    "YOLOv8l": "YOLOv8l-VisDrone",
}


def _encode_img(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def _decode_img(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode image")
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _to_api_dets(dets: list) -> List[Dict]:
    """Convert detection_engines xyxy boxes → hero UI xywh format."""
    out: List[Dict] = []
    for d in dets:
        x1 = float(d.get("x1", 0))
        y1 = float(d.get("y1", 0))
        x2 = float(d.get("x2", 0))
        y2 = float(d.get("y2", 0))
        out.append({
            "label": d.get("label", "vehicle"),
            "conf": round(float(d.get("confidence", 0.0)), 3),
            "x": int(x1),
            "y": int(y1),
            "w": max(1, int(x2 - x1)),
            "h": max(1, int(y2 - y1)),
        })
    return out


def _draw_boxes(img: np.ndarray, detections: List[Dict]) -> np.ndarray:
    out = img.copy()
    for d in detections:
        x, y, w, h = int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"])
        label = d.get("label", "vehicle")
        conf = d.get("conf", 0.0)
        cv2.rectangle(out, (x, y), (x + w, y + h), (80, 255, 80), 2)
        text = f"{label} {conf:.2f}"
        cv2.rectangle(out, (x, y - 16), (x + max(w, len(text)*7), y), (80, 255, 80), -1)
        cv2.putText(out, text, (x + 3, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def _run_engine(img: np.ndarray, engine: str, conf_thresh: float) -> list:
    try:
        from detection_engines import (
            detect_opencv_builtin,
            detect_yolo_visdrone,
            detect_aerial_fusion,
        )
        if engine == "OpenCV":
            return detect_opencv_builtin(img, conf_threshold=conf_thresh)
        if engine in _ENGINE_YOLO:
            return detect_yolo_visdrone(
                img, model_variant=_ENGINE_YOLO[engine], conf_threshold=conf_thresh
            )
        return detect_aerial_fusion(img, conf_threshold=conf_thresh)
    except ImportError:
        return []
    except Exception:
        traceback.print_exc()
        return []


@app.get("/")
def root():
    return {"status": "ok", "service": "ATIS-XAI API v2"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    engine: str = Form("AerialFusion"),
    conf_thresh: float = Form(0.25),
):
    data = await file.read()
    try:
        img = _decode_img(data)
    except Exception as e:
        raise HTTPException(422, f"Cannot read image: {e}") from e

    t0 = time.perf_counter()
    try:
        raw = _run_engine(img, engine, float(conf_thresh))
        dets = _to_api_dets(raw)
    except Exception:
        traceback.print_exc()
        raise HTTPException(500, "Detection failed") from None

    elapsed = round(time.perf_counter() - t0, 3)
    annotated = _draw_boxes(img, dets)
    conf_avg = (
        round(sum(d["conf"] for d in dets) / len(dets), 3) if dets else 0.0
    )

    return JSONResponse({
        "engine": engine,
        "count": len(dets),
        "time": elapsed,
        "conf_avg": conf_avg,
        "detections": dets,
        "annotated": _encode_img(annotated),
    })


@app.post("/api/batch")
async def batch(
    files: List[UploadFile] = File(...),
    engine: str = Form("AerialFusion"),
    conf_thresh: float = Form(0.25),
):
    results = []
    for f in files:
        data = await f.read()
        try:
            img = _decode_img(data)
            t0 = time.perf_counter()
            raw = _run_engine(img, engine, float(conf_thresh))
            dets = _to_api_dets(raw)
            elapsed = round(time.perf_counter() - t0, 3)
            annotated = _draw_boxes(img, dets)
            conf_avg = (
                round(sum(d["conf"] for d in dets) / len(dets), 3) if dets else 0.0
            )
            results.append({
                "filename": f.filename,
                "count": len(dets),
                "time": elapsed,
                "conf_avg": conf_avg,
                "detections": dets,
                "annotated": _encode_img(annotated),
            })
        except Exception:
            traceback.print_exc()
            results.append({"filename": f.filename, "error": "failed"})
    return JSONResponse({"results": results})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
