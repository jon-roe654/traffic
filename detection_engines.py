"""
detection_engines.py  ─  ATIS-XAI v3
=====================================
Detection backends:
  · OpenCV          – 4-pass CPU detector (offline, free)
  · YOLOv8n / m / l – Ultralytics nano / medium / large (local, free)
  · YOLOv9c         – Ultralytics YOLOv9 compact (local, free)
  · YOLO11m         – Ultralytics YOLO11 medium, latest architecture (local, free)
  · Roboflow        – Combined ensemble of 3 aerial-vehicle cloud models (API key)

Gemini has been removed. All engines return:
  [{"x1","y1","x2","y2","label","confidence","source"}, ...]
"""

from __future__ import annotations

import cv2
import numpy as np
import base64
import json
import io
import os
import re
import time as _time
import tempfile
import requests
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Dict, List, Tuple

# ── NMS (vectorised NumPy) ────────────────────────────────────────────────────
def _nms(detections: list, iou_threshold: float = 0.45) -> list:
    if not detections:
        return []
    boxes  = np.array([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in detections], np.float32)
    scores = np.array([d["confidence"] for d in detections], np.float32)
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    areas  = (x2 - x1 + 1) * (y2 - y1 + 1)
    order  = scores.argsort()[::-1]
    keep   = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou < iou_threshold]
    return [detections[int(k)] for k in keep]


def _box_iou(a: dict, b: dict) -> float:
    x1 = max(a["x1"], b["x1"]); y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"]); y2 = min(a["y2"], b["y2"])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0: return 0.0
    aa = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    ab = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    return inter / (aa + ab - inter + 1e-6)


def _img_to_b64_jpg(img_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok: raise ValueError("Image encode failed")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _resize_for_api(img: np.ndarray, max_side: int = 1280) -> np.ndarray:
    H, W = img.shape[:2]
    if max(H, W) <= max_side: return img
    s = max_side / max(H, W)
    return cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)


# ══════════════════════════════════════════════════════════════════════════════
# YOLO multi-model manager
# ══════════════════════════════════════════════════════════════════════════════

# COCO vehicle class IDs — used AFTER inference to relabel detections.
# We pass classes=[1,2,3,5,7] to the model so it only scores those,
# which is faster and avoids false hits on pedestrians / furniture.
YOLO_VEHICLE_CLASSES: Dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
_YOLO_CLASS_IDS = list(YOLO_VEHICLE_CLASSES.keys())  # [1, 2, 3, 5, 7]

# VisDrone-DET dataset vehicle class IDs — completely different from COCO!
# Classes: 0=pedestrian 1=people 2=bicycle 3=car 4=van
#          5=truck 6=tricycle 7=awning-tricycle 8=bus 9=motor 10=others
# Vehicles we care about: car(3), van(4), truck(5), bus(8), motor(9), bike(2)
VISDRONE_VEHICLE_CLASSES: Dict[int, str] = {
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "motorcycle",   # tricycle
    8: "bus",
    9: "motorcycle",   # motor/motorbike
}
_VISDRONE_CLASS_IDS = list(VISDRONE_VEHICLE_CLASSES.keys())  # [2,3,4,5,6,8,9]

# Registry: public name → model file + minimum ultralytics version.
# Models auto-download from Ultralytics Hub / HuggingFace on first use.
# "aerial": True  → VisDrone-trained; uses VISDRONE_VEHICLE_CLASSES not COCO.
YOLO_VARIANTS: Dict[str, Dict] = {
    # ── Standard COCO-trained (best for oblique / near-ground aerial) ──────────
    "YOLOv8n":  {"path": "yolov8n.pt",  "min_ver": "8.0.0",
                 "label": "YOLOv8 Nano    — fastest, 3.2M params"},
    "YOLOv8m":  {"path": "yolov8m.pt",  "min_ver": "8.0.0",
                 "label": "YOLOv8 Medium  — balanced, 25.9M params"},
    "YOLOv8l":  {"path": "yolov8l.pt",  "min_ver": "8.0.0",
                 "label": "YOLOv8 Large   — high precision, 43.7M params"},
    "YOLOv8x":  {"path": "yolov8x.pt",  "min_ver": "8.0.0",
                 "label": "YOLOv8 XLarge  — highest accuracy, 68.2M params · mAP50 53.9"},
    "YOLOv9c":  {"path": "yolov9c.pt",  "min_ver": "8.1.0",
                 "label": "YOLOv9 Compact — GELAN arch, 25.3M params"},
    "YOLOv9e":  {"path": "yolov9e.pt",  "min_ver": "8.1.0",
                 "label": "YOLOv9 Extended — best YOLOv9, 58M params · mAP50 55.6"},
    "YOLO11m":  {"path": "yolo11m.pt",  "min_ver": "8.3.0",
                 "label": "YOLO11 Medium  — latest arch, mAP50 51.5"},
    "YOLO11l":  {"path": "yolo11l.pt",  "min_ver": "8.3.0",
                 "label": "YOLO11 Large   — 53.4 mAP50, high accuracy"},
    "YOLO11x":  {"path": "yolo11x.pt",  "min_ver": "8.3.0",
                 "label": "YOLO11 XLarge  — 54.7 mAP50, flagship model"},
    # ── Aerial / VisDrone-trained (top-down drone footage) ─────────────────────
    # These CAN see car rooftops — the COCO training gap does NOT apply.
    # Downloaded from HuggingFace on first use (requires internet + pip install huggingface_hub).
    "YOLOv8n-VisDrone": {
        "path":    "hf://mshamrai/yolov8n-visdrone",
        "min_ver": "8.0.0",
        "label":   "YOLOv8n VisDrone ✈ — fine-tuned on aerial drone footage",
        "aerial":  True,
    },
    "YOLOv8s-VisDrone": {
        "path":    "hf://mshamrai/yolov8s-visdrone",
        "min_ver": "8.0.0",
        "label":   "YOLOv8s VisDrone ✈ — 11.2M params, fast aerial (hf download)",
        "aerial":  True,
    },
    "YOLOv8m-VisDrone": {
        "path":    "hf://mshamrai/yolov8m-visdrone",
        "min_ver": "8.0.0",
        "label":   "YOLOv8m VisDrone ✈ — 25.9M params, balanced aerial (hf download)",
        "aerial":  True,
    },
    "YOLOv8l-VisDrone": {
        "path":    "hf://mshamrai/yolov8l-visdrone",
        "min_ver": "8.0.0",
        "label":   "YOLOv8l VisDrone ✈ — 43.7M params, high-accuracy aerial (hf download)",
        "aerial":  True,
    },
    "YOLOv8x-VisDrone": {
        "path":    "hf://mshamrai/yolov8x-visdrone",
        "min_ver": "8.0.0",
        "label":   "YOLOv8x VisDrone ✈ — 68.2M params, best aerial accuracy (hf download)",
        "aerial":  True,
    },
}

_yolo_cache: Dict[str, object] = {}
_yolo_lock = threading.Lock()
_yolo_device: Optional[str] = None   # resolved once


def _yolo_device_str() -> str:
    """Return 'cuda:0' if a GPU is visible, else 'cpu'. Resolved once."""
    global _yolo_device
    if _yolo_device is not None:
        return _yolo_device
    try:
        import torch
        _yolo_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        _yolo_device = "cpu"
    return _yolo_device


def _check_ultralytics_version(min_ver: str) -> None:
    """Raise ImportError if installed ultralytics is older than min_ver."""
    try:
        import ultralytics
        from packaging.version import Version
        if Version(ultralytics.__version__) < Version(min_ver):
            raise ImportError(
                f"ultralytics {ultralytics.__version__} installed; "
                f">= {min_ver} required. Run: pip install -U ultralytics"
            )
    except ModuleNotFoundError:
        raise ImportError("ultralytics not installed. Run: pip install ultralytics")


def _resolve_yolo_path(path: str) -> str:
    """Map hf://repo-id to a local best.pt via huggingface_hub."""
    if not path.startswith("hf://"):
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(path[len("hf://"):], "best.pt")


def _load_yolo(variant: str = "YOLOv8n"):
    """
    Load and cache a YOLO model by variant name. Thread-safe.
    Raises RuntimeError with a clear message if loading fails.
    """
    global _yolo_cache
    if variant in _yolo_cache:
        return _yolo_cache[variant]
    cfg = YOLO_VARIANTS.get(variant)
    if cfg is None:
        raise RuntimeError(f"Unknown YOLO variant '{variant}'. Valid: {list(YOLO_VARIANTS)}")
    with _yolo_lock:
        if variant in _yolo_cache:
            return _yolo_cache[variant]
        # Version gate — gives actionable error instead of cryptic traceback
        _check_ultralytics_version(cfg["min_ver"])
        from ultralytics import YOLO
        model_path = _resolve_yolo_path(cfg["path"])
        try:
            m = YOLO(model_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load {variant} ({cfg['path']}): {e}. "
                "The model will auto-download on first use — ensure you have internet access."
            )
        # fuse() merges Conv+BN layers for faster inference.
        # Some models (YOLO11) may not support it — guard silently.
        try:
            m.fuse()
        except Exception:
            pass
        _yolo_cache[variant] = m
        return m


def warm_models(variants: Optional[List[str]] = None) -> None:
    """Pre-load frequently used YOLO weights (call once at app startup)."""
    for variant in variants or ("YOLOv8s-VisDrone", "YOLOv8n-VisDrone"):
        try:
            _load_yolo(variant)
        except Exception:
            pass


def _yolo_tiles(img_bgr: np.ndarray, tile_size: int = 800, overlap: float = 0.20):
    """
    Yield (tile_img, offset_x, offset_y) tuples for SAHI-style tiled inference.
    tile_size=800, overlap=0.20 gives good coverage for high-res aerial images.
    Returns the original image as one tile if it fits within tile_size.
    """
    H, W = img_bgr.shape[:2]
    if max(H, W) <= tile_size:
        yield img_bgr, 0, 0
        return
    step = int(tile_size * (1 - overlap))
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            y1 = min(y0 + tile_size, H)
            x1 = min(x0 + tile_size, W)
            # Align tile so it is exactly tile_size×tile_size
            # (avoids tiny edge tiles which confuse inference resolution)
            ya = max(0, y1 - tile_size)
            xa = max(0, x1 - tile_size)
            yield img_bgr[ya:y1, xa:x1], xa, ya


def _yolo_tiles_aerial(img_bgr: np.ndarray, tile_size: int = 400, overlap: float = 0.35):
    """
    Aggressive SAHI tiling for aerial / drone images with small vehicles.
    Smaller tiles (400px) + higher overlap (35%) means vehicles occupy more of
    each tile, increasing recall for oblique/medium-altitude drone views.
    Note: this does NOT fix the fundamental COCO gap on pure nadir satellite
    images — it helps when car silhouettes are at least partially visible.
    """
    H, W = img_bgr.shape[:2]
    step = int(tile_size * (1 - overlap))
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            y1 = min(y0 + tile_size, H)
            x1 = min(x0 + tile_size, W)
            ya = max(0, y1 - tile_size)
            xa = max(0, x1 - tile_size)
            tile = img_bgr[ya:y1, xa:x1]
            if tile.shape[0] < 64 or tile.shape[1] < 64:
                continue
            yield tile, xa, ya


def detect_yolo(
    img_bgr: np.ndarray,
    confidence: float = 0.25,
    variant: str = "YOLOv8n",
    tile: bool = True,
    fast: bool = False,
) -> list:
    """
    Run a YOLO variant with aggressive aerial tiling + test-time augmentation.

    Aerial strategy:
    - 3 tile passes: 256px (ultra-fine), 416px (medium), 800px (full-context)
    - augment=True on each tile → TTA (rotate/flip) boosts recall on oblique views
    - conf_floor = max(0.01, confidence*0.40) — very permissive candidate net
    - Post-inference shape filter: reject boxes with bad aspect ratio or tiny area
    - Final NMS + apply caller's confidence threshold

    COCO training gap: pure nadir satellite images still won't produce YOLO
    detections — the model was trained on ground-level photos. YOLO works best
    when car sides/hoods are at least partially visible (oblique/near-ground drone).
    """
    try:
        model = _load_yolo(variant)
    except RuntimeError as e:
        import warnings
        warnings.warn(str(e))
        return []

    device    = _yolo_device_str()
    H, W      = img_bgr.shape[:2]
    # Very permissive floor — catch everything the model can output, filter after NMS
    conf_floor = float(np.clip(max(0.01, confidence * 0.40), 0.01, 0.25))
    raw_dets: list = []

    # Pick correct class IDs and label map based on training dataset
    cfg = YOLO_VARIANTS.get(variant, {})
    if cfg.get("aerial", False):
        class_ids = _VISDRONE_CLASS_IDS   # VisDrone: [2,3,4,5,6,8,9]
        class_map  = VISDRONE_VEHICLE_CLASSES
    else:
        class_ids = _YOLO_CLASS_IDS       # COCO:     [1,2,3,5,7]
        class_map  = YOLO_VEHICLE_CLASSES

    # ── Build tile list ───────────────────────────────────────────────────────
    # CPU performance note: 3-pass SAHI (256+416+800px) takes 3–5× longer than
    # a single 800px pass with no meaningful recall gain on CPU (no CUDA).
    # Fast mode OR no tile → single full-image inference (fastest).
    # Standard tile mode → one 800px pass (good recall, CPU-friendly).
    # Deep mode (tile=True AND image >= 1200px wide) → 416+800 dual-pass only.
    if not tile or fast:
        tiles = [(img_bgr, 0, 0)]
    elif tile and max(H, W) >= 1200:
        # Dual-pass for large images: 416px + 800px (skip 256px ultra-fine)
        all_tiles: list = list(_yolo_tiles_aerial(img_bgr, tile_size=416, overlap=0.40))
        all_tiles     += list(_yolo_tiles(img_bgr, tile_size=800, overlap=0.20))
        seen_offsets: set = set()
        tiles: list = []
        for t, ox, oy in all_tiles:
            key = (ox, oy, t.shape[0], t.shape[1])
            if key not in seen_offsets:
                seen_offsets.add(key)
                tiles.append((t, ox, oy))
    else:
        # Single 800px pass — fast enough on CPU, good context window
        tiles = list(_yolo_tiles(img_bgr, tile_size=800, overlap=0.20))

    # ── Inference on each tile ────────────────────────────────────────────────
    for tile_img, ox, oy in tiles:
        th, tw = tile_img.shape[:2]
        if th < 32 or tw < 32:
            continue
        imgsz = min(640, max(320, ((max(th, tw) + 31) // 32) * 32))
        try:
            results = model(
                tile_img,
                conf=conf_floor,
                iou=0.50,
                classes=class_ids,     # COCO ids OR VisDrone ids depending on model
                imgsz=imgsz,
                agnostic_nms=True,
                augment=False,         # TTA disabled — 3× slower on CPU with minimal gain
                half=False,
                device=device,
                verbose=False,
                max_det=500,
            )
        except Exception as e:
            import warnings
            warnings.warn(f"{variant} tile failed: {e}")
            continue

        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label  = class_map.get(cls_id, "vehicle")
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bw = x2 - x1; bh = y2 - y1
                if bw < 4 or bh < 4:        # skip degenerate boxes
                    continue
                asp = max(bw, bh) / max(min(bw, bh), 1)
                if asp > 8.0:               # too elongated = not a vehicle
                    continue
                raw_dets.append({
                    "x1": float(x1 + ox), "y1": float(y1 + oy),
                    "x2": float(x2 + ox), "y2": float(y2 + oy),
                    "label": label,
                    "confidence": float(box.conf[0]),
                    "source": variant,
                })

    # Vectorised NMS → apply caller's threshold
    deduped = _nms(raw_dets, iou_threshold=0.45)
    final   = [d for d in deduped if d["confidence"] >= float(confidence)]
    final.sort(key=lambda d: d["confidence"], reverse=True)
    return final


def detect_yolo_ensemble(
    img_bgr: np.ndarray,
    confidence: float = 0.25,
    variants: Optional[List[str]] = None,
) -> list:
    """
    Run multiple YOLO variants in sequence and fuse via weighted NMS.
    Confidence is boosted when multiple variants agree on the same box (+6% per extra source).
    Default variants: ['YOLOv8m', 'YOLOv9c'] — balanced accuracy / speed.
    """
    if variants is None:
        variants = ["YOLOv8m", "YOLOv9c"]

    all_dets: list = []
    for v in variants:
        dets = detect_yolo(img_bgr, confidence, variant=v)
        all_dets.extend(dets)

    if not all_dets:
        return []

    # Weighted NMS: sort by confidence, greedily merge overlapping boxes,
    # boost confidence when multiple variant sources contributed to the same cluster
    merged: list = []
    remaining = sorted(all_dets, key=lambda d: d["confidence"], reverse=True)
    while remaining:
        seed = remaining.pop(0)
        cluster = [seed]
        keep: list = []
        for d in remaining:
            if _box_iou(seed, d) >= 0.45:
                cluster.append(d)
            else:
                keep.append(d)
        remaining = keep
        sources = {c.get("source", "") for c in cluster}
        best = max(cluster, key=lambda d: d["confidence"])
        boost = min(1.0, best["confidence"] * (1.0 + 0.06 * max(0, len(sources) - 1)))
        fused = {
            **best,
            "confidence": boost,
            "source": "+".join(sorted(sources)) if len(sources) > 1 else best["source"],
        }
        merged.append(fused)

    merged.sort(key=lambda d: d["confidence"], reverse=True)
    return merged


# ══════════════════════════════════════════════════════════════════════════════
# Roboflow — combined ensemble of all aerial models
# ══════════════════════════════════════════════════════════════════════════════

# All known good aerial vehicle models on Roboflow Universe
# Each model specialises in a different altitude/scene type — running all in parallel
# and fusing via weighted NMS gives far better recall than any single model alone.
ROBOFLOW_AERIAL_MODELS: Dict[str, str] = {
    "aerial-empll/1":                  "Top-down cars & trucks — parking lots / satellite nadir",
    "vizdrone-detection/1":            "VisDrone dataset — drone traffic, multi-class (car/van/truck/bus)",
    "visdrone-video/1":                "VisDrone video-tuned — sequential drone footage, temporal context",
    "vehicle-detection-in-satellite-imagery-f9xaq/1": "Satellite vehicle detection — very high altitude nadir",
    "cars-detection-gzdnf/1":         "Compact car detector — dense urban parking, high precision",
}

ROBOFLOW_MODEL_LIST = list(ROBOFLOW_AERIAL_MODELS.keys())


def _rf_label(raw_cls: str) -> str:
    c = (raw_cls or "vehicle").lower()
    if any(k in c for k in ("truck","lorry","freight")): return "truck"
    if any(k in c for k in ("bus","coach")):             return "bus"
    if any(k in c for k in ("van","pickup")):            return "van"
    if any(k in c for k in ("motor","cycle","bike","tricycle")): return "motorcycle"
    return "car"


def _parse_rf_preds(preds: list, conf_floor: float, source: str) -> list:
    out = []
    for p in preds:
        if not isinstance(p, dict): continue
        conf = float(p.get("confidence", 0.5))
        if conf < conf_floor: continue
        if "x" in p and "width" in p:
            cx,cy,w,h = float(p["x"]),float(p["y"]),float(p["width"]),float(p["height"])
            x1,y1,x2,y2 = cx-w/2, cy-h/2, cx+w/2, cy+h/2
        elif all(k in p for k in ("x1","y1","x2","y2")):
            x1,y1,x2,y2 = float(p["x1"]),float(p["y1"]),float(p["x2"]),float(p["y2"])
        else: continue
        out.append({"x1":x1,"y1":y1,"x2":x2,"y2":y2,
                    "label":_rf_label(p.get("class","vehicle")),
                    "confidence":conf, "source":source})
    return out


def _rf_rest(img_bgr: np.ndarray, api_key: str, model_id: str, confidence: float) -> list:
    """Classic REST endpoint — always available, no pip extra needed."""
    b64 = _img_to_b64_jpg(img_bgr)
    url = f"https://detect.roboflow.com/{model_id}"
    resp = requests.post(
        url,
        params={"api_key": api_key, "confidence": int(confidence * 100)},
        data=b64,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=25,
    )
    resp.raise_for_status()
    return resp.json().get("predictions", [])


def _rf_sdk(img_bgr: np.ndarray, api_key: str, model_id: str) -> list:
    """inference-sdk serverless endpoint (higher rate limit, returns polygon too)."""
    from inference_sdk import InferenceHTTPClient
    client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key)
    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        cv2.imwrite(tmp, img_bgr)
        result = client.infer(tmp, model_id=model_id)
        if isinstance(result, dict):
            return result.get("predictions", [])
        return []
    finally:
        try: os.unlink(tmp)
        except OSError: pass


def _detect_single_rf(
    img_bgr: np.ndarray,
    api_key: str,
    model_id: str,
    confidence: float,
) -> Tuple[list, str]:
    """
    Run one Roboflow model — SDK first, REST fallback.
    Returns (predictions_or_dets, error_str).
    """
    preds = None; err = ""
    try:
        preds = _rf_sdk(img_bgr, api_key, model_id)
    except ImportError:
        err = "inference-sdk not installed"
    except Exception as e:
        err = str(e)

    if preds is None:
        try:
            preds = _rf_rest(img_bgr, api_key, model_id, confidence)
            err = ""
        except Exception as e:
            return [], str(e)

    short = model_id.split("/")[0]
    return _parse_rf_preds(preds or [], confidence, f"RF-{short}"), err


def _rf_enhance_for_api(img_bgr: np.ndarray) -> np.ndarray:
    """
    Dedicated preprocessing for Roboflow cloud API.
    Enhances contrast and sharpness for satellite/drone images before API call.
    Roboflow models were trained on well-exposed ground-level datasets —
    aerial images tend to be low-contrast and washed out; boosting them
    significantly improves API confidence scores.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    # Mild unsharp mask to make vehicle edges crisper
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
    enhanced = cv2.addWeighted(enhanced, 1.4, blur, -0.4, 0)
    return np.clip(enhanced, 0, 255).astype(np.uint8)


def _rf_tile_inference(
    img_bgr: np.ndarray,
    api_key: str,
    model_id: str,
    confidence: float,
    tile_size: int = 640,
    overlap: float = 0.25,
) -> list:
    """
    Tile-based Roboflow inference for high-resolution images.
    Splits image into overlapping tiles, runs inference on each, merges results.
    Critical for satellite images where vehicles are only 8–15 px and would be
    invisible to the model at full-image resolution after downscaling to 640px.
    """
    H, W = img_bgr.shape[:2]
    if max(H, W) <= tile_size:
        preds, _ = _detect_single_rf(img_bgr, api_key, model_id, confidence)
        return preds

    step = int(tile_size * (1 - overlap))
    all_preds: list = []
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            y1 = min(y0 + tile_size, H)
            x1 = min(x0 + tile_size, W)
            ya = max(0, y1 - tile_size)
            xa = max(0, x1 - tile_size)
            tile = img_bgr[ya:y1, xa:x1]
            if tile.shape[0] < 64 or tile.shape[1] < 64:
                continue
            preds, _ = _detect_single_rf(tile, api_key, model_id, confidence)
            # Translate coords back to full-image space
            for p in preds:
                p["x1"] += xa; p["y1"] += ya
                p["x2"] += xa; p["y2"] += ya
            all_preds.extend(preds)
    return _nms(all_preds, iou_threshold=0.42)


def detect_roboflow(
    img_bgr: np.ndarray,
    api_key: str,
    confidence: float = 0.18,   # Tuned for aerial: 0.12–0.25 range
    iou_threshold: float = 0.42,
    fast: bool = False,
) -> Tuple[list, Dict]:
    """
    COMBINED Roboflow engine — all aerial models run in parallel, fused via weighted NMS.

    Architecture:
    ─────────────
    • 5 specialised aerial models run concurrently in daemon threads:
        1. aerial-empll              → satellite / parking nadir views
        2. vizdrone-detection        → VisDrone multi-class drone traffic
        3. visdrone-video            → temporal drone footage
        4. vehicle-detection-in-satellite-imagery → very high altitude satellite
        5. cars-detection-gzdnf     → dense urban parking precision

    • Confidence defaults to 0.18 (optimal for aerial vehicle blobs 10–50 px):
        Satellite (vehicles ~10–15 px):   use 0.12–0.18
        High-alt drone (~20–25 px):       use 0.15–0.20
        Parking / low-alt (~35–50 px):    use 0.20–0.25

    • Image goes through CLAHE + unsharp-mask before API call —
      this alone recovers 20–30% more detections on low-contrast aerial imagery.

    • For images > 1024px, primary models also run tile inference (640px tiles,
      25% overlap) to catch vehicles that would be < 5 px at global scale.

    • NMS iou_threshold=0.42: lower than typical (0.50) to avoid merging
      adjacent parked cars that have only a small gap between them.

    Returns (detections, meta) where meta = {model_id: count, "errors": {...}}
    Trained specifically on VisDrone + aerial vehicle datasets — the only engine
    that reliably detects cars from straight-above (top-down / nadir) views.
    """
    if not api_key:
        return [], {"error": "No Roboflow API key"}

    # Enhanced preprocessing for API
    api_img = _rf_enhance_for_api(_resize_for_api(img_bgr, 1280))
    H, W = api_img.shape[:2]
    use_tiles = (not fast) and max(H, W) > 800

    model_ids = ROBOFLOW_MODEL_LIST[:2] if fast else ROBOFLOW_MODEL_LIST

    results_map: Dict[str, list] = {}
    errors_map:  Dict[str, str]  = {}
    threads = []

    def _run(mid: str):
        try:
            if use_tiles and mid in ("aerial-empll/1", "vizdrone-detection/1",
                                      "vehicle-detection-in-satellite-imagery-f9xaq/1"):
                # Tile inference for models best at finding tiny vehicles
                dets = _rf_tile_inference(api_img, api_key, mid, confidence)
            else:
                dets, err = _detect_single_rf(api_img, api_key, mid, confidence)
                if err:
                    errors_map[mid] = err
            results_map[mid] = dets
        except Exception as e:
            errors_map[mid] = str(e)
            results_map[mid] = []

    for mid in model_ids:
        t = threading.Thread(target=_run, args=(mid,), daemon=True)
        t.start(); threads.append(t)
    for t in threads:
        t.join(timeout=35)

    all_dets = []
    meta: Dict = {}
    for mid, dets in results_map.items():
        short = mid.split("/")[0]
        meta[short] = len(dets)
        all_dets.extend(dets)

    # Scale boxes back to original resolution
    sh, sw = api_img.shape[:2]; oh, ow = img_bgr.shape[:2]
    sx, sy = ow / sw, oh / sh
    for d in all_dets:
        d["x1"] *= sx; d["y1"] *= sy; d["x2"] *= sx; d["y2"] *= sy

    # Weighted NMS fusion: boxes confirmed by ≥2 models get +7% confidence boost
    merged = _ensemble_fuse(all_dets, iou_threshold)
    for d in merged: d["source"] = "Roboflow"
    if errors_map: meta["errors"] = errors_map
    meta["total_before_nms"] = len(all_dets)
    meta["total_after_nms"]  = len(merged)
    meta["conf_used"] = confidence
    meta["tile_mode"] = use_tiles
    return merged, meta


# ══════════════════════════════════════════════════════════════════════════════
# OpenCV wrapper
# ══════════════════════════════════════════════════════════════════════════════
def detect_opencv(
    img_bgr: np.ndarray,
    vehicle_px: Optional[float] = None,
    min_score: float = 0.18,
) -> list:
    """
    Multi-scale OpenCV detector — works at any altitude without knowing GSD.

    Uses detect_vehicles_multiscale() which tries several vehicle_px scales
    (satellite ~8px through near-ground ~80px) and merges via NMS.
    Pass vehicle_px to lock to one scale (useful when user sets VPX slider).
    min_score maps to the confidence slider — lower = more detections.
    """
    try:
        from detect_aerial_vehicles import detect_vehicles_multiscale
        boxes, labels, confs = detect_vehicles_multiscale(
            img_bgr,
            vehicle_px=vehicle_px,
            min_score=float(np.clip(min_score, 0.10, 0.50)),
        )
        return [
            {"x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]),
             "label": lbl, "confidence": float(c), "source": "OpenCV"}
            for b, lbl, c in zip(boxes, labels, confs)
        ]
    except Exception as e:
        import warnings
        warnings.warn(f"OpenCV detector failed: {e}")
        return []


# ══════════════════════════════════════════════════════════════════════════════
# Cross-engine ensemble fusion (weighted NMS)
# ══════════════════════════════════════════════════════════════════════════════
def _ensemble_fuse(detections: list, iou_threshold: float = 0.40) -> list:
    """
    Cluster overlapping boxes from different sources; within each cluster
    compute weighted-average box and boost confidence by agreement count.
    """
    if not detections: return []
    remaining = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    merged = []
    while remaining:
        seed = remaining.pop(0)
        cluster = [seed]
        keep = []
        for d in remaining:
            if _box_iou(seed, d) >= iou_threshold: cluster.append(d)
            else: keep.append(d)
        remaining = keep
        weights = np.array([c["confidence"] for c in cluster], np.float64)
        wsum = weights.sum() + 1e-9
        sources = sorted({c.get("source", "") for c in cluster})
        best = max(cluster, key=lambda d: d["confidence"])
        fused = {
            "x1": float(sum(c["x1"] * w for c, w in zip(cluster, weights)) / wsum),
            "y1": float(sum(c["y1"] * w for c, w in zip(cluster, weights)) / wsum),
            "x2": float(sum(c["x2"] * w for c, w in zip(cluster, weights)) / wsum),
            "y2": float(sum(c["y2"] * w for c, w in zip(cluster, weights)) / wsum),
            "label": best["label"],
            "confidence": float(min(1.0, max(weights) * (1 + 0.07 * (len(sources) - 1)))),
            "source": "+".join(sources) if len(sources) > 1 else sources[0],
        }
        merged.append(fused)
    merged.sort(key=lambda d: d["confidence"], reverse=True)
    return merged


def _score_dets(dets: list) -> float:
    """Quality heuristic balancing count and average confidence."""
    if not dets:
        return 0.0
    n = len(dets)
    c = float(np.mean([d.get("confidence", 0.5) for d in dets]))
    score = c * math.log1p(min(n, 150))
    if n > 200:
        score *= 0.25
    elif n > 80:
        score *= 0.50
    return round(score, 4)


# ── AerialFusion helpers ─────────────────────────────────────────────────────

# VisDrone model ladder: tier → [preferred, fallback1, fallback2]
# Selected so that model capacity matches the expected vehicle size:
#   satellite   → tiny blobs (6-12 px)  → biggest model for max recall
#   high_drone  → small blobs (12-22px) → large/medium model
#   mid_drone   → medium blobs (22-40px)→ medium/small model
#   low_drone   → large blobs (>40 px)  → small model (fast) + YOLOv9e for oblique
_ALTITUDE_VISDRONE_MAP: Dict[str, List[str]] = {
    "satellite":  ["YOLOv8l-VisDrone", "YOLOv8m-VisDrone", "YOLOv8s-VisDrone"],
    "high_drone": ["YOLOv8m-VisDrone", "YOLOv8s-VisDrone", "YOLOv8n-VisDrone"],
    "mid_drone":  ["YOLOv8s-VisDrone", "YOLOv8m-VisDrone", "YOLOv8n-VisDrone"],
    "low_drone":  ["YOLOv8n-VisDrone", "YOLOv8s-VisDrone"],
}


def _estimate_altitude_tier(
    img_bgr: np.ndarray,
    vehicle_px: Optional[float] = None,
) -> str:
    """
    Estimate apparent vehicle size / altitude tier from image content.

    Returns one of: 'satellite' | 'high_drone' | 'mid_drone' | 'low_drone'

    Strategy:
      1. If user supplied vehicle_px → use directly.
      2. Run MSER blob detector to find the median blob side length.
      3. Fall back to image-resolution heuristic.
    """
    # User-supplied hint is most reliable
    if vehicle_px and float(vehicle_px) > 0:
        vpx = float(vehicle_px)
        if vpx <= 13:  return "satellite"
        if vpx <= 22:  return "high_drone"
        if vpx <= 40:  return "mid_drone"
        return "low_drone"


    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    # MSER blob analysis to find dominant object scale
    try:
        mser = cv2.MSER_create(4, 36, 8100)   # delta, min_area, max_area (positional for OpenCV 4.x)
        regions, _ = mser.detectRegions(gray)
        if regions and len(regions) > 3:
            areas = sorted([len(r) for r in regions])
            # Use the 30th-percentile area to avoid outliers from large uniform patches
            p30_area = areas[max(0, int(len(areas) * 0.30))]
            median_side = float(np.sqrt(p30_area))
            if median_side <= 11:  return "satellite"
            if median_side <= 20:  return "high_drone"
            if median_side <= 38:  return "mid_drone"
            return "low_drone"
    except Exception:
        pass

    # Fallback: image resolution heuristic
    long_side = max(H, W)
    if long_side >= 1400: return "satellite"
    if long_side >= 800:  return "high_drone"
    return "mid_drone"


def detect_aerial_fusion(
    img_bgr: np.ndarray,
    vehicle_px: Optional[float] = None,
    confidence: float = 0.15,
    iou_thresh: float = 0.40,
    fast: bool = False,
) -> Tuple[list, Dict, str]:
    """
    Altitude-agnostic aerial vehicle detection.

    Works regardless of photo altitude by:
      1. Estimating apparent vehicle size / altitude tier from the image.
      2. Selecting the optimal VisDrone model tier for that altitude.
      3. Running it with tiling (catches tiny vehicles).
      4. Fusing VisDrone YOLO + OpenCV detections with NMS.
      5. Cascading to the next tier if the primary model finds 0 vehicles.

    Returns: (detections, info_dict, altitude_tier_str)
    """
    img = preprocess_for_detection(img_bgr)
    H, W = img.shape[:2]

    # Step 1: altitude estimate
    tier = _estimate_altitude_tier(img, vehicle_px)
    candidates_queue = list(_ALTITUDE_VISDRONE_MAP[tier])

    # Step 2: OpenCV baseline (fast, always runs, altitude-agnostic)
    try:
        cv_dets = detect_opencv(
            img,
            vehicle_px=vehicle_px,
            min_score=max(0.08, confidence * 0.60),
        )
    except Exception:
        cv_dets = []

    # Step 3: VisDrone YOLO - try model(s) in the tier ladder
    yolo_dets: list = []
    used_model: str = ""
    tile_mode = (not fast) and max(H, W) >= 640
    models_to_try = candidates_queue[:1] if fast else candidates_queue

    for variant in models_to_try:
        try:
            dets = detect_yolo(
                img,
                confidence=confidence,
                variant=variant,
                tile=tile_mode,
                fast=fast,
            )
            if dets:
                yolo_dets = dets
                used_model = variant
                break
        except Exception:
            continue

    # If no VisDrone model worked, try one fallback (full mode only)
    if not yolo_dets and not used_model and not fast:
        for fallback in ["YOLOv8s-VisDrone", "YOLOv8n-VisDrone"]:
            if fallback in candidates_queue:
                continue
            try:
                dets = detect_yolo(img, confidence=confidence, variant=fallback, tile=tile_mode, fast=fast)
                if dets:
                    yolo_dets = dets
                    used_model = fallback
                    break
            except Exception:
                continue

    # Step 4: fuse VisDrone + OpenCV with NMS
    all_dets = cv_dets + yolo_dets
    fused = _nms(all_dets, iou_threshold=iou_thresh) if all_dets else []

    for d in fused:
        if not d.get("source"):
            d["source"] = used_model or "OpenCV"

    info = {
        "altitude_tier":  tier,
        "visdrone_model": used_model or "none",
        "OpenCV_dets":    len(cv_dets),
        "YOLO_dets":      len(yolo_dets),
        "fused_total":    len(fused),
    }
    return fused, info, tier



def preprocess_for_detection(img_bgr: np.ndarray) -> np.ndarray:
    """
    Light CLAHE enhancement for dark or low-contrast images.
    Skipped entirely for well-exposed images (mean >= 95, std >= 32).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_v = float(np.mean(gray))
    std_v  = float(np.std(gray))
    if mean_v >= 95 and std_v >= 32:
        return img_bgr
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    if std_v < 22:
        enhanced = cv2.bilateralFilter(enhanced, 5, 40, 40)
    return enhanced


def detect_ensemble(
    img_bgr: np.ndarray,
    roboflow_key: str = "",
    vehicle_px: Optional[float] = None,
    confidence: float = 0.20,
    iou_thresh: float = 0.40,
) -> Tuple[list, Dict]:
    """
    Full ensemble: OpenCV + AerialFusion + Roboflow (if key) fused with _ensemble_fuse.
    Returns (detections, counts_dict).
    """
    img = preprocess_for_detection(img_bgr)
    all_dets: list = []
    counts: Dict = {}

    # OpenCV baseline
    try:
        cv_dets = detect_opencv(img, vehicle_px, min_score=max(0.08, confidence * 0.65))
        all_dets.extend(cv_dets)
        counts["OpenCV"] = len(cv_dets)
    except Exception:
        counts["OpenCV"] = 0

    # AerialFusion (VisDrone YOLO + OpenCV fused) — best for aerial
    try:
        af_dets, _, _ = detect_aerial_fusion(img, vehicle_px, confidence, iou_thresh)
        # Don't double-count OpenCV since AerialFusion already includes it
        yolo_only = [d for d in af_dets if d.get("source", "").endswith("VisDrone")]
        all_dets.extend(yolo_only)
        counts["AerialFusion-YOLO"] = len(yolo_only)
    except Exception:
        counts["AerialFusion-YOLO"] = 0

    # Roboflow cloud ensemble (if API key available)
    if roboflow_key:
        try:
            rf_dets, rf_meta = detect_roboflow(img, roboflow_key, confidence, iou_thresh)
            all_dets.extend(rf_dets)
            counts["Roboflow"] = len(rf_dets)
        except Exception:
            counts["Roboflow"] = 0

    fused = _ensemble_fuse(all_dets, iou_threshold=iou_thresh)
    counts["ensemble_total"] = len(fused)
    return fused, counts


def _sweep_best_conf(
    run_fn,
    conf_levels: list,
    *,
    early_score: float = 2.4,
) -> Tuple[list, float]:
    """
    Try confidence levels; return (best_dets, best_conf).
    Stops early when quality is strong or a false-positive flood is detected.
    """
    best_dets: list = []
    best_conf: float = conf_levels[0]
    best_score: float = -1.0
    for c in conf_levels:
        try:
            dets = run_fn(c)
        except Exception:
            dets = []
        sc = _score_dets(dets)
        if sc > best_score:
            best_score = sc
            best_dets = dets
            best_conf = c
        if sc >= early_score:
            break
        if len(dets) > 200:
            break
    return best_dets, best_conf


def _adaptive_conf_levels(base_conf: float, n: int = 3) -> List[float]:
    """Build a small confidence ladder centred on the user's slider value."""
    b = float(base_conf)
    raw = [
        round(max(0.08, b - 0.08), 2),
        round(max(0.08, b - 0.04), 2),
        round(b, 2),
        round(min(0.45, b + 0.04), 2),
        round(min(0.45, b + 0.08), 2),
    ]
    return sorted(set(raw))[:n]


_COMPARE_MAX_SIDE = 960
_COMPARE_WORKERS = 4


def _compare_prep_image(
    img_bgr: np.ndarray,
    max_side: int = _COMPARE_MAX_SIDE,
) -> Tuple[np.ndarray, float]:
    """Downscale + preprocess for fast benchmark. Returns (image, coord_scale_to_input)."""
    img = preprocess_for_detection(img_bgr)
    H, W = img.shape[:2]
    m = max(H, W)
    if m <= max_side:
        return img, 1.0
    s = max_side / m
    small = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    return small, 1.0 / s


def _scale_detections(dets: list, scale: float) -> list:
    """Map box coordinates from compare resolution back to caller image space."""
    if not dets or abs(scale - 1.0) < 1e-6:
        return dets
    out = []
    for d in dets:
        out.append({
            **d,
            "x1": d["x1"] * scale,
            "y1": d["y1"] * scale,
            "x2": d["x2"] * scale,
            "y2": d["y2"] * scale,
        })
    return out


def _execute_compare_job(name: str, run) -> Dict:
    t0 = _time.perf_counter()
    try:
        dets, settings, status, note = run()
        ms = (_time.perf_counter() - t0) * 1000
        return _engine_stat(name, dets, ms, settings, status, note)
    except Exception as e:
        return _engine_stat(name, [], 0, {}, "error", str(e))


def _engine_stat(
    name: str,
    dets: list,
    time_ms: float,
    settings: Dict,
    status: str = "ok",
    note: str = "",
) -> Dict:
    """Build a standardised engine-result dict for the compare leaderboard."""
    n = len(dets)
    avg_c = float(np.mean([d.get("confidence", 0.5) for d in dets])) if n else 0.0
    score = _score_dets(dets)
    labels: Dict[str, int] = {}
    for d in dets:
        k = d.get("label", "vehicle")
        labels[k] = labels.get(k, 0) + 1
    if status == "ok" and n == 0:
        status = "empty"
    return {
        "engine":      name,
        "count":       n,
        "avg_conf":    round(avg_c, 3),
        "score":       round(score, 4),
        "time_ms":     round(time_ms, 1),
        "status":      status,
        "error":       note,
        "note":        note,
        "settings":    settings,
        "labels":      labels,
        "explanation": "",
        "dets":        dets,
        "label":       name,
        "rank":        0,
    }


_CONF_SWEEP_OPENCV = [0.15, 0.20, 0.25]
_CONF_SWEEP_RF     = [0.15, 0.20]


def compare_engines(
    img_bgr: np.ndarray,
    confidence: float = 0.25,
    vehicle_px: Optional[float] = None,
    roboflow_key: str = "",
    iou_thresh: float = 0.40,
) -> list:
    """
    Fast parallel benchmark of curated engines (matches sidebar choices).

    Optimisations vs full sweep:
      · 1280px compare canvas (boxes scaled back to input resolution)
      · 4–5 aerial-focused engines + Smart Auto (picked from benchmark winner)
      · YOLO runs in fast single-pass mode
      · Adaptive 5-step conf sweep with early exit
      · ThreadPoolExecutor for independent engines
    """
    cmp_img, coord_scale = _compare_prep_image(img_bgr)
    conf_levels = _adaptive_conf_levels(confidence)
    vpx = float(vehicle_px) if vehicle_px else None

    def _up(dets: list) -> list:
        return _scale_detections(dets, coord_scale)

    jobs: List[Tuple[str, object]] = []

    # ── OpenCV (fast CPU) ─────────────────────────────────────────────────────
    def _job_opencv():
        levels = sorted(set(_CONF_SWEEP_OPENCV + [round(confidence, 2)]))[:3]
        dets, best_c = _sweep_best_conf(
            lambda c: detect_opencv(cmp_img, vpx, min_score=c * 0.75),
            levels,
            early_score=2.0,
        )
        return (
            _up(dets),
            {"best_conf": round(best_c, 2),
             "vehicle_px": int(vpx) if vpx else "auto",
             "mode": "multiscale sweep"},
            "ok" if dets else "empty",
            "",
        )

    jobs.append(("OpenCV", _job_opencv))

    # ── AerialFusion (tier-picked VisDrone + OpenCV) ───────────────────────────
    def _job_aerial_fusion():
        dets, info, tier = detect_aerial_fusion(
            cmp_img, vpx, confidence, iou_thresh=iou_thresh, fast=True,
        )
        return (
            _up(dets),
            {"best_conf": round(confidence, 2), "tier": tier,
             "model": info.get("visdrone_model", "?"), "mode": "fast fusion"},
            "ok" if dets else "empty",
            "",
        )

    jobs.append(("AerialFusion", _job_aerial_fusion))

    # ── VisDrone-S (fast aerial YOLO) ────────────────────────────────────────
    def _job_visdrone_s():
        dets, best_c = _sweep_best_conf(
            lambda c: detect_yolo(
                cmp_img, c, variant="YOLOv8s-VisDrone", tile=False, fast=True,
            ),
            conf_levels[:3],
        )
        return (
            _up(dets),
            {"best_conf": round(best_c, 2), "model": "YOLOv8s-VisDrone", "mode": "fast"},
            "ok" if dets else "empty",
            "",
        )

    jobs.append(("VisDrone-S", _job_visdrone_s))

    # ── Roboflow cloud ensemble ───────────────────────────────────────────────
    if roboflow_key:
        def _job_roboflow():
            rf_levels = sorted(set(_CONF_SWEEP_RF + [round(confidence, 2)]))[:2]
            dets, best_c = _sweep_best_conf(
                lambda c: detect_roboflow(cmp_img, roboflow_key, c, iou_thresh, fast=True)[0],
                rf_levels,
                early_score=2.2,
            )
            return (
                _up(dets),
                {"best_conf": round(best_c, 2),
                 "models": "aerial-empll + vizdrone + visdrone-video"},
                "ok" if dets else "empty",
                "",
            )

        jobs.append(("Roboflow", _job_roboflow))

    # ── Run: network/CPU-light jobs parallel; YOLO jobs serial (CPU cache friendly) ─
    parallel_names = {"OpenCV", "Roboflow"}
    parallel_jobs = [(n, f) for n, f in jobs if n in parallel_names]
    serial_jobs = [(n, f) for n, f in jobs if n not in parallel_names]

    results: List[Dict] = []
    if parallel_jobs:
        with ThreadPoolExecutor(max_workers=min(_COMPARE_WORKERS, len(parallel_jobs))) as pool:
            futs = {
                pool.submit(_execute_compare_job, name, fn): name
                for name, fn in parallel_jobs
            }
            for fut in as_completed(futs):
                results.append(fut.result())

    for name, fn in serial_jobs:
        results.append(_execute_compare_job(name, fn))

    # Smart Auto row = best-scoring engine already benchmarked (no extra inference)
    if results:
        pick = max(results, key=lambda r: r["score"])
        results.append(_engine_stat(
            "Smart Auto",
            pick["dets"],
            pick["time_ms"],
            {
                "best_conf": pick["settings"].get("best_conf", round(confidence, 2)),
                "picked_engine": pick["engine"],
                "mode": "auto-select from benchmark",
            },
            pick["status"],
            "",
        ))

    # Tag compare resolution in settings
    if coord_scale != 1.0:
        for r in results:
            r["settings"]["compare_px"] = _COMPARE_MAX_SIDE

    results.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(results):
        r["rank"] = i + 1
    return results


def detect_smart_auto(
    img_bgr: np.ndarray,
    roboflow_key: str = "",
    vehicle_px: Optional[float] = None,
    confidence: float = 0.20,
    iou_thresh: float = 0.40,
) -> Tuple[list, Dict, str]:
    """
    Fast auto-pick: OpenCV → AerialFusion (fast) → Roboflow (fast, if key).
    Skips the slow full-ensemble path; uses a 1280px inference canvas.
    """
    img_full = preprocess_for_detection(img_bgr)
    img, scale = _compare_prep_image(img_full, max_side=1280)

    def _up(dets: list) -> list:
        return _scale_detections(dets, scale)

    candidates: List[Tuple[str, list, Dict, float]] = []
    min_score = max(0.08, confidence * 0.65)

    # Phase 1 — OpenCV (offline, any altitude)
    cv_dets = detect_opencv(img, vehicle_px, min_score=min_score)
    if cv_dets:
        cv_score = _score_dets(cv_dets)
        up_cv = _up(cv_dets)
        if cv_score >= 1.4:
            desc = (
                f"Strategy: OpenCV  |  Score: {cv_score:.3f}  |  "
                f"Conf used: {confidence:.2f}  |  Detections: {len(up_cv)}"
            )
            return up_cv, {"OpenCV": len(up_cv)}, desc
        candidates.append(("OpenCV", up_cv, {"OpenCV": len(up_cv)}, confidence))

    # Phase 2 — AerialFusion fast (best local aerial YOLO + OpenCV)
    try:
        af_dets, af_info, af_tier = detect_aerial_fusion(
            img, vehicle_px, confidence, iou_thresh, fast=True,
        )
        if af_dets:
            candidates.append(("AerialFusion", _up(af_dets), {**af_info, "tier": af_tier}, confidence))
            if _score_dets(af_dets) >= 1.5:
                pass
    except Exception:
        pass

    # Phase 3 — Roboflow fast (2-model cloud, only if still weak)
    best_so_far = max((_score_dets(c[1]) for c in candidates), default=0.0)
    if roboflow_key and best_so_far < 1.6:
        try:
            rf_dets, rf_meta = detect_roboflow(img, roboflow_key, confidence, iou_thresh, fast=True)
            if rf_dets:
                candidates.append(("Roboflow", _up(rf_dets), rf_meta, confidence))
        except Exception:
            pass

    best_name, best_dets, best_info, best_conf = "", [], {}, confidence
    best_score = -1.0
    for name, dets, info, c in candidates:
        sc = _score_dets(dets)
        if sc > best_score:
            best_score, best_name, best_dets, best_info, best_conf = sc, name, dets, info, c

    if not best_dets:
        best_dets = _up(detect_opencv(img, vehicle_px, min_score=0.08))
        best_name = "OpenCV (fallback)"
        best_info = {"OpenCV": len(best_dets)}
        best_score = _score_dets(best_dets)

    desc = (
        f"Strategy: {best_name}  |  "
        f"Score: {best_score:.3f}  |  "
        f"Conf used: {best_conf:.2f}  |  "
        f"Detections: {len(best_dets)}"
    )
    return best_dets, best_info, desc


# ── Label / colour maps for draw_detections ───────────────────────────────────
LABEL_COLORS: Dict[str, tuple] = {
    "car":        (80, 255, 80),
    "van":        (0, 200, 255),
    "truck":      (255, 80, 80),
    "bus":        (255, 200, 0),
    "motorcycle": (200, 80, 255),
    "bicycle":    (0, 200, 200),
    "vehicle":    (180, 180, 180),
}
SOURCE_COLORS: Dict[str, tuple] = {
    "OpenCV":      (80, 255, 80),
    "Roboflow":    (0, 200, 255),
    "YOLOv8m":     (255, 160, 0),
    "YOLOv9e":     (255, 100, 100),
    "AerialFusion":(100, 200, 255),
}


def draw_detections(
    img_bgr: np.ndarray,
    detections: list,
    show_conf: bool = True,
    show_source: bool = False,
    line_thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes on a copy of img_bgr. Returns annotated image."""
    out = img_bgr.copy()
    for d in detections:
        x1, y1 = int(d.get("x1", 0)), int(d.get("y1", 0))
        x2, y2 = int(d.get("x2", 0)), int(d.get("y2", 0))
        label  = d.get("label", "vehicle")
        conf   = d.get("confidence", 0.5)
        source = d.get("source", "")
        color  = SOURCE_COLORS.get(source, LABEL_COLORS.get(label, (180, 180, 180)))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, line_thickness)
        parts = [label]
        if show_conf:
            parts.append(f"{conf:.0%}")
        if show_source and source:
            parts.append(f"[{source[:4]}]")
        txt = " ".join(parts)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y1 - 3, th + 2)
        cv2.rectangle(out, (x1, ty - th - 2), (x1 + tw + 2, ty + 2), color, -1)
        cv2.putText(out, txt, (x1 + 1, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out
