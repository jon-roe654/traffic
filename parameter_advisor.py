"""
parameter_advisor.py  ─  ATIS-XAI v3
======================================
Recommends optimal detection parameters for any uploaded aerial image.

Two-layer approach:
  1. Fast heuristic pass  (always runs, < 0.3 s)
  2. Live engine probe    (optional, ~2 s, gives actual detection counts)
  3. Trained ML model     (GradientBoosting + RandomForest, auto-trains on first use)

The ML model is trained on ~3 000 synthetic samples that encode the
relationship between image features and the best engine / threshold for
each scene type.  It is persisted to param_model.pkl so subsequent
runs are instant.
"""

from __future__ import annotations

import cv2
import json
import math
import os
import pickle
import threading
import warnings
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=UserWarning)

# ── Paths ──────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
MODEL_PATH = HERE / "param_model.pkl"

# ══════════════════════════════════════════════════════════════════════════════
# ENGINE DEFAULTS  ─  best parameters per engine, derived from scene templates
# ══════════════════════════════════════════════════════════════════════════════
# Each entry:
#   conf  — Min confidence slider value
#   vpx   — Vehicle size in px  (0 = Auto)
#   nms   — NMS overlap threshold
#   scenes — image types this engine handles best
#   notes — one-line guidance shown in the sidebar hint
ENGINE_DEFAULTS: Dict[str, Dict] = {
    "Smart Auto": {
        "conf": 0.18, "vpx": 0, "nms": 0.38,
        "conf_range": (0.12, 0.28),
        "vpx_guide":  "0 = Auto (recommended) — engine picks scale internally",
        "scenes": ["any image type", "unknown altitude", "submission demo"],
        "notes": (
            "Recommended default. Tries Ensemble, Roboflow, OpenCV, and YOLO at "
            "multiple confidence levels and returns the best-scoring result. "
            "Works on satellite, drone, and parking-lot images without manual tuning."
        ),
    },
    "OpenCV": {
        "conf": 0.25, "vpx": 0, "nms": 0.45,
        "conf_range": (0.18, 0.38),
        "vpx_guide":  "0 = Auto multi-scale (recommended) · 12 satellite · 35 drone · 55 parking",
        "scenes": ["satellite top-down", "drone any altitude", "rural sparse", "offline / no internet"],
        "notes": (
            "Leave Vehicle px at 0 for auto multi-scale detection — works at any altitude. "
            "Only set a fixed px if you know the exact vehicle size. Raise conf above 0.35 to reduce false positives."
        ),
    },
    "YOLOv8n": {
        "conf": 0.20, "vpx": 0, "nms": 0.45,
        "conf_range": (0.15, 0.30),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["speed-critical", "oblique drone", "small images"],
        "notes": (
            "Fastest model (3.2 M params, 80+ FPS). Low conf 0.15–0.20 is safe — "
            "NMS will clean up duplicates. Works best when car sides are visible (not top-down)."
        ),
    },
    "YOLOv8m": {
        "conf": 0.25, "vpx": 0, "nms": 0.42,
        "conf_range": (0.20, 0.35),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["parking lots", "low-altitude drone", "small images"],
        "notes": (
            "Best single-YOLO default. Use conf 0.20–0.25 for dense parking, "
            "0.30–0.35 for highway/oblique where false hits are costly."
        ),
    },
    "YOLOv8l": {
        "conf": 0.25, "vpx": 0, "nms": 0.40,
        "conf_range": (0.20, 0.35),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["highway oblique", "high contrast", "high-resolution images"],
        "notes": (
            "Highest accuracy in the YOLOv8 family (43.7 M params, mAP50 52.9). "
            "Use for large images where inference time is acceptable. "
            "Good for high-contrast daytime images with large visible vehicles."
        ),
    },
    "YOLOv9c": {
        "conf": 0.22, "vpx": 0, "nms": 0.40,
        "conf_range": (0.18, 0.30),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["medium-altitude drone", "mixed urban/suburban"],
        "notes": (
            "GELAN architecture gives better gradient flow — typically 0.5–1% higher mAP "
            "than YOLOv8m at similar speed. Good default for 50–150 m drone altitude."
        ),
    },
    "YOLOv8x": {
        "conf": 0.25, "vpx": 0, "nms": 0.40,
        "conf_range": (0.20, 0.35),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["high-resolution images", "oblique drone", "precision-critical"],
        "notes": (
            "Largest YOLOv8 (68.2M params, mAP50 53.9). Use when accuracy matters more than speed. "
            "GPU strongly recommended. Ideal for large-format aerial images."
        ),
    },
    "YOLOv9e": {
        "conf": 0.22, "vpx": 0, "nms": 0.38,
        "conf_range": (0.18, 0.32),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["dense scenes", "complex urban", "maximum YOLO accuracy"],
        "notes": (
            "Best YOLOv9 model (58M params, mAP50 55.6). Programmable Gradient Information (PGI) "
            "reduces information bottleneck — better recall in crowded/occluded scenes."
        ),
    },
    "YOLO11m": {
        "conf": 0.22, "vpx": 0, "nms": 0.40,
        "conf_range": (0.18, 0.30),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["general purpose", "best single-model accuracy"],
        "notes": (
            "Latest Ultralytics architecture (C3k2 + PSA attention, mAP50 51.5). "
            "Best overall accuracy–speed tradeoff among all YOLO variants. "
            "Requires ultralytics ≥ 8.3.0."
        ),
    },
    "YOLO11l": {
        "conf": 0.22, "vpx": 0, "nms": 0.38,
        "conf_range": (0.18, 0.30),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["aerial surveys", "dense parking", "high-detail images"],
        "notes": (
            "YOLO11 Large (mAP50 53.4). Larger C3k2 blocks give better recall on small vehicles "
            "in complex aerial scenes. Good for mid-altitude drone surveys. Requires ultralytics ≥ 8.3.0."
        ),
    },
    "YOLO11x": {
        "conf": 0.20, "vpx": 0, "nms": 0.38,
        "conf_range": (0.15, 0.30),
        "vpx_guide":  "Leave at 0 — YOLO sizes boxes automatically",
        "scenes": ["offline post-processing", "maximum accuracy", "satellite validation"],
        "notes": (
            "YOLO11 XLarge (56.9M params, mAP50 54.7). Flagship model — highest accuracy but slowest. "
            "Ideal for offline analysis of satellite images where time is not critical."
        ),
    },
    "YOLOv8n-VisDrone": {
        "conf": 0.15, "vpx": 0, "nms": 0.45,
        "conf_range": (0.10, 0.25),
        "vpx_guide":  "Leave at 0 — VisDrone model auto-sizes for any altitude",
        "scenes": ["satellite", "nadir top-down", "high-altitude drone", "any aerial image"],
        "notes": (
            "✈ AERIAL-TRAINED on VisDrone-DET 2019. Detects car rooftops from directly above — "
            "the COCO gap does NOT apply. Use conf 0.10–0.15 for high altitudes where vehicles "
            "are small. Best for satellite and high-alt drone images. Downloads from HuggingFace on first use."
        ),
    },
    "YOLOv8s-VisDrone": {
        "conf": 0.15, "vpx": 0, "nms": 0.42,
        "conf_range": (0.10, 0.22),
        "vpx_guide":  "Leave at 0 — VisDrone model auto-sizes for any altitude",
        "scenes": ["satellite", "nadir top-down", "drone any altitude", "dense urban aerial"],
        "notes": (
            "✈ AERIAL-TRAINED on VisDrone-DET 2019 (11.2M params — 3.5× larger than nano). "
            "Used internally by AerialFusion for medium-altitude tier. "
            "Downloads from HuggingFace (mshamrai/yolov8s-visdrone) on first use."
        ),
    },
    "YOLOv8m-VisDrone": {
        "conf": 0.15, "vpx": 0, "nms": 0.40,
        "conf_range": (0.10, 0.22),
        "vpx_guide":  "Leave at 0 — VisDrone model auto-sizes for any altitude",
        "scenes": ["high-altitude drone", "satellite", "dense urban aerial"],
        "notes": (
            "✈ AERIAL-TRAINED on VisDrone-DET 2019 (25.9M params). "
            "Balances speed and accuracy — used by AerialFusion for high-drone tier. "
            "Downloads from HuggingFace (mshamrai/yolov8m-visdrone) on first use."
        ),
    },
    "YOLOv8l-VisDrone": {
        "conf": 0.14, "vpx": 0, "nms": 0.38,
        "conf_range": (0.10, 0.20),
        "vpx_guide":  "Leave at 0 — VisDrone model auto-sizes for any altitude",
        "scenes": ["satellite", "very high altitude drone", "max recall aerial"],
        "notes": (
            "✈ AERIAL-TRAINED on VisDrone-DET 2019 (43.7M params). "
            "Highest accuracy in the mshamrai VisDrone family. Use when you need "
            "the best possible recall on satellite/very-high-altitude images. "
            "Downloads from HuggingFace (mshamrai/yolov8l-visdrone) on first use."
        ),
    },
    "YOLOv8x-VisDrone": {
        "conf": 0.13, "vpx": 0, "nms": 0.38,
        "conf_range": (0.10, 0.20),
        "vpx_guide":  "Leave at 0 — VisDrone model auto-sizes for any altitude",
        "scenes": ["satellite", "very high altitude", "precision-critical aerial"],
        "notes": (
            "✈ AERIAL-TRAINED on VisDrone-DET 2019 (68.2M params). "
            "Maximum-capacity VisDrone model. Very slow on CPU — use VisDrone-L or AerialFusion "
            "for interactive use. Downloads from HuggingFace (mshamrai/yolov8x-visdrone) on first use."
        ),
    },
    "AerialFusion": {
        "conf": 0.15, "vpx": 0, "nms": 0.40,
        "conf_range": (0.10, 0.22),
        "vpx_guide":  "0 = Auto (strongly recommended) — engine estimates altitude from image",
        "scenes": [
            "satellite top-down", "high-altitude drone", "medium drone", "low drone",
            "oblique aerial", "any altitude",
        ],
        "notes": (
            "🌍 ALTITUDE-AGNOSTIC fusion engine. "
            "Automatically estimates apparent vehicle size from the image, selects the best "
            "VisDrone model tier (n/s/m/l), runs it with tiling, then fuses the result with "
            "OpenCV detections using NMS. Works at any altitude without manual tuning. "
            "★ Recommended default for all aerial images. "
            "Requires HuggingFace download on first use (~25–44 MB depending on tier)."
        ),
    },
    "VisDrone-L": {
        "conf": 0.14, "vpx": 0, "nms": 0.38,
        "conf_range": (0.10, 0.22),
        "vpx_guide":  "Leave at 0 — VisDrone model auto-sizes for any altitude",
        "scenes": ["satellite", "high-altitude drone", "max accuracy aerial"],
        "notes": (
            "✈ YOLOv8l aerial-trained (43.7M params). "
            "Highest accuracy single-model option for satellite and high-alt drone imagery. "
            "Slower than AerialFusion but maximises recall at the cost of inference time. "
            "Downloads from HuggingFace (mshamrai/yolov8l-visdrone) on first use."
        ),
    },
    "YOLO-Ensemble": {
        "conf": 0.22, "vpx": 0, "nms": 0.38,
        "conf_range": (0.18, 0.28),
        "vpx_guide":  "Leave at 0 — ensemble aligns boxes internally",
        "scenes": ["oblique drone", "medium-altitude", "mixed visibility"],
        "notes": (
            "Runs YOLOv8m + YOLOv9c simultaneously — confidence boosted when both agree. "
            "Use tighter NMS (0.35–0.40) since consensus fusion already removes obvious duplicates."
        ),
    },
    "Roboflow": {
        "conf": 0.18, "vpx": 12, "nms": 0.42,
        "conf_range": (0.12, 0.25),
        "vpx_guide":  "10–15 satellite · 20–25 high-alt drone · 35–50 parking",
        "scenes": ["satellite", "high-altitude drone", "low-light", "fog", "top-down aerial",
                   "nadir view", "parking lot top-down", "urban overhead"],
        "notes": (
            "☁ CLOUD ENSEMBLE — 5 aerial models run in parallel, fused by weighted NMS.\n"
            "• Satellite (vehicles ~10–15 px): conf 0.12–0.18, NMS 0.42\n"
            "• High-altitude drone (~20–25 px): conf 0.15–0.20, NMS 0.42\n"
            "• Parking lot / low-alt (~35–50 px): conf 0.20–0.25, NMS 0.40\n"
            "• Foggy / low-light: lower conf to 0.12, raise NMS to 0.45\n"
            "Trained specifically on VisDrone + aerial vehicle datasets — the only engine "
            "that reliably detects cars from straight-above (top-down / nadir) views. "
            "Image preprocessing: CLAHE + unsharp-mask applied before API call to boost "
            "contrast — recovers 20–30% more detections on washed-out aerial imagery. "
            "Tile mode activates automatically for images > 800 px to prevent tiny vehicles "
            "being missed after global downscaling. Boxes confirmed by ≥2 models get +7% confidence boost."
        ),
    },
    "Ensemble": {
        "conf": 0.20, "vpx": 20, "nms": 0.36,
        "conf_range": (0.15, 0.25),
        "vpx_guide":  "20–25 for most aerial images",
        "scenes": ["dense urban", "maximum recall", "any scene type"],
        "notes": (
            "All engines combined: OpenCV + YOLOv8m + YOLOv9c + Roboflow(×3). "
            "Use tightest NMS (0.32–0.38) — the multi-source fusion already eliminates "
            "most duplicates through confidence-weighted merging."
        ),
    },
}



# ══════════════════════════════════════════════════════════════════════════════
# PER-IMAGE-TYPE SETTINGS GUIDE  ─  shown in sidebar engine info panel
# Each engine has a dict of image types → {conf, vpx, nms, tip}
# ══════════════════════════════════════════════════════════════════════════════
ENGINE_IMAGE_GUIDE: Dict[str, Dict] = {

    "Roboflow": {
        "description": (
            "☁ 5-model cloud ensemble trained on VisDrone + aerial vehicle datasets.\n"
            "The ONLY engine that reliably detects vehicles from pure top-down (nadir) views.\n"
            "Runs aerial-empll · vizdrone-detection · visdrone-video · satellite-imagery · cars-detection\n"
            "All in parallel → fused by weighted NMS (≥2 models agreeing = +7% confidence boost)."
        ),
        "models_used": [
            "aerial-empll/1                    — top-down cars & trucks, parking/satellite",
            "vizdrone-detection/1              — VisDrone multi-class (car/van/truck/bus/motor)",
            "visdrone-video/1                  — VisDrone video-tuned, temporal context",
            "vehicle-detection-in-satellite-imagery/1 — very high altitude nadir satellite",
            "cars-detection-gzdnf/1            — dense urban parking, high precision",
        ],
        "image_types": {
            "🛰️ Satellite (>500 m AGL)": {
                "conf": "0.12–0.18",  "nms": "0.42",
                "vpx": "10–15 px",
                "tip": "Very low conf catches tiny 10-px vehicle blobs. Tile mode auto-activates. CLAHE boost helps washed-out satellite imagery.",
            },
            "✈ High-Alt Drone (200–500 m)": {
                "conf": "0.15–0.20", "nms": "0.42",
                "vpx": "20–25 px",
                "tip": "Use 0.15 to start, raise to 0.20 if too many false hits on rooftop patterns.",
            },
            "🚁 Mid-Alt Drone (50–200 m)": {
                "conf": "0.18–0.22", "nms": "0.40",
                "vpx": "25–40 px",
                "tip": "Balanced setting. VisDrone models designed for this altitude range.",
            },
            "🅿️ Parking Lot / Low-Alt (<50 m)": {
                "conf": "0.20–0.25", "nms": "0.40",
                "vpx": "35–50 px",
                "tip": "Raise NMS to 0.45 in tightly packed lots to avoid splitting one car into two detections.",
            },
            "🌫️ Low-Light / Foggy": {
                "conf": "0.12–0.15", "nms": "0.45",
                "vpx": "auto",
                "tip": "CLAHE preprocessing is applied automatically — helps fog-filtered images. Go lower conf.",
            },
        },
    },

    "OpenCV": {
        "description": (
            "🖥️ Offline multi-scale CPU detector — no internet or API key required.\n"
            "Uses MSER blob analysis + Canny edge contours + HOG-like feature matching.\n"
            "Multi-scale sweep tries vehicle sizes from 8 px (satellite) to 80 px (near-ground).\n"
            "Works at any altitude; best results with high-contrast well-lit images."
        ),
        "models_used": [
            "detect_vehicles_multiscale() — custom MSER + contour pipeline",
            "No neural network — fully classical computer vision",
        ],
        "image_types": {
            "🛰️ Satellite (>500 m AGL)": {
                "conf": "0.18–0.25", "nms": "0.45",
                "vpx": "8–12 px or 0 (auto)",
                "tip": "Set vpx=10 if vehicles are known small blobs. Auto multi-scale covers this well.",
            },
            "✈ High-Alt Drone (200–500 m)": {
                "conf": "0.20–0.28", "nms": "0.42",
                "vpx": "15–25 px or 0 (auto)",
                "tip": "OpenCV excels at altitude with high contrast scenes. Keep conf 0.20–0.25 to avoid rooftop false hits.",
            },
            "🚁 Mid-Alt Drone (50–200 m)": {
                "conf": "0.22–0.30", "nms": "0.40",
                "vpx": "25–40 px or 0 (auto)",
                "tip": "Standard operating range for OpenCV. Leave vpx=0 for auto-scale sweep.",
            },
            "🅿️ Parking Lot / Low-Alt (<50 m)": {
                "conf": "0.28–0.38", "nms": "0.40",
                "vpx": "40–60 px",
                "tip": "Raise conf to avoid detecting parking space markings as vehicles. Fix vpx to expected car size.",
            },
            "🌙 Night / Thermal": {
                "conf": "0.15–0.20", "nms": "0.45",
                "vpx": "auto",
                "tip": "CLAHE is applied automatically for dark images. OpenCV relies on contrast, not colour — works on thermal IR.",
            },
        },
    },

    "AerialFusion": {
        "description": (
            "🌍 Altitude-agnostic fusion engine — works at ANY altitude without manual tuning.\n"
            "Step 1: Estimates apparent vehicle size from MSER blobs → picks altitude tier.\n"
            "Step 2: Runs the optimal VisDrone model (n/s/m/l) for that tier with SAHI tiling.\n"
            "Step 3: Fuses VisDrone YOLO + OpenCV detections via weighted NMS.\n"
            "★ Recommended default — no guessing required."
        ),
        "models_used": [
            "YOLOv8n-VisDrone  — satellite tier  (tiny blobs, max altitude)",
            "YOLOv8s-VisDrone  — high-drone tier  (20–25 px vehicles)",
            "YOLOv8m-VisDrone  — mid-drone tier   (25–40 px vehicles)",
            "YOLOv8l-VisDrone  — low-drone tier   (>40 px vehicles)",
            "OpenCV            — baseline detector fused with YOLO results",
        ],
        "image_types": {
            "🛰️ Satellite":       {"conf": "0.13–0.18", "nms": "0.40", "vpx": "0 (auto)", "tip": "Engine auto-selects YOLOv8l-VisDrone for satellite tier."},
            "✈ High-Alt Drone":   {"conf": "0.15–0.20", "nms": "0.40", "vpx": "0 (auto)", "tip": "Auto-selects YOLOv8m-VisDrone. Keep vpx=0."},
            "🚁 Mid-Alt Drone":   {"conf": "0.15–0.20", "nms": "0.40", "vpx": "0 (auto)", "tip": "Auto-selects YOLOv8s-VisDrone."},
            "🅿️ Parking / Low":   {"conf": "0.18–0.22", "nms": "0.38", "vpx": "0 (auto)", "tip": "Auto-selects YOLOv8n-VisDrone + OpenCV for this tier."},
            "Any / Unknown":      {"conf": "0.15", "nms": "0.40", "vpx": "0 (auto)", "tip": "Default — engine figures it out."},
        },
    },

    "VisDrone-L": {
        "description": (
            "✈ YOLOv8l fine-tuned on VisDrone-DET 2019 (43.7M params).\n"
            "Highest-accuracy single VisDrone model. Detects: car, van, truck, bus, motor, bicycle.\n"
            "SAHI tiling: 400 px tiles, 35% overlap — catches vehicles as small as 6 px.\n"
            "Slower than AerialFusion but maximum recall for satellite/very-high-altitude."
        ),
        "models_used": [
            "YOLOv8l-VisDrone (mshamrai/yolov8l-visdrone on HuggingFace)",
            "Classes: car(3), van(4), truck(5), bus(8), motorcycle(6,9), bicycle(2)",
        ],
        "image_types": {
            "🛰️ Satellite":       {"conf": "0.12–0.16", "nms": "0.38", "vpx": "0 (auto)", "tip": "Best single model for satellite. Use conf 0.12 for very high altitude."},
            "✈ High-Alt Drone":   {"conf": "0.14–0.18", "nms": "0.38", "vpx": "0 (auto)", "tip": "Excellent recall at high altitude. VisDrone-DET 2019 covers this range."},
            "🚁 Mid-Alt Drone":   {"conf": "0.16–0.20", "nms": "0.40", "vpx": "0 (auto)", "tip": "Good accuracy. AerialFusion may be faster for interactive use."},
            "🅿️ Parking / Low":   {"conf": "0.18–0.22", "nms": "0.40", "vpx": "0 (auto)", "tip": "VisDrone-L overshoots for parking lots — use OpenCV or YOLOv8m instead."},
        },
    },

    "Smart Auto": {
        "description": (
            "🎯 Automatic best-engine selector — tries multiple strategies and returns the highest-scoring result.\n"
            "Phase 1: OpenCV (offline, fast baseline)\n"
            "Phase 2: Roboflow cloud (if API key, best for nadir)\n"
            "Phase 3: Full Ensemble (if cloud available + result weak)\n"
            "Phase 4: AerialFusion (VisDrone — fixes COCO rooftop gap)\n"
            "No manual tuning needed. Quality score = confidence × log(count)."
        ),
        "models_used": [
            "Depends on image — picks from: OpenCV, Roboflow (×5 models), AerialFusion, YOLOv8m",
        ],
        "image_types": {
            "Any": {"conf": "0.15–0.20", "nms": "0.38", "vpx": "0 (auto)", "tip": "Leave all sliders at default. Smart Auto sweeps multiple conf levels internally."},
        },
    },

    "YOLOv9e": {
        "description": (
            "🔬 YOLOv9 Extended — Programmable Gradient Information (PGI) architecture.\n"
            "58M params, mAP50 55.6 on COCO — best standard YOLO for oblique/near-ground drone.\n"
            "⚠️ COCO-trained: detects car sides/hoods. Poor on pure top-down satellite.\n"
            "Best when car silhouettes are at least partially visible (oblique views)."
        ),
        "models_used": [
            "YOLOv9e — GELAN + PGI architecture, trained on COCO 2017",
            "Detects COCO classes: car(2), bus(5), truck(7), motorcycle(3), bicycle(1)",
        ],
        "image_types": {
            "🚁 Mid-Alt Drone (oblique)":    {"conf": "0.20–0.28", "nms": "0.40", "vpx": "0 (auto)", "tip": "Best setting. Oblique view lets YOLO see car roofs AND sides."},
            "🚗 Near-Ground (<30 m)":        {"conf": "0.25–0.35", "nms": "0.38", "vpx": "0 (auto)", "tip": "YOLO designed for this range. Raise conf to 0.30 for clean scenes."},
            "🅿️ Parking Lot (oblique)":      {"conf": "0.22–0.30", "nms": "0.40", "vpx": "0 (auto)", "tip": "Good for oblique parking views. Not nadir — use Roboflow for overhead."},
            "⚠️ Satellite (not recommended)": {"conf": "N/A",      "nms": "N/A",   "vpx": "N/A",       "tip": "COCO training gap: YOLO cannot see car rooftops. Use Roboflow or AerialFusion."},
        },
    },

    "YOLO11x": {
        "description": (
            "🏆 YOLO11 XLarge — flagship Ultralytics model, newest architecture.\n"
            "56.9M params, mAP50 54.7 on COCO. C3k2 blocks + PSA attention module.\n"
            "⚠️ COCO-trained: same limitations as YOLOv9e for pure nadir views.\n"
            "Ideal for offline post-processing of oblique drone footage."
        ),
        "models_used": [
            "YOLO11x — C3k2 + PSA attention, trained on COCO 2017",
        ],
        "image_types": {
            "🚁 Mid-Alt Drone (oblique)": {"conf": "0.18–0.25", "nms": "0.38", "vpx": "0 (auto)", "tip": "Best YOLO11 use case. Oblique allows COCO class hits."},
            "🅿️ Parking Lot (oblique)":   {"conf": "0.20–0.28", "nms": "0.38", "vpx": "0 (auto)", "tip": "For angled parking lot footage, not straight-down overhead."},
            "🛰️ Satellite":               {"conf": "N/A",       "nms": "N/A",   "vpx": "N/A",      "tip": "Not recommended — COCO gap. Use Roboflow or VisDrone models."},
        },
    },
}


def get_engine_image_guide(engine_label: str) -> Optional[Dict]:
    """Return per-image-type guide dict for a given engine label string."""
    for key in ["AerialFusion", "VisDrone-L", "Roboflow", "Smart Auto",
                "YOLOv9e", "YOLO11x", "OpenCV"]:
        if key in engine_label:
            return ENGINE_IMAGE_GUIDE.get(key)
    return None


def get_engine_defaults(engine_label: str) -> Dict:
    """
    Return the recommended parameters for a given engine sidebar label.
    engine_label is the full string from ENGINE_OPTS, e.g.
    '🌍 AerialFusion — altitude-agnostic VisDrone+OpenCV fusion'
    """
    # Exact priority order — check longer/more-specific substrings first
    priority_order = [
        "AerialFusion",
        "VisDrone-L",
        "YOLOv8x-VisDrone", "YOLOv8l-VisDrone",
        "YOLOv8m-VisDrone", "YOLOv8s-VisDrone", "YOLOv8n-VisDrone",
        "YOLO11x", "YOLO11l", "YOLO11m",
        "YOLOv9e", "YOLOv9c",
        "YOLOv8x", "YOLOv8l", "YOLOv8m", "YOLOv8n",
        "YOLO-Ensemble", "Roboflow", "Ensemble",
        "Smart Auto", "OpenCV",
    ]
    for key in priority_order:
        if key in engine_label:
            if key in ENGINE_DEFAULTS:
                return ENGINE_DEFAULTS[key]
    # Fallback: original loop
    for key in ENGINE_DEFAULTS:
        if key in engine_label:
            return ENGINE_DEFAULTS[key]
    return ENGINE_DEFAULTS["OpenCV"]


def engine_sidebar_hint(engine_label: str) -> str:
    """Return a one-line hint for the sidebar engine hint expander."""
    d = get_engine_defaults(engine_label)
    conf_lo, conf_hi = d["conf_range"]
    return (
        f"**Conf:** {conf_lo:.2f} – {conf_hi:.2f}  ·  "
        f"**VPX:** {d['vpx_guide']}  ·  "
        f"**NMS:** {d['nms']:.2f}\n\n"
        f"{d['notes']}"
    )

# ── Engine index (kept in sync with detection_engines.YOLO_VARIANTS) ──────────
ENGINE_LABELS = [
    "OpenCV",
    # Standard COCO-trained
    "YOLOv8n",
    "YOLOv8m",
    "YOLOv8l",
    "YOLOv8x",
    "YOLOv9c",
    "YOLOv9e",
    "YOLO11m",
    "YOLO11l",
    "YOLO11x",
    # Aerial / VisDrone-trained
    "YOLOv8n-VisDrone",
    "YOLOv8s-VisDrone",
    # Ensembles
    "YOLO-Ensemble",
    "Roboflow",
    "Ensemble",
]
ENGINE_IDX  = {e: i for i, e in enumerate(ENGINE_LABELS)}
IDX_ENGINE  = {i: e for i, e in enumerate(ENGINE_LABELS)}


# ══════════════════════════════════════════════════════════════════════════════
# Feature extraction  (9-dim vector)
# ══════════════════════════════════════════════════════════════════════════════
def extract_features(img_bgr: np.ndarray) -> np.ndarray:
    """
    Extract a 9-dimensional feature vector from any aerial image.
    All values are normalised to [0, 1] or a natural range suitable for sklearn.

    Features:
      0  brightness_norm    mean HSV-V  / 255
      1  contrast_norm      std(gray)   / 128
      2  saturation_norm    mean HSV-S  / 255
      3  sharpness_norm     log1p(Laplacian var) / 14  (capped)
      4  edge_density       fraction of pixels > 85th-pct gradient magnitude
      5  horiz_edge_ratio   fraction where |gx| > |gy| (0=vertical, 1=horizontal)
      6  vpx_norm           estimated vehicle size in px / 120
      7  megapixels_norm    (H*W / 1e6) clipped to [0, 6]
      8  density_code       0=sparse  1=moderate  2=dense
    """
    H, W = img_bgr.shape[:2]
    scale = min(1.0, 800 / max(H, W))
    small = cv2.resize(img_bgr, (int(W * scale), int(H * scale)),
                       interpolation=cv2.INTER_AREA)
    gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv   = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    mean_v   = float(np.mean(hsv[:, :, 2]))
    sat_mean = float(np.mean(hsv[:, :, 1]))
    contrast = float(np.std(gray))
    lap_var  = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    gx  = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy  = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_density = float(np.mean(mag > np.percentile(mag, 85)))
    horiz_ratio  = float(np.mean(np.abs(gx) > np.abs(gy)))

    diag    = float(np.sqrt(H * H + W * W))
    vpx_est = float(np.clip(diag * (40.0 / 1200.0), 6, 120))

    edges  = cv2.Canny(gray, 50, 150)
    ksize  = max(3, int(vpx_est * scale * 0.4)) | 1   # must be odd
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    n_lab, _ = cv2.connectedComponents(closed)
    blobs    = max(0, n_lab - 1)
    area_f   = float(np.count_nonzero(closed)) / closed.size
    if blobs > 80 or area_f > 0.08:   density_code = 2
    elif blobs > 25 or area_f > 0.03: density_code = 1
    else:                              density_code = 0

    feat = np.array([
        mean_v   / 255.0,
        min(contrast / 128.0, 1.0),
        sat_mean / 255.0,
        min(math.log1p(lap_var) / 14.0, 1.0),
        edge_density,
        horiz_ratio,
        vpx_est / 120.0,
        min((H * W) / 6_000_000, 1.0),
        density_code / 2.0,
    ], dtype=np.float32)
    return feat


# ══════════════════════════════════════════════════════════════════════════════
# Synthetic training data generation
# ══════════════════════════════════════════════════════════════════════════════
def _generate_training_data(n: int = 3000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate n synthetic (feature_vector, target_vector) pairs.

    Targets (y):
      0  best_conf   float [0.10, 0.45]
      1  best_vpx    float [0, 120]
      2  best_nms    float [0.30, 0.55]
      3  best_engine int   ENGINE_IDX
    """
    rng = np.random.default_rng(seed)
    X, y = [], []

    # Each scene type defines a distribution over image features and optimal params
    scene_templates = [
        # (scene_name, brightness, contrast, saturation, sharpness, edge_dens, horiz,
        #  vpx_range, megapix_range, density, best_conf, best_vpx, best_nms, best_engine)
        ("satellite_high", 0.65, 0.45, 0.25, 0.60, 0.18, 0.50,
         (0.04,0.12), (0.5,4.0), [0,1,2], 0.18, 10, 0.40, "Roboflow"),
        ("satellite_low",  0.40, 0.30, 0.20, 0.35, 0.14, 0.48,
         (0.04,0.12), (0.5,3.0), [0,1],   0.14, 10, 0.42, "Roboflow"),
        ("drone_high",     0.70, 0.50, 0.35, 0.70, 0.22, 0.52,
         (0.12,0.22), (0.5,6.0), [0,1,2], 0.20, 20, 0.40, "Roboflow"),
        ("drone_medium",   0.68, 0.52, 0.38, 0.72, 0.25, 0.55,
         (0.22,0.40), (0.5,5.0), [1,2],   0.22, 0,  0.40, "YOLOv9c"),
        ("drone_oblique",  0.72, 0.58, 0.42, 0.78, 0.30, 0.68,
         (0.30,0.55), (0.5,5.0), [1,2],   0.25, 0,  0.38, "YOLO-Ensemble"),
        ("parking_dense",  0.75, 0.55, 0.40, 0.80, 0.35, 0.52,
         (0.40,0.70), (0.2,3.0), [2],     0.20, 40, 0.32, "Roboflow"),
        ("parking_sparse", 0.72, 0.50, 0.38, 0.76, 0.20, 0.48,
         (0.45,0.85), (0.2,2.0), [0],     0.30, 45, 0.50, "YOLOv8m"),
        ("highway_oblique",0.74, 0.56, 0.40, 0.82, 0.32, 0.72,
         (0.35,0.60), (1.0,6.0), [1,2],   0.25, 0,  0.38, "YOLOv8l"),
        ("low_light",      0.28, 0.22, 0.18, 0.28, 0.12, 0.50,
         (0.20,0.50), (0.5,4.0), [0,1],   0.14, 25, 0.42, "Roboflow"),
        ("overcast_fog",   0.45, 0.28, 0.15, 0.30, 0.14, 0.50,
         (0.15,0.40), (0.5,4.0), [0,1],   0.15, 20, 0.42, "Roboflow"),
        ("high_contrast",  0.80, 0.68, 0.50, 0.88, 0.28, 0.55,
         (0.25,0.55), (0.5,5.0), [1,2],   0.30, 30, 0.40, "YOLOv8l"),
        ("urban_grid",     0.70, 0.55, 0.42, 0.74, 0.30, 0.62,
         (0.20,0.45), (2.0,8.0), [2],     0.22, 25, 0.35, "Ensemble"),
        ("rural_sparse",   0.72, 0.48, 0.35, 0.70, 0.16, 0.54,
         (0.35,0.70), (1.0,6.0), [0],     0.32, 0,  0.50, "OpenCV"),
        ("blurry",         0.60, 0.38, 0.30, 0.20, 0.15, 0.50,
         (0.20,0.50), (0.5,4.0), [0,1],   0.14, 25, 0.42, "Roboflow"),
        ("very_high_res",  0.70, 0.55, 0.40, 0.82, 0.26, 0.54,
         (0.50,0.90), (5.0,10.0),[2],     0.28, 50, 0.38, "YOLOv8l"),
        ("small_image",    0.68, 0.50, 0.35, 0.65, 0.22, 0.52,
         (0.20,0.45), (0.05,0.3),[0,1],   0.20, 20, 0.40, "YOLOv8m"),
    ]

    per_scene = n // len(scene_templates)
    for tmpl in scene_templates:
        (_, brightness, contrast, saturation, sharpness, edge_dens, horiz,
         vpx_range, mp_range, density_opts, best_conf, best_vpx, best_nms,
         best_engine) = tmpl

        n_s = per_scene
        noise = 0.08

        bright_s = np.clip(rng.normal(brightness, noise, n_s), 0, 1)
        contr_s  = np.clip(rng.normal(contrast,   noise, n_s), 0, 1)
        sat_s    = np.clip(rng.normal(saturation,  noise, n_s), 0, 1)
        sharp_s  = np.clip(rng.normal(sharpness,   noise*1.5, n_s), 0, 1)
        edge_s   = np.clip(rng.normal(edge_dens,   noise*0.5, n_s), 0, 1)
        horiz_s  = np.clip(rng.normal(horiz,       noise*0.8, n_s), 0, 1)
        vpx_s    = np.clip(rng.uniform(*vpx_range, n_s), 0.03, 1.0)
        mp_s     = np.clip(rng.uniform(*mp_range, n_s) / 6.0, 0, 1)
        den_s    = rng.choice(density_opts, n_s)

        feat_block = np.column_stack([bright_s, contr_s, sat_s, sharp_s,
                                      edge_s, horiz_s, vpx_s, mp_s,
                                      den_s / 2.0])

        # Add targeted noise to continuous targets
        conf_noise = rng.normal(0, 0.025, n_s)
        vpx_noise  = rng.normal(0, 5.0,   n_s)
        nms_noise  = rng.normal(0, 0.025, n_s)
        conf_t = np.clip(best_conf + conf_noise, 0.10, 0.45)
        vpx_t  = np.clip(best_vpx  + vpx_noise,  0,    120)
        nms_t  = np.clip(best_nms  + nms_noise,  0.28, 0.55)
        eng_t  = np.full(n_s, ENGINE_IDX[best_engine], dtype=np.int32)

        # Mix in some "Ensemble" label for dense scenes regardless of scene type
        mask_dense = den_s == 2
        if mask_dense.sum() > 0:
            eng_t[mask_dense] = ENGINE_IDX.get("Ensemble", ENGINE_IDX["Roboflow"])

        X.append(feat_block)
        y.append(np.column_stack([conf_t, vpx_t, nms_t, eng_t.astype(float)]))

    X_all = np.vstack(X).astype(np.float32)
    y_all = np.vstack(y).astype(np.float32)
    # Shuffle
    idx = rng.permutation(len(X_all))
    return X_all[idx], y_all[idx]


# ══════════════════════════════════════════════════════════════════════════════
# Model training & persistence
# ══════════════════════════════════════════════════════════════════════════════
def train_parameter_model(force: bool = False) -> Dict:
    """
    Train and save the parameter prediction model.
    Returns {"conf_model":..., "vpx_model":..., "nms_model":..., "eng_model":...}
    """
    if MODEL_PATH.exists() and not force:
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass  # retrain if file is corrupt

    from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    print("Training parameter model … (~5 s)")
    X, y = _generate_training_data(n=3000)
    conf_y = y[:, 0]; vpx_y = y[:, 1]; nms_y = y[:, 2]; eng_y = y[:, 3].astype(int)

    def _reg_pipe():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, min_samples_leaf=5, random_state=42))
        ])

    conf_model = _reg_pipe(); conf_model.fit(X, conf_y)
    vpx_model  = _reg_pipe(); vpx_model.fit(X, vpx_y)
    nms_model  = _reg_pipe(); nms_model.fit(X, nms_y)

    eng_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1))
    ])
    eng_model.fit(X, eng_y)

    bundle = {
        "conf_model": conf_model,
        "vpx_model":  vpx_model,
        "nms_model":  nms_model,
        "eng_model":  eng_model,
        "version":    "3.0",
        "n_samples":  len(X),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f, protocol=4)
    print(f"Parameter model saved → {MODEL_PATH}")
    return bundle


# Lazy singleton — loaded once per process
_param_bundle: Optional[Dict] = None
_bundle_lock  = threading.Lock()


def _get_bundle() -> Dict:
    global _param_bundle
    if _param_bundle is not None:
        return _param_bundle
    with _bundle_lock:
        if _param_bundle is None:
            _param_bundle = train_parameter_model()
    return _param_bundle


def _ml_predict(feat: np.ndarray, has_rf: bool = False) -> Dict:
    """Run the ML models on a single feature vector. Returns dict of predictions."""
    bundle = _get_bundle()
    X = feat.reshape(1, -1)
    conf_pred = float(np.clip(bundle["conf_model"].predict(X)[0], 0.10, 0.45))
    vpx_pred  = float(np.clip(bundle["vpx_model"].predict(X)[0], 0, 120))
    nms_pred  = float(np.clip(bundle["nms_model"].predict(X)[0], 0.28, 0.55))
    eng_idx   = int(bundle["eng_model"].predict(X)[0])

    # Engine probabilities for top-3 display
    proba = bundle["eng_model"].predict_proba(X)[0]
    top3  = sorted(enumerate(proba), key=lambda x: -x[1])[:3]
    top3_engines = [(IDX_ENGINE.get(i, "?"), round(float(p), 3)) for i, p in top3]

    # If Roboflow key not available, remap Roboflow/Ensemble → YOLOv8m or YOLO-Ensemble
    eng_name = IDX_ENGINE.get(eng_idx, "YOLOv8m")
    if not has_rf and eng_name in ("Roboflow", "Ensemble"):
        eng_name = "YOLO-Ensemble"

    # Round conf & nms to nearest 0.05 for cleaner UI
    conf_pred = round(round(conf_pred / 0.05) * 0.05, 2)
    nms_pred  = round(round(nms_pred  / 0.05) * 0.05, 2)
    vpx_pred  = int(round(vpx_pred / 5) * 5)   # round to nearest 5 px

    return {
        "conf":    conf_pred,
        "vpx":     vpx_pred,
        "nms":     nms_pred,
        "engine":  eng_name,
        "top3":    top3_engines,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Live engine probe
# ══════════════════════════════════════════════════════════════════════════════
def probe_engines(
    img_bgr: np.ndarray,
    roboflow_key: str = "",
    probe_conf: float = 0.18,
) -> Dict[str, Any]:
    """
    Quick live probe: run OpenCV + YOLOv8m (+ Roboflow if key given)
    on a downscaled copy to see which engine finds the most vehicles.
    Returns {"counts": {eng: n}, "scores": {eng: quality}, "notes": [...]}
    """
    H, W = img_bgr.shape[:2]
    scale = min(1.0, 1024 / max(H, W))
    small = cv2.resize(img_bgr, (int(W * scale), int(H * scale)),
                       interpolation=cv2.INTER_AREA)

    counts: Dict[str, int] = {}
    scores: Dict[str, float] = {}
    notes:  List[str] = []

    def _q(n: int, avg_c: float = 0.5) -> float:
        if n <= 0: return 0.0
        s = avg_c * math.log1p(min(n, 120))
        if n > 100: s *= 0.25
        elif n > 60: s *= 0.45
        return round(s, 3)

    try:
        from detection_engines import detect_opencv, detect_yolo
        cv = [d for d in detect_opencv(small, None) if d.get("confidence", 0) >= probe_conf]
        counts["OpenCV"] = len(cv)
        scores["OpenCV"] = _q(len(cv), np.mean([d["confidence"] for d in cv]) if cv else 0)

        yo = detect_yolo(small, probe_conf, variant="YOLOv8m")
        counts["YOLOv8m"] = len(yo)
        scores["YOLOv8m"] = _q(len(yo), np.mean([d["confidence"] for d in yo]) if yo else 0)
    except Exception as e:
        notes.append(f"Local probe error: {e}")

    if roboflow_key:
        try:
            from detection_engines import detect_roboflow
            rf, _ = detect_roboflow(small, roboflow_key, probe_conf)
            counts["Roboflow"] = len(rf)
            scores["Roboflow"] = _q(len(rf), np.mean([d["confidence"] for d in rf]) if rf else 0)
        except Exception as e:
            notes.append(f"Roboflow probe skipped: {e}")

    cv_n  = counts.get("OpenCV",  0)
    yo_n  = counts.get("YOLOv8m", 0)
    rf_n  = counts.get("Roboflow",0)

    if cv_n > 60:
        notes.append(f"OpenCV returned {cv_n} boxes on preview — likely texture noise. "
                     "Prefer Roboflow or YOLO-Ensemble.")
    if cv_n == 0 and yo_n == 0 and rf_n == 0:
        notes.append("All probes found 0 vehicles. Lower Min confidence to 0.15 or use Ensemble.")
    elif rf_n >= 3 and rf_n > max(cv_n, yo_n):
        notes.append(f"Roboflow probe ({rf_n}) beat local engines — cloud model recommended.")
    if yo_n >= 3 and yo_n > cv_n * 1.4:
        notes.append(f"YOLOv8m probe found {yo_n} — possibly oblique view, YOLO preferred.")

    return {"counts": counts, "scores": scores, "notes": notes, "scale": scale}


# ══════════════════════════════════════════════════════════════════════════════
# Heuristic helpers
# ══════════════════════════════════════════════════════════════════════════════
def _classify_scene(feat: np.ndarray) -> Tuple[str, str]:
    vpx_n = float(feat[6]) * 120
    mp    = float(feat[7]) * 6
    horiz = float(feat[5])
    if vpx_n < 16 and mp >= 0.5:
        return "Satellite / map screenshot", "Vehicles are tiny blobs (8–15 px). Roboflow Aerial recommended."
    if vpx_n < 28:
        return "High-altitude drone (150–300 m)", "Small vehicles. VisDrone/Roboflow ensemble handles this altitude well."
    if vpx_n < 50:
        return "Medium-altitude drone (50–150 m)", "Standard aerial traffic — Roboflow combined or YOLO-Ensemble."
    if horiz > 0.62 and vpx_n >= 35:
        return "Oblique / near-ground drone", "Side-visible cars — YOLO-Ensemble or YOLOv8l work best."
    return "Low-altitude / parking-lot camera", "Large vehicles. OpenCV + YOLOv8l or Roboflow."


def _classify_lighting(feat: np.ndarray) -> Tuple[str, str]:
    bri = float(feat[0]) * 255
    con = float(feat[1]) * 128
    sat = float(feat[2]) * 255
    if bri < 70 or con < 28:  return "Low light / fog",     "Lower confidence to 0.14; prefer Roboflow."
    if bri > 200 and con > 55: return "Bright / high contrast","Confidence 0.28+ is safe."
    if sat < 35:               return "Low colour saturation","OpenCV gradient pass helps; cloud models preferred."
    return "Normal daylight", "Default thresholds appropriate."


# ══════════════════════════════════════════════════════════════════════════════
# Main public API
# ══════════════════════════════════════════════════════════════════════════════
def analyse_image(
    img_bgr: np.ndarray,
    engine_opts: Optional[List[str]] = None,
    roboflow_key: str = "",
    gemini_key: str = "",          # kept for signature compat; ignored
    run_probe: bool = True,
) -> Dict[str, Any]:
    """
    Analyse an uploaded aerial image and return recommended detection parameters.

    Returns a dict with keys:
      vehicle_px, confidence, nms, engine,
      scene_type, lighting, density,
      probe_counts, probe_scores, probe_notes,
      ml_prediction (conf/vpx/nms/engine/top3),
      explanations (list of {param,value,display,reason}),
      summary, metrics
    """
    if img_bgr is None or img_bgr.size == 0:
        return {"error": "Invalid image"}

    H, W    = img_bgr.shape[:2]
    megapix = (H * W) / 1_000_000.0
    feat    = extract_features(img_bgr)

    vpx_n   = float(feat[6]) * 120
    density_code = round(float(feat[8]) * 2)
    density = ["sparse", "moderate", "dense"][density_code]

    scene_type, scene_desc  = _classify_scene(feat)
    lighting,   light_note  = _classify_lighting(feat)
    sharpness = float(feat[3]) * 14  # log1p scale

    # ── ML prediction ────────────────────────────────────────────────────────
    ml = _ml_predict(feat, has_rf=bool(roboflow_key))

    # ── Live probe (optional) ─────────────────────────────────────────────────
    probe: Dict = {}
    if run_probe:
        try:
            probe = probe_engines(img_bgr, roboflow_key)
        except Exception:
            probe = {}
    pcounts = probe.get("counts", {})
    pscores = probe.get("scores", {})
    pnotes  = probe.get("notes",  [])

    # ── Synthesise final recommendations  ─────────────────────────────────────
    conf = ml["conf"]; vpx = ml["vpx"]; nms = ml["nms"]; eng = ml["engine"]

    # Override with probe signal when probe gives strong evidence
    cv_n  = pcounts.get("OpenCV",  -1)
    yo_n  = pcounts.get("YOLOv8m", -1)
    rf_n  = pcounts.get("Roboflow",-1)

    if cv_n > 60:
        conf = max(conf, 0.35)    # raise threshold to suppress false positives
    if cv_n == 0 and yo_n == 0 and rf_n == 0:
        conf = min(conf, 0.15)    # lower to find anything at all

    # Default: Smart Auto when available, else Ensemble/Roboflow from ML
    if engine_opts:
        smart = next((o for o in engine_opts if "Smart Auto" in o), None)
        if smart and roboflow_key:
            eng = smart
        else:
            match = next((o for o in engine_opts if eng in o or eng.split("-")[0] in o), None)
            if match:
                eng = match

    if roboflow_key and rf_n > max(cv_n, yo_n, 0) and rf_n >= 2 and not ("Smart Auto" in str(eng)):
        if engine_opts:
            rf_opt = next((o for o in engine_opts if "Roboflow" in o), None)
            if rf_opt: eng = rf_opt
        else:
            eng = "Roboflow"

    if yo_n >= 3 and yo_n > cv_n * 1.4:
        if engine_opts:
            ens_opt = next((o for o in engine_opts
                            if "YOLO-Ensemble" in o or "Ensemble" in o), None)
            if ens_opt: eng = ens_opt
        else:
            eng = "YOLO-Ensemble"

    # Match engine name to available engine_opts (sidebar options)
    if engine_opts and "Smart Auto" not in str(eng):
        match = next((o for o in engine_opts if eng in o), None)
        if match: eng = match

    # ── Build explanations ────────────────────────────────────────────────────
    vpx_reason = (
        f"ML-estimated vehicle size ≈ {vpx_n:.0f} px at this altitude. "
        f"Rounded to nearest 5 px: {vpx}."
        if vpx > 0 else
        f"ML-estimated vehicle size ≈ {vpx_n:.0f} px — leave at Auto (0) for "
        "best adaptive behaviour."
    )
    conf_reason = (
        f"ML model recommended {conf:.2f}. "
        + (f"Probe: OpenCV {max(cv_n,0)}, YOLOv8m {max(yo_n,0)}, Roboflow {max(rf_n,0)}."
           if pcounts else "No live probe run.")
    )
    nms_reason = (
        f"{'Dense' if density=='dense' else 'Sparse' if density=='sparse' else 'Moderate'} "
        f"vehicle layout → NMS IoU {nms:.2f}."
    )
    eng_reason  = (
        f"ML top-1 recommendation: {ml['engine']}. "
        f"Top-3: {', '.join(f'{e}({p:.0%})' for e,p in ml['top3'])}."
        + (f" Probe confirmed {rf_n} Roboflow detections vs {yo_n} YOLO." if rf_n >= 0 and yo_n >= 0 else "")
    )

    explanations = [
        {"param": "Min confidence", "value": conf, "display": f"{conf:.2f}", "reason": conf_reason},
        {"param": "Vehicle size (px)","value": vpx, "display": "Auto (0)" if vpx == 0 else str(vpx), "reason": vpx_reason},
        {"param": "NMS overlap",    "value": nms,  "display": f"{nms:.2f}", "reason": nms_reason},
        {"param": "Engine",         "value": eng,  "display": eng.split(" —")[0].strip(), "reason": eng_reason},
    ]

    probe_str = " | ".join(f"{k}: {v}" for k, v in pcounts.items()) if pcounts else "not run"
    summary = (
        f"**{scene_type}** | {lighting} | **{density}** density | "
        f"{W}×{H} px ({megapix:.1f} MP) | est. vehicle **{vpx_n:.0f} px** | "
        f"Probe: {probe_str}"
    )

    return {
        "vehicle_px":    vpx,
        "confidence":    conf,
        "nms":           nms,
        "engine":        eng,
        "scene_type":    scene_type,
        "scene_desc":    scene_desc,
        "lighting":      lighting,
        "lighting_note": light_note,
        "density":       density,
        "vpx_auto":      round(vpx_n, 1),
        "ml_prediction": ml,
        "probe":         probe,
        "probe_counts":  pcounts,
        "probe_scores":  pscores,
        "probe_notes":   pnotes,
        "explanations":  explanations,
        "summary":       summary,
        "metrics": {
            "width":      W, "height": H,
            "megapixels": round(megapix, 2),
            "brightness": round(float(feat[0]) * 255, 1),
            "contrast":   round(float(feat[1]) * 128, 1),
            "saturation": round(float(feat[2]) * 255, 1),
            "sharpness":  round(sharpness, 1),
            "edge_density":     round(float(feat[4]), 4),
            "horiz_edge_ratio": round(float(feat[5]), 3),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI: train / retrain the model
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys
    force = "--force" in sys.argv
    bundle = train_parameter_model(force=force)
    print(f"Model trained on {bundle['n_samples']} samples. Saved to {MODEL_PATH}")
    print("Run the app; parameter recommendations are now ML-powered.")
