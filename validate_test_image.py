"""
validate_test_image.py -- ATIS-XAI Test Image Validator
Usage: python validate_test_image.py path/to/image.jpg [--conf 0.25] [--engine all]

Runs one or all detection engines on a single image and prints:
  - number of detections
  - average confidence
  - inference time
  - label breakdown

Hardware note: tested on Intel i5-12500H, Iris Xe (CPU-only, no CUDA).
"""
import argparse
import time
import sys
import os

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────

def run_opencv(img_bgr, conf=0.25):
    from detect_aerial_vehicles import detect_vehicles_multiscale, DEFAULT_PARAMS
    p = dict(DEFAULT_PARAMS)
    p["min_vehicle_score"] = conf
    t0 = time.perf_counter()
    dets = detect_vehicles_multiscale(img_bgr, params=p)
    elapsed = time.perf_counter() - t0
    return dets, elapsed


def run_yolo(img_bgr, variant="YOLOv8s-VisDrone", conf=0.25):
    from detection_engines import detect_yolo
    t0 = time.perf_counter()
    dets = detect_yolo(img_bgr, variant=variant, confidence=conf)
    elapsed = time.perf_counter() - t0
    return dets, elapsed


def report(engine, dets, elapsed):
    if not dets:
        print(f"  {engine:30s} | {0:4d} dets |  --  avg conf | {elapsed:6.2f}s")
        return
    confs = [d.get("confidence", 0) for d in dets]
    labels: dict = {}
    for d in dets:
        lbl = d.get("label", "?")
        labels[lbl] = labels.get(lbl, 0) + 1
    label_str = "  ".join(f"{k}:{v}" for k, v in sorted(labels.items()))
    avg_conf = sum(confs) / len(confs)
    print(
        f"  {engine:30s} | {len(dets):4d} dets | {avg_conf:.2f} avg conf "
        f"| {elapsed:6.2f}s | {label_str}"
    )


def validate(image_path: str, conf: float = 0.25, engine: str = "all"):
    if not os.path.exists(image_path):
        print(f"ERROR: {image_path} not found.")
        sys.exit(1)

    img = cv2.imread(image_path)
    if img is None:
        print(f"ERROR: Could not decode {image_path} — may be corrupted or unsupported format.")
        sys.exit(1)

    # Handle RGBA images
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    H, W = img.shape[:2]
    print(f"\nATIS-XAI Image Validator")
    print(f"Image  : {image_path}  ({W} x {H} px)")
    print(f"Conf   : {conf}")
    print(f"Engine : {engine}")
    print("-" * 85)
    print(f"  {'Engine':30s} | {'Dets':4s} | {'AvgConf':10s} | {'Time':6s} | Labels")
    print("-" * 85)

    if engine in ("all", "opencv"):
        dets, t = run_opencv(img, conf)
        report("OpenCV-6pass", dets, t)

    if engine in ("all", "visdrone"):
        dets, t = run_yolo(img, "YOLOv8s-VisDrone", conf)
        report("YOLOv8s-VisDrone", dets, t)

    if engine in ("all", "yolov9e"):
        dets, t = run_yolo(img, "YOLOv9e", conf)
        report("YOLOv9e", dets, t)

    if engine in ("all", "yolo11x"):
        dets, t = run_yolo(img, "YOLO11x", conf)
        report("YOLO11x", dets, t)

    print("-" * 85)
    print("Done.\n")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Validate a test image against ATIS-XAI detection engines."
    )
    ap.add_argument("image", help="Path to test image (jpg/png/bmp/tiff/webp)")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="Confidence threshold (default 0.25)")
    ap.add_argument(
        "--engine", default="all",
        choices=["all", "opencv", "visdrone", "yolov9e", "yolo11x"],
        help="Which engine(s) to run (default: all)",
    )
    args = ap.parse_args()
    validate(args.image, args.conf, args.engine)
