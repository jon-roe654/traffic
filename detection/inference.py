"""
Aerial Vehicle Detection — Inference Pipeline

Wraps YOLOv11 + DCBAM for end-to-end inference on aerial images.
Handles: preprocessing → detection → feature extraction → structured output.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Optional, List, Dict, Union

from .models.feature_extractor import FeatureExtractor, DetectionParser


class AerialVehicleDetector:
    """
    End-to-end aerial vehicle detector using YOLOv11 (+ optional DCBAM).

    Args:
        model_path: Path to YOLOv11 weights (.pt file) or model name ('yolo11n.pt')
        conf: Confidence threshold
        iou:  IoU NMS threshold
        device: 'cuda' or 'cpu'
        use_dcbam: Whether DCBAM weights are integrated into the model
    """

    VEHICLE_COLORS = {
        "car":       (0, 255, 0),    # green
        "truck":     (255, 128, 0),  # orange
        "bus":       (255, 0, 0),    # blue
        "van":       (0, 255, 255),  # yellow
        "motor":     (255, 0, 255),  # magenta
        "bicycle":   (128, 255, 0),  # lime
        "pedestrian":(0, 128, 255),  # cyan
    }

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        conf: float = 0.20,   # lower threshold for aerial imagery
        iou: float = 0.45,
        device: str = "cpu",
        use_dcbam: bool = False,
    ):
        self.conf = conf
        self.iou = iou
        self.device = device
        self.use_dcbam = use_dcbam
        self.model = None
        self.extractor = None
        self._load_model(model_path)

    def _load_model(self, model_path: str):
        """Load YOLOv11 model via Ultralytics API."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.model.to(self.device)
            self.extractor = FeatureExtractor(self.model, self.device)
            self.extractor.register_hooks()
            print(f"[Detector] Loaded YOLOv11 from: {model_path} on {self.device}")
            if self.use_dcbam:
                print("[Detector] DCBAM attention enabled (weights integrated in checkpoint)")
        except ImportError:
            print("[Detector] ultralytics not installed. Run: pip install ultralytics")
            self.model = None
        except Exception as e:
            print(f"[Detector] Warning: Could not load model ({e}). Using fallback.")
            self.model = None

    def detect(self, image: np.ndarray) -> Dict:
        """
        Detect vehicles in a single aerial image.

        Uses a two-stage hybrid approach:
          1. YOLOv11 (ground-level trained, handles tilted/angled views well)
          2. Aerial CV fallback  (contour + morphology for top-down views where
             YOLO struggles because COCO training data is perspective-level)

        Args:
            image: BGR image (H, W, 3) uint8

        Returns:
            Dict with keys: boxes, scores, classes, count, vehicle_count,
                           class_counts, deep_features, annotated_image
        """
        if self.model is None:
            return self._aerial_cv_detection(image)

        results = self.model(
            image,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )

        parsed = DetectionParser.parse(results, self.conf)
        deep_features = self.extractor.pool_features()
        parsed["deep_features"] = deep_features

        # --- Aerial CV fallback when YOLO finds nothing ---
        # COCO-trained YOLO is biased toward ground-level perspectives.
        # Top-down parking lot / drone footage needs classical CV.
        if parsed["vehicle_count"] == 0:
            cv_parsed = self._aerial_cv_detection(image)
            # Merge: use CV boxes but keep YOLO deep features
            cv_parsed["deep_features"] = deep_features
            cv_parsed["annotated_image"] = self._annotate(image, cv_parsed)
            return cv_parsed

        parsed["annotated_image"] = self._annotate(image, parsed)
        return parsed

    def _aerial_cv_detection(self, image: np.ndarray) -> Dict:
        """
        Classical CV aerial vehicle detector.

        Pipeline:
          1. Automatic mode detection (is_schematic) based on background color mode percentage.
          2. Schematic Mode: Mode difference + Morphological opening to erase thin grid lines.
          3. Real Photo Mode: Dynamic local adaptive thresholding + crop texture checks.
        """
        H, W = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 1. Determine if the image is a schematic/synthetic layout or a real photo
        vals, counts = np.unique(gray, return_counts=True)
        max_idx = np.argmax(counts)
        mode_val = int(vals[max_idx])
        mode_pct = (counts[max_idx] / gray.size) * 100
        is_schematic = mode_pct > 7.0

        scale = min(H, W) / 640.0

        if is_schematic:
            # --- Tier A: Mode Difference Segmentation for clean schematic layouts ---
            diff = cv2.absdiff(gray, mode_val)
            # Threshold (anything that deviates from background mode is foreground)
            _, thresh = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
            
            # Morphological opening to erase thin 1-2px grid lines
            open_size = max(3, int(min(H, W) * 0.006) | 1)
            k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (open_size, open_size))
            mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, k_open)
            
            # Morphological close to merge internal details (like grey box inside cars)
            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (open_size * 2, open_size * 2))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

            min_area = int(60 * scale * scale)
            max_area = int(8000 * scale * scale)
            aspect_range = (0.30, 3.2)
            solidity_thresh = 0.40
            min_std = 0.0          # no texture check for schematics
            min_edge_density = 0.0
        else:
            # --- Tier B: Dynamic Adaptive Thresholding for real photos ---
            if min(H, W) < 300:
                blur_k = (3, 3)
                adaptive_block = 9
                close_k = (3, 3)
                open_k = (2, 2)
                min_area = 15
                max_area = 450
                aspect_range = (0.35, 2.8)
                solidity_thresh = 0.40
                min_std = 6.5
                min_edge_density = 0.03
            elif min(H, W) < 600:
                blur_k = (5, 5)
                adaptive_block = 15
                close_k = (5, 5)
                open_k = (3, 3)
                min_area = 50
                max_area = 2500
                aspect_range = (0.35, 2.8)
                solidity_thresh = 0.40
                min_std = 8.0
                min_edge_density = 0.04
            else:
                blur_k = (5, 5)
                adaptive_block = 15
                close_k = (5, 5)
                open_k = (3, 3)
                min_area = int(120 * scale * scale)
                max_area = int(8000 * scale * scale)
                aspect_range = (0.30, 3.2)
                solidity_thresh = 0.40
                min_std = 8.0
                min_edge_density = 0.04

            blur = cv2.GaussianBlur(gray, blur_k, 0)
            mask = cv2.adaptiveThreshold(
                blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, adaptive_block, 3
            )
            
            # Combine adaptive thresholding with Otsu for more robustness
            _, otsu_mask = cv2.threshold(
                blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            mask = cv2.bitwise_or(mask, otsu_mask)

            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, close_k)
            k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, open_k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open,  iterations=1)

        # Find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes_list, scores_list = [], []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / (h + 1e-6)
            if not (aspect_range[0] <= aspect <= aspect_range[1]):
                continue

            # Solidity: filled-ness of contour (filters out L-shapes, ring shapes, etc.)
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            solidity = area / (hull_area + 1e-6)
            if solidity < solidity_thresh:
                continue

            # Standard deviation and edge density check inside crop
            if min_std > 0.0 or min_edge_density > 0.0:
                crop = gray[y:y+h, x:x+w]
                if crop.size == 0:
                    continue
                std_val = np.std(crop)
                
                crop_edges = cv2.Canny(crop, 30, 100)
                edge_density = np.sum(crop_edges > 0) / (crop.size + 1e-6)

                # Uniform road surface / pavement has low variance and low edges
                if std_val < min_std or edge_density < min_edge_density:
                    continue

            # Generate pseudo-confidence score
            area_score = np.clip((area - min_area) / (max_area - min_area + 1e-6), 0, 1)
            conf_score = float(np.clip(0.40 + 0.35 * area_score + 0.20 * solidity, 0.40, 0.95))

            # Respect slider threshold with margin (ignore for schematic to guarantee detection)
            if not is_schematic and conf_score < max(0.20, self.conf - 0.10):
                continue

            boxes_list.append([x, y, x + w, y + h])
            scores_list.append(conf_score)

        if boxes_list:
            all_boxes   = np.array(boxes_list, dtype=np.float32)
            all_scores  = np.array(scores_list, dtype=np.float32)
            all_classes = np.zeros(len(all_boxes), dtype=int)  # class 0 = "car"
        else:
            if is_schematic:
                all_boxes   = np.zeros((0, 4), dtype=np.float32)
                all_scores  = np.zeros(0, dtype=np.float32)
                all_classes = np.zeros(0, dtype=int)
            else:
                # If the first-pass aerial CV fails, try a more permissive secondary pass.
                all_boxes, all_scores, all_classes = self._aerial_cv_detection_secondary(
                    gray, image, scale, self.conf
                )

        vehicle_count = len(all_boxes)
        class_counts  = {"car (aerial-cv)": vehicle_count} if vehicle_count > 0 else {}

        # Build a mock class_names_map so annotation works
        class_names_map = {0: "car"}

        parsed = {
            "boxes":           all_boxes,
            "scores":          all_scores,
            "classes":         all_classes,
            "class_names_map": class_names_map,
            "count":           vehicle_count,
            "vehicle_count":   vehicle_count,
            "class_counts":    class_counts,
            "deep_features":   np.zeros((1, 512), dtype=np.float32),
            "detection_mode":  "aerial-cv",
        }
        parsed["annotated_image"] = self._annotate(image, parsed)
        return parsed

    def _aerial_cv_detection_secondary(
        self,
        gray: np.ndarray,
        image: np.ndarray,
        scale: float,
        conf_threshold: float,
    ):
        """Secondary aerial CV pass with more permissive contour filtering."""
        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        mask = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 31, 5
        )
        _, otsu_mask = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        mask = cv2.bitwise_or(mask, otsu_mask)

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open,  iterations=1)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        boxes_list, scores_list = [], []
        min_area = int(max(40, 80 * scale * scale))
        max_area = int(max(3000, 12000 * scale * scale))
        aspect_range = (0.25, 4.5)
        min_std = 6.0
        min_edge_density = 0.02

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / (h + 1e-6)
            if not (aspect_range[0] <= aspect <= aspect_range[1]):
                continue

            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            solidity = area / (hull_area + 1e-6)
            if solidity < 0.35:
                continue

            crop = gray[y:y+h, x:x+w]
            if crop.size == 0:
                continue
            std_val = np.std(crop)
            crop_edges = cv2.Canny(crop, 30, 100)
            edge_density = np.sum(crop_edges > 0) / (crop.size + 1e-6)
            if std_val < min_std or edge_density < min_edge_density:
                continue

            area_score = np.clip((area - min_area) / (max_area - min_area + 1e-6), 0, 1)
            conf_score = float(np.clip(0.35 + 0.40 * area_score + 0.25 * solidity, 0.30, 0.95))

            if conf_score < max(0.15, conf_threshold - 0.15):
                continue

            boxes_list.append([x, y, x + w, y + h])
            scores_list.append(conf_score)

        if boxes_list:
            all_boxes = np.array(boxes_list, dtype=np.float32)
            all_scores = np.array(scores_list, dtype=np.float32)
            all_classes = np.zeros(len(all_boxes), dtype=int)
        else:
            all_boxes = np.zeros((0, 4), dtype=np.float32)
            all_scores = np.zeros(0, dtype=np.float32)
            all_classes = np.zeros(0, dtype=int)

        return all_boxes, all_scores, all_classes



    def detect_batch(self, images: List[np.ndarray]) -> List[Dict]:
        """Detect vehicles in a batch of images."""
        return [self.detect(img) for img in images]

    def _annotate(self, image: np.ndarray, parsed: Dict) -> np.ndarray:
        """Draw detection boxes on image using dynamic class names from model."""
        annotated = image.copy()
        boxes   = parsed["boxes"]
        classes = parsed["classes"]
        scores  = parsed["scores"]
        # Use the class names the model actually returned
        class_names = parsed.get("class_names_map", DetectionParser.COCO_CLASS_NAMES)

        for i, (box, cls_id, score) in enumerate(zip(boxes, classes, scores)):
            x1, y1, x2, y2 = box.astype(int)
            cls_name = class_names.get(int(cls_id), "unknown")
            color = self.VEHICLE_COLORS.get(cls_name, (200, 200, 200))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name} {score:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(annotated, (x1, y1 - lh - 4), (x1 + lw, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        count_text = f"Vehicles: {parsed['vehicle_count']} | Total: {parsed['count']}"
        cv2.putText(annotated, count_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return annotated

    def _fallback_detection(self, image: np.ndarray) -> Dict:
        """Fallback when model is not loaded — returns empty detection."""
        return {
            "boxes": np.zeros((0, 4)),
            "scores": np.zeros(0),
            "classes": np.zeros(0, dtype=int),
            "count": 0,
            "vehicle_count": 0,
            "class_counts": {},
            "deep_features": np.zeros((1, 512), dtype=np.float32),
            "annotated_image": image.copy(),
        }

    def compute_density(self, parsed: Dict, roi_area_m2: float = 10000.0) -> float:
        """
        Compute traffic density (vehicles per 100 m²).
        roi_area_m2: Ground area covered by the image frame in m²
        """
        return (parsed["vehicle_count"] / roi_area_m2) * 100

    def compute_congestion_index(
        self, density: float,
        d_free: float = 0.01,
        d_jam: float = 0.5
    ) -> tuple:
        """
        Compute Congestion Index (CI) in [0, 1] and classify.
        CI = (D_t - D_free) / (D_jam - D_free)
        Classes: Free < 0.2 | Light 0.2–0.5 | Moderate 0.5–0.8 | Heavy > 0.8
        """
        ci = np.clip((density - d_free) / (d_jam - d_free + 1e-6), 0.0, 1.0)
        if ci < 0.2:
            cls = "Free"
        elif ci < 0.5:
            cls = "Light"
        elif ci < 0.8:
            cls = "Moderate"
        else:
            cls = "Heavy"
        return float(ci), cls
