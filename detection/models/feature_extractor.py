"""
Feature Extractor — FPN Hook-Based Deep Feature Extraction

Registers PyTorch forward hooks on YOLOv11's Feature Pyramid Network (FPN)
output layers (P3, P4, P5) to extract intermediate representations
for downstream BTTP temporal prediction.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional


class FeatureExtractor:
    """
    Extracts deep features from YOLOv11 FPN layers via forward hooks.

    The hook captures P3 (small objects), P4 (medium), and P5 (large)
    feature maps, which are then pooled and concatenated into a
    per-frame deep feature vector.

    Usage:
        extractor = FeatureExtractor(model)
        detections, features = extractor.extract(image_tensor)
    """

    # YOLOv11 FPN layer indices (Ultralytics model.model list)
    FPN_LAYER_MAP = {
        "P3": 15,   # 80x80 feature map (small objects)
        "P4": 18,   # 40x40 feature map (medium objects)
        "P5": 21,   # 20x20 feature map (large objects)
    }

    def __init__(self, model, device: str = "cpu"):
        self.model = model
        self.device = device
        self._hooks = []
        self._features: Dict[str, torch.Tensor] = {}

    def _make_hook(self, name: str):
        def hook(module, input, output):
            self._features[name] = output.detach()
        return hook

    def register_hooks(self):
        """Register forward hooks on FPN layers."""
        self.remove_hooks()
        try:
            for name, idx in self.FPN_LAYER_MAP.items():
                layer = self.model.model.model[idx]
                h = layer.register_forward_hook(self._make_hook(name))
                self._hooks.append(h)
            print(f"[FeatureExtractor] Hooks registered on FPN layers: {list(self.FPN_LAYER_MAP.keys())}")
        except (AttributeError, IndexError) as e:
            print(f"[FeatureExtractor] Warning: Could not register hooks ({e}). Using fallback features.")

    def remove_hooks(self):
        """Remove all registered hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._features.clear()

    def pool_features(self) -> np.ndarray:
        """
        Global average pool FPN features and concatenate.
        P3: (B, C3, 80, 80) → (B, C3)
        P4: (B, C4, 40, 40) → (B, C4)
        P5: (B, C5, 20, 20) → (B, C5)
        Concatenated → (B, C3+C4+C5) ≈ (B, 512) for YOLOv11-x
        """
        pooled = []
        for name in ["P3", "P4", "P5"]:
            if name in self._features:
                feat = self._features[name]  # (B, C, H, W)
                pooled_feat = feat.mean(dim=[2, 3])  # Global avg pool → (B, C)
                pooled.append(pooled_feat)

        if pooled:
            return torch.cat(pooled, dim=1).cpu().numpy()  # (B, D)
        else:
            return np.zeros((1, 512), dtype=np.float32)

    def extract(self, image_tensor: torch.Tensor):
        """
        Run model inference and extract FPN features.

        Args:
            image_tensor: Preprocessed image tensor (B, 3, H, W)

        Returns:
            (results, deep_features_array)
        """
        image_tensor = image_tensor.to(self.device)
        with torch.no_grad():
            results = self.model(image_tensor)
        deep_features = self.pool_features()
        return results, deep_features


class DetectionParser:
    """
    Parses YOLOv11 detection results into structured arrays for feature engineering.
    Works with any YOLO model (COCO, VisDrone, custom) by matching class NAMES not IDs.
    """

    # VisDrone class names (used when model has VisDrone weights)
    VISDRONE_CLASS_NAMES = {
        0: "pedestrian", 1: "people", 2: "bicycle",
        3: "car", 4: "van", 5: "truck",
        6: "tricycle", 7: "awning-tricycle", 8: "bus", 9: "motor"
    }

    # COCO class names for standard yolo11n.pt / yolov8 weights
    COCO_CLASS_NAMES = {
        0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
        4: "airplane", 5: "bus", 6: "train", 7: "truck", 8: "boat",
        9: "traffic light", 10: "fire hydrant", 11: "stop sign",
        12: "parking meter", 13: "bench", 14: "bird", 15: "cat",
        16: "dog", 17: "horse", 18: "sheep", 19: "cow",
        20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe",
        24: "backpack", 25: "umbrella", 26: "handbag", 27: "tie",
        28: "suitcase", 29: "frisbee", 30: "skis", 31: "snowboard",
        32: "sports ball", 33: "kite", 34: "baseball bat",
        35: "baseball glove", 36: "skateboard", 37: "surfboard",
        38: "tennis racket", 39: "bottle", 40: "wine glass",
        41: "cup", 42: "fork", 43: "knife", 44: "spoon", 45: "bowl",
        46: "banana", 47: "apple", 48: "sandwich", 49: "orange",
        50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
        54: "donut", 55: "cake", 56: "chair", 57: "couch",
        58: "potted plant", 59: "bed", 60: "dining table",
        61: "toilet", 62: "tv", 63: "laptop", 64: "mouse",
        65: "remote", 66: "keyboard", 67: "cell phone",
        68: "microwave", 69: "oven", 70: "toaster", 71: "sink",
        72: "refrigerator", 73: "book", 74: "clock", 75: "vase",
        76: "scissors", 77: "teddy bear", 78: "hair drier",
        79: "toothbrush"
    }

    # Vehicle class names — matched by name so it works with any model
    VEHICLE_CLASS_NAMES = {
        "car", "truck", "bus", "van", "motorcycle", "motor",
        "bicycle", "tricycle", "awning-tricycle", "vehicle",
        "minivan", "suv", "pickup"
    }

    @staticmethod
    def get_class_names_from_model(results) -> dict:
        """Extract class name mapping directly from the YOLO results object."""
        try:
            names = results[0].names  # {0: 'person', 1: 'bicycle', 2: 'car', ...}
            return names
        except Exception:
            return DetectionParser.COCO_CLASS_NAMES

    @staticmethod
    def parse(results, conf_threshold: float = 0.25) -> Dict:
        """
        Parse Ultralytics detection results into a structured dict.
        Dynamically resolves class names from the model so it works with
        both COCO (yolo11n.pt) and VisDrone fine-tuned weights.

        Returns:
            {
                "boxes": np.ndarray (N, 4) - xyxy format
                "scores": np.ndarray (N,)
                "classes": np.ndarray (N,) - integer class ids
                "class_names_map": dict - id -> name
                "count": int - total detections
                "vehicle_count": int - vehicle-class only
                "class_counts": dict - per-class name counts
            }
        """
        # Get class names dynamically from model
        class_names_map = DetectionParser.get_class_names_from_model(results)

        boxes_list, scores_list, classes_list = [], [], []

        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes   = result.boxes.xyxy.cpu().numpy()
            scores  = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)

            mask = scores >= conf_threshold
            boxes_list.append(boxes[mask])
            scores_list.append(scores[mask])
            classes_list.append(classes[mask])

        if boxes_list:
            all_boxes   = np.concatenate(boxes_list, axis=0)
            all_scores  = np.concatenate(scores_list)
            all_classes = np.concatenate(classes_list)
        else:
            all_boxes   = np.zeros((0, 4))
            all_scores  = np.zeros(0)
            all_classes = np.zeros(0, dtype=int)

        # Count per class (by name)
        class_counts: Dict[str, int] = {}
        for cls_id in np.unique(all_classes):
            name = class_names_map.get(int(cls_id), f"cls_{cls_id}")
            class_counts[name] = int((all_classes == cls_id).sum())

        # Vehicle count: match by name, not hardcoded ID
        vehicle_count = sum(
            cnt for name, cnt in class_counts.items()
            if name.lower() in DetectionParser.VEHICLE_CLASS_NAMES
        )

        return {
            "boxes":           all_boxes,
            "scores":          all_scores,
            "classes":         all_classes,
            "class_names_map": class_names_map,
            "count":           len(all_boxes),
            "vehicle_count":   vehicle_count,
            "class_counts":    class_counts,
        }

