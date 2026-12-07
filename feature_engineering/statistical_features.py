"""
Statistical Feature Extractor

Per-frame statistical features derived from detection bounding boxes:
  - Count-based features (total, per-class)
  - Bounding box statistics (mean, std, aspect ratio)
  - Confidence histogram
  - Class distribution vector
"""

import numpy as np
from typing import Dict


# VisDrone class names
CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
]
N_CLASSES = len(CLASS_NAMES)


class StatisticalFeatureExtractor:
    """
    Computes statistical summary features per detection frame.
    """

    def __init__(self, n_conf_bins: int = 5):
        self.n_conf_bins = n_conf_bins
        self.conf_bin_edges = np.linspace(0.0, 1.0, n_conf_bins + 1)

    def extract(self, detection: Dict) -> np.ndarray:
        """
        Args:
            detection: Detection dict with boxes, scores, classes, count

        Returns:
            feature_vector (shape: [n_statistical_features])
        """
        boxes = detection.get("boxes", np.zeros((0, 4)))
        scores = detection.get("scores", np.zeros(0))
        classes = detection.get("classes", np.zeros(0, dtype=int))
        count = detection.get("count", 0)

        if count == 0:
            return self._empty_features()

        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        areas = widths * heights
        aspect_ratios = widths / (heights + 1e-6)

        bbox_feats = np.array([
            # Count
            float(count),
            # Bbox width stats
            np.mean(widths), np.std(widths), np.min(widths), np.max(widths),
            # Bbox height stats
            np.mean(heights), np.std(heights), np.min(heights), np.max(heights),
            # Bbox area stats
            np.mean(areas), np.std(areas), np.max(areas),
            # Aspect ratio stats
            np.mean(aspect_ratios), np.std(aspect_ratios),
            # Confidence stats
            np.mean(scores), np.std(scores), np.min(scores), np.max(scores),
        ])

        # Confidence histogram (5 bins)
        conf_hist, _ = np.histogram(scores, bins=self.conf_bin_edges)
        conf_hist = conf_hist.astype(float) / max(count, 1)

        # Per-class counts (10 classes)
        class_dist = np.zeros(N_CLASSES, dtype=float)
        for i, name in enumerate(CLASS_NAMES):
            cls_count = detection.get("class_counts", {}).get(name, 0)
            class_dist[i] = cls_count / max(count, 1)

        # Small object fraction (boxes with area < 64 px²)
        small_frac = float((areas < 64).sum()) / max(count, 1)

        return np.concatenate([
            bbox_feats,
            conf_hist,
            class_dist,
            [small_frac],
        ]).astype(np.float32)

    def _empty_features(self) -> np.ndarray:
        n = 18 + self.n_conf_bins + N_CLASSES + 1
        return np.zeros(n, dtype=np.float32)

    @property
    def n_features(self) -> int:
        return 18 + self.n_conf_bins + N_CLASSES + 1  # = 34
