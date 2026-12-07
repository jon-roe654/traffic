"""
Spatial Feature Extractor

Computes per-frame spatial features from detection results:
  - Vehicle density (count / ROI area)
  - Road occupancy ratio (bbox area union / frame area)
  - Spatial variance of vehicle centers
  - Mean nearest-neighbor distance
  - Lane distribution estimates
"""

import numpy as np
from typing import Dict, Optional
from scipy.spatial.distance import cdist


class SpatialFeatureExtractor:
    """
    Extracts spatial traffic features from a single frame's detection output.

    All features are scale-normalized (0-1 range where possible)
    to ensure compatibility with downstream ML models.
    """

    def __init__(self, frame_width: int = 640, frame_height: int = 640, n_zones: int = 4):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_area = frame_width * frame_height
        self.n_zones = n_zones  # number of horizontal zones for lane analysis

    def extract(self, detection: Dict) -> np.ndarray:
        """
        Extract spatial features from detection results.

        Args:
            detection: Dict from AerialVehicleDetector.detect()
                       Must have keys: boxes, classes, count

        Returns:
            feature_vector: np.ndarray (shape: [n_spatial_features])
        """
        boxes = detection.get("boxes", np.zeros((0, 4)))
        count = detection.get("count", 0)

        if count == 0:
            return self._empty_features()

        # Centers (cx, cy) of all detections
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        centers = np.stack([cx, cy], axis=1)

        # Box areas
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        areas = widths * heights

        features = np.array([
            # 1. Vehicle density (vehicles per 1000px²)
            count / (self.frame_area / 1000.0),

            # 2. Road occupancy ratio
            min(np.sum(areas) / self.frame_area, 1.0),

            # 3. Spatial variance (x)
            np.var(cx) / (self.frame_width ** 2),

            # 4. Spatial variance (y)
            np.var(cy) / (self.frame_height ** 2),

            # 5. Mean nearest-neighbor distance (normalized)
            self._mean_nn_distance(centers) / (self.frame_width + self.frame_height),

            # 6. Centroid x mean (normalized)
            np.mean(cx) / self.frame_width,

            # 7. Centroid y mean (normalized)
            np.mean(cy) / self.frame_height,

            # 8. Mean bbox width (normalized)
            np.mean(widths) / self.frame_width,

            # 9. Mean bbox height (normalized)
            np.mean(heights) / self.frame_height,

            # 10. Std of nearest-neighbor distances
            self._std_nn_distance(centers) / (self.frame_width + self.frame_height),
        ])

        # Zone distribution features (n_zones values)
        zone_feats = self._zone_distribution(cx)

        return np.concatenate([features, zone_feats])

    def _mean_nn_distance(self, centers: np.ndarray) -> float:
        """Mean distance from each vehicle to its nearest neighbor."""
        if len(centers) < 2:
            return float(max(self.frame_width, self.frame_height))
        dists = cdist(centers, centers)
        np.fill_diagonal(dists, np.inf)
        return float(np.mean(dists.min(axis=1)))

    def _std_nn_distance(self, centers: np.ndarray) -> float:
        if len(centers) < 2:
            return 0.0
        dists = cdist(centers, centers)
        np.fill_diagonal(dists, np.inf)
        return float(np.std(dists.min(axis=1)))

    def _zone_distribution(self, cx: np.ndarray) -> np.ndarray:
        """Split frame into n_zones horizontal lanes, count fraction in each."""
        zone_width = self.frame_width / self.n_zones
        counts = np.zeros(self.n_zones)
        for i in range(self.n_zones):
            counts[i] = np.sum((cx >= i * zone_width) & (cx < (i + 1) * zone_width))
        total = max(counts.sum(), 1)
        return counts / total

    def _empty_features(self) -> np.ndarray:
        return np.zeros(10 + self.n_zones, dtype=np.float32)

    @property
    def n_features(self) -> int:
        return 10 + self.n_zones
