"""
Temporal Feature Extractor

Computes inter-frame (temporal) features using a sliding window
over consecutive frames in a video sequence:
  - Frame-delta count (change in vehicle count)
  - Centroid displacement (velocity proxy)
  - Occupancy ratio delta
  - Congestion index change
  - Flow vector estimate
"""

import numpy as np
from collections import deque
from typing import Dict, Optional


class TemporalFeatureExtractor:
    """
    Maintains a rolling window of past frame features to compute
    temporal delta features (velocity, flow, congestion change).

    Usage:
        extractor = TemporalFeatureExtractor(window=5)
        for frame_detection in video:
            temporal_feats = extractor.update(frame_detection)
    """

    def __init__(self, window: int = 5):
        self.window = window
        self._count_history = deque(maxlen=window)
        self._center_history = deque(maxlen=window)
        self._occupancy_history = deque(maxlen=window)
        self._congestion_history = deque(maxlen=window)

    def update(self, detection: Dict, frame_area: float = 640 * 640) -> np.ndarray:
        """
        Update history with new frame and return temporal features.

        Args:
            detection: Detection dict from current frame
            frame_area: Total frame area in pixels

        Returns:
            temporal_feature_vector (shape: [n_temporal_features])
        """
        boxes = detection.get("boxes", np.zeros((0, 4)))
        count = detection.get("count", 0)

        # Compute current frame summary
        if count > 0:
            cx_mean = np.mean((boxes[:, 0] + boxes[:, 2]) / 2)
            cy_mean = np.mean((boxes[:, 1] + boxes[:, 3]) / 2)
            occupancy = np.sum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) / frame_area
        else:
            cx_mean, cy_mean = 0.0, 0.0
            occupancy = 0.0

        congestion = count / max(frame_area / 1000, 1)  # simple density

        # Append to history
        self._count_history.append(count)
        self._center_history.append((cx_mean, cy_mean))
        self._occupancy_history.append(occupancy)
        self._congestion_history.append(congestion)

        return self._compute_features()

    def _compute_features(self) -> np.ndarray:
        n = len(self._count_history)

        if n < 2:
            return np.zeros(self.n_features, dtype=np.float32)

        counts = np.array(list(self._count_history))
        centers = np.array(list(self._center_history))
        occupancies = np.array(list(self._occupancy_history))
        congestions = np.array(list(self._congestion_history))

        # Frame-delta count (last vs second-to-last)
        delta_count = float(counts[-1] - counts[-2])

        # Centroid velocity (Euclidean displacement between consecutive frames)
        displacements = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        mean_velocity = float(np.mean(displacements))
        max_velocity = float(np.max(displacements))

        # Occupancy delta
        delta_occupancy = float(occupancies[-1] - occupancies[-2])
        mean_occupancy = float(np.mean(occupancies))

        # Congestion delta
        delta_congestion = float(congestions[-1] - congestions[-2])

        # Count trend (slope via linear regression)
        if n >= 3:
            t = np.arange(n)
            slope = float(np.polyfit(t, counts, 1)[0])
        else:
            slope = 0.0

        # Mean count over window
        mean_count = float(np.mean(counts))
        std_count = float(np.std(counts))

        # Flow trend class proxy: +1 increasing, 0 stable, -1 decreasing
        if delta_count > 1:
            trend = 1.0
        elif delta_count < -1:
            trend = -1.0
        else:
            trend = 0.0

        return np.array([
            delta_count,
            mean_velocity,
            max_velocity,
            delta_occupancy,
            mean_occupancy,
            delta_congestion,
            slope,
            mean_count,
            std_count,
            trend,
        ], dtype=np.float32)

    def reset(self):
        """Reset history for a new video sequence."""
        self._count_history.clear()
        self._center_history.clear()
        self._occupancy_history.clear()
        self._congestion_history.clear()

    @property
    def n_features(self) -> int:
        return 10
