"""
Feature Engineering Pipeline

Orchestrates spatial + statistical + temporal + deep features
into a unified per-frame 512-dimensional feature vector.
"""

import numpy as np
from typing import Dict, List, Optional

from .spatial_features import SpatialFeatureExtractor
from .statistical_features import StatisticalFeatureExtractor
from .temporal_features import TemporalFeatureExtractor


class FeatureEngineeringPipeline:
    """
    Combines all feature types into a single normalized feature vector per frame.

    Feature composition:
      - Spatial:     10 + 4 zones = 14 features
      - Statistical: 34 features
      - Temporal:    10 features
      - Deep (FPN):  512 features (from FeatureExtractor)
      Total raw:     ~570 features (deep features dominate)

    After feature selection: 64-96 features.
    """

    def __init__(
        self,
        frame_width: int = 640,
        frame_height: int = 640,
        temporal_window: int = 5,
        include_deep: bool = True,
    ):
        self.spatial = SpatialFeatureExtractor(frame_width, frame_height)
        self.statistical = StatisticalFeatureExtractor()
        self.temporal = TemporalFeatureExtractor(window=temporal_window)
        self.include_deep = include_deep

    def extract_frame(
        self,
        detection: Dict,
        deep_features: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Extract and concatenate all features for a single frame.

        Args:
            detection:     Detection dict from AerialVehicleDetector
            deep_features: FPN feature vector from FeatureExtractor (optional)

        Returns:
            feature_vector: np.ndarray (512+ dimensions)
        """
        spatial_feats = self.spatial.extract(detection)
        stat_feats = self.statistical.extract(detection)
        temporal_feats = self.temporal.update(detection)

        components = [spatial_feats, stat_feats, temporal_feats]

        if self.include_deep and deep_features is not None:
            # Pool deep features to 64 dims via mean if needed
            deep = deep_features.flatten()
            components.append(deep)

        return np.concatenate(components).astype(np.float32)

    def extract_sequence(
        self,
        detections: List[Dict],
        deep_features_list: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Extract features for an entire video sequence.

        Args:
            detections: List of detection dicts (one per frame)
            deep_features_list: Optional list of FPN features

        Returns:
            feature_matrix: (N_frames, N_features)
        """
        self.temporal.reset()
        features = []
        for i, det in enumerate(detections):
            deep = deep_features_list[i] if deep_features_list is not None else None
            feat = self.extract_frame(det, deep)
            features.append(feat)
        return np.stack(features, axis=0)  # (N_frames, N_features)

    @property
    def n_features_no_deep(self) -> int:
        return self.spatial.n_features + self.statistical.n_features + self.temporal.n_features

    @property
    def n_features_with_deep(self) -> int:
        return self.n_features_no_deep + 512  # approximate
