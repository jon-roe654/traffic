"""
Traffic Sequence Dataset — Sliding Window Time-Series Dataset

Creates overlapping windows of T frames from feature matrices
for BTTP training. Maintains temporal ordering (no random shuffle
to prevent data leakage).

Traffic density labels are derived from detection counts.
Congestion class labels are computed via Congestion Index formula.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple


def compute_congestion_label(density: float) -> int:
    """
    Map density to 4-class congestion label.
    Free < 0.2 | Light 0.2–0.5 | Moderate 0.5–0.8 | Heavy > 0.8
    (normalized density assumed in [0, 1])
    """
    if density < 0.2:   return 0  # Free
    elif density < 0.5: return 1  # Light
    elif density < 0.8: return 2  # Moderate
    else:               return 3  # Heavy


def compute_trend_label(density_sequence: np.ndarray) -> int:
    """
    Compute flow trend from a density window via linear regression slope.
    Increasing=2, Stable=1, Decreasing=0
    """
    if len(density_sequence) < 2:
        return 1  # Stable

    t = np.arange(len(density_sequence))
    slope = np.polyfit(t, density_sequence, 1)[0]

    if slope > 0.01:    return 2  # Increasing
    elif slope < -0.01: return 0  # Decreasing
    else:               return 1  # Stable


class TrafficSequenceDataset(Dataset):
    """
    Sliding window dataset for temporal traffic prediction.

    Args:
        features:     np.ndarray (N_frames, N_features)
        density:      np.ndarray (N_frames,) — traffic density per frame
        window_size:  Number of past frames per sample (T=30)
        stride:       Sliding step (1 = maximum overlap)
        predict_ahead: Number of frames ahead to predict (5)
        augment:      Add Gaussian noise to features during training
    """

    def __init__(
        self,
        features: np.ndarray,
        density: np.ndarray,
        window_size: int = 30,
        stride: int = 1,
        predict_ahead: int = 1,
        augment: bool = False,
        noise_std: float = 0.01,
    ):
        assert len(features) == len(density), "Feature and density arrays must match"
        assert len(features) >= window_size + predict_ahead, \
            f"Need at least {window_size + predict_ahead} frames"

        self.features = features.astype(np.float32)
        self.density = density.astype(np.float32)
        self.window_size = window_size
        self.stride = stride
        self.predict_ahead = predict_ahead
        self.augment = augment
        self.noise_std = noise_std

        # Build index of (start, end, target) windows
        self.indices = []
        n = len(features)
        for start in range(0, n - window_size - predict_ahead + 1, stride):
            end = start + window_size
            target_idx = end + predict_ahead - 1
            self.indices.append((start, end, target_idx))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        start, end, target_idx = self.indices[idx]
        x = self.features[start:end].copy()  # (T, D)

        if self.augment:
            x += np.random.normal(0, self.noise_std, x.shape).astype(np.float32)

        target_density = float(self.density[target_idx])
        target_congestion = compute_congestion_label(
            target_density / (self.density.max() + 1e-6)
        )
        target_trend = compute_trend_label(self.density[start:end])

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(target_density, dtype=torch.float32),
            torch.tensor(target_congestion, dtype=torch.long),
            torch.tensor(target_trend, dtype=torch.long),
        )

    @staticmethod
    def collate_fn(batch):
        x, d, c, t = zip(*batch)
        return (
            torch.stack(x),
            torch.stack(d),
            torch.stack(c),
            torch.stack(t),
        )


def make_synthetic_dataset(
    n_frames: int = 5000,
    n_features: int = 64,
    window_size: int = 30,
    seed: int = 42,
) -> Tuple[TrafficSequenceDataset, TrafficSequenceDataset, TrafficSequenceDataset]:
    """
    Generate synthetic traffic data for demo/testing when real datasets are unavailable.

    Simulates realistic traffic patterns:
      - Morning rush (frames 0-500)
      - Midday steady (frames 500-1500)
      - Evening rush (frames 1500-2200)
      - Night low (frames 2200-5000)
    """
    rng = np.random.default_rng(seed)

    # Each split needs at least (window_size + predict_ahead) frames to form 1 sample
    min_per_split = window_size + 1   # predict_ahead defaults to 1
    min_total     = min_per_split * 3

    # Silently expand n_frames if the user passed too small a value
    if n_frames < min_total:
        n_frames = min_total

    # Generate realistic density pattern over 4 days
    t = np.linspace(0, 24 * 4, n_frames)  # 4 days (96 hours)
    t_mod = t % 24  # wrap time of day

    # Rush hour simulation
    morning  = 0.8 * np.exp(-((t_mod - 8)  ** 2) / 2)
    evening  = 0.9 * np.exp(-((t_mod - 17) ** 2) / 3)
    baseline = 0.1 + 0.05 * np.sin(2 * np.pi * t_mod / 24)
    density  = morning + evening + baseline
    density += rng.normal(0, 0.03, n_frames)  # add noise
    density  = np.clip(density, 0, 1)

    # Generate correlated features
    features = rng.normal(0, 1, (n_frames, n_features)).astype(np.float32)
    # First few features correlated with density
    for i in range(min(10, n_features)):
        features[:, i] += (density * 2).astype(np.float32)

    # Train/val/test split (70/15/15) — temporal order preserved
    # Each split guaranteed >= min_per_split frames
    n_train = max(min_per_split, int(n_frames * 0.70))
    n_val   = max(min_per_split, int(n_frames * 0.15))
    n_test  = n_frames - n_train - n_val

    # If rounding ate into n_test, shrink n_val then n_train to recover
    if n_test < min_per_split:
        n_val  = max(min_per_split, n_val - (min_per_split - n_test))
        n_test = n_frames - n_train - n_val
    if n_test < min_per_split:
        n_train = max(min_per_split, n_train - (min_per_split - n_test))
        n_test  = n_frames - n_train - n_val

    train_ds = TrafficSequenceDataset(
        features[:n_train], density[:n_train],
        window_size=window_size, augment=True
    )
    val_ds = TrafficSequenceDataset(
        features[n_train:n_train + n_val], density[n_train:n_train + n_val],
        window_size=window_size
    )
    test_ds = TrafficSequenceDataset(
        features[n_train + n_val:n_train + n_val + n_test],
        density[n_train + n_val:n_train + n_val + n_test],
        window_size=window_size
    )

    print(f"[Dataset] Synthetic: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    return train_ds, val_ds, test_ds

