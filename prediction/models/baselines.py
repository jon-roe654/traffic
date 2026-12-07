"""
Baseline Prediction Models for Ablation Studies

Implements 5 baselines to compare against BTTP:
  1. NaiveBaseline      — predict last observed value
  2. LSTMBaseline       — 1-layer vanilla LSTM
  3. BiLSTMBaseline     — 2-layer BiLSTM (BTTP without Transformer)
  4. TransformerBaseline — Transformer-only encoder (BTTP without BiLSTM)
  5. ARIMABaseline      — classical ARIMA time-series model
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

from .bttp import PositionalEncoding


class LSTMBaseline(nn.Module):
    """Vanilla 1-layer LSTM predictor."""

    def __init__(self, input_dim: int = 64, hidden: int = 128,
                 n_congestion: int = 4, n_trend: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=1, batch_first=True)
        self.regression_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
        self.congestion_head = nn.Linear(hidden, n_congestion)
        self.trend_head = nn.Linear(hidden, n_trend)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, _ = self.lstm(x)
        feat = out[:, -1, :]
        return {
            "density": self.regression_head(feat),
            "congestion": self.congestion_head(feat),
            "trend": self.trend_head(feat),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BiLSTMBaseline(nn.Module):
    """2-layer BiLSTM predictor (BTTP ablation: no Transformer branch)."""

    def __init__(self, input_dim: int = 64, hidden: int = 256,
                 n_congestion: int = 4, n_trend: int = 3, dropout: float = 0.1):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_dim, hidden, num_layers=2,
            bidirectional=True, batch_first=True, dropout=dropout
        )
        out_dim = hidden * 2
        self.regression_head = nn.Sequential(nn.Linear(out_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.congestion_head = nn.Linear(out_dim, n_congestion)
        self.trend_head = nn.Linear(out_dim, n_trend)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out, _ = self.bilstm(x)
        feat = out[:, -1, :]
        return {
            "density": self.regression_head(feat),
            "congestion": self.congestion_head(feat),
            "trend": self.trend_head(feat),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransformerBaseline(nn.Module):
    """Transformer-only encoder (BTTP ablation: no BiLSTM branch)."""

    def __init__(self, input_dim: int = 64, d_model: int = 256, nhead: int = 4,
                 n_layers: int = 2, n_congestion: int = 4, n_trend: int = 3,
                 dropout: float = 0.1, seq_len: int = 30):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 10, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 2, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.regression_head = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 1))
        self.congestion_head = nn.Linear(d_model, n_congestion)
        self.trend_head = nn.Linear(d_model, n_trend)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.pos_enc(self.proj(x))
        out = self.encoder(x)
        feat = out.mean(dim=1)
        return {
            "density": self.regression_head(feat),
            "congestion": self.congestion_head(feat),
            "trend": self.trend_head(feat),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class NaiveBaseline:
    """Naive baseline: predict last observed density value (no learning)."""

    def predict(self, x: np.ndarray) -> Dict:
        """x: (T, D) feature window. Returns last density estimate."""
        last_density = float(x[-1, 0])  # assume feature[0] = density proxy
        return {
            "density": max(last_density, 0.0),
            "congestion_class": "Free",
            "trend_class": "Stable",
        }


class ARIMABaseline:
    """
    ARIMA(1,1,1) baseline for univariate traffic density forecasting.
    Requires statsmodels.
    """

    def __init__(self, order=(1, 1, 1)):
        self.order = order
        self._model = None

    def fit(self, series: np.ndarray):
        try:
            from statsmodels.tsa.arima.model import ARIMA
            self._model = ARIMA(series, order=self.order).fit()
        except ImportError:
            print("[ARIMA] statsmodels not installed. Install: pip install statsmodels")

    def predict(self, steps: int = 5) -> np.ndarray:
        if self._model is None:
            return np.zeros(steps)
        forecast = self._model.forecast(steps=steps)
        return np.maximum(forecast, 0.0)
