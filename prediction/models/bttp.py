"""
BTTP — BiLSTM-Transformer Traffic Predictor (Novel Contribution C5)

Architecture:
  Input sequence [B, T, D] (T=30 frames, D=64 selected features)
  ↓
  Linear projection → d_model=256
  ↓ (parallel branches)
  BiLSTM encoder (2-layer, hidden=256) → local temporal patterns → [B, 512]
  Transformer encoder (2-layer, nhead=4) → long-range attention → [B, 256]
  ↓
  Adaptive Fusion: Concat → Linear(768→256) + LayerNorm + Dropout + ReLU
  ↓ (3 output heads)
  Regression Head: density (vehicles/100m²) — MSE loss
  Classification Head: congestion class (Free/Light/Moderate/Heavy) — CE loss
  Trend Head: flow trend (Inc/Stable/Dec) — CE loss

Multi-task loss:
  L = 0.6·MSE_density + 0.3·CE_congestion + 0.1·CE_trend

Total params: ~4.2M | Training: ~45 min (RTX 3080, 100 epochs, batch=32)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer encoder.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model)"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class BTTP(nn.Module):
    """
    BiLSTM-Transformer Traffic Predictor.

    Args:
        input_dim:      Number of input features per timestep (64 after selection)
        d_model:        Transformer/projection hidden dimension (256)
        nhead:          Number of attention heads (4)
        transformer_layers: Number of Transformer encoder layers (2)
        lstm_hidden:    BiLSTM hidden size per direction (256; total=512 bidirectional)
        lstm_layers:    Number of BiLSTM layers (2)
        seq_len:        Input sequence length in frames (30)
        n_congestion:   Number of congestion classes (4)
        n_trend:        Number of trend classes (3)
        dropout:        Dropout rate
        fusion_dropout: Dropout before output heads
    """

    def __init__(
        self,
        input_dim: int = 64,
        d_model: int = 256,
        nhead: int = 4,
        transformer_layers: int = 2,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        seq_len: int = 30,
        n_congestion: int = 4,
        n_trend: int = 3,
        dropout: float = 0.1,
        fusion_dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.lstm_hidden = lstm_hidden
        self.seq_len = seq_len

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)

        # Branch A: BiLSTM Encoder
        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        bilstm_out_dim = lstm_hidden * 2  # 512 (bidirectional)

        # Branch B: Transformer Encoder
        self.pos_encoding = PositionalEncoding(d_model, max_len=seq_len + 10, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,  # 512
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN for training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)

        # Adaptive Fusion Layer
        fusion_in_dim = bilstm_out_dim + d_model   # 512 + 256 = 768
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(fusion_dropout),
            nn.ReLU(inplace=True),
        )

        # Output Heads
        self.regression_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.congestion_head = nn.Linear(d_model, n_congestion)
        self.trend_head = nn.Linear(d_model, n_trend)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor (B, T, input_dim)

        Returns:
            Dict with keys:
              'density':    (B, 1)  — predicted traffic density
              'congestion': (B, 4)  — congestion class logits
              'trend':      (B, 3)  — flow trend logits
        """
        B, T, D = x.shape

        # Project input
        x_proj = self.input_proj(x)   # (B, T, d_model)

        # Branch A: BiLSTM
        lstm_out, _ = self.bilstm(x_proj)      # (B, T, 2*lstm_hidden)
        lstm_feat = lstm_out[:, -1, :]          # last timestep → (B, 512)

        # Branch B: Transformer
        x_pe = self.pos_encoding(x_proj)        # (B, T, d_model)
        tr_out = self.transformer(x_pe)          # (B, T, d_model)
        tr_feat = tr_out.mean(dim=1)             # mean pooling → (B, d_model)

        # Fusion
        fused = self.fusion(
            torch.cat([lstm_feat, tr_feat], dim=-1)  # (B, 768)
        )   # → (B, d_model=256)

        return {
            "density":    self.regression_head(fused),       # (B, 1)
            "congestion": self.congestion_head(fused),        # (B, 4)
            "trend":      self.trend_head(fused),             # (B, 3)
        }

    def predict(self, x: torch.Tensor) -> Dict[str, object]:
        """
        Convenience inference method with decoded outputs.

        Returns:
            Dict with 'density' (float), 'congestion_class' (str),
                      'trend_class' (str), 'congestion_idx' (int)
        """
        CONGESTION_LABELS = ["Free", "Light", "Moderate", "Heavy"]
        TREND_LABELS = ["Decreasing", "Stable", "Increasing"]

        self.eval()
        with torch.no_grad():
            out = self.forward(x)

        density = float(out["density"].squeeze())
        cong_idx = int(out["congestion"].argmax(dim=-1).item())
        trend_idx = int(out["trend"].argmax(dim=-1).item())

        return {
            "density": max(density, 0.0),
            "congestion_class": CONGESTION_LABELS[cong_idx],
            "congestion_idx": cong_idx,
            "trend_class": TREND_LABELS[trend_idx],
            "trend_idx": trend_idx,
        }

    @staticmethod
    def compute_loss(
        outputs: Dict[str, torch.Tensor],
        y_density: torch.Tensor,
        y_congestion: torch.Tensor,
        y_trend: torch.Tensor,
        weights: Tuple[float, float, float] = (0.6, 0.3, 0.1),
    ) -> torch.Tensor:
        """
        Multi-task loss: L = w1·MSE(density) + w2·CE(congestion) + w3·CE(trend)
        """
        mse = F.mse_loss(outputs["density"].squeeze(-1), y_density.float())
        ce_cong = F.cross_entropy(outputs["congestion"], y_congestion.long())
        ce_trend = F.cross_entropy(outputs["trend"], y_trend.long())
        return weights[0] * mse + weights[1] * ce_cong + weights[2] * ce_trend

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
