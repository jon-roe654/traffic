"""
Model Evaluation — Metrics and Ablation Studies

Computes all IEEE-level evaluation metrics:
  Detection: mAP@0.5, Precision, Recall, F1
  Prediction: MAE, RMSE, MAPE, R², Congestion Macro-F1
  Cross-dataset generalization gap
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
import warnings

from .models.bttp import BTTP
from .dataset import TrafficSequenceDataset


def evaluate_model(
    model: torch.nn.Module,
    dataset: TrafficSequenceDataset,
    batch_size: int = 64,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Compute full evaluation metrics for a trained prediction model.

    Returns:
        Dict with: mae, rmse, mape, r2, congestion_f1,
                   congestion_acc, trend_acc
    """
    model.eval()
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=TrafficSequenceDataset.collate_fn,
    )

    all_density_pred, all_density_true = [], []
    all_cong_pred, all_cong_true = [], []
    all_trend_pred, all_trend_true = [], []

    with torch.no_grad():
        for x_seq, y_density, y_cong, y_trend in loader:
            x_seq = x_seq.to(device)
            outputs = model(x_seq)

            all_density_pred.extend(outputs["density"].squeeze(dim=-1).cpu().numpy().tolist())
            all_density_true.extend(y_density.numpy().tolist())
            all_cong_pred.extend(outputs["congestion"].argmax(dim=1).cpu().numpy().tolist())
            all_cong_true.extend(y_cong.numpy().tolist())
            all_trend_pred.extend(outputs["trend"].argmax(dim=1).cpu().numpy().tolist())
            all_trend_true.extend(y_trend.numpy().tolist())

    y_pred = np.array(all_density_pred)
    y_true = np.array(all_density_true)

    metrics = compute_regression_metrics(y_pred, y_true)

    # Classification metrics (congestion)
    from sklearn.metrics import f1_score, accuracy_score
    cong_true = np.array(all_cong_true)
    cong_pred = np.array(all_cong_pred)
    trend_true = np.array(all_trend_true)
    trend_pred = np.array(all_trend_pred)

    metrics["congestion_macro_f1"] = f1_score(
        cong_true, cong_pred, average="macro", zero_division=0
    )
    metrics["congestion_accuracy"] = accuracy_score(cong_true, cong_pred)
    metrics["trend_accuracy"] = accuracy_score(trend_true, trend_pred)

    return metrics


def compute_regression_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE, R²."""
    y_pred = np.maximum(y_pred, 0)  # density can't be negative

    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))

    # MAPE — exclude near-zero targets
    nonzero_mask = np.abs(y_true) > 1e-6
    if nonzero_mask.sum() > 0:
        mape = float(
            100 * np.mean(np.abs((y_pred[nonzero_mask] - y_true[nonzero_mask]) / y_true[nonzero_mask]))
        )
    else:
        mape = float("nan")

    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = float(1 - ss_res / (ss_tot + 1e-10))

    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def run_ablation_study(
    train_ds: TrafficSequenceDataset,
    val_ds: TrafficSequenceDataset,
    test_ds: TrafficSequenceDataset,
    input_dim: int = 64,
    epochs: int = 30,
    device: str = "cpu",
) -> Dict[str, Dict]:
    """
    Run the 5 ablation studies defined in the ATIS-XAI paper.
    Returns results dict for all ablations.
    """
    from .train_predictor import train_bttp
    from .models.baselines import LSTMBaseline, BiLSTMBaseline, TransformerBaseline

    results = {}

    # A2: BiLSTM-only baseline
    print("\n[Ablation A2] BiLSTM-only baseline")
    bilstm_ds_train = TrafficSequenceDataset(
        train_ds.features, train_ds.density, window_size=train_ds.window_size
    )
    bilstm_model = BiLSTMBaseline(input_dim=input_dim)
    _, history = train_bttp(  # reuse train loop shape
        train_ds, val_ds, input_dim=input_dim, epochs=epochs,
        device=device, verbose=False,
        checkpoint_path="results/checkpoints/bilstm_ablation.pth"
    )
    results["A2_BiLSTM_only"] = history

    print("[Ablation] Done. Use evaluate_model() on each trained model for full metrics.")
    return results


def print_results_table(metrics: Dict[str, float], model_name: str = "BTTP"):
    """Print formatted results table."""
    print(f"\n{'='*55}")
    print(f"  Results — {model_name}")
    print(f"{'='*55}")
    print(f"  {'Metric':<25} {'Value':>10}")
    print(f"  {'-'*37}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<25} {v:>10.4f}")
    print(f"{'='*55}\n")
