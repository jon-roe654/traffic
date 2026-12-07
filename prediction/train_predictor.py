"""
BTTP Training Script

Full training loop with:
  - Multi-task loss (density + congestion + trend)
  - AdamW optimizer + ReduceLROnPlateau scheduler
  - Early stopping with patience
  - Checkpoint saving (best val loss)
  - TensorBoard logging
  - Multi-seed support for CI reporting
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
import time

from .models.bttp import BTTP
from .dataset import TrafficSequenceDataset


def train_bttp(
    train_dataset: TrafficSequenceDataset,
    val_dataset: TrafficSequenceDataset,
    input_dim: int = 64,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    patience: int = 10,
    device: str = "cpu",
    checkpoint_path: str = "results/checkpoints/bttp_best.pth",
    log_dir: str = "results/logs/",
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[BTTP, Dict]:
    """
    Train the BTTP model and return the best checkpoint + training history.

    Args:
        train_dataset:   Training TrafficSequenceDataset
        val_dataset:     Validation TrafficSequenceDataset
        input_dim:       Feature dimension per timestep
        epochs:          Maximum training epochs
        batch_size:      Mini-batch size
        lr:              Initial learning rate
        weight_decay:    AdamW weight decay
        patience:        ReduceLROnPlateau patience
        device:          'cuda' or 'cpu'
        checkpoint_path: Path to save best model weights
        log_dir:         TensorBoard log directory
        seed:            Random seed for reproducibility
        verbose:         Print training progress

    Returns:
        (trained_model, history_dict)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=False,  # CRITICAL: no shuffle for temporal data
        num_workers=0,
        collate_fn=TrafficSequenceDataset.collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size * 2,
        shuffle=False, num_workers=0,
        collate_fn=TrafficSequenceDataset.collate_fn,
    )

    # Model
    model = BTTP(input_dim=input_dim).to(device)
    if verbose:
        print(f"[BTTP] Parameters: {model.count_parameters():,}")

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=patience, factor=0.5
    )

    # TensorBoard (optional)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=log_dir)
    except ImportError:
        writer = None

    history = {
        "train_loss": [], "val_loss": [],
        "train_mae": [], "val_mae": [],
        "val_congestion_acc": [],
    }
    best_val_loss = float("inf")
    best_epoch = 0
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        # ——— Training ———
        model.train()
        train_losses, train_maes = [], []
        t0 = time.time()

        for x_seq, y_density, y_cong, y_trend in train_loader:
            x_seq = x_seq.to(device)
            y_density = y_density.to(device)
            y_cong = y_cong.to(device)
            y_trend = y_trend.to(device)

            optimizer.zero_grad()
            outputs = model(x_seq)
            loss = BTTP.compute_loss(outputs, y_density, y_cong, y_trend)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())
            mae = torch.abs(outputs["density"].squeeze(-1) - y_density).mean().item()
            train_maes.append(mae)

        # ——— Validation ———
        model.eval()
        val_losses, val_maes, val_cong_correct = [], [], []

        with torch.no_grad():
            for x_seq, y_density, y_cong, y_trend in val_loader:
                x_seq = x_seq.to(device)
                y_density = y_density.to(device)
                y_cong = y_cong.to(device)
                y_trend = y_trend.to(device)

                outputs = model(x_seq)
                loss = BTTP.compute_loss(outputs, y_density, y_cong, y_trend)
                val_losses.append(loss.item())

                mae = torch.abs(outputs["density"].squeeze(-1) - y_density).mean().item()
                val_maes.append(mae)

                preds = outputs["congestion"].argmax(dim=1)
                val_cong_correct.append((preds == y_cong).float().mean().item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        train_mae = np.mean(train_maes)
        val_mae = np.mean(val_maes)
        cong_acc = np.mean(val_cong_correct)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)
        history["val_congestion_acc"].append(cong_acc)

        if writer:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("MAE/val", val_mae, epoch)
            writer.add_scalar("Acc/congestion", cong_acc, epoch)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_mae": val_mae,
            }, checkpoint_path)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val MAE: {val_mae:.4f} | Cong Acc: {cong_acc:.3f} | "
                f"Time: {elapsed:.1f}s | Best: Ep{best_epoch}"
            )

    if verbose:
        print(f"\n[BTTP] Training complete. Best val loss: {best_val_loss:.4f} at epoch {best_epoch}")

    # Load best checkpoint (weights_only=False needed for numpy scalar compatibility in PyTorch 2.6+)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    if writer:
        writer.close()

    return model, history
