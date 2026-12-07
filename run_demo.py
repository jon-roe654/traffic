"""
ATIS-XAI End-to-End Demo Script

Demonstrates the complete working pipeline using synthetic data:
  1. Preprocessing pipeline
  2. Feature engineering
  3. 3-stage feature selection
  4. BTTP model training
  5. Evaluation metrics
  6. SHAP explainability
  7. Grad-CAM visualization

Run: python run_demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

print("=" * 65)
print("  ATIS-XAI: Aerial Traffic Intelligence System Demo")
print("  YOLOv11+DCBAM | BiLSTM-Transformer | SHAP+Grad-CAM")
print("=" * 65)


# ─── 1. Preprocessing Demo ──────────────────────────────────────────
print("\n[1/7] Preprocessing Pipeline")

from preprocessing.pipeline import PreprocessingPipeline
from preprocessing.illumination import IlluminationCorrector, DarkChannelDehazer
from preprocessing.missing_value_handler import MissingValueHandler

# Create a synthetic test image
test_image = np.random.randint(80, 180, (480, 640, 3), dtype=np.uint8)
# Add simulated road
cv2.line(test_image, (0, 240), (640, 240), (70, 70, 70), 30)
cv2.line(test_image, (320, 0), (320, 480), (70, 70, 70), 25)
# Add some "haze" (bright offset)
test_image = np.clip(test_image.astype(int) + 40, 0, 255).astype(np.uint8)

pipeline = PreprocessingPipeline(
    apply_clahe=True,
    apply_dehazing=True,
    apply_noise_reduction=True,
    normalize=False,
)
processed, meta = pipeline.process(test_image)
print(f"  ✓ Input: {test_image.shape} | Output: {processed.shape}")
print(f"  ✓ Applied: {meta['applied']}")
print(f"  ✓ Fog score: {meta.get('fog_score', 'N/A')}")


# ─── 2. DCBAM Module ────────────────────────────────────────────────
print("\n[2/7] DCBAM Attention Module")

from detection.models.dcbam import DCBAM, DeformableCBAM

dcbam = DeformableCBAM(in_channels=256, reduction=16, spatial_kernel=7)
x_test = torch.randn(2, 256, 40, 40)  # batch=2, C=256, 40x40 feature map
out = dcbam(x_test)
print(f"  ✓ DCBAM input:  {list(x_test.shape)}")
print(f"  ✓ DCBAM output: {list(out.shape)}")
print(f"  ✓ DCBAM params: {sum(p.numel() for p in dcbam.parameters()):,}")


# ─── 3. Feature Engineering ─────────────────────────────────────────
print("\n[3/7] Feature Engineering")

from feature_engineering.spatial_features import SpatialFeatureExtractor
from feature_engineering.statistical_features import StatisticalFeatureExtractor
from feature_engineering.temporal_features import TemporalFeatureExtractor

# Simulate a detection output
mock_detection = {
    "boxes": np.array([
        [100, 200, 120, 215],
        [200, 205, 222, 218],
        [350, 210, 375, 224],
        [500, 198, 520, 211],
    ], dtype=np.float32),
    "scores": np.array([0.85, 0.72, 0.91, 0.63]),
    "classes": np.array([3, 3, 5, 3]),
    "count": 4,
    "vehicle_count": 4,
    "class_counts": {"car": 3, "truck": 1},
}

spatial = SpatialFeatureExtractor()
stat = StatisticalFeatureExtractor()
temporal = TemporalFeatureExtractor(window=5)

spatial_feats = spatial.extract(mock_detection)
stat_feats = stat.extract(mock_detection)
temporal_feats = temporal.update(mock_detection)

print(f"  ✓ Spatial features:     {spatial_feats.shape} (dim={len(spatial_feats)})")
print(f"  ✓ Statistical features: {stat_feats.shape} (dim={len(stat_feats)})")
print(f"  ✓ Temporal features:    {temporal_feats.shape} (dim={len(temporal_feats)})")
print(f"  ✓ Combined raw:         {len(spatial_feats)+len(stat_feats)+len(temporal_feats)} features")


# ─── 4. Feature Selection ───────────────────────────────────────────
print("\n[4/7] 3-Stage Feature Selection (MI + RFE + Lasso)")

from feature_engineering.feature_selector import ThreeStageFeatureSelector

# Generate synthetic feature matrix
rng = np.random.default_rng(42)
N_samples = 1000
N_raw_features = 100  # (reduced from 512 for speed in demo)
X_raw = rng.normal(0, 1, (N_samples, N_raw_features)).astype(np.float32)
y_density = (np.sin(X_raw[:, 0]) + 0.5 * X_raw[:, 1] +
             0.3 * rng.normal(0, 1, N_samples)).astype(np.float32)
y_density = (y_density - y_density.min()) / ((y_density.max() - y_density.min()) + 1e-6)

selector = ThreeStageFeatureSelector(
    mi_top_k=50,
    rfe_n_features=30,
    lasso_cv=3,
    target_features=20,
)

print("  Running 3-stage selection...")
X_selected = selector.fit_transform(X_raw, y_density)
print(f"  ✓ Input dim:    {X_raw.shape[1]} features")
print(f"  ✓ Selected dim: {X_selected.shape[1]} features")
print(f"  ✓ Reduction:    {100*(1-X_selected.shape[1]/X_raw.shape[1]):.0f}% fewer features")


# ─── 5. BTTP Training ───────────────────────────────────────────────
print("\n[5/7] BTTP BiLSTM-Transformer Training")

from prediction.models.bttp import BTTP
from prediction.dataset import make_synthetic_dataset
from prediction.train_predictor import train_bttp

# Create synthetic dataset
train_ds, val_ds, test_ds = make_synthetic_dataset(n_frames=3000, seed=42)

# Train BTTP
print("  Training BTTP (30 epochs, CPU demo)...")
Path("results/checkpoints").mkdir(parents=True, exist_ok=True)
model, history = train_bttp(
    train_ds, val_ds,
    input_dim=64,
    epochs=30,
    batch_size=32,
    lr=5e-4,
    device="cpu",
    checkpoint_path="results/checkpoints/bttp_demo.pth",
    verbose=True,
)
print(f"  ✓ BTTP parameters: {model.count_parameters():,}")
print(f"  ✓ Best val loss:   {min(history['val_loss']):.4f}")
print(f"  ✓ Best val MAE:    {min(history['val_mae']):.4f}")


# ─── 6. Evaluation ──────────────────────────────────────────────────
print("\n[6/7] Model Evaluation — Full Metrics")

from prediction.evaluate_predictor import evaluate_model, print_results_table
from prediction.models.baselines import LSTMBaseline, BiLSTMBaseline

metrics = evaluate_model(model, test_ds, device="cpu")
print_results_table(metrics, "BTTP (BiLSTM-Transformer)")

# Compare with BiLSTM baseline
print("  Training BiLSTM baseline for comparison...")
bilstm = BiLSTMBaseline(input_dim=64)
bilstm_optimizer = torch.optim.AdamW(bilstm.parameters(), lr=5e-4)

from torch.utils.data import DataLoader
from prediction.dataset import TrafficSequenceDataset
from prediction.models.bttp import BTTP as BTTPModel

train_loader = DataLoader(train_ds, batch_size=32, shuffle=False,
                          collate_fn=TrafficSequenceDataset.collate_fn)
bilstm.train()
for x, y_d, y_c, y_t in train_loader:
    out = bilstm(x)
    loss = BTTPModel.compute_loss(out, y_d, y_c, y_t)
    bilstm_optimizer.zero_grad()
    loss.backward()
    bilstm_optimizer.step()

bilstm.eval()
bilstm_metrics = evaluate_model(bilstm, test_ds, device="cpu")
print_results_table(bilstm_metrics, "BiLSTM Baseline")

mae_improvement = ((bilstm_metrics["mae"] - metrics["mae"]) / bilstm_metrics["mae"]) * 100
print(f"  BTTP MAE improvement over BiLSTM: {mae_improvement:.1f}%")


# ─── 7. XAI + Visualization ─────────────────────────────────────────
print("\n[7/7] XAI Explainability + Visualization")

from xai.shap_explainer import SHAPExplainer
from xai.gradcam import GradCAM

# SHAP on BTTP
background = np.random.default_rng(42).normal(0, 1, (30, 30, 64)).astype(np.float32)
test_x = np.random.default_rng(0).normal(0, 1, (10, 30, 64)).astype(np.float32)

explainer = SHAPExplainer(model, background, device="cpu", n_background=30)
shap_values = explainer.compute(test_x)
top_feats = explainer.top_features(shap_values, top_k=10)

Path("results/figures").mkdir(parents=True, exist_ok=True)
fig = explainer.plot_beeswarm(shap_values, test_x, top_k=10,
                              save_path="results/figures/shap_beeswarm.png")
plt.close()
print(f"  ✓ SHAP beeswarm plot saved to results/figures/shap_beeswarm.png")
print("  Top 5 features by SHAP importance:")
for i, (name, val) in enumerate(top_feats[:5]):
    print(f"    {i+1}. {name}: {val:.4f}")

# Grad-CAM synthetic demo
h, w = 300, 400
sample_img = np.ones((h, w, 3), dtype=np.uint8) * 110
cv2.line(sample_img, (0, h//2), (w, h//2), (70, 70, 70), 25)
vehicles = [(80, 140, 22, 13), (200, 148, 19, 12), (320, 144, 21, 12)]
for (vx, vy, vw, vh) in vehicles:
    cv2.rectangle(sample_img, (vx, vy), (vx+vw, vy+vh), (50, 100, 220), -1)
    cv2.rectangle(sample_img, (vx, vy), (vx+vw, vy+vh), (255, 255, 255), 1)

fake_det = {"boxes": np.array([[v[0],v[1],v[0]+v[2],v[1]+v[3]] for v in vehicles]),
            "vehicle_count": 3}
heatmap = GradCAM.synthetic_heatmap(sample_img, fake_det)
overlay = GradCAM.overlay(sample_img, heatmap)
cv2.imwrite("results/figures/gradcam_overlay.png", overlay)
print("  ✓ Grad-CAM overlay saved to results/figures/gradcam_overlay.png")

# Training curve plot
fig2, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(history["train_loss"], "b-", label="Train Loss")
axes[0].plot(history["val_loss"], "r--", label="Val Loss")
axes[0].set_title("Multi-task Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].plot(history["val_mae"], "g-", label="Val MAE", linewidth=2)
axes[1].axhline(y=4.0, color="r", linestyle="--", alpha=0.7, label="Target MAE<4.0")
axes[1].set_title("Validation MAE")
axes[1].legend()
axes[1].grid(alpha=0.3)
axes[1].spines[["top", "right"]].set_visible(False)

axes[2].plot(history["val_congestion_acc"], "m-", label="Congestion Acc", linewidth=2)
axes[2].axhline(y=0.85, color="r", linestyle="--", alpha=0.7, label="Target F1>0.85")
axes[2].set_title("Congestion Accuracy")
axes[2].legend()
axes[2].grid(alpha=0.3)
axes[2].spines[["top", "right"]].set_visible(False)

plt.suptitle("BTTP Training — ATIS-XAI Demo", fontsize=14, fontweight="bold")
plt.tight_layout()
fig2.savefig("results/figures/training_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Training curves saved to results/figures/training_curves.png")

# Final summary
print("\n" + "=" * 65)
print("  DEMO COMPLETE — ATIS-XAI")
print("=" * 65)
print(f"  BTTP MAE:           {metrics['mae']:.4f}  (target: < 4.0)")
print(f"  BTTP RMSE:          {metrics['rmse']:.4f}  (target: < 6.0)")
print(f"  BTTP R²:            {metrics['r2']:.4f}  (target: > 0.90)")
print(f"  Congestion F1:      {metrics['congestion_macro_f1']:.4f}  (target: > 0.85)")
print(f"  Congestion Acc:     {metrics['congestion_accuracy']:.4f}")
print(f"  Model Parameters:   {model.count_parameters():,}")
print()
print("  Output files:")
print("    results/checkpoints/bttp_demo.pth   — trained model")
print("    results/figures/shap_beeswarm.png   — SHAP importance")
print("    results/figures/gradcam_overlay.png — Grad-CAM overlay")
print("    results/figures/training_curves.png — training plots")
print()
print("  To launch the interactive dashboard:")
print("    cd traffic/")
print("    streamlit run visualization/dashboard.py")
print("=" * 65)
