"""
SHAP Explainability for BTTP (Novel Contribution C6 — Part 1)

Uses SHAP DeepExplainer to compute per-feature importance scores
for the BTTP traffic density predictions.

Outputs:
  - Feature importance rankings (beeswarm plot data)
  - Per-sample SHAP values
  - Top-K most influential features with interpretations
"""

import numpy as np
try:
    import torch
except ImportError:
    torch = None
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Feature name lookup for interpretability
FEATURE_DESCRIPTIONS = {
    0:  "Vehicle density (count/area)",
    1:  "Road occupancy ratio",
    2:  "Spatial variance (x-axis)",
    3:  "Spatial variance (y-axis)",
    4:  "Mean nearest-neighbor distance",
    5:  "Mean centroid x",
    6:  "Mean centroid y",
    7:  "Mean bbox width",
    8:  "Mean bbox height",
    9:  "Std nearest-neighbor distance",
    10: "Total vehicle count",
    11: "Mean bbox width (stats)",
    12: "Std bbox width",
    13: "Mean bbox height (stats)",
    14: "Std bbox height",
    15: "Mean bbox area",
    16: "Std bbox area",
    17: "Mean confidence score",
    18: "Delta count (frame-to-frame)",
    19: "Mean centroid velocity",
    20: "Occupancy change",
    21: "Congestion delta",
    22: "Count trend slope",
    23: "Mean count (window)",
    24: "Count standard deviation",
}


class SHAPExplainer:
    """
    SHAP DeepExplainer wrapper for BTTP model.

    Computes Shapley values to explain which input features
    most strongly influence the model's density predictions.

    Usage:
        explainer = SHAPExplainer(model, background_data)
        shap_values = explainer.compute(test_data)
        explainer.plot_beeswarm(shap_values, test_data)
    """

    def __init__(
        self,
        model: object,
        background: np.ndarray,
        device: str = "cpu",
        n_background: int = 100,
    ):
        """
        Args:
            model:        Trained BTTP model
            background:   Background dataset (N, T, D) numpy array
            device:       Compute device
            n_background: Number of background samples for DeepExplainer
        """
        self.model = model
        self.device = device
        self.model.eval()

        # Sample background for efficiency
        if len(background) > n_background:
            idx = np.random.choice(len(background), n_background, replace=False)
            background = background[idx]

        self.background = torch.tensor(background, dtype=torch.float32).to(device)
        self._explainer = None

    def _init_explainer(self):
        """Lazy initialization of SHAP DeepExplainer."""
        try:
            import shap

            # Wrapper: SHAP expects a PyTorch module that outputs a single tensor.
            # Since BTTP returns a dict, we wrap it to return only the density tensor.
            class BTTPDensityWrapper(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model
                def forward(self, x):
                    return self.model(x)["density"]

            wrapped_model = BTTPDensityWrapper(self.model)

            self._explainer = shap.DeepExplainer(
                (wrapped_model, self.background),  # (model, background)
                self.background
            )
        except ImportError:
            print("[SHAP] shap library not installed. Using fallback feature importance.")
            self._explainer = None
        except Exception as e:
            print(f"[SHAP] DeepExplainer init failed: {e}. Using gradient-based fallback.")
            self._explainer = None

    def compute(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SHAP values for input data.

        Args:
            X: Test data (N, T, D) numpy array

        Returns:
            shap_values: (N, T, D) — SHAP value per input timestep-feature
        """
        if self._explainer is None:
            self._init_explainer()

        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)

        if self._explainer is not None:
            try:
                import shap
                shap_values = self._explainer.shap_values(X_tensor)
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]
                return np.array(shap_values)
            except Exception:
                pass

        # Fallback: gradient-based importance via input gradient
        return self._gradient_importance(X_tensor)

    def _gradient_importance(self, X_tensor: np.ndarray) -> np.ndarray:
        """
        Gradient-based feature importance as SHAP approximation.
        |∂output/∂input| * |input| ≈ integrated gradients.
        """
        X_tensor = X_tensor.requires_grad_(True)
        self.model.eval()
        outputs = self.model(X_tensor)
        density = outputs["density"].sum()
        density.backward()
        gradients = X_tensor.grad.detach().cpu().numpy()
        x_np = X_tensor.detach().cpu().numpy()
        return np.abs(gradients * x_np)

    def feature_importance(self, shap_values: np.ndarray) -> np.ndarray:
        """
        Collapse (N, T, D) SHAP values to per-feature importance (D,).
        Mean absolute SHAP across samples and timesteps.
        """
        return np.mean(np.abs(shap_values), axis=(0, 1))  # (D,)

    def top_features(
        self,
        shap_values: np.ndarray,
        top_k: int = 20,
        feature_names: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Return top-K features sorted by mean |SHAP|."""
        importance = self.feature_importance(shap_values)
        top_idx = np.argsort(importance)[-top_k:][::-1]

        results = []
        for idx in top_idx:
            name = (feature_names[idx] if feature_names else
                    FEATURE_DESCRIPTIONS.get(idx, f"Feature_{idx}"))
            results.append((name, float(importance[idx])))
        return results

    def plot_beeswarm(
        self,
        shap_values: np.ndarray,
        X: np.ndarray,
        feature_names: Optional[List[str]] = None,
        top_k: int = 20,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Generate a beeswarm-style feature importance bar plot.
        (Full shap.plots.beeswarm requires shap library; this is a clean fallback)
        """
        importance = self.feature_importance(shap_values)
        top_idx = np.argsort(importance)[-top_k:]

        names = []
        for idx in top_idx:
            name = (feature_names[idx] if feature_names else
                    FEATURE_DESCRIPTIONS.get(int(idx), f"Feature {idx}"))
            names.append(name)
        values = importance[top_idx]

        fig, ax = plt.subplots(figsize=(9, max(5, top_k * 0.35)))
        colors = plt.cm.RdYlBu_r(np.linspace(0.1, 0.9, len(values)))
        bars = ax.barh(range(len(names)), values, color=colors, edgecolor="white", height=0.7)

        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("Mean |SHAP Value|  (impact on density prediction)", fontsize=10)
        ax.set_title("BTTP Feature Importance — SHAP Analysis", fontsize=12, fontweight="bold")
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.3)

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[SHAP] Saved beeswarm plot: {save_path}")

        return fig
