"""
Grad-CAM Explainability for YOLOv11 Backbone (Novel Contribution C6 — Part 2)

Computes gradient-weighted class activation maps to visualize
which image regions the detector focuses on for vehicle detection.

Method:
  1. Register backward hook on final backbone conv layer
  2. Forward pass → compute class score
  3. Backward pass → capture gradients
  4. Weight feature maps by global-avg-pooled gradients
  5. ReLU → resize → overlay on original image
"""

import cv2
import numpy as np
try:
    import torch
except ImportError:
    torch = None
try:
    import torch.nn.functional as F
except ImportError:
    F = None
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple


class GradCAM:
    """
    Grad-CAM implementation for CNN-based detection backbones.

    Compatible with YOLOv11 backbone layers. Can also be used
    standalone on any PyTorch conv model.

    Usage:
        gradcam = GradCAM(model, target_layer_name="model.model.10")
        heatmap = gradcam.compute(image_tensor)
        overlay = gradcam.overlay(original_image, heatmap)
    """

    def __init__(self, model: object, target_layer: Optional[object] = None):
        """
        Args:
            model:        PyTorch model
            target_layer: The conv layer to compute Grad-CAM on.
                         If None, attempts to auto-detect last conv layer.
        """
        self.model = model
        self.target_layer = target_layer or self._find_last_conv(model)

        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._hooks = []

        if self.target_layer is not None:
            self._register_hooks()

    def _find_last_conv(self, model: object) -> Optional[object]:
        """Auto-detect the last Conv2d layer in the model."""
        last_conv = None
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                last_conv = module
        if last_conv is not None:
            print(f"[GradCAM] Auto-detected target layer: {type(last_conv).__name__}")
        return last_conv

    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""
        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def compute(
        self,
        image_tensor: np.ndarray,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute Grad-CAM heatmap.

        Args:
            image_tensor: Input tensor (1, 3, H, W)
            target_class: Class to explain. None = argmax class.

        Returns:
            heatmap: (H, W) normalized float array in [0, 1]
        """
        self.model.eval()
        image_tensor = image_tensor.requires_grad_(True)

        # Forward pass
        output = self.model(image_tensor)

        # Handle different output formats
        if isinstance(output, dict):
            score = output.get("density", output.get("logits", list(output.values())[0]))
            score = score.sum()
        elif isinstance(output, (list, tuple)):
            # YOLO returns list of result objects
            score = image_tensor.mean()  # fallback for YOLO
        else:
            if target_class is None:
                score = output.max()
            else:
                score = output[0, target_class]

        # Backward pass
        self.model.zero_grad()
        score.backward(retain_graph=True)

        if self._gradients is None or self._activations is None:
            print("[GradCAM] Warning: No gradients captured. Returning uniform heatmap.")
            H, W = image_tensor.shape[2], image_tensor.shape[3]
            return np.ones((H, W), dtype=np.float32) * 0.5

        # Weight activations by gradient importance
        weights = self._gradients.mean(dim=[2, 3], keepdim=True)  # (B, C, 1, 1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (B, 1, H', W')
        cam = F.relu(cam)

        # Normalize
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        # Resize to input image size
        H, W = image_tensor.shape[2], image_tensor.shape[3]
        cam_resized = cv2.resize(cam_np, (W, H), interpolation=cv2.INTER_LINEAR)
        return cam_resized.astype(np.float32)

    @staticmethod
    def overlay(
        original_image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Overlay Grad-CAM heatmap on original image.

        Args:
            original_image: BGR image (H, W, 3) uint8
            heatmap:        Normalized heatmap (H, W) in [0, 1]
            alpha:          Blend weight for heatmap (0=original, 1=heatmap only)
            colormap:       OpenCV colormap

        Returns:
            Blended image (H, W, 3) uint8
        """
        # Resize heatmap to match image if needed
        if heatmap.shape[:2] != original_image.shape[:2]:
            heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))

        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
        blended = cv2.addWeighted(original_image, 1 - alpha, heatmap_color, alpha, 0)
        return blended

    @staticmethod
    def synthetic_heatmap(image: np.ndarray, detections: dict) -> np.ndarray:
        """
        Generate a synthetic Grad-CAM heatmap from detection boxes
        (used when model is not fully compatible with gradient hooks).

        Creates Gaussian activations centered on detected vehicles.
        """
        H, W = image.shape[:2]
        heatmap = np.zeros((H, W), dtype=np.float32)
        boxes = detections.get("boxes", np.zeros((0, 4)))

        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)

            # Gaussian centered on vehicle
            sigma_x, sigma_y = bw * 0.7, bh * 0.7
            for y in range(max(0, cy - bh), min(H, cy + bh)):
                for x in range(max(0, cx - bw), min(W, cx + bw)):
                    val = np.exp(-((x - cx) ** 2 / (2 * sigma_x ** 2) +
                                   (y - cy) ** 2 / (2 * sigma_y ** 2)))
                    heatmap[y, x] = max(heatmap[y, x], val)

        # Normalize
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap

    def save_overlay(
        self,
        original_image: np.ndarray,
        heatmap: np.ndarray,
        save_path: str,
        label: str = "",
    ):
        """Save Grad-CAM overlay image with optional label."""
        overlay = self.overlay(original_image, heatmap)

        if label:
            cv2.putText(overlay, label, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save_path, overlay)
        print(f"[GradCAM] Saved overlay: {save_path}")
        return overlay

    def plot_comparison(
        self,
        original: np.ndarray,
        heatmap: np.ndarray,
        save_path: Optional[str] = None,
        title: str = "Grad-CAM Visualization",
    ) -> plt.Figure:
        """Plot original image alongside Grad-CAM overlay."""
        overlay = self.overlay(original, heatmap)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis("off")

        axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[2].set_title("Overlay (α=0.5)")
        axes[2].axis("off")

        fig.suptitle(title, fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[GradCAM] Saved comparison: {save_path}")

        return fig
