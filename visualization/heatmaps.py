"""
Traffic Density Heatmap Generator

Creates kernel density estimation (KDE) heatmaps of vehicle
positions, traffic density maps, and congestion overlays.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from typing import Optional, List, Tuple


def kde_heatmap(
    centers: np.ndarray,
    frame_shape: Tuple[int, int],
    sigma: float = 15.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Create a KDE density heatmap from vehicle center coordinates.

    Args:
        centers:     (N, 2) array of (x, y) vehicle centers
        frame_shape: (H, W) output shape
        sigma:       Gaussian kernel bandwidth in pixels
        normalize:   Whether to normalize to [0, 1]

    Returns:
        density_map: (H, W) float array
    """
    H, W = frame_shape
    density = np.zeros((H, W), dtype=np.float32)

    if len(centers) == 0:
        return density

    for x, y in centers:
        xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        density[yi, xi] += 1.0

    density = gaussian_filter(density, sigma=sigma)

    if normalize and density.max() > 0:
        density = density / density.max()

    return density


def overlay_density_heatmap(
    image: np.ndarray,
    density: np.ndarray,
    alpha: float = 0.6,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a density heatmap onto the original aerial image."""
    if density.shape[:2] != image.shape[:2]:
        density = cv2.resize(density, (image.shape[1], image.shape[0]))

    heatmap_uint8 = (np.clip(density, 0, 1) * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    return cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)


def plot_density_time_series(
    timestamps: List[float],
    densities: List[float],
    predictions: Optional[List[float]] = None,
    congestion_labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    title: str = "Traffic Density Over Time",
) -> plt.Figure:
    """
    Plot actual vs predicted traffic density time series.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [3, 1]})

    # Main density plot
    ax = axes[0]
    ax.plot(timestamps, densities, "b-", linewidth=1.5, label="Actual Density", alpha=0.85)
    if predictions is not None:
        ax.plot(timestamps[:len(predictions)], predictions,
                "r--", linewidth=1.5, label="BTTP Prediction", alpha=0.85)

    # Color congestion bands
    congestion_colors = {"Free": "#d4f1d4", "Light": "#fff4b2", "Moderate": "#ffd9a0", "Heavy": "#ffb3b3"}
    if congestion_labels:
        prev_label = congestion_labels[0]
        start_i = 0
        for i, label in enumerate(congestion_labels + [None]):
            if label != prev_label or i == len(congestion_labels):
                color = congestion_colors.get(prev_label, "white")
                ax.axvspan(timestamps[start_i], timestamps[min(i, len(timestamps)-1)],
                           alpha=0.25, color=color, label=prev_label if start_i == 0 else "")
                start_i = i
                prev_label = label

    ax.set_ylabel("Traffic Density (vehicles/100m²)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # Congestion level indicator
    ax2 = axes[1]
    if congestion_labels:
        level_map = {"Free": 0, "Light": 1, "Moderate": 2, "Heavy": 3}
        levels = [level_map.get(l, 0) for l in congestion_labels]
        cmap = plt.cm.RdYlGn_r
        ax2.imshow(
            [levels], aspect="auto", cmap=cmap, vmin=0, vmax=3,
            extent=[timestamps[0], timestamps[-1], 0, 1]
        )
        ax2.set_yticks([])
        ax2.set_ylabel("Congestion", fontsize=9)
        ax2.set_xlabel("Time (frames)", fontsize=10)

    plt.tight_layout()

    if save_path:
        from pathlib import Path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Heatmap] Saved density plot: {save_path}")

    return fig


def create_congestion_dashboard_image(
    image: np.ndarray,
    detections: dict,
    prediction: dict,
    density_history: List[float],
) -> np.ndarray:
    """
    Create a composite dashboard frame showing:
    - Annotated detection image (left)
    - Metrics overlay (right panel)
    """
    H, W = image.shape[:2]

    # Right panel width
    panel_w = 280
    canvas = np.zeros((H, W + panel_w, 3), dtype=np.uint8)
    canvas[:, :W] = image

    # Right panel background
    canvas[:, W:] = (30, 30, 30)  # dark background

    # Metrics
    congestion = prediction.get("congestion_class", "Unknown")
    density = prediction.get("density", 0.0)
    trend = prediction.get("trend_class", "Stable")
    count = detections.get("vehicle_count", 0)

    congestion_colors = {
        "Free": (80, 200, 80),
        "Light": (0, 200, 255),
        "Moderate": (0, 165, 255),
        "Heavy": (0, 0, 255),
    }
    color = congestion_colors.get(congestion, (200, 200, 200))

    metrics = [
        ("ATIS-XAI", "", (255, 255, 255)),
        ("", "", (100, 100, 100)),
        ("Vehicles", f"{count}", (200, 200, 200)),
        ("Density", f"{density:.3f}", (200, 200, 200)),
        ("Congestion", congestion, color),
        ("Trend", trend, (200, 220, 255)),
    ]

    y = 40
    for label, value, clr in metrics:
        if not label and not value:
            y += 5
            continue
        cv2.putText(canvas, label, (W + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
        if value:
            cv2.putText(canvas, value, (W + 10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, clr, 2)
            y += 55
        else:
            y += 25

    # Mini density sparkline (last 50 frames)
    if len(density_history) > 2:
        hist = np.array(density_history[-50:])
        hist_norm = (hist - hist.min()) / ((hist.max() - hist.min()) + 1e-6)
        spark_h = 60
        spark_y_start = H - spark_h - 20
        cv2.putText(canvas, "Density History", (W + 10, spark_y_start - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)
        for i in range(len(hist_norm) - 1):
            x1 = W + 10 + int(i * (panel_w - 20) / max(len(hist_norm), 1))
            x2 = W + 10 + int((i + 1) * (panel_w - 20) / max(len(hist_norm), 1))
            y1 = spark_y_start + spark_h - int(hist_norm[i] * spark_h)
            y2 = spark_y_start + spark_h - int(hist_norm[i + 1] * spark_h)
            cv2.line(canvas, (x1, y1), (x2, y2), (0, 200, 255), 1)

    return canvas
