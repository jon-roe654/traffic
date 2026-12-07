"""
Data Augmentation Module for Aerial Vehicle Detection

Implements augmentation strategies from the ATIS-XAI paper:
  - Mosaic 4-image tiling
  - MixUp
  - Horizontal/vertical flipping
  - HSV color jitter
  - Scale jitter
  - Cutout
"""

import cv2
import numpy as np
import random
from typing import List, Tuple, Optional


def mosaic4(
    images: List[np.ndarray],
    labels: List[np.ndarray],
    target_size: int = 640,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a 4-image Mosaic augmentation (standard YOLO mosaic).

    Args:
        images: List of 4 BGR images
        labels: List of 4 YOLO-format label arrays [class, cx, cy, w, h] (normalized)
        target_size: Output image size

    Returns:
        (mosaic_image, mosaic_labels)
    """
    s = target_size
    yc = random.randint(s // 4, 3 * s // 4)  # mosaic center
    xc = random.randint(s // 4, 3 * s // 4)

    mosaic_img = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
    all_labels = []

    for i, (img, label) in enumerate(zip(images, labels)):
        h, w = img.shape[:2]
        # Position: tl, tr, bl, br
        if i == 0:    x1, y1, x2, y2 = max(xc - w, 0), max(yc - h, 0), xc, yc
        elif i == 1:  x1, y1, x2, y2 = xc, max(yc - h, 0), min(xc + w, s * 2), yc
        elif i == 2:  x1, y1, x2, y2 = max(xc - w, 0), yc, xc, min(yc + h, s * 2)
        else:         x1, y1, x2, y2 = xc, yc, min(xc + w, s * 2), min(yc + h, s * 2)

        mosaic_img[y1:y2, x1:x2] = img[:y2 - y1, :x2 - x1]

        if len(label) > 0:
            lbl = label.copy()
            # Convert normalized coords to absolute, offset by mosaic position
            lbl[:, 1] = lbl[:, 1] * w + (x1 - (xc - w if i in [0, 2] else xc))
            lbl[:, 2] = lbl[:, 2] * h + (y1 - (yc - h if i in [0, 1] else yc))
            lbl[:, 3] = lbl[:, 3] * w
            lbl[:, 4] = lbl[:, 4] * h
            all_labels.append(lbl)

    # Crop mosaic to target_size and normalize back
    mosaic_img = mosaic_img[:s, :s]
    if all_labels:
        combined = np.concatenate(all_labels, axis=0)
        combined[:, 1:] /= s  # re-normalize
        # Clip to [0, 1]
        combined[:, 1:] = np.clip(combined[:, 1:], 0, 1)
        # Remove zero-area boxes
        valid = (combined[:, 3] > 0.001) & (combined[:, 4] > 0.001)
        combined = combined[valid]
    else:
        combined = np.zeros((0, 5))

    return mosaic_img, combined


def hsv_jitter(
    image: np.ndarray,
    hgain: float = 0.015,
    sgain: float = 0.7,
    vgain: float = 0.4,
) -> np.ndarray:
    """Apply random HSV color jitter."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_rand = random.uniform(-hgain, hgain) * 180
    s_rand = random.uniform(1 - sgain, 1 + sgain)
    v_rand = random.uniform(1 - vgain, 1 + vgain)

    hsv[:, :, 0] = np.clip(hsv[:, :, 0] + h_rand, 0, 180)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_rand, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * v_rand, 0, 255)

    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def random_flip(
    image: np.ndarray,
    labels: np.ndarray,
    h_prob: float = 0.5,
    v_prob: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical random flip with label adjustment."""
    lbl = labels.copy()

    if random.random() < h_prob:
        image = cv2.flip(image, 1)
        if len(lbl):
            lbl[:, 1] = 1.0 - lbl[:, 1]  # cx flips

    if random.random() < v_prob:
        image = cv2.flip(image, 0)
        if len(lbl):
            lbl[:, 2] = 1.0 - lbl[:, 2]  # cy flips

    return image, lbl


def scale_jitter(
    image: np.ndarray,
    labels: np.ndarray,
    scale_range: Tuple[float, float] = (0.4, 1.6),
    target_size: int = 640,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random scale jitter with letterbox padding."""
    scale = random.uniform(*scale_range)
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(image, (new_w, new_h))

    # Letterbox to target size
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    y1 = max(y_offset, 0)
    x1 = max(x_offset, 0)
    y2 = min(y_offset + new_h, target_size)
    x2 = min(x_offset + new_w, target_size)
    src_y = y1 - y_offset
    src_x = x1 - x_offset
    canvas[y1:y2, x1:x2] = resized[src_y:src_y + (y2 - y1), src_x:src_x + (x2 - x1)]

    if len(labels):
        lbl = labels.copy()
        lbl[:, 1] = (lbl[:, 1] * new_w + x_offset) / target_size
        lbl[:, 2] = (lbl[:, 2] * new_h + y_offset) / target_size
        lbl[:, 3] = lbl[:, 3] * new_w / target_size
        lbl[:, 4] = lbl[:, 4] * new_h / target_size
        lbl[:, 1:] = np.clip(lbl[:, 1:], 0, 1)
        valid = (lbl[:, 3] > 0.001) & (lbl[:, 4] > 0.001)
        lbl = lbl[valid]
        return canvas, lbl

    return canvas, labels


def cutout(image: np.ndarray, n_cuts: int = 5, cut_frac: float = 0.1) -> np.ndarray:
    """Random cutout augmentation — masks rectangular regions with gray."""
    h, w = image.shape[:2]
    result = image.copy()
    cut_h = int(h * cut_frac)
    cut_w = int(w * cut_frac)
    for _ in range(n_cuts):
        cy = random.randint(0, h)
        cx = random.randint(0, w)
        y1, y2 = max(0, cy - cut_h // 2), min(h, cy + cut_h // 2)
        x1, x2 = max(0, cx - cut_w // 2), min(w, cx + cut_w // 2)
        result[y1:y2, x1:x2] = 114  # gray fill
    return result
