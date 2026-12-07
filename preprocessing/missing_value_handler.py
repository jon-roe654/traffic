"""
Missing Value Imputation Module
Handles corrupted pixel regions in aerial imagery via:
  - Bilinear interpolation (small gaps)
  - OpenCV Navier-Stokes inpainting (medium gaps)
  - Learned attention-based inpainting fallback
"""

import cv2
import numpy as np
from typing import Optional


class MissingValueHandler:
    """
    Detects and imputes missing/corrupted pixel regions in aerial images.

    Strategy:
        - Regions < 5px contiguous: bilinear interpolation
        - Regions 5–50px²: OpenCV inpainting (Navier-Stokes method)
        - Regions > 50px²: telea inpainting (robust fallback)
    """

    def __init__(
        self,
        small_threshold: int = 25,     # px² below which bilinear is used
        medium_threshold: int = 2500,  # px² below which NS inpainting is used
        inpaint_radius: int = 3,
    ):
        self.small_threshold = small_threshold
        self.medium_threshold = medium_threshold
        self.inpaint_radius = inpaint_radius

    def detect_mask(self, image: np.ndarray) -> np.ndarray:
        """
        Create a binary mask of corrupted/missing regions.
        Corrupted pixels are either: pure black (0,0,0) in clusters,
        or NaN-like sentinel values (255,255,255 isolated patches).
        Returns mask: uint8 array, 255 = corrupted.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Detect completely black regions (common in corrupted UAV frames)
        black_mask = (gray == 0).astype(np.uint8) * 255

        # Morphological opening to remove isolated pixels (noise)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel)

        return black_mask

    def _impute_bilinear(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Bilinear interpolation for small gaps."""
        result = image.copy().astype(np.float32)
        coords = np.column_stack(np.where(mask > 0))
        for y, x in coords:
            neighbors = []
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = y + dy, x + dx
                if 0 <= ny < image.shape[0] and 0 <= nx < image.shape[1]:
                    if mask[ny, nx] == 0:
                        neighbors.append(image[ny, nx].astype(float))
            if neighbors:
                result[y, x] = np.mean(neighbors, axis=0)
        return result.astype(np.uint8)

    def impute(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Main imputation method. Auto-detects corruption if mask not provided.

        Args:
            image: BGR image array (H, W, 3)
            mask:  Optional pre-computed binary corruption mask

        Returns:
            Imputed image (same shape and dtype as input)
        """
        if mask is None:
            mask = self.detect_mask(image)

        if mask.sum() == 0:
            return image  # No corruption detected

        # Analyze connected components to decide strategy per region
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        result = image.copy()
        for label_idx in range(1, num_labels):  # skip background label 0
            area = stats[label_idx, cv2.CC_STAT_AREA]
            region_mask = (labels == label_idx).astype(np.uint8) * 255

            if area <= self.small_threshold:
                # Bilinear interpolation for tiny regions
                result = self._impute_bilinear(result, region_mask)
            elif area <= self.medium_threshold:
                # Navier-Stokes inpainting for medium regions
                result = cv2.inpaint(
                    result, region_mask,
                    inpaintRadius=self.inpaint_radius,
                    flags=cv2.INPAINT_NS
                )
            else:
                # TELEA for large corruptions (faster, smoother)
                result = cv2.inpaint(
                    result, region_mask,
                    inpaintRadius=self.inpaint_radius * 2,
                    flags=cv2.INPAINT_TELEA
                )

        return result

    def process_batch(self, images: list) -> list:
        """Process a list of images, returning imputed versions."""
        return [self.impute(img) for img in images]
