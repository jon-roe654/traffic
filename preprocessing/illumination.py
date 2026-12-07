"""
Illumination Correction and Dehazing Module

Implements:
  - CLAHE (Contrast Limited Adaptive Histogram Equalization) for exposure correction
  - Dark Channel Prior dehazing for fog/haze removal
  - Bilateral filter for edge-preserving noise reduction
  - Gamma correction for night-time images
"""

import cv2
import numpy as np
from typing import Tuple


class IlluminationCorrector:
    """
    Applies CLAHE-based illumination correction optimized for aerial UAV images.
    Operates in LAB color space to avoid color distortion.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid = tile_grid
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE to the L-channel of LAB color space.

        Args:
            image: BGR image (H, W, 3) uint8

        Returns:
            Illumination-corrected BGR image
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_equalized = self.clahe.apply(l_channel)
        lab_eq = cv2.merge([l_equalized, a_channel, b_channel])
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    def gamma_correction(self, image: np.ndarray, gamma: float = 1.5) -> np.ndarray:
        """
        Applies gamma correction to brighten dark (night-time) images.
        gamma > 1 brightens; gamma < 1 darkens.
        """
        inv_gamma = 1.0 / gamma
        lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8
        )
        return cv2.LUT(image, lut)


class DarkChannelDehazer:
    """
    Dark Channel Prior dehazing (He et al., 2009).
    Removes fog/haze from aerial images using the dark channel prior assumption.
    """

    def __init__(self, patch_size: int = 15, omega: float = 0.95, t_min: float = 0.1):
        """
        Args:
            patch_size: Local patch size for dark channel computation
            omega:      Haze removal strength (0.0–1.0); 0.95 = aggressive
            t_min:      Minimum transmission map value to prevent division by zero
        """
        self.patch_size = patch_size
        self.omega = omega
        self.t_min = t_min

    def _dark_channel(self, image: np.ndarray) -> np.ndarray:
        """Compute the dark channel of an image."""
        # Min across color channels
        min_channel = np.min(image, axis=2)
        # Min pooling with patch_size kernel
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.patch_size, self.patch_size)
        )
        dark_channel = cv2.erode(min_channel, kernel)
        return dark_channel

    def _atmospheric_light(self, image: np.ndarray, dark_channel: np.ndarray) -> np.ndarray:
        """Estimate atmospheric light from brightest pixels in dark channel."""
        h, w = dark_channel.shape
        num_pixels = h * w
        num_brightest = max(int(num_pixels * 0.001), 1)

        flat_dark = dark_channel.flatten()
        flat_image = image.reshape(-1, 3)
        indices = np.argsort(flat_dark)[-num_brightest:]
        return np.max(flat_image[indices], axis=0).astype(np.float64)

    def _transmission_map(self, image: np.ndarray, atm_light: np.ndarray) -> np.ndarray:
        """Estimate the transmission map t(x)."""
        normalized = image.astype(np.float64) / (atm_light + 1e-6)
        dark = self._dark_channel(normalized)
        transmission = 1.0 - self.omega * dark
        return transmission

    def _refine_transmission(self, image: np.ndarray, transmission: np.ndarray) -> np.ndarray:
        """Refine transmission map using guided filter (guided by gray image)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        transmission_f = transmission.astype(np.float32)
        # Use ximgproc guided filter if available, else box filter approximation
        try:
            guided = cv2.ximgproc.guidedFilter(gray, transmission_f, radius=40, eps=1e-3)
            return guided.astype(np.float64)
        except AttributeError:
            # Fallback: bilateral filter approximation
            refined = cv2.bilateralFilter(transmission_f, 9, 75, 75)
            return refined.astype(np.float64)

    def compute_fog_score(self, image: np.ndarray) -> float:
        """
        Compute a haze/fog visibility score in [0, 1].
        Score > 0.6 indicates significant haze requiring dehazing.
        """
        img_float = image.astype(np.float64) / 255.0
        dark = self._dark_channel(img_float)
        # Higher mean dark channel = more haze
        return float(np.mean(dark))

    def dehaze(self, image: np.ndarray) -> np.ndarray:
        """
        Remove haze from image using Dark Channel Prior.

        Args:
            image: BGR image (H, W, 3) uint8

        Returns:
            Dehazed BGR image
        """
        img_float = image.astype(np.float64) / 255.0

        dark = self._dark_channel(img_float)
        atm_light = self._atmospheric_light(img_float, dark)
        transmission = self._transmission_map(img_float, atm_light)
        transmission = self._refine_transmission(image, transmission)
        transmission = np.clip(transmission, self.t_min, 1.0)
        transmission_3ch = np.stack([transmission] * 3, axis=2)

        # Recover scene radiance
        dehazed = (img_float - atm_light) / transmission_3ch + atm_light
        dehazed = np.clip(dehazed * 255, 0, 255).astype(np.uint8)
        return dehazed

    def apply_if_needed(self, image: np.ndarray, threshold: float = 0.6) -> np.ndarray:
        """Apply dehazing only if fog score exceeds threshold."""
        score = self.compute_fog_score(image)
        if score > threshold:
            return self.dehaze(image), score
        return image, score


class NoiseReducer:
    """Edge-preserving noise reduction via bilateral filter."""

    def __init__(self, d: int = 9, sigma_color: float = 75, sigma_space: float = 75):
        self.d = d
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space

    def apply(self, image: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(image, self.d, self.sigma_color, self.sigma_space)
