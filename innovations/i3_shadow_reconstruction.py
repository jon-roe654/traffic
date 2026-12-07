"""
I-3: Aerial Shadow-Based Occluded Vehicle Reconstruction
=========================================================
Target venues: CVPR, IEEE T-ITS  |  Difficulty: 8/10

Core idea
---------
Vehicles occluded by bridges, trees, or other vehicles cast shadows
that are VISIBLE from aerial UAV imagery.  Use shadow geometry to
reconstruct the hidden vehicle's position, size, and type.

Shadow projection geometry:
    x_shadow_tip = x_vehicle + H_vehicle * cos(β) / tan(α)
    y_shadow_tip = y_vehicle + H_vehicle * sin(β) / tan(α)

where:
    α = solar elevation angle
    β = solar azimuth angle
    H_vehicle = estimated vehicle height (from shadow length)

Pipeline:
  1. Shadow segmentation — detect dark elongated regions
  2. Shadow tip localisation — morphological skeleton + tip detector
  3. Inverse projection — recover vehicle centre from shadow tip
  4. Type estimation — vehicle height H → GMM classifier (car/van/truck)
  5. Kalman tracker — maintain track on reconstructed vehicles
  6. Density augmentation — add reconstructed count to visible count

Implementation: numpy / scipy / OpenCV only
"""

import numpy as np
import cv2
from scipy.ndimage import label as scipy_label
from scipy.ndimage import binary_dilation
import warnings
warnings.filterwarnings("ignore")


# ─── Solar geometry ──────────────────────────────────────────────────────────

def solar_angles(hour: float = 12.0, latitude_deg: float = 28.6):
    """
    Approximate solar elevation α and azimuth β for a given local hour
    and latitude (default: New Delhi, India).

    Returns (alpha_rad, beta_rad)
    """
    lat = np.radians(latitude_deg)
    # Hour angle
    hour_angle = np.radians((hour - 12.0) * 15.0)
    # Approximate declination for equinox
    declination = np.radians(0.0)

    sin_alpha = (np.sin(lat) * np.sin(declination)
                 + np.cos(lat) * np.cos(declination) * np.cos(hour_angle))
    alpha = np.arcsin(np.clip(sin_alpha, -1, 1))

    # Azimuth (North = 0, clockwise)
    cos_az = (np.sin(declination) - np.sin(alpha) * np.sin(lat)) / (
        np.cos(alpha) * np.cos(lat) + 1e-8
    )
    beta = np.arccos(np.clip(cos_az, -1, 1))
    if hour > 12.0:
        beta = 2 * np.pi - beta

    return float(alpha), float(beta)


# ─── Shadow segmentation ────────────────────────────────────────────────────

class ShadowSegmenter:
    """
    Detect shadow regions in a BGR aerial image.

    Uses HSV/HLS colour analysis:
      - Low lightness (V < threshold)
      - Slight hue shift compared to road surface
      - Connected component filtering (elongated + min area)
    """

    def __init__(self, v_thresh: int = 70, min_area: int = 60, max_area: int = 2000):
        self.v_thresh = v_thresh
        self.min_area = min_area
        self.max_area = max_area

    def segment(self, image_bgr: np.ndarray) -> np.ndarray:
        """
        Returns binary mask (H, W) — True where shadow is detected.
        """
        hls = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HLS)
        lightness = hls[:, :, 1]
        shadow_mask = lightness < self.v_thresh

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        shadow_mask_u8 = shadow_mask.astype(np.uint8) * 255
        shadow_mask_u8 = cv2.morphologyEx(shadow_mask_u8, cv2.MORPH_CLOSE, kernel)
        shadow_mask_u8 = cv2.morphologyEx(shadow_mask_u8, cv2.MORPH_OPEN, kernel)

        # Filter by area and aspect ratio
        blobs, n_blobs = scipy_label(shadow_mask_u8 > 0)
        filtered = np.zeros_like(shadow_mask_u8)
        for i in range(1, n_blobs + 1):
            comp = blobs == i
            area = comp.sum()
            if self.min_area <= area <= self.max_area:
                # Check elongation (shadow should be elongated)
                ys, xs = np.where(comp)
                if len(xs) < 2:
                    continue
                bbox_w = xs.max() - xs.min() + 1
                bbox_h = ys.max() - ys.min() + 1
                aspect = max(bbox_w, bbox_h) / (min(bbox_w, bbox_h) + 1e-4)
                if aspect >= 1.5:    # elongated enough
                    filtered[comp] = 255

        return filtered > 0


# ─── Shadow tip localiser ────────────────────────────────────────────────────

def find_shadow_tips(shadow_mask: np.ndarray, beta_rad: float) -> list:
    """
    Locate the *tip* of each shadow blob — the point furthest in the
    shadow direction (azimuth β).

    Returns list of (x_tip, y_tip, length_pixels) for each shadow.
    """
    blobs, n_blobs = scipy_label(shadow_mask)
    tips = []
    shadow_dir = np.array([np.cos(beta_rad), np.sin(beta_rad)])

    for i in range(1, n_blobs + 1):
        comp = blobs == i
        ys, xs = np.where(comp)
        if len(xs) == 0:
            continue

        pts = np.stack([xs, ys], axis=1).astype(float)
        projections = pts @ shadow_dir
        tip_idx     = np.argmax(projections)
        base_idx    = np.argmin(projections)

        x_tip, y_tip = int(pts[tip_idx, 0]), int(pts[tip_idx, 1])
        shadow_len   = float(np.linalg.norm(pts[tip_idx] - pts[base_idx]))
        tips.append((x_tip, y_tip, shadow_len))

    return tips


# ─── Vehicle reconstruction ─────────────────────────────────────────────────

def reconstruct_vehicle_position(
    x_shadow_tip: float,
    y_shadow_tip: float,
    shadow_len_px: float,
    alpha_rad: float,
    beta_rad: float,
    px_per_metre: float = 4.0,
) -> dict:
    """
    Given shadow tip position, recover vehicle position and height.

    H_vehicle = shadow_len_px / px_per_metre * tan(α)
    x_vehicle = x_shadow_tip - H_vehicle * cos(β) / tan(α)  (in pixels)
    y_vehicle = y_shadow_tip - H_vehicle * sin(β) / tan(α)
    """
    tan_alpha = np.tan(max(alpha_rad, 0.05))  # avoid division by zero

    shadow_len_m  = shadow_len_px / px_per_metre
    H_vehicle     = shadow_len_m * tan_alpha

    offset_m = H_vehicle / tan_alpha
    x_vehicle = x_shadow_tip - offset_m * px_per_metre * np.cos(beta_rad)
    y_vehicle = y_shadow_tip - offset_m * px_per_metre * np.sin(beta_rad)

    return {
        "x": float(x_vehicle),
        "y": float(y_vehicle),
        "H_metres": float(H_vehicle),
        "shadow_len_m": float(shadow_len_m),
    }


# ─── Vehicle type estimator via GMM ─────────────────────────────────────────

class VehicleTypeEstimator:
    """
    Estimate vehicle type from height H using a 3-component GMM.
    Car ≈ 1.5m, Van ≈ 2.2m, Truck ≈ 3.5m
    """
    TYPES = ["car", "van", "truck"]
    # GMM parameters: (mean, std)
    PARAMS = [(1.5, 0.3), (2.2, 0.4), (3.5, 0.6)]

    def classify(self, H_metres: float) -> str:
        log_probs = []
        for mean, std in self.PARAMS:
            lp = -0.5 * ((H_metres - mean) / std) ** 2 - np.log(std)
            log_probs.append(lp)
        return self.TYPES[int(np.argmax(log_probs))]

    def classify_batch(self, heights: np.ndarray) -> list:
        return [self.classify(h) for h in heights]


# ─── Kalman tracker for reconstructed vehicles ─────────────────────────────

class ShadowKalmanTracker:
    """
    Simple Kalman filter tracker for shadow-reconstructed vehicle positions.
    State: [x, y, vx, vy]
    """

    def __init__(self, dt: float = 1.0, process_noise: float = 5.0,
                 measurement_noise: float = 10.0):
        self.dt = dt
        self.tracks = {}   # track_id → state dict
        self._next_id = 0
        self.Q_scale  = process_noise
        self.R_scale  = measurement_noise

        # Transition matrix
        self.F = np.array([[1, 0, dt, 0],
                           [0, 1, 0, dt],
                           [0, 0, 1,  0],
                           [0, 0, 0,  1]], dtype=float)
        # Observation matrix (observe x, y only)
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=float)

    def _new_track(self, x, y):
        tid = self._next_id
        self._next_id += 1
        self.tracks[tid] = {
            "state": np.array([x, y, 0.0, 0.0]),
            "P":     np.eye(4) * 50.0,
            "age":   0,
        }
        return tid

    def update(self, detections: list) -> list:
        """
        detections: list of (x, y) positions from shadow reconstruction

        Returns list of track_id for each detection (after data association).
        """
        Q = np.eye(4) * self.Q_scale
        R = np.eye(2) * self.R_scale

        # Predict step for existing tracks
        for tid in list(self.tracks.keys()):
            t = self.tracks[tid]
            t["state"] = self.F @ t["state"]
            t["P"]     = self.F @ t["P"] @ self.F.T + Q
            t["age"]  += 1

        # Remove stale tracks (age > 5 without update)
        stale = [tid for tid, t in self.tracks.items() if t["age"] > 5]
        for tid in stale:
            del self.tracks[tid]

        if not detections:
            return []

        # Data association: greedy nearest-neighbour
        assigned_ids = []
        used_tracks  = set()

        for x, y in detections:
            z = np.array([x, y])
            best_tid, best_dist = -1, np.inf

            for tid, t in self.tracks.items():
                if tid in used_tracks:
                    continue
                pred_z = self.H @ t["state"]
                dist   = float(np.linalg.norm(z - pred_z))
                if dist < best_dist:
                    best_dist = dist
                    best_tid  = tid

            # Gate: only associate if within 50 pixels
            if best_tid >= 0 and best_dist < 50.0:
                tid = best_tid
                used_tracks.add(tid)
            else:
                tid = self._new_track(x, y)

            # Kalman update
            t = self.tracks[tid]
            S = self.H @ t["P"] @ self.H.T + R
            K = t["P"] @ self.H.T @ np.linalg.inv(S)
            innov = z - self.H @ t["state"]
            t["state"] = t["state"] + K @ innov
            t["P"]     = (np.eye(4) - K @ self.H) @ t["P"]
            t["age"]   = 0
            assigned_ids.append(tid)

        return assigned_ids


# ─── Main public class ───────────────────────────────────────────────────────

class ShadowVehicleReconstructor:
    """
    Full pipeline: image → shadow detection → vehicle reconstruction
    → Kalman tracking → augmented vehicle count.

    Parameters
    ----------
    hour          : local solar hour (0–24) for geometry calculation
    latitude_deg  : observer latitude
    px_per_metre  : image resolution (pixels per metre)
    """

    def __init__(
        self,
        hour: float = 10.0,
        latitude_deg: float = 28.6,
        px_per_metre: float = 4.0,
    ):
        self.alpha, self.beta = solar_angles(hour, latitude_deg)
        self.px_per_metre     = px_per_metre
        self.segmenter        = ShadowSegmenter()
        self.type_estimator   = VehicleTypeEstimator()
        self.tracker          = ShadowKalmanTracker()
        self._last_results    = {}

    def process_frame(self, image_bgr: np.ndarray, visible_count: int = 0) -> dict:
        """
        Process one aerial frame.

        Returns
        -------
        dict with keys:
            reconstructed    : list of vehicle dicts (x, y, H, type)
            n_reconstructed  : count of shadow-reconstructed vehicles
            n_total          : visible_count + n_reconstructed
            shadow_mask      : binary mask
            track_ids        : Kalman track IDs
        """
        shadow_mask = self.segmenter.segment(image_bgr)
        tips        = find_shadow_tips(shadow_mask, self.beta)

        vehicles = []
        positions = []
        for x_tip, y_tip, shadow_len in tips:
            v = reconstruct_vehicle_position(
                x_tip, y_tip, shadow_len,
                self.alpha, self.beta, self.px_per_metre
            )
            vtype = self.type_estimator.classify(v["H_metres"])
            v["type"] = vtype
            v["x_tip"] = x_tip
            v["y_tip"] = y_tip
            vehicles.append(v)
            positions.append((v["x"], v["y"]))

        track_ids = self.tracker.update(positions)

        result = {
            "reconstructed":   vehicles,
            "n_reconstructed": len(vehicles),
            "n_total":         visible_count + len(vehicles),
            "shadow_mask":     shadow_mask,
            "track_ids":       track_ids,
            "alpha_deg":       np.degrees(self.alpha),
            "beta_deg":        np.degrees(self.beta),
        }
        self._last_results = result
        return result

    def augmented_density(self, visible_density: float, frame_area_m2: float = 4000.0,
                          max_veh: float = 50.0) -> float:
        """
        Blend visible density with shadow-recovered count.

        augmented = visible_density + n_reconstructed / max_veh
        """
        n_rec = self._last_results.get("n_reconstructed", 0)
        return float(np.clip(visible_density + n_rec / max_veh, 0, 1))

    def summary(self):
        return {
            "model":      "ShadowVehicleReconstructor",
            "idea":       "I-3",
            "alpha_deg":  round(np.degrees(self.alpha), 2),
            "beta_deg":   round(np.degrees(self.beta), 2),
            "method":     "Shadow geometry + GMM type + Kalman tracker",
        }


# ─── Standalone demo ─────────────────────────────────────────────────────────

def run_demo():
    rng = np.random.default_rng(42)

    print("  [I-3] Shadow-Based Vehicle Reconstruction")

    # Synthetic aerial image: dark road with vehicle shadows
    H, W = 480, 640
    img = np.full((H, W, 3), 115, dtype=np.uint8)
    cv2.line(img, (0, H // 2), (W, H // 2), (65, 65, 65), 30)

    # Add noise
    noise = rng.integers(-15, 15, img.shape, dtype=np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Paint synthetic shadows (dark elongated blobs)
    shadow_positions = [(150, 200), (300, 250), (450, 210), (200, 340)]
    for sx, sy in shadow_positions:
        # Shadow = dark ellipse
        cv2.ellipse(img, (sx, sy), (25, 8), 30, 0, 360, (45, 45, 45), -1)

    reconstructor = ShadowVehicleReconstructor(hour=10.0)
    result = reconstructor.process_frame(img, visible_count=5)

    print(f"  Shadow-reconstructed: {result['n_reconstructed']}")
    print(f"  Total (visible+shadow): {result['n_total']}")
    print(f"  Solar elevation: {result['alpha_deg']:.1f}°  azimuth: {result['beta_deg']:.1f}°")
    print(f"  Summary: {reconstructor.summary()}")

    for v in result["reconstructed"]:
        print(f"    → type={v['type']}  H={v['H_metres']:.2f}m  pos=({v['x']:.0f},{v['y']:.0f})")

    return reconstructor, result


if __name__ == "__main__":
    run_demo()
