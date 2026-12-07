"""
I-8: Information-Theoretic Road Capacity Saturation Monitor
============================================================
Target venues: IEEE T-ITS, IEEE Communications  |  Difficulty: 8/10

Core idea
---------
Model a road segment as a noisy communication channel with Shannon capacity:

    C_i = B_i · log₂(1 + SNR_i)   [vehicles/minute]

where B_i = road bandwidth (lanes × speed limit / vehicle spacing)
      SNR_i = signal-to-noise ratio proxy from detection confidence

Information-theoretic traffic features:
  1. Shannon entropy of vehicle count histogram:
     H_i(t) = -Σ_k p_k · log₂(p_k)
  2. Saturation Index (normalised entropy):
     SI_i(t) = H_i(t) / log₂(N_bins)         ∈ [0, 1]
  3. Mutual Information between adjacent zone pairs (spillback):
     MI(i,j;t) = Σ_{x,y} p(x,y) log₂[p(x,y)/(p_i(x)·p_j(y))]
  4. Information Bottleneck loss (for model training):
     L_IB = -MI(Z_t; Y_{t+k}) + β · MI(Z_t; X_t)
     → compress input while preserving future prediction info

These features integrate DIRECTLY into the BTTP pipeline as additional
inputs to the feature engineering stage.

Implementation: numpy only.
"""

import numpy as np
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ─── Shannon entropy ────────────────────────────────────────────────────────

def shannon_entropy(counts: np.ndarray, base: float = 2.0, eps: float = 1e-10) -> float:
    """
    Shannon entropy H = -Σ p_k log_b(p_k).

    counts : array of non-negative counts (will be normalised to probs)
    base   : logarithm base (2 = bits)
    """
    counts = np.asarray(counts, dtype=float)
    total  = counts.sum()
    if total < eps:
        return 0.0
    p = counts / total
    p = p[p > eps]    # remove zeros
    return float(-np.sum(p * np.log(p) / np.log(base + eps)))


def saturation_index(counts: np.ndarray, n_bins: int = None) -> float:
    """
    Saturation Index SI = H / log₂(N_bins) ∈ [0, 1].
    SI ≈ 1 → uniform (high entropy → saturated road)
    SI ≈ 0 → concentrated (low entropy → free flow or empty)
    """
    if n_bins is None:
        n_bins = len(counts)
    H    = shannon_entropy(counts, base=2.0)
    H_max = np.log2(max(n_bins, 2))
    return float(H / H_max)


# ─── Mutual information ─────────────────────────────────────────────────────

def mutual_information_hist(x: np.ndarray, y: np.ndarray,
                              n_bins: int = 10) -> float:
    """
    Estimate mutual information I(X;Y) via histogram method.
    x, y : 1-D arrays of same length
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Joint histogram
    xy_hist, _, _ = np.histogram2d(x, y, bins=n_bins)
    joint_p = xy_hist / (xy_hist.sum() + 1e-10)

    # Marginals
    px = joint_p.sum(axis=1)
    py = joint_p.sum(axis=0)

    # MI = Σ p(x,y) log[p(x,y)/(p(x)p(y))]
    outer = np.outer(px, py)
    mask  = (joint_p > 1e-10) & (outer > 1e-10)
    mi    = np.sum(joint_p[mask] * np.log2(joint_p[mask] / outer[mask]))
    return float(max(mi, 0.0))


# ─── Shannon channel capacity ─────────────────────────────────────────────────

def shannon_capacity(
    density: float,
    lanes: int = 2,
    v_free: float = 60.0,
    v_min: float = 5.0,
    headway_m: float = 7.5,
) -> float:
    """
    Shannon channel capacity of a road segment.

    C = B · log₂(1 + SNR)

    Bandwidth B = lanes / headway_m · current_speed  (veh/s)
    SNR = (current_speed / v_free)² / noise_floor

    Parameters
    ----------
    density    : normalised [0,1] traffic density
    lanes      : number of lanes
    v_free     : free-flow speed (km/h)
    v_min      : minimum speed at jam density (km/h)
    headway_m  : minimum headway (metres)

    Returns channel capacity in vehicles/minute.
    """
    v_current = v_free * (1.0 - density) + v_min * density   # Greenshields
    bandwidth  = lanes * v_current / (headway_m * 0.001)     # veh/s
    snr        = (v_current / (v_free + 1e-6)) ** 2 / 0.1   # signal quality
    capacity   = bandwidth * np.log2(1.0 + max(snr, 0.01))   # bits/s ≈ veh/min

    return float(max(capacity, 0.0))


# ─── Utilisation ratio ───────────────────────────────────────────────────────

def capacity_utilisation(
    observed_flow: float,
    capacity: float,
) -> float:
    """
    Utilisation ratio: u = flow / capacity ∈ [0, ∞)
    u > 1 → oversaturated (breakdown condition)
    """
    return float(observed_flow / (capacity + 1e-6))


# ─── Information Bottleneck loss ─────────────────────────────────────────────

def information_bottleneck_loss(
    Z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    beta: float = 1.0,
    n_bins: int = 8,
) -> dict:
    """
    Information Bottleneck objective:
    L_IB = -MI(Z; Y) + β · MI(Z; X)

    Goal: Z should preserve information about future Y while
          compressing input X (minimal sufficient statistic).

    Parameters
    ----------
    Z : (N,) compressed representation (e.g. latent density estimate)
    X : (N,) input variable (current density)
    Y : (N,) target variable (future density)
    β : trade-off between compression and prediction

    Returns dict with MI values and IB loss.
    """
    mi_zy = mutual_information_hist(Z, Y, n_bins)
    mi_zx = mutual_information_hist(Z, X, n_bins)
    ib_loss = -mi_zy + beta * mi_zx

    return {
        "MI(Z;Y)":    mi_zy,
        "MI(Z;X)":    mi_zx,
        "IB_loss":    ib_loss,
        "compression": 1.0 - mi_zx / (mutual_information_hist(X, X, n_bins) + 1e-6),
    }


# ─── Main feature extractor ──────────────────────────────────────────────────

class InfoTheoreticMonitor:
    """
    Information-theoretic road capacity saturation monitor.

    Extracts per-timestep features:
        [saturation_index, MI_with_neighbors..., capacity_utilisation,
         H_entropy, channel_capacity, flow_snr]

    These features augment the BTTP feature vector directly.

    Parameters
    ----------
    n_zones     : number of road zones / segments
    n_bins      : histogram bins for entropy estimation
    lanes       : lanes per zone
    history_len : sliding window for entropy computation
    """

    def __init__(
        self,
        n_zones: int = 5,
        n_bins:  int = 10,
        lanes:   int = 2,
        history_len: int = 20,
    ):
        self.n_zones     = n_zones
        self.n_bins      = n_bins
        self.lanes       = lanes
        self.history_len = history_len
        self._history    = {z: [] for z in range(n_zones)}

        # n_features per zone: SI + MI(to each neighbor) + C_util + H + C + IB
        # Simplified: [SI, H, C_util, C, MI_left, MI_right] = 6 per zone
        self.features_per_zone = 6
        self.n_features        = n_zones * self.features_per_zone

    def update(self, zone_densities: np.ndarray, zone_flows: np.ndarray = None) -> np.ndarray:
        """
        zone_densities : (n_zones,) normalised density in [0,1]
        zone_flows     : (n_zones,) observed flow (optional; uses density proxy if None)

        Returns (n_features,) feature vector.
        """
        d = np.asarray(zone_densities, dtype=float).flatten()[:self.n_zones]
        if len(d) < self.n_zones:
            d = np.pad(d, (0, self.n_zones - len(d)))

        if zone_flows is None:
            # Greenshields flow proxy: q = ρ · v_free · (1 - ρ)
            zone_flows = d * (1.0 - d) * 60.0   # veh/min

        # Update history
        for z in range(self.n_zones):
            self._history[z].append(float(d[z]))
            if len(self._history[z]) > self.history_len:
                self._history[z].pop(0)

        features = []
        for z in range(self.n_zones):
            hist = np.array(self._history[z])

            # 1. Entropy of density history
            counts, _ = np.histogram(hist, bins=self.n_bins, range=(0, 1))
            H_zone    = shannon_entropy(counts, base=2.0)

            # 2. Saturation Index
            SI = saturation_index(counts, n_bins=self.n_bins)

            # 3. Shannon channel capacity
            C = shannon_capacity(float(d[z]), lanes=self.lanes)

            # 4. Capacity utilisation
            C_util = capacity_utilisation(float(zone_flows[z]), C)

            # 5. MI with left neighbour
            if z > 0:
                hist_left = np.array(self._history[z - 1])
                min_len   = min(len(hist), len(hist_left))
                MI_left   = mutual_information_hist(hist[-min_len:],
                                                    hist_left[-min_len:],
                                                    self.n_bins) if min_len >= 3 else 0.0
            else:
                MI_left = 0.0

            # 6. MI with right neighbour
            if z < self.n_zones - 1:
                hist_right = np.array(self._history[z + 1])
                min_len    = min(len(hist), len(hist_right))
                MI_right   = mutual_information_hist(hist[-min_len:],
                                                     hist_right[-min_len:],
                                                     self.n_bins) if min_len >= 3 else 0.0
            else:
                MI_right = 0.0

            features.extend([SI, H_zone, C_util, C, MI_left, MI_right])

        return np.array(features, dtype=np.float32)

    def spillback_graph(self, zone_histories: dict) -> np.ndarray:
        """
        Build spillback influence graph: M[i,j] = MI(zone_i, zone_j).
        Returns (n_zones, n_zones) MI matrix.
        """
        M = np.zeros((self.n_zones, self.n_zones))
        for i in range(self.n_zones):
            for j in range(self.n_zones):
                if i == j:
                    continue
                hi = np.array(zone_histories.get(i, [0.0]))
                hj = np.array(zone_histories.get(j, [0.0]))
                min_len = min(len(hi), len(hj))
                if min_len >= 3:
                    M[i, j] = mutual_information_hist(hi[-min_len:], hj[-min_len:])
        return M

    def get_ib_stats(self, density_seq: np.ndarray, window: int = 10) -> dict:
        """
        Compute IB loss over a density sequence.
        Z = current density, X = lagged density, Y = future density.
        """
        if len(density_seq) < window + 2:
            return {"IB_loss": 0.0}
        X = density_seq[:-window - 1]
        Z = density_seq[1:-window]
        Y = density_seq[window + 1:]
        min_len = min(len(X), len(Z), len(Y))
        return information_bottleneck_loss(Z[:min_len], X[:min_len], Y[:min_len])

    def summary(self):
        return {
            "model":       "InfoTheoreticMonitor",
            "idea":        "I-8",
            "n_zones":     self.n_zones,
            "n_features":  self.n_features,
            "features":    "[SI, H, C_util, C_shannon, MI_left, MI_right] per zone",
            "method":      "Shannon entropy + MI + channel capacity + IB loss",
        }


# ─── Standalone demo ─────────────────────────────────────────────────────────

def run_demo():
    rng = np.random.default_rng(42)

    print("  [I-8] Information-Theoretic Saturation Monitor")

    T, n_zones = 100, 5
    t_arr = np.linspace(0, 24, T)

    # Zone 0 is upstream; zones 1-4 downstream
    z_densities = np.zeros((T, n_zones))
    z_densities[:, 0] = np.clip(0.7 * np.exp(-((t_arr - 8) ** 2) / 2) + 0.1
                                  + rng.normal(0, 0.03, T), 0, 1)
    for z in range(1, n_zones):
        z_densities[:, z] = np.clip(
            0.7 * z_densities[:, z-1] + rng.normal(0, 0.04, T), 0, 1
        )

    monitor = InfoTheoreticMonitor(n_zones=n_zones)

    all_features = []
    for t in range(T):
        feats = monitor.update(z_densities[t])
        all_features.append(feats)

    all_feats = np.array(all_features)
    print(f"  Feature shape: {all_feats.shape}  ({n_zones} zones × {monitor.features_per_zone} feats)")

    # IB analysis on zone 0
    ib = monitor.get_ib_stats(z_densities[:, 0], window=5)
    print(f"  IB analysis zone 0: MI(Z;Y)={ib.get('MI(Z;Y)',0):.4f}  "
          f"MI(Z;X)={ib.get('MI(Z;X)',0):.4f}  IB_loss={ib.get('IB_loss',0):.4f}")

    # Capacity at peak hour
    peak_idx = int(np.argmax(z_densities[:, 0]))
    C_peak   = shannon_capacity(z_densities[peak_idx, 0], lanes=2)
    SI_peak  = all_feats[peak_idx, 0]   # first feature of zone 0 = SI
    print(f"  Peak density={z_densities[peak_idx,0]:.3f}  C={C_peak:.1f} veh/min  SI={SI_peak:.3f}")

    print(f"  Summary: {monitor.summary()}")
    return monitor, all_feats


if __name__ == "__main__":
    run_demo()
