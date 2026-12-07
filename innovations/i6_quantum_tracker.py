"""
I-6: Quantum-Inspired Superposition Vehicle Tracker
====================================================
Target venues: IEEE T-ITS, ICCV  |  Difficulty: 8/10

Core idea
---------
Represent each uncertain vehicle detection as a *quantum superposition*
over K hypotheses (positions/velocities), using a density matrix ρ_i(t):

    ρ_i(t) = Σ_k p_k(t) |ψ_k⟩⟨ψ_k|

where |ψ_k⟩ is the k-th Gaussian hypothesis (state vector).

Measurement update (Born rule):
    p_k^{new} ∝ p_k · P(z | ψ_k)   (likelihood-weighted collapse)

Collapse condition: max(p_k) > 0.92  OR  entropy < 0.3 bits
    → collapse to the most likely hypothesis (single Kalman track)

Fractional cell density:
    ρ_cell_i = Σ_k p_k * 1[hypothesis_k in cell_i]

This naturally handles:
  - Partial occlusion (multiple hypotheses stay active)
  - Identity switches (hypotheses for two close vehicles swap weight)
  - Soft density counting (fractional contributions)

Implementation: numpy only.
"""

import numpy as np
import warnings
warnings.filterwarnings("ignore")


# ─── Gaussian hypothesis (quantum basis state) ──────────────────────────────

class GaussianHypothesis:
    """
    A single tracking hypothesis: Gaussian distribution over state [x, y, vx, vy].
    Corresponds to one 'quantum basis state' |ψ_k⟩.
    """

    def __init__(self, x: float, y: float, vx: float = 0., vy: float = 0.,
                 cov_xy: float = 25.0, cov_v: float = 4.0):
        self.state = np.array([x, y, vx, vy])
        self.cov   = np.diag([cov_xy, cov_xy, cov_v, cov_v])

    def predict(self, dt: float = 1.0, Q: np.ndarray = None):
        """Kalman predict for this hypothesis."""
        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1,  0],
                      [0, 0, 0,  1]], dtype=float)
        if Q is None:
            Q = np.eye(4) * 1.0
        self.state = F @ self.state
        self.cov   = F @ self.cov @ F.T + Q

    def likelihood(self, z: np.ndarray, R: np.ndarray = None) -> float:
        """
        Gaussian likelihood P(z | ψ_k) for observation z = [x, y].
        """
        if R is None:
            R = np.eye(2) * 25.0
        H = np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0]])
        S     = H @ self.cov @ H.T + R
        innov = z - H @ self.state
        exp_term  = float(-0.5 * innov @ np.linalg.inv(S) @ innov)
        norm_term = float(np.sqrt((2 * np.pi) ** 2 * (np.linalg.det(S) + 1e-10)))
        return float(np.exp(exp_term) / (norm_term + 1e-12))

    def update(self, z: np.ndarray, R: np.ndarray = None):
        """Kalman update for this hypothesis."""
        if R is None:
            R = np.eye(2) * 25.0
        H = np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0]])
        S = H @ self.cov @ H.T + R
        K = self.cov @ H.T @ np.linalg.inv(S)
        innov      = z - H @ self.state
        self.state = self.state + K @ innov
        self.cov   = (np.eye(4) - K @ H) @ self.cov

    @property
    def position(self):
        return self.state[:2]

    @property
    def velocity(self):
        return self.state[2:]


# ─── Quantum density matrix track ────────────────────────────────────────────

class QuantumTrack:
    """
    A single vehicle track represented as a quantum density matrix.

    ρ = Σ_k p_k |ψ_k⟩⟨ψ_k|

    State: K hypotheses + probability amplitudes p_k.
    """

    COLLAPSE_PROB_THRESH = 0.92    # collapse if max(p_k) > this
    COLLAPSE_ENT_THRESH  = 0.30    # or if Shannon entropy < this (bits)

    def __init__(self, x: float, y: float, track_id: int, K: int = 4):
        self.track_id   = track_id
        self.K          = K
        self.age        = 0
        self.is_active  = True
        self.collapsed  = False

        # Initialise K hypotheses around initial detection
        rng = np.random.default_rng(track_id + 42)
        self.hypotheses = []
        for k in range(K):
            dx = rng.normal(0, 5.0)
            dy = rng.normal(0, 5.0)
            self.hypotheses.append(
                GaussianHypothesis(x + dx, y + dy,
                                   vx=rng.normal(0, 1.0),
                                   vy=rng.normal(0, 1.0))
            )
        # Uniform initial weights
        self.weights = np.ones(K) / K

    def predict(self, dt: float = 1.0):
        """Predict step: propagate all hypotheses."""
        Q = np.eye(4) * 2.0
        for hyp in self.hypotheses:
            hyp.predict(dt, Q)

    def update(self, z: np.ndarray = None, R: np.ndarray = None):
        """
        Born rule measurement update.
        If z is None (missed detection): weight decay.
        """
        if z is None:
            # Missed detection: uniform decay toward prior
            self.weights = 0.8 * self.weights + 0.2 / self.K
            self.age += 1
            return

        # Born rule: p_k^new ∝ p_k * P(z | ψ_k)
        likelihoods = np.array([hyp.likelihood(z, R) for hyp in self.hypotheses])
        new_weights  = self.weights * likelihoods
        total        = new_weights.sum()

        if total < 1e-10:
            # Measurement too far: don't update weights
            pass
        else:
            self.weights = new_weights / total
            # Kalman update only the best hypothesis (partial collapse)
            best_k = int(np.argmax(self.weights))
            self.hypotheses[best_k].update(z, R)

        self.age = 0

    def entropy(self) -> float:
        """Shannon entropy of weight distribution (bits)."""
        p = np.clip(self.weights, 1e-12, 1.0)
        p = p / p.sum()
        return float(-np.sum(p * np.log2(p)))

    def should_collapse(self) -> bool:
        return (self.weights.max() >= self.COLLAPSE_PROB_THRESH or
                self.entropy() < self.COLLAPSE_ENT_THRESH)

    def mean_position(self) -> np.ndarray:
        """Expected position: Σ_k p_k * pos_k"""
        return sum(w * h.position for w, h in zip(self.weights, self.hypotheses))

    def fractional_density(self, grid_bounds: tuple, cell_idx: int,
                            n_cells_x: int = 4, n_cells_y: int = 4) -> float:
        """
        Fractional contribution of this track to a grid cell.
        grid_bounds = (x_min, y_min, x_max, y_max)
        """
        x_min, y_min, x_max, y_max = grid_bounds
        cell_w = (x_max - x_min) / n_cells_x
        cell_h = (y_max - y_min) / n_cells_y
        ci = cell_idx % n_cells_x
        cj = cell_idx // n_cells_x

        frac = 0.0
        for w, hyp in zip(self.weights, self.hypotheses):
            px, py = hyp.position
            in_cell = (x_min + ci * cell_w <= px < x_min + (ci+1) * cell_w and
                       y_min + cj * cell_h <= py < y_min + (cj+1) * cell_h)
            if in_cell:
                frac += w
        return frac

    def dominant_hypothesis(self) -> GaussianHypothesis:
        return self.hypotheses[int(np.argmax(self.weights))]


# ─── Quantum Multi-Object Tracker ────────────────────────────────────────────

class QuantumVehicleTracker:
    """
    Quantum-inspired multi-object vehicle tracker.

    Each track is a density matrix ρ_i = Σ_k p_k |ψ_k⟩⟨ψ_k|.
    New detections spawn fresh tracks; stale tracks are pruned.

    Parameters
    ----------
    K            : number of quantum hypotheses per track
    gate_sigma   : Mahalanobis gate distance for association (pixels)
    max_age      : frames before track deletion
    n_cells_x/y  : grid for fractional density computation
    """

    def __init__(self, K: int = 4, gate_sigma: float = 50.0,
                 max_age: int = 5, n_cells_x: int = 4, n_cells_y: int = 4,
                 frame_W: int = 640, frame_H: int = 480):
        self.K          = K
        self.gate_sigma = gate_sigma
        self.max_age    = max_age
        self.n_cells_x  = n_cells_x
        self.n_cells_y  = n_cells_y
        self.W          = frame_W
        self.H          = frame_H
        self.tracks     = {}
        self._next_id   = 0

        self._collapsed_tracks = []    # IDs that have collapsed
        self._density_history  = []

    def _spawn_track(self, x: float, y: float) -> int:
        tid = self._next_id
        self._next_id += 1
        self.tracks[tid] = QuantumTrack(x, y, tid, K=self.K)
        return tid

    def _prune_stale(self):
        stale = [tid for tid, t in self.tracks.items() if t.age > self.max_age]
        for tid in stale:
            del self.tracks[tid]

    def update(self, detections: list) -> dict:
        """
        detections : list of (x, y) observed vehicle positions

        Returns
        -------
        dict with:
            active_tracks      : number of tracks
            collapsed          : IDs of newly collapsed tracks
            mean_entropy       : average quantum entropy
            fractional_density : (n_cells_x * n_cells_y,) fractional density map
            n_vehicles         : soft vehicle count (sum of fractional densities)
        """
        # Predict
        for t in self.tracks.values():
            t.predict()

        # Data association: greedy nearest-mean
        used_tracks = set()
        used_dets   = set()

        for det_idx, (dx, dy) in enumerate(detections):
            best_tid, best_dist = -1, np.inf
            for tid, t in self.tracks.items():
                if tid in used_tracks:
                    continue
                pos  = t.mean_position()
                dist = float(np.linalg.norm(np.array([dx, dy]) - pos))
                if dist < best_dist:
                    best_dist = dist
                    best_tid  = tid

            if best_tid >= 0 and best_dist < self.gate_sigma:
                self.tracks[best_tid].update(np.array([dx, dy]))
                used_tracks.add(best_tid)
                used_dets.add(det_idx)
            else:
                tid = self._spawn_track(dx, dy)
                used_tracks.add(tid)

        # Missed detections
        for tid, t in self.tracks.items():
            if tid not in used_tracks:
                t.update(z=None)

        # Check collapse
        newly_collapsed = []
        for tid, t in self.tracks.items():
            if not t.collapsed and t.should_collapse():
                t.collapsed = True
                newly_collapsed.append(tid)
                self._collapsed_tracks.append(tid)

        # Prune stale
        self._prune_stale()

        # Fractional density map
        n_cells = self.n_cells_x * self.n_cells_y
        frac_density = np.zeros(n_cells)
        bounds = (0.0, 0.0, float(self.W), float(self.H))
        for t in self.tracks.values():
            for c in range(n_cells):
                frac_density[c] += t.fractional_density(
                    bounds, c, self.n_cells_x, self.n_cells_y
                )

        entropies = [t.entropy() for t in self.tracks.values()]
        mean_ent  = float(np.mean(entropies)) if entropies else 0.0
        n_veh_soft = float(frac_density.sum())

        self._density_history.append(n_veh_soft)

        return {
            "active_tracks":      len(self.tracks),
            "collapsed":          newly_collapsed,
            "mean_entropy":       mean_ent,
            "fractional_density": frac_density,
            "n_vehicles":         n_veh_soft,
            "n_collapsed_total":  len(self._collapsed_tracks),
        }

    def normalised_density(self, max_vehicles: float = 30.0) -> float:
        """Return normalised [0,1] density from most recent update."""
        if not self._density_history:
            return 0.0
        return float(np.clip(self._density_history[-1] / max_vehicles, 0, 1))

    def density_matrix_trace(self) -> float:
        """
        Total trace of all density matrices: Σ_i tr(ρ_i).
        Should equal number of active tracks.
        """
        return float(sum(np.sum(t.weights) for t in self.tracks.values()))

    def summary(self):
        return {
            "model":      "QuantumVehicleTracker",
            "idea":       "I-6",
            "K_hypotheses": self.K,
            "collapse_thresh": f"p>{QuantumTrack.COLLAPSE_PROB_THRESH} OR H<{QuantumTrack.COLLAPSE_ENT_THRESH}bits",
            "method":     "Density matrix + Born rule + fractional density",
        }


# ─── Standalone demo ─────────────────────────────────────────────────────────

def run_demo():
    rng = np.random.default_rng(42)

    print("  [I-6] Quantum-Inspired Vehicle Tracker")

    T   = 40
    W, H = 640, 480
    tracker = QuantumVehicleTracker(K=4, gate_sigma=60.0, frame_W=W, frame_H=H)

    t_arr   = np.linspace(0, 8, T)
    density = np.clip(0.5 * np.exp(-((t_arr - 4)**2)/2) + 0.2, 0, 1)

    soft_densities = []

    for frame_t in range(T):
        n_veh = max(1, int(density[frame_t] * 12))
        # Random detections (some may be noisy)
        dets = [(float(rng.uniform(20, W-20)), float(rng.uniform(20, H-20)))
                for _ in range(n_veh)]
        if rng.random() < 0.2:    # 20% chance of missed detection
            dets = dets[:-1]

        result = tracker.update(dets)
        soft_densities.append(tracker.normalised_density(max_vehicles=12))

    soft_arr = np.array(soft_densities)
    mae = np.mean(np.abs(soft_arr - density))
    print(f"  MAE={mae:.4f}  (soft density vs ground truth)")
    print(f"  Active tracks={result['active_tracks']}"
          f"  Mean entropy={result['mean_entropy']:.3f} bits")
    print(f"  Collapsed tracks={result['n_collapsed_total']}")
    print(f"  Summary: {tracker.summary()}")
    return tracker, soft_densities


if __name__ == "__main__":
    run_demo()
