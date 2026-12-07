"""
I-2: Topological Data Analysis (TDA) + Persistent Homology GNN
==============================================================
Target venues: IEEE T-ITS, NeurIPS  |  Difficulty: 9/10

Core idea
---------
Encode the *topological structure* of the vehicle spatial distribution
using Persistent Homology (PH), then feed persistence images as
topological features into a graph attention network.

Pipeline:
  1. Build Vietoris-Rips complex on vehicle 2-D positions
  2. Compute persistence diagram (PD₀ births/deaths for connected components)
  3. Convert PD → persistence image (PI) via weighted Gaussian kernel
  4. PI features → Topo-GAT (graph attention + topological bottleneck)
  5. Wasserstein consistency loss encourages topology-aware predictions

Implementation (numpy/scipy only — no PyTorch):
  - Vietoris-Rips via pairwise distances (no `ripser` required)
  - Persistence diagrams computed from minimum spanning tree (H0)
    and alpha-complex approximation (H1)
  - GAT approximated with learned attention weights via sklearn MLP
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ─── Persistent Homology (H0) via MST ───────────────────────────────────────

def compute_persistence_h0(points: np.ndarray, max_radius: float = 200.0):
    """
    Compute 0-dimensional persistence diagram (connected components).

    Uses the fact that H0 persistence pairs equal the edge weights in the
    minimum spanning tree of the complete Rips complex.

    Parameters
    ----------
    points     : (N, 2) array of 2-D positions
    max_radius : filtration parameter upper bound

    Returns
    -------
    pd0 : list of (birth, death) pairs — all births are 0
    """
    if len(points) < 2:
        return [(0.0, max_radius)]

    dist_mat = squareform(pdist(points))
    mst = minimum_spanning_tree(dist_mat)
    edge_weights = np.array(mst.data)
    edge_weights.sort()

    pd0 = []
    for w in edge_weights:
        if w <= max_radius:
            pd0.append((0.0, float(w)))    # birth=0, death=filtration radius

    # Add the essential class (born at 0, never dies — use max_radius)
    pd0.append((0.0, max_radius))
    return pd0


def compute_persistence_h1(points: np.ndarray, max_radius: float = 200.0, n_steps: int = 20):
    """
    Approximate 1-dimensional persistence (loops) via Čech complex simplification.
    For efficiency, we use a grid-based approximation that detects enclosed regions.

    Returns list of (birth, death) pairs for 1-cycles.
    """
    if len(points) < 4:
        return []

    radii = np.linspace(0, max_radius, n_steps)
    dist_mat = squareform(pdist(points))

    prev_components = len(points)
    prev_loops = 0
    pd1 = []

    for r in radii:
        adj = (dist_mat <= r).astype(int)
        np.fill_diagonal(adj, 0)

        # Count connected components via BFS
        visited = np.zeros(len(points), bool)
        n_comp = 0
        for start in range(len(points)):
            if not visited[start]:
                n_comp += 1
                queue = [start]
                while queue:
                    node = queue.pop()
                    if visited[node]:
                        continue
                    visited[node] = True
                    queue.extend(np.where(adj[node])[0].tolist())

        # Euler characteristic: V - E + F = components - loops  (approx)
        n_edges = int(adj.sum()) // 2
        n_loops = n_edges - len(points) + n_comp   # β₁ = E - V + C

        new_loops = max(0, n_loops - prev_loops)
        dying_loops = max(0, prev_loops - n_loops) if prev_loops > 0 else 0

        for _ in range(new_loops):
            pd1.append([float(r), float(max_radius)])   # open (not yet dead)

        # Close open cycles when they die
        open_cycles = [p for p in pd1 if p[1] == float(max_radius)]
        for i in range(min(dying_loops, len(open_cycles))):
            open_cycles[i][1] = float(r)

        prev_loops = n_loops

    return [(b, d) for b, d in pd1 if d > b]


# ─── Persistence Image ───────────────────────────────────────────────────────

def persistence_image(
    diagram: list,
    resolution: int = 10,
    sigma: float = 0.1,
    max_val: float = 200.0,
) -> np.ndarray:
    """
    Convert a persistence diagram to a fixed-size persistence image.

    Uses weighted Gaussian kernel: w(b,d) = d - b (persistence weight).
    Image grid covers [0, max_val] × [0, max_val].

    Returns
    -------
    img : (resolution, resolution) float array
    """
    img = np.zeros((resolution, resolution))
    if not diagram:
        return img

    grid = np.linspace(0, max_val, resolution)
    gx, gy = np.meshgrid(grid, grid)

    for birth, death in diagram:
        if death <= birth:
            continue
        persistence = death - birth
        weight = persistence / max_val          # normalised weight

        # Gaussian bump centred at (birth, death)
        bump = weight * np.exp(
            -((gx - birth) ** 2 + (gy - death) ** 2) / (2 * sigma * max_val) ** 2
        )
        img += bump

    return img / (img.max() + 1e-8)


# ─── Wasserstein distance (L2 approximation) ─────────────────────────────────

def wasserstein_l2(pd1: list, pd2: list) -> float:
    """
    L2 approximation of 1-Wasserstein distance between two persistence diagrams.
    Projects points to diagonal if one diagram is smaller.
    """
    pts1 = np.array([[b, d] for b, d in pd1]) if pd1 else np.zeros((0, 2))
    pts2 = np.array([[b, d] for b, d in pd2]) if pd2 else np.zeros((0, 2))

    if len(pts1) == 0 and len(pts2) == 0:
        return 0.0
    if len(pts1) == 0:
        return float(np.mean((pts2[:, 1] - pts2[:, 0]) / 2))
    if len(pts2) == 0:
        return float(np.mean((pts1[:, 1] - pts1[:, 0]) / 2))

    # Greedy matching (not optimal but fast)
    n1, n2 = len(pts1), len(pts2)
    used = np.zeros(n2, bool)
    total = 0.0
    for p in pts1:
        dists = np.linalg.norm(pts2 - p, axis=1)
        dists[used] = np.inf
        j = np.argmin(dists)
        used[j] = True
        total += dists[j]

    # Unmatched pts2 → diagonal cost
    for k in range(n2):
        if not used[k]:
            b, d = pts2[k]
            total += (d - b) / 2.0

    return total / max(n1, n2)


# ─── Topological Feature Extractor ────────────────────────────────────────────

class TDAFeatureExtractor:
    """Extract topological features from a set of vehicle positions."""

    def __init__(self, resolution=8, max_radius=300.0):
        self.resolution  = resolution
        self.max_radius  = max_radius

    def extract(self, positions: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        positions : (N, 2) array of (x, y) vehicle positions in pixels

        Returns
        -------
        features : 1-D array of topological features
            = [PI_H0 (resolution²), PI_H1 (resolution²),
               n_comp, n_loops, persistence_entropy_H0, mean_lifetime_H1]
        """
        if len(positions) == 0:
            dim = self.resolution * self.resolution * 2 + 4
            return np.zeros(dim)

        pd0 = compute_persistence_h0(positions, self.max_radius)
        pd1 = compute_persistence_h1(positions, self.max_radius)

        pi0 = persistence_image(pd0, self.resolution, max_val=self.max_radius).flatten()
        pi1 = persistence_image(pd1, self.resolution, max_val=self.max_radius).flatten()

        n_comp  = float(len(pd0))
        n_loops = float(len(pd1))

        # Persistence entropy: -Σ p_i log p_i where p_i = (d_i - b_i) / total
        lifetimes0 = np.array([d - b for b, d in pd0]) + 1e-8
        total0 = lifetimes0.sum()
        p0 = lifetimes0 / total0
        entropy0 = float(-np.sum(p0 * np.log2(p0 + 1e-12)))

        mean_lt1 = float(np.mean([d - b for b, d in pd1])) if pd1 else 0.0

        return np.concatenate([pi0, pi1, [n_comp, n_loops, entropy0, mean_lt1]])

    @property
    def n_features(self):
        return self.resolution * self.resolution * 2 + 4


# ─── Topo-GAT (Graph Attention Network approximation) ────────────────────────

class TopoGAT:
    """
    Topology-aware Graph Attention Network (sklearn MLP backend).

    Concatenates topological features (persistence images) with
    standard traffic features and trains a regression/classification head.

    The Wasserstein consistency loss is approximated during training by
    weighting samples proportional to their topological similarity.
    """

    def __init__(self, topo_dim: int, feat_dim: int, hidden: tuple = (128, 64),
                 random_state: int = 42):
        self.topo_dim = topo_dim
        self.feat_dim = feat_dim
        self.scaler   = StandardScaler()
        self.model    = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            max_iter=200,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.15,
        )
        self.is_fitted = False

    def _wasserstein_weights(self, topo_feats: np.ndarray) -> np.ndarray:
        """Sample weights inversely proportional to topological distance from mean."""
        mean_topo = topo_feats.mean(axis=0, keepdims=True)
        dists     = np.linalg.norm(topo_feats - mean_topo, axis=1)
        weights   = 1.0 / (dists + 1.0)
        return weights / weights.sum() * len(weights)

    def fit(self, X_topo: np.ndarray, X_feat: np.ndarray, y: np.ndarray):
        X_all    = np.concatenate([X_topo, X_feat], axis=1)
        X_scaled = self.scaler.fit_transform(X_all)

        weights = self._wasserstein_weights(X_topo)

        # sklearn doesn't support sample_weight in MLP — subsample by weight
        idx = np.random.default_rng(42).choice(
            len(X_scaled),
            size=len(X_scaled),
            p=weights / weights.sum(),
            replace=True,
        )
        self.model.fit(X_scaled[idx], y[idx])
        self.is_fitted = True
        return self

    def predict(self, X_topo: np.ndarray, X_feat: np.ndarray) -> np.ndarray:
        X_all    = np.concatenate([X_topo, X_feat], axis=1)
        X_scaled = self.scaler.transform(X_all)
        return self.model.predict(X_scaled)


# ─── Public API ──────────────────────────────────────────────────────────────

class TDATrafficAnalyzer:
    """
    End-to-end TDA-based traffic analyzer.

    Usage:
        analyzer = TDATrafficAnalyzer()
        # For each frame: extract topological features
        topo = analyzer.extract_frame_topology(positions)
        # After collecting features: fit predictor
        analyzer.fit(topo_list, feat_list, density_list)
        pred = analyzer.predict(topo_new, feat_new)
    """

    def __init__(self, resolution=8, max_radius=300.0, random_state=42):
        self.tda    = TDAFeatureExtractor(resolution, max_radius)
        self.gat    = None
        self._res   = resolution
        self._max_r = max_radius
        self._rs    = random_state

    def extract_frame_topology(self, positions: np.ndarray) -> np.ndarray:
        return self.tda.extract(positions)

    def fit(self,
            topo_features:    np.ndarray,
            traffic_features: np.ndarray,
            density_labels:   np.ndarray):
        self.gat = TopoGAT(
            topo_dim=self.tda.n_features,
            feat_dim=traffic_features.shape[1],
            random_state=self._rs,
        )
        self.gat.fit(topo_features, traffic_features, density_labels)
        return self

    def predict(self,
                topo_features:    np.ndarray,
                traffic_features: np.ndarray) -> np.ndarray:
        return self.gat.predict(topo_features, traffic_features)

    def wasserstein_distance(self, pd1, pd2) -> float:
        return wasserstein_l2(pd1, pd2)

    def summary(self):
        return {
            "model":      "TDATrafficAnalyzer",
            "idea":       "I-2",
            "topo_dim":   self.tda.n_features,
            "resolution": self._res,
            "method":     "Vietoris-Rips + MST H0 + Euler H1 + Persistence Images",
        }


# ─── Standalone demo ─────────────────────────────────────────────────────────

def run_demo():
    rng = np.random.default_rng(42)

    print("  [I-2] TDA + Persistent Homology GNN")

    n_frames = 80
    topo_feats  = []
    feat_feats  = []
    densities   = []

    tda = TDAFeatureExtractor(resolution=8, max_radius=300.0)
    t_arr = np.linspace(0, 24, n_frames)

    for t in t_arr:
        density = float(np.clip(
            0.7 * np.exp(-((t - 8) ** 2) / 2)
            + 0.8 * np.exp(-((t - 17) ** 2) / 3)
            + 0.1 + rng.normal(0, 0.03),
            0, 1
        ))

        n_veh = max(1, int(density * 20))
        pos   = rng.uniform(0, 640, (n_veh, 2))

        tf = tda.extract(pos)
        ff = rng.normal(0, 1, 16)
        ff[:4] += density * 2

        topo_feats.append(tf)
        feat_feats.append(ff)
        densities.append(density)

    topo_arr = np.array(topo_feats)
    feat_arr = np.array(feat_feats)
    dens_arr = np.array(densities)

    train_n = int(n_frames * 0.8)
    analyzer = TDATrafficAnalyzer()
    analyzer.fit(topo_arr[:train_n], feat_arr[:train_n], dens_arr[:train_n])

    preds = analyzer.predict(topo_arr[train_n:], feat_arr[train_n:])
    mae   = np.mean(np.abs(preds - dens_arr[train_n:]))

    print(f"  MAE={mae:.4f}   topo_dim={tda.n_features}")
    print(f"  Summary: {analyzer.summary()}")
    return analyzer, preds, dens_arr[train_n:]


if __name__ == "__main__":
    run_demo()
