"""
I-7: Riemannian Manifold Traffic State Predictor
=================================================
Target venues: IEEE T-PAMI, T-ITS  |  Difficulty: 9/10

Core idea
---------
Traffic state at time t is a Symmetric Positive Definite (SPD) matrix:

    S_t = Cov([ρ_1,...,ρ_K, v_1,...,v_K]^T)  ∈ SPD(2K)

SPD matrices form a Riemannian manifold, NOT a flat Euclidean space.
Standard Euclidean operations break positive-definiteness.
Instead use:
  - Log-Euclidean distance: d_R(S_1,S_2) = ||log(S_1) - log(S_2)||_F
  - Geodesic mean: μ = exp(Σ log(S_i) / N)
  - SPD-Net layers: BiMap → ReEig → LogEig

SPD-Net architecture:
  1. BiMap layer:    S' = W · S · W^T        (Bilinear Mapping)
  2. ReEig layer:    S'' = U diag(max(ε,λ)) U^T  (Rectify eigenvalues)
  3. LogEig layer:   L = U diag(log(λ)) U^T  (Log-Euclidean embedding)
  4. Flatten → MLP regression head

Implementation: scipy.linalg + numpy (no geomstats required).
"""

import numpy as np
from scipy.linalg import logm, expm, eigh
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ─── SPD matrix utilities ─────────────────────────────────────────────────────

def spd_from_data(X: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """
    Compute (regularised) sample covariance matrix from feature matrix X.
    Ensures result is SPD by adding ε·I.

    Parameters
    ----------
    X   : (n_samples, d) feature matrix
    eps : regularisation for positive-definiteness

    Returns (d, d) SPD matrix
    """
    d  = X.shape[1]
    cov = np.cov(X.T)
    if cov.ndim == 0:    # scalar case
        cov = np.array([[float(cov)]])
    cov = np.atleast_2d(cov)
    return cov + eps * np.eye(d)


def matrix_log(S: np.ndarray) -> np.ndarray:
    """Matrix logarithm of an SPD matrix (via eigendecomposition)."""
    try:
        eigenvalues, eigenvectors = eigh(S)
        eigenvalues = np.maximum(eigenvalues, 1e-10)
        return eigenvectors @ np.diag(np.log(eigenvalues)) @ eigenvectors.T
    except Exception:
        return logm(S + 1e-6 * np.eye(S.shape[0]))


def matrix_exp(L: np.ndarray) -> np.ndarray:
    """Matrix exponential (produces SPD from symmetric matrix)."""
    try:
        eigenvalues, eigenvectors = eigh(L)
        return eigenvectors @ np.diag(np.exp(eigenvalues)) @ eigenvectors.T
    except Exception:
        return expm(L)


def log_euclidean_distance(S1: np.ndarray, S2: np.ndarray) -> float:
    """
    Log-Euclidean Riemannian distance between two SPD matrices:
    d_R(S1, S2) = ||log(S1) - log(S2)||_F
    """
    L1 = matrix_log(S1)
    L2 = matrix_log(S2)
    return float(np.linalg.norm(L1 - L2, "fro"))


def frechet_mean(spd_list: list, n_iter: int = 10) -> np.ndarray:
    """
    Compute the Fréchet (geodesic) mean of a list of SPD matrices
    using Log-Euclidean mean (closed-form approximation):
    μ = exp(mean(log(S_i)))
    """
    log_mean = np.mean([matrix_log(S) for S in spd_list], axis=0)
    return matrix_exp(log_mean)


# ─── SPD-Net layers ──────────────────────────────────────────────────────────

class BiMapLayer:
    """
    Bilinear Mapping: S' = W · S · W^T
    Reduces SPD dimension from d to d_out.
    W is (d_out, d) weight matrix (semi-orthogonal).
    """

    def __init__(self, d_in: int, d_out: int, rng=None):
        if rng is None:
            rng = np.random.default_rng(42)
        # Initialise W as random semi-orthogonal matrix
        W_raw = rng.normal(0, 1, (d_out, d_in))
        Q, _ = np.linalg.qr(W_raw.T)
        self.W = Q[:, :d_out].T      # (d_out, d_in) semi-orthogonal

    def forward(self, S: np.ndarray) -> np.ndarray:
        """S: (d_in, d_in) → (d_out, d_out)"""
        return self.W @ S @ self.W.T


class ReEigLayer:
    """
    Eigenvalue Rectification: replaces negative/zero eigenvalues with ε.
    Preserves eigenvectors; ensures SPD output.
    """

    def __init__(self, eps: float = 1e-4):
        self.eps = eps

    def forward(self, S: np.ndarray) -> np.ndarray:
        eigenvalues, eigenvectors = eigh(S)
        eigenvalues = np.maximum(eigenvalues, self.eps)
        return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T


class LogEigLayer:
    """
    Log-Eigenvalue mapping: L = U diag(log λ) U^T
    Embeds SPD matrix into the flat tangent space.
    """

    def forward(self, S: np.ndarray) -> np.ndarray:
        return matrix_log(S)

    def flatten(self, S: np.ndarray) -> np.ndarray:
        """Return upper triangular elements (symmetric, so half the matrix)."""
        L = self.forward(S)
        d = L.shape[0]
        idx = np.triu_indices(d)
        return L[idx]


# ─── SPD-Net ─────────────────────────────────────────────────────────────────

class SPDNet:
    """
    Full SPD-Net pipeline:
      BiMap (d → d//2) → ReEig → BiMap (d//2 → d//4) → LogEig → flatten → MLP

    Produces a fixed-dimension Euclidean embedding from any SPD matrix.
    """

    def __init__(self, d: int, rng=None):
        if rng is None:
            rng = np.random.default_rng(42)

        d1 = max(2, d // 2)
        d2 = max(2, d1 // 2)

        self.bimap1  = BiMapLayer(d, d1, rng)
        self.reeig1  = ReEigLayer()
        self.bimap2  = BiMapLayer(d1, d2, rng)
        self.reeig2  = ReEigLayer()
        self.logeig  = LogEigLayer()
        self.d_out   = d2

    def embed(self, S: np.ndarray) -> np.ndarray:
        """
        S : (d, d) SPD matrix
        Returns 1-D embedding vector.
        """
        h = self.bimap1.forward(S)
        h = self.reeig1.forward(h)
        h = self.bimap2.forward(h)
        h = self.reeig2.forward(h)
        return self.logeig.flatten(h)

    @property
    def embedding_dim(self) -> int:
        d = self.d_out
        return d * (d + 1) // 2


# ─── Riemannian LSTM (Log-Euclidean recurrence) ──────────────────────────────

class RiemannianLSTM:
    """
    Approximation of Riemannian LSTM using Log-Euclidean embeddings.

    At each timestep: embed(S_t) via LogEig → pass to standard MLP.
    The Log-Euclidean embedding linearises the manifold, so standard
    Euclidean methods (MLP, LSTM) are valid.

    Here we use a sliding-window MLP over embedded vectors (sklearn backend).
    """

    def __init__(self, embedding_dim: int, window: int = 5,
                 hidden=(64, 32), random_state=42):
        self.window = window
        self.scaler = StandardScaler()
        self.model  = MLPRegressor(
            hidden_layer_sizes=hidden, activation="relu",
            solver="adam", max_iter=300, random_state=random_state,
            early_stopping=True, validation_fraction=0.15,
        )
        self.is_fitted = False

    def _make_windows(self, X: np.ndarray, y: np.ndarray):
        Xw, yw = [], []
        for i in range(self.window, len(X)):
            Xw.append(X[i - self.window:i].flatten())
            yw.append(y[i])
        return np.array(Xw), np.array(yw)

    def fit(self, embeddings: np.ndarray, density: np.ndarray):
        Xw, yw = self._make_windows(embeddings, density)
        Xs     = self.scaler.fit_transform(Xw)
        self.model.fit(Xs, yw)
        self.is_fitted = True
        return self

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        Xw, _ = self._make_windows(embeddings, np.zeros(len(embeddings)))
        Xs    = self.scaler.transform(Xw)
        return self.model.predict(Xs)


# ─── Main public class ───────────────────────────────────────────────────────

class RiemannianTrafficPredictor:
    """
    Riemannian manifold-based traffic prediction.

    Usage:
        model = RiemannianTrafficPredictor(d=8)
        spd_matrices = [model.build_spd(zone_features_t) for ...]
        model.fit(spd_matrices, density_labels)
        preds = model.predict(new_spd_matrices)
    """

    def __init__(self, d: int = 8, window: int = 5, random_state: int = 42):
        rng         = np.random.default_rng(random_state)
        self.d      = d
        self.spd_net= SPDNet(d, rng)
        self.rlstm  = RiemannianLSTM(
            self.spd_net.embedding_dim, window=window,
            random_state=random_state
        )
        self.is_fitted = False
        self._embeddings = None

    def build_spd(self, zone_features: np.ndarray) -> np.ndarray:
        """
        Construct SPD matrix from zone feature matrix.
        zone_features : (n_samples, d)
        """
        return spd_from_data(zone_features, eps=1e-3)

    def embed(self, S: np.ndarray) -> np.ndarray:
        """Embed SPD matrix to Euclidean vector via SPD-Net."""
        return self.spd_net.embed(S)

    def fit(self, spd_matrices: list, density: np.ndarray):
        """
        spd_matrices : list of (d, d) SPD matrices, one per timestep
        density      : (T,) ground-truth density
        """
        embeddings = np.array([self.embed(S) for S in spd_matrices])
        self._embeddings = embeddings
        self.rlstm.fit(embeddings, density)
        self.is_fitted = True
        return self

    def predict(self, spd_matrices: list) -> np.ndarray:
        embeddings = np.array([self.embed(S) for S in spd_matrices])
        return self.rlstm.predict(embeddings)

    def geodesic_distance(self, S1: np.ndarray, S2: np.ndarray) -> float:
        return log_euclidean_distance(S1, S2)

    def mean_state(self, spd_matrices: list) -> np.ndarray:
        return frechet_mean(spd_matrices)

    def summary(self):
        return {
            "model":        "RiemannianTrafficPredictor",
            "idea":         "I-7",
            "spd_dim":      self.d,
            "embedding_dim": self.spd_net.embedding_dim,
            "method":       "SPD-Net (BiMap+ReEig+LogEig) + Riemannian LSTM",
        }


# ─── Standalone demo ─────────────────────────────────────────────────────────

def run_demo():
    rng = np.random.default_rng(42)

    print("  [I-7] Riemannian Manifold Traffic Predictor")

    T, K, d = 80, 10, 6   # T timesteps, K observations per step, d features

    t_arr   = np.linspace(0, 24, T)
    density = np.clip(
        0.7 * np.exp(-((t_arr - 8) ** 2) / 2)
        + 0.8 * np.exp(-((t_arr - 17) ** 2) / 3)
        + 0.1 + rng.normal(0, 0.03, T), 0, 1
    )

    # Build per-timestep SPD matrices
    model = RiemannianTrafficPredictor(d=d, window=5)
    spd_matrices = []
    for t in range(T):
        feats = rng.normal(0, 1, (K, d))
        for i in range(3):
            feats[:, i] += density[t] * 2.0    # first 3 features correlated
        S = model.build_spd(feats)
        spd_matrices.append(S)

    train_n = int(T * 0.8)
    model.fit(spd_matrices[:train_n], density[:train_n])

    preds = model.predict(spd_matrices[train_n:])
    # preds has window-1 fewer samples
    min_len = min(len(preds), len(density[train_n:]))
    mae = np.mean(np.abs(preds[:min_len] - density[train_n:train_n + min_len]))

    dist = model.geodesic_distance(spd_matrices[0], spd_matrices[train_n])
    print(f"  MAE={mae:.4f}   geodesic_distance(t0,t_test)={dist:.4f}")
    print(f"  Summary: {model.summary()}")
    return model, preds


if __name__ == "__main__":
    run_demo()
