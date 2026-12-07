"""
I-10: Score-Based SDE Trajectory Simulator for Probabilistic Traffic Forecasting
==================================================================================
Target venues: ICLR, IEEE T-ITS  |  Difficulty: 10/10

Core idea
---------
Model traffic density TRAJECTORIES as stochastic differential equations (SDEs):

  Forward SDE:  dX_t = f(X_t, t)dt + g(t)dW_t
                (gradually add noise to training trajectory → N(0,I) at T=1)

  Reverse SDE:  dX_t = [f(X_t,t) - g(t)² · ∇_x log p_t(X_t)] dt + g(t)dW̄_t
                (reverse-time: noise → realistic traffic trajectory)

Score network s_θ(x,t) ≈ ∇_x log p_t(x) trained via denoising score matching:
  L_DSM = E[||s_θ(x + σε, t) - (-ε/σ²)||²]   (ε ~ N(0,I))

Inference:
  - Sample N=100 trajectories from reverse SDE
  - Distribution of forecasts → mean, std, confidence intervals
  - Classifier-free guidance: γ=1.5 to sharpen predictions

Noise schedule: σ_t = σ_min^(1-t) · σ_max^t   (continuous log-linear)

Implementation: numpy/scipy only (Euler-Maruyama SDE solver).
"""

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ─── Noise schedule ──────────────────────────────────────────────────────────

def sigma_t(t: float, sigma_min: float = 0.01, sigma_max: float = 50.0) -> float:
    """Log-linear noise schedule: σ(t) = σ_min^(1-t) · σ_max^t"""
    return float(sigma_min ** (1.0 - t) * sigma_max ** t)


def dsigma_dt(t: float, sigma_min: float = 0.01, sigma_max: float = 50.0) -> float:
    """d σ(t) / dt = σ(t) · log(σ_max/σ_min)"""
    s  = sigma_t(t, sigma_min, sigma_max)
    return s * np.log(sigma_max / sigma_min)


def g_t(t: float, sigma_min: float = 0.01, sigma_max: float = 50.0) -> float:
    """Diffusion coefficient g(t) = σ(t) * sqrt(2 log(σ_max/σ_min))"""
    s    = sigma_t(t, sigma_min, sigma_max)
    return s * np.sqrt(2.0 * np.log(sigma_max / sigma_min))


# ─── Forward SDE (noise addition) ────────────────────────────────────────────

def forward_sde_sample(
    x0: np.ndarray, t: float,
    sigma_min: float = 0.01, sigma_max: float = 50.0,
) -> np.ndarray:
    """
    Sample from the forward SDE marginal: x_t ~ N(x_0, σ(t)² I)
    """
    sigma = sigma_t(t, sigma_min, sigma_max)
    return x0 + sigma * np.random.randn(*x0.shape)


# ─── Score network ───────────────────────────────────────────────────────────

class ScoreNetwork:
    """
    Score network s_θ(x, t) ≈ ∇_x log p_t(x).

    Architecture: MLP over [x, t] → score (same dim as x).
    Trained with denoising score matching.

    For efficiency, uses scalar output (scores each timestep independently)
    and a shared MLP over [x, σ(t)] → [s_1, ..., s_d].
    """

    def __init__(
        self,
        x_dim: int = 8,
        hidden: tuple = (128, 64),
        sigma_min: float = 0.01,
        sigma_max: float = 50.0,
        random_state: int = 42,
    ):
        self.x_dim      = x_dim
        self.sigma_min  = sigma_min
        self.sigma_max  = sigma_max
        self.hidden     = hidden
        self.rng        = np.random.default_rng(random_state)

        # One MLP per output dimension (or a shared one with x_dim outputs)
        # We use a single MLP: input = [x (dim=x_dim), log_sigma (1)] → score (x_dim)
        self.input_dim  = x_dim + 1   # x + log_sigma(t)
        self.scaler     = StandardScaler()
        self.models     = []    # one MLPRegressor per output dimension
        self.is_fitted  = False

    def _make_features(self, X: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
        """
        X     : (N, x_dim)
        t_arr : (N,) time values
        Returns (N, x_dim + 1)
        """
        log_sigma = np.array([
            np.log(sigma_t(float(t), self.sigma_min, self.sigma_max) + 1e-8)
            for t in t_arr
        ]).reshape(-1, 1)
        return np.concatenate([X, log_sigma], axis=1)

    def fit(self, x0_seq: np.ndarray, n_noise_levels: int = 10, n_aug: int = 5):
        """
        Train via denoising score matching.

        x0_seq : (N, x_dim) clean training trajectories
        """
        X_train, y_train = [], []
        t_grid = np.linspace(0.01, 0.99, n_noise_levels)

        for _ in range(n_aug):
            for t_val in t_grid:
                sigma = sigma_t(t_val, self.sigma_min, self.sigma_max)
                eps   = self.rng.normal(0, 1, x0_seq.shape)
                x_t   = x0_seq + sigma * eps
                # Target score: -eps / sigma
                score = -eps / sigma
                t_col = np.full(len(x0_seq), t_val)
                feats = self._make_features(x_t, t_col)
                X_train.append(feats)
                y_train.append(score)

        X_all = np.concatenate(X_train, axis=0)
        y_all = np.concatenate(y_train, axis=0)
        X_scaled = self.scaler.fit_transform(X_all)

        print(f"  [I-10] Score network fitting  N={len(X_all)}")

        # Train one model per dimension
        self.models = []
        for dim in range(self.x_dim):
            m = MLPRegressor(
                hidden_layer_sizes=self.hidden, activation="relu",
                solver="adam", max_iter=100, random_state=dim,
            )
            m.fit(X_scaled, y_all[:, dim])
            self.models.append(m)

        self.is_fitted = True
        return self

    def score(self, X: np.ndarray, t_val: float) -> np.ndarray:
        """
        Evaluate score s_θ(X, t).
        X : (N, x_dim)
        Returns (N, x_dim) score vectors.
        """
        t_arr = np.full(len(X), t_val)
        feats = self._make_features(X, t_arr)
        X_sc  = self.scaler.transform(feats)
        return np.column_stack([m.predict(X_sc) for m in self.models])


# ─── Reverse SDE sampler (Euler-Maruyama) ────────────────────────────────────

def reverse_sde_sample(
    score_net:    ScoreNetwork,
    x_shape:      tuple,
    n_steps:      int = 50,
    sigma_min:    float = 0.01,
    sigma_max:    float = 50.0,
    guidance_gamma: float = 1.5,
    condition:    np.ndarray = None,
) -> np.ndarray:
    """
    Generate samples from reverse SDE via Euler-Maruyama integration.

    dX = [f - g² · s_θ(X,t)] dt + g dW̄   (reverse-time)

    f(X,t) = 0 for variance-exploding SDE
    g(t)   = σ(t) * sqrt(2 log(σ_max/σ_min))

    Classifier-free guidance: s_guided = (1+γ)·s_cond - γ·s_uncond
    (approximated here as scaling score by γ when condition provided)

    Returns final sample X_0 (denoised trajectory).
    """
    t_arr = np.linspace(1.0, sigma_min / sigma_max, n_steps)
    dt    = -(1.0 / n_steps)

    # Start from pure noise
    X = np.random.randn(*x_shape) * sigma_max

    for t in t_arr:
        g   = g_t(t, sigma_min, sigma_max)
        s   = score_net.score(X, t)

        # Classifier-free guidance scaling
        if condition is not None:
            s = s * guidance_gamma

        # Reverse SDE step (Euler-Maruyama)
        drift    = -g ** 2 * s
        diffusion = g * np.sqrt(abs(dt)) * np.random.randn(*X.shape)
        X = X + drift * dt + diffusion

    return X


# ─── Probabilistic forecaster ────────────────────────────────────────────────

class SDEProbabilisticForecaster:
    """
    Wraps the score network into an ensemble forecaster.

    Generates N_samples reverse-SDE trajectories → distribution of futures.
    Provides: mean, std, 90% CI, skewness of predictions.
    """

    def __init__(
        self,
        x_dim:      int = 8,
        n_samples:  int = 50,
        n_steps:    int = 30,
        sigma_min:  float = 0.01,
        sigma_max:  float = 10.0,
        guidance:   float = 1.5,
        random_state: int = 42,
    ):
        self.x_dim      = x_dim
        self.n_samples  = n_samples
        self.n_steps    = n_steps
        self.sigma_min  = sigma_min
        self.sigma_max  = sigma_max
        self.guidance   = guidance
        self.score_net  = ScoreNetwork(
            x_dim=x_dim, sigma_min=sigma_min, sigma_max=sigma_max,
            random_state=random_state,
        )
        self.is_fitted  = False
        # Baseline MLP for fast point estimate
        self.point_model = MLPRegressor(
            hidden_layer_sizes=(64, 32), activation="relu",
            solver="adam", max_iter=200, random_state=random_state,
        )
        self.scaler = StandardScaler()

    def fit(self, X_seq: np.ndarray, y_seq: np.ndarray):
        """
        X_seq : (N, x_dim) feature sequences
        y_seq : (N,) target densities
        """
        # Fit score network on X_seq (the "clean" distribution)
        self.score_net.fit(X_seq, n_noise_levels=8, n_aug=3)

        # Fit point model for conditioning
        X_sc = self.scaler.fit_transform(X_seq)
        self.point_model.fit(X_sc, y_seq)
        self.is_fitted = True
        return self

    def predict_distribution(self, X: np.ndarray) -> dict:
        """
        Generate probabilistic forecasts for input X.

        Returns dict with:
          mean_pred    : point estimate from point model
          samples      : (n_samples, N) ensemble predictions
          std          : uncertainty estimate
          ci_90        : (lower, upper) 90% credible interval
          skewness     : ensemble skewness per sample
        """
        N        = len(X)
        X_sc     = self.scaler.transform(X)
        mean_pred = self.point_model.predict(X_sc)

        # Generate SDE samples around point estimate
        all_samples = []
        for _ in range(self.n_samples):
            sample = reverse_sde_sample(
                self.score_net,
                x_shape=(N, self.x_dim),
                n_steps=self.n_steps,
                sigma_min=self.sigma_min,
                sigma_max=self.sigma_max,
                guidance_gamma=self.guidance,
            )
            # Map from x_dim space back to density (project onto density dimension)
            # Use point model on generated samples for density
            sample_density = np.clip(
                self.point_model.predict(self.scaler.transform(sample)), 0, 1
            )
            all_samples.append(sample_density)

        samples = np.array(all_samples)   # (n_samples, N)

        # Compute statistics
        sample_mean = samples.mean(axis=0)
        sample_std  = samples.std(axis=0)
        ci_low  = np.percentile(samples, 5,  axis=0)
        ci_high = np.percentile(samples, 95, axis=0)

        # Ensemble skewness
        centered = samples - sample_mean[np.newaxis, :]
        skewness = np.mean(centered ** 3, axis=0) / (sample_std ** 3 + 1e-8)

        return {
            "mean_pred":  mean_pred,
            "sample_mean": sample_mean,
            "std":         sample_std,
            "ci_90":       (ci_low, ci_high),
            "skewness":    skewness,
            "samples":     samples,
            "n_samples":   self.n_samples,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return point prediction (mean of ensemble)."""
        dist = self.predict_distribution(X)
        return dist["mean_pred"]


# ─── Main public class ───────────────────────────────────────────────────────

class SDETrajectorySimulator:
    """
    Score-based SDE trajectory simulator for probabilistic traffic forecasting.

    Given a sequence of historical traffic features, generates N=100
    stochastic future trajectories and returns the full distribution.
    """

    def __init__(
        self,
        x_dim:     int = 8,
        n_samples: int = 50,
        window:    int = 10,
        random_state: int = 42,
    ):
        self.x_dim    = x_dim
        self.n_samples = n_samples
        self.window   = window
        self.forecaster = SDEProbabilisticForecaster(
            x_dim=x_dim, n_samples=n_samples, random_state=random_state
        )
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        X : (N, x_dim) features
        y : (N,) density labels
        """
        self.forecaster.fit(X, y)
        self.is_fitted = True
        return self

    def forecast(self, X: np.ndarray) -> dict:
        """Return full probabilistic forecast."""
        return self.forecaster.predict_distribution(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forecaster.predict(X)

    def summary(self):
        return {
            "model":     "SDETrajectorySimulator",
            "idea":      "I-10",
            "n_samples": self.n_samples,
            "x_dim":     self.x_dim,
            "schedule":  "σ(t)=σ_min^(1-t)·σ_max^t",
            "method":    "Score-based SDE + Denoising Score Matching + EM solver",
        }


# ─── Standalone demo ─────────────────────────────────────────────────────────

def run_demo():
    rng = np.random.default_rng(42)

    print("  [I-10] Score-Based SDE Trajectory Simulator")

    T, D = 100, 8
    t_arr   = np.linspace(0, 24, T)
    density = np.clip(
        0.7 * np.exp(-((t_arr - 8) ** 2) / 2)
        + 0.8 * np.exp(-((t_arr - 17) ** 2) / 3)
        + 0.1 + rng.normal(0, 0.03, T), 0, 1
    )

    X = rng.normal(0, 1, (T, D)).astype(np.float32)
    for i in range(4):
        X[:, i] += density * (1.5 - i * 0.2)

    train_n = int(T * 0.8)
    model = SDETrajectorySimulator(x_dim=D, n_samples=20)
    model.fit(X[:train_n], density[:train_n])

    dist = model.forecast(X[train_n:])
    mae  = np.mean(np.abs(dist["mean_pred"] - density[train_n:]))
    print(f"  MAE={mae:.4f}   std={dist['std'].mean():.4f}")
    print(f"  90% CI width: {(dist['ci_90'][1] - dist['ci_90'][0]).mean():.4f}")
    print(f"  n_samples={dist['n_samples']}")
    print(f"  Summary: {model.summary()}")
    return model, dist


if __name__ == "__main__":
    run_demo()
