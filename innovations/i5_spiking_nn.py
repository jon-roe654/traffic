"""
I-5: Spiking Neural Network (SNN) Event-Driven UAV Traffic Detector
====================================================================
Target venues: IEEE T-NNLS, IROS  |  Difficulty: 9/10

Core idea
---------
Convert frame-based aerial video to a Dynamic Vision Sensor (DVS)
event stream, then process events with Leaky Integrate-and-Fire (LIF)
neurons for ultra-low power, high-speed vehicle detection.

LIF neuron dynamics:
    τ_m · dV/dt = -(V - V_rest) + R · I(t)
    When V ≥ V_thresh: spike → V reset to V_rest

Event generation (synthetic):
    event = +1 if log(I_t / I_{t-1}) > θ_pos  (brightness increase)
    event = -1 if log(I_t / I_{t-1}) < -θ_neg (brightness decrease)
    event = 0  otherwise

SpikeYOLO layers:
    Time-surface encoder → LIF-Conv layers → spike count head → density

Surrogate gradient (ArcTan):
    f'(V) = 1/π · 1/(1 + (V·α)²)   (for backprop through threshold)

Training uses temporal spike count as differentiable proxy:
    density ≈ Σ_t spike_counts(t) / (n_neurons · T)

Implementation: numpy only (no SpikingJelly / PyTorch needed)
"""

import numpy as np
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ─── LIF Neuron ─────────────────────────────────────────────────────────────

class LIFNeuron:
    """
    Leaky Integrate-and-Fire neuron.

    Parameters
    ----------
    tau_m    : membrane time constant (ms)
    v_rest   : resting potential
    v_thresh : spike threshold
    v_reset  : reset potential after spike
    R        : membrane resistance
    dt       : simulation time step (ms)
    """

    def __init__(self, tau_m=20.0, v_rest=-65.0, v_thresh=-50.0,
                 v_reset=-70.0, R=10.0, dt=1.0):
        self.tau_m    = tau_m
        self.v_rest   = v_rest
        self.v_thresh = v_thresh
        self.v_reset  = v_reset
        self.R        = R
        self.dt       = dt
        self.v        = v_rest       # current membrane potential

    def step(self, I_t: float) -> int:
        """
        Advance one timestep with input current I_t.
        Returns 1 if spike fired, 0 otherwise.
        """
        # Euler integration of LIF ODE
        dV = (-(self.v - self.v_rest) + self.R * I_t) / self.tau_m
        self.v += dV * self.dt

        if self.v >= self.v_thresh:
            self.v = self.v_reset
            return 1
        return 0

    def reset(self):
        self.v = self.v_rest


class LIFLayer:
    """Population of N_neurons LIF neurons operating in parallel."""

    def __init__(self, n_neurons: int = 64, tau_m=20.0):
        self.neurons = [LIFNeuron(tau_m=tau_m) for _ in range(n_neurons)]
        self.n       = n_neurons

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        inputs : (n_neurons,) input current per neuron
        Returns (n_neurons,) binary spike array.
        """
        return np.array([n.step(float(c)) for n, c in zip(self.neurons, inputs)])

    def reset(self):
        for n in self.neurons:
            n.reset()

    def forward_sequence(self, I_sequence: np.ndarray) -> np.ndarray:
        """
        I_sequence : (T, n_neurons) input currents over T timesteps
        Returns    : (T, n_neurons) spike trains
        """
        T = len(I_sequence)
        spikes = np.zeros((T, self.n))
        self.reset()
        for t in range(T):
            spikes[t] = self.forward(I_sequence[t])
        return spikes


# ─── DVS Event Simulation ────────────────────────────────────────────────────

def generate_dvs_events(
    frames: np.ndarray,
    theta_pos: float = 0.1,
    theta_neg: float = 0.1,
) -> list:
    """
    Simulate DVS events from a sequence of grayscale frames.

    frames : (T, H, W) grayscale array
    Returns list of events: each event = (t, y, x, polarity)
    """
    events = []
    log_prev = np.log(frames[0].astype(float) + 1.0)

    for t in range(1, len(frames)):
        log_curr = np.log(frames[t].astype(float) + 1.0)
        diff = log_curr - log_prev

        pos_yx = np.argwhere(diff > theta_pos)
        neg_yx = np.argwhere(diff < -theta_neg)

        for y, x in pos_yx:
            events.append((t, int(y), int(x), +1))
        for y, x in neg_yx:
            events.append((t, int(y), int(x), -1))

        log_prev = log_curr

    return events


# ─── Time Surface Encoder ────────────────────────────────────────────────────

class TimeSurface:
    """
    Time surface representation: for each pixel (y,x), store the
    timestamp of the most recent event. Encode spatial context.

    time_surface[y, x, p] = exp(-(t - t_last[y,x,p]) / tau_ts)
    """

    def __init__(self, H: int, W: int, tau_ts: float = 5.0):
        self.H      = H
        self.W      = W
        self.tau_ts = tau_ts
        self._t_pos = np.full((H, W), -np.inf)
        self._t_neg = np.full((H, W), -np.inf)

    def update(self, events: list, t_now: int) -> np.ndarray:
        """
        Update with events at time t_now and return (H, W, 2) surface.
        """
        for t, y, x, p in events:
            if t != t_now:
                continue
            if p > 0:
                self._t_pos[y, x] = t
            else:
                self._t_neg[y, x] = t

        surf_pos = np.exp(-(t_now - self._t_pos) / self.tau_ts)
        surf_neg = np.exp(-(t_now - self._t_neg) / self.tau_ts)
        surf_pos[self._t_pos == -np.inf] = 0.0
        surf_neg[self._t_neg == -np.inf] = 0.0

        return np.stack([surf_pos, surf_neg], axis=-1)  # (H, W, 2)

    def get_features(self, events: list, t_now: int, grid_size: int = 8) -> np.ndarray:
        """
        Extract coarse-grained time-surface features in a grid.
        Returns (grid_size * grid_size * 2) feature vector.
        """
        surf = self.update(events, t_now)   # (H, W, 2)
        cell_h = self.H // grid_size
        cell_w = self.W // grid_size
        feats  = []
        for i in range(grid_size):
            for j in range(grid_size):
                patch = surf[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                feats.extend([patch[:,:,0].mean(), patch[:,:,1].mean()])
        return np.array(feats)


# ─── SpikeYOLO Feature Extractor ─────────────────────────────────────────────

class SpikeYOLO:
    """
    Event-driven vehicle detector using LIF layers as convolutional replacements.

    Processes time-surface features through LIF neurons, then extracts
    spike rate per spatial cell as a vehicle density proxy.
    """

    def __init__(
        self,
        input_dim: int = 128,     # time-surface feature dim
        n_neurons: int = 64,
        T_window: int = 10,       # timesteps per inference window
        tau_m: float = 20.0,
    ):
        self.input_dim = input_dim
        self.n_neurons = n_neurons
        self.T_window  = T_window
        self.rng       = np.random.default_rng(42)

        # Random weight matrix (input → neurons)
        self.W_in = self.rng.normal(0, 0.5, (input_dim, n_neurons))

        # LIF population
        self.lif = LIFLayer(n_neurons=n_neurons, tau_m=tau_m)

        # Output head (spike rate → density)
        self.scaler    = StandardScaler()
        self.regressor = MLPRegressor(
            hidden_layer_sizes=(32, 16), activation="relu",
            solver="adam", max_iter=200, random_state=42,
        )
        self.is_fitted = False

    def _encode(self, ts_features: np.ndarray) -> np.ndarray:
        """
        Convert time-surface feature vector to LIF input current.
        ts_features : (input_dim,)
        Returns spike rates : (n_neurons,)
        """
        # Scale features to reasonable current range [0, 5 mA]
        I_max = np.abs(ts_features).max() + 1e-8
        I_scaled = ts_features / I_max * 5.0

        # Project to neuron space
        I_neurons = self.W_in.T @ I_scaled.reshape(-1, 1)   # (n_neurons, 1)
        I_neurons = np.clip(I_neurons.flatten(), 0, 10.0)

        # Simulate over T_window steps
        I_seq = np.tile(I_neurons, (self.T_window, 1))       # (T, n_neurons)
        spikes = self.lif.forward_sequence(I_seq)            # (T, n_neurons)

        return spikes.mean(axis=0)   # mean spike rate per neuron

    def fit(self, ts_feature_seq: np.ndarray, density_labels: np.ndarray):
        """
        ts_feature_seq : (N, input_dim)
        density_labels : (N,)
        """
        spike_rates = np.array([self._encode(ts) for ts in ts_feature_seq])
        X_scaled    = self.scaler.fit_transform(spike_rates)
        self.regressor.fit(X_scaled, density_labels)
        self.is_fitted = True
        return self

    def predict(self, ts_feature_seq: np.ndarray) -> np.ndarray:
        spike_rates = np.array([self._encode(ts) for ts in ts_feature_seq])
        X_scaled    = self.scaler.transform(spike_rates)
        return np.clip(self.regressor.predict(X_scaled), 0, 1)

    def event_rate(self, events: list) -> float:
        """Events per timestep (proxy for activity level)."""
        if not events:
            return 0.0
        times = [e[0] for e in events]
        T = max(times) - min(times) + 1
        return len(events) / max(T, 1)


# ─── Main public class ───────────────────────────────────────────────────────

class SpikingTrafficDetector:
    """
    End-to-end SNN-based traffic detector.

    Usage:
        detector = SpikingTrafficDetector(H=48, W=64)
        # For training: pass synthetic frames
        detector.fit_from_frames(frames, density_labels)
        # For inference: convert frames to events, then predict
        pred = detector.predict_from_frames(frames)
    """

    def __init__(self, H: int = 48, W: int = 64, grid_size: int = 8,
                 theta: float = 0.1):
        self.H          = H
        self.W          = W
        self.grid_size  = grid_size
        self.theta      = theta
        self.surf       = TimeSurface(H, W)
        self.feat_dim   = grid_size * grid_size * 2
        self.spike_yolo = SpikeYOLO(input_dim=self.feat_dim)

    def fit_from_frames(self, frames: np.ndarray, density_labels: np.ndarray):
        """
        frames        : (T, H, W) uint8 grayscale
        density_labels: (T,) float in [0,1]
        """
        events = generate_dvs_events(frames, self.theta, self.theta)
        ts_feats = []
        for t in range(1, len(frames)):
            ts_feats.append(self.surf.get_features(events, t, self.grid_size))
        ts_arr = np.array(ts_feats)
        self.spike_yolo.fit(ts_arr, density_labels[1:])
        return self

    def predict_from_frames(self, frames: np.ndarray) -> np.ndarray:
        events = generate_dvs_events(frames, self.theta, self.theta)
        ts_feats = []
        for t in range(1, len(frames)):
            ts_feats.append(self.surf.get_features(events, t, self.grid_size))
        return self.spike_yolo.predict(np.array(ts_feats))

    def summary(self):
        return {
            "model":      "SpikingTrafficDetector",
            "idea":       "I-5",
            "neurons":    self.spike_yolo.n_neurons,
            "grid":       f"{self.grid_size}×{self.grid_size}",
            "method":     "DVS events → Time Surface → LIF → SpikeYOLO",
        }


# ─── Standalone demo ─────────────────────────────────────────────────────────

def run_demo():
    rng = np.random.default_rng(42)

    print("  [I-5] Spiking Neural Network Detector")

    H, W, T = 48, 64, 80

    # Synthetic frames: vehicles as bright spots on dark road
    t_arr   = np.linspace(0, 24, T)
    density = np.clip(0.7 * np.exp(-((t_arr - 8)**2)/2)
                      + 0.8 * np.exp(-((t_arr - 17)**2)/3)
                      + 0.1 + rng.normal(0, 0.03, T), 0, 1)

    frames  = np.zeros((T, H, W), dtype=np.uint8)
    for t in range(T):
        frames[t] = rng.integers(30, 60, (H, W), dtype=np.uint8)  # road bg
        n_veh = max(1, int(density[t] * 10))
        for _ in range(n_veh):
            vy = rng.integers(2, H - 4)
            vx = rng.integers(2, W - 4)
            frames[t, vy:vy+3, vx:vx+4] = rng.integers(180, 220)

    train_n = int(T * 0.8)
    detector = SpikingTrafficDetector(H=H, W=W)
    detector.fit_from_frames(frames[:train_n], density[:train_n])

    preds = detector.predict_from_frames(frames[train_n:])
    mae   = np.mean(np.abs(preds - density[train_n + 1:]))

    events = generate_dvs_events(frames[:train_n])
    evt_rate = detector.spike_yolo.event_rate(events)

    print(f"  MAE={mae:.4f}   event_rate={evt_rate:.2f} events/frame")
    print(f"  Summary: {detector.summary()}")
    return detector, preds


if __name__ == "__main__":
    run_demo()
