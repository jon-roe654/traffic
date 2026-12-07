"""
ATIS-XAI — Run All 10 Innovations Demo
========================================
Executes all 10 novel research ideas from
"Innovative_Ideas_Aerial_Traffic_Prediction.pdf"
with synthetic data (no GPU, no real dataset required).

Run:
    cd traffic/
    python innovations/run_all_innovations.py

Output:
    results/figures/innovations/  — one figure per idea (10 PNGs)
    results/tables/innovations_results.csv
"""

import sys, os, warnings, csv, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── output dirs ────────────────────────────────────────────────────────────
for d in ("results/figures/innovations", "results/tables"):
    Path(d).mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)

SEPARATOR = "=" * 70

print(SEPARATOR)
print("  ATIS-XAI  ·  10 Innovative Research Ideas  ·  Full Demo")
print(SEPARATOR)
t_start = time.time()

results_log = []


# ════════════════════════════════════════════════════════════════════════
# SHARED SYNTHETIC DATASET
# ════════════════════════════════════════════════════════════════════════
T, D = 200, 16
t_arr   = np.linspace(0, 24, T)
density = np.clip(
    0.7 * np.exp(-((t_arr - 8) ** 2) / 2)
    + 0.8 * np.exp(-((t_arr - 17) ** 2) / 3)
    + 0.1 + RNG.normal(0, 0.03, T), 0, 1
).astype(np.float32)

X_feat = RNG.normal(0, 1, (T, D)).astype(np.float32)
for i in range(6):
    X_feat[:, i] += density * (1.5 - i * 0.15)

TRAIN_N = int(T * 0.75)
X_train, X_test = X_feat[:TRAIN_N], X_feat[TRAIN_N:]
y_train, y_test = density[:TRAIN_N], density[TRAIN_N:]


# ════════════════════════════════════════════════════════════════════════
# I-1: Physics-Constrained Neural ODE
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-1  │  Physics-Constrained Neural ODE + LWR PDE")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i1_neural_ode import PhysicsNeuralODE

model_i1 = PhysicsNeuralODE(input_dim=D//2, hidden_dim=12, lambda_phys=0.3)
model_i1.fit(X_train[:, :D//2], y_train, n_iter=3, batch_size=64)
preds_i1 = model_i1.predict(X_test[:, :D//2])
mae_i1   = float(np.mean(np.abs(preds_i1 - y_test)))
phys_res  = model_i1.physics_residual(density.reshape(-1, 5)[:30])

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(y_test,   label="Ground Truth", color="steelblue", linewidth=2)
ax.plot(preds_i1, label="Neural ODE",   color="orangered", linewidth=1.5, linestyle="--")
ax.fill_between(range(len(y_test)), preds_i1 - 0.05, preds_i1 + 0.05, alpha=0.2, color="orangered")
ax.set_title(f"I-1: Physics-Constrained Neural ODE  |  MAE={mae_i1:.4f}  LWR residual={phys_res:.6f}", fontsize=11)
ax.set_xlabel("Timestep"); ax.set_ylabel("Density"); ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/innovations/i1_neural_ode.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i1 = time.time() - t0
results_log.append({"Idea": "I-1", "Model": "PhysicsNeuralODE", "MAE": f"{mae_i1:.4f}",
                    "Extra": f"LWR_residual={phys_res:.6f}", "Time_s": f"{elapsed_i1:.1f}"})
print(f"  ✓  MAE={mae_i1:.4f}   LWR residual={phys_res:.6f}   [{elapsed_i1:.1f}s]")
print(f"  ✓  results/figures/innovations/i1_neural_ode.png")


# ════════════════════════════════════════════════════════════════════════
# I-2: TDA + Persistent Homology GNN
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-2  │  TDA + Persistent Homology GNN")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i2_tda_gnn import TDATrafficAnalyzer, TDAFeatureExtractor

# Use fewer frames + lower resolution for TDA (O(N²) complexity per frame)
T_TDA = min(80, T)
tda_extractor = TDAFeatureExtractor(resolution=6, max_radius=300.0)
topo_feats = []
for t_idx in range(T_TDA):
    n_veh = max(1, int(density[t_idx] * 12))   # fewer points for speed
    pos   = RNG.uniform(0, 640, (n_veh, 2))
    topo_feats.append(tda_extractor.extract(pos))

topo_arr   = np.array(topo_feats)
TRAIN_TDA  = int(T_TDA * 0.75)
topo_train = topo_arr[:TRAIN_TDA]
topo_test  = topo_arr[TRAIN_TDA:]
X_tda_tr   = X_feat[:TRAIN_TDA]
X_tda_te   = X_feat[TRAIN_TDA:T_TDA]
y_tda_tr   = density[:TRAIN_TDA]
y_tda_te   = density[TRAIN_TDA:T_TDA]

analyzer = TDATrafficAnalyzer()
analyzer.fit(topo_train, X_tda_tr, y_tda_tr)
preds_i2 = analyzer.predict(topo_test, X_tda_te)
mae_i2   = float(np.mean(np.abs(preds_i2 - y_tda_te)))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(y_tda_te,  label="Truth", color="steelblue", linewidth=2)
axes[0].plot(preds_i2, label="Topo-GAT", color="purple", linewidth=1.5, linestyle="--")
axes[0].set_title(f"I-2: TDA + GNN  |  MAE={mae_i2:.4f}")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].imshow(topo_arr[:, :36].reshape(T_TDA, 6, 6).mean(axis=0),
               aspect="auto", cmap="magma", origin="lower")
axes[1].set_title("Mean Persistence Image (H0) over Time"); axes[1].axis("off")
plt.tight_layout()
plt.savefig("results/figures/innovations/i2_tda_gnn.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i2 = time.time() - t0
results_log.append({"Idea": "I-2", "Model": "TDA+GNN", "MAE": f"{mae_i2:.4f}",
                    "Extra": f"topo_dim={tda_extractor.n_features}", "Time_s": f"{elapsed_i2:.1f}"})
print(f"  ✓  MAE={mae_i2:.4f}   topo_dim={tda_extractor.n_features}   [{elapsed_i2:.1f}s]")
print(f"  ✓  results/figures/innovations/i2_tda_gnn.png")


# ════════════════════════════════════════════════════════════════════════
# I-3: Shadow-Based Occluded Vehicle Reconstruction
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-3  │  Shadow-Based Vehicle Reconstruction")
print(f"{'─'*70}")
t0 = time.time()

import cv2
from innovations.i3_shadow_reconstruction import ShadowVehicleReconstructor

reconstructor = ShadowVehicleReconstructor(hour=10.0)

n_reconstructed_list = []
augmented_densities  = []

for t_idx in range(min(40, T)):
    H_img, W_img = 240, 320
    img = np.full((H_img, W_img, 3), 115, dtype=np.uint8)
    cv2.line(img, (0, H_img//2), (W_img, H_img//2), (65, 65, 65), 15)
    noise = RNG.integers(-10, 10, img.shape, dtype=np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    n_shadows = max(0, int(density[t_idx] * 5 - 2))
    for _ in range(n_shadows):
        sx = int(RNG.integers(20, W_img - 30))
        sy = int(RNG.integers(20, H_img - 20))
        cv2.ellipse(img, (sx, sy), (20, 6), 30, 0, 360, (45, 45, 45), -1)

    visible_n = max(1, int(density[t_idx] * 8))
    result    = reconstructor.process_frame(img, visible_count=visible_n)
    n_reconstructed_list.append(result["n_reconstructed"])
    aug_d = reconstructor.augmented_density(density[t_idx], max_veh=12.0)
    augmented_densities.append(aug_d)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
x_axis = range(len(augmented_densities))
axes[0].plot(density[:len(augmented_densities)], label="Visible only", color="steelblue", linewidth=2)
axes[0].plot(augmented_densities, label="+ Shadow reconstruction", color="darkorange", linewidth=1.5, linestyle="--")
axes[0].set_title(f"I-3: Shadow Reconstruction  |  α={reconstructor.alpha:.2f}rad  β={reconstructor.beta:.2f}rad")
axes[0].legend(); axes[0].grid(True, alpha=0.3); axes[0].set_xlabel("Frame")

axes[1].bar(x_axis, n_reconstructed_list, color="tomato", alpha=0.7)
axes[1].set_title("Reconstructed Vehicles per Frame"); axes[1].set_xlabel("Frame")
axes[1].set_ylabel("Count"); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/innovations/i3_shadow.png", dpi=150, bbox_inches="tight")
plt.close()

mean_rec = float(np.mean(n_reconstructed_list))
elapsed_i3 = time.time() - t0
results_log.append({"Idea": "I-3", "Model": "ShadowReconstructor", "MAE": "—",
                    "Extra": f"mean_reconstructed={mean_rec:.2f}", "Time_s": f"{elapsed_i3:.1f}"})
print(f"  ✓  Mean reconstructed vehicles/frame={mean_rec:.2f}   [{elapsed_i3:.1f}s]")
print(f"  ✓  results/figures/innovations/i3_shadow.png")


# ════════════════════════════════════════════════════════════════════════
# I-4: Causal Discovery + DAG-GNN
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-4  │  Causal Discovery + NOTEARS + Counterfactual")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i4_causal_discovery import CausalTrafficDiscovery

n_zones = 5
z0 = density
z1 = np.clip(0.6 * z0 + RNG.normal(0, 0.04, T), 0, 1)
z2 = np.clip(0.5 * z0 + 0.3 * z1 + RNG.normal(0, 0.04, T), 0, 1)
z3 = np.clip(RNG.uniform(0.1, 0.4, T) + RNG.normal(0, 0.04, T), 0, 1)
z4 = np.clip(0.4 * z2 + 0.3 * z3 + RNG.normal(0, 0.04, T), 0, 1)
X_zones = np.stack([z0, z1, z2, z3, z4], axis=1)
y_zones = np.clip((z1 + z2 + z4) / 3, 0, 1)

causal_model = CausalTrafficDiscovery(n_zones=n_zones, lambda1=0.05)
causal_model.fit(X_zones[:TRAIN_N], y_zones[:TRAIN_N])
preds_i4 = causal_model.predict(X_zones[TRAIN_N:])
mae_i4   = float(np.mean(np.abs(preds_i4 - y_zones[TRAIN_N:])))

cf = causal_model.counterfactual(X_zones[TRAIN_N:], zone_idx=0, intervention_value=0.0)
dag = causal_model.causal_graph()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(y_zones[TRAIN_N:], label="Truth", color="steelblue", linewidth=2)
axes[0].plot(preds_i4, label="Causal Predictor", color="green", linewidth=1.5, linestyle="--")
axes[0].set_title(f"I-4: Causal Traffic  |  MAE={mae_i4:.4f}  ATE(close z0)={cf['ATE']:+.4f}")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

im = axes[1].imshow(np.abs(dag), cmap="Blues", vmin=0)
axes[1].set_title("Learnt Causal DAG (NOTEARS)")
axes[1].set_xticks(range(n_zones)); axes[1].set_yticks(range(n_zones))
axes[1].set_xticklabels([f"z{i}" for i in range(n_zones)])
axes[1].set_yticklabels([f"z{i}" for i in range(n_zones)])
for i in range(n_zones):
    for j in range(n_zones):
        if abs(dag[i,j]) > 0.01:
            axes[1].text(j, i, f"{dag[i,j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.savefig("results/figures/innovations/i4_causal.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i4 = time.time() - t0
results_log.append({"Idea": "I-4", "Model": "NOTEARS+CausalTransformer", "MAE": f"{mae_i4:.4f}",
                    "Extra": f"ATE={cf['ATE']:+.4f}", "Time_s": f"{elapsed_i4:.1f}"})
print(f"  ✓  MAE={mae_i4:.4f}   ATE(close_z0)={cf['ATE']:+.4f}   [{elapsed_i4:.1f}s]")
print(f"  ✓  results/figures/innovations/i4_causal.png")


# ════════════════════════════════════════════════════════════════════════
# I-5: Spiking Neural Network Detector
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-5  │  Spiking Neural Network (LIF) Event-Driven Detector")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i5_spiking_nn import SpikingTrafficDetector, generate_dvs_events

H_f, W_f, T_f = 32, 48, 60
t_f = np.linspace(0, 24, T_f)
density_f = np.clip(0.7*np.exp(-((t_f-8)**2)/2) + 0.8*np.exp(-((t_f-17)**2)/3)
                    + 0.1 + RNG.normal(0,0.03,T_f), 0, 1)

frames = np.zeros((T_f, H_f, W_f), dtype=np.uint8)
for t_idx in range(T_f):
    frames[t_idx] = RNG.integers(30, 60, (H_f, W_f), dtype=np.uint8)
    n_veh = max(1, int(density_f[t_idx] * 10))
    for _ in range(n_veh):
        vy = int(RNG.integers(2, H_f-4))
        vx = int(RNG.integers(2, W_f-4))
        frames[t_idx, vy:vy+3, vx:vx+4] = RNG.integers(160, 220)

train_f = int(T_f * 0.8)
snn_detector = SpikingTrafficDetector(H=H_f, W=W_f)
snn_detector.fit_from_frames(frames[:train_f], density_f[:train_f])
preds_i5 = snn_detector.predict_from_frames(frames[train_f:])
mae_i5   = float(np.mean(np.abs(preds_i5 - density_f[train_f+1:])))

# Event count per frame
events   = generate_dvs_events(frames[:train_f])
evt_per_frame = len(events) / max(train_f, 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(density_f[train_f+1:], label="Truth", color="steelblue", linewidth=2)
axes[0].plot(preds_i5, label="SNN/SpikeYOLO", color="crimson", linewidth=1.5, linestyle="--")
axes[0].set_title(f"I-5: SNN Detector  |  MAE={mae_i5:.4f}  Events/frame={evt_per_frame:.1f}")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

# Show a frame and its LIF activity
sample_frame = frames[20]
axes[1].imshow(sample_frame, cmap="gray", aspect="auto")
axes[1].set_title(f"Sample Frame (t=20)  density={density_f[20]:.3f}")
axes[1].axis("off")
plt.tight_layout()
plt.savefig("results/figures/innovations/i5_snn.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i5 = time.time() - t0
results_log.append({"Idea": "I-5", "Model": "SpikeYOLO", "MAE": f"{mae_i5:.4f}",
                    "Extra": f"events/frame={evt_per_frame:.1f}", "Time_s": f"{elapsed_i5:.1f}"})
print(f"  ✓  MAE={mae_i5:.4f}   events/frame={evt_per_frame:.1f}   [{elapsed_i5:.1f}s]")
print(f"  ✓  results/figures/innovations/i5_snn.png")


# ════════════════════════════════════════════════════════════════════════
# I-6: Quantum-Inspired Vehicle Tracker
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-6  │  Quantum-Inspired Superposition Tracker")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i6_quantum_tracker import QuantumVehicleTracker

tracker = QuantumVehicleTracker(K=4, gate_sigma=60.0, frame_W=640, frame_H=480)
soft_densities = []
entropies      = []
T_q = min(50, T)

for t_idx in range(T_q):
    n_veh = max(1, int(density[t_idx] * 12))
    if RNG.random() < 0.2:
        n_veh = max(1, n_veh - 1)
    dets = [(float(RNG.uniform(20, 620)), float(RNG.uniform(20, 460)))
            for _ in range(n_veh)]
    result = tracker.update(dets)
    soft_densities.append(tracker.normalised_density(max_vehicles=12))
    entropies.append(result["mean_entropy"])

soft_arr = np.array(soft_densities)
mae_i6   = float(np.mean(np.abs(soft_arr - density[:T_q])))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(density[:T_q], label="Ground Truth", color="steelblue", linewidth=2)
axes[0].plot(soft_arr,      label="Quantum soft density", color="violet", linewidth=1.5, linestyle="--")
axes[0].set_title(f"I-6: Quantum Tracker  |  MAE={mae_i6:.4f}  Tracks={result['active_tracks']}")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(entropies, color="darkorange", linewidth=1.5)
axes[1].axhline(y=0.3, color="red", linestyle="--", linewidth=1, label="Collapse threshold (0.3 bits)")
axes[1].set_title("Mean Track Entropy Over Time"); axes[1].set_ylabel("Entropy (bits)")
axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/innovations/i6_quantum.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i6 = time.time() - t0
results_log.append({"Idea": "I-6", "Model": "QuantumTracker", "MAE": f"{mae_i6:.4f}",
                    "Extra": f"active_tracks={result['active_tracks']}", "Time_s": f"{elapsed_i6:.1f}"})
print(f"  ✓  MAE={mae_i6:.4f}   active_tracks={result['active_tracks']}   [{elapsed_i6:.1f}s]")
print(f"  ✓  results/figures/innovations/i6_quantum.png")


# ════════════════════════════════════════════════════════════════════════
# I-7: Riemannian Manifold Predictor
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-7  │  Riemannian Manifold Traffic Predictor (SPD-Net)")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i7_riemannian import RiemannianTrafficPredictor

d_spd = 4    # smaller SPD matrix for speed
riem_model = RiemannianTrafficPredictor(d=d_spd, window=5)
spd_matrices = []
for t_idx in range(T):
    K_obs = 8
    feats_t = RNG.normal(0, 1, (K_obs, d_spd)).astype(float)
    for i in range(3):
        feats_t[:, i] += density[t_idx] * 2.0
    S = riem_model.build_spd(feats_t)
    spd_matrices.append(S)

riem_model.fit(spd_matrices[:TRAIN_N], density[:TRAIN_N])
preds_i7 = riem_model.predict(spd_matrices[TRAIN_N:])
min_len  = min(len(preds_i7), len(density[TRAIN_N:]))
mae_i7   = float(np.mean(np.abs(preds_i7[:min_len] - density[TRAIN_N:TRAIN_N+min_len])))

geo_dist = riem_model.geodesic_distance(spd_matrices[0], spd_matrices[TRAIN_N])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
y_ref = density[TRAIN_N:TRAIN_N + min_len]
axes[0].plot(y_ref,          label="Truth",   color="steelblue", linewidth=2)
axes[0].plot(preds_i7[:min_len], label="SPD-Net", color="teal",   linewidth=1.5, linestyle="--")
axes[0].set_title(f"I-7: Riemannian  |  MAE={mae_i7:.4f}  d_R(t0,t_test)={geo_dist:.4f}")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

# Visualise SPD matrix at peak traffic
peak_idx = int(np.argmax(density[:TRAIN_N]))
im = axes[1].imshow(spd_matrices[peak_idx], cmap="RdBu_r", aspect="auto")
axes[1].set_title(f"SPD Matrix at Peak Traffic (t={peak_idx})")
plt.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.savefig("results/figures/innovations/i7_riemannian.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i7 = time.time() - t0
results_log.append({"Idea": "I-7", "Model": "RiemannianSPDNet", "MAE": f"{mae_i7:.4f}",
                    "Extra": f"geodesic_dist={geo_dist:.4f}", "Time_s": f"{elapsed_i7:.1f}"})
print(f"  ✓  MAE={mae_i7:.4f}   geodesic_dist={geo_dist:.4f}   [{elapsed_i7:.1f}s]")
print(f"  ✓  results/figures/innovations/i7_riemannian.png")


# ════════════════════════════════════════════════════════════════════════
# I-8: Information-Theoretic Saturation Monitor
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-8  │  Information-Theoretic Road Capacity Monitor")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i8_info_theoretic import InfoTheoreticMonitor, shannon_capacity, saturation_index

n_zones = 5
z_dens  = np.zeros((T, n_zones))
z_dens[:, 0] = density
for z in range(1, n_zones):
    z_dens[:, z] = np.clip(0.7 * z_dens[:, z-1] + RNG.normal(0, 0.04, T), 0, 1)

monitor = InfoTheoreticMonitor(n_zones=n_zones)
all_it_feats = []
for t_idx in range(T):
    feats = monitor.update(z_dens[t_idx])
    all_it_feats.append(feats)
all_it_feats = np.array(all_it_feats)

ib_stats = monitor.get_ib_stats(density, window=5)

# Capacities over time for zone 0
capacities = [shannon_capacity(float(d), lanes=2) for d in z_dens[:, 0]]
sat_idx    = all_it_feats[:, 0]   # SI for zone 0

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(density, label="Density z0", color="steelblue", linewidth=2)
axes[0].plot(sat_idx, label="Saturation Index", color="red", linewidth=1.5, linestyle="--")
axes[0].set_title("I-8: Saturation Index vs Density"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(capacities, color="green", linewidth=2)
axes[1].set_title(f"Shannon Capacity (zone 0)\nIB: MI(Z;Y)={ib_stats.get('MI(Z;Y)',0):.4f}")
axes[1].set_ylabel("veh/min"); axes[1].grid(True, alpha=0.3)

# MI heatmap (spillback graph)
mi_mat = monitor.spillback_graph(monitor._history)
im = axes[2].imshow(mi_mat, cmap="hot", aspect="auto", vmin=0)
axes[2].set_title("Spillback MI Graph (zone × zone)")
axes[2].set_xticks(range(n_zones)); axes[2].set_yticks(range(n_zones))
plt.colorbar(im, ax=axes[2])
plt.tight_layout()
plt.savefig("results/figures/innovations/i8_info_theoretic.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i8 = time.time() - t0
results_log.append({"Idea": "I-8", "Model": "InfoTheoreticMonitor", "MAE": "—",
                    "Extra": f"IB_loss={ib_stats.get('IB_loss',0):.4f}  n_feats={all_it_feats.shape[1]}",
                    "Time_s": f"{elapsed_i8:.1f}"})
print(f"  ✓  n_features={all_it_feats.shape[1]}  IB_loss={ib_stats.get('IB_loss',0):.4f}   [{elapsed_i8:.1f}s]")
print(f"  ✓  results/figures/innovations/i8_info_theoretic.png")


# ════════════════════════════════════════════════════════════════════════
# I-9: Domain-Adversarial Meta-Learning
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-9  │  DA-MAML Cross-City Zero-Shot Transfer")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i9_da_maml import DomainAdversarialMAML, generate_city_traffic

da_maml = DomainAdversarialMAML(n_source_cities=3, k_shot=5, lambda_d=1.0)
da_maml.fit(n_episodes=15)
results_i9 = da_maml.evaluate_transfer(target_city_id=3)

# Plot per-city patterns
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for city_id in range(4):
    city = generate_city_traffic(city_id=city_id, n_frames=80)
    lbl  = f"City {city_id}" + (" (target)" if city_id == 3 else " (source)")
    axes[0].plot(city["density"], label=lbl, linewidth=1.5)
axes[0].set_title("I-9: Multi-City Traffic Patterns"); axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3)

target_city = generate_city_traffic(city_id=3, n_frames=80)
zero_shot   = da_maml.maml.predict_zero_shot(target_city["features"])
axes[1].plot(target_city["density"],  label="Truth",       color="steelblue", linewidth=2)
axes[1].plot(zero_shot[:80], label=f"Zero-shot MAE={results_i9['zero_shot_MAE']:.4f}", color="red",  linewidth=1.5, linestyle="--")
axes[1].set_title(f"I-9: MAML Transfer  |  5-shot MAE={results_i9['few_shot_MAE']:.4f}  improvement={results_i9['improvement']:+.4f}")
axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/innovations/i9_maml.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i9 = time.time() - t0
results_log.append({"Idea": "I-9", "Model": "DA-MAML", "MAE": f"{results_i9['few_shot_MAE']:.4f}",
                    "Extra": f"zero_shot={results_i9['zero_shot_MAE']:.4f}  ATE={results_i9['improvement']:+.4f}",
                    "Time_s": f"{elapsed_i9:.1f}"})
print(f"  ✓  5-shot MAE={results_i9['few_shot_MAE']:.4f}   zero-shot MAE={results_i9['zero_shot_MAE']:.4f}   [{elapsed_i9:.1f}s]")
print(f"  ✓  results/figures/innovations/i9_maml.png")


# ════════════════════════════════════════════════════════════════════════
# I-10: Score-Based SDE Trajectory Simulator
# ════════════════════════════════════════════════════════════════════════
print(f"\n{'─'*70}")
print("  I-10 │  Score-Based SDE Probabilistic Forecaster")
print(f"{'─'*70}")
t0 = time.time()

from innovations.i10_sde_diffusion import SDETrajectorySimulator

sde_model = SDETrajectorySimulator(x_dim=D//2, n_samples=8)
sde_model.fit(X_train[:, :D//2], y_train)
dist_i10 = sde_model.forecast(X_test[:, :D//2])

mae_i10  = float(np.mean(np.abs(dist_i10["mean_pred"] - y_test)))
ci_width = float((dist_i10["ci_90"][1] - dist_i10["ci_90"][0]).mean())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
x_ax = range(len(y_test))
axes[0].fill_between(x_ax, dist_i10["ci_90"][0], dist_i10["ci_90"][1],
                     alpha=0.25, color="orange", label="90% CI")
axes[0].plot(y_test,                  label="Truth",         color="steelblue", linewidth=2)
axes[0].plot(dist_i10["mean_pred"],   label="SDE mean pred", color="orange", linewidth=1.5, linestyle="--")
axes[0].plot(dist_i10["sample_mean"], label="Ensemble mean", color="red", linewidth=1.0, alpha=0.7)
axes[0].set_title(f"I-10: SDE Forecast  |  MAE={mae_i10:.4f}  90%CI_width={ci_width:.4f}")
axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

axes[1].plot(dist_i10["std"],       color="darkred",   linewidth=1.5, label="std")
axes[1].plot(dist_i10["skewness"],  color="darkgreen", linewidth=1.0, label="skewness", alpha=0.8)
axes[1].axhline(0, color="gray", linewidth=0.8, linestyle="--")
axes[1].set_title("SDE Forecast Uncertainty"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/innovations/i10_sde.png", dpi=150, bbox_inches="tight")
plt.close()

elapsed_i10 = time.time() - t0
results_log.append({"Idea": "I-10", "Model": "SDE+ScoreNet", "MAE": f"{mae_i10:.4f}",
                    "Extra": f"CI_width={ci_width:.4f}  n_samples=15",
                    "Time_s": f"{elapsed_i10:.1f}"})
print(f"  ✓  MAE={mae_i10:.4f}   90%CI_width={ci_width:.4f}   [{elapsed_i10:.1f}s]")
print(f"  ✓  results/figures/innovations/i10_sde.png")


# ════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ════════════════════════════════════════════════════════════════════════
total_time = time.time() - t_start

print(f"\n{SEPARATOR}")
print("  INNOVATIONS SUMMARY")
print(SEPARATOR)
print(f"  {'Idea':<6} {'Model':<28} {'MAE':<10} {'Notes':<35} {'Secs'}")
print(f"  {'─'*6} {'─'*28} {'─'*10} {'─'*35} {'─'*5}")
for r in results_log:
    print(f"  {r['Idea']:<6} {r['Model']:<28} {r['MAE']:<10} {r['Extra']:<35} {r['Time_s']}")
print(f"\n  Total time: {total_time:.1f}s")
print(SEPARATOR)

# Save CSV
csv_path = "results/tables/innovations_results.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["Idea", "Model", "MAE", "Extra", "Time_s"])
    writer.writeheader()
    writer.writerows(results_log)

print("\n  ✓  results/tables/innovations_results.csv")
print("\n  Output figures (10 PNGs) in: results/figures/innovations/")
print("  i1_neural_ode.png   i2_tda_gnn.png   i3_shadow.png")
print("  i4_causal.png       i5_snn.png        i6_quantum.png")
print("  i7_riemannian.png   i8_info_theoretic.png")
print("  i9_maml.png         i10_sde.png")
print("=" * 70)
