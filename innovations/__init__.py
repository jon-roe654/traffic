"""
ATIS-XAI Innovations Package
=============================
10 novel research ideas extending the base ATIS-XAI framework.

Ideas:
  I-1  : Physics-Constrained Neural ODE + LWR PDE
  I-2  : TDA + Persistent Homology GNN
  I-3  : Aerial Shadow-Based Occluded Vehicle Reconstruction
  I-4  : Causal Discovery + DAG-GNN (NOTEARS)
  I-5  : Spiking Neural Network Event-Driven UAV Detector
  I-6  : Quantum-Inspired Superposition Vehicle Tracker
  I-7  : Riemannian Manifold Traffic State Predictor
  I-8  : Information-Theoretic Road Capacity Saturation Monitor
  I-9  : Domain-Adversarial Meta-Learning (MAML + GRL)
  I-10 : Score-Based SDE Trajectory Simulator

Recommended integration into ATIS-XAI: I-3 + I-6 + I-8
(shadow reconstruction → quantum tracking → info-theoretic features)

All modules run without GPU using numpy / scipy / scikit-learn only.
"""

from .i1_neural_ode          import PhysicsNeuralODE
from .i2_tda_gnn             import TDATrafficAnalyzer
from .i3_shadow_reconstruction import ShadowVehicleReconstructor
from .i4_causal_discovery    import CausalTrafficDiscovery
from .i5_spiking_nn          import SpikingTrafficDetector
from .i6_quantum_tracker     import QuantumVehicleTracker
from .i7_riemannian          import RiemannianTrafficPredictor
from .i8_info_theoretic      import InfoTheoreticMonitor
from .i9_da_maml             import DomainAdversarialMAML
from .i10_sde_diffusion      import SDETrajectorySimulator

__all__ = [
    "PhysicsNeuralODE",
    "TDATrafficAnalyzer",
    "ShadowVehicleReconstructor",
    "CausalTrafficDiscovery",
    "SpikingTrafficDetector",
    "QuantumVehicleTracker",
    "RiemannianTrafficPredictor",
    "InfoTheoreticMonitor",
    "DomainAdversarialMAML",
    "SDETrajectorySimulator",
]
