"""Configuration dataclass for HPR (Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple


@dataclass
class HPRConfig:
    """Biophysical parameters for the 4-region HPR architecture."""

    # --- Subsystem 1: CA3 Dynamic Associative Memory ---
    wrr_min_conf: float = 0.05
    wrr_laplace: float = 1.0
    excl_min_expected: float = 5.0
    excl_max_ratio: float = 0.01
    excl_audit_max_ratio: float = 0.18
    excl_min_weight: float = 0.25

    # --- Subsystem 2: CA1-EC Multi-Scale Predictive Cognitive Map ---
    grid_dim: int = 192              # Entorhinal spectral grid dimension d (auto-clamped to N-2)
    grid_power_iters: int = 8        # Local Oja / randomized subspace power iterations
    grid_oversample: int = 24
    grid_gamma: float = 0.80         # Primary Successor Representation discount for Grid Basis
    sr_gammas: Tuple[float, ...] = (0.35, 0.72, 0.92)  # Dorsal -> Ventral hippocampal long axis
    velocity_ridge: float = 1.0      # Ridge regularization lambda for local closed-form T_r
    ca1_role_gammas: Tuple[float, ...] = (0.0, 0.50, 0.85)  # Multi-scale entity-ID-invariant role fields
    ca1_role_iters: int = 6          # Local Bellman/TD propagation steps for CA1 role field

    # --- Subsystem 3: PFC-Basal Ganglia Recursive Compositional Ripple ---
    comp_min_support: int = 3
    comp_min_hits: int = 2
    comp_min_conf: float = 0.04
    comp_laplace: float = 1.0
    comp_max_rules_per_out: int = 128
    comp_max_rules_per_pair: int = 8  # Top-k consequent relations per (r1, r2) pair for recursive chaining
    comp_mining_deg_cap: int = 64     # Hub fanout cap during fast binary algebra discovery
    ripple_max_hops: int = 3          # Default recursive tail-query ripple depth (set up to 10+ for CLUTRR!)
    ripple_beta: float = 0.90         # Biophysical Noisy-OR conductance gain
    ripple_deg_rho: float = 0.50      # Presynaptic hub divisive normalization exponent
    ripple_bg_top_rels: int = 48      # Striatal Go-gate cap on active relations per step
    ripple_frontier_cap: int = 256    # PFC working-memory frontier cap per query during deep recursion
    ripple_hop_decay: float = 0.80    # Geometric confidence attenuation per recursive step

    # --- Subsystem 4: Cortical Predictive-Coding Local Consolidation (Zero Backprop!) ---
    pc_epochs: int = 24               # Local 3-factor error consolidation passes (<0.03s on cached LOO features!)
    pc_lr: float = 0.45               # Local Hebbian error-modulated learning rate
    pc_homeo_reg: float = 0.05        # Homeostatic shrinkage toward biological prior weights
    pc_max_train_samples: int = 20000 # Subsample for fast <0.5s consolidation on huge graphs
    pc_n_hard_neg: int = 16           # Active hard-negative competitors per triple
    pc_batch_size: int = 128

    # Biological prior somatic gains over the 7 cortical channels:
    # [0: c_wrr, 1: c_rip2, 2: c_rip3+, 3: c_grid, 4: c_sr, 5: c_role, 6: c_inh]
    prior_weights: Tuple[float, ...] = (2.2, 1.8, 1.1, 1.2, 0.5, 0.8, -1.5)

    device: str = "cuda"

    def to_dict(self) -> Dict[str, object]:
        d: Dict[str, object] = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            d[k] = list(v) if isinstance(v, tuple) else v
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "HPRConfig":
        kw: Dict[str, object] = {}
        for k, v in d.items():
            if k in cls.__dataclass_fields__:
                if k in ("sr_gammas", "ca1_role_gammas", "prior_weights") and isinstance(v, list):
                    kw[k] = tuple(float(x) for x in v)
                else:
                    kw[k] = v
        return cls(**kw)
