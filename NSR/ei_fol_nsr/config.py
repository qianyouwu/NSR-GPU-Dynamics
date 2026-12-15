"""Configuration dataclasses for EI-NSR and Zero-Shot NSR-FOL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping


@dataclass
class EIFOLConfig:
    """Biophysical E/I dendritic integration, inhibitory interneuron, and FOL parameters."""

    # --- Pillar 1: Dendritic Shunting (Noisy-OR) & Presynaptic Divisive Normalization ---
    beta_1hop: float = 0.88
    beta_2hop: float = 0.90
    beta_3hop: float = 0.85
    beta_conj: float = 0.85

    # Presynaptic fan-out divisive normalization: 1 / (1 + deg_gamma * (deg - 1))^rho
    deg_gamma: float = 1.0
    deg_rho_1hop: float = 0.0   # 1-hop equivalent relations usually do not need fanout damping
    deg_rho_2hop_1: float = 0.5 # head -> mid hop exponent
    deg_rho_2hop_2: float = 0.5 # mid -> tail hub exponent
    deg_rho_3hop: float = 0.5

    # Per-rule conductance saturation in 2-hop CUDA kernel:
    # 0 = per-path Noisy-OR, 1 = per-rule clamp(1.0), 2 = per-rule Michaelis-Menten p/(kappa+p)
    per_rule_sat_mode: int = 1
    mm_kappa: float = 0.5

    # Compartmental Carandini-Heeger divisive normalization: phi / (sigma_L + max_t phi)
    use_compartment_norm: bool = True
    sigma_1hop: float = 0.05
    sigma_conj: float = 0.15
    sigma_2hop: float = 0.50
    sigma_3hop: float = 0.50
    sigma_ca3: float = 0.15

    # Somatic compartment gains (proximal 1-hop basal outranks distal multi-hop apical tuft)
    w_1hop: float = 1.50
    w_conj: float = 0.50
    w_2hop: float = 0.80
    w_3hop: float = 0.45
    w_ca3: float = 0.00  # Off by default (Pure Path + E/I mode); set >0 in CA3 ablation!
    ca3_max_fanout: int = 128

    # --- Pillar 2a: Parallel Conjunctive Dendritic Rules L_C^AND ---
    enable_conjunctive: bool = True
    conj_min_support: int = 5
    conj_min_conf: float = 0.25
    conj_min_lift: float = 0.03
    conj_laplace: float = 1.0
    conj_max_per_rk: int = 64
    conj_max_rels_per_pair: int = 32

    # --- Pillar 2b: Anti-Hebbian Mutual-Exclusion Interneurons W_RR^- ---
    enable_anti_hebbian: bool = True
    excl_min_expected: float = 5.0
    excl_max_ratio: float = 0.01        # Strict zero/near-zero co-occurrence for clean inference
    excl_audit_max_ratio: float = 0.18  # Corruption-tolerant margin during contradiction auditing
    excl_strength_lambda: float = 1.50
    excl_min_weight: float = 0.25

    # --- Pillar 2c: Top-Down Target-Range Inhibitory Interneurons L_I^range ---
    enable_range_gate: bool = True
    range_lambda: float = 0.65   # Strength of somatic type gating in [0, 1]
    range_gamma: float = 1.0     # Sharpness exponent on cosine similarity
    range_adaptive_specificity: bool = True  # Auto-modulate by relation type specificity!

    # --- Pillar 3: E/I Predictive-Coding Contradiction & Corruption Audit ---
    audit_w_inh: float = 2.0
    audit_w_type: float = 1.0
    audit_w_supp: float = 1.2
    audit_supp_kappa: float = 2.0

    # --- Pillar 4: Zero-Shot First-Order Logical Query Engine (NSR-FOL) ---
    fol_frontier_beam: int = 32       # Working-memory frontier cap for deductive expansion
    fol_obs_frontier_cap: int = 512   # Cap on observed entities kept per intermediate wave
    fol_ded_topk: int = 128           # Top-K deductive targets kept per frontier entity
    fol_ded_scale: float = 0.85       # Relative gain of deductive links vs observed links (1.0)
    fol_cal_tau: float = 1.0          # Calibration temperature for deductive wave probability
    fol_tonic_eps: float = 1e-3       # Biophysical tonic conductance floor for soft-AND
    fol_neg_gamma: float = 0.96       # GABAergic shunting inhibition gain for NOT
    fol_exist_mode: str = "max"       # "max" | "noisy_or" existential aggregation
    fol_union_mode: str = "max"       # "max" | "noisy_or" disjunction aggregation
    fol_use_range_prior_floor: float = 0.0  # Optional weak range-type tie-break for 0-coverage entities

    # GPU arena sizing
    ht_cap: int = 8192

    def to_dict(self) -> Dict[str, int | float | bool | str]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: Mapping[str, int | float | bool | str]) -> "EIFOLConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
