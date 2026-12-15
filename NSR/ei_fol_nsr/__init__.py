"""Excitatory-Inhibitory Dendritic Neural Structural Reasoner (EI-NSR) & Zero-Shot FOL Engine.

Extends the faithful GPU-accelerated Neural Structural Reasoner (NSR_Dynamic_Scalable) with:
  1. Biophysical Dendritic Shunting (Noisy-OR) + Presynaptic Hub Divisive Normalization
     and Carandini-Heeger Compartmental Divisive Normalization.
  2. Non-linear Parallel Conjunctive Dendritic Rules (L_C^AND: r_p(h,t) & r_q(h,t) => r_k(h,t)).
  3. Anti-Hebbian Mutual-Exclusion Interneurons (W_RR^-) and Top-Down Range/Type
     Inhibitory Interneurons (L_I^range).
  4. Leave-One-Out E/I Predictive-Coding Contradiction & Corruption Audit.
  5. Zero-Shot First-Order Logical Query Answering (NSR-FOL) across all 14 BetaE query
     types (1p..pni) with step-by-step auditable neural proof DAGs.
"""

from .config import EIFOLConfig
from .ei_nsr import EINSRModel
from .fol_engine import NSRFOLEngine, FOLProofNode

__all__ = ["EIFOLConfig", "EINSRModel", "NSRFOLEngine", "FOLProofNode"]
