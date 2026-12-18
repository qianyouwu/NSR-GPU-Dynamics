"""HPR — Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner.

A brain-inspired dual-stream structural reasoning architecture grounded in four
biophysical circuits:

  1. CA3 Dynamic Sparse Associative Memory (``ca3_memory.py``):
     O(1) online streaming episodic connectivity + local Hebbian/anti-Hebbian W_RR.
  2. CA1-EC Multi-Scale Predictive Cognitive Map (``ca1_ec_map.py``):
     Dorsal->Ventral discounted Successor Representation + Entorhinal spectral
     grid basis + closed-form/Sherman-Morrison O(d^2) streaming relation velocity
     operators T_r + zero-retraining inductive entity projection.
  3. PFC-Basal Ganglia Recursive Compositional Ripple (``pfc_bg_ripple.py``):
     Compact O(K^2) binary relation algebra C(r1, r2 -> r3) composed recursively
     to arbitrary depth L = 1..10+ via Striatal Go/NoGo backward goal gating and
     bidirectional Forward <-> Reverse Sharp-Wave Ripple (SWR) replay.
  4. Cortical Predictive-Coding Readout (``pc_cortex.py``):
     Zero-backprop local 3-factor prediction-error plasticity unifying continuous
     cognitive-map inference and discrete recursive ripple replay with native
     explaining-away and contradiction/hallucination detection.
"""

from .config import HPRConfig
from .faithful_dynamics import HPRFaithfulDynamics
from .model import HPRModel

__all__ = ["HPRConfig", "HPRModel", "HPRFaithfulDynamics"]
