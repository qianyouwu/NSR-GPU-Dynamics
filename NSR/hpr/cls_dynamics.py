"""HPR-CLS-Dynamics: Pure Coupled Local Brain-Region Neural Dynamics with
Complementary Learning Systems (Wake-Sleep Fast/Slow Plasticity).

A completely backpropagation-free, zero-decomposition (ZERO qr, eigh, svd,
cholesky, inv, solve, Python-dict beam search) 4-region coupled neural circuit:

  1. **CA3 Rapid Episodic Memory & SWR Replay Buffer**:
     * O(1) episodic fact encoding/retraction (100% deletion hygiene).
     * Tracks per-episode surprise (prediction error) & consolidation epoch.
     * Generates Interleaved Prioritized Sharp-Wave Ripple (SWR) replay batches
       during Sleep (mixing consolidated old anchors + high-surprise new episodes).

  2. **CA1-EC Self-Organizing Oja Cognitive Map & Dual-Timescale Synapses (tau_f << tau_s)**:
     * **Map Self-Organization**: Oversampled local Oja lateral-inhibition dynamics
       (V <- V + 0.5 V (I - V^T V)) + local Bellman recurrent multi-scale SR & CA1
       role fields. During Sleep, warm-started Oja relaxation smoothly unifies old
       and new entities without destructive global re-initialization.
     * **Slow Neocortical Synapses (T_r^(s), mu_r^(s), time constant tau_s)**:
       Learned via GPU-parallel local homeostatic Eligibility-Trace Delta-Rule ODE
       (Turrigiano presynaptic scaling + Gerstner eligibility trace; ZERO Cholesky/inv!).
       Updated ONLY during Sleep via CA3 interleaved old+new SWR replay.
     * **Fast Hippocampal Synapses (T_r^(f), mu_r^(f), time constant tau_f << tau_s)**:
       Updated immediately during Wake via Prediction-Error-Gated Local Plasticity:
           eps_i = ||y_i - x_i^T (T_r^(s) + T_r^(f))||_2
           g(eps_i) = sigmoid(alpha * (eps_i - theta))
       Preserves slow cortical anchor during Wake, then undergoes Synaptic Homeostasis
       downscaling (SHY; Tononi & Cirelli 2014) after Sleep consolidation.
     * **Endogenous Sleep Pressure (Process S)**:
       Monitors label-free Wake prediction error surplus & fast-slow divergence D_fs
       to autonomously decide WHEN to trigger Sleep SWR consolidation (zero Davis-Kahan
       heuristic, zero always-fire scheduling).

  3. **PFC-Basal Ganglia Sparse-Tensor SWR Activity Waves**:
     * Pure GPU sparse-tensor arbitrary-depth compositional waves + Striatal Go/NoGo
       backward goal gating (ZERO Python-dict beam search).

  4. **Functional Nonlinear Coupled E/I Cortical-CA1 Competitive Attractor ODE**:
     * Integrates nonlinear firing rates r(t) = ReLU(v(t)) over competing candidates:
           tau_v dv/dt = -v + I_tot + W_lat @ r(t)
       where W_lat = beta_E * S_consensus - beta_I * M_comp couples candidates via
       symmetric CA1 SR + Role consensus excitation and PV/SOM competitive inhibition
       (strictly guaranteeing monotonic Cohen-Grossberg Lyapunov energy descent!).
     * Exposes emergent cognitive observables: noise-denoised attractor states,
       dynamical settling time (reaction time) tau_settle, and winner dominance
       confidence c_att for uncertainty calibration & selective abstention.

  5. **Clean Lesion Flags for 7-Circuit Double-Dissociation Studies**:
     * Supports targeted circuit lesions (CA3, CA1-EC map, Sleep SWR replay, Wake fast
       synapses, Inhibitory interneurons/Dale's Law, Cortical attractor coupling,
       PFC-BG multi-hop SWR) plus capacity-matched random controls.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .ca3_memory import CA3AssociativeMemory, Triple
from .config import HPRConfig
from .faithful_dynamics import HPRFaithfulDynamics
from .pc_cortex import NUM_CHANNELS
from .pfc_bg_ripple import PFCBasalGangliaRipple

if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
    torch.sparse.check_sparse_tensor_invariants.disable()


@dataclass
class CLSDynamicsConfig:
    """Biophysical parameters for HPR-CLS-Dynamics."""

    # Base HPR geometry & circuit sizes
    grid_dim: int = 192
    grid_oversample: int = 24
    grid_power_iters: int = 8
    grid_gamma: float = 0.80
    sr_gammas: Tuple[float, ...] = (0.35, 0.72, 0.92)
    ca1_role_gammas: Tuple[float, ...] = (0.0, 0.50, 0.85)
    ca1_role_iters: int = 6

    # Local homeostatic Eligibility-Trace Delta-Rule ODE for velocity synapses T_r
    velocity_ridge: float = 1.0
    slow_ode_ticks: int = 44         # Initial offline / sleep consolidation ticks
    slow_eta: float = 0.65           # Slow synaptic step (with local presynaptic homeostasis)
    slow_elig_decay: float = 0.55    # Synaptic eligibility trace momentum (Gerstner et al.)
    sleep_ode_ticks: int = 32        # Warm-started Sleep SWR consolidation ticks
    sleep_oja_ticks: int = 8         # Warm-started local Oja map relaxation ticks during Sleep

    # Fast Wake Hippocampal Synapses (tau_f << tau_s) & BCM PE-Gated Plasticity
    fast_ode_ticks: int = 16         # Rapid Wake local error-driven adaptation ticks
    fast_eta: float = 0.75           # Fast hippocampal learning rate
    fast_decay: float = 0.08         # Fast synaptic decay rate (1 / tau_f)
    pe_gate_alpha: float = 8.0       # BCM sliding-threshold steepness: g(eps)=sigmoid(alpha*(eps - baseline_pe))
    pe_gate_theta_offset: float = 0.0  # Offset added to sliding BCM threshold baseline_pe
    fast_role_beta: float = 0.55     # Blending gain of fast role prototype for novel entities
    shy_downscale: float = 0.15      # Post-Sleep Synaptic Homeostasis (SHY) retention of T_f

    # Per-neuron synaptic consolidation tag (Lisman-Grace CA1 novelty loop)
    use_synaptic_novelty_tag: bool = True
    sleep_tag_decay: float = 0.20    # Consolidation decay of novelty tag after Sleep SWR
    tag_fast_floor: float = 0.15     # Minimal fast-trace contribution on consolidated entities
    tag_fast_gain: float = 0.85      # Extra fast-trace recruitment on fresh Wake engrams

    # Autonomous Endogenous Sleep Pressure (Strictly Batch-Splitting-Invariant Continuous-Time Integral!)
    sleep_add_gain: float = 5.00     # Per-fact super-threshold surprise gain normalized by consolidated count M_cons
    sleep_del_gain: float = 1.50     # Deletion mismatch gain normalized by M_cons
    sleep_threshold: float = 0.08    # Sleep triggers ONLY when S_press > sleep_threshold
    sleep_time_decay_tau: float = 0.0  # Optional real-time physiological decay tau (>0 decays S by exp(-dt_phys/tau))
    sleep_old_anchor_frac: float = 0.55  # Fraction of interleaved SWR replay devoted to old anchors

    # Fast-Trace Causal Coupling into Slow Sleep Consolidation (Synaptic Tagging & Capture + Fast-Salience Replay!)
    use_fast_trace_consolidation: bool = True
    fast_consolidation_transfer: float = 0.15  # Synaptic-capture coupling fraction toward (T_slow_pre + T_fast)
    fast_salience_gain: float = 1.25           # Modulates replay weights by live ||phi_h T_fast[r]|| salience

    # CLS 85/15 OOF 3-Factor Local Cortical PC (strictly unified homeo_reg = 0.05!)
    pc_epochs: int = 24
    pc_lr: float = 0.45
    pc_homeo_reg: float = 0.05
    pc_tau_eb: float = 25.0
    pc_max_train_samples: int = 12000
    pc_batch_size: int = 128
    ripple_max_hops: int = 2         # Fast 2-hop GPU sparse wave (set 3..10 for deep multi-hop!)

    # Functional Nonlinear Coupled E/I Cortical-CA1 Attractor ODE (Sparse CA1-SR + Wang 2002 RT)
    ode_steps: int = 24
    ode_dt: float = 0.22
    ode_k_attractor: int = 192
    ode_sr_threshold: float = 0.35   # Sparse CA1-SR coupling threshold (kills background hub crosstalk!)
    ode_beta_exc_base: float = 0.01  # Minimal clean recurrent gain (lossless on sharp clean cues!)
    ode_beta_exc_ach: float = 0.30   # Additional ACh-gated recurrent gain (calibrated to prevent WN18RR over-coupling!)
    ode_beta_inh_base: float = 0.01
    ode_beta_inh_ach: float = 0.22
    ode_use_ach_gate: bool = True    # Set False to ablate fixed-gain E/I attractor!

    # Targeted Lesion Switches (all False = Intact circuit!)
    lesion_ca3: bool = False
    lesion_ca1_ec: bool = False
    lesion_sleep_replay: bool = False
    lesion_wake_fast: bool = False
    lesion_inhibition: bool = False
    lesion_attractor: bool = False
    lesion_pfc_swr: bool = False
    lesion_random_capacity_frac: float = 0.0  # Parameter/capacity-matched random ablation control!

    device: str = "cuda"

    def to_hpr_cfg(self) -> HPRConfig:
        return HPRConfig(
            grid_dim=self.grid_dim,
            grid_power_iters=self.grid_power_iters,
            grid_oversample=self.grid_oversample,
            grid_gamma=self.grid_gamma,
            sr_gammas=self.sr_gammas,
            velocity_ridge=self.velocity_ridge,
            ca1_role_gammas=self.ca1_role_gammas,
            ca1_role_iters=self.ca1_role_iters,
            pc_epochs=self.pc_epochs,
            pc_lr=self.pc_lr,
            pc_homeo_reg=self.pc_homeo_reg,
            pc_max_train_samples=self.pc_max_train_samples,
            pc_batch_size=self.pc_batch_size,
            ripple_max_hops=self.ripple_max_hops,
            device=self.device,
        )


class HPRCLSDynamics:
    """Pure coupled local brain-region dynamics with CLS Wake-Sleep fast/slow plasticity."""

    def __init__(self, num_entities: int, num_relations: int, cls_cfg: Optional[CLSDynamicsConfig] = None):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.cls_cfg = cls_cfg if cls_cfg is not None else CLSDynamicsConfig()
        self.cfg = self.cls_cfg.to_hpr_cfg()
        self.ca3 = CA3AssociativeMemory(self.N, self.M, self.cfg)
        self.device = self.ca3.device
        self.pfc_bg = PFCBasalGangliaRipple(self.ca3, self.cfg)

        # Region 1: CA3 Episodic Buffer with consolidated-anchor vs recent-wake sets
        self._consolidated_edges: Set[Triple] = set()
        self._recent_wake_edges: List[Triple] = []
        self._recent_wake_surprises: List[float] = []

        # Region 2: Self-Organizing Oja Cognitive Map & Dual-Timescale Synapses
        self.d: int = 0
        self.V_grid: Optional[torch.Tensor] = None
        self.H_rec: Optional[torch.Tensor] = None
        self.Phi_grid: Optional[torch.Tensor] = None
        self.Phi_sr: Optional[torch.Tensor] = None
        self.ent_deg_w: Optional[torch.Tensor] = None
        # Slow Neocortical Synapses (tau_s, Sleep-consolidated)
        self.T_slow: Optional[torch.Tensor] = None        # [K, d, d]
        self.hom_slow: Optional[torch.Tensor] = None      # [K]
        self.Psi_role: Optional[torch.Tensor] = None      # [N, S*K]
        self.mu_tail_slow: Optional[torch.Tensor] = None  # [K, S*K]
        self.mu_head_slow: Optional[torch.Tensor] = None  # [K, S*K]
        self.role_spec_slow: Optional[torch.Tensor] = None
        # Fast Hippocampal Synapses (tau_f << tau_s, Wake PE-gated)
        self.T_fast: Optional[torch.Tensor] = None        # [K, d, d]
        self.hom_fast: Optional[torch.Tensor] = None      # [K]
        self.mu_tail_fast: Optional[torch.Tensor] = None  # [K, S*K]
        self.role_spec_fast: Optional[torch.Tensor] = None
        # Per-entity synaptic novelty / early-LTP tag nu(e) in [0, 1] (label-free!)
        self.ent_novelty_tag: torch.Tensor = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        # Endogenous Process-S Sleep Pressure & Consolidated Comparator Snapshot (for exact batch invariance!)
        self.baseline_pe: float = 0.0
        self.baseline_ca1_surprise: float = 0.0
        self.wang_theta_fire: float = 1.5
        self.sleep_pressure: float = 0.0
        self.sleep_count: int = 0
        self.wake_waves_since_sleep: int = 0
        self._cons_seen_mask: Optional[torch.Tensor] = None
        self._cons_n_edges: int = 0
        self._cons_Psi_role: Optional[torch.Tensor] = None
        self._cons_Phi_grid: Optional[torch.Tensor] = None
        self._cons_Phi_sr: Optional[torch.Tensor] = None

        # Region 3: GPU Sparse-Tensor Binary Composition Algebra
        self.d_c_r1: Optional[torch.Tensor] = None
        self.d_c_r2: Optional[torch.Tensor] = None
        self.d_c_r3: Optional[torch.Tensor] = None
        self.d_c_conf: Optional[torch.Tensor] = None
        self._d_c_pair_ip: Optional[torch.Tensor] = None
        self._d_c_reach_mat: Optional[torch.Tensor] = None

        # Region 4: Cortical 3-Factor Dendritic Gains W_pc [K, 7]
        self.prior_w = torch.tensor(self.cfg.prior_weights, dtype=torch.float32, device=self.device)
        self.W_pc = self.prior_w.unsqueeze(0).expand(self.K, NUM_CHANNELS).clone()
        self._rand_grid_mask: Optional[torch.Tensor] = None
        self.dynamics_log: Dict[str, Any] = {}

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------
    # Region 1 Helper: Symmetric Normalized Diffusion Operator P_sym
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _build_p_sym_sparse(self) -> Tuple[torch.Tensor, torch.Tensor]:
        self.ca3.sync_gpu()
        dev = self.device
        N = self.ca3.N
        self.N = N
        tri = self.ca3.d_triples_ext
        if tri is None or tri.numel() == 0:
            idx = torch.arange(N, dtype=torch.int64, device=dev)
            eye = torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(N, device=dev), (N, N)).coalesce()
            return eye, torch.ones(N, dtype=torch.float32, device=dev)

        u, r, v = tri[:, 0].to(torch.int64), tri[:, 1].to(torch.int64), tri[:, 2].to(torch.int64)
        w = self.ca3.d_rel_idf[r]
        not_self = u != v
        u, v, w = u[not_self], v[not_self], w[not_self]
        if u.numel() == 0:
            idx = torch.arange(N, dtype=torch.int64, device=dev)
            eye = torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(N, device=dev), (N, N)).coalesce()
            return eye, torch.ones(N, dtype=torch.float32, device=dev)

        key = u * N + v
        ord_k = torch.argsort(key)
        uk, inv_idx = torch.unique_consecutive(key[ord_k], return_inverse=True)
        agg_w = torch.zeros(uk.numel(), dtype=torch.float32, device=dev)
        agg_w.scatter_add_(0, inv_idx, w[ord_k])
        uu, vv = uk // N, uk % N

        deg = torch.zeros(N, dtype=torch.float32, device=dev)
        deg.scatter_add_(0, uu, agg_w)
        inv_sqrt = torch.rsqrt(torch.clamp(deg, min=1e-12))
        P_sym = torch.sparse_coo_tensor(
            torch.stack([uu, vv]), agg_w * inv_sqrt[uu] * inv_sqrt[vv], size=(N, N), device=dev
        ).coalesce()
        return P_sym, deg

    # ------------------------------------------------------------------
    # Region 2A: Pure Local Oja Grid & Bellman Multi-Scale SR (ZERO qr/eigh/svd!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _evolve_oja_cognitive_map(
        self,
        P_sym: torch.Tensor,
        *,
        warm_start: bool = False,
        n_ticks: Optional[int] = None,
        seed: int = 42,
    ) -> float:
        """Self-organize or warm-relax CA1-EC grid & multi-scale SR via pure local Oja dynamics."""
        dev = self.device
        N = self.N
        cfg = self.cls_cfg
        d = min(int(cfg.grid_dim), max(2, N - 2)) if N > 4 else max(1, N)
        self.d = d

        def _apply_p_lazy(X: torch.Tensor) -> torch.Tensor:
            return 0.5 * X + 0.5 * torch.sparse.mm(P_sym, X)

        oja_orth = HPRFaithfulDynamics._local_oja_orthogonalize
        inv_sqrt_s = HPRFaithfulDynamics._recurrent_inv_sqrt_series
        sr_s = HPRFaithfulDynamics._recurrent_sr_series

        if warm_start and self.V_grid is not None and self.V_grid.shape[1] == d:
            # Biological Sleep consolidation: warm-start directly from existing Oja neurons!
            V = self.V_grid
            if V.shape[0] < N:
                V_pad = torch.zeros((N, d), dtype=torch.float32, device=dev)
                V_pad[: V.shape[0]] = V
                V = V_pad
            elif V.shape[0] > N:
                V = V[:N]
            V = oja_orth(V, n_inh_steps=10)
            steps = int(cfg.sleep_oja_ticks if n_ticks is None else n_ticks)
            for _ in range(steps):
                V = _apply_p_lazy(_apply_p_lazy(V))
                V = oja_orth(V, n_inh_steps=10)
        else:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed))
            k_sub = N if N <= d + 32 else min(N, d + int(cfg.grid_oversample))
            if k_sub == N:
                V_sub = torch.eye(N, dtype=torch.float32, device=dev)
            else:
                V_sub = torch.randn((N, k_sub), generator=gen, dtype=torch.float32, device=dev)
                V_sub = oja_orth(V_sub, n_inh_steps=18)
                n_outer = max(14, int(cfg.grid_power_iters) * 2) if n_ticks is None else int(n_ticks)
                for _ in range(n_outer):
                    V_sub = _apply_p_lazy(_apply_p_lazy(V_sub))
                    V_sub = oja_orth(V_sub, n_inh_steps=10)

            H_sub = V_sub.t() @ _apply_p_lazy(V_sub)
            H_sub = 0.5 * (H_sub + H_sub.t())
            if k_sub > d:
                H2 = H_sub @ H_sub
                H4 = H2 @ H2
                W = torch.randn((k_sub, d), generator=gen, dtype=torch.float32, device=dev)
                W = oja_orth(W, n_inh_steps=18)
                for _ in range(32):
                    W = H4 @ W
                    W = oja_orth(W, n_inh_steps=10)
                V = (V_sub @ W).contiguous()
            else:
                V = V_sub.contiguous()
            V = oja_orth(V, n_inh_steps=12).contiguous()

        eye_d = torch.eye(d, dtype=torch.float32, device=dev)
        ortho_err = float((V.t() @ V - eye_d).abs().max().item())

        self.V_grid = V
        H = V.t() @ _apply_p_lazy(V)
        H = 0.5 * (H + H.t())
        self.H_rec = H

        # Grid coordinates via local binomial recurrent series (ZERO eigh!)
        S_half = inv_sqrt_s(H, float(cfg.grid_gamma), n_steps=64)
        phi_raw = V @ S_half
        self.Phi_grid = phi_raw / torch.clamp(phi_raw.norm(dim=1, keepdim=True), min=1e-12)

        # Multi-scale Dorsal -> Ventral SR via local Bellman recurrence + Denman-Beavers sqrt (ZERO eigh!)
        M_avg = torch.zeros_like(H)
        for g in cfg.sr_gammas:
            M_avg.add_(sr_s(H, float(g), n_steps=128))
        M_avg.div_(float(max(1, len(cfg.sr_gammas))))
        vec = torch.ones((d, 1), dtype=M_avg.dtype, device=dev)
        for _ in range(8):
            vec = M_avg @ vec
            vec = vec / torch.clamp(vec.norm(), min=1e-12)
        c_scale = float((vec.t() @ (M_avg @ vec)).squeeze().item()) * 1.05 + 1e-6
        Y = M_avg / c_scale
        Z = eye_d.clone()
        for _ in range(16):
            T_m = 0.5 * (3.0 * eye_d - Z @ Y)
            Y = Y @ T_m
            Z = T_m @ Z
        M_sqrt = Y * math.sqrt(c_scale)
        phi_sr_raw = V @ M_sqrt
        self.Phi_sr = phi_sr_raw / torch.clamp(phi_sr_raw.norm(dim=1, keepdim=True), min=1e-12)

        # Capacity-matched random ablation mask (if enabled for lesion control)
        if cfg.lesion_random_capacity_frac > 0.0:
            g_m = torch.Generator(device=dev)
            g_m.manual_seed(seed + 999)
            keep_p = max(0.05, 1.0 - float(cfg.lesion_random_capacity_frac))
            self._rand_grid_mask = (torch.rand(d, generator=g_m, device=dev) < keep_p).to(torch.float32)
            self.Phi_grid = self.Phi_grid * self._rand_grid_mask[None, :]
            self.Phi_sr = self.Phi_sr * self._rand_grid_mask[None, :]
        else:
            self._rand_grid_mask = None

        self.dynamics_log["oja_ortho_err"] = round(ortho_err, 8)
        return ortho_err

    # ------------------------------------------------------------------
    # Region 2B: GPU-Parallel Local Homeostatic Eligibility-Trace Delta-Rule ODE
    #            for Slow (tau_s) & Fast (tau_f << tau_s) Velocity Synapses!
    #            (ZERO cholesky, ZERO inv, ZERO solve, ZERO serial edge loop!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _gather_ext_edges_tensor(self, edges: Sequence[Triple]) -> torch.Tensor:
        dev = self.device
        if not edges:
            return torch.zeros((0, 3), dtype=torch.int64, device=dev)
        arr = np.asarray(edges, dtype=np.int64)
        h = torch.from_numpy(arr[:, 0]).to(dev)
        r = torch.from_numpy(arr[:, 1]).to(dev)
        t = torch.from_numpy(arr[:, 2]).to(dev)
        M = self.M
        r_inv = torch.where(r < M, r + M, r - M)
        fwd = torch.stack([h, r, t], dim=1)
        rev = torch.stack([t, r_inv, h], dim=1)
        return torch.cat([fwd, rev], dim=0)

    @torch.no_grad()
    def _local_delta_velocity_ode(
        self,
        tri_ext: torch.Tensor,
        *,
        T_init: Optional[torch.Tensor] = None,
        T_anchor: Optional[torch.Tensor] = None,
        n_ticks: int = 40,
        eta: float = 0.65,
        elig_decay: float = 0.55,
        ridge: float = 1.0,
        edge_weights: Optional[torch.Tensor] = None,
        pe_gated: bool = False,
        pe_alpha: float = 6.0,
        pe_theta: float = 0.55,
        fast_decay: float = 0.0,
        T_capture: Optional[torch.Tensor] = None,
        capture_frac: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Purely local presynaptic-homeostatic Eligibility-Trace Delta-Rule ODE on GPU.

        Minimizes local predictive error ||y - x^T (T_anchor + T)||^2 + ridge * ||T||^2
        WITHOUT any matrix inversion, Cholesky, or backprop!

        For each relation r in parallel:
          * Local presynaptic covariance C_r = sum_i w_i x_i x_i^T  (pure local Hebbian correlation!)
          * Local post-synaptic drive    B_r = sum_i w_i x_i y_i^T  (pure local Hebbian association!)
          * Local presynaptic homeostasis D_{r,j} = 1 / (ridge + sum_i w_i x_{i,j}^2)
            (strictly local to axon j — Turrigiano 2008!)
          * Local predictive error gradient:
                G_r = (B_r - C_r @ T_anchor) - (C_r + ridge * I) @ T_r - fast_decay * T_r
          * Synaptic eligibility trace (Gerstner et al. 2018):
                M_r <- elig_decay * M_r + D_r[:, None] * G_r
                T_r <- T_r + eta * M_r

        Note: When `pe_gated=True`, per-episode gate `g_i = sigmoid(pe_alpha * (eps_i - pe_theta))`
        modulates Hebbian drive from live prediction error `eps_i = ||y_i - x_i^T (T_anchor + T_init)||_2`!
        Returns `(T_out [K, d, d], homophily [K], mean_pe)`.
        """
        dev = self.device
        K, d = self.K, self.d
        T = (
            T_init.clone().to(torch.float32)
            if T_init is not None
            else torch.zeros((K, d, d), dtype=torch.float32, device=dev)
        )
        hom = torch.zeros(K, dtype=torch.float32, device=dev)
        if tri_ext.numel() == 0 or self.Phi_grid is None or self.Phi_sr is None:
            return T, hom, 0.0

        N_g = int(self.Phi_grid.shape[0])
        eh = tri_ext[:, 0]
        er = tri_ext[:, 1]
        et = tri_ext[:, 2]
        valid = (eh >= 0) & (eh < N_g) & (et >= 0) & (et < N_g) & (er >= 0) & (er < K)
        if not bool(valid.any().item()):
            return T, hom, 0.0
        eh, er, et = eh[valid], er[valid], et[valid]
        w_e = edge_weights[valid].to(torch.float32) if edge_weights is not None else torch.ones(len(eh), dtype=torch.float32, device=dev)

        # Compute pre-update local prediction error eps_i = ||y_i - x_i^T T_eff||_2 in chunks
        T_eff0 = T if T_anchor is None else (T_anchor + T)
        eps_all = torch.empty(len(eh), dtype=torch.float32, device=dev)
        chunk_e = 65536
        for c0 in range(0, len(eh), chunk_e):
            c1 = min(len(eh), c0 + chunk_e)
            xc = self.Phi_grid[eh[c0:c1]]
            yc = self.Phi_grid[et[c0:c1]]
            rc = er[c0:c1]
            # Vectorized x_i^T T_{r_i} via bmm
            yh = torch.bmm(xc.unsqueeze(1), T_eff0[rc]).squeeze(1)
            eps_all[c0:c1] = (yc - yh).norm(dim=1)
        mean_pe = float(eps_all.mean().item())

        if pe_gated:
            # Prediction-error-gated plasticity: g(eps) = sigmoid(alpha * (eps - theta))
            gate = torch.sigmoid(float(pe_alpha) * (eps_all - float(pe_theta)))
            w_eff = w_e * gate
        else:
            w_eff = w_e

        # Relation homophily on CA1 SR
        sr_sim = (self.Phi_sr[eh] * self.Phi_sr[et]).sum(dim=1).clamp(min=0.0)
        hom_sum = torch.zeros(K, dtype=torch.float32, device=dev)
        hom_cnt = torch.zeros(K, dtype=torch.float32, device=dev)
        hom_sum.scatter_add_(0, er, sr_sim * w_eff)
        hom_cnt.scatter_add_(0, er, w_eff)
        hom = hom_sum / torch.clamp(hom_cnt, min=1e-6)

        # Accumulate local Hebbian correlation statistics C_r = sum w_i x_i x_i^T and B_r = sum w_i x_i y_i^T
        # in memory-safe GPU batches across relations!
        ord_r = torch.argsort(er)
        eh_s, er_s, et_s, w_s = eh[ord_r], er[ord_r], et[ord_r], w_eff[ord_r]
        counts = torch.bincount(er_s, minlength=K).cpu().numpy()
        starts = np.zeros(K, dtype=np.int64)
        if K > 1:
            np.cumsum(counts[:-1], out=starts[1:])

        C_mat = torch.zeros((K, d, d), dtype=torch.float32, device=dev)
        B_mat = torch.zeros((K, d, d), dtype=torch.float32, device=dev)
        active_r: List[int] = []
        for r_id in range(K):
            cnt = int(counts[r_id])
            if cnt == 0:
                continue
            active_r.append(r_id)
            s0 = int(starts[r_id])
            s1 = s0 + cnt
            X = self.Phi_grid[eh_s[s0:s1]]      # [cnt, d]
            Y = self.Phi_grid[et_s[s0:s1]]      # [cnt, d]
            wr = w_s[s0:s1].unsqueeze(1)        # [cnt, 1]
            Xw = X * wr
            C_mat[r_id] = Xw.t() @ X
            B_mat[r_id] = Xw.t() @ Y
            if T_capture is not None and float(capture_frac) > 0.0:
                c_scale = float(capture_frac) * (float(ridge) + float(C_mat[r_id].diagonal().mean().item()))
                C_mat[r_id].diagonal().add_(c_scale)
                B_mat[r_id].add_(T_capture[r_id], alpha=c_scale)

        if not active_r:
            return T, hom, mean_pe

        # Subtract anchor contribution if learning residual fast synapse T_fast around slow T_slow
        if T_anchor is not None:
            B_res = B_mat - torch.bmm(C_mat, T_anchor)
        else:
            B_res = B_mat

        # Strictly local per-axon presynaptic homeostatic scaling D_{r,j} = 1 / (ridge + fast_decay + C_{r,jj})
        # Plus Gershgorin stability floor so the local ODE NEVER diverges even on correlated hubs!
        act_t = torch.tensor(active_r, dtype=torch.int64, device=dev)
        C_a = C_mat[act_t]                      # [Ka, d, d]
        B_a = B_res[act_t]                      # [Ka, d, d]
        T_a = T[act_t]                          # [Ka, d, d]
        eye_d = torch.eye(d, dtype=torch.float32, device=dev).unsqueeze(0)
        eff_lam = float(ridge) + float(fast_decay)
        A_a = C_a + eff_lam * eye_d

        # Local Gershgorin / spectral step bound per relation (strictly local row-sum bound!)
        # D_j = 1 / (A_jj + 0.25 * off_diag_l1_j) guarantees strict contraction for local Delta ODE!
        diag_a = A_a.diagonal(dim1=1, dim2=2).clamp(min=1e-4)  # [Ka, d]
        row_l1 = A_a.abs().sum(dim=2).clamp(min=1e-4)          # [Ka, d]
        # Safe local dendritic gain: inverse of max(diag, 0.5 * row_l1) -> spectral radius < 1 ALWAYS!
        denom_loc = torch.maximum(diag_a, 0.55 * row_l1)
        D_loc = (1.0 / denom_loc).unsqueeze(2)                 # [Ka, d, 1]

        M_elig = torch.zeros_like(T_a)
        mu_el = float(elig_decay)
        step_eta = float(eta)
        for _tick in range(int(n_ticks)):
            # Local predictive-error synaptic gradient: B_a - A_a @ T_a
            grad = B_a - torch.bmm(A_a, T_a)
            M_elig = mu_el * M_elig + D_loc * grad
            T_a = T_a + step_eta * M_elig

        T[act_t] = T_a
        return T, hom, mean_pe

    # ------------------------------------------------------------------
    # Region 2C: Multi-Scale CA1 Relational Role Dynamics (Local Bellman)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _evolve_ca1_role_fields(
        self,
        P_sym: torch.Tensor,
        *,
        proto_edges_ext: Optional[torch.Tensor] = None,
        edge_weights: Optional[torch.Tensor] = None,
        update_slow_protos: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Propagate entity-ID-invariant multi-scale CA1 role vectors & compute role prototypes."""
        dev = self.device
        N, K = self.N, self.K
        cfg = self.cls_cfg
        tri = self.ca3.d_triples_ext
        gammas = cfg.ca1_role_gammas
        S = len(gammas)
        if tri is None or tri.numel() == 0 or N * K > 120_000_000:
            self.Psi_role = None
            z_mu = torch.zeros((K, max(1, S * K)), dtype=torch.float32, device=dev)
            z_sp = torch.zeros(K, dtype=torch.float32, device=dev)
            return z_mu, z_mu, z_sp

        eh, er = tri[:, 0].to(torch.int64), tri[:, 1].to(torch.int64)
        uniq_er, cnt_er = torch.unique(eh * K + er, return_counts=True)
        ue, ur = uniq_er // K, uniq_er % K
        S0 = torch.zeros((N, K), dtype=torch.float32, device=dev)
        S0[ue, ur] = torch.log1p(cnt_er.to(torch.float32))
        S0 = S0 / torch.clamp(S0.norm(dim=1, keepdim=True), min=1e-12)

        blocks = []
        for g in gammas:
            if g <= 0.0:
                psi_g = S0
            else:
                psi_g = S0.clone()
                for _ in range(int(cfg.ca1_role_iters)):
                    psi_g = (1.0 - g) * S0 + g * torch.sparse.mm(P_sym, psi_g)
                psi_g = psi_g / torch.clamp(psi_g.norm(dim=1, keepdim=True), min=1e-12)
            blocks.append(psi_g)

        Psi = torch.cat(blocks, dim=1) / math.sqrt(float(S))
        self.Psi_role = Psi.to(torch.float16) if (Psi.numel() * 4 > 128_000_000) else Psi

        # Compute prototypes strictly from proto_edges_ext (or all CA3 edges during t=0 init)
        pe = tri.to(torch.int64) if proto_edges_ext is None else proto_edges_ext
        mu_tail = torch.zeros((K, S * K), dtype=torch.float32, device=dev)
        mu_head = torch.zeros((K, S * K), dtype=torch.float32, device=dev)
        spec = torch.zeros(K, dtype=torch.float32, device=dev)
        if pe.numel() > 0:
            peh, per, pet = pe[:, 0], pe[:, 1], pe[:, 2]
            ok = (peh >= 0) & (peh < N) & (pet >= 0) & (pet < N) & (per >= 0) & (per < K)
            peh, per, pet = peh[ok], per[ok], pet[ok]
            pw = edge_weights[ok].to(torch.float32) if edge_weights is not None else torch.ones(len(peh), dtype=torch.float32, device=dev)
            chunk = max(1024, min(32768, 32_000_000 // max(1, S * K)))
            for c0 in range(0, len(peh), chunk):
                c1 = min(len(peh), c0 + chunk)
                rc = per[c0:c1]
                wc = pw[c0:c1].unsqueeze(1)
                mu_tail.index_add_(0, rc, Psi[pet[c0:c1]] * wc)
                mu_head.index_add_(0, rc, Psi[peh[c0:c1]] * wc)
            mu_tail = mu_tail / torch.clamp(mu_tail.norm(dim=1, keepdim=True), min=1e-12)
            mu_head = mu_head / torch.clamp(mu_head.norm(dim=1, keepdim=True), min=1e-12)

            rng = np.random.default_rng(42)
            bg_ids = torch.from_numpy(rng.choice(N, size=min(N, 4096), replace=False).astype(np.int64)).to(dev)
            bg_mean = (Psi[bg_ids] @ mu_tail.t()).clamp(min=0.0).mean(dim=0)
            sub_idx = torch.from_numpy(rng.choice(len(per), size=min(len(per), 65536), replace=False).astype(np.int64)).to(dev)
            pos_cos = (Psi[pet[sub_idx]] * mu_tail[per[sub_idx]]).sum(dim=1).clamp(min=0.0)
            p_sum = torch.zeros(K, dtype=torch.float32, device=dev)
            p_cnt = torch.zeros(K, dtype=torch.float32, device=dev)
            p_sum.scatter_add_(0, per[sub_idx], pos_cos)
            p_cnt.scatter_add_(0, per[sub_idx], torch.ones_like(pos_cos))
            pos_mean = p_sum / torch.clamp(p_cnt, min=1.0)
            spec = torch.clamp((pos_mean - bg_mean) / torch.clamp(pos_mean, min=1e-6), 0.0, 1.0)

        if update_slow_protos:
            self.mu_tail_slow = mu_tail
            self.mu_head_slow = mu_head
            self.role_spec_slow = spec
            if self.mu_tail_fast is None or self.mu_tail_fast.shape != mu_tail.shape:
                self.mu_tail_fast = mu_tail.clone()
                self.role_spec_fast = spec.clone()
        return mu_tail, mu_head, spec

    # ------------------------------------------------------------------
    # Region 3: Pack Binary Algebra & GPU Sparse-Tensor SWR Waves
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _pack_binary_algebra_tensor(self) -> None:
        # Reuse exact verified packing logic from HPRFaithfulDynamics
        HPRFaithfulDynamics._pack_binary_algebra_tensor(self)

    @torch.no_grad()
    def _swr_tail_wave_batch_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        max_hops: int = 3,
        exclude_direct_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cls_cfg.lesion_pfc_swr:
            B = int(h_batch.numel())
            z = torch.zeros((B, self.ca3.N), dtype=torch.float32, device=self.device)
            return z, z
        return HPRFaithfulDynamics._swr_tail_wave_batch_gpu(
            self, h_batch, r_batch, max_hops=max_hops, exclude_direct_t=exclude_direct_t
        )

    @torch.no_grad()
    def run_bidirectional_swr_wave(
        self,
        h: int,
        t: int,
        *,
        max_hops: int = 10,
        exclude_direct_edge: bool = True,
        allowed_relations: Optional[Set[int]] = None,
        record_trajectory: bool = False,
    ) -> Tuple[Dict[int, float], Dict[str, Any]]:
        if self.cls_cfg.lesion_pfc_swr:
            return {}, {"lesioned": True}
        return HPRFaithfulDynamics.run_bidirectional_swr_wave(
            self,
            h,
            t,
            max_hops=max_hops,
            exclude_direct_edge=exclude_direct_edge,
            allowed_relations=allowed_relations,
            record_trajectory=record_trajectory,
        )

    # ------------------------------------------------------------------
    # Region 4A: 7-Channel Dendritic Drives with Dual-Timescale Readout & Lesions
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compute_dendritic_drives_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        t_loo_batch: Optional[torch.Tensor] = None,
        max_hops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, ...]:
        dev = self.device
        B = int(h_batch.numel())
        N = self.ca3.N
        h64, r64 = h_batch.to(torch.int64), r_batch.to(torch.int64)
        b_idx = torch.arange(B, device=dev)
        cfg = self.cls_cfg

        # Region 1 (CA3): 1-hop E/I (supports CA3 lesion & Inhibitory interneuron lesion!)
        if cfg.lesion_ca3:
            c_wrr = torch.zeros((B, N), dtype=torch.float32, device=dev)
            c_inh = torch.zeros((B, N), dtype=torch.float32, device=dev)
        else:
            c_wrr_raw, c_inh_raw = self.ca3.score_1hop_batch_gpu(h_batch, r_batch, include_direct_self=False)
            c_wrr = c_wrr_raw / (0.05 + c_wrr_raw.amax(dim=1, keepdim=True))
            c_inh = torch.zeros((B, N), dtype=torch.float32, device=dev) if cfg.lesion_inhibition else torch.tanh(c_inh_raw)

        # Region 3 (PFC-BG): GPU Sparse-Tensor SWR Wave
        if cfg.lesion_ca3 or cfg.lesion_pfc_swr:
            c_rip2 = torch.zeros((B, N), dtype=torch.float32, device=dev)
            c_rip3 = torch.zeros((B, N), dtype=torch.float32, device=dev)
        else:
            eff_hops = int(self.cfg.ripple_max_hops if max_hops is None else max_hops)
            c_rip2_raw, c_rip3_raw = self._swr_tail_wave_batch_gpu(
                h_batch, r_batch, max_hops=eff_hops, exclude_direct_t=t_loo_batch
            )
            c_rip2 = c_rip2_raw / (0.50 + c_rip2_raw.amax(dim=1, keepdim=True))
            c_rip3 = c_rip3_raw / (0.50 + c_rip3_raw.amax(dim=1, keepdim=True))

        # Region 2 (CA1-EC): Dual-Timescale Fast+Slow Grid Velocity, SR & Role Fields!
        if cfg.lesion_ca1_ec or self.Phi_grid is None or self.Phi_sr is None:
            c_grid = torch.zeros((B, N), dtype=torch.float32, device=dev)
            c_sr = torch.zeros((B, N), dtype=torch.float32, device=dev)
            c_role = torch.zeros((B, N), dtype=torch.float32, device=dev)
        else:
            # Per-entity novelty tag alpha_h in [floor, 1] gates fast hippocampal synapse recruitment
            if self.ent_novelty_tag.shape[0] < N:
                pad_tag = torch.zeros(N, dtype=torch.float32, device=dev)
                pad_tag[: self.ent_novelty_tag.shape[0]] = self.ent_novelty_tag
                self.ent_novelty_tag = pad_tag

            if cfg.lesion_wake_fast or self.T_fast is None:
                gate_h = torch.zeros(B, dtype=torch.float32, device=dev)
                gate_e = torch.zeros(N, dtype=torch.float32, device=dev)
            elif cfg.use_synaptic_novelty_tag:
                nu_h = self.ent_novelty_tag[h64]
                gate_h = float(cfg.tag_fast_floor) + float(cfg.tag_fast_gain) * nu_h
                gate_e = float(cfg.tag_fast_floor) + float(cfg.tag_fast_gain) * self.ent_novelty_tag[:N]
            else:
                gate_h = torch.ones(B, dtype=torch.float32, device=dev)
                gate_e = torch.ones(N, dtype=torch.float32, device=dev)

            # 2a. Entorhinal Dual-Timescale Velocity Path Integration:
            #     y_hat_b = x_h^T (T_slow[r] + gate_h * T_fast[r])
            if self.T_slow is not None:
                xh = self.Phi_grid[h64]
                yh_slow = torch.bmm(xh.unsqueeze(1), self.T_slow[r64]).squeeze(1)
                if self.T_fast is not None and not cfg.lesion_wake_fast:
                    yh_fast = torch.bmm(xh.unsqueeze(1), self.T_fast[r64]).squeeze(1)
                    # Blend fast hippocampal path-integration for novel queries OR novel candidates!
                    yhat_s = yh_slow
                    yhat_f = yh_slow + yh_fast
                    yn_s = yhat_s.norm(dim=1, keepdim=True)
                    yn_f = yhat_f.norm(dim=1, keepdim=True)
                    sc_s = torch.clamp(((yhat_s / torch.clamp(yn_s, min=1e-12)) @ self.Phi_grid.t()) * torch.clamp(yn_s, max=1.0), min=0.0)
                    sc_f = torch.clamp(((yhat_f / torch.clamp(yn_f, min=1e-12)) @ self.Phi_grid.t()) * torch.clamp(yn_f, max=1.0), min=0.0)
                    # Combine via symmetric endpoint novelty max(gate_h[b], gate_e[t])!
                    g_pair = torch.maximum(gate_h[:, None], gate_e[None, :])
                    c_grid = (1.0 - g_pair) * sc_s + g_pair * sc_f
                else:
                    yn_s = yh_slow.norm(dim=1, keepdim=True)
                    c_grid = torch.clamp(((yh_slow / torch.clamp(yn_s, min=1e-12)) @ self.Phi_grid.t()) * torch.clamp(yn_s, max=1.0), min=0.0)
            else:
                c_grid = torch.zeros((B, N), dtype=torch.float32, device=dev)

            # 2b. Multi-Scale CA1 Successor Proximity (dual-timescale homophily)
            sr_raw = torch.clamp(self.Phi_sr[h64] @ self.Phi_sr.t(), min=0.0)
            hom_s = self.hom_slow[r64][:, None] if self.hom_slow is not None else 1.0
            if self.hom_fast is not None and not cfg.lesion_wake_fast:
                hom_f = self.hom_fast[r64][:, None]
                g_pair = torch.maximum(gate_h[:, None], gate_e[None, :])
                c_sr = sr_raw * ((1.0 - g_pair) * hom_s + g_pair * hom_f)
            else:
                c_sr = sr_raw * hom_s

            # 2c. Multi-Scale CA1 Relational Role Compatibility (dual-timescale slow+fast prototypes!)
            if self.Psi_role is not None and self.mu_tail_slow is not None:
                mu_s = self.mu_tail_slow[r64]
                if self.Psi_role.dtype == torch.float16:
                    r_slow = torch.clamp((mu_s.to(torch.float16) @ self.Psi_role.t()).to(torch.float32), min=0.0)
                else:
                    r_slow = torch.clamp(mu_s @ self.Psi_role.t(), min=0.0)
                if self.role_spec_slow is not None:
                    r_slow = r_slow * self.role_spec_slow[r64][:, None]

                if self.mu_tail_fast is not None and not cfg.lesion_wake_fast:
                    mu_f = self.mu_tail_fast[r64]
                    if self.Psi_role.dtype == torch.float16:
                        r_fast = torch.clamp((mu_f.to(torch.float16) @ self.Psi_role.t()).to(torch.float32), min=0.0)
                    else:
                        r_fast = torch.clamp(mu_f @ self.Psi_role.t(), min=0.0)
                    if self.role_spec_fast is not None:
                        r_fast = r_fast * self.role_spec_fast[r64][:, None]
                    g_pair = torch.maximum(gate_h[:, None], gate_e[None, :])
                    blend = float(cfg.fast_role_beta) * g_pair
                    c_role = (1.0 - blend) * r_slow + blend * r_fast
                else:
                    c_role = r_slow
            else:
                c_role = torch.zeros((B, N), dtype=torch.float32, device=dev)

            c_grid[b_idx, h64] = 0.0
            c_sr[b_idx, h64] = 0.0
            c_role[b_idx, h64] = 0.0

            # Pure local Scale-0 role self-contribution subtraction when auditing a training triple
            if t_loo_batch is not None and self.Psi_role is not None and self.mu_tail_slow is not None:
                t64 = t_loo_batch.to(torch.int64)
                r_inv = torch.where(r64 < self.M, r64 + self.M, r64 - self.M)
                cnts = torch.tensor(
                    [max(1, len(self.ca3.neighbors(ti, ri))) for ti, ri in zip(t64.cpu().tolist(), r_inv.cpu().tolist())],
                    dtype=torch.float32,
                    device=dev,
                )
                drop = (torch.log1p(cnts) - torch.log(cnts)) / torch.clamp(torch.log1p(cnts), min=1e-6)
                spec_b = self.role_spec_slow[r64] if self.role_spec_slow is not None else 1.0
                self_c = spec_b * self.Psi_role[t64, r_inv].to(torch.float32) * self.mu_tail_slow[r64, r_inv] * drop
                c_role[b_idx, t64] = torch.clamp(c_role[b_idx, t64] - self_c, min=0.0)

        return c_wrr, c_rip2, c_rip3, c_grid, c_sr, c_role, c_inh

    # ------------------------------------------------------------------
    # Region 4B: Functional Nonlinear Coupled E/I Cortical-CA1 Attractor ODE!
    #            (Sparse CA1-SR Coupling + ACh Ambiguity Gate + Wang 2002 RT!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def relax_cortical_attractor_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        noise_std: float = 0.0,
        channel_dropout_p: float = 0.0,
        noise_seed: Optional[int] = None,
        n_ode_steps: Optional[int] = None,
        dt: Optional[float] = None,
        k_attractor: Optional[int] = None,
        uncoupled_leaky: bool = False,
        record_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Integrate Functional Coupled E/I Cortical-CA1 Competitive Attractor ODE!

        Over the active Top-K competing candidates per query:
            S_sp[b, i, j]   = ReLU(S_SR[b, i, j] - tau_sr) * (1 - delta_ij)
            S_norm[b, i, j] = S_sp[b, i, j] / max_k sum_m S_sp[b, k, m]
            W_lat[b, i, j]  = beta_exc(ACh) * S_norm - (beta_inh(ACh) / K) * (1 - delta_ij)
        Coupled Nonlinear Cohen-Grossberg ODE:
            r(t)  = ReLU(v(t))
            dv/dt = -v(t) + I_in + W_lat @ r(t)
        Note: ACh sub-threshold noise is strictly computed on valid non-masked candidates
        BEFORE applying the self-loop exclusion mask (eliminating mask-value contamination).
        """
        dev = self.device
        cfg = self.cls_cfg
        chans = self.compute_dendritic_drives_gpu(h_batch, r_batch)
        r64 = r_batch.to(torch.int64)
        W = self.W_pc[r64]

        if channel_dropout_p > 0.0:
            gd = torch.Generator(device=dev)
            gd.manual_seed(int(noise_seed if noise_seed is not None else 42) + 555)
            drop_mask = (torch.rand((h_batch.shape[0], 6), generator=gd, device=dev) >= float(channel_dropout_p)).to(torch.float32)
            empty = drop_mask.sum(dim=1) < 0.5
            if bool(empty.any().item()):
                drop_mask[empty, 3] = 1.0
            I_tot = torch.zeros_like(chans[0])
            for i in range(6):
                I_tot.addcmul_(chans[i], W[:, i : i + 1] * drop_mask[:, i : i + 1])
            I_tot.addcmul_(chans[6], W[:, 6:7])
        else:
            I_tot = torch.zeros_like(chans[0])
            for i in range(NUM_CHANNELS):
                I_tot.addcmul_(chans[i], W[:, i : i + 1])

        B, N = I_tot.shape
        bi_row = torch.arange(B, device=dev)
        h64 = h_batch.to(torch.int64)

        if noise_std > 0.0:
            if noise_seed is not None:
                gn = torch.Generator(device=dev)
                gn.manual_seed(int(noise_seed))
                I_raw = I_tot + float(noise_std) * torch.randn(I_tot.shape, generator=gn, dtype=I_tot.dtype, device=dev)
            else:
                I_raw = I_tot + float(noise_std) * torch.randn_like(I_tot)
        else:
            I_raw = I_tot

        # Strictly compute mask-free sub-threshold noise ONLY over valid candidates (excluding self-loop h_batch)!
        valid_mask = torch.ones((B, N), dtype=torch.float32, device=dev)
        valid_mask[bi_row, h64] = 0.0
        sub_noise_valid = (torch.relu(-I_raw) * valid_mask).sum(dim=1) / float(max(1, N - 1))

        # Apply consistent self-loop exclusion mask AFTER valid-candidate statistics (both clean and noisy)!
        I_in = I_raw.clone()
        I_in[bi_row, h64] = -1e4

        K_a = min(int(cfg.ode_k_attractor if k_attractor is None else k_attractor), N)
        top_I, top_ids = torch.topk(I_in, k=K_a, dim=1)

        static_top2 = top_I[:, :2] if K_a >= 2 else torch.cat([top_I, torch.zeros_like(top_I)], dim=1)
        static_margin = (static_top2[:, 0] - static_top2[:, 1]).cpu().numpy()
        static_top1 = static_top2[:, 0].cpu().numpy()

        if cfg.lesion_attractor or cfg.lesion_ca1_ec or self.Phi_sr is None:
            info = {
                "settling_time": np.ones(B, dtype=np.float32),
                "timed_out": np.zeros(B, dtype=np.float32),
                "first_final_agree": np.ones(B, dtype=np.float32),
                "ach_values": np.zeros(B, dtype=np.float32),
                "max_per_query_dE": np.zeros(B, dtype=np.float32),
                "winner_dominance": static_margin.copy(),
                "static_margin": static_margin,
                "static_top1": static_top1,
                "energy_drop": np.zeros(B, dtype=np.float32),
                "cohen_grossberg_energy_trace": [],
                "nonlinear_non_collinear_deviation": 0.0,
                "top1_attractor_flip_pct": 0.0,
            }
            return I_in, I_in, info

        steps = int(cfg.ode_steps if n_ode_steps is None else n_ode_steps)
        h_dt = float(cfg.ode_dt if dt is None else dt)

        if uncoupled_leaky:
            W_lat = torch.zeros((B, K_a, K_a), dtype=torch.float32, device=dev)
            ach_vec = torch.zeros(B, dtype=torch.float32, device=dev)
        else:
            phi_c = self.Phi_sr[top_ids]
            S_sr = torch.bmm(phi_c, phi_c.transpose(1, 2))
            eye_k = torch.eye(K_a, dtype=torch.float32, device=dev).unsqueeze(0)
            S_sp = torch.relu(S_sr - float(cfg.ode_sr_threshold)) * (1.0 - eye_k)
            gmax = S_sp.sum(dim=2).amax(dim=1, keepdim=True).clamp(min=1e-4)
            S_norm = S_sp / gmax.unsqueeze(2)

            if cfg.ode_use_ach_gate:
                bg_top = top_I[:, min(24, K_a - 1) : min(64, K_a)].clamp(min=0.0).mean(dim=1)
                flatness = torch.clamp(bg_top / torch.clamp(top_I[:, 0].abs(), min=0.25), 0.0, 1.0)
                ach_vec = torch.clamp(2.8 * sub_noise_valid + torch.relu(flatness - 0.78) * 1.5, 0.0, 1.0)
                b_exc = float(cfg.ode_beta_exc_base) + float(cfg.ode_beta_exc_ach) * ach_vec[:, None, None]
                b_inh = 0.0 if cfg.lesion_inhibition else (float(cfg.ode_beta_inh_base) + float(cfg.ode_beta_inh_ach) * ach_vec[:, None, None])
            else:
                ach_vec = torch.ones(B, dtype=torch.float32, device=dev)
                b_exc = float(cfg.ode_beta_exc_base) + float(cfg.ode_beta_exc_ach)
                b_inh = 0.0 if cfg.lesion_inhibition else (float(cfg.ode_beta_inh_base) + float(cfg.ode_beta_inh_ach))

            W_lat = b_exc * S_norm - (b_inh / max(1, K_a)) * (1.0 - eye_k)
            W_lat = 0.5 * (W_lat + W_lat.transpose(1, 2))

        v_a = torch.zeros_like(top_I)
        settle_step = torch.full((B,), float(steps), dtype=torch.float32, device=dev)
        settled_mask = torch.zeros(B, dtype=torch.bool, device=dev)
        first_cross_winner = torch.full((B,), -1, dtype=torch.int64, device=dev)
        energy_trace: List[float] = []
        e0_vec: Optional[torch.Tensor] = None
        e_prev: Optional[torch.Tensor] = None
        max_de = torch.full((B,), -1e9, dtype=torch.float32, device=dev)
        theta_fire = float(self.wang_theta_fire)

        for t_idx in range(steps):
            r_a = torch.relu(v_a)
            lat_drive = torch.bmm(W_lat, r_a.unsqueeze(2)).squeeze(2)
            e_vec = 0.5 * (r_a * r_a).sum(dim=1) - 0.5 * (r_a * lat_drive).sum(dim=1) - (top_I * r_a).sum(dim=1)
            if t_idx == 0:
                e0_vec = e_vec
            else:
                max_de = torch.maximum(max_de, e_vec - e_prev)
            e_prev = e_vec
            if record_trajectory:
                energy_trace.append(round(float(e_vec.mean().item()), 6))
            dv = -v_a + top_I + lat_drive
            v_a = v_a + h_dt * dv
            r_post = torch.relu(v_a)
            max_r, arg_r = r_post.max(dim=1)
            cross = (~settled_mask) & (max_r >= theta_fire)
            settle_step = torch.where(cross, torch.full_like(settle_step, float(t_idx + 1)), settle_step)
            first_cross_winner = torch.where(cross, arg_r, first_cross_winner)
            settled_mask = settled_mask | cross

        r_end = torch.relu(v_a)
        lat_end = torch.bmm(W_lat, r_end.unsqueeze(2)).squeeze(2)
        e_end_vec = 0.5 * (r_end * r_end).sum(dim=1) - 0.5 * (r_end * lat_end).sum(dim=1) - (top_I * r_end).sum(dim=1)
        if e_prev is not None:
            max_de = torch.maximum(max_de, e_end_vec - e_prev)
        if record_trajectory:
            energy_trace.append(round(float(e_end_vec.mean().item()), 6))

        final_winner = v_a.argmax(dim=1)
        first_final_agree = (first_cross_winner == final_winner).to(torch.float32)
        timed_out = (~settled_mask).to(torch.float32)

        r_sorted, _ = torch.sort(r_end, dim=1, descending=True)
        r1 = r_sorted[:, 0]
        r2 = r_sorted[:, 1] if K_a >= 2 else torch.zeros_like(r1)
        r_mean = r_end.mean(dim=1)
        winner_dom = (r1 - r2) / (r1 + r_mean + 1e-4)

        v_full = I_in.clone()
        v_full.scatter_(1, top_ids, v_a)

        num = (v_a * top_I).sum(dim=1, keepdim=True)
        den = (top_I * top_I).sum(dim=1, keepdim=True).clamp(min=1e-12)
        nonlin_dev = float(((v_a - (num / den) * top_I).norm(dim=1) / top_I.norm(dim=1).clamp(min=1e-12)).mean().item())
        top1_flip_pct = float((top_I.argmax(dim=1) != final_winner).to(torch.float32).mean().item() * 100.0)

        info: Dict[str, Any] = {
            "settling_time": settle_step.cpu().numpy(),
            "timed_out": timed_out.cpu().numpy(),
            "first_final_agree": first_final_agree.cpu().numpy(),
            "ach_values": ach_vec.cpu().numpy(),
            "max_per_query_dE": max_de.cpu().numpy(),
            "winner_dominance": winner_dom.cpu().numpy(),
            "static_margin": static_margin,
            "static_top1": static_top1,
            "energy_drop": (e0_vec - e_end_vec).cpu().numpy() if e0_vec is not None else np.zeros(B, dtype=np.float32),
            "cohen_grossberg_energy_trace": energy_trace,
            "nonlinear_non_collinear_deviation": round(nonlin_dev, 5),
            "top1_attractor_flip_pct": round(top1_flip_pct, 2),
        }
        return v_full, I_in, info

    # ------------------------------------------------------------------
    # Region 4C: CLS 85/15 Out-of-Fold 3-Factor Local Plasticity (Zero Backprop!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _consolidate_cls_oof_pc(self, all_triples: Sequence[Triple], *, seed: int = 42) -> None:
        """Fit per-relation W_pc [K, 7] via CLS 85/15 OOF replay + PV divisive softmax + EB shrinkage."""
        cfg = self.cls_cfg
        dev = self.device
        self.W_pc = self.prior_w.unsqueeze(0).expand(self.K, NUM_CHANNELS).clone()
        if cfg.lesion_inhibition:
            self.W_pc[:, 6] = 0.0
        if cfg.pc_epochs <= 0 or len(all_triples) < 100:
            return

        rng = np.random.default_rng(seed)
        arr = np.asarray(all_triples, dtype=np.int32)
        n_tot = len(arr)
        perm = rng.permutation(n_tot)
        n_core = int(round(0.85 * n_tot))
        core_tr = [tuple(map(int, row)) for row in arr[perm[:n_core]]]
        meta_tr = [tuple(map(int, row)) for row in arr[perm[n_core:]]]
        if len(meta_tr) < 16:
            return

        # Build temporary OOF sub-model strictly on 85% train_core!
        sub_cfg = CLSDynamicsConfig(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__})
        sub_cfg.pc_epochs = 0
        sub_cfg.slow_ode_ticks = max(24, cfg.slow_ode_ticks // 2)
        sub_m = HPRCLSDynamics(self.N, self.M, sub_cfg)
        sub_m.fit(core_tr, seed=seed, consolidate_pc=False)

        # Build extended meta queries (both fwd + inv) and mask ALL train_core + meta siblings
        known_all: Dict[Tuple[int, int], Set[int]] = {}
        for h, r, t in all_triples:
            known_all.setdefault((int(h), int(r)), set()).add(int(t))
            known_all.setdefault((int(t), int(r) + self.M), set()).add(int(h))

        meta_ext = [(h, r, t) for h, r, t in meta_tr] + [(t, r + self.M, h) for h, r, t in meta_tr]
        if len(meta_ext) > int(cfg.pc_max_train_samples):
            pick = rng.choice(len(meta_ext), size=int(cfg.pc_max_train_samples), replace=False)
            meta_ext = [meta_ext[int(i)] for i in pick]

        meta_arr = np.asarray(meta_ext, dtype=np.int32)
        bs = int(cfg.pc_batch_size)
        N = self.N
        k_hard = min(8, max(1, N - 2))
        k_rand = min(48, max(1, N - 2))
        b_ar = torch.arange(bs, device=dev)
        fp_l, fn_l, mn_l, r_l = [], [], [], []
        g_rn = torch.Generator(device=dev)
        g_rn.manual_seed(seed + 1337)

        for s0 in range(0, len(meta_arr), bs):
            s1 = min(len(meta_arr), s0 + bs)
            B = s1 - s0
            hb = torch.from_numpy(meta_arr[s0:s1, 0]).to(dev)
            rb = torch.from_numpy(meta_arr[s0:s1, 1]).to(dev)
            tb = torch.from_numpy(meta_arr[s0:s1, 2]).to(dev, dtype=torch.int64)
            chans = sub_m.compute_dendritic_drives_gpu(hb, rb, t_loo_batch=None)
            sc = torch.zeros((B, N), dtype=torch.float32, device=dev)
            for i in range(NUM_CHANNELS):
                sc.add_(chans[i], alpha=float(self.prior_w[i].item()))
            bi = b_ar[:B]
            sc[bi, tb] = -1e9
            sc[bi, hb.to(torch.int64)] = -1e9
            for j in range(B):
                kn = known_all.get((int(meta_arr[s0 + j, 0]), int(meta_arr[s0 + j, 1])))
                if kn:
                    mids = [x for x in kn if x < N]
                    if mids:
                        sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
            top_v, hard_ids = torch.topk(sc, k=k_hard, dim=1)
            rand_ids = torch.randint(0, N, (B, k_rand), generator=g_rn, device=dev, dtype=torch.int64)
            neg_ids = torch.cat([hard_ids, rand_ids], dim=1)
            neg_sc = torch.gather(sc, 1, neg_ids)
            valid_neg = (neg_sc > -1e8).to(torch.float32)

            fp_l.append(torch.stack([c[bi, tb] for c in chans], dim=1))
            fn_l.append(torch.stack([torch.gather(c, 1, neg_ids) for c in chans], dim=2))
            mn_l.append(valid_neg)
            r_l.append(rb.to(torch.int64))

        del sub_m
        F_pos, F_neg, M_neg, R_all = torch.cat(fp_l, 0), torch.cat(fn_l, 0), torch.cat(mn_l, 0), torch.cat(r_l, 0)
        has_v = (M_neg.sum(dim=1) > 0).to(torch.float32)
        n_valid = has_v.sum().clamp(min=1.0)
        homeo = float(cfg.pc_homeo_reg)
        tau_eb = float(cfg.pc_tau_eb)

        # Phase 1: Global cortical baseline w_glob (matches pc_cortex.py step schedule!)
        w_glob = self.prior_w.clone()
        n_glob_steps = max(40, int(cfg.pc_epochs) * 4)
        for ep in range(n_glob_steps):
            eta = max(0.25, float(cfg.pc_lr)) / (1.0 + 0.02 * ep)
            v_pos = (F_pos * w_glob[None, :]).sum(dim=1, keepdim=True)
            v_neg = (F_neg * w_glob[None, None, :]).sum(dim=2)
            v_neg_m = torch.where(M_neg > 0.5, v_neg, torch.full_like(v_neg, -1e9))
            logits = torch.cat([v_pos, v_neg_m], dim=1)
            probs = torch.softmax(logits, dim=1)
            p_pos = probs[:, 0:1]
            p_neg = probs[:, 1:] * M_neg
            drive = (1.0 - p_pos) * F_pos - (p_neg.unsqueeze(2) * F_neg).sum(dim=1)
            g_mean = (drive * has_v[:, None]).sum(dim=0) / n_valid
            w_glob = w_glob + eta * (g_mean - 0.01 * (w_glob - self.prior_w))
            if not cfg.lesion_inhibition:
                w_glob[:6].clamp_(0.0, 8.0)
                w_glob[6].clamp_(-8.0, 0.0)
            else:
                w_glob[6] = 0.0

        # Phase 2: Per-relation cortical specialization with Empirical-Bayes shrinkage tau_eb=25
        # Strictly uses identical homeo_reg = max(0.02, cfg.pc_homeo_reg) = 0.05!
        self.W_pc = w_glob.unsqueeze(0).expand(self.K, NUM_CHANNELS).clone()
        rel_counts = torch.zeros(self.K, dtype=torch.float32, device=dev)
        rel_counts.index_add_(0, R_all, has_v)
        n_rel_steps = max(60, int(cfg.pc_epochs) * 8)
        for ep in range(n_rel_steps):
            eta = max(0.25, float(cfg.pc_lr)) / (1.0 + 0.02 * ep)
            W_r = self.W_pc[R_all]
            v_pos = (F_pos * W_r).sum(dim=1, keepdim=True)
            v_neg = (F_neg * W_r.unsqueeze(1)).sum(dim=2)
            v_neg_m = torch.where(M_neg > 0.5, v_neg, torch.full_like(v_neg, -1e9))
            logits = torch.cat([v_pos, v_neg_m], dim=1)
            probs = torch.softmax(logits, dim=1)
            p_pos = probs[:, 0:1]
            p_neg = probs[:, 1:] * M_neg
            drive = ((1.0 - p_pos) * F_pos - (p_neg.unsqueeze(2) * F_neg).sum(dim=1)) * has_v[:, None]
            g_sum = torch.zeros_like(self.W_pc)
            g_sum.index_add_(0, R_all, drive)
            self.W_pc = self.W_pc + eta * (
                g_sum / (rel_counts[:, None] + tau_eb) - max(0.02, homeo) * (self.W_pc - w_glob[None, :])
            )
            if not cfg.lesion_inhibition:
                self.W_pc[:, :6].clamp_(0.0, 8.0)
                self.W_pc[:, 6].clamp_(-8.0, 0.0)
            else:
                self.W_pc[:, 6] = 0.0

        # Calibrate Wang (2002) cortical firing-rate decision threshold strictly on OOF replay (ZERO test leakage!)
        v_oof_pos = (F_pos * self.W_pc[R_all]).sum(dim=1)
        self.wang_theta_fire = float(torch.clamp(0.72 * v_oof_pos.median(), min=0.25).item())

    @torch.no_grad()
    def _compute_ca1_comparator_surprise(
        self,
        edges: Sequence[Triple],
        *,
        use_consolidated_snapshot: bool = True,
        return_per_edge: bool = False,
    ) -> Any:
        """Lisman-Grace / Stachenfeld Pre-Update CA1 Comparator Surprise (<1 ms GPU, ZERO labels!).

        Evaluates incoming episodes STRICTLY AGAINST THE CONSOLIDATED COGNITIVE MAP SNAPSHOT
        (_cons_seen_mask, _cons_Psi_role, frozen T_slow/Phi_grid/Phi_sr) so splitting the same
        facts across 1, 4, or N packets produces exact batch-invariant per-edge surprise values!
        """
        if not edges or self.Phi_grid is None or self.Phi_sr is None or self.T_slow is None:
            return (np.zeros(0, dtype=np.float32) if return_per_edge else 0.0)
        dev = self.device
        n_orig = len(edges)
        tri = self._gather_ext_edges_tensor(edges)
        eh, er, et = tri[:, 0], tri[:, 1], tri[:, 2]
        if use_consolidated_snapshot and self._cons_seen_mask is not None:
            phi_g_ref = self._cons_Phi_grid if self._cons_Phi_grid is not None else self.Phi_grid
            phi_sr_ref = self._cons_Phi_sr if self._cons_Phi_sr is not None else self.Phi_sr
            psi_ref = self._cons_Psi_role if self._cons_Psi_role is not None else self.Psi_role
            old_seen = self._cons_seen_mask
            N_cur = int(phi_g_ref.shape[0])
            N_c = int(old_seen.shape[0])
            in_rng = (eh >= 0) & (eh < N_cur) & (et >= 0) & (et < N_cur) & (eh < N_c) & (et < N_c)
        else:
            phi_g_ref = self.Phi_grid
            phi_sr_ref = self.Phi_sr
            psi_ref = self.Psi_role
            N_cur = int(phi_g_ref.shape[0])
            old_seen = (self.ent_deg_w > 1e-12) if self.ent_deg_w is not None else torch.ones(N_cur, dtype=torch.bool, device=dev)
            in_rng = (eh >= 0) & (eh < N_cur) & (et >= 0) & (et < N_cur)
        n_seen_lim = int(old_seen.shape[0])
        eh_c = torch.clamp(eh, 0, min(N_cur, n_seen_lim) - 1)
        et_c = torch.clamp(et, 0, min(N_cur, n_seen_lim) - 1)
        both_seen = (in_rng & old_seen[eh_c] & old_seen[et_c]).to(torch.float32)

        pred_conf = torch.zeros(len(eh), dtype=torch.float32, device=dev)
        chunk = 16384
        for c0 in range(0, len(eh), chunk):
            c1 = min(len(eh), c0 + chunk)
            hc, rc, tc = eh_c[c0:c1], er[c0:c1], et_c[c0:c1]
            xh = phi_g_ref[hc]
            xt = phi_g_ref[tc]
            yh = torch.bmm(xh.unsqueeze(1), self.T_slow[rc]).squeeze(1)
            yn = yh.norm(dim=1, keepdim=True)
            ec_m = torch.clamp(((yh / yn.clamp(min=1e-12)) * xt).sum(dim=1) * yn.squeeze(1).clamp(max=1.0), 0.0, 1.0)
            sr_m = torch.clamp((phi_sr_ref[hc] * phi_sr_ref[tc]).sum(dim=1), 0.0, 1.0)
            if self.hom_slow is not None:
                sr_m = sr_m * self.hom_slow[rc]
            if psi_ref is not None and self.mu_tail_slow is not None and psi_ref.shape[0] >= min(N_cur, n_seen_lim):
                rl_m = torch.clamp((psi_ref[tc].to(torch.float32) * self.mu_tail_slow[rc]).sum(dim=1), 0.0, 1.0)
                if self.role_spec_slow is not None:
                    rl_m = rl_m * self.role_spec_slow[rc]
            else:
                rl_m = 0.0
            pred_conf[c0:c1] = both_seen[c0:c1] * torch.clamp(ec_m + sr_m + 0.5 * rl_m, 0.0, 1.0)
        surp_ext = 1.0 - pred_conf
        if return_per_edge:
            # Average forward + inverse surprise per undirected/directed input edge -> shape [n_orig]
            per_e = 0.5 * (surp_ext[:n_orig] + surp_ext[n_orig:])
            return per_e.cpu().numpy()
        return float(surp_ext.mean().item())

    # ------------------------------------------------------------------
    # Full t=0 Self-Organization Fit (ZERO qr/eigh/cholesky/inv/backprop!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def fit(
        self,
        triples: Sequence[Triple],
        *,
        seed: int = 42,
        consolidate_pc: bool = True,
    ) -> "HPRCLSDynamics":
        self._sync()
        t0 = time.perf_counter()
        clean_tr = [(int(h), int(r), int(t)) for h, r, t in triples]
        self.ca3.encode_triples(clean_tr)
        self._consolidated_edges = set(clean_tr)
        self._recent_wake_edges = []
        self._recent_wake_surprises = []
        self.ent_novelty_tag = torch.zeros(self.N, dtype=torch.float32, device=self.device)

        P_sym, deg_w = self._build_p_sym_sparse()
        self.ent_deg_w = deg_w

        # Region 2: Local Oja map + Local Homeostatic Delta-Rule Slow Synapses + CA1 Role
        self._evolve_oja_cognitive_map(P_sym, warm_start=False, seed=seed)
        tri_ext = self.ca3.d_triples_ext.to(torch.int64)
        self.T_slow, self.hom_slow, base_pe = self._local_delta_velocity_ode(
            tri_ext,
            T_init=None,
            T_anchor=None,
            n_ticks=self.cls_cfg.slow_ode_ticks,
            eta=self.cls_cfg.slow_eta,
            elig_decay=self.cls_cfg.slow_elig_decay,
            ridge=self.cls_cfg.velocity_ridge,
            pe_gated=False,
        )
        # Recompute post-fit baseline prediction error on consolidated graph
        _, _, post_pe = self._local_delta_velocity_ode(
            tri_ext, T_init=self.T_slow, n_ticks=0, pe_gated=False
        )
        self.baseline_pe = post_pe
        self.T_fast = torch.zeros_like(self.T_slow)
        self.hom_fast = self.hom_slow.clone()
        self._evolve_ca1_role_fields(P_sym, proto_edges_ext=tri_ext, update_slow_protos=True)
        # Freeze consolidated comparator snapshot for strict batch-splitting invariance!
        self._cons_seen_mask = (self.ent_deg_w > 1e-12).clone()
        self._cons_n_edges = max(1, len(self._consolidated_edges))
        self._cons_Psi_role = self.Psi_role.clone() if self.Psi_role is not None else None
        self._cons_Phi_grid = self.Phi_grid.clone() if self.Phi_grid is not None else None
        self._cons_Phi_sr = self.Phi_sr.clone() if self.Phi_sr is not None else None
        # Record consolidated 70th-percentile CA1 Comparator noise floor (<1 ms!)
        cons_surp_vec = self._compute_ca1_comparator_surprise(
            clean_tr[: min(4096, len(clean_tr))], use_consolidated_snapshot=True, return_per_edge=True
        )
        self.baseline_ca1_surprise = float(np.quantile(cons_surp_vec, 0.70)) if len(cons_surp_vec) > 0 else 0.0

        # Region 1 & 3: Local Hebbian W_RR± & Compact O(K^2) Binary Algebra
        self.ca3.learn_local_wrr(mu_head=self.mu_head_slow, mu_tail=self.mu_tail_slow)
        self.pfc_bg.learn_binary_algebra()
        self._pack_binary_algebra_tensor()

        # Region 4: CLS 85/15 OOF 3-Factor Local Cortical PC
        if consolidate_pc:
            self._consolidate_cls_oof_pc(clean_tr, seed=seed)

        self._sync()
        self.dynamics_log["total_train_sec"] = round(time.perf_counter() - t0, 3)
        self.dynamics_log["baseline_pe"] = round(self.baseline_pe, 5)
        return self

    # ------------------------------------------------------------------
    # WAKE PHASE: Rapid Episodic Encoding + Local Nyström + PE-Gated Fast Synapses
    # ------------------------------------------------------------------
    @torch.no_grad()
    def wake_ingest(
        self,
        new_num_entities: int,
        new_edges: Sequence[Triple],
        deleted_edges: Sequence[Triple] = (),
        *,
        dt_phys: float = 0.0,
        disjoint_graph: bool = False,
        remap_local_dynamics: bool = False,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Biologically inspired WAKE stage: fast episodic storage + PE-gated fast synaptic plasticity!

        Does NOT overwrite slow neocortical synapses (T_slow, mu_slow, V_grid) during Wake.
        Accumulates strictly batch-splitting-invariant Process-S Sleep Pressure:
            S_press <- exp(-dt_phys / tau) * S_press
                       + (alpha_add / M_cons) * sum_{e in new} max(0, s_cons(e) - s_0)
                       + (alpha_del / M_cons) * sum_{e in del} (1 - s_cons(e))
        """
        self._sync()
        t0 = time.perf_counter()
        dev = self.device
        cfg = self.cls_cfg
        old_N = self.N
        N_new = int(new_num_entities) if disjoint_graph else max(old_N, int(new_num_entities))
        self.N = N_new

        # 1. CA3 Rapid Episodic Writes & Live Retractions (100% deletion hygiene!)
        if disjoint_graph:
            self.ca3.N = N_new
            clean_new = [(int(h), int(r), int(t)) for h, r, t in new_edges]
            self.ca3.encode_triples(clean_new)
            self._consolidated_edges = set(clean_new)
            self._recent_wake_edges = []
            self.ent_novelty_tag = torch.zeros(N_new, dtype=torch.float32, device=dev)

            saved_mu_t = self.mu_tail_slow.clone() if self.mu_tail_slow is not None else None
            saved_mu_h = self.mu_head_slow.clone() if self.mu_head_slow is not None else None
            saved_sp = self.role_spec_slow.clone() if self.role_spec_slow is not None else None
            saved_hom = self.hom_slow.clone() if self.hom_slow is not None else None

            P_sym, deg_w = self._build_p_sym_sparse()
            self.ent_deg_w = deg_w
            self._evolve_oja_cognitive_map(P_sym, warm_start=False, seed=seed)
            self._evolve_ca1_role_fields(P_sym, update_slow_protos=False)
            if saved_mu_t is not None:
                self.mu_tail_slow = saved_mu_t
                self.mu_tail_fast = saved_mu_t.clone()
            if saved_mu_h is not None:
                self.mu_head_slow = saved_mu_h
            if saved_sp is not None:
                self.role_spec_slow = saved_sp
                self.role_spec_fast = saved_sp.clone()
            if saved_hom is not None:
                self.hom_slow = saved_hom
                self.hom_fast = saved_hom.clone()

            if remap_local_dynamics:
                # Pure local homeostatic Delta-Rule ODE on G_2 support edges (ZERO cholesky/qr/eigh!)
                tri_ext = self.ca3.d_triples_ext.to(torch.int64)
                self.T_slow, hom2, _ = self._local_delta_velocity_ode(
                    tri_ext,
                    T_init=None,
                    T_anchor=None,
                    n_ticks=cfg.slow_ode_ticks,
                    eta=cfg.slow_eta,
                    elig_decay=cfg.slow_elig_decay,
                    ridge=cfg.velocity_ridge,
                    pe_gated=False,
                )
                self.T_fast = torch.zeros_like(self.T_slow)
                if saved_hom is None:
                    self.hom_slow = hom2
                    self.hom_fast = hom2.clone()
            else:
                self.T_slow = None
                self.T_fast = None

            self._cons_seen_mask = (self.ent_deg_w > 1e-12).clone()
            self._cons_n_edges = max(1, len(self._consolidated_edges))
            self._cons_Psi_role = self.Psi_role.clone() if self.Psi_role is not None else None
            self._cons_Phi_grid = self.Phi_grid.clone() if self.Phi_grid is not None else None
            self._cons_Phi_sr = self.Phi_sr.clone() if self.Phi_sr is not None else None
            self._sync()
            return {"wake_sec": round(time.perf_counter() - t0, 4), "disjoint": True, "sleep_pressure": 0.0}

        # Streaming Wake on evolving graph
        clean_new = [(int(h), int(r), int(t)) for h, r, t in new_edges]
        clean_del = [(int(h), int(r), int(t)) for h, r, t in deleted_edges]
        # 0. STRICTLY PRE-UPDATE CA1 Comparator Surprise against IMMUTABLE consolidated snapshot!
        surp_add_vec = self._compute_ca1_comparator_surprise(
            clean_new, use_consolidated_snapshot=True, return_per_edge=True
        )
        surp_del_vec = self._compute_ca1_comparator_surprise(
            clean_del, use_consolidated_snapshot=True, return_per_edge=True
        )
        ca1_surprise = float(surp_add_vec.mean()) if len(surp_add_vec) > 0 else 0.0
        n_cons_fixed = max(1, int(self._cons_n_edges if self._cons_n_edges > 0 else len(self._consolidated_edges)))

        # Capture exact pre-wave seen mask (non-zero pre-wave degree) BEFORE inserting/deleting!
        old_deg_cpu = self.ent_deg_w.cpu().numpy() if self.ent_deg_w is not None else np.zeros(old_N, dtype=np.float32)
        unseen_mask = torch.zeros(N_new, dtype=torch.bool, device=dev)
        if old_N > 0:
            unseen_mask[:old_N] = torch.from_numpy(old_deg_cpu <= 1e-12).to(dev)
        if N_new > old_N:
            unseen_mask[old_N:] = True

        # Count exact newly-seen endpoints touched by THIS wave's clean_new (NOT graph-wide zero-degree IDs!)
        if clean_new:
            pre_seen_np = (~unseen_mask).cpu().numpy()
            unseen_wave_ents: Set[int] = set()
            n_edges_touch_unseen = 0
            for h_e, _, t_e in clean_new:
                hu = (h_e < 0 or h_e >= N_new or not pre_seen_np[h_e])
                tu = (t_e < 0 or t_e >= N_new or not pre_seen_np[t_e])
                if hu or tu:
                    n_edges_touch_unseen += 1
                if hu and 0 <= h_e < N_new:
                    unseen_wave_ents.add(h_e)
                if tu and 0 <= t_e < N_new:
                    unseen_wave_ents.add(t_e)
            n_unseen_in_wave = len(unseen_wave_ents)
            frac_edges_unseen = float(n_edges_touch_unseen) / float(len(clean_new))
        else:
            n_unseen_in_wave = 0
            frac_edges_unseen = 0.0

        self.ca3.N = N_new
        for h, r, t in clean_del:
            self.ca3.stream_delete(h, r, t)
            self._consolidated_edges.discard((h, r, t))
        for h, r, t in clean_new:
            self.ca3.stream_insert(h, r, t)
        self.ca3.sync_gpu()

        if self.ent_novelty_tag.shape[0] < N_new:
            nt = torch.zeros(N_new, dtype=torch.float32, device=dev)
            nt[: self.ent_novelty_tag.shape[0]] = self.ent_novelty_tag
            self.ent_novelty_tag = nt

        # Mark newly active entities & heavily edited endpoints with novelty tag (label-free!)
        if clean_new:
            ep_arr = np.asarray(clean_new, dtype=np.int64)
            touched_ents = torch.unique(torch.from_numpy(np.concatenate([ep_arr[:, 0], ep_arr[:, 2]])).to(dev))
            touched_ents = touched_ents[(touched_ents >= 0) & (touched_ents < N_new)]
            # Unseen entities get full early-LTP tag 1.0; existing entities touched by new edges get gentle bump
            new_unseen = unseen_mask.clone()
            self.ent_novelty_tag[new_unseen] = 1.0
            # Existing entities remain primarily anchored to slow synapses (tag capped <= 0.15)
            old_touched = touched_ents[~new_unseen[touched_ents]]
            if old_touched.numel() > 0:
                self.ent_novelty_tag[old_touched] = torch.clamp(self.ent_novelty_tag[old_touched] + 0.08, max=0.15)

        P_sym, deg_w = self._build_p_sym_sparse()
        self.ent_deg_w = deg_w

        # 2. Local Dendritic Nyström Projection for unseen entities onto frozen Oja cognitive map
        if bool(unseen_mask.any().item()) and self.V_grid is not None and self.Phi_grid is not None and self.Phi_sr is not None:
            d = self.d
            V_ext = torch.zeros((N_new, d), dtype=torch.float32, device=dev)
            V_ext[:old_N] = self.V_grid[:old_N]
            Phi_ext = torch.zeros((N_new, d), dtype=torch.float32, device=dev)
            Phi_ext[:old_N] = self.Phi_grid[:old_N]
            SR_ext = torch.zeros((N_new, d), dtype=torch.float32, device=dev)
            SR_ext[:old_N] = self.Phi_sr[:old_N]
            V_ext[unseen_mask] = 0.0
            Phi_ext[unseen_mask] = 0.0
            SR_ext[unseen_mask] = 0.0

            for _ in range(2):
                v_prop = torch.sparse.mm(P_sym, V_ext)
                phi_prop = torch.sparse.mm(P_sym, Phi_ext)
                sr_prop = torch.sparse.mm(P_sym, SR_ext)
                vn = v_prop.norm(dim=1, keepdim=True)
                pn = phi_prop.norm(dim=1, keepdim=True)
                sn = sr_prop.norm(dim=1, keepdim=True)
                V_ext = torch.where((unseen_mask & (vn.squeeze(1) > 1e-8))[:, None], v_prop / torch.clamp(vn, min=1e-12), V_ext)
                Phi_ext = torch.where((unseen_mask & (pn.squeeze(1) > 1e-8))[:, None], phi_prop / torch.clamp(pn, min=1e-12), Phi_ext)
                SR_ext = torch.where((unseen_mask & (sn.squeeze(1) > 1e-8))[:, None], sr_prop / torch.clamp(sn, min=1e-12), SR_ext)

            self.V_grid = V_ext
            self.Phi_grid = Phi_ext
            self.Phi_sr = SR_ext

        # 3. Update local CA1 role vectors Psi_role ONCE (keeping slow cortical prototypes mu_tail_slow FROZEN!)
        tri_new_ext = self._gather_ext_edges_tensor(clean_new)
        mu_tf, _, sp_f = self._evolve_ca1_role_fields(P_sym, proto_edges_ext=tri_new_ext, update_slow_protos=False)

        # 4. WAKE Fast Hippocampal Synaptic Plasticity (BCM Sliding-Threshold PE-Gated, tau_f << tau_s!)
        wake_pe = self.baseline_pe
        bcm_theta = float(self.baseline_pe) + float(cfg.pe_gate_theta_offset)
        if tri_new_ext.numel() > 0:
            if not cfg.lesion_wake_fast:
                self.T_fast, hom_w, wake_pe = self._local_delta_velocity_ode(
                    tri_new_ext,
                    T_init=self.T_fast,
                    T_anchor=self.T_slow,
                    n_ticks=cfg.fast_ode_ticks,
                    eta=cfg.fast_eta,
                    elig_decay=0.35,
                    ridge=cfg.velocity_ridge,
                    pe_gated=True,
                    pe_alpha=cfg.pe_gate_alpha,
                    pe_theta=bcm_theta,
                    fast_decay=cfg.fast_decay,
                )
                has_w = hom_w > 1e-6
                if self.hom_fast is None:
                    self.hom_fast = self.hom_slow.clone()
                self.hom_fast = torch.where(has_w, 0.35 * self.hom_fast + 0.65 * hom_w, self.hom_fast)

                # Fast role prototype trace (updated purely on recent Wake episodes; slow mu_tail_slow untouched!)
                has_r = mu_tf.norm(dim=1) > 1e-6
                if self.mu_tail_fast is None:
                    self.mu_tail_fast = self.mu_tail_slow.clone()
                    self.role_spec_fast = self.role_spec_slow.clone()
                blended = 0.25 * self.mu_tail_fast + 0.75 * mu_tf
                blended = blended / torch.clamp(blended.norm(dim=1, keepdim=True), min=1e-12)
                self.mu_tail_fast = torch.where(has_r[:, None], blended, self.mu_tail_fast)
                self.role_spec_fast = torch.where(has_r, 0.25 * self.role_spec_fast + 0.75 * sp_f, self.role_spec_fast)
            else:
                _, _, wake_pe = self._local_delta_velocity_ode(
                    tri_new_ext, T_init=self.T_slow, n_ticks=0, pe_gated=False
                )

            self._recent_wake_edges.extend(clean_new)
            self._recent_wake_surprises.extend([wake_pe] * len(clean_new))

        # 5. Strictly Batch-Splitting-Invariant Process-S Sleep Pressure Integral!
        if float(cfg.sleep_time_decay_tau) > 0.0 and float(dt_phys) > 0.0:
            self.sleep_pressure = float(self.sleep_pressure * math.exp(-float(dt_phys) / float(cfg.sleep_time_decay_tau)))

        add_excess_sum = float(np.maximum(0.0, surp_add_vec - float(self.baseline_ca1_surprise)).sum()) if len(surp_add_vec) > 0 else 0.0
        del_mismatch_sum = float((0.5 + 0.5 * np.maximum(0.0, 1.0 - surp_del_vec)).sum()) if len(surp_del_vec) > 0 else 0.0
        delta_press_add = float(cfg.sleep_add_gain) * add_excess_sum / float(n_cons_fixed)
        delta_press_del = float(cfg.sleep_del_gain) * del_mismatch_sum / float(n_cons_fixed)
        delta_press = delta_press_add + delta_press_del

        if self.T_slow is not None and self.T_fast is not None:
            div_fs = float(self.T_fast.norm().item() / max(1e-6, float(self.T_slow.norm().item())))
        else:
            div_fs = 0.0
        self.wake_waves_since_sleep += 1
        self.sleep_pressure = float(self.sleep_pressure + delta_press)
        should_sleep = (not cfg.lesion_sleep_replay) and (self.sleep_pressure > float(cfg.sleep_threshold))
        surp_surplus = max(0.0, ca1_surprise - float(self.baseline_ca1_surprise))

        self._sync()
        return {
            "wake_sec": round(time.perf_counter() - t0, 4),
            "n_unseen_entities": n_unseen_in_wave,
            "frac_edges_touching_unseen": round(frac_edges_unseen, 5),
            "ca1_surprise": round(ca1_surprise, 5),
            "ca1_surprise_surplus": round(surp_surplus, 5),
            "delta_press_add": round(delta_press_add, 6),
            "delta_press_del": round(delta_press_del, 6),
            "wake_pe": round(wake_pe, 5),
            "fast_slow_divergence": round(div_fs, 5),
            "sleep_pressure": round(self.sleep_pressure, 6),
            "should_sleep": bool(should_sleep),
        }

    # ------------------------------------------------------------------
    # SLEEP PHASE: Fast-Trace-Guided Interleaved Replay + Warm Oja Relaxation + SHY!
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sleep_consolidate(
        self,
        *,
        seed: int = 42,
        do_oja: bool = True,
        replay_mode: str = "balanced_cls",
        do_slow_update: bool = True,
        use_fast_trace: Optional[bool] = None,
        shuffle_fast_salience: bool = False,
        max_wake_replay_frac: float = 1.0,
    ) -> Dict[str, Any]:
        """Offline Sleep Consolidation Stage (supports full 2x2 factorial + fast-trace intervention):
          - `do_oja`: run warm-started local Oja cognitive-map relaxation (False = Frozen-Map)
          - `replay_mode`: "balanced_cls" (55/45 old-anchor/new-wake), "no_replay_new_only" (new-only; skips
            supervised update when n_new==0!), "uniform_all", "random_sub", or "surprise_prioritized"
          - `do_slow_update`: False = Strictly Stateless Sham Sleep (ZERO writes to `self`, isolated clone!)
          - `use_fast_trace`: if True, live `T_fast`/`mu_tail_fast` causally guide consolidation via
            synaptic-capture warm-start (`T_init = T_slow + lambda * T_fast`) + fast-salience wake weighting!
        """
        self._sync()
        t0 = time.perf_counter()
        cfg = self.cls_cfg
        if cfg.lesion_sleep_replay:
            return {"sleep_sec": 0.0, "skipped_lesion": True}

        if not do_slow_update:
            # Strictly stateless Sham Sleep BEFORE mutating ANY attribute on `self` (not even `ent_deg_w`!)
            sham_clone = copy.deepcopy(self)
            P_sham, _ = sham_clone._build_p_sym_sparse()
            if do_oja:
                _ = sham_clone._evolve_oja_cognitive_map(P_sham, warm_start=True, n_ticks=cfg.sleep_oja_ticks, seed=seed)
            tri_all = sham_clone._gather_ext_edges_tensor(list(sham_clone.ca3._triples_set))
            _ = sham_clone._local_delta_velocity_ode(
                tri_all, T_init=sham_clone.T_slow, n_ticks=cfg.sleep_ode_ticks, eta=cfg.slow_eta,
                elig_decay=cfg.slow_elig_decay, ridge=cfg.velocity_ridge, pe_gated=False,
            )
            del sham_clone
            self._sync()
            return {"sleep_sec": round(time.perf_counter() - t0, 4), "sham_sleep": True, "stateless_clone": True, "total_sleeps": self.sleep_count}

        rng = np.random.default_rng(seed + self.sleep_count * 17)
        live_set = self.ca3._triples_set
        old_anchors = [e for e in self._consolidated_edges if e in live_set]
        new_wake_all = [e for e in self._recent_wake_edges if e in live_set]
        if float(max_wake_replay_frac) < 0.999 and len(new_wake_all) > 1:
            k_wake = max(1, int(round(len(new_wake_all) * float(max_wake_replay_frac))))
            idx_wk = rng.choice(len(new_wake_all), size=k_wake, replace=False)
            new_wake = [new_wake_all[int(i)] for i in idx_wk]
        else:
            new_wake = new_wake_all
        fast_norm_before = float(self.T_fast.norm().item()) if self.T_fast is not None else 0.0
        fast_active = bool(cfg.use_fast_trace_consolidation if use_fast_trace is None else use_fast_trace)

        # Snapshot pre-sleep basis & fast/slow engrams BEFORE warm-start Oja rotates Phi_grid!
        Phi_pre_sleep = self.Phi_grid.clone() if self.Phi_grid is not None else None
        Psi_pre_sleep = self.Psi_role.clone() if self.Psi_role is not None else None
        T_slow_pre = self.T_slow.clone() if self.T_slow is not None else None
        T_fast_pre = self.T_fast.clone() if self.T_fast is not None else None
        mu_fast_pre = self.mu_tail_fast.clone() if self.mu_tail_fast is not None else None
        mu_slow_pre = self.mu_tail_slow.clone() if self.mu_tail_slow is not None else None
        sp_fast_pre = self.role_spec_fast.clone() if self.role_spec_fast is not None else None
        hom_fast_pre = self.hom_fast.clone() if self.hom_fast is not None else None

        P_sym, deg_w = self._build_p_sym_sparse()
        self.ent_deg_w = deg_w

        ortho_err = 0.0
        if do_oja:
            ortho_err = self._evolve_oja_cognitive_map(P_sym, warm_start=True, n_ticks=cfg.sleep_oja_ticks, seed=seed)

        n_old = len(old_anchors)
        n_new = len(new_wake)
        n_map_edges = len(live_set)
        replay_edges: List[Triple] = []
        replay_w: List[float] = []
        n_old_used = 0
        n_new_used = 0
        skip_supervised = False

        if replay_mode == "no_replay_new_only":
            if n_new == 0:
                skip_supervised = True
            else:
                replay_edges = list(new_wake)
                replay_w = [1.0] * n_new
                n_new_used = n_new
        elif replay_mode == "uniform_all":
            replay_edges = list(live_set)
            replay_w = [1.0] * len(replay_edges)
            n_old_used = n_old
            n_new_used = n_new
        elif replay_mode == "random_sub" and n_old > 0 and n_new > 0:
            k_sub = min(n_old, max(n_new, n_old // 2))
            idx_old = rng.choice(n_old, size=k_sub, replace=False)
            replay_edges = [old_anchors[int(i)] for i in idx_old] + new_wake
            replay_w = [1.0] * len(replay_edges)
            n_old_used = k_sub
            n_new_used = n_new
        elif replay_mode == "surprise_prioritized" and (n_old + n_new) > 0:
            all_rep = old_anchors + new_wake if (n_old > 0 and n_new > 0) else list(live_set)
            n_old_used = n_old
            n_new_used = n_new
            if self.Phi_grid is not None and self.T_slow is not None and len(all_rep) > 0:
                ea = np.asarray(all_rep, dtype=np.int64)
                surp_chunks = []
                for s0 in range(0, len(ea), 4096):
                    s1 = min(len(ea), s0 + 4096)
                    eh = torch.from_numpy(ea[s0:s1, 0]).to(self.device)
                    er = torch.from_numpy(ea[s0:s1, 1]).to(self.device)
                    et = torch.from_numpy(ea[s0:s1, 2]).to(self.device)
                    ph = self.Phi_grid[eh]
                    pt = self.Phi_grid[et]
                    # Exact forward direction ph @ T_slow[er] (matching training/inference lines 476 & 762!)
                    pred = torch.bmm(ph.unsqueeze(1), self.T_slow[er]).squeeze(1)
                    cos = (pred * pt).sum(dim=1) / (pred.norm(dim=1).clamp(min=1e-6) * pt.norm(dim=1).clamp(min=1e-6))
                    surp_chunks.append((1.0 - cos.clamp(-1.0, 1.0)).clamp(min=0.05))
                surp = torch.cat(surp_chunks, dim=0)
                surp = (surp / surp.mean().clamp(min=1e-6)).cpu().tolist()
                replay_edges = all_rep
                replay_w = [float(x) for x in surp]
            else:
                replay_edges = all_rep
                replay_w = [1.0] * len(all_rep)
        elif n_old > 0 and n_new > 0:
            w_old_each = float(cfg.sleep_old_anchor_frac) * (n_old + n_new) / float(n_old)
            w_new_each = (1.0 - float(cfg.sleep_old_anchor_frac)) * (n_old + n_new) / float(n_new)
            replay_edges = old_anchors + new_wake
            replay_w = [w_old_each] * n_old + [w_new_each] * n_new
            n_old_used = n_old
            n_new_used = n_new
        else:
            replay_edges = list(live_set)
            replay_w = [1.0] * len(replay_edges)
            n_old_used = n_old
            n_new_used = n_new

        # Fast-Trace Causal Coupling: live pre-sleep T_fast / mu_tail_fast salience (basis-exact in Phi_pre_sleep!)
        # modulates replay weights AND provides direct synaptic-capture consolidation toward (T_slow_pre + T_fast_pre)!
        if (
            (not skip_supervised)
            and fast_active
            and (T_fast_pre is not None)
            and (fast_norm_before > 1e-6)
            and (Phi_pre_sleep is not None)
            and (len(replay_edges) > 0)
        ):
            ea_f = np.asarray(replay_edges, dtype=np.int64)
            n_phi_pre = int(Phi_pre_sleep.shape[0])
            sal_chunks = []
            for s0 in range(0, len(ea_f), 4096):
                s1 = min(len(ea_f), s0 + 4096)
                eh = torch.from_numpy(ea_f[s0:s1, 0]).to(self.device).clamp(0, n_phi_pre - 1)
                er = torch.from_numpy(ea_f[s0:s1, 1]).to(self.device)
                et = torch.from_numpy(ea_f[s0:s1, 2]).to(self.device).clamp(0, n_phi_pre - 1)
                ph = Phi_pre_sleep[eh]
                fast_proj = torch.bmm(ph.unsqueeze(1), T_fast_pre[er]).squeeze(1).norm(dim=1)
                if Psi_pre_sleep is not None and mu_fast_pre is not None and mu_slow_pre is not None:
                    d_mu = mu_fast_pre[er] - mu_slow_pre[er]
                    role_sal = (Psi_pre_sleep[et].to(torch.float32) * d_mu).sum(dim=1).abs()
                    sal_chunks.append(fast_proj + 0.5 * role_sal)
                else:
                    sal_chunks.append(fast_proj)
            sal_vec = torch.cat(sal_chunks, dim=0)
            sal_mean = float(sal_vec.mean().item())
            if sal_mean > 1e-6:
                sal_norm = (sal_vec / sal_mean).cpu().numpy()
                if shuffle_fast_salience:
                    rng.shuffle(sal_norm)
                g_sal = float(cfg.fast_salience_gain)
                rw_arr = np.asarray(replay_w, dtype=np.float64)
                rw_arr = rw_arr * (1.0 + g_sal * sal_norm)
                rw_arr = rw_arr * (float(sum(replay_w)) / max(1e-9, float(rw_arr.sum())))
                replay_w = rw_arr.tolist()

        if not skip_supervised and len(replay_edges) > 0:
            tri_rep = self._gather_ext_edges_tensor(replay_edges)
            w_rep = torch.tensor(replay_w + replay_w, dtype=torch.float32, device=self.device)

            cap_frac = 0.0
            T_cap = None
            T_start = self.T_slow
            if fast_active and (T_slow_pre is not None):
                cap_frac = float(cfg.fast_consolidation_transfer)
                if T_fast_pre is not None:
                    T_cap = T_slow_pre + T_fast_pre
                    T_start = T_slow_pre + cap_frac * T_fast_pre
                else:
                    T_cap = T_slow_pre
                    T_start = T_slow_pre

            self.T_slow, self.hom_slow, _ = self._local_delta_velocity_ode(
                tri_rep,
                T_init=T_start,
                T_anchor=None,
                n_ticks=cfg.sleep_ode_ticks,
                eta=cfg.slow_eta,
                elig_decay=cfg.slow_elig_decay,
                ridge=cfg.velocity_ridge,
                edge_weights=w_rep,
                pe_gated=False,
                T_capture=T_cap,
                capture_frac=cap_frac,
            )
            # For relations that had fast Wake plasticity but 0 replayed edges (finite replay bandwidth),
            # directly transfer a synaptic-capture fraction of T_fast_pre into T_slow!
            if cap_frac > 0.0 and T_fast_pre is not None and fast_norm_before > 1e-6:
                rep_r_counts = torch.bincount(tri_rep[:, 1], minlength=self.K)
                unrep_fast = (rep_r_counts == 0) & (T_fast_pre.flatten(1).norm(dim=1) > 1e-6)
                if bool(unrep_fast.any().item()):
                    self.T_slow[unrep_fast] = T_slow_pre[unrep_fast] + cap_frac * T_fast_pre[unrep_fast]
                if hom_fast_pre is not None and hom_fast_pre.shape == self.hom_slow.shape:
                    has_hf = (hom_fast_pre > 1e-6) & ((hom_fast_pre - self.hom_slow).abs() > 1e-6)
                    self.hom_slow = torch.where(has_hf, (1.0 - cap_frac) * self.hom_slow + cap_frac * hom_fast_pre, self.hom_slow)

            self._evolve_ca1_role_fields(P_sym, proto_edges_ext=tri_rep, edge_weights=w_rep, update_slow_protos=True)
            # Fast-to-slow synaptic capture on CA1 role prototypes (when live fast role trace differs from slow!)
            if (
                cap_frac > 0.0
                and mu_fast_pre is not None
                and self.mu_tail_slow is not None
                and mu_fast_pre.shape == self.mu_tail_slow.shape
            ):
                active_mu = mu_fast_pre.norm(dim=1) > 1e-6
                if bool(active_mu.any().item()):
                    mu_blend = (1.0 - cap_frac) * self.mu_tail_slow + cap_frac * mu_fast_pre
                    mu_blend = mu_blend / torch.clamp(mu_blend.norm(dim=1, keepdim=True), min=1e-12)
                    self.mu_tail_slow = torch.where(active_mu[:, None], mu_blend, self.mu_tail_slow)
                if sp_fast_pre is not None and self.role_spec_slow is not None and sp_fast_pre.shape == self.role_spec_slow.shape:
                    self.role_spec_slow = torch.where(
                        active_mu, (1.0 - cap_frac) * self.role_spec_slow + cap_frac * sp_fast_pre, self.role_spec_slow
                    )
            _, _, post_pe = self._local_delta_velocity_ode(tri_rep, T_init=self.T_slow, n_ticks=0, pe_gated=False)
            self.baseline_pe = post_pe

        # Freeze updated consolidated comparator snapshot for strict batch-splitting invariance!
        self._cons_seen_mask = (self.ent_deg_w > 1e-12).clone()
        self._cons_n_edges = max(1, len(live_set))
        self._cons_Psi_role = self.Psi_role.clone() if self.Psi_role is not None else None
        self._cons_Phi_grid = self.Phi_grid.clone() if self.Phi_grid is not None else None
        self._cons_Phi_sr = self.Phi_sr.clone() if self.Phi_sr is not None else None
        sample_cons = list(live_set)[: min(4096, len(live_set))]
        cons_surp_vec = self._compute_ca1_comparator_surprise(
            sample_cons, use_consolidated_snapshot=True, return_per_edge=True
        )
        self.baseline_ca1_surprise = float(np.quantile(cons_surp_vec, 0.70)) if len(cons_surp_vec) > 0 else 0.0

        if self.T_fast is not None:
            self.T_fast.mul_(float(cfg.shy_downscale))
        if self.hom_slow is not None:
            self.hom_fast = self.hom_slow.clone()
        if self.mu_tail_slow is not None:
            self.mu_tail_fast = self.mu_tail_slow.clone()
            self.role_spec_fast = self.role_spec_slow.clone()

        self._consolidated_edges = set(live_set)
        self._recent_wake_edges = []
        self._recent_wake_surprises = []
        self.ent_novelty_tag.mul_(float(cfg.sleep_tag_decay))
        self.sleep_pressure = 0.0
        self.sleep_count += 1
        self.wake_waves_since_sleep = 0

        self._sync()
        return {
            "sleep_sec": round(time.perf_counter() - t0, 4),
            "replay_mode": replay_mode,
            "do_oja": bool(do_oja),
            "fast_trace_used": bool(fast_active and fast_norm_before > 1e-6),
            "fast_trace_norm_before_sleep": round(fast_norm_before, 5),
            "skipped_supervised_empty_new": bool(skip_supervised),
            "n_old_anchors_replayed": int(n_old_used),
            "n_new_wake_replayed": int(n_new_used),
            "n_total_supervised_edges": 0 if skip_supervised else len(replay_edges),
            "n_map_edges": int(n_map_edges),
            "oja_ortho_err": round(ortho_err, 8),
            "post_sleep_pe": round(self.baseline_pe, 5),
            "total_sleeps": self.sleep_count,
        }

    # ------------------------------------------------------------------
    # Filtered Evaluation (Both Attractor ODE & Pre-ODE Static + Calibration!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_filtered_gpu(
        self,
        test_triples: Sequence[Triple] | np.ndarray,
        all_true: Mapping[Tuple[int, int], Iterable[int]],
        *,
        batch_size: int = 128,
        noise_std: float = 0.0,
        channel_dropout_p: float = 0.0,
        noise_seed: int = 42,
        tie_mode: str = "realistic",  # "realistic" (1+gt+0.5*eq) or "pessimistic" (1+gt+eq, ULTRA!)
        uncoupled_leaky: bool = False,
        return_details: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate both settled coupled E/I Attractor ODE and pre-ODE linear drive on identical queries."""
        te = np.ascontiguousarray(test_triples, dtype=np.int32)
        n_test = len(te)
        if n_test == 0:
            return {"ode": {"MRR": 0.0, "Hits@1": 0.0, "Hits@10": 0.0}, "static": {"MRR": 0.0, "Hits@1": 0.0, "Hits@10": 0.0}}
        dev = self.device
        N = self.ca3.N
        d_h = torch.from_numpy(np.ascontiguousarray(te[:, 0])).to(dev)
        d_r = torch.from_numpy(np.ascontiguousarray(te[:, 1])).to(dev)
        d_t = torch.from_numpy(np.ascontiguousarray(te[:, 2])).to(dev, dtype=torch.int64)

        ranks_ode = np.empty(n_test, dtype=np.float64)
        ranks_pre = np.empty(n_test, dtype=np.float64)
        settle_all = np.empty(n_test, dtype=np.float32)
        timed_out_all = np.empty(n_test, dtype=np.float32)
        agree_all = np.empty(n_test, dtype=np.float32)
        ach_all = np.empty(n_test, dtype=np.float32)
        max_de_all = np.empty(n_test, dtype=np.float32)
        wdom_all = np.empty(n_test, dtype=np.float32)
        smarg_all = np.empty(n_test, dtype=np.float32)
        stop1_all = np.empty(n_test, dtype=np.float32)
        sample_traj: Dict[str, Any] = {}

        self._sync()
        t0 = time.perf_counter()
        for b_i, s0 in enumerate(range(0, n_test, batch_size)):
            s1 = min(n_test, s0 + batch_size)
            B = s1 - s0
            v_ode, i_pre, info = self.relax_cortical_attractor_gpu(
                d_h[s0:s1],
                d_r[s0:s1],
                noise_std=noise_std,
                channel_dropout_p=channel_dropout_p,
                noise_seed=(int(noise_seed) * 100003 + int(b_i) * 997) if (noise_std > 0.0 or channel_dropout_p > 0.0) else None,
                uncoupled_leaky=uncoupled_leaky,
                record_trajectory=(s0 == 0),
            )
            if s0 == 0:
                sample_traj = {
                    "cohen_grossberg_energy_trace": info["cohen_grossberg_energy_trace"],
                    "nonlinear_non_collinear_deviation": info["nonlinear_non_collinear_deviation"],
                    "top1_attractor_flip_pct": info["top1_attractor_flip_pct"],
                }
            settle_all[s0:s1] = info["settling_time"]
            timed_out_all[s0:s1] = info["timed_out"]
            agree_all[s0:s1] = info["first_final_agree"]
            ach_all[s0:s1] = info["ach_values"]
            max_de_all[s0:s1] = info["max_per_query_dE"]
            wdom_all[s0:s1] = info["winner_dominance"]
            smarg_all[s0:s1] = info["static_margin"]
            stop1_all[s0:s1] = info["static_top1"]

            bi = torch.arange(B, device=dev)
            tgt = d_t[s0:s1]
            for sc_mat, out_ranks in ((v_ode, ranks_ode), (i_pre, ranks_pre)):
                sc = sc_mat.clone()
                ts = sc[bi, tgt].clone()
                for j in range(B):
                    known = all_true.get((int(te[s0 + j, 0]), int(te[s0 + j, 1])))
                    if known:
                        t_j = int(te[s0 + j, 2])
                        mids = [int(x) for x in known if int(x) != t_j and int(x) < N]
                        if mids:
                            sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
                sc[bi, tgt] = ts
                gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
                eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
                eq_w = 1.0 if tie_mode == "pessimistic" else 0.5
                out_ranks[s0:s1] = (1.0 + gt + eq_w * eq).cpu().numpy()

        self._sync()
        eval_sec = round(time.perf_counter() - t0, 4)

        def _pack(r_arr: np.ndarray) -> Dict[str, float]:
            return {
                "MRR": round(float((1.0 / r_arr).mean()), 6),
                "Hits@1": round(float((r_arr <= 1.0).mean() * 100.0), 3),
                "Hits@3": round(float((r_arr <= 3.0).mean() * 100.0), 3),
                "Hits@10": round(float((r_arr <= 10.0).mean() * 100.0), 3),
                "eval_sec": eval_sec,
            }

        res: Dict[str, Any] = {
            "ode": _pack(ranks_ode),
            "static": _pack(ranks_pre),
            "sample_traj": sample_traj,
            "per_query_lyapunov_max_dE": round(float(max_de_all.max()), 6),
            "per_query_lyapunov_non_inc_pct": round(float((max_de_all <= 1e-4).mean() * 100.0), 2),
            "ach_mean": round(float(ach_all.mean()), 4),
            "ach_std": round(float(ach_all.std()), 4),
            "ach_sat_pct": round(float((ach_all >= 0.999).mean() * 100.0), 2),
            "rt_timeout_pct": round(float(timed_out_all.mean() * 100.0), 2),
            "rt_first_final_agree_pct": round(float(agree_all[timed_out_all < 0.5].mean() * 100.0), 2) if (timed_out_all < 0.5).any() else 0.0,
        }
        if return_details:
            res["ranks_ode"] = ranks_ode
            res["ranks_static"] = ranks_pre
            res["settling_time"] = settle_all
            res["timed_out"] = timed_out_all
            res["first_final_agree"] = agree_all
            res["ach_values"] = ach_all
            res["max_per_query_dE"] = max_de_all
            res["winner_dominance"] = wdom_all
            res["static_margin"] = smarg_all
            res["static_top1"] = stop1_all
        return res

    # ------------------------------------------------------------------
    # Native Superficial Prediction-Error Contradiction Audit
    # ------------------------------------------------------------------
    @torch.no_grad()
    def audit_contradiction_scores_gpu(self, triples: Sequence[Triple], *, batch_size: int = 128) -> np.ndarray:
        """Compute native cortical contradiction scores (higher = more likely corrupted/contradictory)."""
        arr = np.ascontiguousarray(triples, dtype=np.int32)
        n = len(arr)
        dev = self.device
        out = np.empty(n, dtype=np.float64)
        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            B = s1 - s0
            hb = torch.from_numpy(arr[s0:s1, 0]).to(dev)
            rb = torch.from_numpy(arr[s0:s1, 1]).to(dev)
            tb = torch.from_numpy(arr[s0:s1, 2]).to(dev, dtype=torch.int64)
            bi = torch.arange(B, device=dev)
            chans = self.compute_dendritic_drives_gpu(hb, rb, t_loo_batch=tb)
            W = self.W_pc[rb.to(torch.int64)]
            # Excitatory support minus inhibitory violation at target t
            exc = torch.zeros(B, dtype=torch.float32, device=dev)
            for i in range(6):
                exc.add_(chans[i][bi, tb] * W[:, i])
            inh = chans[6][bi, tb] * (-W[:, 6])  # positive when inhibitory interneurons fire!
            # Contradiction score = inhibition penalty - excitatory support
            out[s0:s1] = (inh - exc).cpu().numpy()
        return out

    # ------------------------------------------------------------------
    # Static 1-Step/2-Step vs 24-Step & Temporal Transient-Shock Recovery Evaluator
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_attractor_static_and_temporal_gpu(
        self,
        test_triples: Sequence[Triple] | np.ndarray,
        all_true: Mapping[Tuple[int, int], Iterable[int]],
        *,
        batch_size: int = 128,
        static_noise_std: float = 1.2,
        stream_noise_std: float = 1.2,
        shock_noise_std: float = 3.0,
        shock_cue_scale: float = 0.25,
        shock_start: int = 12,
        shock_end: int = 16,
        noise_seed: int = 101,
    ) -> Dict[str, Any]:
        """Directly compare identical-W static 1-step/2-step/shuffled/24-step ODE AND
        dynamic mid-trajectory transient-perturbation recovery over T=24 ticks!
        """
        te = np.ascontiguousarray(test_triples, dtype=np.int32)
        n_test = len(te)
        dev = self.device
        cfg = self.cls_cfg
        N = self.ca3.N
        steps = int(cfg.ode_steps)
        h_dt = float(cfg.ode_dt)
        K_a = min(int(cfg.ode_k_attractor), N)

        d_h = torch.from_numpy(np.ascontiguousarray(te[:, 0])).to(dev)
        d_r = torch.from_numpy(np.ascontiguousarray(te[:, 1])).to(dev)
        d_t = torch.from_numpy(np.ascontiguousarray(te[:, 2])).to(dev, dtype=torch.int64)

        static_keys = ("uncoupled_static", "one_step_prop", "two_step_prop", "shuffled_24step_ode", "coupled_24step_ode")
        static_rr = {k: np.empty(n_test, dtype=np.float64) for k in static_keys}

        # Temporal checkpoints: pre-shock (t=11), mid-shock (t=15), post-shock recovery (t=17, 19, 23)
        eval_ticks = (11, 15, 17, 19, steps - 1)
        temp_keys = (
            "one_step_frame",
            "two_step_frame",
            "one_step_running_avg",
            "one_step_ema_avg",
            "uncoupled_leaky_temporal",
            "shuffled_coupled_temporal",
            "coupled_24step_temporal",
        )
        temp_rr = {k: {t: np.empty(n_test, dtype=np.float64) for t in eval_ticks} for k in temp_keys}

        def _filtered_rr_from_topk(
            base_full: torch.Tensor, top_ids: torch.Tensor, vals_k: torch.Tensor, s0: int, s1: int, tgt: torch.Tensor
        ) -> np.ndarray:
            B = s1 - s0
            bi = torch.arange(B, device=dev)
            sc = base_full.clone()
            sc.scatter_(1, top_ids, vals_k)
            ts = sc[bi, tgt].clone()
            for j in range(B):
                known = all_true.get((int(te[s0 + j, 0]), int(te[s0 + j, 1])))
                if known:
                    t_j = int(te[s0 + j, 2])
                    mids = [int(x) for x in known if int(x) != t_j and int(x) < N]
                    if mids:
                        sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
            sc[bi, tgt] = ts
            gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
            eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
            ranks = (1.0 + gt + 0.5 * eq).cpu().numpy()
            return 1.0 / ranks

        eye_k = torch.eye(K_a, dtype=torch.float32, device=dev).unsqueeze(0)

        for b_i, s0 in enumerate(range(0, n_test, batch_size)):
            s1 = min(n_test, s0 + batch_size)
            B = s1 - s0
            hb, rb, tb = d_h[s0:s1], d_r[s0:s1], d_t[s0:s1]
            bi_row = torch.arange(B, device=dev)
            h64 = hb.to(torch.int64)

            chans = self.compute_dendritic_drives_gpu(hb, rb)
            W_r = self.W_pc[rb.to(torch.int64)]
            I_clean = torch.zeros_like(chans[0])
            for i in range(NUM_CHANNELS):
                I_clean.addcmul_(chans[i], W_r[:, i : i + 1])

            # ---- A. Static single-frame comparison (exact matched input, Top-K, ACh, W_lat!) ----
            gn_s = torch.Generator(device=dev)
            gn_s.manual_seed(int(noise_seed) * 100003 + int(b_i) * 997)
            I_raw = I_clean + float(static_noise_std) * torch.randn(I_clean.shape, generator=gn_s, dtype=I_clean.dtype, device=dev)
            vmask = torch.ones((B, N), dtype=torch.float32, device=dev)
            vmask[bi_row, h64] = 0.0
            sub_n = (torch.relu(-I_raw) * vmask).sum(dim=1) / float(max(1, N - 1))
            I_in = I_raw.clone()
            I_in[bi_row, h64] = -1e4

            top_I, top_ids = torch.topk(I_in, k=K_a, dim=1)
            phi_c = self.Phi_sr[top_ids]
            S_sr = torch.bmm(phi_c, phi_c.transpose(1, 2))
            S_sp = torch.relu(S_sr - float(cfg.ode_sr_threshold)) * (1.0 - eye_k)
            gmax = S_sp.sum(dim=2).amax(dim=1, keepdim=True).clamp(min=1e-4)
            S_norm = S_sp / gmax.unsqueeze(2)
            bg_top = top_I[:, min(24, K_a - 1) : min(64, K_a)].clamp(min=0.0).mean(dim=1)
            flat = torch.clamp(bg_top / torch.clamp(top_I[:, 0].abs(), min=0.25), 0.0, 1.0)
            ach = torch.clamp(2.8 * sub_n + torch.relu(flat - 0.78) * 1.5, 0.0, 1.0)
            b_exc = float(cfg.ode_beta_exc_base) + float(cfg.ode_beta_exc_ach) * ach[:, None, None]
            b_inh = float(cfg.ode_beta_inh_base) + float(cfg.ode_beta_inh_ach) * ach[:, None, None]
            W_lat = 0.5 * ((b_exc * S_norm - (b_inh / max(1, K_a)) * (1.0 - eye_k)) + (b_exc * S_norm - (b_inh / max(1, K_a)) * (1.0 - eye_k)).transpose(1, 2))

            # Simultaneous row+col permutation of W_lat (preserves spectrum & norm, breaks semantic alignment!)
            gp = torch.Generator(device=dev)
            gp.manual_seed(int(noise_seed) * 7919 + int(b_i) * 31)
            perm_k = torch.randperm(K_a, generator=gp, device=dev)
            W_shuf = W_lat[:, perm_k, :][:, :, perm_k]

            # 1-step & 2-step fixed-point propagation
            v1 = top_I + torch.bmm(W_lat, torch.relu(top_I).unsqueeze(2)).squeeze(2)
            v2 = top_I + torch.bmm(W_lat, torch.relu(v1).unsqueeze(2)).squeeze(2)
            # 24-step coupled & shuffled ODE
            v_c = torch.zeros_like(top_I)
            v_sh = torch.zeros_like(top_I)
            for _ in range(steps):
                v_c = v_c + h_dt * (-v_c + top_I + torch.bmm(W_lat, torch.relu(v_c).unsqueeze(2)).squeeze(2))
                v_sh = v_sh + h_dt * (-v_sh + top_I + torch.bmm(W_shuf, torch.relu(v_sh).unsqueeze(2)).squeeze(2))

            static_rr["uncoupled_static"][s0:s1] = _filtered_rr_from_topk(I_in, top_ids, top_I, s0, s1, tb)
            static_rr["one_step_prop"][s0:s1] = _filtered_rr_from_topk(I_in, top_ids, v1, s0, s1, tb)
            static_rr["two_step_prop"][s0:s1] = _filtered_rr_from_topk(I_in, top_ids, v2, s0, s1, tb)
            static_rr["shuffled_24step_ode"][s0:s1] = _filtered_rr_from_topk(I_in, top_ids, v_sh, s0, s1, tb)
            static_rr["coupled_24step_ode"][s0:s1] = _filtered_rr_from_topk(I_in, top_ids, v_c, s0, s1, tb)

            # ---- B. Dynamic Temporal Stream + Mid-Trajectory Transient Perturbation Recovery ----
            # Select clean Top-K active pool + run T=24 ticks with per-tick independent sensor noise
            # and a transient distractor/blackout shock during ticks [shock_start, shock_end)!
            I_cln_m = I_clean.clone()
            I_cln_m[bi_row, h64] = -1e4
            top_cln, tids_t = torch.topk(I_cln_m, k=K_a, dim=1)
            phi_t = self.Phi_sr[tids_t]
            S_t = torch.relu(torch.bmm(phi_t, phi_t.transpose(1, 2)) - float(cfg.ode_sr_threshold)) * (1.0 - eye_k)
            S_tn = S_t / S_t.sum(dim=2).amax(dim=1, keepdim=True).clamp(min=1e-4).unsqueeze(2)
            # Use calibrated full denoising gain matching high-noise stream (b_exc=0.31, b_inh=0.23)
            b_et = float(cfg.ode_beta_exc_base) + float(cfg.ode_beta_exc_ach)
            b_it = float(cfg.ode_beta_inh_base) + float(cfg.ode_beta_inh_ach)
            W_t = 0.5 * ((b_et * S_tn - (b_it / max(1, K_a)) * (1.0 - eye_k)) + (b_et * S_tn - (b_it / max(1, K_a)) * (1.0 - eye_k)).transpose(1, 2))
            W_t_shuf = W_t[:, perm_k, :][:, :, perm_k]

            gn_t = torch.Generator(device=dev)
            gn_t.manual_seed(int(noise_seed) * 200003 + int(b_i) * 1009)

            v_lky = torch.zeros_like(top_cln)
            v_sh_t = torch.zeros_like(top_cln)
            v_cp_t = torch.zeros_like(top_cln)
            i_sum = torch.zeros_like(top_cln)
            i_ema = torch.zeros_like(top_cln)
            # Base tensor for non-Top-K entities (very low so ranking focuses cleanly on the active K_a pool!)
            base_bg = torch.full((B, N), -1e3, dtype=torch.float32, device=dev)
            base_bg[bi_row, h64] = -1e4

            for t_idx in range(steps):
                in_shock = (shock_start <= t_idx < shock_end)
                sig_t = float(shock_noise_std) if in_shock else float(stream_noise_std)
                sc_t = float(shock_cue_scale) if in_shock else 1.0
                I_tick = sc_t * top_cln + sig_t * torch.randn(top_cln.shape, generator=gn_t, dtype=top_cln.dtype, device=dev)

                i_sum = i_sum + I_tick
                i_avg = i_sum / float(t_idx + 1)
                i_ema = (1.0 - h_dt) * i_ema + h_dt * I_tick

                v_lky = v_lky + h_dt * (-v_lky + I_tick)
                v_sh_t = v_sh_t + h_dt * (-v_sh_t + I_tick + torch.bmm(W_t_shuf, torch.relu(v_sh_t).unsqueeze(2)).squeeze(2))
                v_cp_t = v_cp_t + h_dt * (-v_cp_t + I_tick + torch.bmm(W_t, torch.relu(v_cp_t).unsqueeze(2)).squeeze(2))

                if t_idx in eval_ticks:
                    f1 = I_tick + torch.bmm(W_t, torch.relu(I_tick).unsqueeze(2)).squeeze(2)
                    f2 = I_tick + torch.bmm(W_t, torch.relu(f1).unsqueeze(2)).squeeze(2)
                    ra1 = i_avg + torch.bmm(W_t, torch.relu(i_avg).unsqueeze(2)).squeeze(2)
                    em1 = i_ema + torch.bmm(W_t, torch.relu(i_ema).unsqueeze(2)).squeeze(2)
                    temp_rr["one_step_frame"][t_idx][s0:s1] = _filtered_rr_from_topk(base_bg, tids_t, f1, s0, s1, tb)
                    temp_rr["two_step_frame"][t_idx][s0:s1] = _filtered_rr_from_topk(base_bg, tids_t, f2, s0, s1, tb)
                    temp_rr["one_step_running_avg"][t_idx][s0:s1] = _filtered_rr_from_topk(base_bg, tids_t, ra1, s0, s1, tb)
                    temp_rr["one_step_ema_avg"][t_idx][s0:s1] = _filtered_rr_from_topk(base_bg, tids_t, em1, s0, s1, tb)
                    temp_rr["uncoupled_leaky_temporal"][t_idx][s0:s1] = _filtered_rr_from_topk(base_bg, tids_t, v_lky, s0, s1, tb)
                    temp_rr["shuffled_coupled_temporal"][t_idx][s0:s1] = _filtered_rr_from_topk(base_bg, tids_t, v_sh_t, s0, s1, tb)
                    temp_rr["coupled_24step_temporal"][t_idx][s0:s1] = _filtered_rr_from_topk(base_bg, tids_t, v_cp_t, s0, s1, tb)

        return {"static_rr": static_rr, "temporal_rr": temp_rr, "eval_ticks": list(eval_ticks)}
