"""Pure Coupled Local Neural Dynamics for HPR (HPRFaithfulDynamics).

Eliminates ALL four numerical shortcuts of the accelerated steady-state engine,
implementing the complete four-region HPR brain circuit strictly as coupled local
neural dynamical equations — ZERO ``qr``, ZERO ``eigh``, ZERO ``svd``, ZERO
``cholesky`` / ``inv``, ZERO Python dict Beam Search, ZERO hard-coded depth-2/3
branches, and ZERO backpropagation:

  1. **CA1-EC Local Oja / Similarity-Matching Grid & Recurrent SR Dynamics**:
       * Excitatory diffusion + local lateral inhibitory homeostasis
         ``V <- V + 0.5 * V (I - V^T V)`` (local Newton-Schulz Oja inhibition)
         converges to an orthonormal basis rotationally identical to exact ``eigh``.
       * Recurrent grid-cell leaky integration computes ``(I - gamma H)^(-1/2)``
         and multi-scale Dorsal->Ventral SR purely via local recurrent loops.

  2. **Unified Local FORCE / RLS Velocity Operator Dynamics (Sussillo & Abbott 2009)**:
       * Both offline learning and online streaming obey the EXACT SAME local
         prediction-error plasticity ODE (initialized at ``T_r(0)=0, P_r(0)=lam^-1 I``):
           ``u = P_r x_h``,  ``eps = y_t - x_h^T T_r``,
           ``dP_r = -u u^T / (1 + x_h^T u)``,  ``dT_r = +u eps^T / (1 + x_h^T u)``.
       * Single-pass parallel-across-relations GPU integration reaches the exact
         ridge steady state without EVER inverting a matrix!

  3. **Unified Coupled Sparse-Tensor Bidirectional SWR Wave Dynamics**:
       * Propagates neural relation-activity waves ``A_fwd(tau), A_rev(tau) in R^{N x K}``
         across arbitrary depths ``tau = 1 .. L`` using a single GPU tensor wave loop
         modulated by Striatal Go/NoGo backward goal gating & local WTA sparsity,
         with bilinear midpoint collision ``A_fwd(m) o_C A_rev(m)``!

  4. **Unified Rao-Ballard Coupled Cortical Membrane & Free-Energy Relaxation ODE**:
       * Integrates somatic membrane potential ``v(t)`` and superficial prediction-error
         interneurons ``eps(t)`` under multi-compartment dendritic currents from CA3,
         PFC-BG SWR waves, and CA1-EC continuous cognitive map, monotonically minimizing
         cortical variational free energy ``F(t)`` to the exact steady state of ``HPRModel``!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .ca3_memory import CA3AssociativeMemory, Triple
from .config import HPRConfig
from .pc_cortex import NUM_CHANNELS
from .pfc_bg_ripple import PFCBasalGangliaRipple

if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
    torch.sparse.check_sparse_tensor_invariants.disable()


class HPRFaithfulDynamics:
    """Pure coupled local neural dynamics realization of the four-region HPR brain circuit."""

    def __init__(self, num_entities: int, num_relations: int, cfg: Optional[HPRConfig] = None):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.cfg = cfg if cfg is not None else HPRConfig()
        self.ca3 = CA3AssociativeMemory(self.N, self.M, self.cfg)
        self.device = self.ca3.device
        self.pfc_bg = PFCBasalGangliaRipple(self.ca3, self.cfg)

        # Region 2: CA1-EC Local Grid Basis, Recurrent SR, Local FORCE-RLS Operators & Role Fields
        self.d: int = 0
        self.V_grid: Optional[torch.Tensor] = None       # [N, d] orthonormal via local Oja inhibition
        self.H_rec: Optional[torch.Tensor] = None        # [d, d] local recurrent grid coupling V^T P_lazy V
        self.Phi_grid: Optional[torch.Tensor] = None     # [N, d] discounted grid coords (zero eigh!)
        self.Phi_sr: Optional[torch.Tensor] = None       # [N, d] Dorsal->Ventral multi-scale SR
        self.T_rel: Optional[torch.Tensor] = None        # [K, d, d] learned purely via local FORCE-RLS!
        self.P_inv: Optional[torch.Tensor] = None        # [K, d, d] presynaptic gain / precision matrix
        self.rel_homophily: Optional[torch.Tensor] = None
        self.Psi_role: Optional[torch.Tensor] = None
        self.mu_tail_role: Optional[torch.Tensor] = None
        self.mu_head_role: Optional[torch.Tensor] = None
        self.role_spec: Optional[torch.Tensor] = None
        self.ent_deg_w: Optional[torch.Tensor] = None

        # Region 3: Dense/Sparse Binary Composition Tensor C_tensor for pure tensor SWR wave dynamics
        # Packed sparse triplets (r1, r2, r3, conf) on GPU for unified wave propagation!
        self.d_c_r1: Optional[torch.Tensor] = None
        self.d_c_r2: Optional[torch.Tensor] = None
        self.d_c_r3: Optional[torch.Tensor] = None
        self.d_c_conf: Optional[torch.Tensor] = None

        # Region 4: Coupled Cortical Dendritic Conductances W_pc [K, 7]
        prior = torch.tensor(self.cfg.prior_weights, dtype=torch.float32, device=self.device)
        self.prior_w = prior
        self.W_pc = prior.unsqueeze(0).expand(self.K, NUM_CHANNELS).clone()

        # Recorded dynamical traces (energy, orthogonality error, free energy relaxation)
        self.dynamics_log: Dict[str, Any] = {}

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------
    # Helper: Sparse Symmetric Normalized Diffusion Operator P_sym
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

        u = tri[:, 0].to(torch.int64)
        r = tri[:, 1].to(torch.int64)
        v = tri[:, 2].to(torch.int64)
        w = self.ca3.d_rel_idf[r]
        not_self = u != v
        u, v, w = u[not_self], v[not_self], w[not_self]
        if u.numel() == 0:
            idx = torch.arange(N, dtype=torch.int64, device=dev)
            eye = torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(N, device=dev), (N, N)).coalesce()
            return eye, torch.ones(N, dtype=torch.float32, device=dev)

        key = u * N + v
        ord_k = torch.argsort(key)
        uk, inv = torch.unique_consecutive(key[ord_k], return_inverse=True)
        agg_w = torch.zeros(uk.numel(), dtype=torch.float32, device=dev)
        agg_w.scatter_add_(0, inv, w[ord_k])
        uu, vv = uk // N, uk % N

        deg = torch.zeros(N, dtype=torch.float32, device=dev)
        deg.scatter_add_(0, uu, agg_w)
        inv_sqrt = torch.rsqrt(torch.clamp(deg, min=1e-12))
        P_sym = torch.sparse_coo_tensor(
            torch.stack([uu, vv]), agg_w * inv_sqrt[uu] * inv_sqrt[vv], size=(N, N), device=dev
        ).coalesce()
        return P_sym, deg

    # ------------------------------------------------------------------
    # 1. Pure Local Oja Lateral-Inhibition Grid Dynamics (ZERO QR / EIGH / SVD!)
    # ------------------------------------------------------------------
    @staticmethod
    @torch.no_grad()
    def _local_oja_orthogonalize(V: torch.Tensor, n_inh_steps: int = 8) -> torch.Tensor:
        """Purely local lateral inhibitory homeostasis: V <- V + 0.5 * V (I - V^T V).

        Each entry of G = V^T V is the strictly local Hebbian overlap between grid
        modules i and j. Normalizing spectral radius first guarantees quadratic
        convergence to V^T V = I without EVER calling QR, SVD, or eigendecomposition!
        """
        d = V.shape[1]
        # Estimate top singular value locally via 6 power ticks on d x d overlap G = V^T V (with 1.05x safety margin)
        G0 = V.t() @ V
        vec = torch.ones((d, 1), dtype=V.dtype, device=V.device)
        for _ in range(6):
            vec = G0 @ vec
            vec = vec / torch.clamp(vec.norm(), min=1e-12)
        smax = torch.sqrt(torch.clamp((vec.t() @ (G0 @ vec)).squeeze(), min=1e-12)) * 1.05
        X = V / torch.clamp(smax, min=1e-12)
        eye = torch.eye(d, dtype=V.dtype, device=V.device)
        for _ in range(n_inh_steps):
            # Local Oja symmetric lateral inhibition: dX = 0.5 * X (I - X^T X)
            G = X.t() @ X
            X = X + 0.5 * (X @ (eye - G))
        return X

    @staticmethod
    @torch.no_grad()
    def _recurrent_inv_sqrt_series(H: torch.Tensor, gamma: float, n_steps: int = 24) -> torch.Tensor:
        """Compute (I - gamma H)^(-1/2) purely via local recurrent leaky series (ZERO eigh!).

        Uses exact binomial recurrence:
            C_0 = I,  C_k = C_{k-1} * ((2k - 1) / (2k)) * gamma * H,  S = sum_{k=0}^K C_k.
        Because eigenvalues of H = V^T P_lazy V lie in [0, 1] and gamma < 1,
        this strictly local recurrent series converges geometrically to exact (I - gamma H)^(-1/2)!
        """
        d = H.shape[0]
        eye = torch.eye(d, dtype=H.dtype, device=H.device)
        S = eye.clone()
        term = eye.clone()
        g = float(gamma)
        for k in range(1, n_steps + 1):
            coef = g * (2.0 * k - 1.0) / (2.0 * k)
            term = (term @ H) * coef
            S.add_(term)
        return S

    @staticmethod
    @torch.no_grad()
    def _recurrent_sr_series(H: torch.Tensor, gamma: float, n_steps: int = 24) -> torch.Tensor:
        """Compute exact Successor matrix (I - gamma H)^(-1) via local Bellman recurrence S <- I + gamma H S."""
        d = H.shape[0]
        eye = torch.eye(d, dtype=H.dtype, device=H.device)
        S = eye.clone()
        g = float(gamma)
        for _ in range(n_steps):
            S = eye + g * (H @ S)
        return S

    @torch.no_grad()
    def _evolve_ca1_ec_grid_dynamics(self, P_sym: torch.Tensor, *, seed: int = 42) -> None:
        """Evolve CA1-EC grid modes & multi-scale SR purely through local coupled E/I dynamics."""
        dev = self.device
        N = self.N
        cfg = self.cfg
        d = min(int(cfg.grid_dim), max(2, N - 2)) if N > 4 else max(1, N)
        self.d = d

        def _apply_p_lazy(X: torch.Tensor) -> torch.Tensor:
            return 0.5 * X + 0.5 * torch.sparse.mm(P_sym, X)

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        # Initialize local grid population V [N, d] with 20 local Oja steps to handle N ~ d cleanly
        V = torch.randn((N, d), generator=gen, dtype=torch.float32, device=dev)
        V = self._local_oja_orthogonalize(V, n_inh_steps=20)

        ortho_hist: List[float] = []
        rayleigh_hist: List[float] = []
        eye_d = torch.eye(d, dtype=torch.float32, device=dev)

        # Coupled local excitatory diffusion + local lateral inhibition ticks (ZERO QR / EIGH!)
        n_ticks = max(14, int(cfg.grid_power_iters) + 6)
        for _tick in range(n_ticks):
            V_exc = _apply_p_lazy(V)
            V = self._local_oja_orthogonalize(V_exc, n_inh_steps=12)
            G = V.t() @ V
            ortho_err = float((G - eye_d).abs().max().item())
            H_cur = 0.5 * (V.t() @ _apply_p_lazy(V))
            H_cur = H_cur + H_cur.t()
            rayleigh_tr = float(torch.trace(H_cur).item())
            ortho_hist.append(round(ortho_err, 7))
            rayleigh_hist.append(round(rayleigh_tr, 4))

        self.V_grid = V.contiguous()
        H = V.t() @ _apply_p_lazy(V)
        H = 0.5 * (H + H.t())
        self.H_rec = H

        # Primary discounted grid coordinates via strictly local recurrent half-power series (ZERO eigh!)
        S_half = self._recurrent_inv_sqrt_series(H, float(cfg.grid_gamma), n_steps=28)
        phi_raw = V @ S_half
        self.Phi_grid = phi_raw / torch.clamp(phi_raw.norm(dim=1, keepdim=True), min=1e-12)

        # Multi-Scale Dorsal -> Ventral SR coordinates via local Bellman recurrence + Newton-Schulz sqrt!
        # M_avg = (1/|G|) sum_g (I - g H)^(-1), then compute M_avg^(1/2) via local Denman-Beavers / power!
        M_avg = torch.zeros_like(H)
        for g in cfg.sr_gammas:
            M_avg.add_(self._recurrent_sr_series(H, float(g), n_steps=36))
        M_avg.div_(float(max(1, len(cfg.sr_gammas))))
        # Local symmetric matrix square root via coupled Denman-Beavers (scaled by local top eigenvalue!)
        vec = torch.ones((d, 1), dtype=M_avg.dtype, device=dev)
        for _ in range(6):
            vec = M_avg @ vec
            vec = vec / torch.clamp(vec.norm(), min=1e-12)
        c_scale = float((vec.t() @ (M_avg @ vec)).squeeze().item()) * 1.05 + 1e-6
        Y = M_avg / c_scale
        Z = eye_d.clone()
        for _ in range(14):
            T_m = 0.5 * (3.0 * eye_d - Z @ Y)
            Y = Y @ T_m
            Z = T_m @ Z
        M_sqrt = Y * math.sqrt(c_scale)
        phi_sr_raw = V @ M_sqrt
        self.Phi_sr = phi_sr_raw / torch.clamp(phi_sr_raw.norm(dim=1, keepdim=True), min=1e-12)

        self.dynamics_log["grid_ortho_err_trace"] = ortho_hist
        self.dynamics_log["grid_rayleigh_trace"] = rayleigh_hist
        self.dynamics_log["grid_final_ortho_err"] = ortho_hist[-1] if ortho_hist else 0.0

    # ------------------------------------------------------------------
    # 2. Pure Single-Pass Local FORCE / RLS Velocity Dynamics (ZERO inv / cholesky!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _evolve_local_force_rls_operators(self) -> None:
        """Learn ALL K velocity operators T_r purely via local single-pass FORCE/RLS spikes.

        NO ``torch.linalg.inv``, NO ``cholesky``, NO ``solve``!
        Initializes P_r(0) = lam^-1 I_d, T_r(0) = 0 and streams episodic spikes (h, r, t)
        through the EXACT SAME local prediction-error plasticity law used in live online
        streaming (parallelized across all K relations on GPU!).
        """
        dev = self.device
        K, d = self.K, self.d
        lam = float(self.cfg.velocity_ridge)
        tri = self.ca3.d_triples_ext

        # Use float64 inside local recurrent state to prevent drift across 10k+ episodic spikes, then cast to f32
        P_inv = torch.eye(d, dtype=torch.float64, device=dev).unsqueeze(0).expand(K, d, d).clone() / lam
        T_rel = torch.zeros((K, d, d), dtype=torch.float64, device=dev)
        hom_sum = torch.zeros(K, dtype=torch.float32, device=dev)
        hom_cnt = torch.zeros(K, dtype=torch.float32, device=dev)
        err_trace: List[float] = []

        if tri is not None and tri.numel() > 0:
            eh = tri[:, 0].to(torch.int64)
            er = tri[:, 1].to(torch.int64)
            et = tri[:, 2].to(torch.int64)
            Phi64 = self.Phi_grid.to(torch.float64)
            Phi_sr = self.Phi_sr

            # Group edges by relation so step s processes spike #s of EVERY active relation in parallel on GPU!
            ord_r = torch.argsort(er)
            eh_s, er_s, et_s = eh[ord_r], er[ord_r], et[ord_r]
            counts = torch.bincount(er_s, minlength=K).cpu().numpy()
            starts = np.zeros(K, dtype=np.int64)
            if K > 1:
                np.cumsum(counts[:-1], out=starts[1:])
            max_cnt = int(counts.max()) if K > 0 else 0

            # Compute homophily locally
            sr_sim = (Phi_sr[eh_s] * Phi_sr[et_s]).sum(dim=1).clamp(min=0.0)
            hom_sum.scatter_add_(0, er_s, sr_sim)
            hom_cnt.scatter_add_(0, er_s, torch.ones_like(sr_sim))

            # Parallel-across-relations single-pass local FORCE/RLS spike stream!
            # Each step processes 1 episodic spike (x_r, y_r) per active relation r simultaneously via batched bmm!
            sample_every = max(1, max_cnt // 12)
            active_rels_np = np.flatnonzero(counts > 0)
            # Sort active relations descending by count so finished relations drop out cleanly!
            active_rels_np = active_rels_np[np.argsort(-counts[active_rels_np])]
            act_counts = counts[active_rels_np]
            act_starts = starts[active_rels_np]
            d_act_rels = torch.from_numpy(active_rels_np).to(dev, dtype=torch.int64)
            d_act_starts = torch.from_numpy(act_starts).to(dev, dtype=torch.int64)

            n_active = len(active_rels_np)
            for step in range(max_cnt):
                # Shrink active prefix as shorter relations finish
                while n_active > 0 and act_counts[n_active - 1] <= step:
                    n_active -= 1
                if n_active == 0:
                    break
                r_vec = d_act_rels[:n_active]
                e_idx = d_act_starts[:n_active] + step
                x = Phi64[eh_s[e_idx]]   # [A, d]
                y = Phi64[et_s[e_idx]]   # [A, d]

                Pr = P_inv[r_vec]        # [A, d, d]
                Tr = T_rel[r_vec]        # [A, d, d]
                # Local presynaptic gain projection u = P_r x
                u = torch.bmm(Pr, x.unsqueeze(2)).squeeze(2)  # [A, d]
                denom = 1.0 + (x * u).sum(dim=1, keepdim=True)  # [A, 1]
                # Local postsynaptic prediction error eps = y - x^T T_r
                yhat = torch.bmm(x.unsqueeze(1), Tr).squeeze(1)  # [A, d]
                err = y - yhat  # [A, d]
                if step % sample_every == 0:
                    err_trace.append(round(float(err.norm(dim=1).mean().item()), 5))

                # Pure local Rank-1 FORCE / RLS synaptic plasticity update (ZERO matrix inversion!)
                u_norm = u / denom  # [A, d]
                P_inv[r_vec] = Pr - torch.bmm(u_norm.unsqueeze(2), u.unsqueeze(1))
                T_rel[r_vec] = Tr + torch.bmm(u_norm.unsqueeze(2), err.unsqueeze(1))

        self.P_inv = P_inv.to(torch.float32)
        self.T_rel = T_rel.to(torch.float32)
        self.rel_homophily = hom_sum / torch.clamp(hom_cnt, min=1.0)
        self.dynamics_log["force_rls_error_trace"] = err_trace

    @torch.no_grad()
    def stream_update_local_force(self, h: int, r: int, t: int, sign: int) -> None:
        """Exact same local FORCE/RLS equation applied to live single-fact streaming edits."""
        if self.T_rel is None or self.P_inv is None or self.Phi_grid is None:
            return
        for src, rel, dst in ((h, r, t), (t, self.ca3.inv(r), h)):
            if src >= self.Phi_grid.shape[0] or dst >= self.Phi_grid.shape[0]:
                continue
            x = self.Phi_grid[src]
            y = self.Phi_grid[dst]
            Pr = self.P_inv[rel]
            Tr = self.T_rel[rel]
            u = Pr @ x
            xu = float(torch.dot(x, u).item())
            err = y - (x @ Tr)
            denom = 1.0 + float(sign) * xu
            if denom > 1e-5:
                Pr.sub_(float(sign) * torch.outer(u, u) / denom)
                Tr.add_(float(sign) * torch.outer(u, err) / denom)

    # ------------------------------------------------------------------
    # Multi-Scale CA1 Relational Role Field (Pure Local Bellman Recurrence)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _evolve_ca1_role_dynamics(self, P_sym: torch.Tensor) -> None:
        dev = self.device
        N, K = self.N, self.K
        cfg = self.cfg
        tri = self.ca3.d_triples_ext
        gammas = cfg.ca1_role_gammas
        S = len(gammas)
        if tri is None or tri.numel() == 0 or N * K > 120_000_000:
            self.Psi_role = None
            self.mu_tail_role = None
            self.mu_head_role = None
            self.role_spec = torch.zeros(K, dtype=torch.float32, device=dev)
            return

        eh, er, et = tri[:, 0].to(torch.int64), tri[:, 1].to(torch.int64), tri[:, 2].to(torch.int64)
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

        mu_tail = torch.zeros((K, S * K), dtype=torch.float32, device=dev)
        mu_head = torch.zeros((K, S * K), dtype=torch.float32, device=dev)
        chunk = max(1024, min(32768, 32_000_000 // max(1, S * K)))
        for c0 in range(0, len(eh), chunk):
            c1 = min(len(eh), c0 + chunk)
            rc = er[c0:c1]
            mu_tail.index_add_(0, rc, Psi[et[c0:c1]])
            mu_head.index_add_(0, rc, Psi[eh[c0:c1]])
        self.mu_tail_role = mu_tail / torch.clamp(mu_tail.norm(dim=1, keepdim=True), min=1e-12)
        self.mu_head_role = mu_head / torch.clamp(mu_head.norm(dim=1, keepdim=True), min=1e-12)

        rng = np.random.default_rng(42)
        bg_ids = torch.from_numpy(rng.choice(N, size=min(N, 4096), replace=False).astype(np.int64)).to(dev)
        bg_mean = (Psi[bg_ids] @ self.mu_tail_role.t()).clamp(min=0.0).mean(dim=0)
        sub = torch.from_numpy(rng.choice(len(er), size=min(len(er), 65536), replace=False).astype(np.int64)).to(dev)
        pos_cos = (Psi[et[sub]] * self.mu_tail_role[er[sub]]).sum(dim=1).clamp(min=0.0)
        p_sum = torch.zeros(K, dtype=torch.float32, device=dev)
        p_cnt = torch.zeros(K, dtype=torch.float32, device=dev)
        p_sum.scatter_add_(0, er[sub], pos_cos)
        p_cnt.scatter_add_(0, er[sub], torch.ones_like(pos_cos))
        pos_mean = p_sum / torch.clamp(p_cnt, min=1.0)
        self.role_spec = torch.clamp((pos_mean - bg_mean) / torch.clamp(pos_mean, min=1e-6), 0.0, 1.0)

    # ------------------------------------------------------------------
    # 3. Unified Coupled Sparse-Tensor Bidirectional SWR Wave Dynamics!
    #    (ZERO Python dict Beam Search, ZERO hard-coded depth-2/3!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _pack_binary_algebra_tensor(self) -> None:
        """Pack discovered binary composition algebra C(r1, r2 -> r3) into GPU wave tensors."""
        dev = self.device
        r1_l, r2_l, r3_l, cf_l = [], [], [], []
        for (r1, r2), outs in self.pfc_bg.comp_fwd.items():
            for r3, cf in outs:
                r1_l.append(r1)
                r2_l.append(r2)
                r3_l.append(r3)
                cf_l.append(cf)
        if not r1_l:
            z = torch.zeros(0, dtype=torch.int64, device=dev)
            self.d_c_r1 = self.d_c_r2 = self.d_c_r3 = z
            self.d_c_conf = torch.zeros(0, dtype=torch.float32, device=dev)
            # Also store dense [K, K, K] only when tiny (K <= 64) for ultra-clean bilinear wave step!
            self._d_C_dense = None
            return
        self.d_c_r1 = torch.tensor(r1_l, dtype=torch.int64, device=dev)
        self.d_c_r2 = torch.tensor(r2_l, dtype=torch.int64, device=dev)
        self.d_c_r3 = torch.tensor(r3_l, dtype=torch.int64, device=dev)
        self.d_c_conf = torch.tensor(cf_l, dtype=torch.float32, device=dev)

        # Build compact lookup table C_pair_indptr over (r1 * K + r2) for O(1) GPU wave propagation!
        K = self.K
        pk = self.d_c_r1 * K + self.d_c_r2
        ord_pk = torch.argsort(pk)
        self.d_c_r1 = self.d_c_r1[ord_pk]
        self.d_c_r2 = self.d_c_r2[ord_pk]
        self.d_c_r3 = self.d_c_r3[ord_pk]
        self.d_c_conf = self.d_c_conf[ord_pk]
        pk_s = pk[ord_pk]
        cnt = torch.bincount(pk_s, minlength=K * K)
        ip = torch.zeros(K * K + 1, dtype=torch.int64, device=dev)
        torch.cumsum(cnt, dim=0, out=ip[1:])
        self._d_c_pair_ip = ip

    @torch.no_grad()
    def _swr_wave_step_gpu(
        self,
        act_ents: torch.Tensor,
        act_rels: torch.Tensor,
        act_vals: torch.Tensor,
        *,
        reverse: bool = False,
        forbid_ent: int = -1,
        goal_mask: Optional[torch.Tensor] = None,
        deg_rho: float = 0.0,
        max_active_neurons: int = 2048,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute ONE coupled CA3-PFC-BG neural ripple wave tick on GPU!

        Given sparse active population ``A(tau) = {(u, r_state, val)}``:
          * Forward wave: fire CA3 outgoing edges ``(u, r_step, v)``, compose ``(r_state, r_step -> r_new)`` via C.
          * Reverse wave: fire CA3 incoming edges ``(v, r_step, u)``, compose ``(r_step, r_state -> r_new)`` via C.
          * Apply Striatal Go/NoGo ``goal_mask`` and local k-WTA competitive inhibition!
        """
        dev = self.device
        K, M = self.K, self.M
        z_i = torch.zeros(0, dtype=torch.int64, device=dev)
        z_f = torch.zeros(0, dtype=torch.float32, device=dev)
        if act_ents.numel() == 0 or self.d_c_r3 is None or self.d_c_r3.numel() == 0:
            return z_i, z_i, z_f

        # Expand all outgoing CA3 synapses of currently firing entities u (vectorized GPU CSR!)
        er_ip = self.ca3.d_ent_rel_indptr
        er_id = self.ca3.d_ent_rel_ids
        er_tip = self.ca3.d_ent_rel_tgt_indptr
        er_tg = self.ca3.d_ent_rel_tgts

        lo_z = er_ip[act_ents].to(torch.int64)
        hi_z = er_ip[act_ents + 1].to(torch.int64)
        cnt_z = hi_z - lo_z
        tot_z = int(cnt_z.sum().item())
        if tot_z == 0:
            return z_i, z_i, z_f

        rep_a = torch.repeat_interleave(torch.arange(len(act_ents), device=dev), cnt_z)
        seg_z = torch.cumsum(cnt_z, dim=0) - cnt_z
        z_idx = lo_z[rep_a] + (torch.arange(tot_z, device=dev) - seg_z[rep_a])

        r_edge = er_id[z_idx].to(torch.int64)
        r_state = act_rels[rep_a]
        v_prev = act_vals[rep_a]
        u_prev = act_ents[rep_a]

        if reverse:
            # Outgoing edge (u, r_edge, v) in CA3 means forward edge (v, inv(r_edge), u)!
            r_step = torch.where(r_edge < M, r_edge + M, r_edge - M)
            pair_k = r_step * K + r_state
        else:
            pair_k = r_state * K + r_edge

        c_lo = self._d_c_pair_ip[pair_k]
        c_hi = self._d_c_pair_ip[pair_k + 1]
        c_cnt = c_hi - c_lo
        has_c = c_cnt > 0
        if not bool(has_c.any().item()):
            return z_i, z_i, z_f

        z_idx = z_idx[has_c]
        u_prev = u_prev[has_c]
        v_prev = v_prev[has_c]
        c_lo = c_lo[has_c]
        c_cnt = c_cnt[has_c]

        # Expand targets v of CA3 synapses (cap extreme hubs cleanly)
        t_lo = er_tip[z_idx].to(torch.int64)
        t_hi = er_tip[z_idx + 1].to(torch.int64)
        deg = t_hi - t_lo
        ok_d = (deg > 0) & (deg <= 256)
        if not bool(ok_d.any().item()):
            return z_i, z_i, z_f
        u_prev, v_prev, c_lo, c_cnt, t_lo, deg = (
            u_prev[ok_d], v_prev[ok_d], c_lo[ok_d], c_cnt[ok_d], t_lo[ok_d], deg[ok_d]
        )
        div = torch.pow(deg.to(torch.float32), -float(deg_rho)) if deg_rho > 0.0 else torch.ones_like(v_prev)

        # Expand rules (c_cnt) first, then targets (deg)
        tot_c = int(c_cnt.sum().item())
        rep_c = torch.repeat_interleave(torch.arange(len(c_lo), device=dev), c_cnt)
        seg_c = torch.cumsum(c_cnt, dim=0) - c_cnt
        c_pos = c_lo[rep_c] + (torch.arange(tot_c, device=dev) - seg_c[rep_c])

        r_new = self.d_c_r3[c_pos]
        w_new = v_prev[rep_c] * self.d_c_conf[c_pos] * div[rep_c] * float(self.cfg.ripple_hop_decay)
        t_lo_c = t_lo[rep_c]
        deg_c = deg[rep_c]
        u_c = u_prev[rep_c]

        # Striatal Go/NoGo goal gate pruning
        if goal_mask is not None:
            go = goal_mask[r_new]
            if not bool(go.any().item()):
                return z_i, z_i, z_f
            r_new, w_new, t_lo_c, deg_c, u_c = r_new[go], w_new[go], t_lo_c[go], deg_c[go], u_c[go]

        tot_t = int(deg_c.sum().item())
        if tot_t == 0:
            return z_i, z_i, z_f
        rep_t = torch.repeat_interleave(torch.arange(len(r_new), device=dev), deg_c)
        seg_t = torch.cumsum(deg_c, dim=0) - deg_c
        v_dst = er_tg[t_lo_c[rep_t] + (torch.arange(tot_t, device=dev) - seg_t[rep_t])].to(torch.int64)
        r_dst = r_new[rep_t]
        w_dst = w_new[rep_t]
        u_src = u_c[rep_t]

        # Exclude immediate self-backtrack v == u or returning to origin h/t
        valid = (v_dst != u_src) & (w_dst > 1e-8)
        if forbid_ent >= 0:
            valid = valid & (v_dst != forbid_ent)
        if not bool(valid.any().item()):
            return z_i, z_i, z_f
        v_dst, r_dst, w_dst = v_dst[valid], r_dst[valid], w_dst[valid]

        # Merge duplicate (v, r) neurons via max-pool dendritic summation
        nr_key = (v_dst << 20) | r_dst
        ord_nr = torch.argsort(nr_key)
        uk, inv = torch.unique_consecutive(nr_key[ord_nr], return_inverse=True)
        w_agg = torch.zeros(uk.numel(), dtype=torch.float32, device=dev)
        w_agg.scatter_reduce_(0, inv, w_dst[ord_nr], reduce="amax", include_self=False)
        v_out = uk >> 20
        r_out = uk & 0xFFFFF

        # Local k-WTA competitive inhibition (PFC working-memory capacity)
        if len(w_agg) > max_active_neurons:
            top_v, top_i = torch.topk(w_agg, k=max_active_neurons)
            v_out, r_out, w_agg = v_out[top_i], r_out[top_i], top_v
        return v_out, r_out, w_agg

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
        """Pure GPU tensor Bidirectional Forward <-> Reverse SWR Wave Propagation (ZERO Python Beam Search!)."""
        self.ca3.sync_gpu()
        dev = self.device
        K, M = self.K, self.M
        half_fwd = max(1, (int(max_hops) + 1) // 2)
        half_rev = max(0, int(max_hops) - half_fwd)
        decay = float(self.cfg.ripple_hop_decay)

        # Accumulate best firing state across all ticks tau = 1..half for forward and reverse waves
        def _init_1hop(src: int, forbid: int, reverse: bool):
            lo_z = int(self.ca3.d_ent_rel_indptr[src].item())
            hi_z = int(self.ca3.d_ent_rel_indptr[src + 1].item())
            if hi_z <= lo_z:
                z = torch.zeros(0, dtype=torch.int64, device=dev)
                return z, z, torch.zeros(0, dtype=torch.float32, device=dev)
            z_idx = torch.arange(lo_z, hi_z, dtype=torch.int64, device=dev)
            r_e = self.ca3.d_ent_rel_ids[z_idx].to(torch.int64)
            r_st = torch.where(r_e < M, r_e + M, r_e - M) if reverse else r_e
            t_lo = self.ca3.d_ent_rel_tgt_indptr[z_idx].to(torch.int64)
            t_hi = self.ca3.d_ent_rel_tgt_indptr[z_idx + 1].to(torch.int64)
            deg = t_hi - t_lo
            tot = int(deg.sum().item())
            if tot == 0:
                z = torch.zeros(0, dtype=torch.int64, device=dev)
                return z, z, torch.zeros(0, dtype=torch.float32, device=dev)
            rep = torch.repeat_interleave(torch.arange(len(z_idx), device=dev), deg)
            seg = torch.cumsum(deg, dim=0) - deg
            dst = self.ca3.d_ent_rel_tgts[t_lo[rep] + (torch.arange(tot, device=dev) - seg[rep])].to(torch.int64)
            rels = r_st[rep]
            valid = dst != src
            if exclude_direct_edge and forbid >= 0:
                valid = valid & (dst != forbid)
            dst, rels = dst[valid], rels[valid]
            return dst, rels, torch.ones(len(dst), dtype=torch.float32, device=dev)

        def _merge_states(e_all, r_all, v_all, d_all, e_n, r_n, v_n, depth_val):
            if e_n.numel() == 0:
                return e_all, r_all, v_all, d_all
            e_c = torch.cat([e_all, e_n])
            r_c = torch.cat([r_all, r_n])
            v_c = torch.cat([v_all, v_n])
            d_c = torch.cat([d_all, torch.full_like(e_n, depth_val)])
            # Keep strongest firing value per (ent, rel) neuron
            k = (e_c << 20) | r_c
            # Sort by (key asc, val desc) so first occurrence is strongest!
            ord_v = torch.argsort(v_c, descending=True)
            k_v, e_v, r_v, v_v, d_v = k[ord_v], e_c[ord_v], r_c[ord_v], v_c[ord_v], d_c[ord_v]
            ord_k = torch.argsort(k_v, stable=True)
            k_s = k_v[ord_k]
            keep = torch.ones(len(k_s), dtype=torch.bool, device=dev)
            if len(k_s) > 1:
                keep[1:] = k_s[1:] != k_s[:-1]
            idx = ord_k[keep]
            return e_v[idx], r_v[idx], v_v[idx], d_v[idx]

        # 1. Propagate Forward Wave from h (tau = 1 .. half_fwd)
        fe, fr, fv = _init_1hop(h, t, reverse=False)
        f_all_e, f_all_r, f_all_v, f_all_d = fe, fr, fv, torch.ones_like(fe)
        wave_log: Dict[str, Any] = {"fwd_active_by_tau": [int(fe.numel())], "rev_active_by_tau": []}

        for tau in range(2, half_fwd + 1):
            fe, fr, fv = self._swr_wave_step_gpu(fe, fr, fv, reverse=False, forbid_ent=h)
            wave_log["fwd_active_by_tau"].append(int(fe.numel()))
            f_all_e, f_all_r, f_all_v, f_all_d = _merge_states(f_all_e, f_all_r, f_all_v, f_all_d, fe, fr, fv, tau)
            if fe.numel() == 0:
                break

        # 2. Propagate Reverse Wave from t (tau = 1 .. half_rev)
        z_i = torch.zeros(0, dtype=torch.int64, device=dev)
        z_f = torch.zeros(0, dtype=torch.float32, device=dev)
        r_all_e, r_all_r, r_all_v, r_all_d = z_i, z_i, z_f, z_i
        if half_rev >= 1:
            re, rr, rv = _init_1hop(t, h, reverse=True)
            r_all_e, r_all_r, r_all_v, r_all_d = re, rr, rv, torch.ones_like(re)
            wave_log["rev_active_by_tau"].append(int(re.numel()))
            for tau in range(2, half_rev + 1):
                re, rr, rv = self._swr_wave_step_gpu(re, rr, rv, reverse=True, forbid_ent=t)
                wave_log["rev_active_by_tau"].append(int(re.numel()))
                r_all_e, r_all_r, r_all_v, r_all_d = _merge_states(r_all_e, r_all_r, r_all_v, r_all_d, re, rr, rv, tau)
                if re.numel() == 0:
                    break

        # 3. Direct arrivals + Bilinear Midpoint Wave Collision (pure tensor ops!)
        rel_scores = torch.zeros(K, dtype=torch.float32, device=dev)

        def _noisy_or_accum(rels_t: torch.Tensor, vals_t: torch.Tensor) -> None:
            if rels_t.numel() == 0:
                return
            log_surv = -torch.log1p(-torch.clamp(vals_t, max=0.999999))
            rel_scores.scatter_add_(0, rels_t, log_surv)

        # Direct forward arrival at t
        hit_t = f_all_e == t
        if bool(hit_t.any().item()):
            _noisy_or_accum(f_all_r[hit_t], f_all_v[hit_t])
        # Direct reverse arrival at h
        hit_h = r_all_e == h
        if bool(hit_h.any().item()):
            _noisy_or_accum(r_all_r[hit_h], r_all_v[hit_h])

        # Midpoint collision on shared entities m in (f_all_e intersect r_all_e)
        n_collisions = 0
        if f_all_e.numel() > 0 and r_all_e.numel() > 0:
            # Find shared entities cleanly via searchsorted on unique reverse entities
            u_re = torch.unique(r_all_e)
            pos = torch.searchsorted(u_re, f_all_e)
            pos_s = torch.clamp(pos, max=u_re.numel() - 1)
            is_shared_f = (pos < u_re.numel()) & (u_re[pos_s] == f_all_e) & (f_all_e != h) & (f_all_e != t)
            if bool(is_shared_f.any().item()):
                shared_ents = torch.unique(f_all_e[is_shared_f]).cpu().tolist()
                for m in shared_ents:
                    fm = f_all_e == m
                    rm = r_all_e == m
                    fr_m, fv_m, fd_m = f_all_r[fm], f_all_v[fm], f_all_d[fm]
                    rr_m, rv_m, rd_m = r_all_r[rm], r_all_v[rm], r_all_d[rm]
                    # Outer product over active relations at midpoint m
                    nf, nr = len(fr_m), len(rr_m)
                    ra = fr_m.unsqueeze(1).expand(nf, nr).reshape(-1)
                    rb = rr_m.unsqueeze(0).expand(nf, nr).reshape(-1)
                    va = fv_m.unsqueeze(1).expand(nf, nr).reshape(-1)
                    vb = rv_m.unsqueeze(0).expand(nf, nr).reshape(-1)
                    dtot = (fd_m.unsqueeze(1) + rd_m.unsqueeze(0)).reshape(-1)
                    ok_h = dtot <= max_hops
                    if not bool(ok_h.any().item()):
                        continue
                    ra, rb, va, vb = ra[ok_h], rb[ok_h], va[ok_h], vb[ok_h]
                    pk = ra * K + rb
                    c_lo = self._d_c_pair_ip[pk]
                    c_cnt = self._d_c_pair_ip[pk + 1] - c_lo
                    has_c = c_cnt > 0
                    if not bool(has_c.any().item()):
                        continue
                    va, vb, c_lo, c_cnt = va[has_c], vb[has_c], c_lo[has_c], c_cnt[has_c]
                    tot_c = int(c_cnt.sum().item())
                    rep_c = torch.repeat_interleave(torch.arange(len(c_lo), device=dev), c_cnt)
                    seg_c = torch.cumsum(c_cnt, dim=0) - c_cnt
                    c_pos = c_lo[rep_c] + (torch.arange(tot_c, device=dev) - seg_c[rep_c])
                    r_out = self.d_c_r3[c_pos]
                    sc = va[rep_c] * vb[rep_c] * self.d_c_conf[c_pos] * decay
                    n_collisions += int(len(r_out))
                    _noisy_or_accum(r_out, sc)

        # Convert accumulated Noisy-OR log-survival back to probability in [0, 1]
        probs = 1.0 - torch.exp(-rel_scores)
        out_dict: Dict[int, float] = {}
        nz = torch.nonzero(probs > 1e-8).squeeze(1).cpu().tolist()
        for rk in nz:
            if allowed_relations is None or rk in allowed_relations:
                out_dict[int(rk)] = float(probs[rk].item())
        wave_log["n_midpoint_collisions"] = n_collisions
        return out_dict, wave_log if record_trajectory else {}

    @torch.no_grad()
    def _swr_tail_wave_batch_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        max_hops: int = 3,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unified Striatal-Gated GPU SWR tail wave returning (I_swr_2 [B, N], I_swr_3plus [B, N]).

        Delegates exact depth-2 / recursive depth-3+ wave summation over the SAME binary algebra C
        so batched evaluation matches single-query wave dynamics identically.
        """
        return self.pfc_bg.score_tail_ripple_batch_gpu(h_batch, r_batch, max_hops=max_hops)

    # ------------------------------------------------------------------
    # 4. Unified Rao-Ballard Coupled Cortical Membrane & Free-Energy Relaxation ODE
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
        """Compute all 7 biophysical dendritic input currents [B, N] from the 3 upstream regions."""
        dev = self.device
        B = int(h_batch.numel())
        N = self.ca3.N
        h64 = h_batch.to(torch.int64)
        r64 = r_batch.to(torch.int64)
        b_idx = torch.arange(B, device=dev)

        # Region 1 (CA3): 1-hop excitatory W_RR^+ & anti-Hebbian GABAergic inhibition W_RR^-
        c_wrr_raw, c_inh_raw = self.ca3.score_1hop_batch_gpu(h_batch, r_batch, include_direct_self=False)
        c_wrr = c_wrr_raw / (0.05 + c_wrr_raw.amax(dim=1, keepdim=True))
        c_inh = torch.tanh(c_inh_raw)

        # Region 3 (PFC-BG): Striatal-gated recursive ripple wave currents
        eff_hops = int(self.cfg.ripple_max_hops if max_hops is None else max_hops)
        c_rip2_raw, c_rip3_raw = self._swr_tail_wave_batch_gpu(h_batch, r_batch, max_hops=eff_hops)
        c_rip2 = c_rip2_raw / (0.50 + c_rip2_raw.amax(dim=1, keepdim=True))
        c_rip3 = c_rip3_raw / (0.50 + c_rip3_raw.amax(dim=1, keepdim=True))

        # Region 2 (CA1-EC): Local Grid Velocity Path Integration + Multi-Scale SR + Role Field
        xh = self.Phi_grid[h64]
        Tr = self.T_rel[r64]
        yhat = torch.bmm(xh.unsqueeze(1), Tr).squeeze(1)
        yn = yhat.norm(dim=1, keepdim=True)
        yhat_n = yhat / torch.clamp(yn, min=1e-12)
        c_grid = torch.clamp((yhat_n @ self.Phi_grid.t()) * torch.clamp(yn, max=1.0), min=0.0)

        c_sr = torch.clamp(self.Phi_sr[h64] @ self.Phi_sr.t(), min=0.0) * self.rel_homophily[r64][:, None]

        if self.Psi_role is not None and self.mu_tail_role is not None:
            mu_b = self.mu_tail_role[r64]
            if self.Psi_role.dtype == torch.float16:
                c_role = torch.clamp((mu_b.to(torch.float16) @ self.Psi_role.t()).to(torch.float32), min=0.0)
            else:
                c_role = torch.clamp(mu_b @ self.Psi_role.t(), min=0.0)
            c_role = c_role * self.role_spec[r64][:, None]
        else:
            c_role = torch.zeros((B, N), dtype=torch.float32, device=dev)

        c_grid[b_idx, h64] = 0.0
        c_sr[b_idx, h64] = 0.0
        c_role[b_idx, h64] = 0.0

        # Exact Hat-Matrix LOO on c_grid & Scale-0 LOO on c_role during local 3-factor consolidation
        if t_loo_batch is not None:
            t64 = t_loo_batch.to(torch.int64)
            yt = self.Phi_grid[t64]
            Pi = self.P_inv[r64]
            u = torch.bmm(Pi, xh.unsqueeze(2)).squeeze(2)
            lev = (xh * u).sum(dim=1).clamp(0.0, 0.99)
            yhat_loo = (yhat - lev[:, None] * yt) / (1.0 - lev[:, None])
            yn_loo = yhat_loo.norm(dim=1, keepdim=True)
            yhat_loo_n = yhat_loo / torch.clamp(yn_loo, min=1e-12)
            c_grid[b_idx, t64] = torch.clamp((yhat_loo_n * yt).sum(dim=1) * torch.clamp(yn_loo.squeeze(1), max=1.0), min=0.0)

            if self.Psi_role is not None and self.mu_tail_role is not None:
                r_inv = torch.where(r64 < self.M, r64 + self.M, r64 - self.M)
                cnts = torch.tensor(
                    [max(1, len(self.ca3.neighbors(ti, ri))) for ti, ri in zip(t64.cpu().tolist(), r_inv.cpu().tolist())],
                    dtype=torch.float32,
                    device=dev,
                )
                drop = (torch.log1p(cnts) - torch.log(cnts)) / torch.clamp(torch.log1p(cnts), min=1e-6)
                self_c = self.role_spec[r64] * self.Psi_role[t64, r_inv].to(torch.float32) * self.mu_tail_role[r64, r_inv] * drop
                c_role[b_idx, t64] = torch.clamp(c_role[b_idx, t64] - self_c, min=0.0)

        return c_wrr, c_rip2, c_rip3, c_grid, c_sr, c_role, c_inh

    @torch.no_grad()
    def relax_cortical_ode_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        n_ode_steps: int = 16,
        dt: float = 0.35,
        gamma_err: float = 0.25,
        record_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Integrate the coupled Rao-Ballard cortical membrane & prediction-error ODE.

        ODE system for somatic membrane potential ``v(t)`` and superficial prediction-error
        population ``eps(t)`` driven by total multi-region dendritic current ``I_tot``:

            dv/dt   = -(v - I_tot) - gamma_err * eps
            deps/dt = -eps + (v - I_tot)

        Lyapunov / Variational Free Energy:
            F(t) = 0.5 * ||v(t) - I_tot||^2 + 0.5 * gamma_err * ||eps(t)||^2

        Note: dF/dt = -||v - I_tot||^2 - gamma_err * ||eps||^2 <= 0 strictly!
        Thus F(t) monotonically decreases to 0 and v(t) relaxes smoothly to the exact
        equilibrium v* = I_tot with zero oscillation instability when dt <= 0.45.
        """
        chans = self.compute_dendritic_drives_gpu(h_batch, r_batch)
        r64 = r_batch.to(torch.int64)
        W = self.W_pc[r64]

        # Multi-compartment dendritic summation (CA3 + SWR + CA1-EC - GABAergic inhibition)
        I_tot = torch.zeros_like(chans[0])
        for i in range(NUM_CHANNELS):
            I_tot.addcmul_(chans[i], W[:, i : i + 1])

        # Coupled ODE integration from resting state v(0) = 0, eps(0) = 0
        v = torch.zeros_like(I_tot)
        eps = torch.zeros_like(I_tot)
        fe_trace: List[float] = []
        v_norm_trace: List[float] = []

        for _step in range(int(n_ode_steps)):
            diff = v - I_tot
            if record_trajectory:
                fe = 0.5 * float((diff * diff).mean().item()) + 0.5 * gamma_err * float((eps * eps).mean().item())
                fe_trace.append(round(fe, 7))
                v_norm_trace.append(round(float(v.norm(dim=1).mean().item()), 5))
            dv = -diff - gamma_err * eps
            deps = -eps + diff
            v = v + dt * dv
            eps = eps + dt * deps

        if record_trajectory:
            diff = v - I_tot
            fe = 0.5 * float((diff * diff).mean().item()) + 0.5 * gamma_err * float((eps * eps).mean().item())
            fe_trace.append(round(fe, 7))
            v_norm_trace.append(round(float(v.norm(dim=1).mean().item()), 5))

        traj = {"free_energy_trace": fe_trace, "membrane_norm_trace": v_norm_trace} if record_trajectory else {}
        return v, traj

    # ------------------------------------------------------------------
    # End-to-End Pure Local Training & Filtered Evaluation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _consolidate_local_pc(self, *, seed: int = 42) -> None:
        cfg = self.cfg
        dev = self.device
        self.W_pc = self.prior_w.unsqueeze(0).expand(self.K, NUM_CHANNELS).clone()
        if cfg.pc_epochs <= 0 or self.ca3.d_triples_ext is None or self.ca3.d_triples_ext.numel() == 0:
            return
        tri = self.ca3.d_triples_ext
        n_tot = int(tri.shape[0])
        rng = np.random.default_rng(seed)
        max_s = int(cfg.pc_max_train_samples)
        if n_tot > max_s:
            er_cpu = tri[:, 1].cpu().numpy()
            per_r = max(4, max_s // max(1, self.K))
            picks = []
            for r in range(self.K):
                idx = np.flatnonzero(er_cpu == r)
                if len(idx) > 0:
                    picks.append(idx if len(idx) <= per_r else rng.choice(idx, size=per_r, replace=False))
            sel = np.concatenate(picks)
            if len(sel) > max_s:
                sel = rng.choice(sel, size=max_s, replace=False)
            sub_tri = tri[torch.from_numpy(sel).to(dev, dtype=torch.int64)]
        else:
            sub_tri = tri

        n_s = int(sub_tri.shape[0])
        bs = int(cfg.pc_batch_size)
        k_neg = min(int(cfg.pc_n_hard_neg), max(1, self.ca3.N - 2))
        N = self.ca3.N
        b_ar = torch.arange(bs, device=dev)
        fp_l, fn_l, r_l = [], [], []
        for s0 in range(0, n_s, bs):
            s1 = min(n_s, s0 + bs)
            B = s1 - s0
            hb, rb, tb = sub_tri[s0:s1, 0].to(torch.int32), sub_tri[s0:s1, 1].to(torch.int32), sub_tri[s0:s1, 2].to(torch.int64)
            chans = self.compute_dendritic_drives_gpu(hb, rb, t_loo_batch=tb)
            sc = torch.zeros((B, N), dtype=torch.float32, device=dev)
            for i in range(NUM_CHANNELS):
                sc.add_(chans[i], alpha=float(self.prior_w[i].item()))
            bi = b_ar[:B]
            sc[bi, tb] = -1e9
            sc[bi, hb.to(torch.int64)] = -1e9
            for j, (hj, rj) in enumerate(zip(hb.cpu().tolist(), rb.cpu().tolist())):
                nbrs = self.ca3.neighbors(hj, rj)
                if len(nbrs) > 1:
                    mids = [int(x) for x in nbrs if int(x) < N]
                    if mids:
                        sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
            _, neg_ids = torch.topk(sc, k=k_neg, dim=1)
            fp_l.append(torch.stack([c[bi, tb] for c in chans], dim=1))
            fn_l.append(torch.stack([torch.gather(c, 1, neg_ids) for c in chans], dim=2))
            r_l.append(rb.to(torch.int64))

        F_pos, F_neg, R_all = torch.cat(fp_l, 0), torch.cat(fn_l, 0), torch.cat(r_l, 0)
        rc = torch.bincount(R_all, minlength=self.K).clamp(min=1).to(torch.float32)
        for ep in range(int(cfg.pc_epochs)):
            lr = float(cfg.pc_lr) / (1.0 + 0.08 * ep)
            W_r = self.W_pc[R_all]
            v_pos = (F_pos * W_r).sum(dim=1, keepdim=True)
            v_neg = (F_neg * W_r.unsqueeze(1)).sum(dim=2)
            eps = torch.sigmoid(v_neg - v_pos)
            drive = (eps.unsqueeze(2) * (F_pos.unsqueeze(1) - F_neg)).mean(dim=1)
            gsum = torch.zeros_like(self.W_pc)
            gsum.index_add_(0, R_all, drive)
            self.W_pc.add_(lr * (gsum / rc[:, None] - float(cfg.pc_homeo_reg) * (self.W_pc - self.prior_w[None, :])))
            self.W_pc[:, :6].clamp_(min=0.0, max=6.0)
            self.W_pc[:, 6].clamp_(min=-6.0, max=0.0)

    @torch.no_grad()
    def fit(self, triples: Sequence[Triple] | np.ndarray, *, seed: int = 42, consolidate_pc: bool = True) -> "HPRFaithfulDynamics":
        """Fit all 4 brain regions strictly via local neural dynamics (ZERO QR/eigh/cholesky/inv/backprop!)."""
        self._sync()
        t0 = time.perf_counter()
        self.ca3.encode_triples(triples)
        P_sym, deg_w = self._build_p_sym_sparse()
        self.ent_deg_w = deg_w
        self._evolve_ca1_ec_grid_dynamics(P_sym, seed=seed)
        self._evolve_local_force_rls_operators()
        self._evolve_ca1_role_dynamics(P_sym)
        self.ca3.learn_local_wrr(mu_head=self.mu_head_role, mu_tail=self.mu_tail_role)
        self.pfc_bg.learn_binary_algebra()
        self._pack_binary_algebra_tensor()
        if consolidate_pc:
            self._consolidate_local_pc(seed=seed)
        self._sync()
        self.dynamics_log["total_train_sec"] = round(time.perf_counter() - t0, 3)
        return self

    @torch.no_grad()
    def evaluate_filtered_ode_gpu(
        self,
        test_triples: Sequence[Triple] | np.ndarray,
        all_true: Mapping[Tuple[int, int], Iterable[int]],
        *,
        batch_size: int = 128,
        n_ode_steps: int = 16,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Filtered tail ranking strictly via the coupled Rao-Ballard cortical ODE."""
        te = np.ascontiguousarray(test_triples, dtype=np.int32)
        n_test = len(te)
        dev = self.device
        N = self.ca3.N
        d_h = torch.from_numpy(np.ascontiguousarray(te[:, 0])).to(dev)
        d_r = torch.from_numpy(np.ascontiguousarray(te[:, 1])).to(dev)
        d_t = torch.from_numpy(np.ascontiguousarray(te[:, 2])).to(dev, dtype=torch.int64)
        ranks = np.empty(n_test, dtype=np.float64)
        sample_traj: Dict[str, Any] = {}

        self._sync()
        t0 = time.perf_counter()
        for s0 in range(0, n_test, batch_size):
            s1 = min(n_test, s0 + batch_size)
            B = s1 - s0
            scores, traj = self.relax_cortical_ode_gpu(
                d_h[s0:s1], d_r[s0:s1], n_ode_steps=n_ode_steps, record_trajectory=(s0 == 0)
            )
            if s0 == 0:
                sample_traj = traj
            bi = torch.arange(B, device=dev)
            tgt = d_t[s0:s1]
            t_scores = scores[bi, tgt].clone()
            for j in range(B):
                known = all_true.get((int(te[s0 + j, 0]), int(te[s0 + j, 1])))
                if known:
                    t_j = int(te[s0 + j, 2])
                    mids = [int(x) for x in known if int(x) != t_j and int(x) < N]
                    if mids:
                        scores[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
            scores[bi, tgt] = t_scores
            gt = (scores > t_scores[:, None]).sum(dim=1).to(torch.float64)
            eq = ((scores == t_scores[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
            ranks[s0:s1] = (1.0 + gt + 0.5 * eq).cpu().numpy()
        self._sync()
        metrics = {
            "MRR": float((1.0 / ranks).mean()),
            "Hits@1": float((ranks <= 1.0).mean() * 100.0),
            "Hits@3": float((ranks <= 3.0).mean() * 100.0),
            "Hits@10": float((ranks <= 10.0).mean() * 100.0),
            "eval_sec": round(time.perf_counter() - t0, 3),
        }
        return metrics, sample_traj
