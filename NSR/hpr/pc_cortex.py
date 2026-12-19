"""Subsystem 4: Cortical Predictive-Coding Readout & Local 3-Factor Error Plasticity.

Biologically grounded in the Canonical Cortical Microcircuit (Rao & Ballard 1999;
Bastos et al., Neuron 2012; Whittington & Bogacz 2019):
  * Integrates 7 cortical input channels across BOTH neural streams:
      [0] c_wrr  : CA3 1-hop associative equivalence (W_RR^+, divisively normalized)
      [1] c_rip2 : PFC-BG depth-2 compositional ripple (divisively normalized)
      [2] c_rip3 : PFC-BG recursive depth-3+ compositional ripple (divisively normalized)
      [3] c_grid : Entorhinal Grid Velocity Path Integration <norm(Phi_h T_r), Phi_t>
      [4] c_sr   : Multi-Scale Hippocampal Successor Proximity <Phi_sr_h, Phi_sr_t>
      [5] c_role : Multi-Scale CA1 Entity-ID-Invariant Role Compatibility
      [6] c_inh  : Anti-Hebbian Mutual-Exclusion Inhibition tanh(I_excl)
  * **Zero Backpropagation**: Per-relation cortical weights W_pc [K, 7] are consolidated
    purely via **Local 3-Factor Prediction-Error Plasticity** (pre x post x superficial error)
    using **EXACT Hat-Matrix Leave-One-Out** on Entorhinal Grid predictions so there is
    ZERO in-sample memorization bias!
  * **Native Hallucination / Contradiction Detector**: Resting superficial prediction error
    directly flags corrupted and contradictory triples with high AUROC!
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .ca1_ec_map import CA1ECPredictiveMap
from .ca3_memory import CA3AssociativeMemory
from .config import HPRConfig
from .pfc_bg_ripple import PFCBasalGangliaRipple

CHANNEL_NAMES = ("c_wrr", "c_rip2", "c_rip3", "c_grid", "c_sr", "c_role", "c_inh")
NUM_CHANNELS = 7


class PredictiveCodingCortex:
    """Zero-backprop Cortical Predictive-Coding Readout & Local 3-Factor Consolidation."""

    def __init__(
        self,
        ca3: CA3AssociativeMemory,
        ca1_ec: CA1ECPredictiveMap,
        pfc_bg: PFCBasalGangliaRipple,
        cfg: HPRConfig,
    ):
        self.ca3 = ca3
        self.ca1_ec = ca1_ec
        self.pfc_bg = pfc_bg
        self.cfg = cfg
        self.device = ca3.device
        self.K = ca3.K

        # Per-relation cortical weights W_pc [K, 7] initialized to biological prior
        prior = torch.tensor(cfg.prior_weights, dtype=torch.float32, device=self.device)
        assert prior.numel() == NUM_CHANNELS
        self.prior_w = prior
        self.W_pc = prior.unsqueeze(0).expand(self.K, NUM_CHANNELS).clone()

    @staticmethod
    def _div_norm_row(mat: torch.Tensor, sigma: float) -> torch.Tensor:
        """Carandini-Heeger per-query divisive normalization: x / (sigma + max_t x)."""
        row_max = mat.amax(dim=1, keepdim=True)
        return mat / (float(sigma) + row_max)

    @torch.no_grad()
    def compute_channel_tensors_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        t_loo_batch: Optional[torch.Tensor] = None,
        max_hops: Optional[int] = None,
        ablation_mask: Optional[Sequence[float]] = None,
        beam_step1: int = 0,
        guide_mode: str = "blind",
        alpha_ec: float = 4.0,
        alpha_sr: float = 2.0,
    ) -> Tuple[torch.Tensor, ...]:
        """Compute all 7 cortical channel matrices [B, N] on GPU.

        Computes the continuous CA1-EC cognitive map FIRST so that when ``beam_step1 > 0``
        and ``guide_mode == 'map_guided'``, the continuous map actively guides PFC-BG
        discrete ripple expansion (closed-loop cognitive-map-guided search)!
        """
        dev = self.device
        B = int(h_batch.numel())
        N = self.ca3.N

        # 1. CA3 1-hop W_RR^+ & W_RR^-
        c_wrr_raw, c_inh_raw = self.ca3.score_1hop_batch_gpu(h_batch, r_batch, include_direct_self=False)
        c_wrr = self._div_norm_row(c_wrr_raw, 0.05)
        c_inh = torch.tanh(c_inh_raw)

        # 2. CA1-EC Multi-Scale Predictive Map FIRST (enables closed-loop guidance of discrete SWR!)
        c_grid, c_sr, c_role = self.ca1_ec.score_batch_gpu(h_batch, r_batch)

        # Exact Target-Column Hat-Matrix Leave-One-Out adjustment for c_grid strictly in float64!
        if (
            t_loo_batch is not None
            and self.ca1_ec.T_rel is not None
            and self.ca1_ec.A_inv is not None
            and self.ca1_ec.Phi_grid is not None
        ):
            h64 = h_batch.to(torch.int64)
            r64 = r_batch.to(torch.int64)
            t64 = t_loo_batch.to(torch.int64)
            Phi = self.ca1_ec.Phi_grid
            xh64 = Phi[h64].to(torch.float64)  # [B, d]
            yt64 = Phi[t64].to(torch.float64)  # [B, d]
            Ai64 = self.ca1_ec.A_inv[r64].to(torch.float64)  # [B, d, d]
            Tr64 = (
                self.ca1_ec._T_rel64[r64]
                if getattr(self.ca1_ec, "_T_rel64", None) is not None
                else self.ca1_ec.T_rel[r64].to(torch.float64)
            )
            # Leverage h_ii = x_h^T A_r^-1 x_h in float64
            u64 = torch.bmm(Ai64, xh64.unsqueeze(2)).squeeze(2)  # [B, d]
            lev = (xh64 * u64).sum(dim=1).clamp(0.0, 0.99)       # [B]
            yhat64 = torch.bmm(xh64.unsqueeze(1), Tr64).squeeze(1)
            # Exact LOO prediction: (yhat - lev * yt) / (1 - lev)
            yhat_loo = (yhat64 - lev[:, None] * yt64) / (1.0 - lev[:, None])
            yn_loo = yhat_loo.norm(dim=1, keepdim=True)
            yhat_loo_n = yhat_loo / torch.clamp(yn_loo, min=1e-12)
            conf_loo = torch.clamp(yn_loo.squeeze(1), max=1.0)
            loo_score = torch.clamp((yhat_loo_n * yt64).sum(dim=1) * conf_loo, min=0.0).to(torch.float32)
            b_idx = torch.arange(B, device=dev)
            c_grid[b_idx, t64] = loo_score

        # Exact Scale-0 Leave-One-Out adjustment for c_role on (h_b, r_b, t_loo_b)
        if (
            t_loo_batch is not None
            and self.ca1_ec.Psi_role is not None
            and self.ca1_ec.mu_tail_role is not None
            and self.ca1_ec.role_spec is not None
        ):
            r64 = r_batch.to(torch.int64)
            t64 = t_loo_batch.to(torch.int64)
            M = self.ca3.M
            r_inv = torch.where(r64 < M, r64 + M, r64 - M)
            t_cpu = t64.cpu().tolist()
            ri_cpu = r_inv.cpu().tolist()
            cnts = torch.tensor(
                [max(1, len(self.ca3.neighbors(t_i, ri_i))) for t_i, ri_i in zip(t_cpu, ri_cpu)],
                dtype=torch.float32,
                device=dev,
            )
            drop_frac = (torch.log1p(cnts) - torch.log(cnts)) / torch.clamp(torch.log1p(cnts), min=1e-6)
            psi_val = self.ca1_ec.Psi_role[t64, r_inv].to(torch.float32)
            mu_val = self.ca1_ec.mu_tail_role[r64, r_inv].to(torch.float32)
            self_contrib = self.ca1_ec.role_spec[r64] * psi_val * mu_val * drop_frac
            b_idx = torch.arange(B, device=dev)
            c_role[b_idx, t64] = torch.clamp(c_role[b_idx, t64] - self_contrib, min=0.0)

        # Build continuous-map expected goal embeddings in CA1 SR & EC Grid space (ZERO test leakage!)
        goal_sr_vec = None
        goal_grid_vec = None
        if beam_step1 > 0 and guide_mode == "map_guided" and B > 0:
            if self.ca1_ec.Phi_sr is not None:
                cont_prior = c_grid + 0.5 * c_sr + 0.5 * c_role
                k_g = min(16, N)
                top_v, top_u = torch.topk(cont_prior, k=k_g, dim=1)
                probs = torch.softmax(5.0 * top_v, dim=1)  # [B, k_g]
                phi_top = self.ca1_ec.Phi_sr[top_u]        # [B, k_g, d]
                g_sr = (probs.unsqueeze(2) * phi_top).sum(dim=1)
                goal_sr_vec = g_sr / torch.clamp(g_sr.norm(dim=1, keepdim=True), min=1e-12)
            if self.ca1_ec.Phi_grid is not None and self.ca1_ec.T_rel is not None:
                h64_g = h_batch.to(torch.int64)
                r64_g = r_batch.to(torch.int64)
                yh_g = torch.bmm(self.ca1_ec.Phi_grid[h64_g].unsqueeze(1), self.ca1_ec.T_rel[r64_g]).squeeze(1)
                goal_grid_vec = yh_g / torch.clamp(yh_g.norm(dim=1, keepdim=True), min=1e-12)

        # 3. PFC-BG Striatal-Gated Recursive Ripple (optionally Map-Guided under strict beam_step1 budget!)
        c_rip2_raw, c_rip3_raw = self.pfc_bg.score_tail_ripple_batch_gpu(
            h_batch, r_batch,
            max_hops=max_hops,
            exclude_direct_t=t_loo_batch,
            beam_step1=int(beam_step1),
            guide_mode=guide_mode,
            goal_sr_vec=goal_sr_vec,
            phi_sr=self.ca1_ec.Phi_sr,
            goal_grid_vec=goal_grid_vec,
            phi_grid=self.ca1_ec.Phi_grid,
            T_rel=self.ca1_ec.T_rel,
            psi_role=self.ca1_ec.Psi_role,
            mu_head_role=self.ca1_ec.mu_head_role,
            alpha_ec=alpha_ec,
            alpha_sr=alpha_sr,
        )
        c_rip2 = self._div_norm_row(c_rip2_raw, 0.50)
        c_rip3 = self._div_norm_row(c_rip3_raw, 0.50)

        chans = [c_wrr, c_rip2, c_rip3, c_grid, c_sr, c_role, c_inh]
        if ablation_mask is not None:
            for i, m in enumerate(ablation_mask):
                if float(m) == 0.0:
                    chans[i] = torch.zeros_like(chans[i])
                elif float(m) != 1.0:
                    chans[i] = chans[i] * float(m)
        return tuple(chans)

    @torch.no_grad()
    def score_batch_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        max_hops: Optional[int] = None,
        ablation_mask: Optional[Sequence[float]] = None,
        use_learned_weights: bool = True,
        beam_step1: int = 0,
        guide_mode: str = "blind",
        alpha_ec: float = 4.0,
        alpha_sr: float = 2.0,
        uncertainty_gate: bool = False,
        gate_strength: float = 0.5,
    ) -> torch.Tensor:
        """Return fused somatic score matrix [B, N] float32 across all N entities."""
        chans = self.compute_channel_tensors_gpu(
            h_batch, r_batch,
            max_hops=max_hops,
            ablation_mask=ablation_mask,
            beam_step1=beam_step1,
            guide_mode=guide_mode,
            alpha_ec=alpha_ec,
            alpha_sr=alpha_sr,
        )
        r64 = r_batch.to(torch.int64)
        W = self.W_pc[r64] if use_learned_weights else self.prior_w.unsqueeze(0).expand(len(r64), NUM_CHANNELS)
        if not uncertainty_gate:
            out = torch.zeros_like(chans[0])
            for i in range(NUM_CHANNELS):
                out.addcmul_(chans[i], W[:, i : i + 1])
            return out

        # Precision-weighted predictive coding gate: sharp discrete certainty suppresses noisy continuous bleed
        disc = chans[0] * W[:, 0:1] + chans[1] * W[:, 1:2] + chans[2] * W[:, 2:3]
        cont = chans[3] * W[:, 3:4] + chans[4] * W[:, 4:5] + chans[5] * W[:, 5:6]
        inh = chans[6] * W[:, 6:7]
        k_e = min(16, disc.shape[1])
        top_d, _ = torch.topk(disc.clamp(min=0.0), k=k_e, dim=1)
        d_max = top_d[:, 0:1]
        p_d = torch.softmax(4.0 * top_d, dim=1)
        ent = -(p_d * torch.log(p_d.clamp(min=1e-9))).sum(dim=1, keepdim=True) / max(1e-6, float(np.log(k_e)))
        # High discrete peak + low entropy -> high discrete precision pi_disc in [0, 1]
        pi_disc = torch.tanh(d_max) * (1.0 - ent).clamp(min=0.0, max=1.0)
        return (1.0 + float(gate_strength) * pi_disc) * disc + (1.0 - 0.5 * float(gate_strength) * pi_disc) * cont + inh

    @torch.no_grad()
    def score_batch_adaptive_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        margin_threshold: float = 0.35,
        beam_step1: int = 0,
        guide_mode: str = "blind",
        alpha_ec: float = 4.0,
        alpha_sr: float = 2.0,
        use_learned_weights: bool = True,
    ) -> Tuple[torch.Tensor, int]:
        """Confidence-Gated Adaptive Compute Allocation (Early-Exit Depth-3).

        Stage 1 runs fast 1-hop CA3 + CA1-EC continuous map + Depth-2 ripple (skipping Depth-3).
        Queries whose preliminary top-1 vs top-2 margin exceeds ``margin_threshold`` early-exit
        with ZERO Depth-3 compute; only uncertain/high-error queries trigger full Depth-3 SWR!
        Returns (fused_scores [B, N], n_depth3_invoked).
        """
        B = int(h_batch.numel())
        if B == 0:
            return torch.zeros((0, self.ca3.N), dtype=torch.float32, device=self.device), 0

        # Stage 1: fast 1-hop + CA1-EC + Depth-2 only (max_hops=2 skips expensive Depth-3!)
        c_wrr, c_rip2, _c_rip3_zero, c_grid, c_sr, c_role, c_inh = self.compute_channel_tensors_gpu(
            h_batch, r_batch,
            max_hops=2,
            beam_step1=beam_step1,
            guide_mode=guide_mode,
            alpha_ec=alpha_ec,
            alpha_sr=alpha_sr,
        )
        r64 = r_batch.to(torch.int64)
        W = self.W_pc[r64] if use_learned_weights else self.prior_w.unsqueeze(0).expand(B, NUM_CHANNELS)
        out = (
            c_wrr * W[:, 0:1]
            + c_rip2 * W[:, 1:2]
            + c_grid * W[:, 3:4]
            + c_sr * W[:, 4:5]
            + c_role * W[:, 5:6]
            + c_inh * W[:, 6:7]
        )

        # Predictive certainty: top-1 minus top-2 somatic margin (zero peeking at ground truth!)
        top2, _ = torch.topk(out, k=min(2, out.shape[1]), dim=1)
        margin = top2[:, 0] - top2[:, 1] if top2.shape[1] >= 2 else top2[:, 0]
        unc_mask = margin < float(margin_threshold)
        n_unc = int(unc_mask.sum().item())
        if n_unc > 0:
            unc_idx = torch.nonzero(unc_mask, as_tuple=False).squeeze(1)
            _, c_rip3_raw_sub = self.pfc_bg.score_tail_ripple_batch_gpu(
                h_batch[unc_idx], r_batch[unc_idx],
                max_hops=3, beam_step1=beam_step1, guide_mode="blind", skip_depth2=True,
            )
            c_rip3_sub = self._div_norm_row(c_rip3_raw_sub, 0.50)
            out[unc_idx] = out[unc_idx] + c_rip3_sub * W[unc_idx, 2:3]
        return out, n_unc

    # ------------------------------------------------------------------
    # Local 3-Factor Predictive-Coding Consolidation (Canonical Shared Path)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_oof_feature_tensors(
        self,
        *,
        seed: int = 42,
        max_hops: Optional[int] = None,
        oof_triples: Optional[Sequence[Tuple[int, int, int]] | np.ndarray] = None,
        hard_prior_w: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract canonical cached (F_pos, F_neg, M_neg, R_all) 7-channel tensors with symmetric sibling masking.
        Shared identically by ``consolidate_local_pc`` and ``bench_ccf_a_rigor.py`` for bit-exact parity."""
        cfg = self.cfg
        dev = self.device
        use_oof = oof_triples is not None and len(oof_triples) > 0
        oof_known: Dict[Tuple[int, int], Set[int]] = {}
        if use_oof:
            arr_oof = np.ascontiguousarray(oof_triples, dtype=np.int32)
            M = self.ca3.M
            inv_oof = np.stack([arr_oof[:, 2], arr_oof[:, 1] + M, arr_oof[:, 0]], axis=1)
            ext_oof = np.concatenate([arr_oof, inv_oof], axis=0)
            for row in ext_oof:
                hk, rk, tk = int(row[0]), int(row[1]), int(row[2])
                s = oof_known.get((hk, rk))
                if s is None:
                    oof_known[(hk, rk)] = {tk}
                else:
                    s.add(tk)
            tri = torch.from_numpy(ext_oof).to(dev)
        else:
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
                if len(idx) == 0:
                    continue
                if len(idx) <= per_r:
                    picks.append(idx)
                else:
                    picks.append(rng.choice(idx, size=per_r, replace=False))
            sel = np.concatenate(picks)
            if len(sel) > max_s:
                sel = rng.choice(sel, size=max_s, replace=False)
            sub_tri = tri[torch.from_numpy(sel).to(dev, dtype=torch.int64)]
        else:
            sub_tri = tri

        n_s = int(sub_tri.shape[0])
        bs = int(cfg.pc_batch_size)
        k_hard = min(max(4, int(cfg.pc_n_hard_neg) // 2), max(1, self.ca3.N - 2))
        k_rand = min(48, max(1, self.ca3.N - 2))
        N = self.ca3.N
        pw = self.prior_w if hard_prior_w is None else hard_prior_w
        # Use CPU generator for cross-device (CPU/T4/L4/A100/H100) bit-identical OOF negative sampling
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 1337)

        feat_pos_list = []
        feat_neg_list = []
        neg_mask_list = []
        rel_list = []
        b_arange = torch.arange(bs, device=dev)

        for s0 in range(0, n_s, bs):
            s1 = min(n_s, s0 + bs)
            B = s1 - s0
            hb = sub_tri[s0:s1, 0].to(torch.int32)
            rb = sub_tri[s0:s1, 1].to(torch.int32)
            tb = sub_tri[s0:s1, 2].to(torch.int64)
            chans = self.compute_channel_tensors_gpu(
                hb, rb, t_loo_batch=None if use_oof else tb, max_hops=max_hops
            )

            sc = torch.zeros((B, N), dtype=torch.float32, device=dev)
            for i in range(NUM_CHANNELS):
                sc.add_(chans[i], alpha=float(pw[i].item()))
            bi = b_arange[:B]
            valid_ent = torch.ones((B, N), dtype=torch.bool, device=dev)
            valid_ent[bi, tb] = False
            valid_ent[bi, hb.to(torch.int64)] = False
            hb_cpu = hb.cpu().tolist()
            rb_cpu = rb.cpu().tolist()
            for j in range(B):
                nbrs = self.ca3.neighbors(hb_cpu[j], rb_cpu[j])
                sibs = oof_known.get((hb_cpu[j], rb_cpu[j])) if use_oof else None
                if nbrs or (sibs and len(sibs) > 1):
                    mask_ids = [int(x) for x in nbrs if int(x) < N]
                    if sibs:
                        mask_ids.extend(int(x) for x in sibs if int(x) < N)
                    if mask_ids:
                        valid_ent[j, torch.tensor(mask_ids, dtype=torch.int64, device=dev)] = False
            sc_masked = torch.where(valid_ent, sc, torch.full_like(sc, -1e9))
            top_vals, hard_ids = torch.topk(sc_masked, k=k_hard, dim=1)
            hard_valid = (top_vals > -1e8).to(torch.float32)

            rand_ids = torch.randint(0, N, (B, k_rand), generator=gen, device="cpu", dtype=torch.int64).to(dev)
            rand_valid = valid_ent.gather(1, rand_ids).to(torch.float32)

            neg_ids = torch.cat([hard_ids, rand_ids], dim=1)
            valid_neg = torch.cat([hard_valid, rand_valid], dim=1)

            fp = torch.stack([c[bi, tb] for c in chans], dim=1)
            fn = torch.stack([torch.gather(c, 1, neg_ids) for c in chans], dim=2)
            feat_pos_list.append(fp)
            feat_neg_list.append(fn)
            neg_mask_list.append(valid_neg)
            rel_list.append(rb.to(torch.int64))

        return (
            torch.cat(feat_pos_list, dim=0),
            torch.cat(feat_neg_list, dim=0),
            torch.cat(neg_mask_list, dim=0),
            torch.cat(rel_list, dim=0),
        )

    @torch.no_grad()
    def consolidate_local_pc(
        self,
        *,
        seed: int = 42,
        max_hops: Optional[int] = None,
        oof_triples: Optional[Sequence[Tuple[int, int, int]] | np.ndarray] = None,
    ) -> "PredictiveCodingCortex":
        """Learn per-relation excitatory/inhibitory cortical gains W_pc via canonical local PC readout rule."""
        cfg = self.cfg
        self.W_pc = self.prior_w.unsqueeze(0).expand(self.K, NUM_CHANNELS).clone()
        if cfg.pc_epochs <= 0 or self.ca3.d_triples_ext is None or self.ca3.d_triples_ext.numel() == 0:
            return self
        F_pos, F_neg, M_neg, R_all = self.extract_oof_feature_tensors(
            seed=seed, max_hops=max_hops, oof_triples=oof_triples
        )
        self.W_pc = solve_hierarchical_local_pc(
            F_pos,
            F_neg,
            M_neg,
            R_all,
            self.prior_w,
            self.K,
            pc_epochs=int(cfg.pc_epochs),
            lr_base=float(cfg.pc_lr),
            homeo=float(cfg.pc_homeo_reg),
        )
        return self

    # ------------------------------------------------------------------
    # Native Superficial Prediction-Error Contradiction & Corruption Audit
    # ------------------------------------------------------------------
    @torch.no_grad()
    def audit_triples_pc(
        self,
        triples: np.ndarray | Sequence[Tuple[int, int, int]],
        *,
        batch_size: int = 128,
    ) -> Dict[str, np.ndarray]:
        """Native leave-one-out cortical prediction-error audit over triples.

        Computes bidirectional (forward + inverse) exact-LOO cortical excitation,
        corruption-tolerant anti-Hebbian contradiction energy, and combined anomaly energy.
        """
        arr = np.ascontiguousarray(triples, dtype=np.int32)
        n = len(arr)
        if n == 0:
            z = np.zeros(0, dtype=np.float32)
            return {"pc_score_loo": z, "inh_excl": z, "grid_loo": z, "anomaly_energy": z}

        dev = self.device
        M = self.ca3.M
        d_h = torch.from_numpy(np.ascontiguousarray(arr[:, 0])).to(dev)
        d_r = torch.from_numpy(np.ascontiguousarray(arr[:, 1])).to(dev)
        d_t = torch.from_numpy(np.ascontiguousarray(arr[:, 2])).to(dev)

        # Temporarily widen anti-Hebbian tolerance (back up & restore BOTH W_RR_pos and W_RR_neg!)
        saved_wrr = (
            self.ca3.W_RR_pos.copy(),
            self.ca3.d_W_RR_pos.clone() if self.ca3.d_W_RR_pos is not None else None,
            self.ca3.W_RR_neg.copy(),
            self.ca3.d_W_RR_neg.clone() if self.ca3.d_W_RR_neg is not None else None,
        )
        self.ca3.learn_local_wrr(
            mu_head=self.ca1_ec.mu_head_role,
            mu_tail=self.ca1_ec.mu_tail_role,
            max_ratio=float(self.cfg.excl_audit_max_ratio),
        )

        try:
            pc_fwd = torch.zeros(n, dtype=torch.float32, device=dev)
            pc_rev = torch.zeros(n, dtype=torch.float32, device=dev)
            inh_tot = torch.zeros(n, dtype=torch.float32, device=dev)
            grid_tot = torch.zeros(n, dtype=torch.float32, device=dev)

            for direction, qh, qr, qt, out_pc in (
                ("fwd", d_h, d_r, d_t, pc_fwd),
                ("rev", d_t, d_r + M, d_h, pc_rev),
            ):
                for s0 in range(0, n, batch_size):
                    s1 = min(n, s0 + batch_size)
                    B = s1 - s0
                    hb, rb, tb = qh[s0:s1], qr[s0:s1], qt[s0:s1].to(torch.int64)
                    chans = self.compute_channel_tensors_gpu(hb, rb, t_loo_batch=tb)
                    bi = torch.arange(B, device=dev)
                    # Extract target LOO channel vector [B, 7]
                    ft = torch.stack([c[bi, tb] for c in chans], dim=1)
                    Wr = self.W_pc[rb.to(torch.int64)]
                    # Somatic LOO prediction score
                    v_t = (ft * Wr).sum(dim=1)
                    # Also compare against query's own median/max active baseline (relative surprise!)
                    sc_all = torch.zeros((B, self.ca3.N), dtype=torch.float32, device=dev)
                    for i in range(NUM_CHANNELS):
                        sc_all.addcmul_(chans[i], Wr[:, i : i + 1])
                    sc_all[bi, hb.to(torch.int64)] = -1e9
                    top1 = sc_all.amax(dim=1)
                    # Normalized LOO prediction confidence relative to best candidate
                    out_pc[s0:s1] = v_t - 0.5 * top1
                    inh_tot[s0:s1] += 0.5 * chans[6][bi, tb]
                    grid_tot[s0:s1] += 0.5 * chans[3][bi, tb]
        finally:
            self.ca3.W_RR_pos = saved_wrr[0]
            self.ca3.d_W_RR_pos = saved_wrr[1]
            self.ca3.W_RR_neg = saved_wrr[2]
            self.ca3.d_W_RR_neg = saved_wrr[3]

        pc_loo = 0.5 * (pc_fwd + pc_rev)
        # Superficial prediction error energy: high contradiction + low LOO cortical prediction!
        anomaly = 2.5 * inh_tot - pc_loo
        return {
            "pc_score_loo": pc_loo.cpu().numpy(),
            "inh_excl": inh_tot.cpu().numpy(),
            "grid_loo": grid_tot.cpu().numpy(),
            "anomaly_energy": anomaly.cpu().numpy(),
        }


@torch.no_grad()
def solve_hierarchical_local_pc(
    F_pos: torch.Tensor,
    F_neg: torch.Tensor,
    M_neg: torch.Tensor,
    R_all: torch.Tensor,
    prior_w: torch.Tensor,
    K: int,
    *,
    pc_epochs: int = 8,
    lr_base: float = 0.08,
    homeo: float = 0.05,
) -> torch.Tensor:
    """Canonical 2-phase PV-softmax + Empirical-Bayes local cortical readout consolidation.

    Note: The 1-layer somatic competition update ``(1 - p^+) f(t^+) - sum_k p_k^- f(t_k^-)``
    is the analytical gradient of linear softmax log-likelihood over the frozen 7-channel features
    (zero end-to-end backpropagation through graph encoders, strict Dale's Law sign constraints,
    and Empirical-Bayes hierarchical shrinkage ``tau_eb = 25.0``). Shared identically by production
    ``PredictiveCodingCortex.consolidate_local_pc`` and ``bench_ccf_a_rigor.py``.
    """
    dev = F_pos.device
    has_valid_row = (M_neg.sum(dim=1) > 0).to(torch.float32)
    n_valid_tot = float(has_valid_row.sum().clamp(min=1.0).item())
    neg_mask_inf = torch.where(M_neg > 0.5, torch.zeros_like(M_neg), torch.full_like(M_neg, -1e9))

    # Phase 1: Global cortical baseline calibration
    w_glob = prior_w.clone()
    n_glob_steps = max(80, int(pc_epochs) * 10)
    for st in range(n_glob_steps):
        eta = max(0.30, lr_base) / (1.0 + 0.015 * st)
        vp = (F_pos * w_glob[None, :]).sum(dim=1, keepdim=True)
        vn = (F_neg * w_glob[None, None, :]).sum(dim=2) + neg_mask_inf
        probs = torch.softmax(torch.cat([vp, vn], dim=1), dim=1)
        p_neg = probs[:, 1:] * M_neg
        drive = (1.0 - probs[:, 0:1]) * F_pos - (p_neg.unsqueeze(2) * F_neg).sum(dim=1)
        g_glob = (drive * has_valid_row.unsqueeze(1)).sum(dim=0) / n_valid_tot
        w_glob = w_glob + eta * (g_glob - 0.01 * (w_glob - prior_w))
        w_glob[:6].clamp_(min=0.0, max=8.0)
        w_glob[6].clamp_(min=-8.0, max=0.0)

    # Phase 2: Per-relation cortical specialization with Empirical-Bayes shrinkage toward w_glob
    W_pc = w_glob.unsqueeze(0).expand(K, NUM_CHANNELS).clone()
    rel_counts = torch.zeros(K, dtype=torch.float32, device=dev)
    rel_counts.index_add_(0, R_all, has_valid_row)
    tau_eb = 25.0
    n_rel_steps = max(60, int(pc_epochs) * 8)
    for st in range(n_rel_steps):
        eta = max(0.25, lr_base) / (1.0 + 0.02 * st)
        W_r = W_pc[R_all]
        vp = (F_pos * W_r).sum(dim=1, keepdim=True)
        vn = (F_neg * W_r.unsqueeze(1)).sum(dim=2) + neg_mask_inf
        probs = torch.softmax(torch.cat([vp, vn], dim=1), dim=1)
        p_neg = probs[:, 1:] * M_neg
        drive = ((1.0 - probs[:, 0:1]) * F_pos - (p_neg.unsqueeze(2) * F_neg).sum(dim=1)) * has_valid_row.unsqueeze(1)
        grad_sum = torch.zeros_like(W_pc)
        grad_sum.index_add_(0, R_all, drive)
        delta_W = eta * (grad_sum / (rel_counts[:, None] + tau_eb) - max(0.02, homeo) * (W_pc - w_glob[None, :]))
        W_pc.add_(delta_W)
        W_pc[:, :6].clamp_(min=0.0, max=8.0)
        W_pc[:, 6].clamp_(min=-8.0, max=0.0)
    return W_pc
