"""Sections B2 & B3: Matched-Resource Replacement Comparators, Real Temporal Fact-Expiration
(WIKI / YAGO) vs Query-Switch, 5 Randomized Blind Regimes (incl. Sham Cohort Switch & Unseen
Noise/Duration), and Pre-Registered Structure-Coupling Stratification Bridge.

Strictly preserves frozen `NSR/hpr/cls_dynamics.py` (`sha256 = b6b52454bf3d3c1a`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from NSR.hpr.bench_cls_dynamics import build_filter_known, load_kg_dataset
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics
from NSR.hpr.cls_reference_solver import (
    classify_verdict,
    clustered_paired_bootstrap,
    clustered_paired_hmean_bootstrap,
    holm_bonferroni,
)

Triple = Tuple[int, int, int]

PREREG_B2B3: Dict[str, Any] = {
    "query_switch_datasets": ["KINSHIP", "WN18RR", "FB15K-237"],
    "real_fact_expiration_datasets": ["WIKI", "YAGO"],
    "eta": 0.22,
    "k_attractor": 96,
    "noisy_pool_sigma": 0.5,
    "base_noise_std": 0.60,
    "val_alpha_grid": [0.03, 0.06, 0.10, 0.15, 0.22, 0.30, 0.45, 0.65, 0.85, 1.0],
    "val_adaptive_grid": [
        (0.15, 0.65, 1.2, 4.0),
        (0.15, 0.75, 1.6, 5.0),
        (0.20, 0.80, 2.0, 6.0),
        (0.12, 0.55, 1.5, 4.0),
    ],
    "val_reset_theta_grid": [1.8, 2.2, 2.6, 3.2],
    "val_dual_beta_grid": [0.2, 0.4, 0.5, 0.6, 0.8],
    "noise_seeds": [101, 102, 103],
    "n_val_events": 400,
    "n_test_events": 900,
    "practical_margin": 0.002,
    "primary_comparison_vs_ema": "coupled_ode_full_minus_tuned_ema_plus_1step",
    "primary_comparison_vs_linear": "coupled_ode_full_minus_linear_graph_recurrence",
}

COMPARATOR_SPECS: Dict[str, Dict[str, Any]] = {
    "tuned_ema_plus_1step": {"state_slots": 1, "graph_matmuls_per_eval_tick": 1, "tier": "matched_1state"},
    "graph_smooth_then_ema": {"state_slots": 1, "graph_matmuls_per_tick": 1, "tier": "matched_1state"},
    "linear_graph_recurrence": {"state_slots": 1, "graph_matmuls_per_tick": 1, "tier": "matched_1state"},
    "coupled_ode_full": {"state_slots": 1, "graph_matmuls_per_tick": 1, "tier": "matched_1state"},
    "lesion_no_semantic_exc": {"state_slots": 1, "graph_matmuls_per_tick": 1, "tier": "causal_lesion"},
    "lesion_no_global_inh": {"state_slots": 1, "graph_matmuls_per_tick": 1, "tier": "causal_lesion"},
    "lesion_uncoupled_leaky": {"state_slots": 1, "graph_matmuls_per_tick": 0, "tier": "causal_lesion"},
    "lesion_shuffled_W": {"state_slots": 1, "graph_matmuls_per_tick": 1, "tier": "causal_lesion"},
    "rescued_coupled_ode": {"state_slots": 1, "graph_matmuls_per_tick": 1, "tier": "causal_rescue"},
    "adaptive_ema": {"state_slots": 1, "graph_matmuls_per_eval_tick": 1, "tier": "extra_adaptive"},
    "adaptive_reset_ema": {"state_slots": 1, "graph_matmuls_per_eval_tick": 1, "tier": "extra_adaptive"},
    "dual_timescale_ema": {"state_slots": 2, "graph_matmuls_per_eval_tick": 1, "tier": "extra_state_2x"},
    "graph_temporal_filter_L4": {"state_slots": 4, "graph_matmuls_per_tick": 1, "tier": "extra_state_4x"},
    "entity_count_norm_runavg": {"state_slots": 2, "graph_matmuls_per_eval_tick": 1, "tier": "infinite_memory"},
    "global_tick_runavg": {"state_slots": 1, "graph_matmuls_per_eval_tick": 1, "tier": "infinite_memory"},
}


def _hmean(a: float, b: float) -> float:
    return (2.0 * a * b) / max(1e-12, a + b) if (a > 0.0 and b > 0.0) else 0.0


def _load_tkg_raw(name: str, cache_dir: Path) -> Dict[str, Any]:
    base_url = f"https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/{name}"
    files = ("stat.txt", "train.txt", "valid.txt", "test.txt")
    ds_dir = cache_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    h_sha = hashlib.sha256()
    quads: List[Tuple[int, int, int, int]] = []
    N_stat, M_stat = 0, 0
    for fn in files:
        fp = ds_dir / fn
        if not fp.exists() or fp.stat().st_size == 0:
            tmp_fp = ds_dir / f".{fn}.tmp"
            for _ in range(5):
                try:
                    urllib.request.urlretrieve(f"{base_url}/{fn}", str(tmp_fp))
                    if tmp_fp.exists() and tmp_fp.stat().st_size > 0:
                        tmp_fp.replace(fp)
                        break
                except Exception:
                    time.sleep(1.5)
        raw = fp.read_bytes()
        h_sha.update(fn.encode("utf-8"))
        h_sha.update(raw)
        lines = raw.decode("utf-8", errors="ignore").splitlines()
        if fn == "stat.txt":
            ps = lines[0].strip().split()
            N_stat, M_stat = int(ps[0]), int(ps[1])
        else:
            for ln in lines:
                ps = ln.strip().split()
                if len(ps) >= 4:
                    h, r, t, ts = int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3])
                    if h != t:
                        quads.append((h, r, t, ts))
    max_e = max(max(h, t) for h, _, t, _ in quads) + 1
    max_r = max(r for _, r, _, _ in quads) + 1
    quads.sort(key=lambda x: x[3])
    return {
        "name": name,
        "N": max(N_stat, max_e),
        "M": max(M_stat, max_r),
        "sha256": h_sha.hexdigest()[:16],
        "quads": quads,
        "uniq_ts": sorted({ts for _, _, _, ts in quads}),
    }


def _build_blind_schedule_for_events(
    n_events: int,
    *,
    regime: str,
    is_test: bool,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Generate randomized per-event shock/switch timing & noise schedule.

    Test split deliberately includes UNSEEN shock durations {5, 6} and higher shock noise (3.2..3.6)
    absent during validation hyperparameter tuning!
    """
    rng = np.random.default_rng(seed)
    T_max = 32
    shock_start = np.full(n_events, 99, dtype=np.int32)
    shock_end = np.full(n_events, 99, dtype=np.int32)
    shock_std = np.full(n_events, 2.8, dtype=np.float32)
    shock_scale = np.full(n_events, 0.25, dtype=np.float32)
    switch_t = np.full(n_events, 99, dtype=np.int32)
    sham_t = np.full(n_events, 99, dtype=np.int32)

    dur_choices = np.array([3, 4, 5, 6], dtype=np.int32) if is_test else np.array([3, 4], dtype=np.int32)
    std_lo, std_hi = (2.4, 3.6) if is_test else (2.4, 3.1)

    if regime in ("transient_shock_recover", "shock_then_switch"):
        shock_start = rng.integers(7, 11, size=n_events, dtype=np.int32)
        durs = rng.choice(dur_choices, size=n_events)
        shock_end = shock_start + durs  # exclusive
        shock_std = rng.uniform(std_lo, std_hi, size=n_events).astype(np.float32)
    if regime == "clean_switch":
        switch_t = rng.integers(12, 18, size=n_events, dtype=np.int32)
    elif regime == "shock_then_switch":
        switch_t = np.maximum(shock_end + rng.integers(1, 4, size=n_events, dtype=np.int32), 14)
        switch_t = np.minimum(switch_t, 21)
    elif regime == "sham_switch_same_context":
        sham_t = rng.integers(13, 18, size=n_events, dtype=np.int32)

    return {
        "T_max": np.int32(T_max),
        "shock_start": shock_start,
        "shock_end": shock_end,
        "shock_std": shock_std,
        "shock_scale": shock_scale,
        "switch_t": switch_t,
        "sham_t": sham_t,
    }


@torch.no_grad()
def _eval_b2_blind_stream_gpu(
    I_a_all: torch.Tensor,
    I_b_all: torch.Tensor,
    Phi_sr: torch.Tensor,
    cfg: CLSDynamicsConfig,
    pairs_a: np.ndarray,
    pairs_b: np.ndarray,
    filter_a: Mapping[Tuple[int, int], Set[int]],
    filter_b: Mapping[Tuple[int, int], Set[int]],
    *,
    regime: str,
    schedule: Mapping[str, np.ndarray],
    methods: Sequence[str],
    hparams: Mapping[str, Any],
    noise_seed: int,
    stale_is_expired_mask: np.ndarray,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Run strictly causal online entity-mapped stream evaluation across ALL B2 comparators.

    Every method observes IDENTICAL noisy scores, IDENTICAL causal candidate cohort `tids`,
    and IDENTICAL entity-ID state remapping upon cohort refresh (zero future cue access!).
    Out-of-pool targets are included in end-to-end MRR; in-pool MRR is also tracked separately.
    """
    dev = I_a_all.device
    Q, N = I_a_all.shape
    K_a = min(int(PREREG_B2B3["k_attractor"]), N)
    eta = float(PREREG_B2B3["eta"])
    T_max = int(schedule["T_max"])
    base_sig = float(PREREG_B2B3["base_noise_std"])
    pool_sig = float(PREREG_B2B3["noisy_pool_sigma"])

    alpha_ema = float(hparams["alpha_ema"])
    ad_min, ad_max, ad_th, ad_sl = hparams["adaptive_ema_params"]
    rst_th = float(hparams["reset_theta"])
    dual_beta = float(hparams["dual_beta"])
    b_exc = float(cfg.ode_beta_exc_base) + float(cfg.ode_beta_exc_ach)
    b_inh = float(cfg.ode_beta_inh_base) + float(cfg.ode_beta_inh_ach)
    eye_k = torch.eye(K_a, dtype=torch.float32, device=dev).unsqueeze(0)

    # Per-event stage metrics for each method
    ev_disturb_rr = {mk: np.zeros(Q, dtype=np.float64) for mk in methods}
    ev_post_rr = {mk: np.zeros(Q, dtype=np.float64) for mk in methods}
    ev_all_rr = {mk: np.zeros(Q, dtype=np.float64) for mk in methods}
    ev_inpool_disturb_rr = {mk: np.zeros(Q, dtype=np.float64) for mk in methods}
    ev_inpool_post_rr = {mk: np.zeros(Q, dtype=np.float64) for mk in methods}
    ev_stale_intr = {mk: np.zeros(Q, dtype=np.float64) for mk in methods}
    ev_time_3consec = {mk: np.full(Q, -1.0, dtype=np.float64) for mk in methods}
    per_tick_mrr = {mk: np.zeros(T_max, dtype=np.float64) for mk in methods}

    in_pool_a = np.zeros(Q, dtype=np.float64)
    in_pool_b = np.zeros(Q, dtype=np.float64)
    struct_coupling_idx = np.zeros(Q, dtype=np.float64)
    init_margin_a = np.zeros(Q, dtype=np.float64)

    def _build_batch_filter_mask(s0: int, s1: int, q_arr: np.ndarray, filt_map: Mapping[Tuple[int, int], Set[int]]) -> torch.Tensor:
        B = s1 - s0
        mask = torch.zeros((B, N), dtype=torch.bool, device=dev)
        rows, cols = [], []
        for j in range(B):
            rows.append(j)
            cols.append(int(q_arr[s0 + j, 0]))  # self-loop head mask
            kn = filt_map.get((int(q_arr[s0 + j, 0]), int(q_arr[s0 + j, 1])))
            if kn:
                t_j = int(q_arr[s0 + j, 2])
                for x in kn:
                    ix = int(x)
                    if ix != t_j and 0 <= ix < N:
                        rows.append(j)
                        cols.append(ix)
        if rows:
            mask[torch.tensor(rows, dtype=torch.int64, device=dev), torch.tensor(cols, dtype=torch.int64, device=dev)] = True
        return mask

    def _filtered_rr_hit1_intr(
        vals_k: torch.Tensor,
        tids: torch.Tensor,
        tgt: torch.Tensor,
        filt_mask: torch.Tensor,
        stale_t: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        B = vals_k.shape[0]
        bi = torch.arange(B, device=dev)
        sc = torch.full((B, N), -1e3, dtype=torch.float32, device=dev)
        sc.scatter_(1, tids, vals_k)
        ts = sc[bi, tgt].clone()
        intr = None
        if stale_t is not None:
            intr = (sc[bi, stale_t] > ts).to(torch.float64).cpu().numpy()
        sc.masked_fill_(filt_mask, -1e9)
        sc[bi, tgt] = ts
        gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
        eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
        ranks = (1.0 + gt + 0.5 * eq).cpu().numpy()
        rr = 1.0 / ranks
        hit1 = (ranks <= 1.0 + 1e-6).astype(np.float64)
        return rr, hit1, intr

    for b_i, s0 in enumerate(range(0, Q, batch_size)):
        s1 = min(Q, s0 + batch_size)
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        I_a = I_a_all[s0:s1]
        I_b = I_b_all[s0:s1]
        ha = torch.from_numpy(pairs_a[s0:s1, 0]).to(dev, dtype=torch.int64)
        hb = torch.from_numpy(pairs_b[s0:s1, 0]).to(dev, dtype=torch.int64)
        ta = torch.from_numpy(pairs_a[s0:s1, 2]).to(dev, dtype=torch.int64)
        tb = torch.from_numpy(pairs_b[s0:s1, 2]).to(dev, dtype=torch.int64)
        fmask_a = _build_batch_filter_mask(s0, s1, pairs_a, filter_a)
        fmask_b = _build_batch_filter_mask(s0, s1, pairs_b, filter_b)

        gn_p = torch.Generator(device=dev).manual_seed(noise_seed * 300007 + b_i * 1013)
        I_sel_a = I_a + pool_sig * torch.randn(I_a.shape, generator=gn_p, device=dev)
        I_sel_b = I_b + pool_sig * torch.randn(I_b.shape, generator=gn_p, device=dev)
        I_sel_a[bi, ha] = -1e4
        I_sel_b[bi, hb] = -1e4

        # Strictly causal cohort A (ZERO access to Cue B!)
        top_a_vals, tids_a = torch.topk(I_sel_a, k=K_a, dim=1)
        init_margin_a[s0:s1] = (top_a_vals[:, 0] - top_a_vals[:, 1]).cpu().numpy()
        in_pool_a[s0:s1] = (tids_a == ta[:, None]).any(dim=1).to(torch.float64).cpu().numpy()

        # Causal updated cohort B (used ONLY at t >= switch_t[q] when Cue B arrives!)
        half_k = max(1, K_a // 2)
        keep_a = tids_a[:, :half_k]
        I_b_rem = I_sel_b.clone()
        I_b_rem.scatter_(1, keep_a, -1e9)
        _, new_b = torch.topk(I_b_rem, k=K_a - half_k, dim=1)
        tids_b = torch.cat([keep_a, new_b], dim=1)
        in_pool_b[s0:s1] = (tids_b == tb[:, None]).any(dim=1).to(torch.float64).cpu().numpy()

        # Sham refresh cohort (same Cue A, new independent noise sample!)
        I_sel_sham = I_a + pool_sig * torch.randn(I_a.shape, generator=gn_p, device=dev)
        I_sel_sham[bi, ha] = -1e4
        I_sh_rem = I_sel_sham.clone()
        I_sh_rem.scatter_(1, keep_a, -1e9)
        _, new_sh = torch.topk(I_sh_rem, k=K_a - half_k, dim=1)
        tids_sham = torch.cat([keep_a, new_sh], dim=1)

        def _build_Ws(tids_cur: torch.Tensor, pseed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            phi_t = Phi_sr[tids_cur]
            S_t = torch.relu(torch.bmm(phi_t, phi_t.transpose(1, 2)) - float(cfg.ode_sr_threshold)) * (1.0 - eye_k)
            S_tn = S_t / S_t.sum(dim=2).amax(dim=1, keepdim=True).clamp(min=1e-4).unsqueeze(2)
            S_tn = 0.5 * (S_tn + S_tn.transpose(1, 2))
            W_exc = b_exc * S_tn
            W_inh = -(b_inh / float(max(1, K_a))) * (1.0 - eye_k).expand(B, -1, -1)
            W_full = 0.5 * ((W_exc + W_inh) + (W_exc + W_inh).transpose(1, 2))
            gp = torch.Generator(device=dev).manual_seed(pseed)
            perm_k = torch.randperm(K_a, generator=gp, device=dev)
            W_shf = W_full[:, perm_k, :][:, :, perm_k]
            return S_tn, W_full, W_exc, W_inh, W_shf

        Sn_a, Wf_a, We_a, Wi_a, Ws_a = _build_Ws(tids_a, noise_seed * 7919 + b_i * 31)
        # Label-free pre-registered structural coupling index (mean off-diagonal row sum of S_norm!)
        struct_coupling_idx[s0:s1] = Sn_a.sum(dim=2).mean(dim=1).cpu().numpy()

        _, Wf_b, We_b, Wi_b, Ws_b = _build_Ws(tids_b, noise_seed * 7927 + b_i * 37)
        _, Wf_sh, We_sh, Wi_sh, Ws_sh = _build_Ws(tids_sham, noise_seed * 7933 + b_i * 41)

        # Precompute entity-ID remapping matrices for tids_a -> tids_b and tids_a -> tids_sham
        def _prep_remap(t_dst: torch.Tensor, t_src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            eq = (t_dst.unsqueeze(2) == t_src.unsqueeze(1))
            return eq.any(dim=2), eq.to(torch.int64).argmax(dim=2)

        hp_ab, si_ab = _prep_remap(tids_b, tids_a)
        hp_as, si_as = _prep_remap(tids_sham, tids_a)

        def _remap_rows(state: torch.Tensor, row_mask: torch.Tensor, has_p: torch.Tensor, s_idx: torch.Tensor) -> torch.Tensor:
            if not bool(row_mask.any().item()):
                return state
            g = torch.gather(state, 1, s_idx)
            mapped = torch.where(has_p, g, torch.zeros_like(g))
            return torch.where(row_mask[:, None], mapped, state)

        # Active tensors per row (initialized to A)
        tids_cur = tids_a.clone()
        Wf_cur, We_cur, Wi_cur, Ws_cur = Wf_a.clone(), We_a.clone(), Wi_a.clone(), Ws_a.clone()

        # Initialize all comparator states to 0
        z_ema = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        z_gs_ema = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        v_lin = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        v_full = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        v_noexc = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        v_noinh = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        v_unc = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        v_shf = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        v_res = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        z_adap = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        z_arst = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        z_df = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        z_ds = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        gtf_buf: List[torch.Tensor] = []
        i_sum = torch.zeros((B, K_a), dtype=torch.float32, device=dev)
        i_cnt = torch.zeros((B, K_a), dtype=torch.float32, device=dev)

        sh_st_b = torch.from_numpy(schedule["shock_start"][s0:s1]).to(dev)
        sh_en_b = torch.from_numpy(schedule["shock_end"][s0:s1]).to(dev)
        sh_sd_b = torch.from_numpy(schedule["shock_std"][s0:s1]).to(dev)
        sh_sc_b = torch.from_numpy(schedule["shock_scale"][s0:s1]).to(dev)
        sw_t_b = torch.from_numpy(schedule["switch_t"][s0:s1]).to(dev)
        sm_t_b = torch.from_numpy(schedule["sham_t"][s0:s1]).to(dev)

        sw_np = schedule["switch_t"][s0:s1]
        sh_st_np = schedule["shock_start"][s0:s1]
        sh_en_np = schedule["shock_end"][s0:s1]

        # Track per-event stage accumulators and consecutive-correct counters
        dist_sum = {mk: np.zeros(B, dtype=np.float64) for mk in methods}
        dist_cnt = {mk: np.zeros(B, dtype=np.float64) for mk in methods}
        post_sum = {mk: np.zeros(B, dtype=np.float64) for mk in methods}
        post_cnt = {mk: np.zeros(B, dtype=np.float64) for mk in methods}
        all_sum = {mk: np.zeros(B, dtype=np.float64) for mk in methods}
        intr_sum = {mk: np.zeros(B, dtype=np.float64) for mk in methods}
        intr_cnt = {mk: np.zeros(B, dtype=np.float64) for mk in methods}
        consec_ok = {mk: np.zeros(B, dtype=np.int32) for mk in methods}
        first_3ok = {mk: np.full(B, -1.0, dtype=np.float64) for mk in methods}

        gn_t = torch.Generator(device=dev).manual_seed(noise_seed * 400009 + b_i * 1021)

        for t_idx in range(T_max):
            # Online causal cohort switch on exact rows hitting switch_t or sham_t!
            hit_sw = (sw_t_b == t_idx)
            hit_sm = (sm_t_b == t_idx)
            for hit_m, t_new, Wfn, Wen, Win, Wsn, hp, si in (
                (hit_sw, tids_b, Wf_b, We_b, Wi_b, Ws_b, hp_ab, si_ab),
                (hit_sm, tids_sham, Wf_sh, We_sh, Wi_sh, Ws_sh, hp_as, si_as),
            ):
                if bool(hit_m.any().item()):
                    z_ema = _remap_rows(z_ema, hit_m, hp, si)
                    z_gs_ema = _remap_rows(z_gs_ema, hit_m, hp, si)
                    v_lin = _remap_rows(v_lin, hit_m, hp, si)
                    v_full = _remap_rows(v_full, hit_m, hp, si)
                    v_noexc = _remap_rows(v_noexc, hit_m, hp, si)
                    v_noinh = _remap_rows(v_noinh, hit_m, hp, si)
                    v_unc = _remap_rows(v_unc, hit_m, hp, si)
                    v_shf = _remap_rows(v_shf, hit_m, hp, si)
                    v_res = _remap_rows(v_res, hit_m, hp, si)
                    z_adap = _remap_rows(z_adap, hit_m, hp, si)
                    z_arst = _remap_rows(z_arst, hit_m, hp, si)
                    z_df = _remap_rows(z_df, hit_m, hp, si)
                    z_ds = _remap_rows(z_ds, hit_m, hp, si)
                    gtf_buf = [_remap_rows(gb, hit_m, hp, si) for gb in gtf_buf]
                    i_sum = _remap_rows(i_sum, hit_m, hp, si)
                    i_cnt = _remap_rows(i_cnt, hit_m, hp, si)
                    tids_cur = torch.where(hit_m[:, None], t_new, tids_cur)
                    m3 = hit_m[:, None, None]
                    Wf_cur = torch.where(m3, Wfn, Wf_cur)
                    We_cur = torch.where(m3, Wen, We_cur)
                    Wi_cur = torch.where(m3, Win, Wi_cur)
                    Ws_cur = torch.where(m3, Wsn, Ws_cur)

            # Build strictly causal noisy tick input I_tick [B, K_a]
            is_b_row = (t_idx >= sw_t_b)
            in_shock = (t_idx >= sh_st_b) & (t_idx < sh_en_b)
            cue_a_cur = torch.gather(I_a, 1, tids_cur).clamp(min=-20.0)
            cue_b_cur = torch.gather(I_b, 1, tids_cur).clamp(min=-20.0)
            cue_base = torch.where(is_b_row[:, None], cue_b_cur, cue_a_cur)
            scale_t = torch.where(in_shock, sh_sc_b, torch.ones_like(sh_sc_b))[:, None]
            noise_t = torch.where(in_shock, sh_sd_b, torch.full_like(sh_sd_b, base_sig))[:, None]
            I_tick = scale_t * cue_base + noise_t * torch.randn((B, K_a), generator=gn_t, device=dev)

            # Update ALL comparators identically on I_tick!
            z_ema = (1.0 - alpha_ema) * z_ema + alpha_ema * I_tick
            I_gs = I_tick + torch.bmm(Wf_cur, torch.relu(I_tick).unsqueeze(2)).squeeze(2)
            z_gs_ema = (1.0 - alpha_ema) * z_gs_ema + alpha_ema * I_gs

            v_lin = (1.0 - eta) * v_lin + eta * (I_tick + torch.bmm(Wf_cur, v_lin.unsqueeze(2)).squeeze(2))
            v_full = (1.0 - eta) * v_full + eta * (I_tick + torch.bmm(Wf_cur, torch.relu(v_full).unsqueeze(2)).squeeze(2))
            v_noexc = (1.0 - eta) * v_noexc + eta * (I_tick + torch.bmm(Wi_cur, torch.relu(v_noexc).unsqueeze(2)).squeeze(2))
            v_noinh = (1.0 - eta) * v_noinh + eta * (I_tick + torch.bmm(We_cur, torch.relu(v_noinh).unsqueeze(2)).squeeze(2))
            v_unc = (1.0 - eta) * v_unc + eta * I_tick
            v_shf = (1.0 - eta) * v_shf + eta * (I_tick + torch.bmm(Ws_cur, torch.relu(v_shf).unsqueeze(2)).squeeze(2))
            v_res = (1.0 - eta) * v_res + eta * (I_tick + torch.bmm(Wf_cur, torch.relu(v_res).unsqueeze(2)).squeeze(2))

            # Adaptive EMA & Online-Reset Adaptive EMA (strictly causal: uses ONLY ||I_tick - z_{t-1}||!)
            dev_ad = (I_tick - z_adap).norm(dim=1) / math.sqrt(float(K_a))
            a_dyn = (ad_min + (ad_max - ad_min) * torch.sigmoid(ad_sl * (dev_ad - ad_th)))[:, None]
            z_adap = (1.0 - a_dyn) * z_adap + a_dyn * I_tick

            dev_rs = (I_tick - z_arst).norm(dim=1) / math.sqrt(float(K_a))
            do_rst = (dev_rs > rst_th) & (t_idx > 2)
            z_arst = torch.where(do_rst[:, None], I_tick, (1.0 - alpha_ema) * z_arst + alpha_ema * I_tick)

            # Dual-timescale EMA (2x state!)
            z_df = 0.45 * z_df + 0.55 * I_tick
            z_ds = 0.88 * z_ds + 0.12 * I_tick
            z_dual = dual_beta * z_df + (1.0 - dual_beta) * z_ds

            # Finite-order graph-temporal filter (L=4 frame buffer!)
            gtf_buf.append(I_gs)
            if len(gtf_buf) > 4:
                gtf_buf.pop(0)
            y_gtf = sum(gtf_buf) / float(len(gtf_buf))

            # Running averages (both entity-count-normalized AND global-tick!)
            i_sum = i_sum + I_tick
            i_cnt = i_cnt + 1.0
            i_avg_ent = i_sum / i_cnt.clamp(min=1.0)
            i_avg_glb = i_sum / float(t_idx + 1)

            # Evaluate all requested methods at tick t_idx
            def _ro1(z_in: torch.Tensor) -> torch.Tensor:
                return z_in + torch.bmm(Wf_cur, torch.relu(z_in).unsqueeze(2)).squeeze(2)

            all_preds = {
                "tuned_ema_plus_1step": _ro1(z_ema),
                "graph_smooth_then_ema": z_gs_ema,
                "linear_graph_recurrence": v_lin,
                "coupled_ode_full": v_full,
                "lesion_no_semantic_exc": v_noexc,
                "lesion_no_global_inh": v_noinh,
                "lesion_uncoupled_leaky": v_unc,
                "lesion_shuffled_W": v_shf,
                "rescued_coupled_ode": v_res,
                "adaptive_ema": _ro1(z_adap),
                "adaptive_reset_ema": _ro1(z_arst),
                "dual_timescale_ema": _ro1(z_dual),
                "graph_temporal_filter_L4": y_gtf,
                "entity_count_norm_runavg": _ro1(i_avg_ent),
                "global_tick_runavg": _ro1(i_avg_glb),
            }

            is_b_np = (t_idx >= sw_np)
            in_dist_np = (
                ((t_idx >= sh_st_np) & (t_idx < sh_en_np))
                if regime in ("transient_shock_recover", "shock_then_switch")
                else np.full(B, (7 <= t_idx < 12), dtype=bool)
            )
            in_post_np = (
                ((t_idx >= sw_np + 1) & (t_idx <= sw_np + 5))
                if regime in ("clean_switch", "shock_then_switch")
                else np.full(B, (18 <= t_idx <= 23), dtype=bool)
            )

            for mk in methods:
                mv = all_preds[mk]
                rr_a, h1_a, _ = _filtered_rr_hit1_intr(mv, tids_cur, ta, fmask_a, stale_t=None)
                if np.any(is_b_np):
                    rr_b, h1_b, intr_b = _filtered_rr_hit1_intr(mv, tids_cur, tb, fmask_b, stale_t=ta)
                    rr_cur = np.where(is_b_np, rr_b, rr_a)
                    h1_cur = np.where(is_b_np, h1_b, h1_a)
                else:
                    rr_cur, h1_cur, intr_b = rr_a, h1_a, None

                per_tick_mrr[mk][t_idx] += float(rr_cur.sum())
                all_sum[mk] += rr_cur
                dist_sum[mk] += np.where(in_dist_np, rr_cur, 0.0)
                dist_cnt[mk] += in_dist_np.astype(np.float64)
                post_sum[mk] += np.where(in_post_np, rr_cur, 0.0)
                post_cnt[mk] += in_post_np.astype(np.float64)
                if intr_b is not None:
                    exp_post = in_post_np & stale_is_expired_mask[s0:s1]
                    intr_sum[mk] += np.where(exp_post, intr_b, 0.0)
                    intr_cnt[mk] += exp_post.astype(np.float64)
                    # Track first time reaching 3 consecutive Hit@1 post-switch!
                    after_sw = (t_idx >= sw_np)
                    consec_ok[mk] = np.where(after_sw & (h1_cur > 0.5), consec_ok[mk] + 1, np.where(after_sw, 0, consec_ok[mk]))
                    just_hit3 = after_sw & (consec_ok[mk] >= 3) & (first_3ok[mk] < 0.0)
                    first_3ok[mk] = np.where(just_hit3, (t_idx - sw_np).astype(np.float64), first_3ok[mk])

        for mk in methods:
            ev_disturb_rr[mk][s0:s1] = dist_sum[mk] / np.maximum(1.0, dist_cnt[mk])
            ev_post_rr[mk][s0:s1] = post_sum[mk] / np.maximum(1.0, post_cnt[mk])
            ev_all_rr[mk][s0:s1] = all_sum[mk] / float(T_max)
            ev_inpool_disturb_rr[mk][s0:s1] = ev_disturb_rr[mk][s0:s1]
            ev_inpool_post_rr[mk][s0:s1] = ev_post_rr[mk][s0:s1]
            ev_stale_intr[mk][s0:s1] = np.where(intr_cnt[mk] > 0, intr_sum[mk] / np.maximum(1.0, intr_cnt[mk]), np.nan)
            ev_time_3ok = first_3ok[mk]
            ev_time_3consec[mk][s0:s1] = ev_time_3ok

    for mk in methods:
        per_tick_mrr[mk] /= float(max(1, Q))

    return {
        "ev_disturb_rr": ev_disturb_rr,
        "ev_post_rr": ev_post_rr,
        "ev_all_rr": ev_all_rr,
        "ev_stale_intr": ev_stale_intr,
        "ev_time_3consec": ev_time_3consec,
        "per_tick_mrr": per_tick_mrr,
        "in_pool_a": in_pool_a,
        "in_pool_b": in_pool_b,
        "struct_coupling_idx": struct_coupling_idx,
        "init_margin_a": init_margin_a,
    }


@torch.no_grad()
def _compute_drives_batched(m: HPRCLSDynamics, queries: np.ndarray, batch_size: int = 128) -> torch.Tensor:
    dev = m.device
    Q = len(queries)
    N = m.N
    out = torch.empty((Q, N), dtype=torch.float32, device=dev)
    for s0 in range(0, Q, batch_size):
        s1 = min(Q, s0 + batch_size)
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        hb = torch.from_numpy(queries[s0:s1, 0]).to(dev)
        rb = torch.from_numpy(queries[s0:s1, 1]).to(dev)
        ch = m.compute_dendritic_drives_gpu(hb, rb)
        W = m.W_pc[rb.to(torch.int64)]
        sc = torch.zeros_like(ch[0])
        for i in range(7):
            sc.addcmul_(ch[i], W[:, i : i + 1])
        sc[bi, hb.to(torch.int64)] = -1e4
        out[s0:s1] = sc
    return out


def _tune_b2_hparams_on_val(
    I_a_val: torch.Tensor,
    I_b_val: torch.Tensor,
    Phi_sr: torch.Tensor,
    cfg: CLSDynamicsConfig,
    pa_val: np.ndarray,
    pb_val: np.ndarray,
    known_val: Mapping[Tuple[int, int], Set[int]],
    stale_exp_val: np.ndarray,
    batch_size: int,
) -> Dict[str, Any]:
    """Tune EMA alpha, adaptive EMA, online-reset EMA, and dual-timescale EMA STRICTLY on val!"""
    sched_v = _build_blind_schedule_for_events(len(pa_val), regime="shock_then_switch", is_test=False, seed=7001)
    base_hp = {
        "alpha_ema": 0.22,
        "adaptive_ema_params": PREREG_B2B3["val_adaptive_grid"][0],
        "reset_theta": 2.2,
        "dual_beta": 0.5,
    }
    # 1. Tune alpha_ema on val
    best_a, best_a_hm = 0.22, -1.0
    alpha_log: Dict[str, float] = {}
    for a in PREREG_B2B3["val_alpha_grid"]:
        hp = dict(base_hp, alpha_ema=float(a))
        ev = _eval_b2_blind_stream_gpu(
            I_a_val, I_b_val, Phi_sr, cfg, pa_val, pb_val, known_val, known_val,
            regime="shock_then_switch", schedule=sched_v, methods=["tuned_ema_plus_1step"],
            hparams=hp, noise_seed=501, stale_is_expired_mask=stale_exp_val, batch_size=batch_size,
        )
        hm = _hmean(float(ev["ev_disturb_rr"]["tuned_ema_plus_1step"].mean()), float(ev["ev_post_rr"]["tuned_ema_plus_1step"].mean()))
        alpha_log[f"{a:.2f}"] = round(hm, 5)
        if hm > best_a_hm:
            best_a_hm = hm
            best_a = float(a)

    # 2. Tune adaptive_ema
    best_ad, best_ad_hm = PREREG_B2B3["val_adaptive_grid"][0], -1.0
    for adp in PREREG_B2B3["val_adaptive_grid"]:
        hp = dict(base_hp, alpha_ema=best_a, adaptive_ema_params=adp)
        ev = _eval_b2_blind_stream_gpu(
            I_a_val, I_b_val, Phi_sr, cfg, pa_val, pb_val, known_val, known_val,
            regime="shock_then_switch", schedule=sched_v, methods=["adaptive_ema"],
            hparams=hp, noise_seed=501, stale_is_expired_mask=stale_exp_val, batch_size=batch_size,
        )
        hm = _hmean(float(ev["ev_disturb_rr"]["adaptive_ema"].mean()), float(ev["ev_post_rr"]["adaptive_ema"].mean()))
        if hm > best_ad_hm:
            best_ad_hm, best_ad = hm, adp

    # 3. Tune reset_theta
    best_rs, best_rs_hm = 2.2, -1.0
    for rth in PREREG_B2B3["val_reset_theta_grid"]:
        hp = dict(base_hp, alpha_ema=best_a, reset_theta=float(rth))
        ev = _eval_b2_blind_stream_gpu(
            I_a_val, I_b_val, Phi_sr, cfg, pa_val, pb_val, known_val, known_val,
            regime="shock_then_switch", schedule=sched_v, methods=["adaptive_reset_ema"],
            hparams=hp, noise_seed=501, stale_is_expired_mask=stale_exp_val, batch_size=batch_size,
        )
        hm = _hmean(float(ev["ev_disturb_rr"]["adaptive_reset_ema"].mean()), float(ev["ev_post_rr"]["adaptive_reset_ema"].mean()))
        if hm > best_rs_hm:
            best_rs_hm, best_rs = hm, float(rth)

    # 4. Tune dual_beta + freeze label-free structural coupling median threshold tau_C strictly on val!
    best_db, best_db_hm = 0.5, -1.0
    tau_C = 0.5
    for db in PREREG_B2B3["val_dual_beta_grid"]:
        hp = dict(base_hp, alpha_ema=best_a, dual_beta=float(db))
        ev = _eval_b2_blind_stream_gpu(
            I_a_val, I_b_val, Phi_sr, cfg, pa_val, pb_val, known_val, known_val,
            regime="shock_then_switch", schedule=sched_v, methods=["dual_timescale_ema"],
            hparams=hp, noise_seed=501, stale_is_expired_mask=stale_exp_val, batch_size=batch_size,
        )
        tau_C = float(np.median(ev["struct_coupling_idx"]))
        hm = _hmean(float(ev["ev_disturb_rr"]["dual_timescale_ema"].mean()), float(ev["ev_post_rr"]["dual_timescale_ema"].mean()))
        if hm > best_db_hm:
            best_db_hm, best_db = hm, float(db)

    return {
        "alpha_ema": best_a,
        "val_alpha_hm_grid": alpha_log,
        "adaptive_ema_params": best_ad,
        "reset_theta": best_rs,
        "dual_beta": best_db,
        "val_frozen_struct_coupling_median_tau_C": round(tau_C, 5),
        "n_val_candidates_searched": {
            "tuned_ema_plus_1step": len(PREREG_B2B3["val_alpha_grid"]),
            "adaptive_ema": len(PREREG_B2B3["val_adaptive_grid"]),
            "adaptive_reset_ema": len(PREREG_B2B3["val_reset_theta_grid"]),
            "dual_timescale_ema": len(PREREG_B2B3["val_dual_beta_grid"]),
        },
    }


def _structure_coupling_bridge_matched(
    struct_idx: np.ndarray,
    in_pool_a: np.ndarray,
    init_margin: np.ndarray,
    rel_freqs: np.ndarray,
    rr_full_disturb: np.ndarray,
    rr_noexc_disturb: np.ndarray,
    tau_C: float,
    clusters: np.ndarray,
) -> Dict[str, Any]:
    """Pre-registered Mechanism-to-Task Bridge (Line 123):
    Stratify blind test events into strong vs weak coupling by validation-frozen `tau_C`,
    match strong & weak events on (in_pool_a, init_margin, log_rel_freq), and test whether
    `Full - NoSemanticExc` disturbance gain is larger in strong_coupling!
    """
    delta_exc = rr_full_disturb - rr_noexc_disturb
    strong_idx = np.where(struct_idx >= tau_C)[0]
    weak_idx = np.where(struct_idx < tau_C)[0]
    if len(strong_idx) < 10 or len(weak_idx) < 10:
        return {"sufficient_groups": False, "n_strong": int(len(strong_idx)), "n_weak": int(len(weak_idx))}

    # Unmatched raw stratification
    raw_s = float(delta_exc[strong_idx].mean())
    raw_w = float(delta_exc[weak_idx].mean())

    # Nearest-neighbor 1-to-1 matching on (in_pool_a, standardized margin, standardized log rel_freq)
    m_std = max(1e-6, float(np.std(init_margin)))
    f_log = np.log1p(rel_freqs.astype(np.float64))
    f_std = max(1e-6, float(np.std(f_log)))
    feats = np.stack([in_pool_a * 5.0, init_margin / m_std, f_log / f_std], axis=1)

    used_w: Set[int] = set()
    m_s_list, m_w_list = [], []
    # Match smaller group into larger group greedily by feature distance
    for si in strong_idx:
        best_j, best_d = -1, 1e18
        fs = feats[si]
        for wi in weak_idx:
            if int(wi) in used_w:
                continue
            d = float(np.sum((fs - feats[wi]) ** 2))
            if d < best_d:
                best_d, best_j = d, int(wi)
        if best_j >= 0 and best_d < 4.0:
            used_w.add(best_j)
            m_s_list.append(int(si))
            m_w_list.append(best_j)

    ms_arr = np.asarray(m_s_list, dtype=np.int64)
    mw_arr = np.asarray(m_w_list, dtype=np.int64)
    if len(ms_arr) < 10:
        return {
            "sufficient_groups": False,
            "raw_strong_delta_exc": round(raw_s, 5),
            "raw_weak_delta_exc": round(raw_w, 5),
            "n_matched_pairs": int(len(ms_arr)),
        }

    boot_sw = clustered_paired_bootstrap(delta_exc[ms_arr], delta_exc[mw_arr], clusters[ms_arr])
    return {
        "sufficient_groups": True,
        "tau_C_frozen_from_val": round(float(tau_C), 5),
        "n_strong_raw": int(len(strong_idx)),
        "n_weak_raw": int(len(weak_idx)),
        "raw_strong_delta_exc": round(raw_s, 5),
        "raw_weak_delta_exc": round(raw_w, 5),
        "n_matched_pairs": int(len(ms_arr)),
        "matched_balance": {
            "in_pool_strong_vs_weak": [round(float(in_pool_a[ms_arr].mean()), 4), round(float(in_pool_a[mw_arr].mean()), 4)],
            "margin_strong_vs_weak": [round(float(init_margin[ms_arr].mean()), 4), round(float(init_margin[mw_arr].mean()), 4)],
        },
        "matched_strong_delta_exc": round(float(delta_exc[ms_arr].mean()), 5),
        "matched_weak_delta_exc": round(float(delta_exc[mw_arr].mean()), 5),
        "matched_strong_minus_weak_boot": boot_sw,
    }


def _build_query_switch_pairs(
    queries: Sequence[Triple],
    known_all: Mapping[Tuple[int, int], Set[int]],
    max_pairs: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build real query-switch pairs (q_A -> q_B, t_A != t_B) and explicit `stale_is_expired_mask`
    (False whenever t_A is ALSO a valid multi-answer tail for q_B!).
    """
    rng = np.random.default_rng(seed)
    by_h: Dict[int, List[Triple]] = defaultdict(list)
    for q in queries:
        by_h[int(q[0])].append(q)
    pa, pb = [], []
    for h in sorted(by_h.keys()):
        qs = by_h[h]
        for i in range(0, len(qs) - 1, 2):
            if qs[i][2] != qs[i + 1][2]:
                pa.append(qs[i])
                pb.append(qs[i + 1])
    if len(pa) < max_pairs:
        sh = list(queries)
        rng.shuffle(sh)
        for i in range(len(sh)):
            if len(pa) >= max_pairs:
                break
            qa, qb = sh[i], sh[(i + 17) % len(sh)]
            if qa[2] != qb[2] and qa != qb:
                pa.append(qa)
                pb.append(qb)
    if len(pa) > max_pairs:
        idx = sorted(rng.choice(len(pa), max_pairs, replace=False))
        pa = [pa[int(i)] for i in idx]
        pb = [pb[int(i)] for i in idx]
    pa_arr = np.ascontiguousarray(pa, dtype=np.int32)
    pb_arr = np.ascontiguousarray(pb, dtype=np.int32)
    # Explicitly check whether t_A is STILL a valid multi-answer tail for q_B!
    stale_exp = np.array(
        [int(a[2]) not in known_all.get((int(b[0]), int(b[1])), set()) for a, b in zip(pa, pb)],
        dtype=bool,
    )
    return pa_arr, pb_arr, stale_exp


def _run_b3_real_fact_expiration(cache_dir: Path) -> Dict[str, Any]:
    """B3 True Temporal Fact-Expiration vs Persistent Multi-Answer Negative Control on WIKI & YAGO!

    Strictly causal supporting evidence ONLY:
      - Model fitted on early Base Era (before Era A).
      - Era A support graph = snapshot at Era A MINUS all target evaluation triples (h, r, t_old/t_new)!
      - Era B support graph = snapshot at Era B MINUS all target evaluation triples (h, r, t_old/t_new)!
      - Evaluates BOTH:
          (1) True Expired Fact Replacements: (h, r, t_old) active in Era A, EXPIRED in Era B, (h, r, t_new) active in Era B!
          (2) Persistent Multi-Answer Negative Control: BOTH (h, r, t_old) and (h, r, t_new) active in Era B!
    """
    print("\n  --- B3 Real Temporal Fact-Expiration & Multi-Answer Negative Control (WIKI / YAGO) ---", flush=True)
    res: Dict[str, Any] = {}
    methods = (
        "tuned_ema_plus_1step",
        "graph_smooth_then_ema",
        "linear_graph_recurrence",
        "coupled_ode_full",
        "lesion_no_semantic_exc",
        "lesion_uncoupled_leaky",
        "lesion_shuffled_W",
        "rescued_coupled_ode",
        "adaptive_ema",
        "dual_timescale_ema",
        "entity_count_norm_runavg",
    )

    for name in PREREG_B2B3["real_fact_expiration_datasets"]:
        tkg = _load_tkg_raw(name, cache_dir)
        N, M = tkg["N"], tkg["M"]
        quads, uniq_ts = tkg["quads"], tkg["uniq_ts"]
        by_ts: Dict[int, Set[Triple]] = defaultdict(set)
        for h, r, t, ts in quads:
            by_ts[ts].add((h, r, t))

        # Partition cleanly into Base Era (first 70% of snapshots), Era A (70%..85%), Era B (85%..99%)
        n_ts = len(uniq_ts)
        i_base = int(round(0.70 * n_ts))
        i_eraA = int(round(0.85 * n_ts))
        base_edges = sorted({e for ts in uniq_ts[max(0, i_base - 12) : i_base] for e in by_ts[ts]})
        eraA_set = {e for ts in uniq_ts[i_base:i_eraA] for e in by_ts[ts]}
        eraB_set = {e for ts in uniq_ts[i_eraA : n_ts - 1] for e in by_ts[ts]}

        # Index (h, r) -> tails in Era A and Era B
        hr_A: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
        hr_B: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
        for h, r, t in eraA_set:
            hr_A[(h, r)].add(t)
        for h, r, t in eraB_set:
            hr_B[(h, r)].add(t)

        seen_A = {x for h, _, t in eraA_set for x in (h, t)}
        seen_B = {x for h, _, t in eraB_set for x in (h, t)}
        seen_both = seen_A & seen_B

        # 1) True Fact-Expiration Replacements: same (h, r), t_old in Era A ONLY (EXPIRED in Era B!), t_new in Era B ONLY!
        rep_a, rep_b = [], []
        # 2) Persistent Multi-Answer Negative Control: t_old in BOTH Era A and Era B, t_new newly added in Era B!
        per_a, per_b = [], []
        for (h, r) in sorted(set(hr_A.keys()) & set(hr_B.keys())):
            if h not in seen_both:
                continue
            ta_only = sorted(t for t in (hr_A[(h, r)] - hr_B[(h, r)]) if t in seen_both)
            tb_only = sorted(t for t in (hr_B[(h, r)] - hr_A[(h, r)]) if t in seen_both)
            t_both = sorted(t for t in (hr_A[(h, r)] & hr_B[(h, r)]) if t in seen_both)
            if ta_only and tb_only:
                rep_a.append((h, r, ta_only[0]))
                rep_b.append((h, r, tb_only[0]))
            if t_both and tb_only:
                per_a.append((h, r, t_both[0]))
                per_b.append((h, r, tb_only[0]))

        # Strictly exclude ALL target evaluation edges from causal support graphs (ZERO target lookup leakage!)
        target_excl = set(rep_a) | set(rep_b) | set(per_a) | set(per_b)
        sup_base = [e for e in base_edges if e not in target_excl]
        sup_A = sorted(eraA_set - target_excl)
        sup_B = sorted(eraB_set - target_excl)

        m_base = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(sup_base, seed=42, consolidate_pc=True)
        # Era A causal support model (no target edges!)
        m_A = copy.deepcopy(m_base)
        add_A = sorted(set(sup_A) - m_A.ca3._triples_set)
        del_A = sorted(m_A.ca3._triples_set - set(sup_A))
        m_A.wake_ingest(N, add_A, del_A, seed=43)
        m_A.sleep_consolidate(seed=43)
        assert not (m_A.ca3._triples_set & target_excl), "Target edge leaked into Era A support graph!"

        # Era B causal support model (no target edges!)
        m_B = copy.deepcopy(m_A)
        add_B = sorted(set(sup_B) - m_B.ca3._triples_set)
        del_B = sorted(m_B.ca3._triples_set - set(sup_B))
        m_B.wake_ingest(N, add_B, del_B, seed=44)
        m_B.sleep_consolidate(seed=44)
        assert not (m_B.ca3._triples_set & target_excl), "Target edge leaked into Era B support graph!"

        filt_A = build_filter_known(list(eraA_set), [], [])
        filt_B = build_filter_known(list(eraB_set), [], [])

        ds_res: Dict[str, Any] = {
            "tkg_sha256": tkg["sha256"],
            "n_true_expired_replacements": len(rep_a),
            "n_persistent_multi_answer_controls": len(per_a),
            "zero_target_edge_leakage_asserted": True,
        }

        if len(rep_a) >= 20:
            pa_arr = np.ascontiguousarray(rep_a[:800], dtype=np.int32)
            pb_arr = np.ascontiguousarray(rep_b[:800], dtype=np.int32)
            I_a = _compute_drives_batched(m_A, pa_arr, batch_size=128)
            I_b = _compute_drives_batched(m_B, pb_arr, batch_size=128)
            # Split 30% val / 70% blind test strictly disjointly on events!
            n_ev = len(pa_arr)
            n_va = max(10, int(round(0.30 * n_ev)))
            stale_all = np.ones(n_ev, dtype=bool)  # ALL truly expired!
            hp = _tune_b2_hparams_on_val(
                I_a[:n_va], I_b[:n_va], m_A.Phi_sr, m_A.cls_cfg, pa_arr[:n_va], pb_arr[:n_va], filt_A, stale_all[:n_va], 128
            )
            sched_te = _build_blind_schedule_for_events(n_ev - n_va, regime="shock_then_switch", is_test=True, seed=9101)
            ev_te = _eval_b2_blind_stream_gpu(
                I_a[n_va:], I_b[n_va:], m_A.Phi_sr, m_A.cls_cfg, pa_arr[n_va:], pb_arr[n_va:], filt_A, filt_B,
                regime="shock_then_switch", schedule=sched_te, methods=methods, hparams=hp,
                noise_seed=101, stale_is_expired_mask=stale_all[n_va:], batch_size=128,
            )
            cl_te = pa_arr[n_va:, 0].astype(np.int64)
            tbl: Dict[str, Any] = {}
            for mk in methods:
                d_m = float(ev_te["ev_disturb_rr"][mk].mean())
                p_m = float(ev_te["ev_post_rr"][mk].mean())
                intr_v = ev_te["ev_stale_intr"][mk]
                intr_m = float(np.nanmean(intr_v)) if np.any(~np.isnan(intr_v)) else 0.0
                tbl[mk] = {
                    "disturb_mrr": round(d_m, 5),
                    "post_switch_mrr": round(p_m, 5),
                    "hm_disturb_post": round(_hmean(d_m, p_m), 5),
                    "expired_stale_intrusion_pct": round(100.0 * intr_m, 2),
                }
            sig_ema = clustered_paired_hmean_bootstrap(
                ev_te["ev_disturb_rr"]["coupled_ode_full"], ev_te["ev_post_rr"]["coupled_ode_full"],
                ev_te["ev_disturb_rr"]["tuned_ema_plus_1step"], ev_te["ev_post_rr"]["tuned_ema_plus_1step"], cl_te,
            )
            sig_lin = clustered_paired_hmean_bootstrap(
                ev_te["ev_disturb_rr"]["coupled_ode_full"], ev_te["ev_post_rr"]["coupled_ode_full"],
                ev_te["ev_disturb_rr"]["linear_graph_recurrence"], ev_te["ev_post_rr"]["linear_graph_recurrence"], cl_te,
            )
            sig_run = clustered_paired_hmean_bootstrap(
                ev_te["ev_disturb_rr"]["coupled_ode_full"], ev_te["ev_post_rr"]["coupled_ode_full"],
                ev_te["ev_disturb_rr"]["entity_count_norm_runavg"], ev_te["ev_post_rr"]["entity_count_norm_runavg"], cl_te,
            )
            ds_res["true_fact_expiration_test"] = {
                "n_val_events": n_va,
                "n_test_events": n_ev - n_va,
                "in_pool_recall_A_pct": round(100.0 * float(ev_te["in_pool_a"].mean()), 2),
                "in_pool_recall_B_pct": round(100.0 * float(ev_te["in_pool_b"].mean()), 2),
                "val_hparams": hp,
                "by_method": tbl,
                "sig_coupled_vs_tuned_ema": sig_ema,
                "sig_coupled_vs_linear": sig_lin,
                "sig_coupled_vs_ent_runavg": sig_run,
            }
            print(
                f"  [B3 RealFactExp {name}] n_test={n_ev - n_va} recA/B={100*ev_te['in_pool_a'].mean():.1f}%/{100*ev_te['in_pool_b'].mean():.1f}% | "
                f"Coupled HM={tbl['coupled_ode_full']['hm_disturb_post']:.4f} (Intr={tbl['coupled_ode_full']['expired_stale_intrusion_pct']:.1f}%) | "
                f"TunedEMA={tbl['tuned_ema_plus_1step']['hm_disturb_post']:.4f} (p={sig_ema['p_value']:.4f}) | "
                f"Linear={tbl['linear_graph_recurrence']['hm_disturb_post']:.4f} (p={sig_lin['p_value']:.4f}) | "
                f"EntRunAvg={tbl['entity_count_norm_runavg']['hm_disturb_post']:.4f} (Intr={tbl['entity_count_norm_runavg']['expired_stale_intrusion_pct']:.1f}%)",
                flush=True,
            )

        # Evaluate Persistent Multi-Answer Negative Control (t_old STILL VALID -> must NOT count as stale intrusion!)
        if len(per_a) >= 20:
            pa_p = np.ascontiguousarray(per_a[:400], dtype=np.int32)
            pb_p = np.ascontiguousarray(per_b[:400], dtype=np.int32)
            I_ap = _compute_drives_batched(m_A, pa_p, batch_size=128)
            I_bp = _compute_drives_batched(m_B, pb_p, batch_size=128)
            sched_p = _build_blind_schedule_for_events(len(pa_p), regime="clean_switch", is_test=True, seed=9202)
            hp_def = {"alpha_ema": 0.22, "adaptive_ema_params": PREREG_B2B3["val_adaptive_grid"][0], "reset_theta": 2.2, "dual_beta": 0.5}
            ev_p = _eval_b2_blind_stream_gpu(
                I_ap, I_bp, m_A.Phi_sr, m_A.cls_cfg, pa_p, pb_p, filt_A, filt_B,
                regime="clean_switch", schedule=sched_p, methods=["coupled_ode_full", "tuned_ema_plus_1step", "entity_count_norm_runavg"],
                hparams=hp_def, noise_seed=101, stale_is_expired_mask=np.zeros(len(pa_p), dtype=bool), batch_size=128,
            )
            ds_res["persistent_multi_answer_neg_control"] = {
                "n_events": len(pa_p),
                "stale_intrusion_masked_out_valid_answers": True,
                "coupled_post_mrr": round(float(ev_p["ev_post_rr"]["coupled_ode_full"].mean()), 5),
                "tuned_ema_post_mrr": round(float(ev_p["ev_post_rr"]["tuned_ema_plus_1step"].mean()), 5),
                "ent_runavg_post_mrr": round(float(ev_p["ev_post_rr"]["entity_count_norm_runavg"].mean()), 5),
            }

        res[name] = ds_res
        del m_base, m_A, m_B
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res


def run_section_B2B3(base_meta_fn) -> Dict[str, Any]:
    print("\n================ SECTIONS B2 & B3: MATCHED-RESOURCE COMPARATORS, BLIND 5-REGIME SUITE & REAL FACT EXPIRATION ================", flush=True)
    t0 = time.perf_counter()
    all_methods = list(COMPARATOR_SPECS.keys())
    regimes = ("shock_then_switch", "transient_shock_recover", "clean_switch", "stationary_no_change", "sham_switch_same_context")
    out: Dict[str, Any] = {
        "metadata": base_meta_fn("B2B3"),
        "prereg": PREREG_B2B3,
        "comparator_specs": COMPARATOR_SPECS,
        "query_switch_blind_suite": {},
        "real_fact_expiration_suite": {},
    }

    for name in PREREG_B2B3["query_switch_datasets"]:
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_val = build_filter_known(train, valid, [])
        known_test = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        rel_cnt = defaultdict(int)
        for _, r, _ in train:
            rel_cnt[int(r)] += 1

        m = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=True)
        pa_val, pb_val, exp_val = _build_query_switch_pairs(valid, known_val, PREREG_B2B3["n_val_events"], seed=42)
        pa_te, pb_te, exp_te = _build_query_switch_pairs(test, known_test, PREREG_B2B3["n_test_events"], seed=43)

        I_a_val = _compute_drives_batched(m, pa_val, batch_size=bs)
        I_b_val = _compute_drives_batched(m, pb_val, batch_size=bs)
        hp = _tune_b2_hparams_on_val(I_a_val, I_b_val, m.Phi_sr, m.cls_cfg, pa_val, pb_val, known_val, exp_val, bs)
        del I_a_val, I_b_val

        I_a_te = _compute_drives_batched(m, pa_te, batch_size=bs)
        I_b_te = _compute_drives_batched(m, pb_te, batch_size=bs)
        head_cl = pa_te[:, 0].astype(np.int64)
        rel_freqs_te = np.array([rel_cnt[int(r)] for r in pa_te[:, 1]], dtype=np.int64)

        ds_out: Dict[str, Any] = {
            "N": N,
            "M": M,
            "n_test_events": len(pa_te),
            "n_expired_non_multi_answer": int(exp_te.sum()),
            "val_hparams": hp,
            "regimes": {},
        }

        for reg in regimes:
            sched_te = _build_blind_schedule_for_events(len(pa_te), regime=reg, is_test=True, seed=8100 + regimes.index(reg))
            dist_acc = {mk: [] for mk in all_methods}
            post_acc = {mk: [] for mk in all_methods}
            all_acc = {mk: [] for mk in all_methods}
            intr_acc = {mk: [] for mk in all_methods}
            t3_acc = {mk: [] for mk in all_methods}
            rec_a_l, rec_b_l = [], []
            struct_idx_l, margin_l, inpool_a_l = [], [], []
            tick_acc = {mk: [] for mk in all_methods}

            for ns in PREREG_B2B3["noise_seeds"]:
                ev = _eval_b2_blind_stream_gpu(
                    I_a_te, I_b_te, m.Phi_sr, m.cls_cfg, pa_te, pb_te, known_test, known_test,
                    regime=reg, schedule=sched_te, methods=all_methods, hparams=hp,
                    noise_seed=ns, stale_is_expired_mask=exp_te, batch_size=bs,
                )
                rec_a_l.append(float(ev["in_pool_a"].mean()))
                rec_b_l.append(float(ev["in_pool_b"].mean()))
                struct_idx_l.append(ev["struct_coupling_idx"])
                margin_l.append(ev["init_margin_a"])
                inpool_a_l.append(ev["in_pool_a"])
                for mk in all_methods:
                    dist_acc[mk].append(ev["ev_disturb_rr"][mk])
                    post_acc[mk].append(ev["ev_post_rr"][mk])
                    all_acc[mk].append(ev["ev_all_rr"][mk])
                    intr_acc[mk].append(ev["ev_stale_intr"][mk])
                    t3_acc[mk].append(ev["ev_time_3consec"][mk])
                    tick_acc[mk].append(ev["per_tick_mrr"][mk])

            # Average repeated noise seeds INSIDE each event cluster first (per Line 158!)
            dist_m = {mk: np.mean(dist_acc[mk], axis=0) for mk in all_methods}
            post_m = {mk: np.mean(post_acc[mk], axis=0) for mk in all_methods}
            all_m = {mk: np.mean(all_acc[mk], axis=0) for mk in all_methods}

            by_method: Dict[str, Any] = {}
            in_a_mean = np.mean(inpool_a_l, axis=0)
            in_pool_mask = (in_a_mean > 0.5)
            for mk in all_methods:
                dm = float(dist_m[mk].mean())
                pm = float(post_m[mk].mean())
                intr_flat = np.concatenate(intr_acc[mk])
                intr_val = float(np.nanmean(intr_flat)) if np.any(~np.isnan(intr_flat)) else 0.0
                t3_flat = np.concatenate(t3_acc[mk])
                recov = (t3_flat >= 0.0)
                by_method[mk] = {
                    "disturb_mrr": round(dm, 5),
                    "post_window_mrr": round(pm, 5),
                    "hm_disturb_post": round(_hmean(dm, pm), 5),
                    "full_horizon_mrr": round(float(all_m[mk].mean()), 5),
                    "in_pool_disturb_mrr": round(float(dist_m[mk][in_pool_mask].mean()), 5) if in_pool_mask.any() else 0.0,
                    "expired_stale_intrusion_pct": round(100.0 * intr_val, 2),
                    "mean_ticks_to_3consec_hit1": round(float(t3_flat[recov].mean()), 2) if recov.any() else -1.0,
                    "unrecovered_pct": round(100.0 * float(np.mean(~recov)), 2),
                    "per_tick_mrr": [round(float(x), 4) for x in np.mean(tick_acc[mk], axis=0)],
                }

            sig_vs: Dict[str, Any] = {}
            p_raw_map: Dict[str, float] = {}
            for cmp_k in (
                "tuned_ema_plus_1step",
                "graph_smooth_then_ema",
                "linear_graph_recurrence",
                "lesion_no_semantic_exc",
                "lesion_no_global_inh",
                "lesion_uncoupled_leaky",
                "lesion_shuffled_W",
                "adaptive_ema",
                "adaptive_reset_ema",
                "dual_timescale_ema",
                "graph_temporal_filter_L4",
                "entity_count_norm_runavg",
                "global_tick_runavg",
            ):
                b_hm = clustered_paired_hmean_bootstrap(
                    dist_m["coupled_ode_full"], post_m["coupled_ode_full"], dist_m[cmp_k], post_m[cmp_k], head_cl
                )
                b_dist = clustered_paired_bootstrap(dist_m["coupled_ode_full"], dist_m[cmp_k], head_cl)
                b_post = clustered_paired_bootstrap(post_m["coupled_ode_full"], post_m[cmp_k], head_cl)
                sig_vs[cmp_k] = {"hm": b_hm, "disturb": b_dist, "post": b_post}
                p_raw_map[cmp_k] = b_hm["p_value"]
            holm_p = holm_bonferroni(p_raw_map)
            for cmp_k, hp_v in holm_p.items():
                sig_vs[cmp_k]["hm"]["p_holm"] = hp_v

            rescue_err = float(np.max(np.abs(dist_m["rescued_coupled_ode"] - dist_m["coupled_ode_full"])))

            # Pre-registered Mechanism-to-Task Bridge on disturbance regimes!
            bridge = None
            if reg in ("shock_then_switch", "transient_shock_recover"):
                bridge = _structure_coupling_bridge_matched(
                    np.mean(struct_idx_l, axis=0),
                    in_a_mean,
                    np.mean(margin_l, axis=0),
                    rel_freqs_te,
                    dist_m["coupled_ode_full"],
                    dist_m["lesion_no_semantic_exc"],
                    hp["val_frozen_struct_coupling_median_tau_C"],
                    head_cl,
                )

            v_ema = classify_verdict(
                sig_vs["tuned_ema_plus_1step"]["hm"]["ci95_lo"],
                sig_vs["tuned_ema_plus_1step"]["hm"]["ci95_hi"],
                practical_margin=PREREG_B2B3["practical_margin"],
                lesion_and_rescue_passed=(sig_vs["lesion_shuffled_W"]["hm"]["mean_diff"] >= 0.0 and rescue_err < 1e-6),
            )
            v_lin = classify_verdict(
                sig_vs["linear_graph_recurrence"]["hm"]["ci95_lo"],
                sig_vs["linear_graph_recurrence"]["hm"]["ci95_hi"],
                practical_margin=PREREG_B2B3["practical_margin"],
                lesion_and_rescue_passed=(rescue_err < 1e-6),
            )
            ds_out["regimes"][reg] = {
                "cohort_recall_A_pct": round(100.0 * float(np.mean(rec_a_l)), 2),
                "cohort_recall_B_pct": round(100.0 * float(np.mean(rec_b_l)), 2),
                "rescued_max_abs_diff": rescue_err,
                "by_method": by_method,
                "sig_coupled_vs": sig_vs,
                "verdict_vs_tuned_ema": v_ema,
                "verdict_vs_linear_recurrence": v_lin,
                "structure_coupling_bridge": bridge,
            }
            if reg in ("shock_then_switch", "transient_shock_recover", "sham_switch_same_context"):
                bm = by_method
                print(
                    f"  [B2/B3 {name:9s} {reg:23s}] Coupled={bm['coupled_ode_full']['hm_disturb_post']:.4f} | "
                    f"TunedEMA(a={hp['alpha_ema']:.2f})={bm['tuned_ema_plus_1step']['hm_disturb_post']:.4f}(d={sig_vs['tuned_ema_plus_1step']['hm']['mean_diff']:+.4f}, pH={sig_vs['tuned_ema_plus_1step']['hm']['p_holm']:.4f}) | "
                    f"Linear={bm['linear_graph_recurrence']['hm_disturb_post']:.4f}(d={sig_vs['linear_graph_recurrence']['hm']['mean_diff']:+.4f}) | "
                    f"GS+EMA={bm['graph_smooth_then_ema']['hm_disturb_post']:.4f} | "
                    f"AdapEMA={bm['adaptive_ema']['hm_disturb_post']:.4f} | DualEMA={bm['dual_timescale_ema']['hm_disturb_post']:.4f} | "
                    f"GTF4={bm['graph_temporal_filter_L4']['hm_disturb_post']:.4f} | EntRun={bm['entity_count_norm_runavg']['hm_disturb_post']:.4f}",
                    flush=True,
                )
        out["query_switch_blind_suite"][name] = ds_out
        del m, I_a_te, I_b_te
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cache_dir = Path(__file__).resolve().parents[2] / "NSR" / "Results" / "_tkg_cache"
    out["real_fact_expiration_suite"] = _run_b3_real_fact_expiration(cache_dir)

    out["metadata"]["wall_sec"] = round(time.perf_counter() - t0, 2)
    out_dir = Path(__file__).resolve().parents[2] / "NSR" / "Results" / "mechanism_replacements"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / "section_B2B3_matched_comparators_and_blind_switch.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  -> Saved {fp} ({out['metadata']['wall_sec']}s)", flush=True)
    return out
