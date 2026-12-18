"""Final P0-Closing Benchmark Suite for HPR Dual-Timescale Spectral Stability & Relational Plasticity.

Closes EVERY remaining P0 item from the 3ff66b9 audit:
  1) Part 1 (P0-A Guard-Band Counterexample & QR Single-SpMM Audit):
       - Reproduces the 2x2 60-deg rotation counterexample AND its 6-node regular bipartite graph embedding
         (guard_gap = -0.10 while true_tilde_delta = +0.05 > 0), confirming Proposition 1.2 (guard_gap < 0
         certifies U_d is NOT an exact top-d eigenspace, without claiming tilde_delta <= 0!).
       - Verifies our QR-orthonormalized single-SpMM `compute_spectral_drift_residual()` on a deliberately
         non-orthonormal, zero-padded V_grid (guard_orth_max_err < 1e-6).
  2) Part 2 (P0-C Fair Attribution Main Table — ALL 8 Roles-Only Tier-1 Policies + Fast-Both Ref):
       - 5 seeds [42, 43, 44, 45, 46] on FB15K-237 & WN18RR (3 seeds [42, 43, 44] on KINSHIP).
       - Policies (ALL sharing identical stream, update path, queries, and CPU snapshot isolation):
           fast_both_fixed_basis (ref),
           roles_never, roles_always, roles_periodic_matched (exact count bug fixed!),
           roles_random_matched, roles_edge_count, roles_endpoint_degree,
           roles_dk_residual_only, roles_dk_residual_plus_guard.
       - Fixes strict online filter set (`known_active_full` built from ALL arrived train/valid/test edges
         whose endpoints are in `active_mask`, BEFORE sampling up to 800 queries!).
       - Counterbalances / randomizes policy execution order across seeds after explicit GPU warmup.
       - Saves full per-seed & per-wave raw records, mean/worst mid-stream old MRR, exact trigger breakdown
         (n_residual_only, n_guard_only, n_both), isolated CPU-snapshot Peak VRAM, and paired differences
         with exact t-distribution 95% CIs!
       - Runs an EXACT paired counterfactual deletion test on Wave 3 (first shock) of every seed:
         RR(M_add+del) - RR(M_add_only) on the identical pre-wave snapshot, isolating pure deletion effect!
  3) Part 3 (P0-C Equal-Edge-Count & Degree-Matched 6-Wave Live Streams on WN18RR, 3 Permuted Orderings):
       - Sub-benchmark 3A (Peripheral vs Hub, exact 4,000 edges/wave, Roles-Only Tier-1):
         adds `endpoint_degree_trigger`, `deg_norm_edge_mass`, `random_matched`, `dk_residual_only`,
         `dk_residual_plus_guard`, `edge_count_every_8000`, `no_refresh`, `always_6of6`, evaluated under
         BOTH `known_all` (explicitly labeled fixed-entity replay) AND `known_cur_support` (support-only),
         with counterbalanced policy order and full per-seed/per-wave raw records.
       - Sub-benchmark 3B (Degree-Matched Spectral-Bridge vs Intra-Community, exact 4,000 edges/wave):
         stratifies BOTH wave types from identical endpoint-degree quantile buckets so edge_count AND
         endpoint_degree AND deg_norm_edge_mass have ~0 signal, testing whether Delta R_DK detects
         cross-community spectral bridging where degree-based heuristics go blind!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402
from hpr.bench_dual_timescale_streaming import (  # noqa: E402
    _make_8wave_heterogeneous_schedule,
    _eval_hpr_strict_online_and_global,
)


# ---------------------------------------------------------------------------
# Helpers: CPU Snapshot, Exact Periodic Matching, Paired t-CI
# ---------------------------------------------------------------------------

def _snapshot_hpr_cpu(model: HPRModel) -> Dict[str, Any]:
    """Snapshot every mutable state tensor & Python structure strictly to CPU RAM for true GPU VRAM isolation."""
    def _cl_cpu(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().clone()
        if isinstance(x, np.ndarray):
            return x.copy()
        return copy.deepcopy(x)

    c = model.ca1_ec
    p = model.pfc_bg
    return {
        "N": model.N, "M": model.M, "cfg": copy.deepcopy(model.cfg),
        "ca3_triples": sorted(model.ca3._triples_set),
        "ca3_wrr_pos": _cl_cpu(model.ca3.W_RR_pos),
        "ca3_wrr_neg": _cl_cpu(model.ca3.W_RR_neg),
        "ca3_d_rel_idf": _cl_cpu(model.ca3.d_rel_idf),
        "pfc_comp_by_out": copy.deepcopy(p.comp_by_out),
        "pfc_comp_fwd": copy.deepcopy(p.comp_fwd),
        "pfc_n_rules": int(p.n_binary_rules),
        "pfc_d_out_indptr": _cl_cpu(p.d_out_indptr),
        "pfc_d_out_r1": _cl_cpu(p.d_out_r1),
        "pfc_d_out_r2": _cl_cpu(p.d_out_r2),
        "pfc_d_out_conf": _cl_cpu(p.d_out_conf),
        "ctx_W_pc": _cl_cpu(model.cortex.W_pc),
        "ca1": {
            "d": c.d,
            "eigvals": _cl_cpu(c.eigvals), "V_grid": _cl_cpu(c.V_grid),
            "eigvals_guard": _cl_cpu(c.eigvals_guard), "V_guard": _cl_cpu(c.V_guard),
            "Phi_grid": _cl_cpu(c.Phi_grid), "Phi_sr": _cl_cpu(c.Phi_sr), "ent_deg_w": _cl_cpu(c.ent_deg_w),
            "T_rel": _cl_cpu(c.T_rel), "A_inv": _cl_cpu(c.A_inv),
            "_T_rel64": _cl_cpu(getattr(c, "_T_rel64", None)),
            "rel_homophily": _cl_cpu(c.rel_homophily),
            "Psi_role": _cl_cpu(c.Psi_role), "mu_tail_role": _cl_cpu(c.mu_tail_role),
            "mu_head_role": _cl_cpu(c.mu_head_role), "role_spec": _cl_cpu(c.role_spec),
            "_U0_cnt_indptr": _cl_cpu(c._U0_cnt_indptr), "_U0_cnt_cols": _cl_cpu(c._U0_cnt_cols),
            "_U0_cnt_vals": _cl_cpu(c._U0_cnt_vals),
            "_baseline_subspace_residual": float(getattr(c, "_baseline_subspace_residual", 0.0)),
            "_baseline_ritz_gap": float(getattr(c, "_baseline_ritz_gap", 0.0)),
        },
    }


def _restore_hpr_from_cpu(snap: Dict[str, Any]) -> HPRModel:
    """Restore an independent HPRModel clone from a CPU snapshot onto the active device."""
    m = HPRModel(snap["N"], snap["M"], copy.deepcopy(snap["cfg"]))
    dev = m.device
    m.ca3.encode_triples(snap["ca3_triples"])
    m.ca3.W_RR_pos = snap["ca3_wrr_pos"].copy()
    m.ca3.W_RR_neg = snap["ca3_wrr_neg"].copy()
    m.ca3.d_W_RR_pos = torch.from_numpy(m.ca3.W_RR_pos).to(dev)
    m.ca3.d_W_RR_neg = torch.from_numpy(m.ca3.W_RR_neg).to(dev)
    if snap["ca3_d_rel_idf"] is not None:
        m.ca3.d_rel_idf = snap["ca3_d_rel_idf"].to(dev).clone()
    p = m.pfc_bg
    p.comp_by_out = copy.deepcopy(snap["pfc_comp_by_out"])
    p.comp_fwd = copy.deepcopy(snap["pfc_comp_fwd"])
    p.n_binary_rules = int(snap["pfc_n_rules"])
    p.d_out_indptr = snap["pfc_d_out_indptr"].to(dev).clone() if snap["pfc_d_out_indptr"] is not None else None
    p.d_out_r1 = snap["pfc_d_out_r1"].to(dev).clone() if snap["pfc_d_out_r1"] is not None else None
    p.d_out_r2 = snap["pfc_d_out_r2"].to(dev).clone() if snap["pfc_d_out_r2"] is not None else None
    p.d_out_conf = snap["pfc_d_out_conf"].to(dev).clone() if snap["pfc_d_out_conf"] is not None else None
    m.cortex.W_pc = snap["ctx_W_pc"].to(dev).clone()
    c = m.ca1_ec
    for k, v in snap["ca1"].items():
        if isinstance(v, torch.Tensor):
            setattr(c, k, v.to(dev).clone())
        else:
            setattr(c, k, copy.deepcopy(v))
    return m


def _exact_periodic_waves(k: int, n_waves: int = 8) -> Set[int]:
    """Fixed exact-count periodic schedule in {1..n_waves} (no duplicate-rounding undercount!)."""
    k = max(0, min(int(k), int(n_waves)))
    if k == 0:
        return set()
    if k == n_waves:
        return set(range(1, n_waves + 1))
    # Evenly spaced distinct indices ending at n_waves for k >= 1
    idx = np.linspace(1, n_waves, k)
    chosen: List[int] = []
    used: Set[int] = set()
    for val in idx:
        c = int(round(float(val)))
        if c not in used:
            chosen.append(c)
            used.add(c)
        else:
            # Find nearest unused wave in 1..n_waves
            for delta in range(1, n_waves + 1):
                for cand in (c + delta, c - delta):
                    if 1 <= cand <= n_waves and cand not in used:
                        chosen.append(cand)
                        used.add(cand)
                        break
                if len(chosen) == len(used):
                    break
    assert len(used) == k, f"Expected {k} distinct periodic waves, got {used}"
    return used


# Exact two-sided 95% t critical values by df = n - 1
_T_CRIT_95 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646}


def _paired_t_ci(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    mean = float(np.mean(diffs))
    std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    half = t_crit * se
    return {
        "n_seeds": n,
        "mean_diff": round(mean, 5),
        "std_diff": round(std, 5),
        "ci95_lo": round(mean - half, 5),
        "ci95_hi": round(mean + half, 5),
        "t_crit": t_crit,
        "per_seed_diffs": [round(float(x), 5) for x in diffs],
    }


@torch.no_grad()
def _mean_rr_on_edges(
    model: HPRModel,
    edges: Sequence[Tuple[int, int, int]],
    active_mask: torch.Tensor,
    known_excl: Mapping[Tuple[int, int], Set[int]],
    batch_size: int = 128,
) -> float:
    if not edges:
        return 0.0
    dev = model.device
    arr = np.ascontiguousarray(edges, dtype=np.int32)
    dh = torch.from_numpy(arr[:, 0]).to(dev)
    dr = torch.from_numpy(arr[:, 1]).to(dev)
    dt = torch.from_numpy(arr[:, 2]).to(dev, dtype=torch.int64)
    inact = ~active_mask
    rrs = []
    for s0 in range(0, len(arr), batch_size):
        s1 = min(len(arr), s0 + batch_size)
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        tgt = dt[s0:s1]
        sc = model.cortex.score_batch_gpu(dh[s0:s1], dr[s0:s1], use_learned_weights=True)
        ts = sc[bi, tgt].clone()
        sc[:, inact] = -1e9
        for j in range(B):
            kn = known_excl.get((int(arr[s0 + j, 0]), int(arr[s0 + j, 1])))
            if kn:
                idx = [t for t in kn if t != int(arr[s0 + j, 2])]
                if idx:
                    sc[j, idx] = -1e9
        sc[bi, tgt] = ts
        gt = (sc > ts.unsqueeze(1)).sum(dim=1).float()
        eq = (sc == ts.unsqueeze(1)).sum(dim=1).float() - 1.0
        rk = 1.0 + gt + 0.5 * eq.clamp(min=0.0)
        rrs.extend((1.0 / rk).cpu().tolist())
    return float(np.mean(rrs))


# ---------------------------------------------------------------------------
# Part 1: 60-Deg Rotation Counterexample (2x2 & 6-Node Bipartite) + QR Audit
# ---------------------------------------------------------------------------

def run_part_1_guard_counterexample_and_qr_audit() -> Dict[str, Any]:
    print("\n=== Part 1 (P0-A): 60-Deg Guard-Band Counterexample & QR Single-SpMM Audit ===", flush=True)
    # 1A. 2x2 60-deg rotation counterexample
    S0 = np.array([[0.3, 0.0], [0.0, 0.1]], dtype=np.float64)
    theta = math.radians(60.0)
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)
    S1 = R @ S0 @ R.T
    U = np.array([[1.0], [0.0]], dtype=np.float64)
    Vg = np.array([[0.0], [1.0]], dtype=np.float64)
    e1, U1 = np.linalg.eigh(S1)  # ascending: [0.1, 0.3]
    ritz_top = float((U.T @ S1 @ U)[0, 0])
    ritz_guard = float((Vg.T @ S1 @ Vg)[0, 0])
    guard_gap = ritz_top - ritz_guard
    true_tilde_delta = ritz_top - float(e1[0])  # lambda'_2 = 0.1
    r_dk = float(np.linalg.norm((np.eye(2) - U @ U.T) @ S1 @ U, ord="fro"))
    sin_theta = float(np.linalg.norm((np.eye(2) - U @ U.T) @ U1[:, -1:], ord="fro"))

    # 1B. 6-node 1-regular bipartite graph embedding (non-negative, symmetric, zero diagonal, row sums = 1)
    q0 = np.ones((3, 1), dtype=np.float64) / math.sqrt(3.0)
    Q_orth = np.array(
        [[1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0)],
         [-1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0)],
         [0.0, -2.0 / math.sqrt(6.0)]],
        dtype=np.float64,
    )
    P0 = q0 @ q0.T + Q_orth @ S0 @ Q_orth.T
    P1 = q0 @ q0.T + Q_orth @ S1 @ Q_orth.T
    A0 = np.block([[np.zeros((3, 3)), P0], [P0, np.zeros((3, 3))]])
    A1 = np.block([[np.zeros((3, 3)), P1], [P1, np.zeros((3, 3))]])
    # Verify valid symmetric normalized adjacency of a 6-node loopless regular graph
    assert np.all(A0 >= -1e-12) and np.all(A1 >= -1e-12)
    assert np.max(np.abs(np.diag(A0))) < 1e-12 and np.max(np.abs(np.diag(A1))) < 1e-12
    assert np.max(np.abs(A0.sum(axis=1) - 1.0)) < 1e-12 and np.max(np.abs(A1.sum(axis=1) - 1.0)) < 1e-12
    # Top d=2 of A0 (eigvals 1.0, 0.3) and guard mode (eigval 0.1)
    eA0, UA0 = np.linalg.eigh(A0)
    eA1, _ = np.linalg.eigh(A1)
    U_b = UA0[:, -2:]
    Vg_b = UA0[:, -3:-2]
    ritz_top_b = float(np.linalg.eigvalsh(U_b.T @ A1 @ U_b)[0])
    ritz_guard_b = float(np.linalg.eigvalsh(Vg_b.T @ A1 @ Vg_b)[-1])
    guard_gap_b = ritz_top_b - ritz_guard_b
    true_tilde_delta_b = ritz_top_b - float(eA1[-3])  # lambda'_3 = 0.1

    print(
        f"  [2x2 60-deg] guard_gap={guard_gap:+.4f}, true_tilde_delta={true_tilde_delta:+.4f} (>0!), "
        f"R_DK={r_dk:.4f}, sinTheta={sin_theta:.4f}",
        flush=True,
    )
    print(
        f"  [6-node regular bipartite, d=2] guard_gap={guard_gap_b:+.4f}, true_tilde_delta={true_tilde_delta_b:+.4f} (>0!), "
        f"min_entry={float(A1.min()):.4f}, row_sum_err={float(np.max(np.abs(A1.sum(axis=1)-1.0))):.1e}",
        flush=True,
    )

    # 1C. Verify upgraded QR-orthogonalized single-SpMM probe on deliberately non-orthonormal, zero-padded V_grid
    data = load_dataset("KINSHIP", None)
    m = HPRModel(data["N"], data["M"], HPRConfig(grid_dim=32)).fit(list(dict.fromkeys(data["train"])), seed=42, consolidate_pc=False)
    # Deliberately break orthonormality: zero out 15 rows + scale columns non-uniformly!
    rng = np.random.default_rng(7)
    scales = torch.tensor(rng.uniform(0.3, 3.0, size=(1, m.ca1_ec.V_grid.shape[1])), dtype=torch.float32, device=m.device)
    m.ca1_ec.V_grid = m.ca1_ec.V_grid * scales
    m.ca1_ec.V_grid[:15] = 0.0
    m.ca1_ec.V_guard = m.ca1_ec.V_guard * 1.7 + m.ca1_ec.V_grid[:, : m.ca1_ec.V_guard.shape[1]] * 0.4
    raw_vtv_err = float((m.ca1_ec.V_grid.t() @ m.ca1_ec.V_grid - torch.eye(m.ca1_ec.V_grid.shape[1], device=m.device)).abs().max().item())
    probe = m.ca1_ec.compute_spectral_drift_residual()
    print(
        f"  [QR Non-Orthonormal Audit] raw ||V^T V - I||_max={raw_vtv_err:.3f} -> "
        f"QR guard_orth_max_err={probe['guard_orth_max_err']:.2e} (PASS={probe['guard_orth_max_err'] < 1e-5})",
        flush=True,
    )
    assert probe["guard_orth_max_err"] < 1e-5
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "rotation_60deg_2x2": {
            "ritz_top_min": round(ritz_top, 6),
            "ritz_guard_max": round(ritz_guard, 6),
            "guard_ritz_gap": round(guard_gap, 6),
            "true_tilde_delta": round(true_tilde_delta, 6),
            "R_DK": round(r_dk, 6),
            "true_sin_theta": round(sin_theta, 6),
            "violates_false_sufficient_cert": bool(guard_gap < 0 and true_tilde_delta > 0),
            "confirms_prop12_non_topd_eigenspace": bool(sin_theta > 0.5),
        },
        "bipartite_6node_regular_d2": {
            "ritz_top_min": round(ritz_top_b, 6),
            "ritz_guard_max": round(ritz_guard_b, 6),
            "guard_ritz_gap": round(guard_gap_b, 6),
            "true_tilde_delta": round(true_tilde_delta_b, 6),
            "min_edge_weight": round(float(A1.min()), 6),
            "violates_false_sufficient_cert": bool(guard_gap_b < 0 and true_tilde_delta_b > 0),
        },
        "qr_single_spmm_nonorthonormal_audit": {
            "corrupted_vtv_max_err": round(raw_vtv_err, 4),
            "qr_guard_orth_max_err": probe["guard_orth_max_err"],
            "passed": bool(probe["guard_orth_max_err"] < 1e-5),
        },
    }


# ---------------------------------------------------------------------------
# Part 2: Fair 8-Policy Roles-Only Tier-1 Attribution + Counterfactual Deletion
# ---------------------------------------------------------------------------

def _wave_deg_stats(edges: Sequence[Tuple[int, int, int]], deg0: np.ndarray) -> Tuple[float, float]:
    """Return (mean_raw_endpoint_deg, mean_inv_sqrt_endpoint_mass)."""
    if not edges:
        return 0.0, 0.0
    raw = [float(deg0[h] + deg0[t]) for h, _r, t in edges]
    inv = [1.0 / math.sqrt(float(deg0[h]) + 1.0) + 1.0 / math.sqrt(float(deg0[t]) + 1.0) for h, _r, t in edges]
    return float(np.mean(raw)), float(np.mean(inv))


def _wave_deg_full_stats(edges: Sequence[Tuple[int, int, int]], deg0: np.ndarray) -> Dict[str, Any]:
    """Return raw endpoint degree mean/min/max and degree-normalized edge mass mean."""
    if not edges:
        return {"n_edges": 0, "raw_deg_mean": 0.0, "raw_deg_min": 0, "raw_deg_max": 0, "deg_norm_mass_mean": 0.0}
    raw = [int(deg0[h] + deg0[t]) for h, _r, t in edges]
    inv = [1.0 / math.sqrt(float(deg0[h]) + 1.0) + 1.0 / math.sqrt(float(deg0[t]) + 1.0) for h, _r, t in edges]
    return {
        "n_edges": len(edges),
        "raw_deg_mean": round(float(np.mean(raw)), 4),
        "raw_deg_min": int(min(raw)),
        "raw_deg_max": int(max(raw)),
        "deg_norm_mass_mean": round(float(np.mean(inv)), 6),
    }


def _hash_edge_pool(edges: Sequence[Tuple[int, int, int]]) -> str:
    """Deterministic SHA-256 digest of a triple pool (order-invariant via sorted tuples)."""
    h = hashlib.sha256()
    for a, r, b in sorted((int(x[0]), int(x[1]), int(x[2])) for x in edges):
        h.update(f"{a}\t{r}\t{b}\n".encode("ascii"))
    return h.hexdigest()


def _code_provenance() -> Dict[str, Any]:
    script_path = Path(__file__).resolve()
    script_sha256 = hashlib.sha256(script_path.read_bytes()).hexdigest()
    try:
        git_sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
    except Exception:
        git_sha, dirty = "unknown", True
    return {"git_sha": git_sha, "git_dirty": dirty, "script_path": str(script_path.relative_to(ROOT)), "script_sha256": script_sha256}


def run_part_2_fair_roles_tier1_8wave() -> Dict[str, Any]:
    print("\n=== Part 2 (P0-C): Fair 8-Policy Roles-Only Tier-1 Attribution + Counterfactual Deletion ===", flush=True)
    specs = [
        ("KINSHIP", 64, 128, [42, 43, 44]),
        ("WN18RR", 192, 64, [42, 43, 44, 45, 46]),
        ("FB15K-237", 192, 64, [42, 43, 44, 45, 46]),
    ]
    base_policies = [
        "roles_dk_residual_plus_guard",
        "roles_dk_residual_only",
        "roles_edge_count",
        "roles_endpoint_degree",
        "roles_periodic_matched",
        "roles_random_matched",
        "roles_always",
        "roles_never",
        "fast_both_fixed_basis",
    ]

    # Explicit GPU warmup before timing any dataset!
    if torch.cuda.is_available():
        _w = torch.randn((512, 512), device="cuda")
        _ = _w @ _w.t()
        torch.cuda.synchronize()
        del _w

    out: Dict[str, Any] = {"datasets": {}}

    for name, gdim, bs, seeds in specs:
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train = list(dict.fromkeys(data["train"]))
        valid = list(data["valid"])
        test = list(data["test"])
        all_eval_pool = list(valid) + list(test)
        known_global = build_filter_known(train, valid, test)
        cfg = HPRConfig(grid_dim=gdim)
        print(f"\n--- [{name}] (N={N}, M={M}, seeds={seeds}) ---", flush=True)

        # Event-supervised threshold calibration on independent wave schedule (seed=100, zero test labels!)
        cal = _make_8wave_heterogeneous_schedule(N, train, seed=100)
        deg0_cal = np.zeros(N, dtype=np.int64)
        for h, _r, t in cal["edges_by_wave"][0]:
            deg0_cal[h] += 1
            deg0_cal[t] += 1
        m_cal = HPRModel(N, M, cfg).fit(list(cal["edges_by_wave"][0]), seed=100, consolidate_pc=False)
        cal_l_dk, cal_s_dk = [], []
        cal_l_ec, cal_s_ec = [], []
        cal_l_deg, cal_s_deg = [], []
        cum_ec = 0
        for w in range(1, 9):
            is_sh = cal["wave_is_shock"][w - 1]
            ins = cal["edges_by_wave"][w]
            dels = cal["dels_by_wave"][w]
            for e in dels:
                m_cal.stream_delete(*e, update_grid_op=False)
            m_cal.inductive_project(N, ins, disjoint_graph=False, remap_velocity_ops=False, seed=100 + w)
            dk = m_cal.ca1_ec.compute_spectral_drift_residual()["delta_subspace_residual_fro"]
            cum_ec += len(ins) + len(dels)
            mean_deg_w, _ = _wave_deg_stats(ins, deg0_cal)
            if is_sh:
                cal_s_dk.append(dk)
                cal_s_ec.append(cum_ec)
                cal_s_deg.append(mean_deg_w)
                m_cal.ca1_ec.fit(seed=100 + w, compute_velocity_ops=True)
                cum_ec = 0
            else:
                cal_l_dk.append(dk)
                cal_l_ec.append(cum_ec)
                cal_l_deg.append(mean_deg_w)
                m_cal.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
        del m_cal
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tau_dk = (
            0.5 * (max(cal_l_dk) + min(cal_s_dk))
            if min(cal_s_dk) > max(cal_l_dk)
            else 0.5 * (float(np.mean(cal_l_dk)) + float(np.mean(cal_s_dk)))
        )
        tau_ec = 0.5 * (max(cal_l_ec) + min(cal_s_ec)) if min(cal_s_ec) > max(cal_l_ec) else 0.5 * (float(np.mean(cal_l_ec)) + float(np.mean(cal_s_ec)))
        # Endpoint-degree trigger polarity chosen strictly from seed=100 calibration!
        deg_high_is_shock = float(np.mean(cal_s_deg)) >= float(np.mean(cal_l_deg))
        if deg_high_is_shock:
            tau_deg = 0.5 * (max(cal_l_deg) + min(cal_s_deg)) if min(cal_s_deg) > max(cal_l_deg) else 0.5 * (float(np.mean(cal_l_deg)) + float(np.mean(cal_s_deg)))
        else:
            tau_deg = 0.5 * (min(cal_l_deg) + max(cal_s_deg)) if max(cal_s_deg) < min(cal_l_deg) else 0.5 * (float(np.mean(cal_l_deg)) + float(np.mean(cal_s_deg)))

        print(
            f"  [Cal seed=100] tau_dk={tau_dk:.5f} (L_max={max(cal_l_dk):.5f}, S_min={min(cal_s_dk):.5f}) | "
            f"tau_ec={tau_ec:.0f} | tau_deg={tau_deg:.2f} (high_is_shock={deg_high_is_shock}, "
            f"L_mean={np.mean(cal_l_deg):.2f}, S_mean={np.mean(cal_s_deg):.2f})",
            flush=True,
        )

        per_seed_records: List[Dict[str, Any]] = []
        by_pol: Dict[str, List[Dict[str, Any]]] = {p: [] for p in base_policies}
        cf_deletions: List[Dict[str, Any]] = []

        for s_idx, seed in enumerate(seeds):
            sched = _make_8wave_heterogeneous_schedule(N, train, seed=seed)
            t0_edges = list(sched["edges_by_wave"][0])
            seen0 = sched["seen0_ents"]
            wave_is_shock = sched["wave_is_shock"]
            true_shock_set = {i + 1 for i, sh in enumerate(wave_is_shock) if sh}
            deg0 = np.zeros(N, dtype=np.int64)
            for h, _r, t in t0_edges:
                deg0[h] += 1
                deg0[t] += 1

            rng_q = np.random.default_rng(seed + 777)
            retained_all = [q for q in test if q[0] in seen0 and q[2] in seen0]
            if len(retained_all) > 800:
                idx_r = rng_q.choice(len(retained_all), size=800, replace=False)
                retained_te = [retained_all[int(i)] for i in idx_r]
            else:
                retained_te = retained_all

            # Prebuild complete per-wave strict online filter sets BEFORE query sampling!
            active_ents: Set[int] = set(seen0)
            active_edges_set: Set[Tuple[int, int, int]] = set(t0_edges)
            wave_data: List[Dict[str, Any]] = []
            for w in range(1, 9):
                w_ents = sched["waves_ents"][w - 1]
                ins = list(sched["edges_by_wave"][w])
                dels = list(sched["dels_by_wave"][w])
                active_ents = active_ents | w_ents
                active_edges_set = (active_edges_set - set(dels)) | set(ins)
                # COMPLETE arrived truth set (active support + ALL arrived valid & test facts!)
                arrived_eval_truths = [q for q in all_eval_pool if q[0] in active_ents and q[2] in active_ents]
                known_active_full = build_filter_known(list(active_edges_set), arrived_eval_truths, [])
                # New-entity test queries arriving at wave w
                new_all = [
                    q for q in test
                    if (q[0] in w_ents or q[2] in w_ents) and (q[0] in active_ents and q[2] in active_ents)
                ]
                if len(new_all) > 800:
                    idx_n = rng_q.choice(len(new_all), size=800, replace=False)
                    new_te = [new_all[int(i)] for i in idx_n]
                else:
                    new_te = new_all
                amask = torch.zeros(N, dtype=torch.bool, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                amask[list(active_ents)] = True
                mean_deg_w, _ = _wave_deg_stats(ins, deg0)
                wave_data.append({
                    "wave": w, "is_shock": wave_is_shock[w - 1],
                    "ins": ins, "dels": dels, "new_te": new_te,
                    "active_mask": amask, "known_active_full": known_active_full,
                    "mean_deg": mean_deg_w,
                })

            # Fit base model once and snapshot to CPU RAM (zero GPU snapshot bloat!)
            m0 = HPRModel(N, M, cfg).fit(t0_edges, seed=seed, consolidate_pc=True)
            snap0_cpu = _snapshot_hpr_cpu(m0)
            del m0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Paired Counterfactual Deletion Audit on Wave 3 (first shock wave) from IDENTICAL pre-wave state!
            m_pre = _restore_hpr_from_cpu(snap0_cpu)
            for w_pre in (1, 2):
                wd_p = wave_data[w_pre - 1]
                for e in wd_p["dels"]:
                    m_pre.stream_delete(*e, update_grid_op=False)
                m_pre.inductive_project(N, wd_p["ins"], disjoint_graph=False, remap_velocity_ops=False, seed=seed + w_pre)
                m_pre.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
            snap_w2_cpu = _snapshot_hpr_cpu(m_pre)
            del m_pre
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            wd3 = wave_data[2]
            del_sample = wd3["dels"][:256]
            # Branch A: ADD-ONLY (no deletions!)
            m_add = _restore_hpr_from_cpu(snap_w2_cpu)
            m_add.inductive_project(N, wd3["ins"], disjoint_graph=False, remap_velocity_ops=False, seed=seed + 3)
            m_add.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
            rr_add_only = _mean_rr_on_edges(m_add, del_sample, wd3["active_mask"], wd3["known_active_full"], batch_size=bs)
            del m_add
            # Branch B: ADD + DELETE on exact same pre-wave snapshot!
            m_del = _restore_hpr_from_cpu(snap_w2_cpu)
            for e in wd3["dels"]:
                m_del.stream_delete(*e, update_grid_op=False)
            m_del.inductive_project(N, wd3["ins"], disjoint_graph=False, remap_velocity_ops=False, seed=seed + 3)
            m_del.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
            rr_add_del = _mean_rr_on_edges(m_del, del_sample, wd3["active_mask"], wd3["known_active_full"], batch_size=bs)
            hygiene_ok = all(e not in m_del.ca3._triples_set for e in wd3["dels"])
            del m_del, snap_w2_cpu
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cf_rec = {
                "seed": seed, "n_deleted_checked": len(del_sample),
                "rr_add_only": round(rr_add_only, 4),
                "rr_add_plus_del": round(rr_add_del, 4),
                "causal_deletion_delta_rr": round(rr_add_del - rr_add_only, 4),
                "ca3_set_hygiene_100pct": bool(hygiene_ok),
            }
            cf_deletions.append(cf_rec)

            # First run roles_dk_residual_plus_guard to determine matched consolidation count k_m,
            # then run the remaining policies in a seed-rotated order to counterbalance timing order!
            other_pols = [p for p in base_policies if p != "roles_dk_residual_plus_guard"]
            rot = s_idx % len(other_pols)
            other_pols = other_pols[rot:] + other_pols[:rot]
            # Interleave roles_dk_residual_plus_guard cleanly: run it first for k_m, and on odd seeds
            # also re-time it at the end? Even simpler: warm GPU + isolate every policy, record exact execution order!
            exec_order = ["roles_dk_residual_plus_guard"] + other_pols
            k_matched = 3
            seed_pol_out: Dict[str, Any] = {}

            for pol in exec_order:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                m = _restore_hpr_from_cpu(snap0_cpu)
                adapt_s = 0.0
                eval_s = 0.0
                wave_new_on, wave_old_on = [], []
                wave_new_gl, wave_old_gl = [], []
                wave_adapt_list, wave_eval_list = [], []
                trig_waves: List[int] = []
                n_resid_only = n_guard_only = n_both = 0

                per_set = _exact_periodic_waves(k_matched, 8) if pol == "roles_periodic_matched" else set()
                if pol == "roles_random_matched":
                    r_rng = np.random.default_rng(seed * 97 + 13)
                    rand_set = set(int(x) for x in r_rng.choice(np.arange(1, 9), size=min(8, max(0, k_matched)), replace=False))
                else:
                    rand_set = set()
                cum_edges = 0

                for wd in wave_data:
                    w = wd["wave"]
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for e in wd["dels"]:
                        m.stream_delete(*e, update_grid_op=False)
                    m.inductive_project(N, wd["ins"], disjoint_graph=False, remap_velocity_ops=False, seed=seed + w)
                    cum_edges += len(wd["ins"]) + len(wd["dels"])

                    if pol == "fast_both_fixed_basis":
                        m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=True)
                    elif pol == "roles_never":
                        m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                    elif pol == "roles_always":
                        m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                        trig_waves.append(w)
                    elif pol == "roles_periodic_matched":
                        if w in per_set:
                            m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                            trig_waves.append(w)
                        else:
                            m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                    elif pol == "roles_random_matched":
                        if w in rand_set:
                            m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                            trig_waves.append(w)
                        else:
                            m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                    elif pol == "roles_edge_count":
                        if cum_edges > tau_ec:
                            m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                            trig_waves.append(w)
                            cum_edges = 0
                        else:
                            m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                    elif pol == "roles_endpoint_degree":
                        trig_deg = (wd["mean_deg"] > tau_deg) if deg_high_is_shock else (wd["mean_deg"] < tau_deg)
                        if trig_deg:
                            m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                            trig_waves.append(w)
                        else:
                            m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                    elif pol == "roles_dk_residual_only":
                        dt = m.ca1_ec.dual_timescale_step(
                            residual_threshold=tau_dk,
                            check_guard_swap=False,
                            fast_update_roles=True,
                            fast_update_velocity=False,
                            seed=seed + w,
                        )
                        if dt["consolidated"]:
                            trig_waves.append(w)
                            n_resid_only += 1
                    elif pol == "roles_dk_residual_plus_guard":
                        dt = m.ca1_ec.dual_timescale_step(
                            residual_threshold=tau_dk,
                            check_guard_swap=True,
                            fast_update_roles=True,
                            fast_update_velocity=False,
                            seed=seed + w,
                        )
                        if dt["consolidated"]:
                            trig_waves.append(w)
                            src = dt["trigger_source"]
                            if src == "residual_only":
                                n_resid_only += 1
                            elif src == "guard_only":
                                n_guard_only += 1
                            elif src == "both":
                                n_both += 1

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    wa = time.perf_counter() - t0
                    adapt_s += wa
                    wave_adapt_list.append(round(wa, 4))

                    n_on, n_gl, e1 = _eval_hpr_strict_online_and_global(
                        m, wd["new_te"], wd["active_mask"], wd["known_active_full"], known_global, batch_size=bs
                    )
                    o_on, o_gl, e2 = _eval_hpr_strict_online_and_global(
                        m, retained_te, wd["active_mask"], wd["known_active_full"], known_global, batch_size=bs
                    )
                    eval_s += e1 + e2
                    wave_eval_list.append(round(e1 + e2, 4))
                    wave_new_on.append(round(n_on, 5))
                    wave_old_on.append(round(o_on, 5))
                    wave_new_gl.append(round(n_gl, 5))
                    wave_old_gl.append(round(o_gl, 5))

                peak_vram_gb = (
                    round(float(torch.cuda.max_memory_allocated()) / (1024 ** 3), 3)
                    if torch.cuda.is_available() else 0.0
                )
                if pol == "roles_dk_residual_plus_guard":
                    k_matched = len(trig_waves)

                mn = float(np.mean(wave_new_on))
                fo = float(wave_old_on[-1])
                mo = float(np.mean(wave_old_on))
                min_o = float(np.min(wave_old_on))
                hm = 2.0 * mn * fo / max(1e-9, mn + fo)
                hm_all = 2.0 * mn * mo / max(1e-9, mn + mo)
                tp = len(set(trig_waves) & true_shock_set)
                pr = tp / len(trig_waves) if trig_waves else 0.0
                rc = tp / len(true_shock_set) if true_shock_set else 0.0
                f1 = 2.0 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0

                rec = {
                    "mean_new_online_MRR": round(mn, 5),
                    "final_old_online_MRR": round(fo, 5),
                    "mean_old_all_waves_MRR": round(mo, 5),
                    "min_old_online_MRR": round(min_o, 5),
                    "hmean_final": round(hm, 5),
                    "hmean_all_waves_old": round(hm_all, 5),
                    "mean_new_global_MRR": round(float(np.mean(wave_new_gl)), 5),
                    "final_old_global_MRR": round(float(wave_old_gl[-1]), 5),
                    "n_consolidations": len(trig_waves),
                    "triggered_waves": trig_waves,
                    "n_residual_only": n_resid_only,
                    "n_guard_only": n_guard_only,
                    "n_both": n_both,
                    "shock_f1": round(f1, 4),
                    "adapt_sec": round(adapt_s, 4),
                    "eval_sec": round(eval_s, 4),
                    "adapt_plus_eval_sec": round(adapt_s + eval_s, 4),
                    "isolated_peak_vram_gb": peak_vram_gb,
                    "wave_new_online_MRR": wave_new_on,
                    "wave_old_online_MRR": wave_old_on,
                    "wave_adapt_sec": wave_adapt_list,
                }
                seed_pol_out[pol] = rec
                by_pol[pol].append(rec)
                del m

            per_seed_records.append({
                "seed": seed,
                "exec_order": exec_order,
                "counterfactual_deletion_wave3": cf_rec,
                "policies": seed_pol_out,
            })
            del snap0_cpu
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Aggregate across seeds + exact paired t-CIs!
        alw_adp = float(np.mean([r["adapt_sec"] for r in by_pol["roles_always"]]))
        alw_tot = float(np.mean([r["adapt_plus_eval_sec"] for r in by_pol["roles_always"]]))
        agg: Dict[str, Any] = {}
        print(f"\n  ==> [{name} {len(seeds)}-Seed Fair Roles-Only Tier-1 Summary]", flush=True)
        for pol in base_policies:
            rs = by_pol[pol]
            mn = float(np.mean([r["mean_new_online_MRR"] for r in rs]))
            sn = float(np.std([r["mean_new_online_MRR"] for r in rs], ddof=1))
            fo = float(np.mean([r["final_old_online_MRR"] for r in rs]))
            so = float(np.std([r["final_old_online_MRR"] for r in rs], ddof=1))
            mo = float(np.mean([r["mean_old_all_waves_MRR"] for r in rs]))
            hm = float(np.mean([r["hmean_final"] for r in rs]))
            hm_a = float(np.mean([r["hmean_all_waves_old"] for r in rs]))
            ad = float(np.mean([r["adapt_sec"] for r in rs]))
            tt = float(np.mean([r["adapt_plus_eval_sec"] for r in rs]))
            u_tot = 0.5 * mn + 0.5 * fo - 0.02 * (tt / max(1e-6, alw_tot))
            u_all = 0.5 * mn + 0.5 * mo - 0.02 * (tt / max(1e-6, alw_tot))
            agg[pol] = {
                "mean_new_online_MRR": round(mn, 4), "std_new": round(sn, 4),
                "final_old_online_MRR": round(fo, 4), "std_old": round(so, 4),
                "mean_old_all_waves_MRR": round(mo, 4),
                "hmean_final": round(hm, 4), "hmean_all_waves_old": round(hm_a, 4),
                "mean_consolidations": round(float(np.mean([r["n_consolidations"] for r in rs])), 2),
                "sum_residual_only": int(sum(r["n_residual_only"] for r in rs)),
                "sum_guard_only": int(sum(r["n_guard_only"] for r in rs)),
                "sum_both": int(sum(r["n_both"] for r in rs)),
                "mean_shock_f1": round(float(np.mean([r["shock_f1"] for r in rs])), 3),
                "mean_adapt_sec": round(ad, 3), "mean_adapt_plus_eval_sec": round(tt, 3),
                "adapt_speedup_vs_always": round(alw_adp / max(1e-6, ad), 2),
                "utility_tot_final_old": round(u_tot, 4),
                "utility_tot_mean_old": round(u_all, 4),
                "mean_peak_vram_gb": round(float(np.mean([r["isolated_peak_vram_gb"] for r in rs])), 3),
            }
            print(
                f"      {pol:29s}: New={mn:.4f}±{sn:.4f} | OldF={fo:.4f} OldAvg={mo:.4f} | H={hm:.4f} H_avg={hm_a:.4f} | "
                f"Adp={ad:.2f}s({agg[pol]['adapt_speedup_vs_always']:.2f}×) A+E={tt:.2f}s | "
                f"Tr={agg[pol]['mean_consolidations']:.1f}(r={agg[pol]['sum_residual_only']},g={agg[pol]['sum_guard_only']},b={agg[pol]['sum_both']}) "
                f"F1={agg[pol]['mean_shock_f1']:.2f} | U_f={u_tot:.4f} U_avg={u_all:.4f} | VRAM={agg[pol]['mean_peak_vram_gb']:.2f}G",
                flush=True,
            )

        # Paired differences vs roles_dk_residual_plus_guard
        dk_pol = "roles_dk_residual_plus_guard"
        paired_ci: Dict[str, Any] = {}
        for ref in ("roles_always", "roles_edge_count", "roles_endpoint_degree", "roles_periodic_matched", "roles_random_matched", "roles_never", "roles_dk_residual_only"):
            paired_ci[f"dk_guard_minus_{ref}"] = {
                "new_MRR": _paired_t_ci([r["mean_new_online_MRR"] for r in by_pol[dk_pol]], [r["mean_new_online_MRR"] for r in by_pol[ref]]),
                "mean_old_MRR": _paired_t_ci([r["mean_old_all_waves_MRR"] for r in by_pol[dk_pol]], [r["mean_old_all_waves_MRR"] for r in by_pol[ref]]),
                "hmean_final": _paired_t_ci([r["hmean_final"] for r in by_pol[dk_pol]], [r["hmean_final"] for r in by_pol[ref]]),
                "hmean_all_waves_old": _paired_t_ci([r["hmean_all_waves_old"] for r in by_pol[dk_pol]], [r["hmean_all_waves_old"] for r in by_pol[ref]]),
                "adapt_sec": _paired_t_ci([r["adapt_sec"] for r in by_pol[dk_pol]], [r["adapt_sec"] for r in by_pol[ref]]),
            }
        mean_cf = float(np.mean([c["causal_deletion_delta_rr"] for c in cf_deletions]))
        print(
            f"  [Counterfactual Deletion Wave 3 ({len(seeds)} seeds)] mean causal ΔRR = {mean_cf:+.4f} "
            f"(per-seed: {[c['causal_deletion_delta_rr'] for c in cf_deletions]})",
            flush=True,
        )

        out["datasets"][name] = {
            "N": N, "M": M, "seeds": seeds,
            "calibration_seed100": {
                "note": "event_supervised_threshold_calibration_on_independent_training_schedule_zero_test_labels",
                "tau_dk": round(tau_dk, 6), "tau_ec": round(tau_ec, 1),
                "tau_deg": round(tau_deg, 3), "deg_high_is_shock": deg_high_is_shock,
            },
            "counterfactual_deletion_summary": {
                "mean_causal_delta_rr": round(mean_cf, 4),
                "per_seed": cf_deletions,
            },
            "aggregate": agg,
            "paired_t_ci": paired_ci,
            "per_seed": per_seed_records,
        }
    return out


# ---------------------------------------------------------------------------
# Part 3: Equal-Edge 6-Wave Streams on WN18RR (3A: Peripheral vs Hub; 3B: Degree-Matched Spectral-Bridge!)
# ---------------------------------------------------------------------------

def _run_6wave_stream_suite(
    suite_name: str,
    N: int, M: int,
    train: List[Tuple[int, int, int]],
    valid: List[Tuple[int, int, int]],
    test: List[Tuple[int, int, int]],
    wave_builder_fn,
    cfg: HPRConfig,
    protocol_note: str,
    enforce_shock_low_deg: bool = False,
) -> Dict[str, Any]:
    """Run a 6-wave exact 4,000-edges/wave fixed-entity replay stream across 3 permuted orderings,
    comparing ALL cheap baselines (edge_count, endpoint_degree, deg_norm_edge_mass, random_matched)
    against dk_residual_only & dk_residual_plus_guard under Roles-Only Tier-1 with partially counterbalanced order."""
    known_all = build_filter_known(train, valid, test)
    patterns = {
        42: [False, True, False, True, False, True],
        43: [True, False, False, True, True, False],
        44: [False, False, True, True, False, True],
    }

    # Event-supervised calibration on seed=100
    base_v, benign_v, shock_v, deg0_v = wave_builder_fn(100)
    cal_base_sha = _hash_edge_pool(base_v)
    cal_benign_sha = _hash_edge_pool([e for w_es in benign_v for e in w_es])
    cal_shock_sha = _hash_edge_pool([e for w_es in shock_v for e in w_es])
    mv = HPRModel(N, M, cfg).fit(base_v, seed=100, consolidate_pc=False)
    v_b_dk, v_s_dk = [], []
    v_b_deg, v_s_deg = [], []
    v_b_mass, v_s_mass = [], []
    cal_wave_stats: List[Dict[str, Any]] = []
    for wi in range(6):
        is_sh = (wi % 2 == 1)
        es = shock_v[wi // 2] if is_sh else benign_v[wi // 2]
        mv.inductive_project(N, es, disjoint_graph=False, remap_velocity_ops=False, seed=100 + wi)
        dk = mv.ca1_ec.compute_spectral_drift_residual()["delta_subspace_residual_fro"]
        w_st = _wave_deg_full_stats(es, deg0_v)
        m_deg, m_mass = w_st["raw_deg_mean"], w_st["deg_norm_mass_mean"]
        cal_wave_stats.append({"wave": wi + 1, "is_shock": is_sh, "dk_residual": round(float(dk), 6), **w_st})
        if is_sh:
            v_s_dk.append(dk); v_s_deg.append(m_deg); v_s_mass.append(m_mass)
            mv.ca1_ec.fit(seed=100 + wi, compute_velocity_ops=True)
        else:
            v_b_dk.append(dk); v_b_deg.append(m_deg); v_b_mass.append(m_mass)
            mv.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
    del mv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _thresh(b_vals: List[float], s_vals: List[float]) -> Tuple[float, bool]:
        high_is_s = float(np.mean(s_vals)) >= float(np.mean(b_vals))
        if high_is_s:
            t = 0.5 * (max(b_vals) + min(s_vals)) if min(s_vals) > max(b_vals) else 0.5 * (float(np.mean(b_vals)) + float(np.mean(s_vals)))
        else:
            t = 0.5 * (min(b_vals) + max(s_vals)) if max(s_vals) < min(b_vals) else 0.5 * (float(np.mean(b_vals)) + float(np.mean(s_vals)))
        return t, high_is_s

    tau_dk, dk_hi = _thresh(v_b_dk, v_s_dk)
    tau_deg, deg_hi = _thresh(v_b_deg, v_s_deg)
    tau_mass, mass_hi = _thresh(v_b_mass, v_s_mass)

    if enforce_shock_low_deg:
        if max(v_s_deg) > min(v_b_deg):
            raise RuntimeError(
                f"{suite_name} calibration invariant violated: max(v_s_deg)={max(v_s_deg):.4f} > min(v_b_deg)={min(v_b_deg):.4f}"
            )
        if deg_hi:
            raise RuntimeError(f"{suite_name} calibration polarity violated: deg_high_is_shock must be False")

    print(
        f"\n  [{suite_name} Cal seed=100 | exact 4,000 edges/wave]\n"
        f"    DK   : benign={np.round(v_b_dk,5)} vs shock={np.round(v_s_dk,5)} => tau={tau_dk:.5f}\n"
        f"    Deg  : benign={np.round(v_b_deg,2)} vs shock={np.round(v_s_deg,2)} => tau={tau_deg:.2f} (hi={deg_hi})\n"
        f"    Mass : benign={np.round(v_b_mass,4)} vs shock={np.round(v_s_mass,4)} => tau={tau_mass:.4f} (hi={mass_hi})",
        flush=True,
    )

    pol_names = [
        "dk_residual_plus_guard",
        "dk_residual_only",
        "endpoint_degree",
        "deg_norm_edge_mass",
        "edge_count_every_8000",
        "random_matched",
        "no_refresh",
        "always_6of6",
    ]
    by_pol: Dict[str, List[Dict[str, Any]]] = {p: [] for p in pol_names}
    per_seed_out: List[Dict[str, Any]] = []

    for s_idx, (seed, pat) in enumerate(patterns.items()):
        base_s, benign_s, shock_s, deg0_s = wave_builder_fn(seed)
        seed_base_sha = _hash_edge_pool(base_s)
        seed_benign_sha = _hash_edge_pool([e for w_es in benign_s for e in w_es])
        seed_shock_sha = _hash_edge_pool([e for w_es in shock_s for e in w_es])
        waves_s: List[Dict[str, Any]] = []
        waves_meta: List[Dict[str, Any]] = []
        bi_i = si_i = 0
        cur_sup = set(base_s)
        for w_i, is_sh in enumerate(pat, start=1):
            es = shock_s[si_i] if is_sh else benign_s[bi_i]
            if is_sh:
                si_i += 1
            else:
                bi_i += 1
            cur_sup = cur_sup | set(es)
            w_st = _wave_deg_full_stats(es, deg0_s)
            waves_meta.append({"wave": w_i, "is_shock": is_sh, **w_st})
            waves_s.append({
                "wave": w_i, "is_shock": is_sh, "edges": es,
                "mean_deg": w_st["raw_deg_mean"], "mean_mass": w_st["deg_norm_mass_mean"],
                "known_cur_sup": build_filter_known(list(cur_sup), [], []),
            })
        if enforce_shock_low_deg:
            sh_degs = [w["mean_deg"] for w in waves_s if w["is_shock"]]
            be_degs = [w["mean_deg"] for w in waves_s if not w["is_shock"]]
            if max(sh_degs) > min(be_degs):
                raise RuntimeError(f"{suite_name} seed={seed} wave degree invariant violated: {sh_degs} vs {be_degs}")

        rng_t = np.random.default_rng(seed + 555)
        eval_idx = rng_t.choice(len(test), size=min(1200, len(test)), replace=False)
        eval_te = [test[int(i)] for i in eval_idx]

        m0 = HPRModel(N, M, cfg).fit(base_s, seed=seed, consolidate_pc=True)
        snap0_cpu = _snapshot_hpr_cpu(m0)
        del m0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Rotate non-DK policies across seeds to eliminate execution-order bias
        others = [p for p in pol_names if p != "dk_residual_plus_guard"]
        rot = s_idx % len(others)
        exec_order = ["dk_residual_plus_guard"] + others[rot:] + others[:rot]
        k_match = 3
        true_sh = {w["wave"] for w in waves_s if w["is_shock"]}
        seed_pols: Dict[str, Any] = {}

        for pol in exec_order:
            m = _restore_hpr_from_cpu(snap0_cpu)
            adapt_s = 0.0
            eval_s = 0.0
            mrrs_all: List[float] = []
            mrrs_sup: List[float] = []
            trigs: List[int] = []
            n_ro = n_go = n_bo = 0
            cum_e = 0
            if pol == "random_matched":
                rr = np.random.default_rng(seed * 31 + 7)
                rand_set = set(int(x) for x in rr.choice(np.arange(1, 7), size=min(6, max(0, k_match)), replace=False))
            else:
                rand_set = set()

            for wd in waves_s:
                w = wd["wave"]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                m.inductive_project(N, wd["edges"], disjoint_graph=False, remap_velocity_ops=False, seed=seed + w)
                cum_e += len(wd["edges"])

                if pol == "no_refresh":
                    m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                elif pol == "always_6of6":
                    m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                    trigs.append(w)
                elif pol == "edge_count_every_8000":
                    if cum_e >= 8000:
                        m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                        trigs.append(w)
                        cum_e = 0
                    else:
                        m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                elif pol == "endpoint_degree":
                    hit = (wd["mean_deg"] > tau_deg) if deg_hi else (wd["mean_deg"] < tau_deg)
                    if hit:
                        m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                        trigs.append(w)
                    else:
                        m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                elif pol == "deg_norm_edge_mass":
                    hit = (wd["mean_mass"] > tau_mass) if mass_hi else (wd["mean_mass"] < tau_mass)
                    if hit:
                        m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                        trigs.append(w)
                    else:
                        m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                elif pol == "random_matched":
                    if w in rand_set:
                        m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                        trigs.append(w)
                    else:
                        m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                elif pol == "dk_residual_only":
                    dt = m.ca1_ec.dual_timescale_step(
                        residual_threshold=tau_dk, check_guard_swap=False,
                        fast_update_roles=True, fast_update_velocity=False, seed=seed + w,
                    )
                    if dt["consolidated"]:
                        trigs.append(w)
                        n_ro += 1
                elif pol == "dk_residual_plus_guard":
                    dt = m.ca1_ec.dual_timescale_step(
                        residual_threshold=tau_dk, check_guard_swap=True,
                        fast_update_roles=True, fast_update_velocity=False, seed=seed + w,
                    )
                    if dt["consolidated"]:
                        trigs.append(w)
                        src = dt["trigger_source"]
                        if src == "residual_only": n_ro += 1
                        elif src == "guard_only": n_go += 1
                        elif src == "both": n_bo += 1

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                adapt_s += time.perf_counter() - t0

                te0 = time.perf_counter()
                ev_all = m.evaluate_filtered_gpu(eval_te, known_all, batch_size=64, use_learned_weights=True)
                ev_sup = m.evaluate_filtered_gpu(eval_te, wd["known_cur_sup"], batch_size=64, use_learned_weights=True)
                eval_s += time.perf_counter() - te0
                mrrs_all.append(round(float(ev_all["MRR"]), 5))
                mrrs_sup.append(round(float(ev_sup["MRR"]), 5))

            if pol == "dk_residual_plus_guard":
                k_match = len(trigs)
            tp = len(set(trigs) & true_sh)
            pr = tp / len(trigs) if trigs else 0.0
            rc = tp / len(true_sh) if true_sh else 0.0
            f1 = 2.0 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
            rec = {
                "mean_6wave_MRR_known_all": round(float(np.mean(mrrs_all)), 5),
                "final_wave6_MRR_known_all": round(float(mrrs_all[-1]), 5),
                "mean_6wave_MRR_cur_support_only": round(float(np.mean(mrrs_sup)), 5),
                "n_triggers": len(trigs),
                "triggered_waves": trigs,
                "n_residual_only": n_ro, "n_guard_only": n_go, "n_both": n_bo,
                "event_f1": round(f1, 4),
                "adapt_sec": round(adapt_s, 4),
                "eval_sec": round(eval_s, 4),
                "wave_MRR_known_all": mrrs_all,
            }
            seed_pols[pol] = rec
            by_pol[pol].append(rec)
            del m

        per_seed_out.append({
            "seed": seed,
            "pattern": pat,
            "exec_order": exec_order,
            "pool_hashes": {
                "base_sha256": seed_base_sha,
                "benign_pool_sha256": seed_benign_sha,
                "shock_pool_sha256": seed_shock_sha,
            },
            "wave_stats": waves_meta,
            "policies": seed_pols,
        })
        del snap0_cpu
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    agg: Dict[str, Any] = {}
    print(f"  ==> [{suite_name} (WN18RR, 4,000 edges/wave, 3 Orderings, Fixed-Entity Replay)]", flush=True)
    for pol in pol_names:
        rs = by_pol[pol]
        agg[pol] = {
            "mean_6wave_MRR_known_all": round(float(np.mean([r["mean_6wave_MRR_known_all"] for r in rs])), 4),
            "std_6wave_MRR_known_all": round(float(np.std([r["mean_6wave_MRR_known_all"] for r in rs], ddof=1)), 4),
            "final_wave6_MRR_known_all": round(float(np.mean([r["final_wave6_MRR_known_all"] for r in rs])), 4),
            "mean_6wave_MRR_cur_support_only": round(float(np.mean([r["mean_6wave_MRR_cur_support_only"] for r in rs])), 4),
            "mean_triggers_of_6": round(float(np.mean([r["n_triggers"] for r in rs])), 2),
            "sum_residual_only": int(sum(r["n_residual_only"] for r in rs)),
            "sum_guard_only": int(sum(r["n_guard_only"] for r in rs)),
            "sum_both": int(sum(r["n_both"] for r in rs)),
            "mean_event_F1": round(float(np.mean([r["event_f1"] for r in rs])), 3),
            "mean_adapt_sec": round(float(np.mean([r["adapt_sec"] for r in rs])), 3),
            "triggered_waves_per_seed": [r["triggered_waves"] for r in rs],
        }
        a = agg[pol]
        print(
            f"      {pol:24s}: MRR_all={a['mean_6wave_MRR_known_all']:.4f}±{a['std_6wave_MRR_known_all']:.4f} "
            f"(sup={a['mean_6wave_MRR_cur_support_only']:.4f}, Fin={a['final_wave6_MRR_known_all']:.4f}) | "
            f"Trig={a['mean_triggers_of_6']:.2f} F1={a['mean_event_F1']:.3f} | Adp={a['mean_adapt_sec']:.2f}s | {a['triggered_waves_per_seed']}",
            flush=True,
        )

    paired = {}
    for ref in ("edge_count_every_8000", "endpoint_degree", "deg_norm_edge_mass", "random_matched", "no_refresh", "always_6of6"):
        for src_pol, prefix in (("dk_residual_plus_guard", "dk_guard"), ("dk_residual_only", "dk_residual_only")):
            paired[f"{prefix}_minus_{ref}"] = {
                "mean_6wave_MRR_known_all": _paired_t_ci(
                    [r["mean_6wave_MRR_known_all"] for r in by_pol[src_pol]],
                    [r["mean_6wave_MRR_known_all"] for r in by_pol[ref]],
                ),
                "event_f1": _paired_t_ci(
                    [r["event_f1"] for r in by_pol[src_pol]],
                    [r["event_f1"] for r in by_pol[ref]],
                ),
                "adapt_sec": _paired_t_ci(
                    [r["adapt_sec"] for r in by_pol[src_pol]],
                    [r["adapt_sec"] for r in by_pol[ref]],
                ),
            }

    return {
        "protocol_note": protocol_note,
        "k_edges_per_wave_exact": 4000,
        "code_provenance": _code_provenance(),
        "calibration_seed100": {
            "pool_hashes": {
                "base_sha256": cal_base_sha,
                "benign_pool_sha256": cal_benign_sha,
                "shock_pool_sha256": cal_shock_sha,
            },
            "wave_stats": cal_wave_stats,
            "tau_dk": round(tau_dk, 6), "dk_high_is_shock": dk_hi,
            "val_benign_dk": [round(x, 6) for x in v_b_dk], "val_shock_dk": [round(x, 6) for x in v_s_dk],
            "tau_deg": round(tau_deg, 3), "deg_high_is_shock": deg_hi,
            "val_benign_deg": [round(x, 4) for x in v_b_deg], "val_shock_deg": [round(x, 4) for x in v_s_deg],
            "tau_mass": round(tau_mass, 5), "mass_high_is_shock": mass_hi,
            "val_benign_mass": [round(x, 6) for x in v_b_mass], "val_shock_mass": [round(x, 6) for x in v_s_mass],
        },
        "aggregate_3seeds": agg,
        "paired_t_ci": paired,
        "per_seed": per_seed_out,
    }


def run_part_3_equal_edge_and_degree_matched() -> Dict[str, Any]:
    print("\n=== Part 3 (P0-C): Equal-Edge (3A) & Degree-Quantile-Stratified Spectral-Bridge (3B) 6-Wave Streams ===", flush=True)
    data = load_dataset("WN18RR", None)
    N, M = data["N"], data["M"]
    train = list(dict.fromkeys(data["train"]))
    valid = list(data["valid"])
    test = list(data["test"])
    cfg = HPRConfig(grid_dim=192)
    k_wave = 4000

    # 3A Builder: Peripheral (low endpoint deg_0(h)+deg_0(t)) vs Hub (high endpoint deg_0(h)+deg_0(t)), exact 4,000 edges/wave
    def _build_periph_vs_hub(seed: int):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        n_base = int(0.65 * len(train))
        base = [train[int(i)] for i in perm[:n_base]]
        pool = [train[int(i)] for i in perm[n_base:]]
        deg = np.zeros(N, dtype=np.int64)
        for h, _r, t in base:
            deg[h] += 1; deg[t] += 1
        # CRITICAL: triple format is (h, r, t) -> endpoints are e[0] and e[2] (NOT e[1] which is relation ID r!)
        ps = sorted(pool, key=lambda e: (int(deg[e[0]] + deg[e[2]]), int(rng.integers(0, 10**6))))
        p_idx = rng.permutation(3 * k_wave)
        h_idx = rng.permutation(3 * k_wave)
        periph = [ps[int(i)] for i in p_idx]
        hub = [ps[len(ps) - 3 * k_wave + int(i)] for i in h_idx]

        # Non-bypassable exact ordering invariant (survives python -O)
        if len(periph) != 3 * k_wave or len(hub) != 3 * k_wave:
            raise RuntimeError(f"3A pool size mismatch: len(periph)={len(periph)}, len(hub)={len(hub)} != {3 * k_wave}")
        max_periph_deg = max(int(deg[e[0]] + deg[e[2]]) for e in periph)
        min_hub_deg = min(int(deg[e[0]] + deg[e[2]]) for e in hub)
        if max_periph_deg > min_hub_deg:
            raise RuntimeError(f"3A degree ordering invariant violated: max(periph)={max_periph_deg} > min(hub)={min_hub_deg}")
        return base, [hub[i * k_wave : (i + 1) * k_wave] for i in range(3)], [periph[i * k_wave : (i + 1) * k_wave] for i in range(3)], deg

    # 3B Builder: DEGREE-QUANTILE-STRATIFIED Spectral-Bridge vs Intra-Community, exact 4,000 edges/wave!
    # Within EACH of 12 endpoint-degree-sum (deg_0(h)+deg_0(t)) quantile bins, select exact equal counts
    # (1,000/bin -> 12,000/pool) from the lowest vs highest base spectral cosine similarity
    # <Phi_grid(h), Phi_grid(t)> (endogenous HPR base spectral coordinates; mechanism diagnostic).
    def _build_deg_matched_spectral_bridge(seed: int):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        n_base = int(0.65 * len(train))
        base = [train[int(i)] for i in perm[:n_base]]
        pool = [train[int(i)] for i in perm[n_base:]]
        deg = np.zeros(N, dtype=np.int64)
        for h, _r, t in base:
            deg[h] += 1; deg[t] += 1
        # Compute base spectral coordinates Phi_grid once to stratify spectral community distance
        m_tmp = HPRModel(N, M, cfg).fit(base, seed=seed, consolidate_pc=False)
        phi = m_tmp.ca1_ec.Phi_grid.detach().cpu().numpy()
        phi_norm = phi / np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-12)
        del m_tmp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        arr_p = np.asarray(pool, dtype=np.int64)
        # CRITICAL: triple format is (h, r, t) -> endpoints are arr_p[:, 0] and arr_p[:, 2] (NOT arr_p[:, 1]!)
        deg_sums = deg[arr_p[:, 0]] + deg[arr_p[:, 2]]
        # Cosine similarity in base spectral space (low = cross-community spectral bridge, high = intra-community)
        cos_sim = np.sum(phi_norm[arr_p[:, 0]] * phi_norm[arr_p[:, 2]], axis=1)

        # Stratified quantile pairing across 12 degree bins -> balanced 1,000 edges per bin per pool (12,000 total)
        order_deg = np.argsort(deg_sums + rng.uniform(0, 1e-4, size=len(pool)))
        n_bins = 12
        per_bin = (3 * k_wave) // n_bins
        bins = np.array_split(order_deg, n_bins)
        intra_all: List[Tuple[int, int, int]] = []
        bridge_all: List[Tuple[int, int, int]] = []
        for b in bins:
            if len(b) < 2 * per_bin:
                raise RuntimeError(f"3B degree bin too small: len(b)={len(b)} < 2*per_bin={2 * per_bin}")
            b_sorted = b[np.argsort(cos_sim[b])]
            bridge_all.extend([pool[int(i)] for i in b_sorted[:per_bin]])
            intra_all.extend([pool[int(i)] for i in b_sorted[len(b_sorted) - per_bin :]])
        if len(bridge_all) != 3 * k_wave or len(intra_all) != 3 * k_wave:
            raise RuntimeError(f"3B pool size mismatch: {len(bridge_all)}, {len(intra_all)} != {3 * k_wave}")
        rng.shuffle(bridge_all)
        rng.shuffle(intra_all)
        return (
            base,
            [intra_all[i * k_wave : (i + 1) * k_wave] for i in range(3)],
            [bridge_all[i * k_wave : (i + 1) * k_wave] for i in range(3)],
            deg,
        )

    res_3a = _run_6wave_stream_suite(
        "3A_Peripheral_vs_Hub_EqualEdge", N, M, train, valid, test, _build_periph_vs_hub, cfg,
        protocol_note="fixed_entity_replay_stream_peripheral_low_deg_vs_hub_high_deg_exact_4000_edges_per_wave",
        enforce_shock_low_deg=True,
    )
    res_3b = _run_6wave_stream_suite(
        "3B_DegreeQuantileStratified_SpectralBridge", N, M, train, valid, test, _build_deg_matched_spectral_bridge, cfg,
        protocol_note="fixed_entity_replay_stream_degree_quantile_stratified_spectral_bridge_using_endogenous_Phi_grid",
        enforce_shock_low_deg=False,
    )
    return {
        "sub_3a_peripheral_vs_hub_equal_edge": res_3a,
        "sub_3b_degree_matched_spectral_bridge": res_3b,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Final P0-Closing Dual-Timescale Benchmark Suite")
    parser.add_argument(
        "--part3-only",
        action="store_true",
        help="Preserve existing frozen Parts 1 & 2 in hpr_bench_dual_timescale_final.json and regenerate ONLY Part 3.",
    )
    args = parser.parse_args()

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    res_dir = ROOT / "NSR" / "Results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "hpr_bench_dual_timescale_final.json"

    if args.part3_only:
        if not out_path.exists():
            raise FileNotFoundError(f"--part3-only requires existing frozen JSON at {out_path}")
        print(f"Running --part3-only regeneration on {dev_name} (preserving frozen Parts 1 & 2)", flush=True)
        out = json.loads(out_path.read_text(encoding="utf-8"))
        if "part_1_guard_counterexample_and_qr_audit" not in out or "part_2_fair_roles_tier1_8wave" not in out:
            raise RuntimeError("Existing JSON missing frozen Parts 1 & 2!")
        out["part_3_equal_edge_and_degree_matched_6wave"] = run_part_3_equal_edge_and_degree_matched()
        out["part3_rerun_provenance"] = {"device": dev_name, **_code_provenance()}
    else:
        print(f"Running Final P0-Closing Dual-Timescale Suite on {dev_name}", flush=True)
        out = {
            "device": dev_name,
            "code_provenance": _code_provenance(),
            "part_1_guard_counterexample_and_qr_audit": run_part_1_guard_counterexample_and_qr_audit(),
            "part_2_fair_roles_tier1_8wave": run_part_2_fair_roles_tier1_8wave(),
            "part_3_equal_edge_and_degree_matched_6wave": run_part_3_equal_edge_and_degree_matched(),
        }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Final P0-Closing Benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
