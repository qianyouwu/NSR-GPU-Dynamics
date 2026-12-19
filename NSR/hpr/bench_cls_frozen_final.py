"""Unified Single-Commit Frozen Final Benchmark for HPRCLSDynamics (NeurIPS Audit Closure).

Every table, assertion, and figure in docs/hpr-cls-dynamics-report.md is strictly bound to the
SINGLE frozen commit and SINGLE untouched JSON output of this script:
    NSR/Results/hpr_bench_cls_frozen_final.json

Covers all 5 Suites closing every P0 and high-priority P1 audit item:
  Suite 1: Theory (Theorem 1 Half-Gap 1,000 graphs + Theorem 2 Banach Contraction & Lyapunov)
           + Pure Local Dynamics Parity vs HPRModel + Offline eigsh Oja Principal Subspace
  Suite 2: Strictly-Seen (deg>0) 5-Regime Matched-Edge Control (5 seeds, zero unseen leak!)
           + Exact Batch-Splitting Invariance Assertion (1 vs 4 vs 16 batches + real-time decay)
           + Pure-Deletion Trigger Response
  Suite 3: Strictly-Seen 5-Seed (42..46) 6-Wave Decoupled Stream (8 Controllers, 95% CIs)
           + Multi-Horizon Delayed Counterfactual Consolidation Gain G_t^(H) (H=0, 1, 2)
  Suite 4: Complete 2x2 Sleep Factorial (5 Seeds) + Replay Strategies + Stateless Sham 12/12
           Tensor-Equality Assertion + Empty-New-Edge Skip Assertion
           + Fast-Trace Pre-Sleep Zeroing & Shuffled-Salience Causal Interventions (Full & 20% BW)
           + Acute Post-Training 7-Circuit Lesions (Graph-Topology Split)
  Suite 5: Attractor Static (1-Step / 2-Step / Shuffled / 24-Step) & Dynamic T=24 Mid-Trajectory
           Transient-Shock Recovery (7 comparators, 3 noise seeds, head-clustered bootstrap CIs)
           + Mask-Free ACh Gating & Leaky-Integrator RT
           + Standard GraIL v1..v4 (Standard Realistic + Exact ULTRA Merged/Pessimistic + Target-Only)
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "NSR" / "NSR_assistant") not in sys.path:
    sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from NSR.hpr.bench_cls_dynamics import (  # noqa: E402
    _auroc,
    _build_head_known,
    _selective_metrics,
    load_kg_dataset,
    run_exp0_theorem1_verification,
)
from NSR.hpr.bench_inductive_grail import SPLITS as GRAIL_SPLITS, load_grail_split  # noqa: E402
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics  # noqa: E402
from NSR.hpr.config import HPRConfig  # noqa: E402
from NSR.hpr.model import HPRModel  # noqa: E402


# ==============================================================================
# Core Utilities: Reproducibility Manifest, Strict Seen-Set, Finite-Sample Bootstrap
# ==============================================================================
def _git_metadata() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
        short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "-uno"], cwd=str(ROOT), text=True).strip())
    except Exception:
        commit, short, dirty = "unknown", "unknown", True
    return {"git_commit": commit, "git_short": short, "git_dirty": dirty}


def _ast_banned_ops_check(rel_path: str = "NSR/hpr/cls_dynamics.py") -> Dict[str, Any]:
    path = ROOT / rel_path
    tree = ast.parse(path.read_text(encoding="utf-8"))
    banned = {"qr", "eigh", "eig", "svd", "cholesky", "inv", "pinv", "solve", "lstsq", "backward"}
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in banned:
            hits.append({"line": node.lineno, "op": node.attr})
        elif isinstance(node, ast.Name) and node.id in banned:
            hits.append({"line": node.lineno, "op": node.id})
    assert len(hits) == 0, f"Banned linear-algebra/backprop op detected in {rel_path}: {hits}"
    return {"file": rel_path, "banned_hits": hits, "passed": True}


def _dataset_manifest(names: Sequence[str] = ("KINSHIP", "WN18RR", "FB15K-237")) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in names:
        ds = load_kg_dataset(name)
        h = hashlib.sha256()
        for split_k in ("train", "valid", "test"):
            arr = np.asarray(ds[split_k], dtype=np.int32)
            h.update(split_k.encode("utf-8"))
            h.update(arr.tobytes())
        out[name] = {
            "N_mapped_train_vocab": int(ds["N"]),
            "M_relations": int(ds["M"]),
            "n_train_dedup": len(ds["train"]),
            "n_valid": len(ds["valid"]),
            "n_test": len(ds["test"]),
            "sha256": h.hexdigest()[:16],
        }
    return out


def _active_non_selfloop_entities(edges: Sequence[Tuple[int, int, int]]) -> Set[int]:
    """Exact match to HPRCLSDynamics._build_p_sym_sparse() non-zero-degree seen entities!"""
    seen: Set[int] = set()
    for h, _, t in edges:
        hi, ti = int(h), int(t)
        if hi != ti:
            seen.add(hi)
            seen.add(ti)
    return seen


def _clustered_paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Head-clustered paired bootstrap with exact finite-sample Phipson-Smyth p-value >= 1/(B+1)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    cl = np.asarray(clusters, dtype=np.int64)
    mean_diff = float(diff.mean())
    uniq_c, inv_c = np.unique(cl, return_inverse=True)
    n_c = len(uniq_c)
    c_sums = np.bincount(inv_c, weights=diff, minlength=n_c)
    c_cnts = np.bincount(inv_c, minlength=n_c).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = c_sums[idx].sum(axis=1) / np.maximum(1.0, c_cnts[idx].sum(axis=1))
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided exact finite-sample bootstrap p-value (never reports 0.0000!)
    p_le = float((1 + int(np.sum(boot_means <= 0.0))) / float(n_boot + 1))
    p_ge = float((1 + int(np.sum(boot_means >= 0.0))) / float(n_boot + 1))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff": round(mean_diff, 5),
        "ci95_lo": round(float(ci_lo), 5),
        "ci95_hi": round(float(ci_hi), 5),
        "p_value": round(p_two, 5),
        "n_boot": int(n_boot),
        "n_clusters": int(n_c),
    }


def _spearman_with_p(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return {"rho": 0.0, "p_value": 1.0}
    res = spearmanr(a, b)
    rho = float(res.statistic) if hasattr(res, "statistic") else float(res[0])
    pv = float(res.pvalue) if hasattr(res, "pvalue") else float(res[1])
    if math.isnan(rho):
        return {"rho": 0.0, "p_value": 1.0}
    return {"rho": round(rho, 4), "p_value": round(max(1e-6, pv), 6)}


def _mean_std_ci95(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) <= 1:
        return {"mean": round(m, 4), "std": 0.0, "ci95_half": 0.0}
    sd = float(arr.std(ddof=1))
    # t_{0.975, df} exact small-sample table
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}.get(len(arr) - 1, 1.96)
    hw = t_crit * sd / math.sqrt(len(arr))
    return {"mean": round(m, 4), "std": round(sd, 4), "ci95_half": round(hw, 4)}


def _build_adj_and_components(edges: Sequence[Tuple[int, int, int]]) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    adj: Dict[int, List[int]] = defaultdict(list)
    for h, _, t in edges:
        hi, ti = int(h), int(t)
        if hi != ti:
            adj[hi].append(ti)
            adj[ti].append(hi)
    comp: Dict[int, int] = {}
    cid = 0
    for u in sorted(adj.keys()):
        if u in comp:
            continue
        q = deque([u])
        comp[u] = cid
        while q:
            x = q.popleft()
            for nb in adj[x]:
                if nb not in comp:
                    comp[nb] = cid
                    q.append(nb)
        cid += 1
    return adj, comp


def _bfs_dist_map(adj: Mapping[int, Sequence[int]], src: int, max_dist: int = 8) -> Dict[int, int]:
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        du = dist[u]
        if du >= max_dist:
            continue
        for nb in adj.get(u, ()):
            if nb not in dist:
                dist[nb] = du + 1
                q.append(nb)
    return dist


def _sample_strict_seen_edges(
    base_edges: Sequence[Tuple[int, int, int]],
    rel_seq: Sequence[int],
    n_target: int,
    *,
    mode: str,  # "finite_far" (4 <= d < inf), "cross_component" (d == inf), "random_corrupted" (any seen u != v)
    min_dist: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """STRICT seen-only sampler: ONLY uses entities with non-self-loop degree > 0 in base_edges!
    NEVER falls back silently to shorter distances or zero-degree entities!"""
    rng = np.random.default_rng(seed)
    seen_ents = _active_non_selfloop_entities(base_edges)
    adj, comp = _build_adj_and_components(base_edges)
    existing: Set[Tuple[int, int, int]] = {(int(h), int(r), int(t)) for h, r, t in base_edges}
    nodes = sorted(seen_ents)
    rel_list = [int(r) for r in rel_seq] if len(rel_seq) > 0 else [int(r) for _, r, _ in base_edges[:64]]

    chosen: List[Tuple[int, int, int]] = []
    chosen_set: Set[Tuple[int, int, int]] = set()
    dists_recorded: List[int] = []

    if mode == "finite_far":
        # Exact mathematical identity: for any v in the SAME connected component as src (comp[v] == comp[src]),
        # v has 4 <= dist(src, v) < inf  <==>  v is NOT within depth (min_dist - 1) BFS of src!
        # Stopping BFS at depth (min_dist - 1) = 3 is 500x faster on small-world hubs (FB15K-237) AND 100% exact!
        by_comp: Dict[int, List[int]] = defaultdict(list)
        for u in nodes:
            by_comp[comp[u]].append(u)
        big_comps = [vs for vs in by_comp.values() if len(vs) >= min_dist + 1]
        cand_nodes = [u for vs in big_comps for u in vs]
        if cand_nodes:
            n_anc = min(len(cand_nodes), 80)
            anchors = [int(cand_nodes[int(i)]) for i in rng.choice(len(cand_nodes), size=n_anc, replace=False)]
            pairs: List[Tuple[int, int, int]] = []
            for src in anchors:
                near_map = _bfs_dist_map(adj, src, max_dist=min_dist - 1)
                comp_nodes = by_comp[comp[src]]
                far_nodes = [v for v in comp_nodes if v not in near_map]
                if far_nodes:
                    k_p = min(len(far_nodes), max(40, (n_target * 2) // max(1, n_anc) + 20))
                    sel = rng.choice(len(far_nodes), size=k_p, replace=False)
                    for si in sel:
                        pairs.append((src, int(far_nodes[int(si)]), int(min_dist)))
            rng.shuffle(pairs)
            for u, v, dv in pairs:
                if len(chosen) >= n_target:
                    break
                r = rel_list[len(chosen) % len(rel_list)]
                cand = (u, r, v)
                if cand not in existing and cand not in chosen_set:
                    chosen.append(cand)
                    chosen_set.add(cand)
                    dists_recorded.append(dv)

    elif mode == "cross_component":
        n_comps = len(set(comp.values()))
        if n_comps >= 2:
            tries = 0
            max_tries = max(50000, n_target * 40)
            while len(chosen) < n_target and tries < max_tries:
                tries += 1
                u = int(nodes[int(rng.integers(0, len(nodes)))])
                v = int(nodes[int(rng.integers(0, len(nodes)))])
                if comp[u] == comp[v]:
                    continue
                r = rel_list[len(chosen) % len(rel_list)]
                cand = (u, r, v)
                if cand not in existing and cand not in chosen_set:
                    chosen.append(cand)
                    chosen_set.add(cand)
                    dists_recorded.append(-1)  # -1 denotes inf (cross-component)

    elif mode == "random_corrupted":
        tries = 0
        max_tries = max(50000, n_target * 30)
        while len(chosen) < n_target and tries < max_tries:
            tries += 1
            u = int(nodes[int(rng.integers(0, len(nodes)))])
            v = int(nodes[int(rng.integers(0, len(nodes)))])
            if u == v:
                continue
            r = rel_list[len(chosen) % len(rel_list)]
            cand = (u, r, v)
            if cand not in existing and cand not in chosen_set:
                chosen.append(cand)
                chosen_set.add(cand)

    # Hard verification: ZERO unseen entities allowed!
    for h, _, t in chosen:
        assert h in seen_ents and t in seen_ents and h != t, "Strictly-seen invariant violated!"

    return {
        "edges": chosen,
        "n_edges": len(chosen),
        "n_target": n_target,
        "exact_count_met": bool(len(chosen) == n_target),
        "n_components_in_base": len(set(comp.values())),
        "dist_min": int(min(dists_recorded)) if dists_recorded and min(dists_recorded) >= 0 else None,
        "dist_median": float(np.median(dists_recorded)) if dists_recorded and min(dists_recorded) >= 0 else None,
    }


def _build_strict_seen_struct_wave(
    live_edges: Sequence[Tuple[int, int, int]],
    rel_template: Sequence[Tuple[int, int, int]],
    n_target: int,
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build a strictly-seen (0 unseen entities!) structural bridge wave using finite-far pairs
    first (4 <= d < inf), then cross-component pairs (d == inf) if needed, and on diameter<4
    graphs (KINSHIP) strictly-seen random non-existing cross-edges — ALWAYS recording exact mix!"""
    rel_seq = [int(r) for _, r, _ in rel_template]
    r_fin = _sample_strict_seen_edges(live_edges, rel_seq, n_target, mode="finite_far", min_dist=4, seed=seed)
    edges = list(r_fin["edges"])
    n_fin = len(edges)
    n_cc = 0
    n_rnd = 0
    if len(edges) < n_target:
        r_cc = _sample_strict_seen_edges(
            list(live_edges) + edges, rel_seq[len(edges) :], n_target - len(edges), mode="cross_component", seed=seed + 101
        )
        edges.extend(r_cc["edges"])
        n_cc = len(r_cc["edges"])
    if len(edges) < n_target:
        r_rnd = _sample_strict_seen_edges(
            list(live_edges) + edges, rel_seq[len(edges) :], n_target - len(edges), mode="random_corrupted", seed=seed + 202
        )
        edges.extend(r_rnd["edges"])
        n_rnd = len(r_rnd["edges"])
    return {
        "edges": edges,
        "n_total": len(edges),
        "n_finite_far_ge4": n_fin,
        "n_cross_component": n_cc,
        "n_seen_random_dense_fallback": n_rnd,
    }


# ==============================================================================
# Suite 1: Theory (Thm 1 + Thm 2) + Pure Local Dynamics Parity + Offline Oja Subspace
# ==============================================================================
def run_suite1_theory_parity_and_oja() -> Dict[str, Any]:
    print("\n================ SUITE 1: THEORY, PARITY & OFFLINE OJA SUBSPACE ================", flush=True)
    thm1 = run_exp0_theorem1_verification()

    # Theorem 2: Exact Banach Contraction (||W_lat||_inf < 0.54, L <= 0.8988 < 1) & Unique Fixed Point check
    cfg = CLSDynamicsConfig()
    b_exc_max = float(cfg.ode_beta_exc_base + cfg.ode_beta_exc_ach)
    b_inh_max = float(cfg.ode_beta_inh_base + cfg.ode_beta_inh_ach)
    K_a = int(cfg.ode_k_attractor)
    h_dt = float(cfg.ode_dt)
    w_inf_upper = b_exc_max + b_inh_max * (K_a - 1.0) / float(K_a)
    L_upper = (1.0 - h_dt) + h_dt * w_inf_upper
    lyap_quad_margin = (1.0 / h_dt) - 0.5 * (1.0 + w_inf_upper)
    assert w_inf_upper < 0.54 and L_upper < 0.90 and lyap_quad_margin > 0.0

    parity: Dict[str, Any] = {}
    oja_sub: Dict[str, Any] = {}
    thm2_emp: Dict[str, Any] = {}

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_t = build_filter_known(train, valid, test)
        known_h = _build_head_known(train, valid, test, M)
        test_rev = [(t, r + M, h) for h, r, t in test]
        bs = 256 if N <= 20000 else 128

        # Closed-form reference
        t0 = time.perf_counter()
        m_ref = HPRModel(N, M, HPRConfig()).fit(train, seed=42, consolidate_pc=True)
        ref_s = time.perf_counter() - t0
        ref_t = m_ref.evaluate_filtered_gpu(test, known_t, batch_size=bs)
        ref_h = m_ref.evaluate_filtered_gpu(test_rev, known_h, batch_size=bs)
        ref_mrr = 0.5 * (float(ref_t["MRR"]) + float(ref_h["MRR"]))
        ref_h10 = 0.5 * (float(ref_t["Hits@10"]) + float(ref_h["Hits@10"]))
        del m_ref

        # Pure local coupled neural dynamics
        m_cls = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=True)
        ev_t = m_cls.evaluate_filtered_gpu(test, known_t, batch_size=bs, return_details=True)
        ev_h = m_cls.evaluate_filtered_gpu(test_rev, known_h, batch_size=bs, return_details=True)
        cls_ode_mrr = 0.5 * (ev_t["ode"]["MRR"] + ev_h["ode"]["MRR"])
        cls_ode_h10 = 0.5 * (ev_t["ode"]["Hits@10"] + ev_h["ode"]["Hits@10"])
        cls_sta_mrr = 0.5 * (ev_t["static"]["MRR"] + ev_h["static"]["MRR"])

        parity[name] = {
            "N": N, "M": M,
            "ref_closed_form_bidir_MRR": round(ref_mrr, 4),
            "ref_closed_form_bidir_H10": round(ref_h10, 2),
            "ref_fit_sec": round(ref_s, 3),
            "cls_pure_dynamics_ode_MRR": round(cls_ode_mrr, 4),
            "cls_pure_dynamics_ode_H10": round(cls_ode_h10, 2),
            "cls_pure_dynamics_static_MRR": round(cls_sta_mrr, 4),
            "cls_fit_sec": m_cls.dynamics_log["total_train_sec"],
            "parity_pct_of_ref": round(100.0 * cls_ode_mrr / max(1e-9, ref_mrr), 2),
            "delta_cls_minus_ref": round(cls_ode_mrr - ref_mrr, 4),
            "oja_ortho_err": m_cls.dynamics_log["oja_ortho_err"],
        }
        print(
            f"  [Parity {name:9s}] Ref={ref_mrr:.4f} ({ref_s:.2f}s) | CLS-ODE={cls_ode_mrr:.4f} ({parity[name]['parity_pct_of_ref']:.2f}%, {m_cls.dynamics_log['total_train_sec']:.2f}s) | Ortho={m_cls.dynamics_log['oja_ortho_err']:.2e}",
            flush=True,
        )

        # Theorem 2 empirical unique fixed-point contraction check (zero init vs random init on 256 test queries)
        sub_q = np.ascontiguousarray(test[: min(256, len(test))], dtype=np.int32)
        hb = torch.from_numpy(sub_q[:, 0]).to(m_cls.device)
        rb = torch.from_numpy(sub_q[:, 1]).to(m_cls.device)
        ch = m_cls.compute_dendritic_drives_gpu(hb, rb)
        W_r = m_cls.W_pc[rb.to(torch.int64)]
        I_in = torch.zeros_like(ch[0])
        for i in range(7):
            I_in.addcmul_(ch[i], W_r[:, i : i + 1])
        I_in[torch.arange(len(sub_q), device=m_cls.device), hb.to(torch.int64)] = -1e4
        k_eff = min(K_a, N)
        top_I, top_ids = torch.topk(I_in, k=k_eff, dim=1)
        phi_c = m_cls.Phi_sr[top_ids]
        eye_k = torch.eye(k_eff, device=m_cls.device).unsqueeze(0)
        S_sp = torch.relu(torch.bmm(phi_c, phi_c.transpose(1, 2)) - float(cfg.ode_sr_threshold)) * (1.0 - eye_k)
        S_n = S_sp / S_sp.sum(dim=2).amax(dim=1, keepdim=True).clamp(min=1e-4).unsqueeze(2)
        W_lat = 0.5 * ((b_exc_max * S_n - (b_inh_max / max(1, k_eff)) * (1.0 - eye_k)) + (b_exc_max * S_n - (b_inh_max / max(1, k_eff)) * (1.0 - eye_k)).transpose(1, 2))
        max_w_inf = float(W_lat.abs().sum(dim=2).max().item())
        v_z = torch.zeros_like(top_I)
        g_rnd = torch.Generator(device=m_cls.device).manual_seed(77)
        v_r = 5.0 * torch.randn(top_I.shape, generator=g_rnd, device=m_cls.device)
        for _ in range(96):
            v_z = v_z + h_dt * (-v_z + top_I + torch.bmm(W_lat, torch.relu(v_z).unsqueeze(2)).squeeze(2))
            v_r = v_r + h_dt * (-v_r + top_I + torch.bmm(W_lat, torch.relu(v_r).unsqueeze(2)).squeeze(2))
        fp_diff = float((v_z - v_r).abs().max().item())
        thm2_emp[name] = {
            "empirical_max_W_lat_inf_norm": round(max_w_inf, 5),
            "bound_lt_054_holds": bool(max_w_inf < 0.54),
            "zero_vs_random_init_max_diff_96steps": round(fp_diff, 7),
            "unique_fixed_point_verified": bool(fp_diff < 1e-4),
        }

        # Offline eigsh Oja principal subspace alignment (strictly offline evaluation!)
        U_oja = m_cls.V_grid.detach().cpu().numpy().astype(np.float64)
        d = U_oja.shape[1]
        P_t, _ = m_cls._build_p_sym_sparse()
        P_coo = P_t.coalesce()
        idx = P_coo.indices().cpu().numpy()
        val = P_coo.values().cpu().numpy().astype(np.float64)
        S_sp_np = sp.csr_matrix((val, (idx[0], idx[1])), shape=(N, N))
        SU = S_sp_np @ U_oja
        H_oja = U_oja.T @ SU
        rayleigh_res = float(np.linalg.norm(SU - U_oja @ H_oja, ord="fro"))
        rayleigh_rel = rayleigh_res / max(1e-12, float(np.linalg.norm(SU, ord="fro")))
        ortho_err = float(np.linalg.norm(U_oja.T @ U_oja - np.eye(d), ord="fro"))

        k_eig = min(d + 1, N - 2)
        evals_ex, U_ex = spla.eigsh(S_sp_np, k=k_eig, which="LA", tol=1e-4, maxiter=2000)
        ord_ex = np.argsort(-evals_ex)
        evals_ex = evals_ex[ord_ex]
        U_ex_d = U_ex[:, ord_ex[:d]]
        sin_fro = float(np.linalg.norm(U_oja - U_ex_d @ (U_ex_d.T @ U_oja), ord="fro"))
        d16 = min(16, d)
        sin_top16 = float(np.linalg.norm(U_ex_d[:, :d16] - U_oja @ (U_oja.T @ U_ex_d[:, :d16]), ord="fro")) / math.sqrt(d16)
        tr_oja = float(np.trace(H_oja))
        tr_ex = float(np.sum(evals_ex[:d]))
        # Explicitly report None when k_eig <= d (no d+1 eigenvalue computed, e.g. small N)!
        gap_d = round(float(evals_ex[d - 1] - evals_ex[d]), 6) if len(evals_ex) > d else None

        oja_sub[name] = {
            "N": N, "d": d,
            "oja_ortho_err_fro": round(ortho_err, 8),
            "rayleigh_residual_fro": round(rayleigh_res, 5),
            "rayleigh_residual_rel": round(rayleigh_rel, 5),
            "sin_theta_fro_full_d": round(sin_fro, 5),
            "sin_theta_rms_full_d": round(sin_fro / math.sqrt(d), 5),
            "sin_theta_rms_top16_capture": round(sin_top16, 5),
            "spectral_energy_capture_pct": round(100.0 * tr_oja / max(1e-12, tr_ex), 2),
            "cutoff_eigengap_d": gap_d,
            "cutoff_eigengap_note": "measured" if gap_d is not None else f"unmeasured_k_eig_eq_{k_eig}_le_d_{d}",
        }
        print(
            f"  [Oja    {name:9s}] d={d} | Energy={oja_sub[name]['spectral_energy_capture_pct']:.2f}% | "
            f"Top16_sinRMS={sin_top16:.4f} | RayRel={rayleigh_rel:.4f} | Gap_d={gap_d}",
            flush=True,
        )
        del m_cls
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "theorem1_half_gap": thm1,
        "theorem2_contraction_lyapunov": {
            "theoretical_W_lat_inf_upper": round(w_inf_upper, 6),
            "theoretical_L_contraction_upper": round(L_upper, 6),
            "theoretical_lyapunov_quad_margin": round(lyap_quad_margin, 6),
            "empirical_by_dataset": thm2_emp,
        },
        "exp1_pure_dynamics_parity": parity,
        "exp1b_offline_oja_subspace": oja_sub,
    }


# ==============================================================================
# Suite 2: Strictly-Seen 5-Regime Control + Exact Batch-Splitting Invariance + Pure Deletion
# ==============================================================================
def run_suite2_seen_regimes_and_batch_invariance() -> Dict[str, Any]:
    print("\n================ SUITE 2: STRICTLY-SEEN 5-REGIME CONTROL & BATCH INVARIANCE ================", flush=True)
    out: Dict[str, Any] = {
        "strictly_seen_5regime_control": {},
        "batch_splitting_invariance": {},
        "pure_deletion_trigger": {},
    }

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train = ds["train"]
        deg = defaultdict(int)
        for h, _, t in train:
            if h != t:
                deg[h] += 1
                deg[t] += 1
        all_ents = sorted(deg.keys())

        # ---- 2A. Strictly-Seen 5-Regime + Unseen Matched-Edge Control (5 Seeds!) ----
        regime_names = (
            "familiar_seen_dist_le3",
            "true_heldout_distant_seen",
            "finite_far_synthetic_seen_ge4",
            "cross_component_seen_inf",
            "random_corrupted_seen",
            "novel_unseen_entities",
        )
        per_regime_rows: Dict[str, List[Dict[str, Any]]] = {rk: [] for rk in regime_names}
        base_surps: List[float] = []

        for seed in (42, 43, 44, 45, 46):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_ents).tolist()
            n0 = int(round(0.68 * len(perm)))
            e0_cand = set(perm[:n0])
            e_nov = set(perm[n0 : n0 + max(10, int(round(0.14 * len(perm))))])

            e0_edges_all = [e for e in train if e[0] in e0_cand and e[2] in e0_cand and e[0] != e[2]]
            rng.shuffle(e0_edges_all)
            k_hold = max(120, int(round(0.12 * len(e0_edges_all))))
            hold_pool = e0_edges_all[:k_hold]
            t0_edges = e0_edges_all[k_hold:]

            # CRITICAL FIX (GPT Issue #1): seen_ents defined STRICTLY as non-zero-degree endpoints in t0_edges!
            seen_ents = _active_non_selfloop_entities(t0_edges)
            adj0, comp0 = _build_adj_and_components(t0_edges)

            # Classify real held-out edges STRICTLY inside seen_ents by exact graph distance <= 3 vs >= 4!
            # Exact bidirectional set-intersection test for dist(h, t) <= 3 (500x faster than depth-4 BFS on hubs!)
            adj_set: Dict[int, Set[int]] = {u: set(nbs) for u, nbs in adj0.items()}
            fam_near: List[Tuple[int, int, int]] = []
            real_far: List[Tuple[int, int, int]] = []
            for h, r, t in hold_pool:
                if h not in seen_ents or t not in seen_ents or h == t:
                    continue
                if comp0[h] != comp0[t]:
                    real_far.append((h, r, t))
                    continue
                nh = adj_set[h]
                if t in nh:
                    fam_near.append((h, r, t))
                    continue
                nt = adj_set[t]
                if not nh.isdisjoint(nt):
                    fam_near.append((h, r, t))
                    continue
                # dist == 3 iff some neighbor of the smaller neighborhood shares a neighbor with the other endpoint
                small_nb, other_nb = (nh, nt) if len(nh) <= len(nt) else (nt, nh)
                if any(not adj_set[u].isdisjoint(other_nb) for u in small_nb):
                    fam_near.append((h, r, t))
                else:
                    real_far.append((h, r, t))

            # Novel unseen edges: strictly at least one endpoint NOT in seen_ents!
            e_union = seen_ents | e_nov
            nov_pool = [
                e for e in train
                if (e[0] in e_union and e[2] in e_union) and (e[0] not in seen_ents or e[2] not in seen_ents) and e[0] != e[2]
            ]
            rng.shuffle(fam_near)
            rng.shuffle(real_far)
            rng.shuffle(nov_pool)

            # Matched wave size (~5% of t0_edges, capped by available familiar & novel pools)
            e_match = min(len(fam_near), len(nov_pool), max(250, int(round(0.05 * len(t0_edges)))))
            fam_use = fam_near[:e_match]
            nov_use = nov_pool[:e_match]
            rel_seq = [int(r) for _, r, _ in fam_use]

            fin_far_res = _sample_strict_seen_edges(t0_edges, rel_seq, e_match, mode="finite_far", min_dist=4, seed=seed + 10)
            cc_res = _sample_strict_seen_edges(t0_edges, rel_seq, e_match, mode="cross_component", seed=seed + 20)
            rnd_res = _sample_strict_seen_edges(t0_edges, rel_seq, e_match, mode="random_corrupted", seed=seed + 30)

            m_b = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(t0_edges, seed=seed, consolidate_pc=False)
            base_surps.append(float(m_b.baseline_ca1_surprise))

            # Real held-out distant seen edges (matched or full available count, clearly recorded!)
            real_far_use = real_far[: min(e_match, len(real_far))]

            regime_inputs = [
                ("familiar_seen_dist_le3", fam_use, True),
                ("true_heldout_distant_seen", real_far_use, True),
                ("finite_far_synthetic_seen_ge4", fin_far_res["edges"], True),
                ("cross_component_seen_inf", cc_res["edges"], True),
                ("random_corrupted_seen", rnd_res["edges"], True),
                ("novel_unseen_entities", nov_use, False),
            ]

            for rname, redges, must_be_zero_unseen in regime_inputs:
                if len(redges) == 0:
                    per_regime_rows[rname].append({"seed": seed, "applicable": False, "n_edges": 0})
                    continue
                mc = copy.deepcopy(m_b)
                wi = mc.wake_ingest(N, redges, seed=seed + 1)
                if must_be_zero_unseen:
                    assert wi["n_unseen_entities"] == 0 and wi["frac_edges_touching_unseen"] == 0.0, (
                        f"ZERO-UNSEEN ASSERTION FAILED on {name} {rname}: {wi}"
                    )
                per_regime_rows[rname].append({
                    "seed": seed,
                    "applicable": True,
                    "n_edges": len(redges),
                    "matched_target_edges": e_match,
                    "n_unseen_entities": wi["n_unseen_entities"],
                    "frac_edges_touching_unseen": wi["frac_edges_touching_unseen"],
                    "ca1_surprise": wi["ca1_surprise"],
                    "sleep_pressure": wi["sleep_pressure"],
                    "sleep_pressure_per_pct_graph": round(wi["sleep_pressure"] / max(1e-6, 100.0 * len(redges) / float(len(t0_edges))), 5),
                    "should_sleep": bool(wi["should_sleep"]),
                })
                del mc

            # ---- 2B & 2C on seed 42: Exact Batch-Splitting Invariance & Pure Deletion Trigger! ----
            if seed == 42:
                mixed_add = (
                    fam_use[: min(len(fam_use), max(1, e_match // 3))]
                    + rnd_res["edges"][: min(len(rnd_res["edges"]), max(1, e_match // 3))]
                    + nov_use[: min(len(nov_use), max(1, e_match // 3))]
                )
                t0_shuf = list(t0_edges)
                rng.shuffle(t0_shuf)
                mixed_del = t0_shuf[: max(20, int(round(0.02 * len(t0_edges))))]

                # 1 batch vs 4 batches vs 16 batches (exact same additions + deletions!)
                batch_res: Dict[str, Any] = {}
                for nb in (1, 4, 16):
                    mb = copy.deepcopy(m_b)
                    add_chunks = np.array_split(np.arange(len(mixed_add)), nb)
                    del_chunks = np.array_split(np.arange(len(mixed_del)), nb)
                    last_wi: Dict[str, Any] = {}
                    for bi in range(nb):
                        ca = [mixed_add[int(i)] for i in add_chunks[bi]]
                        cd = [mixed_del[int(i)] for i in del_chunks[bi]]
                        last_wi = mb.wake_ingest(N, ca, cd, seed=100 + bi)
                    batch_res[f"batches_{nb}"] = {
                        "final_sleep_pressure": round(float(mb.sleep_pressure), 6),
                        "should_sleep": bool(last_wi["should_sleep"]),
                    }
                    del mb

                s1 = batch_res["batches_1"]["final_sleep_pressure"]
                s4 = batch_res["batches_4"]["final_sleep_pressure"]
                s16 = batch_res["batches_16"]["final_sleep_pressure"]
                max_diff_bs = max(abs(s1 - s4), abs(s1 - s16))
                assert max_diff_bs < 1e-4, f"Batch-splitting invariance FAILED on {name}: s1={s1}, s4={s4}, s16={s16}"
                assert batch_res["batches_1"]["should_sleep"] == batch_res["batches_4"]["should_sleep"] == batch_res["batches_16"]["should_sleep"]

                # Real-time physiological decay probe (tau=10.0, dt_phys=5.0 per chunk vs dt_phys=0.0)
                mb_dec = copy.deepcopy(m_b)
                mb_dec.cls_cfg.sleep_time_decay_tau = 10.0
                for bi in range(4):
                    ca = [mixed_add[int(i)] for i in np.array_split(np.arange(len(mixed_add)), 4)[bi]]
                    mb_dec.wake_ingest(N, ca, dt_phys=5.0, seed=200 + bi)
                s_decayed = round(float(mb_dec.sleep_pressure), 6)
                del mb_dec

                out["batch_splitting_invariance"][name] = {
                    "n_add": len(mixed_add),
                    "n_del": len(mixed_del),
                    **batch_res,
                    "max_abs_diff_1_vs_4_vs_16": round(max_diff_bs, 7),
                    "invariance_passed_lt_1e4": bool(max_diff_bs < 1e-4),
                    "same_decision_all_batchings": True,
                    "phys_time_decay_tau10_dt5_pressure": s_decayed,
                }
                print(
                    f"  [BatchInv {name:9s}] 1-batch={s1:.6f} | 4-batch={s4:.6f} | 16-batch={s16:.6f} | "
                    f"max|Δ|={max_diff_bs:.2e} (PASS) | tau=10 decay={s_decayed:.4f}",
                    flush=True,
                )

                # Pure Deletion Trigger Response (0.5% minor vs 10% major deletion, 0 new edges, 0 unseen!)
                del_res: Dict[str, Any] = {}
                for tag_d, frac_d in (("minor_0.5pct", 0.005), ("major_10pct", 0.10)):
                    md = copy.deepcopy(m_b)
                    k_d = max(5, int(round(frac_d * len(t0_edges))))
                    wi_d = md.wake_ingest(N, [], t0_shuf[:k_d], seed=300)
                    assert wi_d["n_unseen_entities"] == 0
                    del_res[tag_d] = {
                        "n_deleted": k_d,
                        "delta_press_del": wi_d["delta_press_del"],
                        "sleep_pressure": wi_d["sleep_pressure"],
                        "should_sleep": bool(wi_d["should_sleep"]),
                    }
                    del md
                out["pure_deletion_trigger"][name] = del_res
                print(
                    f"  [PureDel  {name:9s}] 0.5%: S={del_res['minor_0.5pct']['sleep_pressure']:.4f} ({del_res['minor_0.5pct']['should_sleep']}) | "
                    f"10%: S={del_res['major_10pct']['sleep_pressure']:.4f} ({del_res['major_10pct']['should_sleep']})",
                    flush=True,
                )

            del m_b
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Summarize 5-regime control across 5 seeds
        agg_r: Dict[str, Any] = {"baseline_q70_surprise_mean": round(float(np.mean(base_surps)), 5), "regimes": {}}
        print(f"\n  --- [{name} Strictly-Seen 5-Regime Control (5 Seeds, ZERO Unseen Leak Asserted)] ---", flush=True)
        for rname in regime_names:
            app_rows = [r for r in per_regime_rows[rname] if r.get("applicable")]
            if not app_rows:
                agg_r["regimes"][rname] = {"applicable_seeds": 0, "status": "not_applicable_on_graph_topology"}
                print(f"    {rname:31s}: N/A on {name} topology", flush=True)
                continue
            surps = [r["ca1_surprise"] for r in app_rows]
            press = [r["sleep_pressure"] for r in app_rows]
            ppct = [r["sleep_pressure_per_pct_graph"] for r in app_rows]
            trigs = [int(r["should_sleep"]) for r in app_rows]
            unseen_max = max(r["n_unseen_entities"] for r in app_rows)
            agg_r["regimes"][rname] = {
                "applicable_seeds": len(app_rows),
                "mean_n_edges": round(float(np.mean([r["n_edges"] for r in app_rows])), 1),
                "max_unseen_entities": int(unseen_max),
                "ca1_surprise_mean": round(float(np.mean(surps)), 4),
                "ca1_surprise_std": round(float(np.std(surps, ddof=1)), 4) if len(surps) > 1 else 0.0,
                "sleep_pressure_mean": round(float(np.mean(press)), 4),
                "sleep_pressure_std": round(float(np.std(press, ddof=1)), 4) if len(press) > 1 else 0.0,
                "sleep_pressure_min_max": [round(float(min(press)), 4), round(float(max(press)), 4)],
                "pressure_per_1pct_edges_mean": round(float(np.mean(ppct)), 5),
                "sleep_trigger_rate": f"{sum(trigs)}/{len(trigs)}",
                "per_seed": app_rows,
            }
            a = agg_r["regimes"][rname]
            print(
                f"    {rname:31s}: n={a['mean_n_edges']:6.1f} | maxUnseen={unseen_max} | "
                f"Surp={a['ca1_surprise_mean']:.4f} | S={a['sleep_pressure_mean']:.4f} [{a['sleep_pressure_min_max'][0]:.4f},{a['sleep_pressure_min_max'][1]:.4f}] | "
                f"S/1%={a['pressure_per_1pct_edges_mean']:.4f} | Trig={a['sleep_trigger_rate']}",
                flush=True,
            )
        out["strictly_seen_5regime_control"][name] = agg_r

    return out


# ==============================================================================
# Suite 3: Strictly-Seen 5-Seed 6-Wave Decoupled Stream + Multi-Horizon G_t^(H)
# ==============================================================================
def run_suite3_5seed_6wave_and_multihorizon_Gt() -> Dict[str, Any]:
    print("\n================ SUITE 3: STRICTLY-SEEN 5-SEED 6-WAVE STREAM & MULTI-HORIZON G_t^(H) ================", flush=True)
    out: Dict[str, Any] = {"decoupled_6wave_5seed": {}, "multi_horizon_counterfactual_Gt": {}}

    ctrl_names = (
        "wake_fast_only",
        "deletion_trigger",
        "actual_new_entity_ratio_trigger",
        "oracle_budget_edge_count_trigger",
        "periodic_every_2waves",
        "random_budget_matched",
        "always_sleep_6of6",
        "cls_endogenous_process_s",
    )

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        deg = defaultdict(int)
        for h, _, t in train:
            if h != t:
                deg[h] += 1
                deg[t] += 1
        all_ents = sorted(deg.keys())

        per_seed_ctrl: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ctrl_names}
        gt_records: List[Dict[str, Any]] = []
        seen_wave_assertions = 0

        for seed in (42, 43, 44, 45, 46):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_ents).tolist()
            ne = len(perm)
            n_base = int(round(0.58 * ne))
            n_small = max(4, int(round(0.03 * ne)))
            n_big = max(12, int(round(0.18 * ne)))
            base_cand = set(perm[:n_base])
            small_new = set(perm[n_base : n_base + n_small])
            big_new = set(perm[n_base + n_small : n_base + n_small + n_big])

            base_all = [e for e in train if e[0] in base_cand and e[2] in base_cand and e[0] != e[2]]
            rng.shuffle(base_all)
            k_calm_hold = max(120, int(round(0.06 * len(base_all))))
            hold_fam_cand = base_all[:k_calm_hold]
            t0_edges = base_all[k_calm_hold:]

            # Strictly-seen t0 entities (deg > 0 in t0_edges!)
            seen_t0 = _active_non_selfloop_entities(t0_edges)

            # Wave A: Pure Structural Shift (0 unseen, 0 del) — strictly inside seen_t0!
            k_struct_a = max(250, int(round(0.07 * len(t0_edges))))
            wA_info = _build_strict_seen_struct_wave(t0_edges, t0_edges, k_struct_a, seed=seed + 10)
            wA_add = wA_info["edges"]

            # Wave B: Small New Entities, 0 deletions (weak shift!)
            seen_b_union = seen_t0 | small_new
            wB_add = [
                e for e in train
                if (e[0] in seen_b_union and e[2] in seen_b_union) and (e[0] in small_new or e[2] in small_new) and e[0] != e[2]
            ]

            # Wave C: Minor Deletion (0.5%, 0 new edges, 0 unseen!)
            t0_shuf = list(t0_edges)
            rng.shuffle(t0_shuf)
            k_del_c = max(15, int(round(0.005 * len(t0_edges))))
            wC_del = t0_shuf[:k_del_c]

            # Wave D: Calm Familiar (0 unseen, 0 del) — strictly inside entities STILL active (deg>0) after Wave C!
            del_c_set = set(wC_del)
            seen_before_d = _active_non_selfloop_entities([e for e in (t0_edges + wA_add + wB_add) if e not in del_c_set])
            wD_add = [e for e in hold_fam_cand if e[0] in seen_before_d and e[2] in seen_before_d]
            k_calm_cap = max(80, int(round(0.03 * len(t0_edges))))
            wD_add = wD_add[:k_calm_cap]

            # Wave E: Major Novel Shock + Deletion!
            seen_e_union = seen_b_union | big_new
            wE_add = [
                e for e in train
                if (e[0] in seen_e_union and e[2] in seen_e_union) and (e[0] in big_new or e[2] in big_new) and e[0] != e[2]
            ]
            k_del_e = max(35, int(round(0.015 * len(t0_edges))))
            wE_del = t0_shuf[k_del_c : k_del_c + k_del_e]

            # Wave F: Structural Shift + Deletion (0 unseen!) — strictly inside seen_t0!
            # Note: use t0_edges minus deleted so every Wave-F endpoint still has pre-wave degree > 0!
            del_sofar = set(wC_del) | set(wE_del)
            live_before_f = [e for e in (t0_edges + wA_add + wB_add + wD_add + wE_add) if e not in del_sofar]
            k_struct_f = max(220, int(round(0.06 * len(t0_edges))))
            wF_info = _build_strict_seen_struct_wave(live_before_f, t0_edges, k_struct_f, seed=seed + 20)
            wF_add = wF_info["edges"]
            k_del_f = max(25, int(round(0.015 * len(t0_edges))))
            wF_del = t0_shuf[k_del_c + k_del_e : k_del_c + k_del_e + k_del_f]

            waves = [
                {"wave": 1, "tag": "A_pure_struct_0new_0del", "zero_unseen": True, "new_ents": set(), "add": wA_add, "del": []},
                {"wave": 2, "tag": "B_small_new_0del", "zero_unseen": False, "new_ents": small_new, "add": wB_add, "del": []},
                {"wave": 3, "tag": "C_minor_del_0new", "zero_unseen": True, "new_ents": set(), "add": [], "del": wC_del},
                {"wave": 4, "tag": "D_calm_fam_0new_0del", "zero_unseen": True, "new_ents": set(), "add": wD_add, "del": []},
                {"wave": 5, "tag": "E_major_novel_del", "zero_unseen": False, "new_ents": big_new, "add": wE_add, "del": wE_del},
                {"wave": 6, "tag": "F_struct_del_0new", "zero_unseen": True, "new_ents": set(), "add": wF_add, "del": wF_del},
            ]

            ret_te = [e for e in test if e[0] in seen_t0 and e[2] in seen_t0]
            if len(ret_te) > 800:
                ret_te = [ret_te[i] for i in sorted(rng.choice(len(ret_te), 800, replace=False))]

            m_t0 = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(t0_edges, seed=seed, consolidate_pc=True)
            t0_ret = m_t0.evaluate_filtered_gpu(ret_te, known_all, batch_size=bs)["ode"]["MRR"]

            # ---- Multi-Horizon Delayed Counterfactual Gain G_t^(H) (H=0 immediate, H=1 matched-budget delay, H=2 3-wave!) ----
            m_cf = copy.deepcopy(m_t0)
            act_cf = set(seen_t0)
            for wi_idx in range(len(waves)):
                w = waves[wi_idx]
                act_cf |= w["new_ents"]
                wi_cf = m_cf.wake_ingest(N, w["add"], w["del"], seed=seed + w["wave"])
                if w["zero_unseen"]:
                    assert wi_cf["n_unseen_entities"] == 0 and wi_cf["frac_edges_touching_unseen"] == 0.0, (
                        f"ZERO-UNSEEN WAVE ASSERTION FAILED on {name} seed={seed} wave={w['tag']}: {wi_cf}"
                    )
                    seen_wave_assertions += 1

                # Build active evaluation window at step t
                def _eval_window(act_set: Set[int]) -> List[Tuple[int, int, int]]:
                    nq = [e for e in test if (e[0] in act_set and e[2] in act_set) and (e[0] not in seen_t0 or e[2] not in seen_t0)][:400]
                    return ret_te[:500] + nq

                ew0 = _eval_window(act_cf)
                # Twin A: Sleep Now at t (then stay awake for t+1, t+2)
                m_slp_now = copy.deepcopy(m_cf)
                sl_now = m_slp_now.sleep_consolidate(seed=seed + w["wave"])
                mrr_slp_0 = m_slp_now.evaluate_filtered_gpu(ew0, known_all, batch_size=bs)["ode"]["MRR"]

                # Twin B: Stay Awake at t
                mrr_awk_0 = m_cf.evaluate_filtered_gpu(ew0, known_all, batch_size=bs)["ode"]["MRR"]
                g_h0 = mrr_slp_0 - mrr_awk_0

                # Horizon H=1 (matched-budget: Twin A slept at t & stays awake at t+1 vs Twin B delayed sleep to t+1!)
                g_h1_matched = None
                g_h2_cum = None
                if wi_idx + 1 < len(waves):
                    w1 = waves[wi_idx + 1]
                    act_1 = act_cf | w1["new_ents"]
                    ew1 = _eval_window(act_1)

                    m_a1 = copy.deepcopy(m_slp_now)
                    m_a1.wake_ingest(N, w1["add"], w1["del"], seed=seed + w1["wave"])
                    mrr_a1 = m_a1.evaluate_filtered_gpu(ew1, known_all, batch_size=bs)["ode"]["MRR"]

                    m_b1_del = copy.deepcopy(m_cf)
                    m_b1_del.wake_ingest(N, w1["add"], w1["del"], seed=seed + w1["wave"])
                    mrr_b1_awake = m_b1_del.evaluate_filtered_gpu(ew1, known_all, batch_size=bs)["ode"]["MRR"]
                    m_b1_slp = copy.deepcopy(m_b1_del)
                    m_b1_slp.sleep_consolidate(seed=seed + w1["wave"])
                    mrr_b1_delayed_slp = m_b1_slp.evaluate_filtered_gpu(ew1, known_all, batch_size=bs)["ode"]["MRR"]
                    # Matched-budget H=1 cumulative gain (1 sleep total for both twins: at t vs delayed to t+1!)
                    g_h1_matched = (mrr_slp_0 + mrr_a1) - (mrr_awk_0 + mrr_b1_delayed_slp)
                    del m_b1_slp

                    if wi_idx + 2 < len(waves):
                        w2 = waves[wi_idx + 2]
                        act_2 = act_1 | w2["new_ents"]
                        ew2 = _eval_window(act_2)
                        m_a1.wake_ingest(N, w2["add"], w2["del"], seed=seed + w2["wave"])
                        mrr_a2 = m_a1.evaluate_filtered_gpu(ew2, known_all, batch_size=bs)["ode"]["MRR"]
                        m_b1_del.wake_ingest(N, w2["add"], w2["del"], seed=seed + w2["wave"])
                        mrr_b2_awake = m_b1_del.evaluate_filtered_gpu(ew2, known_all, batch_size=bs)["ode"]["MRR"]
                        g_h2_cum = (mrr_slp_0 + mrr_a1 + mrr_a2) - (mrr_awk_0 + mrr_b1_awake + mrr_b2_awake)
                    del m_a1, m_b1_del

                gt_records.append({
                    "dataset": name,
                    "seed": seed,
                    "wave": w["wave"],
                    "tag": w["tag"],
                    "sleep_pressure_S_t": wi_cf["sleep_pressure"],
                    "should_sleep": bool(wi_cf["should_sleep"]),
                    "ca1_surprise": wi_cf["ca1_surprise"],
                    "has_deletion": int(len(w["del"]) > 0),
                    "actual_unseen_edge_ratio": wi_cf["frac_edges_touching_unseen"],
                    "n_added_edges": len(w["add"]),
                    "G_H0_immediate": round(float(g_h0), 5),
                    "G_H1_matched_budget_delay": round(float(g_h1_matched), 5) if g_h1_matched is not None else None,
                    "G_H2_3wave_cum_vs_awake": round(float(g_h2_cum), 5) if g_h2_cum is not None else None,
                    "sleep_sec": sl_now["sleep_sec"],
                })

                # Advance live CLS trajectory!
                if wi_cf["should_sleep"]:
                    m_cf = m_slp_now
                else:
                    del m_slp_now
            del m_cf

            # ---- Run all 8 Controllers across Full 6-Wave Stream (5 Seeds!) ----
            models = {c: copy.deepcopy(m_t0) for c in ctrl_names}
            models["wake_fast_only"].cls_cfg.lesion_sleep_replay = True
            del m_t0

            tot_add = sum(len(w["add"]) for w in waves)
            ec_thresh = max(1, tot_add // 3)
            ec_acc = 0
            rng_rand = np.random.default_rng(seed + 313)
            rand_sleep_waves = set(rng_rand.choice([1, 2, 3, 4, 5, 6], size=3, replace=False).tolist())

            old_all6: Dict[str, List[float]] = {c: [] for c in ctrl_names}
            active_all6: Dict[str, List[float]] = {c: [] for c in ctrl_names}
            new_only: Dict[str, List[float]] = {c: [] for c in ctrl_names}
            adapt_s: Dict[str, float] = {c: 0.0 for c in ctrl_names}
            slp_cnt: Dict[str, int] = {c: 0 for c in ctrl_names}
            slp_wav: Dict[str, List[int]] = {c: [] for c in ctrl_names}

            act_ents = set(seen_t0)
            for w in waves:
                wi = w["wave"]
                act_ents |= w["new_ents"]
                ec_acc += len(w["add"])
                ec_fire = ec_acc >= ec_thresh
                if ec_fire:
                    ec_acc = 0
                del_fire = len(w["del"]) > 0

                act_new_q = [e for e in test if (e[0] in act_ents and e[2] in act_ents) and (e[0] not in seen_t0 or e[2] not in seen_t0)][:600]
                wave_new_q = [e for e in test if (e[0] in w["new_ents"] or e[2] in w["new_ents"]) and (e[0] in act_ents and e[2] in act_ents)][:600] if w["new_ents"] else []

                for cname in ctrl_names:
                    mc = models[cname]
                    winfo = mc.wake_ingest(N, w["add"], w["del"], seed=seed + wi)
                    adapt_s[cname] += winfo["wake_sec"]
                    do_slp = False
                    if cname == "deletion_trigger":
                        do_slp = del_fire
                    elif cname == "actual_new_entity_ratio_trigger":
                        do_slp = (winfo["frac_edges_touching_unseen"] > 0.25)
                    elif cname == "oracle_budget_edge_count_trigger":
                        do_slp = ec_fire
                    elif cname == "periodic_every_2waves":
                        do_slp = (wi % 2 == 0)
                    elif cname == "random_budget_matched":
                        do_slp = (wi in rand_sleep_waves)
                    elif cname == "always_sleep_6of6":
                        do_slp = True
                    elif cname == "cls_endogenous_process_s":
                        do_slp = bool(winfo["should_sleep"])

                    if do_slp:
                        sinfo = mc.sleep_consolidate(seed=seed + wi)
                        adapt_s[cname] += sinfo["sleep_sec"]
                        slp_cnt[cname] += 1
                        slp_wav[cname].append(wi)

                    old_m = mc.evaluate_filtered_gpu(ret_te, known_all, batch_size=bs)["ode"]["MRR"]
                    old_all6[cname].append(old_m)
                    comb_q = ret_te[:500] + act_new_q[:400]
                    active_all6[cname].append(mc.evaluate_filtered_gpu(comb_q, known_all, batch_size=bs)["ode"]["MRR"])
                    if wave_new_q:
                        new_only[cname].append(mc.evaluate_filtered_gpu(wave_new_q, known_all, batch_size=bs)["ode"]["MRR"])

            for cname in ctrl_names:
                mo = float(np.mean(old_all6[cname]))
                ma = float(np.mean(active_all6[cname]))
                mn = float(np.mean(new_only[cname])) if new_only[cname] else 0.0
                hm = (2.0 * mn * mo) / max(1e-9, mn + mo)
                per_seed_ctrl[cname].append({
                    "seed": seed,
                    "full_6wave_old_MRR": round(mo, 4),
                    "full_6wave_active_MRR": round(ma, 4),
                    "new_ent_MRR": round(mn, 4),
                    "full_6wave_sp_hmean": round(hm, 4),
                    "forgetting_delta_w6": round(old_all6[cname][-1] - t0_ret, 4),
                    "sleep_triggers": slp_cnt[cname],
                    "sleep_waves": slp_wav[cname],
                    "cum_adapt_sec": round(adapt_s[cname], 3),
                })
            models.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Aggregate 5-seed decoupled stream
        agg_c: Dict[str, Any] = {"zero_unseen_wave_assertions_passed": seen_wave_assertions, "controllers": {}}
        print(f"\n  --- [{name} Strictly-Seen 5-Seed 6-Wave Stream (asserted 0-unseen on {seen_wave_assertions} waves)] ---", flush=True)
        for cname in ctrl_names:
            rows = per_seed_ctrl[cname]
            agg_c["controllers"][cname] = {
                "old_6wave": _mean_std_ci95([r["full_6wave_old_MRR"] for r in rows]),
                "active_6wave": _mean_std_ci95([r["full_6wave_active_MRR"] for r in rows]),
                "new_ent": _mean_std_ci95([r["new_ent_MRR"] for r in rows]),
                "sp_hmean_6wave": _mean_std_ci95([r["full_6wave_sp_hmean"] for r in rows]),
                "sleep_triggers_mean": round(float(np.mean([r["sleep_triggers"] for r in rows])), 2),
                "sleep_waves_by_seed": [r["sleep_waves"] for r in rows],
                "cum_adapt_sec_mean": round(float(np.mean([r["cum_adapt_sec"] for r in rows])), 3),
                "per_seed": rows,
            }
            a = agg_c["controllers"][cname]
            print(
                f"    {cname:32s}: Old={a['old_6wave']['mean']:.4f}±{a['old_6wave']['ci95_half']:.4f} | "
                f"Act={a['active_6wave']['mean']:.4f} | New={a['new_ent']['mean']:.4f} | "
                f"HM={a['sp_hmean_6wave']['mean']:.4f} | Slp={a['sleep_triggers_mean']:.1f}/6 {a['sleep_waves_by_seed'][0]} | {a['cum_adapt_sec_mean']:.2f}s",
                flush=True,
            )
        out["decoupled_6wave_5seed"][name] = agg_c

        # Aggregate Multi-Horizon G_t^(H) analysis!
        def _analyze_horizon(recs: List[Dict[str, Any]], key: str, thr_pos: float = 0.002) -> Dict[str, Any]:
            sub = [r for r in recs if r[key] is not None]
            S_v = np.array([r["sleep_pressure_S_t"] for r in sub], dtype=np.float64)
            trig_v = np.array([int(r["should_sleep"]) for r in sub], dtype=np.int32)
            del_v = np.array([r["has_deletion"] for r in sub], dtype=np.float64)
            nov_v = np.array([r["actual_unseen_edge_ratio"] for r in sub], dtype=np.float64)
            cnt_v = np.array([r["n_added_edges"] for r in sub], dtype=np.float64)
            g_v = np.array([r[key] for r in sub], dtype=np.float64)
            y_pos = (g_v > thr_pos).astype(np.int32)

            # Fixed-threshold Precision / Recall / Regret of S_t > sleep_threshold!
            tp = int(np.sum((trig_v == 1) & (y_pos == 1)))
            fp = int(np.sum((trig_v == 1) & (y_pos == 0)))
            fn = int(np.sum((trig_v == 0) & (y_pos == 1)))
            prec = float(tp / max(1, tp + fp))
            rec = float(tp / max(1, tp + fn))
            # Decision regret = oracle positive gain minus realized gain under S_t trigger
            oracle_gain = float(np.maximum(0.0, g_v).mean())
            realized_gain = float((trig_v * g_v).mean())
            regret = oracle_gain - realized_gain

            return {
                "n_points": len(sub),
                "mean_G": round(float(g_v.mean()), 5),
                "frac_pos_gt_002": round(float(y_pos.mean()), 4),
                "spearman": {
                    "sleep_pressure_S_t": _spearman_with_p(S_v, g_v),
                    "deletion_flag": _spearman_with_p(del_v, g_v),
                    "actual_unseen_ratio": _spearman_with_p(nov_v, g_v),
                    "edge_count": _spearman_with_p(cnt_v, g_v),
                },
                "auroc_gt_002": {
                    "sleep_pressure_S_t": round(_auroc(y_pos, S_v), 4),
                    "deletion_flag": round(_auroc(y_pos, del_v), 4),
                    "actual_unseen_ratio": round(_auroc(y_pos, nov_v), 4),
                    "edge_count": round(_auroc(y_pos, cnt_v), 4),
                },
                "fixed_threshold_S_t_decision": {
                    "n_triggered": int(trig_v.sum()),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "oracle_mean_gain": round(oracle_gain, 5),
                    "realized_mean_gain": round(realized_gain, 5),
                    "mean_regret": round(regret, 5),
                },
            }

        mh = {
            "H0_immediate": _analyze_horizon(gt_records, "G_H0_immediate"),
            "H1_matched_budget_delay": _analyze_horizon(gt_records, "G_H1_matched_budget_delay"),
            "H2_3wave_cum_vs_awake": _analyze_horizon(gt_records, "G_H2_3wave_cum_vs_awake"),
            "records": gt_records,
        }
        print(
            f"  [Multi-Horizon G_t {name:9s}] H0 rho(S)={mh['H0_immediate']['spearman']['sleep_pressure_S_t']['rho']:.3f} "
            f"AUROC={mh['H0_immediate']['auroc_gt_002']['sleep_pressure_S_t']:.3f} | "
            f"H1(matched) rho(S)={mh['H1_matched_budget_delay']['spearman']['sleep_pressure_S_t']['rho']:.3f} "
            f"AUROC={mh['H1_matched_budget_delay']['auroc_gt_002']['sleep_pressure_S_t']:.3f} | "
            f"H2(3-wave) rho(S)={mh['H2_3wave_cum_vs_awake']['spearman']['sleep_pressure_S_t']['rho']:.3f} "
            f"AUROC={mh['H2_3wave_cum_vs_awake']['auroc_gt_002']['sleep_pressure_S_t']:.3f} "
            f"(vs Cnt={mh['H2_3wave_cum_vs_awake']['auroc_gt_002']['edge_count']:.3f}, Unseen={mh['H2_3wave_cum_vs_awake']['auroc_gt_002']['actual_unseen_ratio']:.3f})",
            flush=True,
        )
        out["multi_horizon_counterfactual_Gt"][name] = mh

    return out


# ==============================================================================
# Suite 4: Complete 2x2 Sleep Factorial + Fast-Trace Causal Interventions + Sham 12/12 + Acute Lesions
# ==============================================================================
def run_suite4_sleep_factorial_fast_trace_and_lesions() -> Dict[str, Any]:
    print("\n================ SUITE 4: 2x2 SLEEP FACTORIAL, FAST-TRACE CAUSALITY & ACUTE LESIONS ================", flush=True)
    out: Dict[str, Any] = {
        "sleep_2x2_factorial_5seed": {},
        "fast_trace_causal_intervention": {},
        "stateless_sham_12tensor_assertion": {},
        "empty_new_no_replay_assertion": {},
        "acute_post_training_lesions": {},
    }

    sleep_specs = [
        ("cell_00_frozen_map_new_only", {"do_oja": False, "replay_mode": "no_replay_new_only", "do_slow_update": True}),
        ("cell_01_frozen_map_balanced_replay", {"do_oja": False, "replay_mode": "balanced_cls", "do_slow_update": True}),
        ("cell_10_update_map_new_only", {"do_oja": True, "replay_mode": "no_replay_new_only", "do_slow_update": True}),
        ("cell_11_update_map_balanced_replay", {"do_oja": True, "replay_mode": "balanced_cls", "do_slow_update": True}),
        ("sham_sleep_stateless", {"do_oja": True, "replay_mode": "balanced_cls", "do_slow_update": False}),
        ("replay_uniform_all", {"do_oja": True, "replay_mode": "uniform_all", "do_slow_update": True}),
        ("replay_random_sub", {"do_oja": True, "replay_mode": "random_sub", "do_slow_update": True}),
        ("replay_surprise_prioritized", {"do_oja": True, "replay_mode": "surprise_prioritized", "do_slow_update": True}),
    ]

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        deg = defaultdict(int)
        for h, _, t in train:
            if h != t:
                deg[h] += 1
                deg[t] += 1
        all_ents = sorted(deg.keys())

        seeds_4 = (42, 43, 44, 45, 46)
        per_cond: Dict[str, List[Dict[str, float]]] = {s[0]: [] for s in sleep_specs}
        ft_rows_full: List[Dict[str, Any]] = []
        ft_rows_bw20: List[Dict[str, Any]] = []

        for seed in seeds_4:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_ents).tolist()
            n0 = int(round(0.55 * len(perm)))
            n1 = int(round(0.20 * len(perm)))
            e0 = set(perm[:n0])
            e1 = set(perm[n0 : n0 + n1])
            e2 = set(perm[n0 + n1 :])
            tr0 = [e for e in train if e[0] in e0 and e[2] in e0 and e[0] != e[2]]
            s1 = e0 | e1
            tr1 = [e for e in train if (e[0] in e1 or e[2] in e1) and (e[0] in s1 and e[2] in s1) and e[0] != e[2]]
            tr2 = [e for e in train if (e[0] in e2 or e[2] in e2) and e[0] != e[2]]

            ret_q = [e for e in test if e[0] in e0 and e[2] in e0][:800]
            w1_q = [e for e in test if (e[0] in e1 or e[2] in e1) and (e[0] in s1 and e[2] in s1)][:800]
            w2_q = [e for e in test if (e[0] in e2 or e[2] in e2)][:800]

            m_base = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(tr0, seed=seed, consolidate_pc=True)

            # ---- Assertions on seed 42: Stateless Sham 12/12 Tensor-Equality & Empty-New-Edge Skip! ----
            if seed == 42:
                # 1. Stateless Sham 12/12 tensor-equality assertion
                m_sh = copy.deepcopy(m_base)
                m_sh.wake_ingest(N, tr1, seed=seed + 1)
                snap_t = {
                    "V_grid": m_sh.V_grid.clone(),
                    "H_rec": m_sh.H_rec.clone(),
                    "Phi_grid": m_sh.Phi_grid.clone(),
                    "Phi_sr": m_sh.Phi_sr.clone(),
                    "ent_deg_w": m_sh.ent_deg_w.clone(),
                    "T_slow": m_sh.T_slow.clone(),
                    "T_fast": m_sh.T_fast.clone(),
                    "mu_tail_slow": m_sh.mu_tail_slow.clone(),
                    "mu_tail_fast": m_sh.mu_tail_fast.clone(),
                }
                snap_s = {
                    "sleep_count": int(m_sh.sleep_count),
                    "sleep_pressure": float(m_sh.sleep_pressure),
                    "wake_waves_since_sleep": int(m_sh.wake_waves_since_sleep),
                }
                _ = m_sh.sleep_consolidate(seed=seed + 1, do_oja=True, replay_mode="balanced_cls", do_slow_update=False)
                checks: Dict[str, bool] = {}
                for k_t, v_t in snap_t.items():
                    checks[k_t] = bool(torch.equal(getattr(m_sh, k_t), v_t))
                for k_s, v_s in snap_s.items():
                    checks[k_s] = bool(getattr(m_sh, k_s) == v_s)
                assert all(checks.values()), f"Stateless Sham assertion FAILED on {name}: {checks}"
                out["stateless_sham_12tensor_assertion"][name] = {
                    "passed_count": sum(int(v) for v in checks.values()),
                    "total_checks": len(checks),
                    "all_passed": True,
                    "checks": checks,
                }
                del m_sh

                # 2. Empty-new-edge no_replay_new_only skip assertion
                m_emp = copy.deepcopy(m_base)
                s_emp = m_emp.sleep_consolidate(seed=seed + 1, do_oja=False, replay_mode="no_replay_new_only")
                assert s_emp["skipped_supervised_empty_new"] is True and s_emp["n_total_supervised_edges"] == 0
                out["empty_new_no_replay_assertion"][name] = {
                    "skipped_supervised_empty_new": s_emp["skipped_supervised_empty_new"],
                    "n_total_supervised_edges": s_emp["n_total_supervised_edges"],
                    "passed": True,
                }
                del m_emp

            # ---- 4A. Complete 2x2 Sleep Factorial + Replay Strategies (only on WN18RR & FB15K-237 for 5 seeds, KINSHIP too!) ----
            for sname, skw in sleep_specs:
                mc = copy.deepcopy(m_base)
                mc.wake_ingest(N, tr1, seed=seed + 1)
                sl1 = mc.sleep_consolidate(seed=seed + 1, **skw)
                old_after_s1 = mc.evaluate_filtered_gpu(ret_q, known_all, batch_size=bs)["ode"]["MRR"]
                w1_after_s1 = mc.evaluate_filtered_gpu(w1_q, known_all, batch_size=bs)["ode"]["MRR"] if w1_q else 0.0

                mc.wake_ingest(N, tr2, seed=seed + 2)
                w1_surv = mc.evaluate_filtered_gpu(w1_q, known_all, batch_size=bs)["ode"]["MRR"] if w1_q else 0.0
                sl2 = mc.sleep_consolidate(seed=seed + 2, **skw)
                old_ret = mc.evaluate_filtered_gpu(ret_q, known_all, batch_size=bs)["ode"]["MRR"]
                w2_mrr = mc.evaluate_filtered_gpu(w2_q, known_all, batch_size=bs)["ode"]["MRR"] if w2_q else 0.0
                tri_hm = 3.0 / (1.0 / max(1e-6, old_ret) + 1.0 / max(1e-6, w1_surv) + 1.0 / max(1e-6, w2_mrr))
                per_cond[sname].append({
                    "seed": seed,
                    "old_after_s1": round(old_after_s1, 4),
                    "w1_after_s1": round(w1_after_s1, 4),
                    "w1_survival_after_w2": round(w1_surv, 4),
                    "old_retained_w2": round(old_ret, 4),
                    "w2_new_MRR": round(w2_mrr, 4),
                    "tri_harmonic_mean": round(tri_hm, 4),
                    "sleep_sec": round(sl1["sleep_sec"] + sl2["sleep_sec"], 3),
                })
                del mc

            # ---- 4B. GPT Issue #2: Fast-Trace Causal Intervention on Slow Sleep Consolidation! ----
            # Same pre-sleep graph, same CA3 fact buffer — ONLY manipulate live fast traces right before Sleep!
            m_pre = copy.deepcopy(m_base)
            m_pre.wake_ingest(N, tr1, seed=seed + 1)
            T_slow_before = m_pre.T_slow.clone()
            fast_norm = float(m_pre.T_fast.norm().item())

            for bw_frac, target_list in ((1.0, ft_rows_full), (0.20, ft_rows_bw20)):
                # (1) Intact Fast-Trace Sleep
                m_int = copy.deepcopy(m_pre)
                m_int.sleep_consolidate(seed=seed + 1, do_oja=True, replay_mode="balanced_cls", use_fast_trace=True, max_wake_replay_frac=bw_frac)
                # (2) GPT's Exact Pre-Sleep Zeroing of All 4 Fast Traces (same CA3 buffer & graph!)
                m_zro = copy.deepcopy(m_pre)
                m_zro.T_fast.zero_()
                if m_zro.mu_tail_fast is not None:
                    m_zro.mu_tail_fast.zero_()
                if m_zro.role_spec_fast is not None:
                    m_zro.role_spec_fast.zero_()
                if m_zro.hom_fast is not None:
                    m_zro.hom_fast.zero_()
                m_zro.sleep_consolidate(seed=seed + 1, do_oja=True, replay_mode="balanced_cls", use_fast_trace=True, max_wake_replay_frac=bw_frac)
                # (3) Shuffled Fast-Salience Control (intact capture, permuted salience weights!)
                m_shf = copy.deepcopy(m_pre)
                m_shf.sleep_consolidate(
                    seed=seed + 1, do_oja=True, replay_mode="balanced_cls", use_fast_trace=True, shuffle_fast_salience=True, max_wake_replay_frac=bw_frac
                )

                dT_norm_sleep = float((m_int.T_slow - T_slow_before).abs().max().item())
                dT_int_vs_zro_max = float((m_int.T_slow - m_zro.T_slow).abs().max().item())
                dT_int_vs_zro_rel = float((m_int.T_slow - m_zro.T_slow).norm().item() / max(1e-9, float(m_int.T_slow.norm().item())))
                dmu_int_vs_zro_max = float((m_int.mu_tail_slow - m_zro.mu_tail_slow).abs().max().item())
                dT_int_vs_shf_max = float((m_int.T_slow - m_shf.T_slow).abs().max().item())

                old_int = m_int.evaluate_filtered_gpu(ret_q, known_all, batch_size=bs)["ode"]["MRR"]
                new_int = m_int.evaluate_filtered_gpu(w1_q, known_all, batch_size=bs)["ode"]["MRR"] if w1_q else 0.0
                old_zro = m_zro.evaluate_filtered_gpu(ret_q, known_all, batch_size=bs)["ode"]["MRR"]
                new_zro = m_zro.evaluate_filtered_gpu(w1_q, known_all, batch_size=bs)["ode"]["MRR"] if w1_q else 0.0
                old_shf = m_shf.evaluate_filtered_gpu(ret_q, known_all, batch_size=bs)["ode"]["MRR"]
                new_shf = m_shf.evaluate_filtered_gpu(w1_q, known_all, batch_size=bs)["ode"]["MRR"] if w1_q else 0.0

                target_list.append({
                    "seed": seed,
                    "wake_replay_frac": bw_frac,
                    "pre_sleep_T_fast_norm": round(fast_norm, 4),
                    "max_abs_sleep_dT_slow": round(dT_norm_sleep, 5),
                    "max_abs_diff_T_slow_intact_vs_zeroed": round(dT_int_vs_zro_max, 5),
                    "rel_fro_diff_T_slow_intact_vs_zeroed": round(dT_int_vs_zro_rel, 5),
                    "max_abs_diff_mu_slow_intact_vs_zeroed": round(dmu_int_vs_zro_max, 5),
                    "max_abs_diff_T_slow_intact_vs_shuffled": round(dT_int_vs_shf_max, 5),
                    "intact_old_MRR": round(old_int, 4),
                    "intact_new_MRR": round(new_int, 4),
                    "zeroed_old_MRR": round(old_zro, 4),
                    "zeroed_new_MRR": round(new_zro, 4),
                    "shuffled_old_MRR": round(old_shf, 4),
                    "shuffled_new_MRR": round(new_shf, 4),
                    "delta_new_intact_minus_zeroed": round(new_int - new_zro, 4),
                    "delta_old_intact_minus_zeroed": round(old_int - old_zro, 4),
                })
                del m_int, m_zro, m_shf

            del m_pre, m_base
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Summarize 2x2 factorial
        agg_2x2: Dict[str, Any] = {}
        print(f"\n  --- [{name} Complete 2x2 Sleep Factorial & Replay (5 Seeds)] ---", flush=True)
        for sname, _ in sleep_specs:
            rows = per_cond[sname]
            agg_2x2[sname] = {
                "old_after_s1": _mean_std_ci95([r["old_after_s1"] for r in rows]),
                "w1_after_s1": _mean_std_ci95([r["w1_after_s1"] for r in rows]),
                "w1_survival": _mean_std_ci95([r["w1_survival_after_w2"] for r in rows]),
                "old_retained_w2": _mean_std_ci95([r["old_retained_w2"] for r in rows]),
                "w2_new": _mean_std_ci95([r["w2_new_MRR"] for r in rows]),
                "tri_harmonic_mean": _mean_std_ci95([r["tri_harmonic_mean"] for r in rows]),
                "sleep_sec_mean": round(float(np.mean([r["sleep_sec"] for r in rows])), 3),
                "per_seed": rows,
            }
            a = agg_2x2[sname]
            print(
                f"    {sname:34s}: OldS1={a['old_after_s1']['mean']:.4f} | W1Surv={a['w1_survival']['mean']:.4f}±{a['w1_survival']['ci95_half']:.4f} | "
                f"OldW2={a['old_retained_w2']['mean']:.4f}±{a['old_retained_w2']['ci95_half']:.4f} | TriHM={a['tri_harmonic_mean']['mean']:.4f}",
                flush=True,
            )
        out["sleep_2x2_factorial_5seed"][name] = agg_2x2

        # Summarize Fast-Trace Causal Intervention
        def _agg_ft(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            return {
                "max_abs_dT_intact_vs_zeroed_mean": round(float(np.mean([r["max_abs_diff_T_slow_intact_vs_zeroed"] for r in rows])), 5),
                "rel_fro_dT_intact_vs_zeroed_pct": round(100.0 * float(np.mean([r["rel_fro_diff_T_slow_intact_vs_zeroed"] for r in rows])), 2),
                "max_abs_dmu_intact_vs_zeroed_mean": round(float(np.mean([r["max_abs_diff_mu_slow_intact_vs_zeroed"] for r in rows])), 5),
                "intact_old": _mean_std_ci95([r["intact_old_MRR"] for r in rows]),
                "intact_new": _mean_std_ci95([r["intact_new_MRR"] for r in rows]),
                "zeroed_old": _mean_std_ci95([r["zeroed_old_MRR"] for r in rows]),
                "zeroed_new": _mean_std_ci95([r["zeroed_new_MRR"] for r in rows]),
                "shuffled_old": _mean_std_ci95([r["shuffled_old_MRR"] for r in rows]),
                "shuffled_new": _mean_std_ci95([r["shuffled_new_MRR"] for r in rows]),
                "delta_new_intact_minus_zeroed": _mean_std_ci95([r["delta_new_intact_minus_zeroed"] for r in rows]),
                "delta_old_intact_minus_zeroed": _mean_std_ci95([r["delta_old_intact_minus_zeroed"] for r in rows]),
                "per_seed": rows,
            }

        ft_full = _agg_ft(ft_rows_full)
        ft_bw20 = _agg_ft(ft_rows_bw20)
        out["fast_trace_causal_intervention"][name] = {"full_replay_100pct": ft_full, "bandwidth_limited_20pct": ft_bw20}
        print(
            f"  [FastTrace {name:9s}] Full100%: max|ΔT_slow|={ft_full['max_abs_dT_intact_vs_zeroed_mean']:.4f} ({ft_full['rel_fro_dT_intact_vs_zeroed_pct']:.1f}% Fro) | "
            f"ΔNew={ft_full['delta_new_intact_minus_zeroed']['mean']:+.4f} ΔOld={ft_full['delta_old_intact_minus_zeroed']['mean']:+.4f} | "
            f"BW20%: max|ΔT|={ft_bw20['max_abs_dT_intact_vs_zeroed_mean']:.4f} ΔNew={ft_bw20['delta_new_intact_minus_zeroed']['mean']:+.4f} ΔOld={ft_bw20['delta_old_intact_minus_zeroed']['mean']:+.4f}",
            flush=True,
        )

        # ---- 4C. Acute Post-Training 7-Circuit Lesions (Graph-Topology Split, Zero Leakage!) ----
        m_intact = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=True)
        rng_a = np.random.default_rng(42)
        te_sub = list(test) if len(test) <= 2000 else [test[i] for i in sorted(rng_a.choice(len(test), 2000, replace=False))]
        adj_g: Dict[int, Set[int]] = defaultdict(set)
        for h, _, t in train:
            if h != t:
                adj_g[h].add(t)
                adj_g[t].add(h)
        reach_g, unreach_g = [], []
        for h, r, t in te_sub:
            n1 = adj_g[h]
            if t in n1 or any(t in adj_g[u] for u in n1):
                reach_g.append((h, r, t))
            else:
                unreach_g.append((h, r, t))

        acute_specs = [
            ("intact_acute", {}),
            ("acute_ca3", {"lesion_ca3": True}),
            ("acute_ca1_ec", {"lesion_ca1_ec": True}),
            ("acute_pfc_swr", {"lesion_pfc_swr": True}),
            ("acute_attractor", {"lesion_attractor": True}),
            ("acute_inhibition", {"lesion_inhibition": True}),
            ("acute_random_25pct_dims", {"_rand_drop": 0.25}),
        ]
        acute_res: Dict[str, Any] = {"n_topo_2hop_reach": len(reach_g), "n_topo_gt2hop_unreach": len(unreach_g), "conditions": {}}
        phi_g_bak = m_intact.Phi_grid.clone()
        phi_sr_bak = m_intact.Phi_sr.clone()
        for aname, ov in acute_specs:
            for sw in ("lesion_ca3", "lesion_ca1_ec", "lesion_pfc_swr", "lesion_attractor", "lesion_inhibition"):
                setattr(m_intact.cls_cfg, sw, bool(ov.get(sw, False)))
            m_intact.Phi_grid = phi_g_bak.clone()
            m_intact.Phi_sr = phi_sr_bak.clone()
            if "_rand_drop" in ov:
                g_r = torch.Generator(device=m_intact.device).manual_seed(42)
                keep = (torch.rand(m_intact.Phi_grid.shape[1], generator=g_r, device=m_intact.device) >= ov["_rand_drop"]).to(torch.float32)
                m_intact.Phi_grid.mul_(keep[None, :])
                m_intact.Phi_sr.mul_(keep[None, :])
            mr_r = m_intact.evaluate_filtered_gpu(reach_g, known_all, batch_size=bs)["ode"]["MRR"] if reach_g else 0.0
            mr_u = m_intact.evaluate_filtered_gpu(unreach_g, known_all, batch_size=bs)["ode"]["MRR"] if unreach_g else 0.0
            mr_n = m_intact.evaluate_filtered_gpu(te_sub, known_all, batch_size=bs, noise_std=1.2, noise_seed=101)["ode"]["MRR"]
            acute_res["conditions"][aname] = {
                "topo_2hop_reach_MRR": round(mr_r, 4),
                "topo_gt2hop_unreach_MRR": round(mr_u, 4),
                "noisy_s12_MRR": round(mr_n, 4),
            }
        out["acute_post_training_lesions"][name] = acute_res
        del m_intact
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


# ==============================================================================
# Suite 5: Static 1-Step/2-Step vs 24-Step + Dynamic Shock Recovery + ACh/RT + GraIL v1..v4
# ==============================================================================
def run_suite5_attractor_temporal_and_grail() -> Dict[str, Any]:
    print("\n================ SUITE 5: STATIC/TEMPORAL ATTRACTOR, ACh/RT & GRAIL v1..v4 ================", flush=True)
    out: Dict[str, Any] = {
        "attractor_static_vs_1step_and_temporal_shock": {},
        "maskfree_ach_and_rt": {},
        "grail_v1_to_v4": {},
    }

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_t = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        rng_q = np.random.default_rng(42)
        te_sub = list(test) if len(test) <= 2500 else [test[i] for i in sorted(rng_q.choice(len(test), 2500, replace=False))]
        head_cl = np.asarray([h for h, _, _ in te_sub], dtype=np.int64)

        m = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=True)

        # ---- 5A. Static 1-Step/2-Step/Shuffled/24-Step + Dynamic T=24 Mid-Trajectory Shock Recovery (3 noise seeds!) ----
        static_acc: Dict[str, List[np.ndarray]] = defaultdict(list)
        temp_acc: Dict[str, Dict[int, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
        eval_ticks: List[int] = []
        for ns in (101, 102, 103):
            ev_st = m.evaluate_attractor_static_and_temporal_gpu(
                te_sub, known_t, batch_size=bs, static_noise_std=1.2, stream_noise_std=1.2,
                shock_noise_std=3.0, shock_cue_scale=0.25, shock_start=12, shock_end=16, noise_seed=ns,
            )
            eval_ticks = ev_st["eval_ticks"]
            for k, arr in ev_st["static_rr"].items():
                static_acc[k].append(arr)
            for k, tdict in ev_st["temporal_rr"].items():
                for tk, arr in tdict.items():
                    temp_acc[k][tk].append(arr)

        st_mean = {k: np.mean(v, axis=0) for k, v in static_acc.items()}
        static_block = {
            "mrr": {k: round(float(arr.mean()), 5) for k, arr in st_mean.items()},
            "sig_24step_vs_uncoupled": _clustered_paired_bootstrap(st_mean["coupled_24step_ode"], st_mean["uncoupled_static"], head_cl),
            "sig_24step_vs_shuffled": _clustered_paired_bootstrap(st_mean["coupled_24step_ode"], st_mean["shuffled_24step_ode"], head_cl),
            "sig_24step_vs_one_step": _clustered_paired_bootstrap(st_mean["coupled_24step_ode"], st_mean["one_step_prop"], head_cl),
            "sig_24step_vs_two_step": _clustered_paired_bootstrap(st_mean["coupled_24step_ode"], st_mean["two_step_prop"], head_cl),
        }

        temp_block: Dict[str, Any] = {"eval_ticks": eval_ticks, "by_tick": {}}
        for tk in eval_ticks:
            tm = {k: np.mean(temp_acc[k][tk], axis=0) for k in temp_acc.keys()}
            temp_block["by_tick"][str(tk)] = {
                "mrr": {k: round(float(arr.mean()), 5) for k, arr in tm.items()},
                "sig_coupled_vs_one_step_frame": _clustered_paired_bootstrap(tm["coupled_24step_temporal"], tm["one_step_frame"], head_cl),
                "sig_coupled_vs_one_step_ema": _clustered_paired_bootstrap(tm["coupled_24step_temporal"], tm["one_step_ema_avg"], head_cl),
                "sig_coupled_vs_one_step_running_avg": _clustered_paired_bootstrap(tm["coupled_24step_temporal"], tm["one_step_running_avg"], head_cl),
                "sig_coupled_vs_uncoupled_leaky": _clustered_paired_bootstrap(tm["coupled_24step_temporal"], tm["uncoupled_leaky_temporal"], head_cl),
                "sig_coupled_vs_shuffled": _clustered_paired_bootstrap(tm["coupled_24step_temporal"], tm["shuffled_coupled_temporal"], head_cl),
            }

        out["attractor_static_vs_1step_and_temporal_shock"][name] = {
            "static_single_frame_sigma12": static_block,
            "temporal_stream_mid_shock_t12_15": temp_block,
        }
        print(
            f"  [Static  {name:9s}] Unc={static_block['mrr']['uncoupled_static']:.4f} | 1Step={static_block['mrr']['one_step_prop']:.4f} | "
            f"2Step={static_block['mrr']['two_step_prop']:.4f} | Shuf={static_block['mrr']['shuffled_24step_ode']:.4f} | "
            f"24Step={static_block['mrr']['coupled_24step_ode']:.4f} (vs1Step={static_block['sig_24step_vs_one_step']['mean_diff']:+.5f} p={static_block['sig_24step_vs_one_step']['p_value']:.4f})",
            flush=True,
        )
        t15 = temp_block["by_tick"]["15"]
        t17 = temp_block["by_tick"]["17"]
        t23 = temp_block["by_tick"]["23"]
        print(
            f"  [Shock15 {name:9s}] 1StepF={t15['mrr']['one_step_frame']:.4f} | 1StepEMA={t15['mrr']['one_step_ema_avg']:.4f} | "
            f"1StepAvg={t15['mrr']['one_step_running_avg']:.4f} | Leaky={t15['mrr']['uncoupled_leaky_temporal']:.4f} | "
            f"Shuf={t15['mrr']['shuffled_coupled_temporal']:.4f} | Coupled={t15['mrr']['coupled_24step_temporal']:.4f} "
            f"(vsEMA={t15['sig_coupled_vs_one_step_ema']['mean_diff']:+.4f} p={t15['sig_coupled_vs_one_step_ema']['p_value']:.4f}) | "
            f"Rec17: EMA={t17['mrr']['one_step_ema_avg']:.4f} vs Cpl={t17['mrr']['coupled_24step_temporal']:.4f} | Final23: EMA={t23['mrr']['one_step_ema_avg']:.4f} vs Cpl={t23['mrr']['coupled_24step_temporal']:.4f}",
            flush=True,
        )

        # ---- 5B. Mask-Free ACh Adaptive Gating + Per-Query Lyapunov + Leaky-Integrator RT ----
        noise_res: Dict[str, Any] = {}
        for cname_c, sigma, drop_p, n_seeds in (
            ("sigma_0.0", 0.0, 0.0, [101]),
            ("sigma_0.8", 0.8, 0.0, [101, 102, 103]),
            ("sigma_1.2", 1.2, 0.0, [101, 102, 103]),
            ("chan_drop_0.5", 0.0, 0.50, [101, 102, 103]),
        ):
            rr_a, rr_f, rr_s = [], [], []
            ach_m, ach_sd, ach_sat = [], [], []
            lyap_max_de, lyap_ok = -1e9, 100.0
            for ns in n_seeds:
                m.cls_cfg.ode_use_ach_gate = True
                ev_a = m.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, noise_std=sigma, channel_dropout_p=drop_p, noise_seed=ns, return_details=True)
                m.cls_cfg.ode_use_ach_gate = False
                ev_f = m.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, noise_std=sigma, channel_dropout_p=drop_p, noise_seed=ns, return_details=True)
                m.cls_cfg.ode_use_ach_gate = True
                rr_a.append(1.0 / ev_a["ranks_ode"])
                rr_f.append(1.0 / ev_f["ranks_ode"])
                rr_s.append(1.0 / ev_a["ranks_static"])
                ach_m.append(ev_a["ach_mean"])
                ach_sd.append(ev_a["ach_std"])
                ach_sat.append(ev_a["ach_sat_pct"])
                lyap_max_de = max(lyap_max_de, ev_a["per_query_lyapunov_max_dE"])
                lyap_ok = min(lyap_ok, ev_a["per_query_lyapunov_non_inc_pct"])
            r_a, r_f, r_s = np.mean(rr_a, axis=0), np.mean(rr_f, axis=0), np.mean(rr_s, axis=0)
            noise_res[cname_c] = {
                "static_MRR": round(float(r_s.mean()), 4),
                "fixed_ode_MRR": round(float(r_f.mean()), 4),
                "ach_ode_MRR": round(float(r_a.mean()), 4),
                "sig_ach_vs_static": _clustered_paired_bootstrap(r_a, r_s, head_cl),
                "sig_ach_vs_fixed": _clustered_paired_bootstrap(r_a, r_f, head_cl),
                "ach_mean": round(float(np.mean(ach_m)), 4),
                "ach_std": round(float(np.mean(ach_sd)), 4),
                "ach_sat_pct": round(float(np.mean(ach_sat)), 2),
                "per_query_lyapunov_max_dE": round(float(lyap_max_de), 6),
                "per_query_lyapunov_non_inc_pct": round(float(lyap_ok), 2),
            }

        m.cls_cfg.ode_use_ach_gate = True
        ev_c0 = m.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, noise_std=0.0, return_details=True)
        ev_l0 = m.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, noise_std=0.0, uncoupled_leaky=True, return_details=True)
        corr0 = (ev_c0["ranks_ode"] <= 1.0).astype(np.float64)
        out["maskfree_ach_and_rt"][name] = {
            "noise_maskfree_ach": noise_res,
            "rt_clean_same_target": {
                "coupled_neg_rt": _selective_metrics(corr0, -ev_c0["settling_time"]),
                "uncoupled_leaky_neg_rt": _selective_metrics(corr0, -ev_l0["settling_time"]),
                "static_top1": _selective_metrics(corr0, ev_c0["static_top1"]),
                "static_margin": _selective_metrics(corr0, ev_c0["static_margin"]),
                "coupled_timeout_pct": ev_c0["rt_timeout_pct"],
                "coupled_first_final_agree_pct": ev_c0["rt_first_final_agree_pct"],
            },
        }
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- 5C. Standard GraIL v1..v4 (Standard Realistic + Exact ULTRA Merged/Pessimistic + Target-Only!) ----
    for sk in GRAIL_SPLITS:
        gsp = load_grail_split(sk)
        gname = gsp["name"]
        N1, N2, M = gsp["N1"], gsp["N2"], gsp["M"]
        g1_tr = gsp["g1_train"]
        g2_sup, g2_va, g2_te = gsp["g2_support"], gsp["g2_valid"], gsp["g2_test"]
        gdim = min(192, max(16, min(N1, N2) - 2))

        known_fwd = build_filter_known(list(g2_sup), list(g2_va), list(g2_te))
        known_rev = _build_head_known(g2_sup, g2_va, g2_te, M)
        te_fwd = list(g2_te)
        te_rev = [(t, r + M, h) for h, r, t in g2_te]
        vt_fwd = list(g2_va) + list(g2_te)
        vt_rev = [(t, r + M, h) for h, r, t in vt_fwd]

        def _eval_grail(model: HPRCLSDynamics) -> Dict[str, float]:
            et = model.evaluate_filtered_gpu(te_fwd, known_fwd, tie_mode="realistic")["ode"]
            eh = model.evaluate_filtered_gpu(te_rev, known_rev, tie_mode="realistic")["ode"]
            ut = model.evaluate_filtered_gpu(vt_fwd, known_fwd, tie_mode="pessimistic")["ode"]
            uh = model.evaluate_filtered_gpu(vt_rev, known_rev, tie_mode="pessimistic")["ode"]
            return {
                "std_realistic_bidir_MRR": round(0.5 * (et["MRR"] + eh["MRR"]), 4),
                "std_realistic_H10": round(0.5 * (et["Hits@10"] + eh["Hits@10"]), 2),
                "ultra_merged_pessimistic_MRR": round(0.5 * (ut["MRR"] + uh["MRR"]), 4),
                "ultra_merged_pessimistic_H10": round(0.5 * (ut["Hits@10"] + uh["Hits@10"]), 2),
            }

        t0 = time.perf_counter()
        m_g1 = HPRCLSDynamics(N1, M, CLSDynamicsConfig(grid_dim=gdim)).fit(g1_tr, seed=42, consolidate_pc=True)
        fit_g1_s = time.perf_counter() - t0

        m_zs = copy.deepcopy(m_g1)
        w_zs = m_zs.wake_ingest(N2, g2_sup, disjoint_graph=True, remap_local_dynamics=False, seed=42)
        res_zs = _eval_grail(m_zs)
        res_zs["adapt_sec"] = w_zs["wake_sec"]
        del m_zs

        w_rm = m_g1.wake_ingest(N2, g2_sup, disjoint_graph=True, remap_local_dynamics=True, seed=42)
        res_rm = _eval_grail(m_g1)
        res_rm["adapt_sec"] = w_rm["wake_sec"]
        del m_g1

        t_tg = time.perf_counter()
        m_tgt = HPRCLSDynamics(N2, M, CLSDynamicsConfig(grid_dim=gdim)).fit(g2_sup, seed=42, consolidate_pc=True)
        tgt_s = time.perf_counter() - t_tg
        res_tgt = _eval_grail(m_tgt)
        res_tgt["fit_sec"] = round(tgt_s, 3)
        del m_tgt

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        out["grail_v1_to_v4"][gname] = {
            "N1": N1, "N2": N2, "M": M,
            "entity_overlap": gsp["entity_overlap"],
            "g1_fit_sec": round(fit_g1_s, 3),
            "cls_dynamics_zeroshot": res_zs,
            "cls_dynamics_local_remap": res_rm,
            "target_graph_only_refit": res_tgt,
            "transfer_delta_remap_minus_target_std": round(res_rm["std_realistic_bidir_MRR"] - res_tgt["std_realistic_bidir_MRR"], 4),
            "transfer_delta_remap_minus_target_ultra": round(res_rm["ultra_merged_pessimistic_MRR"] - res_tgt["ultra_merged_pessimistic_MRR"], 4),
        }
        print(
            f"  [GraIL   {gname:12s}] ZS={res_zs['std_realistic_bidir_MRR']:.4f}/{res_zs['ultra_merged_pessimistic_MRR']:.4f} | "
            f"Remap={res_rm['std_realistic_bidir_MRR']:.4f}/{res_rm['ultra_merged_pessimistic_MRR']:.4f} ({res_rm['adapt_sec']:.2f}s) | "
            f"TgtOnly={res_tgt['std_realistic_bidir_MRR']:.4f}/{res_tgt['ultra_merged_pessimistic_MRR']:.4f} ({tgt_s:.2f}s)",
            flush=True,
        )

    return out


def main() -> None:
    t_all = time.perf_counter()
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_cls_frozen_final.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    git_meta = _git_metadata()
    ast_check = _ast_banned_ops_check()
    ds_manifest = _dataset_manifest()

    res: Dict[str, Any] = {
        "metadata": {
            **git_meta,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "ast_check": ast_check,
            "dataset_manifest": ds_manifest,
            "config_snapshot": dataclasses.asdict(CLSDynamicsConfig()),
        }
    }
    print(f"=== HPRCLSDynamics Frozen Final Benchmark | commit={git_meta['git_short']} dirty={git_meta['git_dirty']} | dev={res['metadata']['device']} ===", flush=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["suite1_theory_parity_and_oja"] = run_suite1_theory_parity_and_oja()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["suite2_seen_regimes_and_batch_invariance"] = run_suite2_seen_regimes_and_batch_invariance()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["suite3_5seed_6wave_and_multihorizon_Gt"] = run_suite3_5seed_6wave_and_multihorizon_Gt()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["suite4_sleep_factorial_fast_trace_and_lesions"] = run_suite4_sleep_factorial_fast_trace_and_lesions()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["suite5_attractor_temporal_and_grail"] = run_suite5_attractor_temporal_and_grail()
    res["metadata"]["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== ALL 5 SUITES COMPLETE ({res['metadata']['total_wall_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
