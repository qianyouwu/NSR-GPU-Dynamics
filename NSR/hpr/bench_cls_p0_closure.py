"""GPT P0-1..P0-4 + Top P1 + Section-12 Counterfactual Marginal Sleep Gain (G_t) Closure Benchmark.

Directly addresses every P0 and high-priority P1 audit item from GPT's independent review of 2645cc9:
  Part 1 (P0-1, P1-2/3/4/8):
    - Mask-free ACh adaptive gating (self-loop mask excluded from valid-candidate stats!)
    - Paired head-clustered bootstrap for BOTH (ACh vs Static) AND (ACh vs Fixed-Gain)
    - Per-noise ACh mean/std/saturation%
    - Per-query exact discrete Lyapunov max_{q,t}[E_q(t+1)-E_q(t)] & non-increasing%
    - Uncoupled Leaky Integrator (dv/dt = -v + I) RT baseline on identical correctness target
    - First-crossing winner vs final-winner agreement% & timeout%
  Part 2 (P1-1):
    - Offline true Oja principal subspace error ||sin Theta(U_oja, U_exact)||_F / sqrt(d)
      and Rayleigh residual ||S U_oja - U_oja (U_oja^T S U_oja)||_F (eigsh strictly offline!)
  Part 3 (P0-2, P1-5/9, GPT Section 12 Counterfactual G_t):
    - Model-independent BFS-far (dist >= 4, strict unique-edge dedupe) 3-way matched-edge control
    - 6-Wave Decoupled-Factor Stream (decoupling Structural Shift vs New Entities vs Deletions!)
      comparing Deletion Trigger, New-Entity Ratio Trigger, Edge Count, Periodic, Random Budget,
      Always-Sleep, Wake-Only, and Endogenous CA1-Surprise CLS (Full 6-wave time-averaged metrics!)
    - 36-Point Counterfactual Marginal Sleep Gain G_t = M_sleep(t) - M_wake(t):
      Spearman rho(S_t, G_t) & AUROC predicting Pr(G_t > 0 | S_t) vs event shortcuts!
  Part 4 (P0-3, P1-6):
    - 4-Condition Causal Sleep Decomposition: Full Sleep vs Sleep-Without-Replay vs Replay-Only (Frozen Oja) vs Sham Sleep
    - 4 Matched-Budget Replay Strategy Comparisons (uniform, random, surprise, balanced_cls)
    - Acute Post-Training Lesion Matrix (single intact model severed at inference without retraining!)

Saves untouched JSON -> NSR/Results/hpr_bench_cls_p0_closure.json
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "NSR" / "NSR_assistant") not in sys.path:
    sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known  # noqa: E402
from NSR.hpr.bench_cls_dynamics import _auroc, _selective_metrics, load_kg_dataset  # noqa: E402
from NSR.hpr.bench_map_guided_swr import paired_bootstrap_ci  # noqa: E402
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics  # noqa: E402


def _spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import spearmanr
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    res = spearmanr(a, b)
    val = float(res.statistic) if hasattr(res, "statistic") else float(res[0])
    return 0.0 if math.isnan(val) else val


def _sample_bfs_far_cross_edges(
    base_edges: Sequence[Tuple[int, int, int]],
    base_ents: Set[int],
    rel_template: Sequence[Tuple[int, int, int]],
    n_target: int,
    *,
    min_dist: int = 4,
    seed: int = 42,
) -> List[Tuple[int, int, int]]:
    """Model-independent BFS-far cross-cluster bridge generator (ZERO dependence on Phi_grid!).
    Guarantees strict deduplication against existing edges AND among sampled edges!"""
    rng = np.random.default_rng(seed)
    adj: Dict[int, List[int]] = defaultdict(list)
    existing: Set[Tuple[int, int, int]] = set(base_edges)
    for h, _, t in base_edges:
        adj[h].append(t)
        adj[t].append(h)

    nodes = sorted(base_ents)
    if not nodes:
        return []

    # Precompute BFS distances from 48 random anchor nodes to find truly distant node pairs (dist >= min_dist)
    anchors = [int(nodes[i]) for i in rng.choice(len(nodes), size=min(48, len(nodes)), replace=False)]
    far_pairs: List[Tuple[int, int]] = []
    for src in anchors:
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            du = dist[u]
            if du >= min_dist + 2:
                continue
            for nb in adj[u]:
                if nb not in dist:
                    dist[nb] = du + 1
                    q.append(nb)
        far_nodes = [v for v in nodes if v != src and dist.get(v, 999) >= min_dist]
        if far_nodes:
            pick = rng.choice(len(far_nodes), size=min(len(far_nodes), max(20, n_target // 10)), replace=False)
            for idx in pick:
                far_pairs.append((src, int(far_nodes[int(idx)])))

    rng.shuffle(far_pairs)
    chosen: List[Tuple[int, int, int]] = []
    chosen_set: Set[Tuple[int, int, int]] = set()
    rel_list = [int(r) for _, r, _ in rel_template]
    if not rel_list:
        rel_list = [int(r) for _, r, _ in base_edges[:64]]

    # First pass over verified BFS-far pairs
    p_idx = 0
    for i in range(len(far_pairs)):
        if len(chosen) >= n_target:
            break
        u, v = far_pairs[i]
        r = rel_list[len(chosen) % len(rel_list)]
        cand = (u, r, v)
        if cand not in existing and cand not in chosen_set:
            chosen.append(cand)
            chosen_set.add(cand)
            p_idx += 1

    # Fallback if graph diameter < min_dist (e.g. dense KINSHIP): pick random unique non-existing edges among existing nodes
    tries = 0
    while len(chosen) < n_target and tries < n_target * 20:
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
    return chosen


# ==============================================================================
# Part 1 (P0-1, P1-2/3/4/8): Mask-Free ACh, Per-Query Lyapunov, Leaky Integrator RT
# ==============================================================================
def run_part1_p01_ach_and_rt() -> Dict[str, Any]:
    print("\n=== Part 1 (P0-1 + P1-2/3/4/8): Mask-Free ACh, Per-Query Lyapunov & Leaky-Integrator RT ===", flush=True)
    out: Dict[str, Any] = {}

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
        noise_res: Dict[str, Any] = {}
        conditions = [
            ("sigma_0.0", 0.0, 0.0, [101]),
            ("sigma_0.4", 0.4, 0.0, [101, 102, 103]),
            ("sigma_0.8", 0.8, 0.0, [101, 102, 103]),
            ("sigma_1.2", 1.2, 0.0, [101, 102, 103]),
            ("chan_drop_0.5", 0.0, 0.50, [101, 102, 103]),
        ]

        for cname_c, sigma, drop_p, n_seeds in conditions:
            rr_ach_l, rr_fix_l, rr_sta_l = [], [], []
            ach_means, ach_stds, ach_sats = [], [], []
            lyap_max_de, lyap_ok_pct = -1e9, 100.0
            for ns in n_seeds:
                m.cls_cfg.ode_use_ach_gate = True
                ev_a = m.evaluate_filtered_gpu(
                    te_sub, known_t, batch_size=bs, noise_std=sigma, channel_dropout_p=drop_p, noise_seed=ns, return_details=True
                )
                m.cls_cfg.ode_use_ach_gate = False
                ev_f = m.evaluate_filtered_gpu(
                    te_sub, known_t, batch_size=bs, noise_std=sigma, channel_dropout_p=drop_p, noise_seed=ns, return_details=True
                )
                m.cls_cfg.ode_use_ach_gate = True
                rr_ach_l.append(1.0 / ev_a["ranks_ode"])
                rr_fix_l.append(1.0 / ev_f["ranks_ode"])
                rr_sta_l.append(1.0 / ev_a["ranks_static"])
                ach_means.append(ev_a["ach_mean"])
                ach_stds.append(ev_a["ach_std"])
                ach_sats.append(ev_a["ach_sat_pct"])
                lyap_max_de = max(lyap_max_de, ev_a["per_query_lyapunov_max_dE"])
                lyap_ok_pct = min(lyap_ok_pct, ev_a["per_query_lyapunov_non_inc_pct"])

            rr_ach = np.mean(rr_ach_l, axis=0)
            rr_fix = np.mean(rr_fix_l, axis=0)
            rr_sta = np.mean(rr_sta_l, axis=0)
            sig_ach_vs_sta = paired_bootstrap_ci(rr_ach, rr_sta, clusters=head_cl)
            sig_fix_vs_sta = paired_bootstrap_ci(rr_fix, rr_sta, clusters=head_cl)
            sig_ach_vs_fix = paired_bootstrap_ci(rr_ach, rr_fix, clusters=head_cl)
            noise_res[cname_c] = {
                "static_MRR": round(float(rr_sta.mean()), 4),
                "fixed_ode_MRR": round(float(rr_fix.mean()), 4),
                "ach_ode_MRR": round(float(rr_ach.mean()), 4),
                "delta_ach_vs_static": round(float(rr_ach.mean() - rr_sta.mean()), 4),
                "delta_fixed_vs_static": round(float(rr_fix.mean() - rr_sta.mean()), 4),
                "delta_ach_vs_fixed": round(float(rr_ach.mean() - rr_fix.mean()), 4),
                "sig_ach_vs_static": sig_ach_vs_sta,
                "sig_fixed_vs_static": sig_fix_vs_sta,
                "sig_ach_vs_fixed": sig_ach_vs_fix,
                "ach_mean": round(float(np.mean(ach_means)), 4),
                "ach_std": round(float(np.mean(ach_stds)), 4),
                "ach_sat_pct": round(float(np.mean(ach_sats)), 2),
                "per_query_lyapunov_max_dE": round(float(lyap_max_de), 6),
                "per_query_lyapunov_non_inc_pct": round(float(lyap_ok_pct), 2),
            }
            print(
                f"  [{name:9s} {cname_c:13s}] Sta={rr_sta.mean():.4f} | Fix={rr_fix.mean():.4f} ({sig_fix_vs_sta['mean_diff']:+.4f}) | "
                f"ACh={rr_ach.mean():.4f} ({sig_ach_vs_sta['mean_diff']:+.4f}, vsFix={sig_ach_vs_fix['mean_diff']:+.4f} p={sig_ach_vs_fix['p_value']:.4f}) | "
                f"ACh={np.mean(ach_means):.3f}±{np.mean(ach_stds):.3f} sat={np.mean(ach_sats):.1f}% | LyapMaxdE={lyap_max_de:.2e} ({lyap_ok_pct:.1f}%)",
                flush=True,
            )

        # P1-3 + P1-4: Coupled Attractor RT vs Uncoupled Leaky Integrator RT on IDENTICAL target label!
        m.cls_cfg.ode_use_ach_gate = True
        ev_c0 = m.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, noise_std=0.0, return_details=True)
        ev_l0 = m.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, noise_std=0.0, uncoupled_leaky=True, return_details=True)
        ev_c8 = m.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, noise_std=0.8, noise_seed=101, return_details=True)
        ev_l8 = m.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, noise_std=0.8, noise_seed=101, uncoupled_leaky=True, return_details=True)

        # Evaluate ALL confidence signals against the EXACT SAME correctness target (corr_ode)!
        corr0 = (ev_c0["ranks_ode"] <= 1.0).astype(np.float64)
        corr8 = (ev_c8["ranks_ode"] <= 1.0).astype(np.float64)
        rt_block = {
            "clean_same_target_corr_ode": {
                "coupled_neg_rt": _selective_metrics(corr0, -ev_c0["settling_time"]),
                "uncoupled_leaky_neg_rt": _selective_metrics(corr0, -ev_l0["settling_time"]),
                "static_top1": _selective_metrics(corr0, ev_c0["static_top1"]),
                "static_margin": _selective_metrics(corr0, ev_c0["static_margin"]),
                "coupled_timeout_pct": ev_c0["rt_timeout_pct"],
                "coupled_first_final_agree_pct": ev_c0["rt_first_final_agree_pct"],
                "leaky_timeout_pct": ev_l0["rt_timeout_pct"],
                "leaky_first_final_agree_pct": ev_l0["rt_first_final_agree_pct"],
            },
            "noisy08_same_target_corr_ode": {
                "coupled_neg_rt": _selective_metrics(corr8, -ev_c8["settling_time"]),
                "uncoupled_leaky_neg_rt": _selective_metrics(corr8, -ev_l8["settling_time"]),
                "static_top1": _selective_metrics(corr8, ev_c8["static_top1"]),
                "static_margin": _selective_metrics(corr8, ev_c8["static_margin"]),
                "coupled_timeout_pct": ev_c8["rt_timeout_pct"],
                "coupled_first_final_agree_pct": ev_c8["rt_first_final_agree_pct"],
            },
        }
        print(
            f"  [{name:9s} RT SameTarget] Clean AUROC: CoupledRT={rt_block['clean_same_target_corr_ode']['coupled_neg_rt']['auroc']:.4f} | "
            f"LeakyRT={rt_block['clean_same_target_corr_ode']['uncoupled_leaky_neg_rt']['auroc']:.4f} | "
            f"Top1={rt_block['clean_same_target_corr_ode']['static_top1']['auroc']:.4f} | "
            f"Agree={ev_c0['rt_first_final_agree_pct']:.1f}% Timeout={ev_c0['rt_timeout_pct']:.1f}%",
            flush=True,
        )
        out[name] = {"noise_maskfree_ach": noise_res, "rt_diagnostics": rt_block}
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


# ==============================================================================
# Part 2 (P1-1): Offline True Oja Principal Subspace Error & Rayleigh Residual
# ==============================================================================
def run_part2_p11_oja_subspace_error() -> Dict[str, Any]:
    print("\n=== Part 2 (P1-1): Offline True Oja Principal Subspace Alignment vs Exact eigsh ===", flush=True)
    out: Dict[str, Any] = {}
    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train = ds["train"]
        m = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=False)
        U_oja = m.V_grid.detach().cpu().numpy().astype(np.float64)
        d = U_oja.shape[1]

        # Build exact symmetric normalized adjacency S_sym in scipy.sparse (strictly offline evaluation!)
        P_t, _ = m._build_p_sym_sparse()
        P_coo = P_t.coalesce()
        idx = P_coo.indices().cpu().numpy()
        val = P_coo.values().cpu().numpy().astype(np.float64)
        S_sp = sp.csr_matrix((val, (idx[0], idx[1])), shape=(N, N))

        # 1. Rayleigh residual ||S U_oja - U_oja (U_oja^T S U_oja)||_F
        SU = S_sp @ U_oja
        H_oja = U_oja.T @ SU
        rayleigh_res = float(np.linalg.norm(SU - U_oja @ H_oja, ord="fro"))
        rayleigh_rel = rayleigh_res / max(1e-12, float(np.linalg.norm(SU, ord="fro")))
        ortho_err = float(np.linalg.norm(U_oja.T @ U_oja - np.eye(d), ord="fro"))

        # 2. Exact top-d eigenspace via eigsh (strictly offline reference!)
        evals_ex, U_ex = spla.eigsh(S_sp, k=min(d + 1, N - 2), which="LA", tol=1e-4, maxiter=2000)
        ord_ex = np.argsort(-evals_ex)
        evals_ex = evals_ex[ord_ex]
        U_ex_d = U_ex[:, ord_ex[:d]]
        sin_fro = float(np.linalg.norm(U_oja - U_ex_d @ (U_ex_d.T @ U_oja), ord="fro"))
        # Also top-16 leading subspace alignment (dominant coarse cognitive-map modes!)
        d16 = min(16, d)
        sin_top16 = float(np.linalg.norm(U_ex_d[:, :d16] - U_oja @ (U_oja.T @ U_ex_d[:, :d16]), ord="fro")) / math.sqrt(d16)
        # Captured spectral energy ratio: tr(U_oja^T S U_oja) / tr(U_ex^T S U_ex)
        tr_oja = float(np.trace(H_oja))
        tr_ex = float(np.sum(evals_ex[:d]))
        gap_d = float(evals_ex[d - 1] - evals_ex[d]) if len(evals_ex) > d else 0.0

        out[name] = {
            "N": N, "d": d,
            "oja_ortho_err_fro": round(ortho_err, 8),
            "rayleigh_residual_fro": round(rayleigh_res, 5),
            "rayleigh_residual_rel": round(rayleigh_rel, 5),
            "sin_theta_fro_full_d": round(sin_fro, 5),
            "sin_theta_rms_full_d": round(sin_fro / math.sqrt(d), 5),
            "sin_theta_rms_top16_capture": round(sin_top16, 5),
            "spectral_energy_capture_pct": round(100.0 * tr_oja / max(1e-12, tr_ex), 3),
            "cutoff_eigengap_delta_d": round(gap_d, 6),
        }
        print(
            f"  [Oja {name:9s} d={d}] ortho={ortho_err:.1e} | rayleigh_rel={rayleigh_rel:.4f} | "
            f"sinTheta_rms(d)={sin_fro/math.sqrt(d):.4f} | top16_rms={sin_top16:.4f} | "
            f"energy={100.0*tr_oja/max(1e-12,tr_ex):.2f}% | gap_d={gap_d:.5f}",
            flush=True,
        )
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


# ==============================================================================
# Part 3 (P0-2 + P1-5/9 + GPT Sec 12 Counterfactual G_t): Decoupled Streams!
# ==============================================================================
def run_part3_p02_decoupled_streams_and_Gt() -> Dict[str, Any]:
    print("\n=== Part 3 (P0-2 + P1-5/9 + GPT Sec 12 G_t): Model-Independent Bridges, Decoupled Streams & Counterfactual G_t ===", flush=True)
    out: Dict[str, Any] = {"model_independent_3way_control": {}, "decoupled_6wave_streams": {}, "counterfactual_Gt_analysis": {}}

    ctrl_names = (
        "wake_fast_only",
        "deletion_trigger",
        "new_entity_ratio_trigger",
        "raw_edge_count_trigger",
        "periodic_every_2waves",
        "random_budget_matched",
        "always_sleep_6of6",
        "cls_pe_gated_novelty_tag",
    )

    for name in ("WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 128

        # 3A. Model-Independent BFS-Far (dist >= 4, strict unique edges) 3-way matched-edge control!
        rng0 = np.random.default_rng(42)
        deg = defaultdict(int)
        for h, _, t in train:
            deg[h] += 1
            deg[t] += 1
        perm_e = rng0.permutation(sorted(deg.keys())).tolist()
        n0 = int(round(0.60 * len(perm_e)))
        base_ents0 = set(perm_e[:n0])
        nov_ents0 = set(perm_e[n0 : n0 + int(round(0.15 * len(perm_e)))])
        base_all0 = [e for e in train if e[0] in base_ents0 and e[2] in base_ents0]
        rng0.shuffle(base_all0)
        k_m = max(400, int(round(0.045 * len(base_all0))))
        fam0 = base_all0[:k_m]
        t0_e0 = base_all0[k_m:]
        seen_n0 = base_ents0 | nov_ents0
        nov0 = [e for e in train if (e[0] in nov_ents0 or e[2] in nov_ents0) and (e[0] in seen_n0 and e[2] in seen_n0)]
        e_match = min(len(fam0), len(nov0))
        fam0 = fam0[:e_match]
        nov0 = nov0[:e_match]
        bfs_far0 = _sample_bfs_far_cross_edges(t0_e0, base_ents0, fam0, e_match, min_dist=4, seed=42)
        assert len(set(bfs_far0) - set(t0_e0)) == e_match, "Strict unique edge count check!"

        m_b = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(t0_e0, seed=42, consolidate_pc=True)
        m_f, m_c, m_n = copy.deepcopy(m_b), copy.deepcopy(m_b), copy.deepcopy(m_b)
        ifam = m_f.wake_ingest(N, fam0, seed=42)
        icrs = m_c.wake_ingest(N, bfs_far0, seed=42)
        inov = m_n.wake_ingest(N, nov0, seed=42)
        out["model_independent_3way_control"][name] = {
            "exact_unique_new_edges": e_match,
            "baseline_ca1_surprise": round(float(m_b.baseline_ca1_surprise), 5),
            "familiar_0unseen": ifam,
            "bfs_far_model_independent_0unseen": icrs,
            "novel_unseen": inov,
            "sleep_pressure_ratio_bfs_over_fam": round(icrs["sleep_pressure"] / max(1e-6, ifam["sleep_pressure"]), 2),
            "sleep_pressure_ratio_nov_over_fam": round(inov["sleep_pressure"] / max(1e-6, ifam["sleep_pressure"]), 2),
        }
        print(
            f"  [Model-Indep BFS-Far {name:9s} |ΔE_uniq|={e_match}] Fam(0u): Surp={ifam['ca1_surprise']:.4f} S={ifam['sleep_pressure']:.4f} ({ifam['should_sleep']}) | "
            f"BFS-Far(0u): Surp={icrs['ca1_surprise']:.4f} S={icrs['sleep_pressure']:.4f} ({icrs['should_sleep']}) [{icrs['sleep_pressure']/max(1e-6,ifam['sleep_pressure']):.2f}x] | "
            f"Novel: Surp={inov['ca1_surprise']:.4f} S={inov['sleep_pressure']:.4f} ({inov['should_sleep']})",
            flush=True,
        )
        del m_b, m_f, m_c, m_n

        # 3B. 6-Wave Decoupled-Factor Stream + GPT Section 12 Counterfactual Marginal Sleep Gain G_t (3 Seeds!)
        per_seed_ctrl: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ctrl_names}
        gt_records: List[Dict[str, Any]] = []

        for seed in (42, 43, 44):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(sorted(deg.keys())).tolist()
            ne = len(perm)
            n_base = int(round(0.58 * ne))
            n_small = int(round(0.03 * ne))  # Wave B: benign small peripheral new entities!
            n_big = int(round(0.18 * ne))    # Wave E: major novel entity shock!
            base_ents = set(perm[:n_base])
            small_new = set(perm[n_base : n_base + n_small])
            big_new = set(perm[n_base + n_small : n_base + n_small + n_big])

            base_all = [e for e in train if e[0] in base_ents and e[2] in base_ents]
            rng.shuffle(base_all)
            k_calm = max(100, int(round(0.015 * len(base_all))))
            w_calm_add = base_all[:k_calm]
            t0_edges = base_all[k_calm:]

            # Wave A: Pure Structural Shift (0 new entities, 0 deletions!): +10% model-independent BFS-far bridges!
            k_struct_a = max(300, int(round(0.10 * len(t0_edges))))
            wA_add = _sample_bfs_far_cross_edges(t0_edges, base_ents, t0_edges, k_struct_a, min_dist=4, seed=seed + 10)
            # Wave B: Small New Entities, 0 deletions (weak shift!)
            seen_b = base_ents | small_new
            wB_add = [e for e in train if (e[0] in small_new or e[2] in small_new) and (e[0] in seen_b and e[2] in seen_b)]
            # Wave C: Pure Minor Deletion, 0 new entities, weak shift!
            t0_shuf = list(t0_edges)
            rng.shuffle(t0_shuf)
            k_del_c = max(20, int(round(0.005 * len(t0_edges))))
            wC_del = t0_shuf[:k_del_c]
            # Wave D: Calm Familiar (0 new, 0 del, weak shift)
            wD_add = w_calm_add
            # Wave E: Major Novel Shock + Deletion!
            seen_e = seen_b | big_new
            wE_add = [e for e in train if (e[0] in big_new or e[2] in big_new) and (e[0] in seen_e and e[2] in seen_e)]
            k_del_e = max(40, int(round(0.012 * len(t0_edges))))
            wE_del = t0_shuf[k_del_c : k_del_c + k_del_e]
            # Wave F: Structural Shift + Deletion (0 new entities!)
            k_struct_f = max(250, int(round(0.08 * len(t0_edges))))
            wF_add = _sample_bfs_far_cross_edges(t0_edges + wA_add, base_ents, t0_edges, k_struct_f, min_dist=4, seed=seed + 20)
            k_del_f = max(30, int(round(0.010 * len(t0_edges))))
            wF_del = t0_shuf[k_del_c + k_del_e : k_del_c + k_del_e + k_del_f]

            waves = [
                {"wave": 1, "tag": "A_pure_struct_0new_0del", "new_ents": set(), "add": wA_add, "del": []},
                {"wave": 2, "tag": "B_small_new_0del", "new_ents": small_new, "add": wB_add, "del": []},
                {"wave": 3, "tag": "C_minor_del_0new", "new_ents": set(), "add": [], "del": wC_del},
                {"wave": 4, "tag": "D_calm_fam_0new_0del", "new_ents": set(), "add": wD_add, "del": []},
                {"wave": 5, "tag": "E_major_novel_del", "new_ents": big_new, "add": wE_add, "del": wE_del},
                {"wave": 6, "tag": "F_struct_del_0new", "new_ents": set(), "add": wF_add, "del": wF_del},
            ]

            ret_te = [e for e in test if e[0] in base_ents and e[2] in base_ents]
            if len(ret_te) > 1000:
                ret_te = [ret_te[i] for i in sorted(rng.choice(len(ret_te), 1000, replace=False))]

            m_t0 = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(t0_edges, seed=seed, consolidate_pc=True)
            t0_ret = m_t0.evaluate_filtered_gpu(ret_te, known_all, batch_size=bs)["ode"]["MRR"]

            # --- Counterfactual Marginal Sleep Gain G_t along live CLS trajectory! ---
            m_cf = copy.deepcopy(m_t0)
            act_cf = set(base_ents)
            for w in waves:
                act_cf |= w["new_ents"]
                wi_cf = m_cf.wake_ingest(N, w["add"], w["del"], seed=seed + w["wave"])
                # Build unified future evaluation window: retained t=0 queries + active new queries
                act_new_q = [e for e in test if (e[0] in act_cf and e[2] in act_cf) and (e[0] not in base_ents or e[2] not in base_ents)][:500]
                eval_win = ret_te[:600] + act_new_q
                # Twin B: Stay Awake
                mrr_awake = m_cf.evaluate_filtered_gpu(eval_win, known_all, batch_size=bs)["ode"]["MRR"]
                mrr_old_awake = m_cf.evaluate_filtered_gpu(ret_te[:600], known_all, batch_size=bs)["ode"]["MRR"]
                # Twin A: Sleep Now (on exact clone!)
                m_twin = copy.deepcopy(m_cf)
                sl_t = m_twin.sleep_consolidate(seed=seed + w["wave"])
                mrr_sleep = m_twin.evaluate_filtered_gpu(eval_win, known_all, batch_size=bs)["ode"]["MRR"]
                mrr_old_sleep = m_twin.evaluate_filtered_gpu(ret_te[:600], known_all, batch_size=bs)["ode"]["MRR"]
                g_all = mrr_sleep - mrr_awake
                g_old = mrr_old_sleep - mrr_old_awake
                n_add_w = len(w["add"])
                nov_ratio = (
                    sum(1 for h, _, t in w["add"] if h in w["new_ents"] or t in w["new_ents"]) / float(max(1, n_add_w))
                )
                gt_records.append({
                    "dataset": name, "seed": seed, "wave": w["wave"], "tag": w["tag"],
                    "sleep_pressure_S_t": wi_cf["sleep_pressure"],
                    "ca1_surprise": wi_cf["ca1_surprise"],
                    "has_deletion": int(len(w["del"]) > 0),
                    "novel_entity_edge_ratio": round(nov_ratio, 4),
                    "n_added_edges": n_add_w,
                    "G_t_all_MRR": round(g_all, 5),
                    "G_t_old_MRR": round(g_old, 5),
                    "sleep_sec": sl_t["sleep_sec"],
                })
                # Advance trajectory following CLS controller!
                if wi_cf["should_sleep"]:
                    m_cf = m_twin
                else:
                    del m_twin
            del m_cf

            # --- Run all 8 controllers across full 6-wave decoupled stream (report ALL 6 waves!) ---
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

            act_ents = set(base_ents)
            for w in waves:
                wi = w["wave"]
                act_ents |= w["new_ents"]
                ec_acc += len(w["add"])
                ec_fire = ec_acc >= ec_thresh
                if ec_fire:
                    ec_acc = 0
                del_fire = len(w["del"]) > 0
                nov_frac = sum(1 for h, _, t in w["add"] if h in w["new_ents"] or t in w["new_ents"]) / float(max(1, len(w["add"])))
                nov_fire = nov_frac > 0.30

                act_new_q = [e for e in test if (e[0] in act_ents and e[2] in act_ents) and (e[0] not in base_ents or e[2] not in base_ents)][:800]
                wave_new_q = [e for e in test if (e[0] in w["new_ents"] or e[2] in w["new_ents"]) and (e[0] in act_ents and e[2] in act_ents)][:800] if w["new_ents"] else []

                for cname in ctrl_names:
                    mc = models[cname]
                    winfo = mc.wake_ingest(N, w["add"], w["del"], seed=seed + wi)
                    adapt_s[cname] += winfo["wake_sec"]
                    do_slp = False
                    if cname == "deletion_trigger":
                        do_slp = del_fire
                    elif cname == "new_entity_ratio_trigger":
                        do_slp = nov_fire
                    elif cname == "raw_edge_count_trigger":
                        do_slp = ec_fire
                    elif cname == "periodic_every_2waves":
                        do_slp = (wi % 2 == 0)
                    elif cname == "random_budget_matched":
                        do_slp = (wi in rand_sleep_waves)
                    elif cname == "always_sleep_6of6":
                        do_slp = True
                    elif cname == "cls_pe_gated_novelty_tag":
                        do_slp = bool(winfo["should_sleep"])

                    if do_slp:
                        sinfo = mc.sleep_consolidate(seed=seed + wi)
                        adapt_s[cname] += sinfo["sleep_sec"]
                        slp_cnt[cname] += 1
                        slp_wav[cname].append(wi)

                    old_m = mc.evaluate_filtered_gpu(ret_te, known_all, batch_size=bs)["ode"]["MRR"]
                    old_all6[cname].append(old_m)
                    comb_q = ret_te[:600] + act_new_q[:400]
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
                    "full_6wave_mean_old_MRR": round(mo, 4),
                    "full_6wave_mean_active_MRR": round(ma, 4),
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

        # Aggregate decoupled stream
        agg_c: Dict[str, Any] = {}
        print(f"\n  --- [{name} Decoupled 6-Wave Stream (Full 6-Wave Mean across 3 Seeds)] ---", flush=True)
        for cname in ctrl_names:
            rows = per_seed_ctrl[cname]
            agg_c[cname] = {
                "full_6wave_old_MRR_mean": round(float(np.mean([r["full_6wave_mean_old_MRR"] for r in rows])), 4),
                "full_6wave_active_MRR_mean": round(float(np.mean([r["full_6wave_mean_active_MRR"] for r in rows])), 4),
                "new_ent_MRR_mean": round(float(np.mean([r["new_ent_MRR"] for r in rows])), 4),
                "full_6wave_sp_hmean": round(float(np.mean([r["full_6wave_sp_hmean"] for r in rows])), 4),
                "sleep_triggers_mean": round(float(np.mean([r["sleep_triggers"] for r in rows])), 2),
                "sleep_waves_seed42": rows[0]["sleep_waves"],
                "cum_adapt_sec_mean": round(float(np.mean([r["cum_adapt_sec"] for r in rows])), 3),
                "per_seed": rows,
            }
            a = agg_c[cname]
            print(
                f"    {cname:25s}: Full6Old={a['full_6wave_old_MRR_mean']:.4f} | Full6Act={a['full_6wave_active_MRR_mean']:.4f} | "
                f"New={a['new_ent_MRR_mean']:.4f} | HMean={a['full_6wave_sp_hmean']:.4f} | Slp={a['sleep_triggers_mean']:.1f}/6 {a['sleep_waves_seed42']} | {a['cum_adapt_sec_mean']:.2f}s",
                flush=True,
            )
        out["decoupled_6wave_streams"][name] = agg_c

        # Aggregate Counterfactual Marginal Sleep Gain G_t analysis!
        S_arr = np.array([r["sleep_pressure_S_t"] for r in gt_records], dtype=np.float64)
        del_arr = np.array([r["has_deletion"] for r in gt_records], dtype=np.float64)
        nov_arr = np.array([r["novel_entity_edge_ratio"] for r in gt_records], dtype=np.float64)
        cnt_arr = np.array([r["n_added_edges"] for r in gt_records], dtype=np.float64)
        g_all_arr = np.array([r["G_t_all_MRR"] for r in gt_records], dtype=np.float64)
        g_old_arr = np.array([r["G_t_old_MRR"] for r in gt_records], dtype=np.float64)
        y_pos_all = (g_all_arr > 0.002).astype(np.int32)
        y_pos_old = (g_old_arr > 0.002).astype(np.int32)
        gt_summary = {
            "n_decision_points": len(gt_records),
            "frac_worthwhile_all_gt_002": round(float(y_pos_all.mean()), 4),
            "frac_worthwhile_old_gt_002": round(float(y_pos_old.mean()), 4),
            "spearman_rho_vs_G_all": {
                "sleep_pressure_S_t": round(_spearman_rho(S_arr, g_all_arr), 4),
                "deletion_flag": round(_spearman_rho(del_arr, g_all_arr), 4),
                "novel_entity_ratio": round(_spearman_rho(nov_arr, g_all_arr), 4),
                "edge_count": round(_spearman_rho(cnt_arr, g_all_arr), 4),
            },
            "spearman_rho_vs_G_old": {
                "sleep_pressure_S_t": round(_spearman_rho(S_arr, g_old_arr), 4),
                "deletion_flag": round(_spearman_rho(del_arr, g_old_arr), 4),
                "novel_entity_ratio": round(_spearman_rho(nov_arr, g_old_arr), 4),
                "edge_count": round(_spearman_rho(cnt_arr, g_old_arr), 4),
            },
            "auroc_predict_G_all_gt_002": {
                "sleep_pressure_S_t": round(_auroc(y_pos_all, S_arr), 4),
                "deletion_flag": round(_auroc(y_pos_all, del_arr), 4),
                "novel_entity_ratio": round(_auroc(y_pos_all, nov_arr), 4),
                "edge_count": round(_auroc(y_pos_all, cnt_arr), 4),
            },
            "auroc_predict_G_old_gt_002": {
                "sleep_pressure_S_t": round(_auroc(y_pos_old, S_arr), 4),
                "deletion_flag": round(_auroc(y_pos_old, del_arr), 4),
                "novel_entity_ratio": round(_auroc(y_pos_old, nov_arr), 4),
                "edge_count": round(_auroc(y_pos_old, cnt_arr), 4),
            },
            "records": gt_records,
        }
        print(
            f"  [Counterfactual G_t {name:9s} n={len(gt_records)}] Spearman(G_all): S_t={gt_summary['spearman_rho_vs_G_all']['sleep_pressure_S_t']:.3f} vs "
            f"Del={gt_summary['spearman_rho_vs_G_all']['deletion_flag']:.3f} / Nov={gt_summary['spearman_rho_vs_G_all']['novel_entity_ratio']:.3f} / Cnt={gt_summary['spearman_rho_vs_G_all']['edge_count']:.3f} | "
            f"AUROC(G_all>0.002): S_t={gt_summary['auroc_predict_G_all_gt_002']['sleep_pressure_S_t']:.3f} vs Del={gt_summary['auroc_predict_G_all_gt_002']['deletion_flag']:.3f} / Nov={gt_summary['auroc_predict_G_all_gt_002']['novel_entity_ratio']:.3f}",
            flush=True,
        )
        out["counterfactual_Gt_analysis"][name] = gt_summary

    return out


# ==============================================================================
# Part 4 (P0-3 + P1-6): Causal Sleep Decomposition + Replay Strategies + Acute Lesions
# ==============================================================================
def run_part4_p03_causal_sleep_and_acute_lesions() -> Dict[str, Any]:
    print("\n=== Part 4 (P0-3 + P1-6): Causal Sleep Decomposition, Replay Ablations & Acute Lesions ===", flush=True)
    out: Dict[str, Any] = {"causal_sleep_decomposition": {}, "acute_post_training_lesions": {}}

    sleep_specs = [
        ("full_sleep_balanced_cls", {"do_oja": True, "replay_mode": "balanced_cls", "do_slow_update": True}),
        ("sleep_without_replay", {"do_oja": True, "replay_mode": "no_replay_new_only", "do_slow_update": True}),
        ("replay_only_frozen_oja", {"do_oja": False, "replay_mode": "balanced_cls", "do_slow_update": True}),
        ("sham_sleep_matched_compute", {"do_oja": True, "replay_mode": "balanced_cls", "do_slow_update": False}),
        ("replay_uniform_all", {"do_oja": True, "replay_mode": "uniform_all", "do_slow_update": True}),
        ("replay_random_sub", {"do_oja": True, "replay_mode": "random_sub", "do_slow_update": True}),
        ("replay_surprise_prioritized", {"do_oja": True, "replay_mode": "surprise_prioritized", "do_slow_update": True}),
    ]

    for name in ("WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 128

        # 4A. 3-Seed Causal Sleep Decomposition across 2 Shock Waves (evaluating W1AfterW2 + OldRet + W2New!)
        per_cond: Dict[str, List[Dict[str, float]]] = {s[0]: [] for s in sleep_specs}
        deg = defaultdict(int)
        for h, _, t in train:
            deg[h] += 1
            deg[t] += 1
        all_ents = sorted(deg.keys())

        for seed in (42, 43, 44):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(all_ents).tolist()
            n0 = int(round(0.55 * len(perm)))
            n1 = int(round(0.20 * len(perm)))
            e0 = set(perm[:n0])
            e1 = set(perm[n0 : n0 + n1])
            e2 = set(perm[n0 + n1 :])
            tr0 = [e for e in train if e[0] in e0 and e[2] in e0]
            s1 = e0 | e1
            tr1 = [e for e in train if (e[0] in e1 or e[2] in e1) and (e[0] in s1 and e[2] in s1)]
            tr2 = [e for e in train if (e[0] in e2 or e[2] in e2)]

            ret_q = [e for e in test if e[0] in e0 and e[2] in e0][:1000]
            w1_q = [e for e in test if (e[0] in e1 or e[2] in e1) and (e[0] in s1 and e[2] in s1)][:1000]
            w2_q = [e for e in test if (e[0] in e2 or e[2] in e2)][:1000]

            m_base = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(tr0, seed=seed, consolidate_pc=True)
            for sname, skw in sleep_specs:
                mc = copy.deepcopy(m_base)
                # Wave 1 Wake + Sleep(condition)
                mc.wake_ingest(N, tr1, seed=seed + 1)
                sl1 = mc.sleep_consolidate(seed=seed + 1, **skw)
                # Wave 2 Wake (overwrites fast hippocampal trace unless Wave 1 was consolidated!)
                mc.wake_ingest(N, tr2, seed=seed + 2)
                w1_surv = mc.evaluate_filtered_gpu(w1_q, known_all, batch_size=bs)["ode"]["MRR"]
                # Wave 2 Sleep(condition)
                sl2 = mc.sleep_consolidate(seed=seed + 2, **skw)
                old_ret = mc.evaluate_filtered_gpu(ret_q, known_all, batch_size=bs)["ode"]["MRR"]
                w2_mrr = mc.evaluate_filtered_gpu(w2_q, known_all, batch_size=bs)["ode"]["MRR"]
                w1_final = mc.evaluate_filtered_gpu(w1_q, known_all, batch_size=bs)["ode"]["MRR"]
                hmean = (3.0) / (1.0 / max(1e-6, old_ret) + 1.0 / max(1e-6, w1_surv) + 1.0 / max(1e-6, w2_mrr))
                per_cond[sname].append({
                    "w1_survival_after_w2": round(w1_surv, 4),
                    "w1_after_s2": round(w1_final, 4),
                    "old_retained_MRR": round(old_ret, 4),
                    "w2_new_MRR": round(w2_mrr, 4),
                    "tri_harmonic_mean": round(hmean, 4),
                    "sleep_sec": round(sl1["sleep_sec"] + sl2["sleep_sec"], 3),
                })
                del mc
            del m_base
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        agg_slp: Dict[str, Any] = {}
        print(f"\n  --- [{name} P0-3 Causal Sleep Decomposition (3 Seeds)] ---", flush=True)
        for sname, _ in sleep_specs:
            rows = per_cond[sname]
            agg_slp[sname] = {
                "w1_survival_mean": round(float(np.mean([r["w1_survival_after_w2"] for r in rows])), 4),
                "w1_survival_std": round(float(np.std([r["w1_survival_after_w2"] for r in rows], ddof=1)), 4),
                "old_retained_mean": round(float(np.mean([r["old_retained_MRR"] for r in rows])), 4),
                "old_retained_std": round(float(np.std([r["old_retained_MRR"] for r in rows], ddof=1)), 4),
                "w2_new_mean": round(float(np.mean([r["w2_new_MRR"] for r in rows])), 4),
                "tri_harmonic_mean": round(float(np.mean([r["tri_harmonic_mean"] for r in rows])), 4),
                "sleep_sec_mean": round(float(np.mean([r["sleep_sec"] for r in rows])), 3),
                "per_seed": rows,
            }
            a = agg_slp[sname]
            print(
                f"    {sname:28s}: W1Surv={a['w1_survival_mean']:.4f}±{a['w1_survival_std']:.4f} | "
                f"OldRet={a['old_retained_mean']:.4f}±{a['old_retained_std']:.4f} | W2New={a['w2_new_mean']:.4f} | "
                f"TriHM={a['tri_harmonic_mean']:.4f} | {a['sleep_sec_mean']:.2f}s",
                flush=True,
            )
        out["causal_sleep_decomposition"][name] = agg_slp

        # 4B. Acute Post-Training Lesion Matrix (P1-6: ONE intact trained model, acutely severed at inference!)
        m_intact = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=True)
        rng_a = np.random.default_rng(42)
        te_sub = list(test) if len(test) <= 2000 else [test[i] for i in sorted(rng_a.choice(len(test), 2000, replace=False))]
        # Classify Reachable vs Unreachable strictly by graph topology (2-hop BFS in undirected train graph, ZERO model leakage!)
        adj_g: Dict[int, Set[int]] = defaultdict(set)
        for h, _, t in train:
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
        print(f"\n  --- [{name} P1-6 Acute Post-Training Lesions (Graph-Topology Split: <=2hop={len(reach_g)}, >2hop={len(unreach_g)})] ---", flush=True)
        phi_g_bak = m_intact.Phi_grid.clone()
        phi_sr_bak = m_intact.Phi_sr.clone()
        for aname, ov in acute_specs:
            # Reset switches
            for sw in ("lesion_ca3", "lesion_ca1_ec", "lesion_pfc_swr", "lesion_attractor", "lesion_inhibition"):
                setattr(m_intact.cls_cfg, sw, bool(ov.get(sw, False)))
            m_intact.Phi_grid = phi_g_bak.clone()
            m_intact.Phi_sr = phi_sr_bak.clone()
            if "_rand_drop" in ov:
                g_r = torch.Generator(device=m_intact.device)
                g_r.manual_seed(42)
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
            print(f"    {aname:24s}: Topo<=2h={mr_r:.4f} | Topo>2h={mr_u:.4f} | Noisy1.2={mr_n:.4f}", flush=True)
        out["acute_post_training_lesions"][name] = acute_res
        del m_intact
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def main() -> None:
    t0 = time.perf_counter()
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_cls_p0_closure.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    res["part2_p11_oja_principal_subspace"] = run_part2_p11_oja_subspace_error()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part4_p03_causal_sleep_and_acute_lesions"] = run_part4_p03_causal_sleep_and_acute_lesions()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part1_p01_ach_maskfree_and_rt"] = run_part1_p01_ach_and_rt()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res["part3_p02_decoupled_streams_and_Gt"] = run_part3_p02_decoupled_streams_and_Gt()
    res["total_wall_sec"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved P0 closure results ({res['total_wall_sec']}s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
