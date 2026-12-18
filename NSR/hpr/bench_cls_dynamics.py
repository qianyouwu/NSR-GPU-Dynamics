"""Comprehensive 5-Pillar Neuro-Dynamics & CLS Benchmark Suite for HPRCLSDynamics.

Covers:
  Exp 0: Theorem 1 Counterexample Reproduction (GPT's 4-node graph) & Fixed Half-Gap Proof Verification (1,000 graphs)
  Exp 1: Pure Local Neural Dynamics Parity & Speed vs Closed-Form Reference (KINSHIP, WN18RR, FB15K-237)
  Exp 2: Functional Cognitive Role of Nonlinear Coupled E/I Attractor ODE
         (Noisy-Cue Pattern Completion, Selective-Prediction Calibration AURC/AUROC/RT, Contradiction Robustness)
  Exp 3: 3-Seed 6-Wave Multi-Regime Streaming Inductive CLS Benchmark (7 Controllers + Matched-Edge-Count Control!)
  Exp 4: 7-Circuit Brain Lesion & Double-Dissociation Study (with Capacity-Matched Random Control!)
  Exp 5: Pure Local Neural Dynamics on Standard GraIL v1..v4 (Exact ULTRA Protocol + Target-Only Refit Control!)

Saves untouched JSON -> NSR/Results/hpr_bench_cls_dynamics.json
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "NSR" / "NSR_assistant") not in sys.path:
    sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from NSR.hpr.bench_inductive_grail import SPLITS as GRAIL_SPLITS, load_grail_split  # noqa: E402
from NSR.hpr.bench_map_guided_swr import paired_bootstrap_ci  # noqa: E402
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics  # noqa: E402
from NSR.hpr.config import HPRConfig  # noqa: E402
from NSR.hpr.model import HPRModel  # noqa: E402


def load_kg_dataset(name: str) -> Dict[str, Any]:
    data = load_dataset(name, None)
    return {
        "N": int(data["N"]),
        "M": int(data["M"]),
        "train": list(dict.fromkeys(data["train"])),
        "valid": list(data["valid"]),
        "test": list(data["test"]),
    }


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y == 1].sum())
    return float((pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _selective_metrics(correct: np.ndarray, conf: np.ndarray) -> Dict[str, float]:
    """Compute Correctness AUROC, AURC (Area Under Risk-Coverage curve, lower=better), and Acc@50%/70%."""
    c = np.asarray(correct, dtype=np.float64)
    sc = np.asarray(conf, dtype=np.float64)
    n = len(c)
    if n == 0:
        return {"auroc": 0.5, "aurc": 1.0, "acc_at_50pct": 0.0, "acc_at_70pct": 0.0}
    ord_i = np.argsort(-sc, kind="mergesort")
    c_s = c[ord_i]
    cum_acc = np.cumsum(c_s) / np.arange(1, n + 1, dtype=np.float64)
    risks = 1.0 - cum_acc
    aurc = float(np.mean(risks))
    k50 = max(1, int(round(0.50 * n)))
    k70 = max(1, int(round(0.70 * n)))
    return {
        "auroc": round(_auroc(c.astype(np.int32), sc), 4),
        "aurc": round(aurc, 4),
        "acc_at_50pct": round(float(cum_acc[k50 - 1] * 100.0), 2),
        "acc_at_70pct": round(float(cum_acc[k70 - 1] * 100.0), 2),
    }


def _build_head_known(
    train: Sequence[Tuple[int, int, int]],
    valid: Sequence[Tuple[int, int, int]],
    test: Sequence[Tuple[int, int, int]],
    M: int,
) -> Dict[Tuple[int, int], Set[int]]:
    known: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for h, r, t in list(train) + list(valid) + list(test):
        known[(int(t), int(r) + M)].add(int(h))
    return known


# ==============================================================================
# Exp 0: Theorem 1 Counterexample Reproduction & Half-Gap Fixed Theorem Verification
# ==============================================================================
def run_exp0_theorem1_verification() -> Dict[str, Any]:
    print("\n=== Exp 0: Theorem 1 Counterexample & Fixed Half-Gap Davis-Kahan Verification ===", flush=True)

    def _s_mat(a: float, b: float, c: float) -> np.ndarray:
        return np.array(
            [[0, a, b, c], [a, 0, c, b], [b, c, 0, a], [c, b, a, 0]], dtype=np.float64
        )

    def _check_pair(S0: np.ndarray, S1: np.ndarray, d: int) -> Dict[str, float]:
        evals0, evecs0 = np.linalg.eigh(S0)
        ord0 = np.argsort(-evals0)
        evals0, evecs0 = evals0[ord0], evecs0[:, ord0]
        U0 = evecs0[:, :d]
        delta_d = float(evals0[d - 1] - evals0[d])

        evals1, evecs1 = np.linalg.eigh(S1)
        ord1 = np.argsort(-evals1)
        evals1, evecs1 = evals1[ord1], evecs1[:, ord1]
        U1 = evecs1[:, :d]

        dS = S1 - S0
        norm_dS = float(np.linalg.norm(dS, ord=2))
        R_mat = S1 @ U0 - U0 @ (U0.T @ S1 @ U0)
        R_fro = float(np.linalg.norm(R_mat, ord="fro"))
        R_dk = R_fro / math.sqrt(d)

        # True ||sin Theta(U1, U0)||_F (projection residual avoids float64 cancellation near svals=1)
        svals = np.clip(np.linalg.svd(U1.T @ U0, compute_uv=False), 0.0, 1.0)
        sin_theta_fro = float(np.linalg.norm(U1 - U0 @ (U0.T @ U1), ord="fro"))
        max_angle_deg = float(np.degrees(np.arccos(float(np.min(svals)))))

        # Old flawed bound vs fixed half-gap bound (requires ||dS||_2 < delta_d / 2)
        old_bound = R_fro / max(1e-12, delta_d - norm_dS) if norm_dS < delta_d else float("inf")
        fixed_valid = norm_dS < 0.5 * delta_d
        fixed_bound = R_fro / (delta_d - 2.0 * norm_dS) if fixed_valid else float("inf")
        return {
            "delta_d": round(delta_d, 6),
            "norm_dS_2": round(norm_dS, 6),
            "R_dk": float(R_dk),
            "sin_theta_fro": round(sin_theta_fro, 6),
            "max_angle_deg": round(max_angle_deg, 2),
            "old_bound_violated": bool((norm_dS < delta_d) and (sin_theta_fro > old_bound + 1e-9)),
            "satisfies_half_gap": bool(fixed_valid),
            "fixed_bound_holds": bool((not fixed_valid) or (sin_theta_fro <= fixed_bound + 1e-9)),
            "fixed_bound": round(fixed_bound, 6) if math.isfinite(fixed_bound) else -1.0,
        }

    # 1. GPT's exact 4-node counterexample: delta_d=0.40, ||dS||_2=0.24 >= delta_d/2=0.20
    S0 = _s_mat(0.50, 0.30, 0.20)
    S1_ce = _s_mat(0.38, 0.42, 0.20)
    ce = _check_pair(S0, S1_ce, d=2)
    # 2. Same direction scaled inside fixed half-gap regime: ||dS||_2 = 0.12 < delta_d/2 = 0.20
    S1_safe = S0 + 0.5 * (S1_ce - S0)
    safe = _check_pair(S0, S1_safe, d=2)

    # 3. 1,000 random symmetric matrix perturbations satisfying ||dS||_2 < delta_d / 2
    rng = np.random.default_rng(2026)
    n_tested = 0
    n_viol_fixed = 0
    max_ratio = 0.0
    for _ in range(1000):
        n = int(rng.integers(6, 20))
        d = int(rng.integers(1, n - 1))
        M0 = rng.normal(size=(n, n))
        A0 = 0.5 * (M0 + M0.T) / math.sqrt(n)
        ev0 = np.sort(np.linalg.eigvalsh(A0))[::-1]
        gap = float(ev0[d - 1] - ev0[d])
        if gap < 1e-3:
            continue
        E = rng.normal(size=(n, n))
        E = 0.5 * (E + E.T)
        en = float(np.linalg.norm(E, ord=2))
        frac = float(rng.uniform(0.05, 0.45))  # strictly < 0.5 * gap!
        dS = E * (frac * gap / max(en, 1e-12))
        rec = _check_pair(A0, A0 + dS, d=d)
        assert rec["satisfies_half_gap"]
        n_tested += 1
        if not rec["fixed_bound_holds"]:
            n_viol_fixed += 1
        if rec["fixed_bound"] > 1e-12:
            max_ratio = max(max_ratio, rec["sin_theta_fro"] / rec["fixed_bound"])

    print(
        f"  [GPT 4-node CE] delta={ce['delta_d']}, ||dS||={ce['norm_dS_2']} -> R_dk={ce['R_dk']:.2e}, "
        f"sinTheta={ce['sin_theta_fro']} ({ce['max_angle_deg']}°), old_violated={ce['old_bound_violated']}, half_gap={ce['satisfies_half_gap']}",
        flush=True,
    )
    print(
        f"  [Fixed Half-Gap] 4-node scaled holds={safe['fixed_bound_holds']} | "
        f"1,000 random graphs: tested={n_tested}, violations={n_viol_fixed}, max(sinTheta/bound)={max_ratio:.4f}",
        flush=True,
    )
    return {
        "gpt_4node_counterexample": ce,
        "gpt_4node_scaled_half_gap": safe,
        "random_1000_verification": {
            "n_tested": n_tested,
            "n_violations": n_viol_fixed,
            "max_sin_over_bound_ratio": round(max_ratio, 6),
            "passed": bool(n_viol_fixed == 0 and n_tested >= 950),
        },
    }


# ==============================================================================
# Exp 1 & 2: Pure Dynamics Parity + Functional Role of Nonlinear E/I Attractor ODE
# ==============================================================================
def run_exp1_and_exp2_parity_and_attractor() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n=== Exp 1 & 2: Pure Local Dynamics Parity + Functional E/I Attractor Cognitive Role ===", flush=True)
    exp1_out: Dict[str, Any] = {}
    exp2_out: Dict[str, Any] = {}

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_t = build_filter_known(train, valid, test)
        known_h = _build_head_known(train, valid, test, M)
        test_rev = [(t, r + M, h) for h, r, t in test]
        bs = 256 if N <= 20000 else 128

        # 1. Closed-form Numerical Reference (HPRModel)
        t0 = time.perf_counter()
        m_ref = HPRModel(N, M, HPRConfig()).fit(train, seed=42, consolidate_pc=True)
        ref_fit_s = time.perf_counter() - t0
        ref_t = m_ref.evaluate_filtered_gpu(test, known_t, batch_size=bs)
        ref_h = m_ref.evaluate_filtered_gpu(test_rev, known_h, batch_size=bs)
        ref_mean = 0.5 * (float(ref_t["MRR"]) + float(ref_h["MRR"]))

        # 2. Pure Local Coupled Neural Dynamics (HPRCLSDynamics — ZERO qr/eigh/cholesky/inv/backprop!)
        cls_cfg = CLSDynamicsConfig()
        m_cls = HPRCLSDynamics(N, M, cls_cfg).fit(train, seed=42, consolidate_pc=True)
        ev_t = m_cls.evaluate_filtered_gpu(test, known_t, batch_size=bs, return_details=True)
        ev_h = m_cls.evaluate_filtered_gpu(test_rev, known_h, batch_size=bs, return_details=True)
        cls_mean_ode = 0.5 * (ev_t["ode"]["MRR"] + ev_h["ode"]["MRR"])
        cls_mean_sta = 0.5 * (ev_t["static"]["MRR"] + ev_h["static"]["MRR"])

        # Verify monotonic Cohen-Grossberg Lyapunov energy descent!
        e_tr = ev_t["sample_traj"]["cohen_grossberg_energy_trace"]
        e_monotone = all(e_tr[i + 1] <= e_tr[i] + 1e-4 for i in range(len(e_tr) - 1)) if len(e_tr) >= 2 else True

        exp1_out[name] = {
            "N": N, "M": M, "n_train": len(train), "n_test": len(test),
            "ref_closed_form": {
                "fit_sec": round(ref_fit_s, 3),
                "tail_MRR": round(float(ref_t["MRR"]), 4),
                "head_MRR": round(float(ref_h["MRR"]), 4),
                "bidir_mean_MRR": round(ref_mean, 4),
                "tail_H10": round(float(ref_t["Hits@10"]), 2),
            },
            "pure_cls_dynamics": {
                "fit_sec": m_cls.dynamics_log["total_train_sec"],
                "oja_ortho_err": m_cls.dynamics_log["oja_ortho_err"],
                "tail_MRR_ode": round(ev_t["ode"]["MRR"], 4),
                "head_MRR_ode": round(ev_h["ode"]["MRR"], 4),
                "bidir_mean_MRR_ode": round(cls_mean_ode, 4),
                "bidir_mean_MRR_static": round(cls_mean_sta, 4),
                "tail_H10_ode": round(ev_t["ode"]["Hits@10"], 2),
                "parity_pct_vs_ref": round(100.0 * cls_mean_ode / max(1e-9, ref_mean), 2),
                "energy_monotone_descent": bool(e_monotone),
                "energy_start_end": [e_tr[0], e_tr[-1]] if len(e_tr) >= 2 else [],
                "nonlin_dev": ev_t["sample_traj"]["nonlinear_non_collinear_deviation"],
                "top1_flip_pct": ev_t["sample_traj"]["top1_attractor_flip_pct"],
            },
        }
        print(
            f"  [Exp1 {name:9s}] Ref={ref_mean:.4f} ({ref_fit_s:.2f}s) | "
            f"Pure-CLS-Dyn={cls_mean_ode:.4f} ({m_cls.dynamics_log['total_train_sec']:.2f}s, "
            f"parity={100.0*cls_mean_ode/max(1e-9,ref_mean):.1f}%, oja_err={m_cls.dynamics_log['oja_ortho_err']:.1e}, "
            f"E_mono={e_monotone})",
            flush=True,
        )

        # ---- Exp 2: Functional Cognitive Role of Nonlinear Coupled E/I Attractor ODE ----
        # Subsample up to 2,500 official test queries for fast multi-noise & bootstrap testing
        rng_q = np.random.default_rng(42)
        if len(test) > 2500:
            q_idx = sorted(rng_q.choice(len(test), size=2500, replace=False).tolist())
            te_sub = [test[i] for i in q_idx]
        else:
            te_sub = list(test)
        head_cl = np.asarray([h for h, _, _ in te_sub], dtype=np.int64)

        # Task 2A: Noisy-Cue Pattern Completion (sigma in 0.0, 0.4, 0.8, 1.2 + Non-Negative Channel Dropout p=0.50!)
        #          Compare Static vs Fixed-Gain E/I Attractor (ode_use_ach_gate=False) vs ACh-Gated E/I Attractor!
        noise_table: Dict[str, Any] = {}
        conditions: List[Tuple[str, float, float, List[int]]] = [
            ("sigma_0.0", 0.0, 0.0, [101]),
            ("sigma_0.4", 0.4, 0.0, [101, 102, 103]),
            ("sigma_0.8", 0.8, 0.0, [101, 102, 103]),
            ("sigma_1.2", 1.2, 0.0, [101, 102, 103]),
            ("chan_drop_0.5", 0.0, 0.50, [101, 102, 103]),
        ]
        ev_noisy_08 = None
        for cname_c, sigma, drop_p, n_seeds in conditions:
            rr_ode_l, rr_fix_l, rr_sta_l = [], [], []
            h1_ode_l, h1_fix_l, h1_sta_l = [], [], []
            for ns in n_seeds:
                m_cls.cls_cfg.ode_use_ach_gate = True
                ev_n = m_cls.evaluate_filtered_gpu(
                    te_sub, known_t, batch_size=bs, noise_std=sigma, channel_dropout_p=drop_p, noise_seed=ns, return_details=True
                )
                if cname_c == "sigma_0.8" and ns == 101:
                    ev_noisy_08 = ev_n
                m_cls.cls_cfg.ode_use_ach_gate = False
                ev_f = m_cls.evaluate_filtered_gpu(
                    te_sub, known_t, batch_size=bs, noise_std=sigma, channel_dropout_p=drop_p, noise_seed=ns, return_details=True
                )
                m_cls.cls_cfg.ode_use_ach_gate = True
                rr_ode_l.append(1.0 / ev_n["ranks_ode"])
                rr_fix_l.append(1.0 / ev_f["ranks_ode"])
                rr_sta_l.append(1.0 / ev_n["ranks_static"])
                h1_ode_l.append((ev_n["ranks_ode"] <= 1.0).astype(np.float64))
                h1_fix_l.append((ev_f["ranks_ode"] <= 1.0).astype(np.float64))
                h1_sta_l.append((ev_n["ranks_static"] <= 1.0).astype(np.float64))
            rr_ode_m = np.mean(rr_ode_l, axis=0)
            rr_fix_m = np.mean(rr_fix_l, axis=0)
            rr_sta_m = np.mean(rr_sta_l, axis=0)
            h1_ode_m = np.mean(h1_ode_l, axis=0)
            h1_fix_m = np.mean(h1_fix_l, axis=0)
            h1_sta_m = np.mean(h1_sta_l, axis=0)
            sig_mrr = paired_bootstrap_ci(rr_ode_m, rr_sta_m, clusters=head_cl)
            sig_fix = paired_bootstrap_ci(rr_fix_m, rr_sta_m, clusters=head_cl)
            sig_h1 = paired_bootstrap_ci(h1_ode_m, h1_sta_m, clusters=head_cl)
            noise_table[cname_c] = {
                "static_MRR": round(float(rr_sta_m.mean()), 4),
                "fixed_gain_ode_MRR": round(float(rr_fix_m.mean()), 4),
                "ach_ode_MRR": round(float(rr_ode_m.mean()), 4),
                "delta_ach_vs_static_MRR": round(float(rr_ode_m.mean() - rr_sta_m.mean()), 4),
                "delta_fixed_vs_static_MRR": round(float(rr_fix_m.mean() - rr_sta_m.mean()), 4),
                "static_H1": round(float(h1_sta_m.mean() * 100.0), 2),
                "fixed_gain_ode_H1": round(float(h1_fix_m.mean() * 100.0), 2),
                "ach_ode_H1": round(float(h1_ode_m.mean() * 100.0), 2),
                "delta_ach_vs_static_H1": round(float((h1_ode_m.mean() - h1_sta_m.mean()) * 100.0), 2),
                "sig_ach_vs_static_mrr": sig_mrr,
                "sig_fixed_vs_static_mrr": sig_fix,
                "sig_ach_vs_static_h1": sig_h1,
            }
            print(
                f"    [Exp2A {cname_c:13s} {name:9s}] Static={rr_sta_m.mean():.4f} | FixedODE={rr_fix_m.mean():.4f} ({sig_fix['mean_diff']:+.4f}) | "
                f"ACh-ODE={rr_ode_m.mean():.4f} ({sig_mrr['mean_diff']:+.4f}, H1={h1_ode_m.mean()*100:.1f}%, p={sig_mrr['p_value']:.4f})",
                flush=True,
            )

        # Task 2B: Uncertainty Calibration & Wang (2002) Reaction-Time Law (clean + noisy sigma=0.8!)
        ev_cal = m_cls.evaluate_filtered_gpu(te_sub, known_t, batch_size=bs, return_details=True)
        corr_ode = (ev_cal["ranks_ode"] <= 1.0).astype(np.float64)
        corr_sta = (ev_cal["ranks_static"] <= 1.0).astype(np.float64)
        cal_static_top1 = _selective_metrics(corr_sta, ev_cal["static_top1"])
        cal_static_marg = _selective_metrics(corr_sta, ev_cal["static_margin"])
        cal_attr_dom = _selective_metrics(corr_ode, ev_cal["winner_dominance"])
        cal_attr_rt = _selective_metrics(corr_ode, -ev_cal["settling_time"])
        rt_corr = float(ev_cal["settling_time"][corr_ode > 0.5].mean()) if (corr_ode > 0.5).any() else 0.0
        rt_wrong = float(ev_cal["settling_time"][corr_ode <= 0.5].mean()) if (corr_ode <= 0.5).any() else 0.0

        corr_n08 = (ev_noisy_08["ranks_ode"] <= 1.0).astype(np.float64)
        cal_rt_n08 = _selective_metrics(corr_n08, -ev_noisy_08["settling_time"])
        rt_n08_corr = float(ev_noisy_08["settling_time"][corr_n08 > 0.5].mean()) if (corr_n08 > 0.5).any() else 0.0
        rt_n08_wrong = float(ev_noisy_08["settling_time"][corr_n08 <= 0.5].mean()) if (corr_n08 <= 0.5).any() else 0.0

        print(
            f"    [Exp2B Wang-RT {name:9s}] Clean: RT(corr={rt_corr:.2f} vs err={rt_wrong:.2f} ticks, -RT AUROC={cal_attr_rt['auroc']:.4f}) | "
            f"Noisy0.8: RT(corr={rt_n08_corr:.2f} vs err={rt_n08_wrong:.2f}, -RT AUROC={cal_rt_n08['auroc']:.4f}) | "
            f"StaticMarg AUROC={cal_static_marg['auroc']:.4f} vs Dom={cal_attr_dom['auroc']:.4f}",
            flush=True,
        )

        exp2_out[name] = {
            "n_eval": len(te_sub),
            "noisy_cue_pattern_completion": noise_table,
            "selective_calibration": {
                "static_top1": cal_static_top1,
                "static_margin": cal_static_marg,
                "attractor_winner_dominance": cal_attr_dom,
                "attractor_neg_settling_time_clean": cal_attr_rt,
                "mean_settling_ticks_clean_correct": round(rt_corr, 3),
                "mean_settling_ticks_clean_incorrect": round(rt_wrong, 3),
                "attractor_neg_settling_time_noisy08": cal_rt_n08,
                "mean_settling_ticks_noisy08_correct": round(rt_n08_corr, 3),
                "mean_settling_ticks_noisy08_incorrect": round(rt_n08_wrong, 3),
            },
        }
        del m_ref, m_cls
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return exp1_out, exp2_out


# ==============================================================================
# Exp 3: 3-Seed 6-Wave Multi-Regime Streaming Inductive CLS Benchmark
#        + Matched-Edge-Count Familiar-vs-Novel Sleep-Trigger Control!
# ==============================================================================
def _build_6wave_heterogeneous_schedule(
    N: int,
    train: Sequence[Tuple[int, int, int]],
    test: Sequence[Tuple[int, int, int]],
    *,
    seed: int,
) -> Dict[str, Any]:
    """Build 6 heterogeneous streaming waves:
      Wave 1 (Calm/Familiar):  +1.5% edges strictly inside t=0 entities (0 unseen entities)
      Wave 2 (Novel Shock #1): +15% unseen entities + support edges, -1.0% obsolete t=0 edges
      Wave 3 (Calm/Familiar):  +1.5% edges strictly inside active entities (0 unseen entities)
      Wave 4 (Moderate Shift): +10% unseen entities + support edges, -1.0% obsolete t=0 edges
      Wave 5 (Calm/Familiar):  +1.5% edges strictly inside active entities (0 unseen entities)
      Wave 6 (Novel Shock #2): +20% unseen entities + support edges, -1.5% obsolete t=0 edges
    """
    rng = np.random.default_rng(seed)
    deg = defaultdict(int)
    for h, _, t in train:
        deg[h] += 1
        deg[t] += 1
    active_all = sorted(deg.keys())
    perm_e = rng.permutation(active_all).tolist()

    n_e = len(perm_e)
    n0 = int(round(0.55 * n_e))
    n_w2 = int(round(0.15 * n_e))
    n_w4 = int(round(0.10 * n_e))

    base_ents = set(perm_e[:n0])
    w2_ents = set(perm_e[n0 : n0 + n_w2])
    w4_ents = set(perm_e[n0 + n_w2 : n0 + n_w2 + n_w4])
    w6_ents = set(perm_e[n0 + n_w2 + n_w4 :])

    # Split base internal edges into 95.5% t=0 base + 3 tiny calm waves (1.5% each)
    base_edges = [e for e in train if e[0] in base_ents and e[2] in base_ents]
    rng.shuffle(base_edges)
    k_calm = max(10, int(round(0.015 * len(base_edges))))
    w1_edges = base_edges[:k_calm]
    w3_edges = base_edges[k_calm : 2 * k_calm]
    w5_edges = base_edges[2 * k_calm : 3 * k_calm]
    t0_edges = base_edges[3 * k_calm :]

    # Edges arriving with unseen entity waves
    seen_2 = base_ents | w2_ents
    w2_edges = [e for e in train if (e[0] in w2_ents or e[2] in w2_ents) and (e[0] in seen_2 and e[2] in seen_2)]
    seen_4 = seen_2 | w4_ents
    w4_edges = [e for e in train if (e[0] in w4_ents or e[2] in w4_ents) and (e[0] in seen_4 and e[2] in seen_4)]
    seen_6 = seen_4 | w6_ents
    w6_edges = [e for e in train if (e[0] in w6_ents or e[2] in w6_ents) and (e[0] in seen_6 and e[2] in seen_6)]

    # Obsolete edge deletions on the 3 shock/shift waves (t=0 edges not breaking connectivity completely)
    t0_shuf = list(t0_edges)
    rng.shuffle(t0_shuf)
    d2 = max(5, int(round(0.010 * len(t0_edges))))
    d4 = max(5, int(round(0.010 * len(t0_edges))))
    d6 = max(5, int(round(0.015 * len(t0_edges))))
    del_2 = t0_shuf[:d2]
    del_4 = t0_shuf[d2 : d2 + d4]
    del_6 = t0_shuf[d2 + d4 : d2 + d4 + d6]

    retained_te = [e for e in test if e[0] in base_ents and e[2] in base_ents]
    if len(retained_te) > 1500:
        pick = sorted(rng.choice(len(retained_te), 1500, replace=False).tolist())
        retained_te = [retained_te[i] for i in pick]

    waves = [
        {"wave": 1, "regime": "calm_familiar", "new_ents": set(), "add": w1_edges, "del": []},
        {"wave": 2, "regime": "novel_shock_1", "new_ents": w2_ents, "add": w2_edges, "del": del_2},
        {"wave": 3, "regime": "calm_familiar", "new_ents": set(), "add": w3_edges, "del": []},
        {"wave": 4, "regime": "moderate_shift", "new_ents": w4_ents, "add": w4_edges, "del": del_4},
        {"wave": 5, "regime": "calm_familiar", "new_ents": set(), "add": w5_edges, "del": []},
        {"wave": 6, "regime": "novel_shock_2", "new_ents": w6_ents, "add": w6_edges, "del": del_6},
    ]
    return {"base_ents": base_ents, "t0_edges": t0_edges, "retained_te": retained_te, "waves": waves}


def run_exp3_streaming_cls_benchmark() -> Dict[str, Any]:
    print("\n=== Exp 3: 3-Seed 6-Wave Multi-Regime Streaming Inductive CLS Benchmark ===", flush=True)
    out: Dict[str, Any] = {"seeds": [42, 43, 44], "part_3a_multi_regime_6wave": {}, "part_3b_matched_edge_count_control": {}}

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        # ---- Part 3B: 3-Way EXACT Matched-Edge-Count Control (Familiar vs Cross-Cluster 0-Unseen vs Novel!) ----
        sched0 = _build_6wave_heterogeneous_schedule(N, train, test, seed=42)
        m_base_ctrl = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(sched0["t0_edges"], seed=42, consolidate_pc=True)
        fam_pool = sched0["waves"][0]["add"] + sched0["waves"][2]["add"] + sched0["waves"][4]["add"]
        nov_pool = sched0["waves"][1]["add"]
        e_match = min(len(fam_pool), len(nov_pool))

        # Construct Cross-Cluster Structural Bridge edges strictly among EXISTING t=0 entities (0 unseen entities!)
        # by rewiring endpoints across opposite poles of the dominant non-trivial Fiedler/Oja eigenvector!
        rng_cc = np.random.default_rng(42)
        base_list = sorted(sched0["base_ents"])
        phi_cc = m_base_ctrl.Phi_grid[base_list, 1].cpu().numpy() if m_base_ctrl.Phi_grid.shape[1] > 1 else np.zeros(len(base_list))
        ord_cc = np.argsort(phi_cc)
        k_pole = max(1, len(ord_cc) // 4)
        pole_lo = [base_list[int(i)] for i in ord_cc[:k_pole]]
        pole_hi = [base_list[int(i)] for i in ord_cc[-k_pole:]]
        existing_set = set(sched0["t0_edges"])
        cross_pool: List[Tuple[int, int, int]] = []
        for idx_c in range(e_match):
            _, r0, _ = fam_pool[idx_c]
            u_c = int(pole_lo[int(rng_cc.integers(0, len(pole_lo)))])
            v_c = int(pole_hi[int(rng_cc.integers(0, len(pole_hi)))])
            tries = 0
            while (u_c, r0, v_c) in existing_set and tries < 8:
                v_c = int(pole_hi[int(rng_cc.integers(0, len(pole_hi)))])
                tries += 1
            cross_pool.append((u_c, r0, v_c))

        m_fam = copy.deepcopy(m_base_ctrl)
        m_cross = copy.deepcopy(m_base_ctrl)
        m_nov = copy.deepcopy(m_base_ctrl)
        info_fam = m_fam.wake_ingest(N, fam_pool[:e_match], seed=42)
        info_cross = m_cross.wake_ingest(N, cross_pool[:e_match], seed=42)
        info_nov = m_nov.wake_ingest(N, nov_pool[:e_match], seed=42)
        out["part_3b_matched_edge_count_control"][name] = {
            "exact_matched_n_edges": e_match,
            "baseline_ca1_surprise": round(float(m_base_ctrl.baseline_ca1_surprise), 5),
            "familiar_intra_base_0unseen": info_fam,
            "cross_cluster_bridge_0unseen": info_cross,
            "novel_unseen_entities": info_nov,
            "ca1_surprise_ratio_cross_over_familiar": round(
                info_cross["ca1_surprise"] / max(1e-6, info_fam["ca1_surprise"]), 2
            ),
            "ca1_surprise_ratio_novel_over_familiar": round(
                info_nov["ca1_surprise"] / max(1e-6, info_fam["ca1_surprise"]), 2
            ),
            "sleep_pressure_ratio_cross_over_familiar": round(
                info_cross["sleep_pressure"] / max(1e-6, info_fam["sleep_pressure"]), 2
            ),
            "sleep_pressure_ratio_novel_over_familiar": round(
                info_nov["sleep_pressure"] / max(1e-6, info_fam["sleep_pressure"]), 2
            ),
            "edge_count_blind_separation_passed": bool(info_nov["sleep_pressure"] > info_fam["sleep_pressure"] * 1.5),
        }
        print(
            f"  [Exp3B 3-Way Matched-Edges {name:9s}, |ΔE|={e_match}] BaseSurp={m_base_ctrl.baseline_ca1_surprise:.4f} | "
            f"Fam(0u): Surp={info_fam['ca1_surprise']:.4f} S={info_fam['sleep_pressure']:.4f} ({info_fam['should_sleep']}) | "
            f"Cross(0u): Surp={info_cross['ca1_surprise']:.4f} S={info_cross['sleep_pressure']:.4f} ({info_cross['should_sleep']}) | "
            f"Novel: Surp={info_nov['ca1_surprise']:.4f} S={info_nov['sleep_pressure']:.4f} ({info_nov['should_sleep']})",
            flush=True,
        )
        del m_base_ctrl, m_fam, m_cross, m_nov

        # ---- Part 3A: 3-Seed 6-Wave Multi-Regime Streaming Comparison (8 Controllers!) ----
        ctrl_names = (
            "static_frozen",
            "wake_fast_only_no_sleep",
            "periodic_every_2waves",
            "always_sleep_6of6",
            "raw_edge_count_trigger",
            "cls_pe_gated_uniform",
            "cls_pe_gated_novelty_tag",
            "full_retrain_oracle",
        )
        per_seed_res: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ctrl_names}

        for seed in (42, 43, 44):
            sched = _build_6wave_heterogeneous_schedule(N, train, test, seed=seed)
            t0_edges = sched["t0_edges"]
            retained_te = sched["retained_te"]
            base_ents = sched["base_ents"]

            # Fit base pure-dynamics model ONCE at t=0, deepcopy for all 7 non-oracle controllers!
            m_t0 = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(t0_edges, seed=seed, consolidate_pc=True)
            t0_ret_mrr = m_t0.evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["ode"]["MRR"]

            models: Dict[str, HPRCLSDynamics] = {}
            for cname in ctrl_names:
                if cname == "full_retrain_oracle":
                    continue
                mc = copy.deepcopy(m_t0)
                if cname == "wake_fast_only_no_sleep":
                    mc.cls_cfg.lesion_sleep_replay = True
                    mc.cls_cfg.use_synaptic_novelty_tag = False  # Pure overwrite-style fast-only baseline!
                elif cname == "cls_pe_gated_uniform":
                    mc.cls_cfg.use_synaptic_novelty_tag = False
                elif cname == "cls_pe_gated_novelty_tag":
                    mc.cls_cfg.use_synaptic_novelty_tag = True
                models[cname] = mc
            del m_t0

            active_edges = set(t0_edges)
            active_ents = set(base_ents)
            rng_ev = np.random.default_rng(seed + 77)

            # Compute matched edge-count threshold = total added edges / 3 (fires ~2-3 times purely on count)
            tot_stream_edges = sum(len(w["add"]) for w in sched["waves"])
            ec_thresh = max(1, tot_stream_edges // 3)
            ec_accum = 0

            # Per-controller accumulators across the 3 new-entity waves (waves 2, 4, 6) + final wave-6 old retained
            new_mrrs: Dict[str, List[float]] = {c: [] for c in ctrl_names}
            adapt_secs: Dict[str, float] = {c: 0.0 for c in ctrl_names}
            sleep_trigs: Dict[str, int] = {c: 0 for c in ctrl_names}
            sleep_waves_log: Dict[str, List[int]] = {c: [] for c in ctrl_names}
            del_hyg_ok = True

            for w in sched["waves"]:
                wi = w["wave"]
                add_e = w["add"]
                del_e = w["del"]
                new_ents_w = w["new_ents"]
                active_ents |= new_ents_w
                active_edges |= set(add_e)
                active_edges -= set(del_e)
                cur_edges_list = sorted(active_edges)
                ec_accum += len(add_e)
                ec_fire = ec_accum >= ec_thresh
                if ec_fire:
                    ec_accum = 0

                # Build official test queries touching newly introduced entities on shock/shift waves!
                new_te: List[Tuple[int, int, int]] = []
                if new_ents_w:
                    cand = [
                        e for e in test
                        if (e[0] in new_ents_w or e[2] in new_ents_w) and (e[0] in active_ents and e[2] in active_ents)
                    ]
                    if len(cand) > 1500:
                        pick = sorted(rng_ev.choice(len(cand), 1500, replace=False).tolist())
                        new_te = [cand[i] for i in pick]
                    else:
                        new_te = cand

                for cname in ctrl_names:
                    if cname == "static_frozen":
                        if new_te:
                            new_mrrs[cname].append(models[cname].evaluate_filtered_gpu(new_te, known_all, batch_size=bs)["ode"]["MRR"])
                        continue

                    if cname == "full_retrain_oracle":
                        # Only retrain & score on waves that have new_te or final wave 6 (for wall-clock fairness count all 6 waves on seed 42, or full retrain on every wave!)
                        t_o0 = time.perf_counter()
                        m_ora = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(cur_edges_list, seed=seed + wi, consolidate_pc=True)
                        adapt_secs[cname] += time.perf_counter() - t_o0
                        sleep_trigs[cname] += 1
                        if new_te:
                            new_mrrs[cname].append(m_ora.evaluate_filtered_gpu(new_te, known_all, batch_size=bs)["ode"]["MRR"])
                        if wi == 6:
                            ora_w6_old = m_ora.evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["ode"]["MRR"]
                        del m_ora
                        continue

                    mc = models[cname]
                    wi_info = mc.wake_ingest(N, add_e, del_e, seed=seed + wi)
                    adapt_secs[cname] += wi_info["wake_sec"]
                    if del_e and not all(e not in mc.ca3._triples_set for e in del_e):
                        del_hyg_ok = False

                    do_sleep = False
                    if cname == "periodic_every_2waves":
                        do_sleep = (wi % 2 == 0)
                    elif cname == "always_sleep_6of6":
                        do_sleep = True
                    elif cname == "raw_edge_count_trigger":
                        do_sleep = ec_fire
                    elif cname in ("cls_pe_gated_uniform", "cls_pe_gated_novelty_tag"):
                        do_sleep = bool(wi_info["should_sleep"])

                    if do_sleep:
                        sl_info = mc.sleep_consolidate(seed=seed + wi)
                        adapt_secs[cname] += sl_info["sleep_sec"]
                        sleep_trigs[cname] += 1
                        sleep_waves_log[cname].append(wi)

                    if new_te:
                        new_mrrs[cname].append(mc.evaluate_filtered_gpu(new_te, known_all, batch_size=bs)["ode"]["MRR"])

            # Evaluate Wave-6 retained t=0 old-knowledge MRR for all controllers!
            for cname in ctrl_names:
                mean_new = float(np.mean(new_mrrs[cname])) if new_mrrs[cname] else 0.0
                if cname == "full_retrain_oracle":
                    w6_old = float(ora_w6_old)
                else:
                    w6_old = float(models[cname].evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["ode"]["MRR"])
                h_mean = (2.0 * mean_new * w6_old) / max(1e-9, mean_new + w6_old)
                per_seed_res[cname].append({
                    "seed": seed,
                    "t0_retained_MRR": round(t0_ret_mrr, 4),
                    "mean_new_ent_MRR": round(mean_new, 4),
                    "wave6_old_retained_MRR": round(w6_old, 4),
                    "forgetting_delta": round(w6_old - t0_ret_mrr, 4),
                    "sp_harmonic_mean": round(h_mean, 4),
                    "sleep_triggers_of_6": sleep_trigs[cname],
                    "sleep_waves": sleep_waves_log[cname],
                    "cum_adapt_sec": round(adapt_secs[cname], 3),
                    "deletion_hygiene_100pct": bool(del_hyg_ok),
                })

            models.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Aggregate 3-seed Mean ± Std per controller
        agg: Dict[str, Any] = {}
        print(f"\n  --- [{name} 3-Seed 6-Wave Summary (Mean ± Std)] ---", flush=True)
        for cname in ctrl_names:
            rows = per_seed_res[cname]
            m_new = float(np.mean([r["mean_new_ent_MRR"] for r in rows]))
            s_new = float(np.std([r["mean_new_ent_MRR"] for r in rows], ddof=1))
            m_old = float(np.mean([r["wave6_old_retained_MRR"] for r in rows]))
            s_old = float(np.std([r["wave6_old_retained_MRR"] for r in rows], ddof=1))
            m_hm = float(np.mean([r["sp_harmonic_mean"] for r in rows]))
            s_hm = float(np.std([r["sp_harmonic_mean"] for r in rows], ddof=1))
            m_fg = float(np.mean([r["forgetting_delta"] for r in rows]))
            m_tr = float(np.mean([r["sleep_triggers_of_6"] for r in rows]))
            m_sec = float(np.mean([r["cum_adapt_sec"] for r in rows]))
            agg[cname] = {
                "new_MRR_mean": round(m_new, 4), "new_MRR_std": round(s_new, 4),
                "old_MRR_mean": round(m_old, 4), "old_MRR_std": round(s_old, 4),
                "sp_harmonic_mean": round(m_hm, 4), "sp_harmonic_std": round(s_hm, 4),
                "forgetting_delta_mean": round(m_fg, 4),
                "sleep_triggers_mean_of_6": round(m_tr, 2),
                "sleep_waves_seed42": rows[0]["sleep_waves"],
                "cum_adapt_sec_mean": round(m_sec, 3),
                "per_seed": rows,
            }
            print(
                f"    {cname:26s}: New={m_new:.4f}±{s_new:.4f} | Old={m_old:.4f}±{s_old:.4f} (Δ={m_fg:+.4f}) | "
                f"HMean={m_hm:.4f} | Sleeps={m_tr:.1f}/6 {rows[0]['sleep_waves']} | Time={m_sec:.2f}s",
                flush=True,
            )
        out["part_3a_multi_regime_6wave"][name] = agg

    return out


# ==============================================================================
# Exp 4: 7-Circuit Brain Lesion & Double-Dissociation Study (with Capacity Control!)
# ==============================================================================
def run_exp4_lesion_double_dissociation() -> Dict[str, Any]:
    print("\n=== Exp 4: 7-Circuit Brain Lesion & Double-Dissociation Study ===", flush=True)
    out: Dict[str, Any] = {}

    lesion_specs = [
        ("intact_full_cls", {}),
        ("lesion_1_ca3_episodic", {"lesion_ca3": True}),
        ("lesion_2_ca1_ec_map", {"lesion_ca1_ec": True}),
        ("lesion_3_sleep_replay_block", {"lesion_sleep_replay": True}),
        ("lesion_4_wake_fast_block", {"lesion_wake_fast": True}),
        ("lesion_5_inhibitory_interneurons", {"lesion_inhibition": True}),
        ("lesion_6_attractor_coupling", {"lesion_attractor": True}),
        ("lesion_7_pfc_swr_multihop", {"lesion_pfc_swr": True}),
        ("control_random_25pct_capacity", {"lesion_random_capacity_frac": 0.25}),
    ]

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        # Prepare 4 orthogonal cognitive test probes on identical data!
        # Probe 1 & 2: Reachable (episodic/symbolic) vs Unreachable (pure structural map) test subsets!
        m_probe = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=False)
        rng = np.random.default_rng(42)
        te_sub = list(test) if len(test) <= 2000 else [test[i] for i in sorted(rng.choice(len(test), 2000, replace=False))]
        reach_q, unreach_q = [], []
        for s0 in range(0, len(te_sub), bs):
            s1 = min(len(te_sub), s0 + bs)
            arr = np.asarray(te_sub[s0:s1], dtype=np.int32)
            hb = torch.from_numpy(arr[:, 0]).to(m_probe.device)
            rb = torch.from_numpy(arr[:, 1]).to(m_probe.device)
            tb = torch.from_numpy(arr[:, 2]).to(m_probe.device, dtype=torch.int64)
            c0, c1, c2, *_ = m_probe.compute_dendritic_drives_gpu(hb, rb)
            disc_at_t = (c0 + c1 + c2)[torch.arange(len(arr), device=m_probe.device), tb].cpu().numpy()
            for j, q in enumerate(te_sub[s0:s1]):
                if disc_at_t[j] > 1e-6:
                    reach_q.append(q)
                else:
                    unreach_q.append(q)
        del m_probe

        # Probe 3: Poisoned +20% Contradiction Audit (excluding ALL train|valid|test known edges!)
        all_known_set = set(train) | set(valid) | set(test)
        n_bad = max(50, int(round(0.20 * len(train))))
        bad_edges: List[Tuple[int, int, int]] = []
        bad_seen: Set[Tuple[int, int, int]] = set()
        while len(bad_edges) < n_bad:
            h0, r0, t0 = train[int(rng.integers(0, len(train)))]
            t_f = int(rng.integers(0, N))
            if t_f != h0 and t_f != t0 and (h0, r0, t_f) not in all_known_set and (h0, r0, t_f) not in bad_seen:
                bad_seen.add((h0, r0, t_f))
                bad_edges.append((h0, r0, t_f))
        poisoned_train = list(train) + bad_edges
        n_audit_clean = min(1000, len(train))
        n_audit_bad = min(1000, len(bad_edges))
        aud_clean = [train[i] for i in rng.choice(len(train), n_audit_clean, replace=False)]
        aud_bad = [bad_edges[i] for i in rng.choice(len(bad_edges), n_audit_bad, replace=False)]
        aud_triples = aud_clean + aud_bad
        aud_labels = np.array([0] * len(aud_clean) + [1] * len(aud_bad), dtype=np.int32)

        # Probe 4: 2-Wave CLS Streaming Double-Dissociation (Wake New-Entity vs Post-Stream Old Retained!)
        sched = _build_6wave_heterogeneous_schedule(N, train, test, seed=42)
        t0_e = sched["t0_edges"]
        ret_te = sched["retained_te"]
        # Shock wave 2 + shock wave 6 combined for crisp wake-vs-sleep dissociation test
        w_shock1 = sched["waves"][1]
        w_shock2 = sched["waves"][3]
        ents_s1 = sched["base_ents"] | w_shock1["new_ents"]
        new_te_s1 = [e for e in test if (e[0] in w_shock1["new_ents"] or e[2] in w_shock1["new_ents"]) and (e[0] in ents_s1 and e[2] in ents_s1)][:1000]

        ds_res: Dict[str, Any] = {
            "n_reachable_probe": len(reach_q),
            "n_unreachable_probe": len(unreach_q),
            "n_new_stream_probe": len(new_te_s1),
            "lesions": {},
        }
        print(f"\n  --- [{name} Lesion Matrix: reach={len(reach_q)}, unreach={len(unreach_q)}, new_stream={len(new_te_s1)}] ---", flush=True)

        for lname, overrides in lesion_specs:
            # A. Clean full-train model for Reachable, Unreachable & Noisy-Cue (sigma=1.0)
            cfg_l = CLSDynamicsConfig(**overrides)
            m_cln = HPRCLSDynamics(N, M, cfg_l).fit(train, seed=42, consolidate_pc=True)
            mrr_reach = m_cln.evaluate_filtered_gpu(reach_q, known_all, batch_size=bs)["ode"]["MRR"] if reach_q else 0.0
            mrr_unreach = m_cln.evaluate_filtered_gpu(unreach_q, known_all, batch_size=bs)["ode"]["MRR"] if unreach_q else 0.0
            mrr_noisy = m_cln.evaluate_filtered_gpu(te_sub, known_all, batch_size=bs, noise_std=1.0, noise_seed=101)["ode"]["MRR"]
            del m_cln

            # B. Poisoned +20% model for Contradiction Audit AUROC
            m_poi = HPRCLSDynamics(N, M, CLSDynamicsConfig(**overrides)).fit(poisoned_train, seed=42, consolidate_pc=True)
            aud_sc = m_poi.audit_contradiction_scores_gpu(aud_triples, batch_size=bs)
            aud_auroc = _auroc(aud_labels, aud_sc)
            del m_poi

            # C. Streaming Wake + Sleep model for CLS Double Dissociation:
            #    (1) Immediate Wake-1 New-Entity Plasticity (lesion_wake_fast hurts!)
            #    (2) Wave-1 Consolidation Survival AFTER Wave-2 arrives (Girardeau et al. 2009: lesion_sleep_replay hurts!)
            #    (3) Long-Term t=0 Old-Knowledge Retention!
            cfg_s = CLSDynamicsConfig(**overrides)
            m_str = HPRCLSDynamics(N, M, cfg_s).fit(t0_e, seed=42, consolidate_pc=True)
            # Shock 1 Wake (evaluate IMMEDIATELY during Wake to isolate Wake Fast Plasticity!)
            m_str.wake_ingest(N, w_shock1["add"], w_shock1["del"], seed=43)
            mrr_wake_new = m_str.evaluate_filtered_gpu(new_te_s1, known_all, batch_size=bs)["ode"]["MRR"] if new_te_s1 else 0.0
            if not cfg_s.lesion_sleep_replay:
                m_str.sleep_consolidate(seed=43)
            # Shock 2 Wake (overwrites fast hippocampal buffer unless Shock 1 was consolidated during Sleep!)
            m_str.wake_ingest(N, w_shock2["add"], w_shock2["del"], seed=44)
            mrr_w1_after_w2 = m_str.evaluate_filtered_gpu(new_te_s1, known_all, batch_size=bs)["ode"]["MRR"] if new_te_s1 else 0.0
            if not cfg_s.lesion_sleep_replay:
                m_str.sleep_consolidate(seed=44)
            mrr_old_ret = m_str.evaluate_filtered_gpu(ret_te, known_all, batch_size=bs)["ode"]["MRR"]
            del m_str

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            rec = {
                "reachable_MRR": round(mrr_reach, 4),
                "unreachable_structural_MRR": round(mrr_unreach, 4),
                "noisy_cue_s10_MRR": round(mrr_noisy, 4),
                "contradiction_audit_AUROC": round(aud_auroc, 4),
                "wake_new_entity_MRR": round(mrr_wake_new, 4),
                "w1_consolidation_after_w2_MRR": round(mrr_w1_after_w2, 4),
                "post_stream_old_retained_MRR": round(mrr_old_ret, 4),
            }
            ds_res["lesions"][lname] = rec
            print(
                f"    {lname:33s}: Reach={mrr_reach:.4f} | Unreach={mrr_unreach:.4f} | "
                f"WakeNew={mrr_wake_new:.4f} | W1AfterW2={mrr_w1_after_w2:.4f} | OldRet={mrr_old_ret:.4f} | "
                f"Audit={aud_auroc:.4f} | Noisy={mrr_noisy:.4f}",
                flush=True,
            )

        out[name] = ds_res

    return out


# ==============================================================================
# Exp 5: Pure Local Neural Dynamics on GraIL v1..v4 (Standard + Exact ULTRA Protocol + Target-Only Refit!)
# ==============================================================================
def run_exp5_grail_pure_dynamics_and_ultra_protocol() -> Dict[str, Any]:
    print("\n=== Exp 5: Pure Local Neural Dynamics on GraIL v1..v4 (Standard + ULTRA Protocol + Target-Only) ===", flush=True)
    out: Dict[str, Any] = {"splits": {}}

    for sk in GRAIL_SPLITS:
        sp = load_grail_split(sk)
        name = sp["name"]
        N1, N2, M = sp["N1"], sp["N2"], sp["M"]
        g1_tr = sp["g1_train"]
        g2_sup, g2_va, g2_te = sp["g2_support"], sp["g2_valid"], sp["g2_test"]
        gdim = min(192, max(16, min(N1, N2) - 2))

        known_fwd = build_filter_known(list(g2_sup), list(g2_va), list(g2_te))
        known_rev = _build_head_known(g2_sup, g2_va, g2_te, M)
        te_fwd = list(g2_te)
        te_rev = [(t, r + M, h) for h, r, t in g2_te]
        # Exact ULTRA protocol: merged valid + test + pessimistic tie handling!
        vt_fwd = list(g2_va) + list(g2_te)
        vt_rev = [(t, r + M, h) for h, r, t in vt_fwd]

        def _eval_both_protocols(model: HPRCLSDynamics) -> Dict[str, float]:
            e_t = model.evaluate_filtered_gpu(te_fwd, known_fwd, tie_mode="realistic")["ode"]
            e_h = model.evaluate_filtered_gpu(te_rev, known_rev, tie_mode="realistic")["ode"]
            u_t = model.evaluate_filtered_gpu(vt_fwd, known_fwd, tie_mode="pessimistic")["ode"]
            u_h = model.evaluate_filtered_gpu(vt_rev, known_rev, tie_mode="pessimistic")["ode"]
            return {
                "std_realistic_bidir_MRR": round(0.5 * (e_t["MRR"] + e_h["MRR"]), 4),
                "std_realistic_H10": round(0.5 * (e_t["Hits@10"] + e_h["Hits@10"]), 2),
                "ultra_merged_pessimistic_MRR": round(0.5 * (u_t["MRR"] + u_h["MRR"]), 4),
                "ultra_merged_pessimistic_H10": round(0.5 * (u_t["Hits@10"] + u_h["Hits@10"]), 2),
            }

        # 1. Fit pure local HPRCLSDynamics strictly on G_1
        cfg = CLSDynamicsConfig(grid_dim=gdim)
        t0 = time.perf_counter()
        m_g1 = HPRCLSDynamics(N1, M, cfg).fit(g1_tr, seed=42, consolidate_pc=True)
        fit_g1_s = time.perf_counter() - t0

        # 1a. Pure Zero-Shot Transfer (no G_2 velocity remap)
        m_zs = copy.deepcopy(m_g1)
        w_zs = m_zs.wake_ingest(N2, g2_sup, disjoint_graph=True, remap_local_dynamics=False, seed=42)
        res_zs = _eval_both_protocols(m_zs)
        res_zs["adapt_sec"] = w_zs["wake_sec"]
        del m_zs

        # 1b. Pure Local Dynamics Remap (local Oja + local homeostatic Delta-Rule ODE on G_2 support, cortical frozen!)
        w_rm = m_g1.wake_ingest(N2, g2_sup, disjoint_graph=True, remap_local_dynamics=True, seed=42)
        res_rm = _eval_both_protocols(m_g1)
        res_rm["adapt_sec"] = w_rm["wake_sec"]
        del m_g1

        # 2. Target-Graph-Only Local Dynamics Refit Control (zero G_1 transfer — isolates source-graph transfer gain!)
        t_tg0 = time.perf_counter()
        m_tgt = HPRCLSDynamics(N2, M, CLSDynamicsConfig(grid_dim=gdim)).fit(g2_sup, seed=42, consolidate_pc=True)
        tgt_fit_s = time.perf_counter() - t_tg0
        res_tgt = _eval_both_protocols(m_tgt)
        res_tgt["fit_sec"] = round(tgt_fit_s, 3)
        del m_tgt

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        out["splits"][name] = {
            "N1": N1, "N2": N2, "M": M,
            "entity_overlap": sp["entity_overlap"],
            "g1_fit_sec": round(fit_g1_s, 3),
            "cls_dynamics_zeroshot": res_zs,
            "cls_dynamics_local_remap": res_rm,
            "target_graph_only_refit": res_tgt,
            "transfer_delta_remap_minus_target_only_std": round(
                res_rm["std_realistic_bidir_MRR"] - res_tgt["std_realistic_bidir_MRR"], 4
            ),
            "transfer_delta_remap_minus_target_only_ultra": round(
                res_rm["ultra_merged_pessimistic_MRR"] - res_tgt["ultra_merged_pessimistic_MRR"], 4
            ),
        }
        print(
            f"  [Exp5 {name:12s}] PureDyn-ZS: std={res_zs['std_realistic_bidir_MRR']:.4f} / ultra={res_zs['ultra_merged_pessimistic_MRR']:.4f} ({res_zs['adapt_sec']:.2f}s) | "
            f"PureDyn-Remap: std={res_rm['std_realistic_bidir_MRR']:.4f} / ultra={res_rm['ultra_merged_pessimistic_MRR']:.4f} ({res_rm['adapt_sec']:.2f}s) | "
            f"TgtOnly: std={res_tgt['std_realistic_bidir_MRR']:.4f} / ultra={res_tgt['ultra_merged_pessimistic_MRR']:.4f} ({tgt_fit_s:.2f}s)",
            flush=True,
        )

    return out


def main() -> None:
    t_all = time.perf_counter()
    results: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "exp0_theorem1_fixed": run_exp0_theorem1_verification(),
    }
    exp1, exp2 = run_exp1_and_exp2_parity_and_attractor()
    results["exp1_pure_dynamics_parity"] = exp1
    results["exp2_functional_attractor_ode"] = exp2
    results["exp3_3seed_6wave_streaming_cls"] = run_exp3_streaming_cls_benchmark()
    results["exp4_7circuit_lesion_double_dissociation"] = run_exp4_lesion_double_dissociation()
    results["exp5_grail_pure_dynamics_and_ultra_protocol"] = run_exp5_grail_pure_dynamics_and_ultra_protocol()
    results["total_wall_sec"] = round(time.perf_counter() - t_all, 2)

    out_path = ROOT / "NSR" / "Results" / "hpr_bench_cls_dynamics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved complete HPR-CLS-Dynamics results ({results['total_wall_sec']}s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
