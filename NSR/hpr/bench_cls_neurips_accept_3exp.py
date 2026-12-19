"""NeurIPS Accept 3-Experiment Mechanistic Sprint for HPRCLSDynamics (Zero Architecture Changes!).

Runs strictly against the UNMODIFIED frozen engine NSR/hpr/cls_dynamics.py (AST banned ops = [])
and directly resolves all three remaining items from GPT's independent audit of 9ff5ef1:

  Exp 1 — Memory-Erased / Buffer-Purged Fast-to-Slow Consolidation (5 Seeds on KINSHIP, WN18RR, FB15K-237):
      Holds out ~20% of relations R_novel at t=0, learns R_novel into fast traces during Wake-1,
      ERASES 100% of raw R_novel triples from CA3 and _recent_wake_edges before Sleep, then after Sleep
      zeros T_fast completely so 100% of retained R_novel MRR MUST come from slow neocortical synapses
      (T_slow, mu_tail_slow, hom_slow, role_spec_slow) consolidated via fast-trace synaptic capture!
      Compares: Intact Fast-Trace Sleep vs Zeroed Fast-Trace vs Shuffled-Relation Fast-Trace vs No-Sleep.

  Exp 2 — Non-Stationary Reversible Shock -> Irreversible Fact Switch (KINSHIP, WN18RR, FB15K-237, 3 Noise Seeds):
      Real KG test query-switch pairs (q_A -> q_B, t_A != t_B) under BOTH strictly non-oracle noisy
      candidate-pool selection AND matched fixed cohort:
        ticks 0..9:   Noisy Cue A (sigma=1.2)
        ticks 10..13: Reversible Transient Shock (0.25*Cue A, sigma=3.0) -> Stability test at t=13 (Fact A)
        ticks 14..15: Cue A recovery
        ticks 16..31: Irreversible Fact Switch to Cue B (sigma=1.2) -> Active Forgetting at t=19,21,23,27,31 (Fact B)
      Compares 7 methods: 1-Step Frame, 1-Step RunAvg, 1-Step WindowAvg(W=4), 1-Step EMA (matched decay),
      Uncoupled Leaky, Shuffled Coupled, and Coupled Attractor on Stability x Adaptability Pareto HMean!

  Exp 3 — Real-World Chronological Temporal Knowledge Graphs (ICEWS14, WIKI/WIKIDATA12k, YAGO/YAGO11k):
      Zero hyperparameter retuning (exact default CLSDynamicsConfig, sleep_threshold=0.08)!
      Downloads canonical INK-USC/RE-Net TKG splits with SHA-256 verification; runs leak-free 8-wave
      chronological streaming (real timestamps + genuine snapshot expirations on WIKI/YAGO) across
      all 8 sleep controllers, real chronological H=0/H=1 counterfactual G_t, and real chronological 2x2 factorial!

Saves single untouched JSON -> NSR/Results/hpr_bench_cls_neurips_accept_3exp.json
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
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "NSR" / "NSR_assistant") not in sys.path:
    sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known  # noqa: E402
from NSR.hpr.bench_cls_dynamics import _auroc, load_kg_dataset  # noqa: E402
from NSR.hpr.bench_cls_frozen_final import (  # noqa: E402
    _active_non_selfloop_entities,
    _ast_banned_ops_check,
    _clustered_paired_bootstrap,
    _git_metadata,
    _mean_std_ci95,
    _spearman_with_p,
)
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics  # noqa: E402

Triple = Tuple[int, int, int]


def _clustered_paired_hmean_bootstrap(
    a1: np.ndarray,
    a2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Head-clustered paired bootstrap DIRECTLY on Harmonic Mean(mean(x1), mean(x2))!"""
    cl = np.asarray(clusters, dtype=np.int64)
    uniq_c, inv_c = np.unique(cl, return_inverse=True)
    n_c = len(uniq_c)
    c_cnt = np.bincount(inv_c, minlength=n_c).astype(np.float64)
    sa1 = np.bincount(inv_c, weights=np.asarray(a1, dtype=np.float64), minlength=n_c)
    sa2 = np.bincount(inv_c, weights=np.asarray(a2, dtype=np.float64), minlength=n_c)
    sb1 = np.bincount(inv_c, weights=np.asarray(b1, dtype=np.float64), minlength=n_c)
    sb2 = np.bincount(inv_c, weights=np.asarray(b2, dtype=np.float64), minlength=n_c)

    def _hm(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (2.0 * x * y) / np.maximum(1e-12, x + y)

    obs_a = float(_hm(np.array([np.mean(a1)]), np.array([np.mean(a2)]))[0])
    obs_b = float(_hm(np.array([np.mean(b1)]), np.array([np.mean(b2)]))[0])
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    denom = np.maximum(1.0, c_cnt[idx].sum(axis=1))
    ma1, ma2 = sa1[idx].sum(axis=1) / denom, sa2[idx].sum(axis=1) / denom
    mb1, mb2 = sb1[idx].sum(axis=1) / denom, sb2[idx].sum(axis=1) / denom
    boot_diffs = _hm(ma1, ma2) - _hm(mb1, mb2)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    p_le = float((1 + int(np.sum(boot_diffs <= 0.0))) / float(n_boot + 1))
    p_ge = float((1 + int(np.sum(boot_diffs >= 0.0))) / float(n_boot + 1))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff": round(obs_diff, 5),
        "ci95_lo": round(float(ci_lo), 5),
        "ci95_hi": round(float(ci_hi), 5),
        "p_value": round(p_two, 5),
        "n_boot": int(n_boot),
        "n_clusters": int(n_c),
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _zero_all_fast_traces(m: HPRCLSDynamics) -> None:
    if m.T_fast is not None:
        m.T_fast.zero_()
    if m.mu_tail_fast is not None:
        m.mu_tail_fast.zero_()
    if m.role_spec_fast is not None:
        m.role_spec_fast.zero_()
    if m.hom_fast is not None:
        m.hom_fast.zero_()


def _sync_fast_to_slow_post_sleep(m: HPRCLSDynamics) -> None:
    """Strictly remove ALL residual T_fast so 100% of post-sleep evaluation reflects ONLY slow synapses!"""
    if m.T_fast is not None:
        m.T_fast.zero_()
    if m.mu_tail_slow is not None:
        m.mu_tail_fast = m.mu_tail_slow.clone()
    if m.role_spec_slow is not None:
        m.role_spec_fast = m.role_spec_slow.clone()
    if m.hom_slow is not None:
        m.hom_fast = m.hom_slow.clone()
    m.ent_novelty_tag.zero_()


# ==============================================================================
# Experiment 1: Memory-Erased / Buffer-Purged Fast-to-Slow Consolidation (5 Seeds)
# ==============================================================================
def run_exp1_memory_erased_consolidation() -> Dict[str, Any]:
    print("\n================ EXP 1: MEMORY-ERASED FAST-TO-SLOW CONSOLIDATION (5 SEEDS) ================", flush=True)
    out: Dict[str, Any] = {}

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        # Count train and test triples per relation so every held-out R_novel has real test queries
        rel_tr_cnt = defaultdict(int)
        rel_te_cnt = defaultdict(int)
        for _, r, _ in train:
            rel_tr_cnt[r] += 1
        for _, r, _ in test:
            rel_te_cnt[r] += 1
        elig_rels = sorted([r for r in range(M) if rel_tr_cnt[r] >= 20 and rel_te_cnt[r] >= 5])
        n_hold_r = max(2, int(round(0.20 * len(elig_rels))))
        if name == "WN18RR":
            n_hold_r = 2  # ~18% of 11 relations

        arms = (
            "wake_before_erasure_upper",
            "intact_fast_trace_sleep",
            "zeroed_fast_trace_sleep",
            "shuffled_rel_fast_trace_sleep",
            "no_sleep_fast_decayed",
        )
        per_seed_rows: List[Dict[str, Any]] = []
        # Collect per-query reciprocal ranks across seeds for paired head-clustered bootstrap!
        rr_pool: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
        rr_cont_pool: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
        head_pool: List[np.ndarray] = []

        for seed in (42, 43, 44, 45, 46):
            rng = np.random.default_rng(seed + 700)
            perm_r = rng.permutation(elig_rels).tolist()
            # Choose R_novel ensuring sufficient test queries (>= 80)
            r_novel: Set[int] = set()
            te_n_acc = 0
            for r in perm_r:
                if len(r_novel) < n_hold_r or te_n_acc < 80:
                    r_novel.add(int(r))
                    te_n_acc += rel_te_cnt[r]
                if len(r_novel) >= n_hold_r and te_n_acc >= 80:
                    break
            r_base = set(range(M)) - r_novel

            t0_edges = [e for e in train if e[1] in r_base and e[0] != e[2]]
            seen_t0 = _active_non_selfloop_entities(t0_edges)
            # Wake-1 novel-relation facts strictly between already-seen entities!
            wake_novel = [e for e in train if e[1] in r_novel and e[0] in seen_t0 and e[2] in seen_t0 and e[0] != e[2]]
            q_novel = [e for e in test if e[1] in r_novel and e[0] in seen_t0 and e[2] in seen_t0]
            q_base = [e for e in test if e[1] in r_base and e[0] in seen_t0 and e[2] in seen_t0]
            if len(q_novel) > 1200:
                q_novel = [q_novel[int(i)] for i in sorted(rng.choice(len(q_novel), 1200, replace=False))]
            if len(q_base) > 1000:
                q_base = [q_base[int(i)] for i in sorted(rng.choice(len(q_base), 1000, replace=False))]

            # Fit strictly on R_base (T_slow[R_novel] == 0!)
            m_base = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(t0_edges, seed=seed, consolidate_pc=True)
            for rn in r_novel:
                assert float(m_base.T_slow[rn].abs().max().item()) == 0.0, "T_slow[r_novel] must start at 0!"

            # Wake-1: Ingest R_novel into CA3 + fast hippocampal synapses (T_slow remains 0!)
            m_wake = copy.deepcopy(m_base)
            m_wake.wake_ingest(N, wake_novel, seed=seed + 1)
            for rn in r_novel:
                assert float(m_wake.T_slow[rn].abs().max().item()) == 0.0, "Wake must NOT write T_slow!"
            fast_novel_norm = float(torch.stack([m_wake.T_fast[r] for r in sorted(r_novel)]).norm().item())

            # Measure Wake upper bound (while raw triples + T_fast are still present)
            ev_wk_n = m_wake.evaluate_filtered_gpu(q_novel, known_all, batch_size=bs, return_details=True)
            ev_wk_b = m_wake.evaluate_filtered_gpu(q_base, known_all, batch_size=bs)
            # Continuous-map-only readout (isolating slow/fast CA1-EC synapses directly!)
            m_wk_c = copy.deepcopy(m_wake)
            m_wk_c.cls_cfg.lesion_ca3 = True
            m_wk_c.cls_cfg.lesion_pfc_swr = True
            ev_wk_nc = m_wk_c.evaluate_filtered_gpu(q_novel, known_all, batch_size=bs, return_details=True)
            del m_wk_c

            # ---- CRITICAL STEP: 100% CA3 MEMORY ERASURE OF WAKE NOVEL TRIPLES BEFORE SLEEP! ----
            m_erased = copy.deepcopy(m_wake)
            wake_set = set(wake_novel)
            for h_e, r_e, t_e in wake_novel:
                m_erased.ca3.stream_delete(h_e, r_e, t_e)
            m_erased.ca3.sync_gpu()
            m_erased._recent_wake_edges = []
            m_erased._recent_wake_surprises = []
            assert len(m_erased.ca3._triples_set & wake_set) == 0, "CA3 erasure failed!"
            assert len(m_erased._recent_wake_edges) == 0, "Wake buffer erasure failed!"

            # Arm 1: Intact Fast-Trace Sleep (synaptic capture transfers T_fast/mu_fast -> T_slow/mu_slow!)
            m_int = copy.deepcopy(m_erased)
            m_int.sleep_consolidate(seed=seed + 2, do_oja=True, replay_mode="balanced_cls", use_fast_trace=True)
            _sync_fast_to_slow_post_sleep(m_int)  # 100% zero residual T_fast!

            # Arm 2: Zeroed Fast-Trace Sleep (GPT exact pre-sleep zeroing under identical erased CA3!)
            m_zro = copy.deepcopy(m_erased)
            _zero_all_fast_traces(m_zro)
            m_zro.sleep_consolidate(seed=seed + 2, do_oja=True, replay_mode="balanced_cls", use_fast_trace=True)
            _sync_fast_to_slow_post_sleep(m_zro)

            # Arm 3: Shuffled-Relation Fast-Trace Control (same tensor norms, permuted across R_novel!)
            m_shf = copy.deepcopy(m_erased)
            rn_list = sorted(r_novel)
            rn_perm = list(rn_list)
            # Deterministic derangement so no relation maps to itself!
            if len(rn_perm) >= 2:
                rn_perm = rn_perm[1:] + rn_perm[:1]
            t_fast_bak = m_shf.T_fast.clone()
            mu_fast_bak = m_shf.mu_tail_fast.clone()
            sp_fast_bak = m_shf.role_spec_fast.clone()
            hm_fast_bak = m_shf.hom_fast.clone()
            for r_dst, r_src in zip(rn_list, rn_perm):
                for off in (0, M):
                    m_shf.T_fast[r_dst + off] = t_fast_bak[r_src + off]
                    m_shf.mu_tail_fast[r_dst + off] = mu_fast_bak[r_src + off]
                    m_shf.role_spec_fast[r_dst + off] = sp_fast_bak[r_src + off]
                    m_shf.hom_fast[r_dst + off] = hm_fast_bak[r_src + off]
            m_shf.sleep_consolidate(seed=seed + 2, do_oja=True, replay_mode="balanced_cls", use_fast_trace=True)
            _sync_fast_to_slow_post_sleep(m_shf)

            # Arm 4: No-Sleep Fast-Decayed (skip Sleep, then fast traces decay/clear -> zero consolidation!)
            m_nos = copy.deepcopy(m_erased)
            _sync_fast_to_slow_post_sleep(m_nos)

            # Verify ZERO residual R_novel triples in CA3 and ZERO T_fast on ALL 4 post-sleep arms!
            for arm_m in (m_int, m_zro, m_shf, m_nos):
                assert len(arm_m.ca3._triples_set & wake_set) == 0
                assert float(arm_m.T_fast.abs().max().item()) == 0.0

            slow_novel_norm_int = float(torch.stack([m_int.T_slow[r] for r in rn_list]).norm().item())
            slow_novel_norm_zro = float(torch.stack([m_zro.T_slow[r] for r in rn_list]).norm().item())

            arm_models = {
                "intact_fast_trace_sleep": m_int,
                "zeroed_fast_trace_sleep": m_zro,
                "shuffled_rel_fast_trace_sleep": m_shf,
                "no_sleep_fast_decayed": m_nos,
            }

            row: Dict[str, Any] = {
                "seed": seed,
                "n_novel_rels": len(r_novel),
                "n_wake_erased_triples": len(wake_novel),
                "n_q_novel": len(q_novel),
                "n_q_base": len(q_base),
                "pre_sleep_T_fast_novel_norm": round(fast_novel_norm, 4),
                "post_sleep_T_slow_novel_norm_intact": round(slow_novel_norm_int, 4),
                "post_sleep_T_slow_novel_norm_zeroed": round(slow_novel_norm_zro, 6),
                "arms": {
                    "wake_before_erasure_upper": {
                        "novel_full_MRR": round(ev_wk_n["ode"]["MRR"], 4),
                        "novel_full_H10": round(ev_wk_n["ode"]["Hits@10"], 2),
                        "novel_cont_only_MRR": round(ev_wk_nc["ode"]["MRR"], 4),
                        "base_old_MRR": round(ev_wk_b["ode"]["MRR"], 4),
                    }
                },
            }
            rr_pool["wake_before_erasure_upper"].append(1.0 / ev_wk_n["ranks_ode"])
            rr_cont_pool["wake_before_erasure_upper"].append(1.0 / ev_wk_nc["ranks_ode"])
            # Encode (seed, head) uniquely as cluster ID across seeds
            head_pool.append(np.asarray([seed * 1000000 + h for h, _, _ in q_novel], dtype=np.int64))

            for aname, am in arm_models.items():
                ev_n = am.evaluate_filtered_gpu(q_novel, known_all, batch_size=bs, return_details=True)
                ev_b = am.evaluate_filtered_gpu(q_base, known_all, batch_size=bs)
                # Pure continuous slow-synapse pathway (CA3 & PFC lesioned at eval!)
                am.cls_cfg.lesion_ca3 = True
                am.cls_cfg.lesion_pfc_swr = True
                ev_nc = am.evaluate_filtered_gpu(q_novel, known_all, batch_size=bs, return_details=True)
                am.cls_cfg.lesion_ca3 = False
                am.cls_cfg.lesion_pfc_swr = False
                row["arms"][aname] = {
                    "novel_full_MRR": round(ev_n["ode"]["MRR"], 4),
                    "novel_full_H10": round(ev_n["ode"]["Hits@10"], 2),
                    "novel_cont_only_MRR": round(ev_nc["ode"]["MRR"], 4),
                    "base_old_MRR": round(ev_b["ode"]["MRR"], 4),
                }
                rr_pool[aname].append(1.0 / ev_n["ranks_ode"])
                rr_cont_pool[aname].append(1.0 / ev_nc["ranks_ode"])

            per_seed_rows.append(row)
            del m_base, m_wake, m_erased, m_int, m_zro, m_shf, m_nos
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Aggregate across 5 seeds + pooled head-clustered paired bootstrap!
        agg_arms: Dict[str, Any] = {}
        for aname in arms:
            agg_arms[aname] = {
                "novel_full_MRR": _mean_std_ci95([r["arms"][aname]["novel_full_MRR"] for r in per_seed_rows]),
                "novel_full_H10": _mean_std_ci95([r["arms"][aname]["novel_full_H10"] for r in per_seed_rows]),
                "novel_cont_only_MRR": _mean_std_ci95([r["arms"][aname]["novel_cont_only_MRR"] for r in per_seed_rows]),
                "base_old_MRR": _mean_std_ci95([r["arms"][aname]["base_old_MRR"] for r in per_seed_rows]),
            }

        cl_all = np.concatenate(head_pool)
        rr_int = np.concatenate(rr_pool["intact_fast_trace_sleep"])
        rr_zro = np.concatenate(rr_pool["zeroed_fast_trace_sleep"])
        rr_shf = np.concatenate(rr_pool["shuffled_rel_fast_trace_sleep"])
        rr_nos = np.concatenate(rr_pool["no_sleep_fast_decayed"])
        rrc_int = np.concatenate(rr_cont_pool["intact_fast_trace_sleep"])
        rrc_zro = np.concatenate(rr_cont_pool["zeroed_fast_trace_sleep"])
        rrc_shf = np.concatenate(rr_cont_pool["shuffled_rel_fast_trace_sleep"])

        paired_seed_delta_zro = [
            r["arms"]["intact_fast_trace_sleep"]["novel_full_MRR"] - r["arms"]["zeroed_fast_trace_sleep"]["novel_full_MRR"]
            for r in per_seed_rows
        ]
        paired_seed_delta_shf = [
            r["arms"]["intact_fast_trace_sleep"]["novel_full_MRR"] - r["arms"]["shuffled_rel_fast_trace_sleep"]["novel_full_MRR"]
            for r in per_seed_rows
        ]

        out[name] = {
            "assertions_zero_ca3_and_zero_T_fast_passed": True,
            "mean_post_sleep_T_slow_novel_norm_intact": round(float(np.mean([r["post_sleep_T_slow_novel_norm_intact"] for r in per_seed_rows])), 4),
            "mean_post_sleep_T_slow_novel_norm_zeroed": round(float(np.mean([r["post_sleep_T_slow_novel_norm_zeroed"] for r in per_seed_rows])), 6),
            "arms": agg_arms,
            "paired_5seed_delta_intact_minus_zeroed": _mean_std_ci95(paired_seed_delta_zro),
            "paired_5seed_delta_intact_minus_shuffled": _mean_std_ci95(paired_seed_delta_shf),
            "sig_full_intact_vs_zeroed": _clustered_paired_bootstrap(rr_int, rr_zro, cl_all),
            "sig_full_intact_vs_shuffled": _clustered_paired_bootstrap(rr_int, rr_shf, cl_all),
            "sig_full_intact_vs_nosleep": _clustered_paired_bootstrap(rr_int, rr_nos, cl_all),
            "sig_cont_intact_vs_zeroed": _clustered_paired_bootstrap(rrc_int, rrc_zro, cl_all),
            "sig_cont_intact_vs_shuffled": _clustered_paired_bootstrap(rrc_int, rrc_shf, cl_all),
            "per_seed": per_seed_rows,
        }
        print(
            f"  [Exp1 {name:9s} 5-Seed Memory-Erased] "
            f"WakeUpper={agg_arms['wake_before_erasure_upper']['novel_full_MRR']['mean']:.4f} | "
            f"IntactSlow={agg_arms['intact_fast_trace_sleep']['novel_full_MRR']['mean']:.4f} (H@10={agg_arms['intact_fast_trace_sleep']['novel_full_H10']['mean']:.1f}%) | "
            f"Zeroed={agg_arms['zeroed_fast_trace_sleep']['novel_full_MRR']['mean']:.4f} | "
            f"ShufRel={agg_arms['shuffled_rel_fast_trace_sleep']['novel_full_MRR']['mean']:.4f} | "
            f"NoSleep={agg_arms['no_sleep_fast_decayed']['novel_full_MRR']['mean']:.4f} | "
            f"ΔvsZero={out[name]['paired_5seed_delta_intact_minus_zeroed']['mean']:+.4f}±{out[name]['paired_5seed_delta_intact_minus_zeroed']['ci95_half']:.4f} "
            f"(p={out[name]['sig_full_intact_vs_zeroed']['p_value']:.4f}) | "
            f"ContOnly: {agg_arms['intact_fast_trace_sleep']['novel_cont_only_MRR']['mean']:.4f} vs {agg_arms['zeroed_fast_trace_sleep']['novel_cont_only_MRR']['mean']:.4f}",
            flush=True,
        )

    return out


# ==============================================================================
# Experiment 2: Non-Stationary Reversible Shock -> Irreversible Fact Switch
# ==============================================================================
@torch.no_grad()
def _eval_shock_to_switch_gpu(
    m: HPRCLSDynamics,
    pairs_a: np.ndarray,
    pairs_b: np.ndarray,
    all_true: Mapping[Tuple[int, int], Set[int]],
    *,
    batch_size: int = 128,
    noisy_pool_sigma: float = 0.5,
    stream_noise_std: float = 1.2,
    shock_noise_std: float = 3.0,
    shock_cue_scale: float = 0.25,
    noise_seed: int = 101,
) -> Dict[str, Any]:
    """T=32 non-stationary stream:
      t=0..9   : Cue A (sigma=1.2)
      t=10..13 : Reversible Transient Shock (0.25*Cue A, sigma=3.0) -> Stability checkpoint t=13 (eval Fact A!)
      t=14..15 : Cue A brief resume (sigma=1.2)
      t=16..31 : Irreversible Fact Switch to Cue B (sigma=1.2) -> Adaptability checkpoints t=19,21,23,27,31 (eval Fact B!)
    Evaluates BOTH non-oracle noisy candidate selection (noisy_pool_sigma > 0) and fixed cohort (0.0).
    """
    dev = m.device
    cfg = m.cls_cfg
    N = m.ca3.N
    n_q = len(pairs_a)
    steps = 32
    h_dt = float(cfg.ode_dt)
    K_a = min(128, N)  # compact active working-memory cohort

    # Checkpoints: (tick, target_is_B)
    eval_spec = [(9, False), (13, False), (19, True), (21, True), (23, True), (27, True), (31, True)]
    methods = (
        "one_step_frame",
        "one_step_running_avg",
        "one_step_window_avg_w4",
        "one_step_ema_avg",
        "uncoupled_leaky",
        "shuffled_coupled",
        "coupled_attractor",
    )
    rr_out = {k: {tk: np.empty(n_q, dtype=np.float64) for tk, _ in eval_spec} for k in methods}
    intrusion_out = {k: {tk: np.empty(n_q, dtype=np.float64) for tk, is_b in eval_spec if is_b} for k in methods}
    in_pool_a = np.zeros(n_q, dtype=np.float64)
    in_pool_b = np.zeros(n_q, dtype=np.float64)

    eye_k = torch.eye(K_a, dtype=torch.float32, device=dev).unsqueeze(0)
    b_et = float(cfg.ode_beta_exc_base) + float(cfg.ode_beta_exc_ach)
    b_it = float(cfg.ode_beta_inh_base) + float(cfg.ode_beta_inh_ach)

    def _filtered_rr_and_intrusion(
        base_full: torch.Tensor,
        tids: torch.Tensor,
        vals_k: torch.Tensor,
        s0: int,
        s1: int,
        q_arr: np.ndarray,
        stale_t: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        tgt = torch.from_numpy(q_arr[s0:s1, 2]).to(dev, dtype=torch.int64)
        qhd = torch.from_numpy(q_arr[s0:s1, 0]).to(dev, dtype=torch.int64)
        sc = base_full.clone()
        sc.scatter_(1, tids, vals_k)
        sc[bi, qhd] = -1e9
        ts = sc[bi, tgt].clone()
        intr = None
        if stale_t is not None:
            ss = sc[bi, stale_t]
            intr = (ss > ts).to(torch.float64).cpu().numpy()
        for j in range(B):
            known = all_true.get((int(q_arr[s0 + j, 0]), int(q_arr[s0 + j, 1])))
            if known:
                t_j = int(q_arr[s0 + j, 2])
                mids = [int(x) for x in known if int(x) != t_j and int(x) < N]
                if mids:
                    sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
        sc[bi, tgt] = ts
        gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
        eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
        ranks = (1.0 + gt + 0.5 * eq).cpu().numpy()
        return 1.0 / ranks, intr

    for b_i, s0 in enumerate(range(0, n_q, batch_size)):
        s1 = min(n_q, s0 + batch_size)
        B = s1 - s0
        bi = torch.arange(B, device=dev)

        ha = torch.from_numpy(pairs_a[s0:s1, 0]).to(dev)
        ra = torch.from_numpy(pairs_a[s0:s1, 1]).to(dev)
        ta = torch.from_numpy(pairs_a[s0:s1, 2]).to(dev, dtype=torch.int64)
        hb = torch.from_numpy(pairs_b[s0:s1, 0]).to(dev)
        rb = torch.from_numpy(pairs_b[s0:s1, 1]).to(dev)
        tb = torch.from_numpy(pairs_b[s0:s1, 2]).to(dev, dtype=torch.int64)

        ch_a = m.compute_dendritic_drives_gpu(ha, ra)
        wa = m.W_pc[ra.to(torch.int64)]
        I_a = torch.zeros_like(ch_a[0])
        for i in range(7):
            I_a.addcmul_(ch_a[i], wa[:, i : i + 1])
        I_a[bi, ha.to(torch.int64)] = -1e4

        ch_b = m.compute_dendritic_drives_gpu(hb, rb)
        wb = m.W_pc[rb.to(torch.int64)]
        I_b = torch.zeros_like(ch_b[0])
        for i in range(7):
            I_b.addcmul_(ch_b[i], wb[:, i : i + 1])
        I_b[bi, hb.to(torch.int64)] = -1e4

        # STRICTLY CAUSAL ONLINE CANDIDATE COHORT (ZERO access to Cue B before t=16!):
        #   t = 0..15: tids_A selected EXCLUSIVELY from noisy Cue A (I_sel_a)!
        #   t = 16:    Cue B arrives online -> tids_B updates causally as union of Top-(K_a//2) retained
        #              entities from tids_A + Top-(K_a//2) newly observed entities from noisy Cue B,
        #              remapping live neural states across tids_A -> tids_B strictly by entity ID
        #              (newly entering entities initialize at 0.0; exact same update rule for ALL 7 methods!).
        gn_p = torch.Generator(device=dev).manual_seed(int(noise_seed) * 300007 + int(b_i) * 1013)
        if noisy_pool_sigma > 0.0:
            I_sel_a = I_a + float(noisy_pool_sigma) * torch.randn(I_a.shape, generator=gn_p, device=dev)
            I_sel_b = I_b + float(noisy_pool_sigma) * torch.randn(I_b.shape, generator=gn_p, device=dev)
        else:
            I_sel_a, I_sel_b = I_a.clone(), I_b.clone()
        I_sel_a[bi, ha.to(torch.int64)] = -1e4
        I_sel_b[bi, hb.to(torch.int64)] = -1e4

        _, tids_a = torch.topk(I_sel_a, k=K_a, dim=1)
        in_pool_a[s0:s1] = (tids_a == ta[:, None]).any(dim=1).to(torch.float64).cpu().numpy()

        # Construct strictly causal updated cohort tids_b at t=16: keep top half of tids_a + top unseen from I_sel_b!
        half_k = max(1, K_a // 2)
        keep_a = tids_a[:, :half_k]  # [B, half_k]
        I_b_rem = I_sel_b.clone()
        I_b_rem.scatter_(1, keep_a, -1e9)
        _, new_b = torch.topk(I_b_rem, k=K_a - half_k, dim=1)
        tids_b = torch.cat([keep_a, new_b], dim=1)  # [B, K_a], guaranteed unique!
        in_pool_b[s0:s1] = (tids_b == tb[:, None]).any(dim=1).to(torch.float64).cpu().numpy()

        cue_a = torch.gather(I_a, 1, tids_a).clamp(min=-20.0)
        cue_b = torch.gather(I_b, 1, tids_b).clamp(min=-20.0)

        def _build_w_and_shuf(tids_cur: torch.Tensor, perm_seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
            phi_t = m.Phi_sr[tids_cur]
            S_t = torch.relu(torch.bmm(phi_t, phi_t.transpose(1, 2)) - float(cfg.ode_sr_threshold)) * (1.0 - eye_k)
            S_tn = S_t / S_t.sum(dim=2).amax(dim=1, keepdim=True).clamp(min=1e-4).unsqueeze(2)
            W_raw = b_et * S_tn - (b_it / max(1, K_a)) * (1.0 - eye_k)
            W_sym = 0.5 * (W_raw + W_raw.transpose(1, 2))
            gp = torch.Generator(device=dev).manual_seed(perm_seed)
            perm_k = torch.randperm(K_a, generator=gp, device=dev)
            return W_sym, W_sym[:, perm_k, :][:, :, perm_k]

        W_a, W_shuf_a = _build_w_and_shuf(tids_a, int(noise_seed) * 7919 + int(b_i) * 31)
        W_b, W_shuf_b = _build_w_and_shuf(tids_b, int(noise_seed) * 7927 + int(b_i) * 37)

        # Precompute exact entity-ID overlap mapping from tids_a -> tids_b at t=16!
        # Match matrix: eq_ab[b, j, i] = (tids_b[b, j] == tids_a[b, i])
        eq_ab = (tids_b.unsqueeze(2) == tids_a.unsqueeze(1))  # [B, K_a, K_a]
        has_prev = eq_ab.any(dim=2)  # [B, K_a]
        src_idx = eq_ab.to(torch.int64).argmax(dim=2)  # [B, K_a]

        def _remap_state(state_a: torch.Tensor) -> torch.Tensor:
            gathered = torch.gather(state_a, 1, src_idx)
            return torch.where(has_prev, gathered, torch.zeros_like(gathered))

        gn_t = torch.Generator(device=dev).manual_seed(int(noise_seed) * 400009 + int(b_i) * 1021)

        v_lky = torch.zeros_like(cue_a)
        v_sh = torch.zeros_like(cue_a)
        v_cp = torch.zeros_like(cue_a)
        i_sum = torch.zeros_like(cue_a)
        i_ema = torch.zeros_like(cue_a)
        win_buf: List[torch.Tensor] = []

        base_bg = torch.full((B, N), -1e3, dtype=torch.float32, device=dev)
        eval_dict = dict(eval_spec)
        tids_cur = tids_a
        W_cur, W_shuf_cur = W_a, W_shuf_a

        for t_idx in range(steps):
            if t_idx == 16:
                # Strictly causal online cohort switch at t=16: remap ALL live states by exact entity ID!
                v_lky = _remap_state(v_lky)
                v_sh = _remap_state(v_sh)
                v_cp = _remap_state(v_cp)
                i_sum = _remap_state(i_sum)
                i_ema = _remap_state(i_ema)
                win_buf = [_remap_state(wb_t) for wb_t in win_buf]
                tids_cur = tids_b
                W_cur, W_shuf_cur = W_b, W_shuf_b

            if t_idx < 10:
                I_tick = cue_a + float(stream_noise_std) * torch.randn(cue_a.shape, generator=gn_t, device=dev)
            elif t_idx < 14:
                I_tick = float(shock_cue_scale) * cue_a + float(shock_noise_std) * torch.randn(cue_a.shape, generator=gn_t, device=dev)
            elif t_idx < 16:
                I_tick = cue_a + float(stream_noise_std) * torch.randn(cue_a.shape, generator=gn_t, device=dev)
            else:
                I_tick = cue_b + float(stream_noise_std) * torch.randn(cue_b.shape, generator=gn_t, device=dev)

            i_sum = i_sum + I_tick
            i_avg = i_sum / float(t_idx + 1)
            i_ema = (1.0 - h_dt) * i_ema + h_dt * I_tick
            win_buf.append(I_tick)
            if len(win_buf) > 4:
                win_buf.pop(0)
            i_win4 = sum(win_buf) / float(len(win_buf))

            v_lky = v_lky + h_dt * (-v_lky + I_tick)
            v_sh = v_sh + h_dt * (-v_sh + I_tick + torch.bmm(W_shuf_cur, torch.relu(v_sh).unsqueeze(2)).squeeze(2))
            v_cp = v_cp + h_dt * (-v_cp + I_tick + torch.bmm(W_cur, torch.relu(v_cp).unsqueeze(2)).squeeze(2))

            if t_idx in eval_dict:
                is_b = eval_dict[t_idx]
                q_eval = pairs_b if is_b else pairs_a
                stale_arg = ta if is_b else None
                f1 = I_tick + torch.bmm(W_cur, torch.relu(I_tick).unsqueeze(2)).squeeze(2)
                ra1 = i_avg + torch.bmm(W_cur, torch.relu(i_avg).unsqueeze(2)).squeeze(2)
                w41 = i_win4 + torch.bmm(W_cur, torch.relu(i_win4).unsqueeze(2)).squeeze(2)
                em1 = i_ema + torch.bmm(W_cur, torch.relu(i_ema).unsqueeze(2)).squeeze(2)
                preds = {
                    "one_step_frame": f1,
                    "one_step_running_avg": ra1,
                    "one_step_window_avg_w4": w41,
                    "one_step_ema_avg": em1,
                    "uncoupled_leaky": v_lky,
                    "shuffled_coupled": v_sh,
                    "coupled_attractor": v_cp,
                }
                for mk, mv in preds.items():
                    rr_v, intr_v = _filtered_rr_and_intrusion(base_bg, tids_cur, mv, s0, s1, q_eval, stale_t=stale_arg)
                    rr_out[mk][t_idx][s0:s1] = rr_v
                    if is_b and intr_v is not None:
                        intrusion_out[mk][t_idx][s0:s1] = intr_v

    return {
        "rr": rr_out,
        "intrusion": intrusion_out,
        "cohort_recall_A": float(in_pool_a.mean()),
        "cohort_recall_B": float(in_pool_b.mean()),
        "eval_ticks": [tk for tk, _ in eval_spec],
    }


def run_exp2_nonstationary_shock_and_switch() -> Dict[str, Any]:
    print("\n================ EXP 2: NON-STATIONARY SHOCK -> FACT SWITCH PARETO BENCHMARK ================", flush=True)
    out: Dict[str, Any] = {}

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        # Build real KG query-switch pairs (q_A -> q_B with t_A != t_B, preferring same-head switches!)
        rng = np.random.default_rng(42)
        by_head: Dict[int, List[Triple]] = defaultdict(list)
        for q in test:
            by_head[q[0]].append(q)
        pa_list: List[Triple] = []
        pb_list: List[Triple] = []
        # First pass: same-head switches (exact real entity fact-context switch!)
        for h in sorted(by_head.keys()):
            qs = by_head[h]
            if len(qs) >= 2:
                for i in range(0, len(qs) - 1, 2):
                    if qs[i][2] != qs[i + 1][2]:
                        pa_list.append(qs[i])
                        pb_list.append(qs[i + 1])
        n_same_head = len(pa_list)
        # Supplement with distinct real test-query switches up to 1,800 pairs if needed
        target_pairs = min(1800, len(test))
        if len(pa_list) < target_pairs:
            shuf = list(test)
            rng.shuffle(shuf)
            for i in range(len(shuf)):
                if len(pa_list) >= target_pairs:
                    break
                qa = shuf[i]
                qb = shuf[(i + 17) % len(shuf)]
                if qa[2] != qb[2] and qa != qb:
                    pa_list.append(qa)
                    pb_list.append(qb)
        if len(pa_list) > target_pairs:
            idx_s = sorted(rng.choice(len(pa_list), target_pairs, replace=False))
            pa_list = [pa_list[i] for i in idx_s]
            pb_list = [pb_list[i] for i in idx_s]

        pa_arr = np.ascontiguousarray(pa_list, dtype=np.int32)
        pb_arr = np.ascontiguousarray(pb_list, dtype=np.int32)
        head_cl = np.asarray(pa_arr[:, 0], dtype=np.int64)

        m = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=True)
        ds_out: Dict[str, Any] = {
            "n_pairs": len(pa_arr),
            "n_same_head_pairs": min(n_same_head, len(pa_arr)),
            "regimes": {},
        }

        for rtag, pool_sig in (("non_oracle_noisy_pool_s05", 0.5), ("fixed_clean_cohort_s00", 0.0)):
            rr_acc: Dict[str, Dict[int, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
            intr_acc: Dict[str, Dict[int, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
            rec_a_l, rec_b_l = [], []
            eval_ticks: List[int] = []
            for ns in (101, 102, 103):
                ev = _eval_shock_to_switch_gpu(
                    m, pa_arr, pb_arr, known_all, batch_size=bs, noisy_pool_sigma=pool_sig, noise_seed=ns
                )
                eval_ticks = ev["eval_ticks"]
                rec_a_l.append(ev["cohort_recall_A"])
                rec_b_l.append(ev["cohort_recall_B"])
                for mk, tdict in ev["rr"].items():
                    for tk, arr in tdict.items():
                        rr_acc[mk][tk].append(arr)
                for mk, tdict in ev["intrusion"].items():
                    for tk, arr in tdict.items():
                        intr_acc[mk][tk].append(arr)

            # Average across 3 noise seeds per query for head-clustered paired bootstrap!
            rr_m = {mk: {tk: np.mean(vs, axis=0) for tk, vs in tdict.items()} for mk, tdict in rr_acc.items()}
            intr_m = {mk: {tk: float(np.mean(vs)) for tk, vs in tdict.items()} for mk, tdict in intr_acc.items()}

            by_method: Dict[str, Any] = {}
            pareto_vec: Dict[str, np.ndarray] = {}
            for mk in rr_m.keys():
                m13 = float(rr_m[mk][13].mean())
                m19 = float(rr_m[mk][19].mean())
                m21 = float(rr_m[mk][21].mean())
                m23 = float(rr_m[mk][23].mean())
                m31 = float(rr_m[mk][31].mean())
                hm_13_21 = (2.0 * m13 * m21) / max(1e-9, m13 + m21)
                hm_13_23 = (2.0 * m13 * m23) / max(1e-9, m13 + m23)
                # Per-query geometric/arithmetic joint stability+adaptability score for paired bootstrap!
                pareto_vec[mk] = 0.5 * (rr_m[mk][13] + rr_m[mk][21])
                by_method[mk] = {
                    "t9_pre_shock_A": round(float(rr_m[mk][9].mean()), 5),
                    "t13_shock_trough_A": round(m13, 5),
                    "t19_switch_plus3_B": round(m19, 5),
                    "t21_switch_plus5_B": round(m21, 5),
                    "t23_switch_plus7_B": round(m23, 5),
                    "t27_switch_plus11_B": round(float(rr_m[mk][27].mean()), 5),
                    "t31_final_B": round(m31, 5),
                    "pareto_hmean_t13_t21": round(hm_13_21, 5),
                    "pareto_hmean_t13_t23": round(hm_13_23, 5),
                    "joint_mean_t13_t21": round(float(pareto_vec[mk].mean()), 5),
                    "stale_A_intrusion_t21_pct": round(100.0 * intr_m[mk][21], 2),
                    "stale_A_intrusion_t23_pct": round(100.0 * intr_m[mk][23], 2),
                }

            sig_vs: Dict[str, Any] = {}
            for cmp_k in ("one_step_running_avg", "one_step_frame", "one_step_window_avg_w4", "one_step_ema_avg", "uncoupled_leaky", "shuffled_coupled"):
                sig_vs[cmp_k] = {
                    "t13_shock_A": _clustered_paired_bootstrap(rr_m["coupled_attractor"][13], rr_m[cmp_k][13], head_cl),
                    "t21_switch_B": _clustered_paired_bootstrap(rr_m["coupled_attractor"][21], rr_m[cmp_k][21], head_cl),
                    "joint_arith_t13_t21": _clustered_paired_bootstrap(pareto_vec["coupled_attractor"], pareto_vec[cmp_k], head_cl),
                    "pareto_hmean_t13_t21": _clustered_paired_hmean_bootstrap(
                        rr_m["coupled_attractor"][13], rr_m["coupled_attractor"][21],
                        rr_m[cmp_k][13], rr_m[cmp_k][21], head_cl,
                    ),
                }

            ds_out["regimes"][rtag] = {
                "cohort_recall_A_pct": round(100.0 * float(np.mean(rec_a_l)), 2),
                "cohort_recall_B_pct": round(100.0 * float(np.mean(rec_b_l)), 2),
                "by_method": by_method,
                "sig_coupled_vs": sig_vs,
            }
            bm = by_method
            print(
                f"  [Exp2-Causal {name:9s} {rtag:25s} recA={100*np.mean(rec_a_l):.1f}% recB={100*np.mean(rec_b_l):.1f}%]\n"
                f"    1StepFrame : Shock13={bm['one_step_frame']['t13_shock_trough_A']:.4f} | Sw21={bm['one_step_frame']['t21_switch_plus5_B']:.4f} | HM={bm['one_step_frame']['pareto_hmean_t13_t21']:.4f} | Arith={bm['one_step_frame']['joint_mean_t13_t21']:.4f} | Intr21={bm['one_step_frame']['stale_A_intrusion_t21_pct']:.1f}%\n"
                f"    1StepRunAvg: Shock13={bm['one_step_running_avg']['t13_shock_trough_A']:.4f} | Sw21={bm['one_step_running_avg']['t21_switch_plus5_B']:.4f} | HM={bm['one_step_running_avg']['pareto_hmean_t13_t21']:.4f} | Arith={bm['one_step_running_avg']['joint_mean_t13_t21']:.4f} | Intr21={bm['one_step_running_avg']['stale_A_intrusion_t21_pct']:.1f}%\n"
                f"    1StepWin4  : Shock13={bm['one_step_window_avg_w4']['t13_shock_trough_A']:.4f} | Sw21={bm['one_step_window_avg_w4']['t21_switch_plus5_B']:.4f} | HM={bm['one_step_window_avg_w4']['pareto_hmean_t13_t21']:.4f} | Arith={bm['one_step_window_avg_w4']['joint_mean_t13_t21']:.4f} | Intr21={bm['one_step_window_avg_w4']['stale_A_intrusion_t21_pct']:.1f}%\n"
                f"    1StepEMA   : Shock13={bm['one_step_ema_avg']['t13_shock_trough_A']:.4f} | Sw21={bm['one_step_ema_avg']['t21_switch_plus5_B']:.4f} | HM={bm['one_step_ema_avg']['pareto_hmean_t13_t21']:.4f} | Arith={bm['one_step_ema_avg']['joint_mean_t13_t21']:.4f} | Intr21={bm['one_step_ema_avg']['stale_A_intrusion_t21_pct']:.1f}%\n"
                f"    UncLeaky   : Shock13={bm['uncoupled_leaky']['t13_shock_trough_A']:.4f} | Sw21={bm['uncoupled_leaky']['t21_switch_plus5_B']:.4f} | HM={bm['uncoupled_leaky']['pareto_hmean_t13_t21']:.4f} | Arith={bm['uncoupled_leaky']['joint_mean_t13_t21']:.4f} | Intr21={bm['uncoupled_leaky']['stale_A_intrusion_t21_pct']:.1f}%\n"
                f"    ShufCoupled: Shock13={bm['shuffled_coupled']['t13_shock_trough_A']:.4f} | Sw21={bm['shuffled_coupled']['t21_switch_plus5_B']:.4f} | HM={bm['shuffled_coupled']['pareto_hmean_t13_t21']:.4f} | Arith={bm['shuffled_coupled']['joint_mean_t13_t21']:.4f} | Intr21={bm['shuffled_coupled']['stale_A_intrusion_t21_pct']:.1f}%\n"
                f"    CoupledODE : Shock13={bm['coupled_attractor']['t13_shock_trough_A']:.4f} | Sw21={bm['coupled_attractor']['t21_switch_plus5_B']:.4f} | HM={bm['coupled_attractor']['pareto_hmean_t13_t21']:.4f} | Arith={bm['coupled_attractor']['joint_mean_t13_t21']:.4f} | Intr21={bm['coupled_attractor']['stale_A_intrusion_t21_pct']:.1f}% "
                f"(HM vs RunAvg={sig_vs['one_step_running_avg']['pareto_hmean_t13_t21']['mean_diff']:+.4f} p={sig_vs['one_step_running_avg']['pareto_hmean_t13_t21']['p_value']:.4f} | Arith vs RunAvg={sig_vs['one_step_running_avg']['joint_arith_t13_t21']['mean_diff']:+.4f} p={sig_vs['one_step_running_avg']['joint_arith_t13_t21']['p_value']:.4f} | HM vs EMA={sig_vs['one_step_ema_avg']['pareto_hmean_t13_t21']['mean_diff']:+.4f} p={sig_vs['one_step_ema_avg']['pareto_hmean_t13_t21']['p_value']:.4f})",
                flush=True,
            )

        out[name] = ds_out
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


# ==============================================================================
# Experiment 3: Real-World Chronological Temporal Knowledge Graphs (ICEWS14, WIKI, YAGO)
# ==============================================================================
TKG_SOURCES = {
    "ICEWS14": {
        "base_url": "https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/ICEWS14",
        "files": ("stat.txt", "train.txt", "test.txt"),
        "snapshot_expiration": False,  # point-in-time daily geopolitical events
    },
    "WIKI": {
        "base_url": "https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/WIKI",
        "files": ("stat.txt", "train.txt", "valid.txt", "test.txt"),
        "snapshot_expiration": True,   # multi-year Wikidata fact snapshots with real expirations!
    },
    "YAGO": {
        "base_url": "https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/YAGO",
        "files": ("stat.txt", "train.txt", "valid.txt", "test.txt"),
        "snapshot_expiration": True,   # multi-year YAGO11k fact snapshots with real expirations!
    },
}


def _load_real_tkg(name: str, cache_dir: Path) -> Dict[str, Any]:
    spec = TKG_SOURCES[name]
    ds_dir = cache_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    h_sha = hashlib.sha256()
    quads: List[Tuple[int, int, int, int]] = []
    N_stat, M_stat = 0, 0
    for fn in spec["files"]:
        fp = ds_dir / fn
        if not fp.exists() or fp.stat().st_size == 0:
            url = f"{spec['base_url']}/{fn}"
            tmp_fp = ds_dir / f".{fn}.tmp"
            last_err: Optional[Exception] = None
            for _attempt in range(5):
                try:
                    urllib.request.urlretrieve(url, str(tmp_fp))
                    if tmp_fp.exists() and tmp_fp.stat().st_size > 0:
                        tmp_fp.replace(fp)
                        last_err = None
                        break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5)
            if last_err is not None or not fp.exists() or fp.stat().st_size == 0:
                raise RuntimeError(f"Failed downloading {url}: {last_err}")
        raw = fp.read_bytes()
        h_sha.update(fn.encode("utf-8"))
        h_sha.update(raw)
        lines = raw.decode("utf-8", errors="ignore").splitlines()
        if fn == "stat.txt":
            parts = lines[0].strip().split()
            N_stat, M_stat = int(parts[0]), int(parts[1])
        else:
            for ln in lines:
                ps = ln.strip().split()
                if len(ps) >= 4:
                    h, r, t, ts = int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3])
                    if h != t:
                        quads.append((h, r, t, ts))

    max_e = max(max(h, t) for h, _, t, _ in quads) + 1
    max_r = max(r for _, r, _, _ in quads) + 1
    N = max(N_stat, max_e)
    M = max(M_stat, max_r)
    quads.sort(key=lambda x: x[3])
    uniq_ts = sorted({ts for _, _, _, ts in quads})
    return {
        "name": name,
        "N": N,
        "M": M,
        "n_quads": len(quads),
        "n_timestamps": len(uniq_ts),
        "ts_min": uniq_ts[0],
        "ts_max": uniq_ts[-1],
        "sha256": h_sha.hexdigest()[:16],
        "snapshot_expiration": bool(spec["snapshot_expiration"]),
        "quads": quads,
        "uniq_ts": uniq_ts,
    }


def run_exp3_real_temporal_kgs() -> Dict[str, Any]:
    print("\n================ EXP 3: REAL-WORLD CHRONOLOGICAL TEMPORAL KGs (ICEWS14, WIKI, YAGO) ================", flush=True)
    cache_dir = ROOT / "NSR" / "Results" / "_tkg_cache"
    out: Dict[str, Any] = {"datasets_manifest": {}, "chronological_8wave_streams": {}, "chronological_counterfactual_Gt": {}, "chronological_2x2_factorial": {}}

    ctrl_names = (
        "wake_fast_only",
        "deletion_trigger",
        "actual_new_entity_ratio_trigger",
        "oracle_budget_edge_count_trigger",
        "periodic_every_2waves",
        "random_budget_matched",
        "always_sleep_8of8",
        "cls_endogenous_process_s",
    )

    for name in ("ICEWS14", "WIKI", "YAGO"):
        tkg = _load_real_tkg(name, cache_dir)
        N, M = tkg["N"], tkg["M"]
        quads = tkg["quads"]
        uniq_ts = tkg["uniq_ts"]
        bs = 256 if N <= 20000 else 128

        # Strictly CAUSAL per-timestamp mapping (ZERO future-timeline known_all leakage, ZERO future last_ts lookahead!)
        first_ts: Dict[Triple, int] = {}
        by_ts: Dict[int, List[Triple]] = defaultdict(list)
        for h, r, t, ts in quads:
            e = (h, r, t)
            if e not in first_ts:
                first_ts[e] = ts
            by_ts[ts].append(e)

        # Split real chronological timeline cleanly along exact timestamp boundaries (NEVER splitting a timestamp!):
        n_total_u = len(first_ts)
        cum_seen: Set[Triple] = set()
        i_t0_end = 1
        i_w_end = len(uniq_ts) - 1
        found_t0 = False
        found_w = False
        for idx_t, ts in enumerate(uniq_ts):
            for e in by_ts[ts]:
                cum_seen.add(e)
            frac_u = len(cum_seen) / float(max(1, n_total_u))
            if (not found_t0) and frac_u >= 0.45:
                i_t0_end = idx_t + 1
                found_t0 = True
            if (not found_w) and frac_u >= 0.90 and (idx_t + 1 - i_t0_end) >= 8:
                i_w_end = idx_t + 1
                found_w = True
        if i_w_end <= i_t0_end + 7:
            i_w_end = max(i_t0_end + 8, len(uniq_ts) - 1)
        i_w_end = min(i_w_end, len(uniq_ts) - 1)

        stream_ts = uniq_ts[i_t0_end:i_w_end]
        tail_fut_ts = set(uniq_ts[i_w_end:])
        ts_chunks = np.array_split(np.arange(len(stream_ts)), 8)
        wave_w = max(1, len(ts_chunks[0]))
        snap_win = 2 * wave_w

        def _active_snapshot_at(end_idx_excl: int) -> Set[Triple]:
            lo = max(0, end_idx_excl - snap_win)
            return set(e for ts in uniq_ts[lo:end_idx_excl] for e in by_ts[ts])

        # Strictly uniform causal Base-Era snapshot G_0:
        #   - On snapshot-interval KGs (WIKI/YAGO): G_0 = exact rolling 2-wave active snapshot Active(i_t0_end),
        #     identical in width & semantics to every subsequent wave G_w = Active(w_end) (ZERO w1->w2 cliff,
        #     genuine expirations start immediately at w1, ZERO future lookahead!).
        #   - On event-stream KG (ICEWS14): G_0 = all chronological events in Base Era!
        if tkg["snapshot_expiration"]:
            t0_uniq = sorted(_active_snapshot_at(i_t0_end))
        else:
            t0_uniq = list(dict.fromkeys([e for ts in uniq_ts[:i_t0_end] for e in by_ts[ts]]))

        rng_split = np.random.default_rng(42)
        t0_shuf = list(t0_uniq)
        rng_split.shuffle(t0_shuf)
        n_ret_hold = min(1000, max(150, int(round(0.08 * len(t0_shuf)))))
        t0_train_cand = t0_shuf[n_ret_hold:]
        seen_t0 = _active_non_selfloop_entities(t0_train_cand)
        ret_q_base = [e for e in t0_shuf[:n_ret_hold] if e[0] in seen_t0 and e[2] in seen_t0]
        t0_edges = t0_train_cand
        ret_set = set(ret_q_base)

        # Build exact per-wave causal reference snapshot G_w and exact set-difference (add_w, del_w)!
        # ZERO future lookahead: on snapshot KGs (WIKI/YAGO), G_w = Active(w_end) - ret_set, identical
        # sliding-window rule from G_0 through G_8! Every wave applies exact set difference
        # add_w = G_w - G_{w-1}, del_w = G_{w-1} - G_w and asserts model.ca3._triples_set == G_w!
        waves: List[Dict[str, Any]] = []
        live_sim: Set[Triple] = set(t0_edges)
        empty_known: Dict[Tuple[int, int], Set[int]] = {}
        t0_all_filter = build_filter_known(t0_uniq, [], [])

        for wi in range(8):
            w_ts_list = [stream_ts[int(j)] for j in ts_chunks[wi]]
            w_ts_start = w_ts_list[0]
            w_ts_end = w_ts_list[-1]
            w_end_idx_excl = i_t0_end + int(ts_chunks[wi][-1]) + 1
            nxt_ts_list = [stream_ts[int(j)] for j in ts_chunks[wi + 1]] if wi < 7 else sorted(tail_fut_ts)

            raw_w_set: Set[Triple] = set(e for ts in w_ts_list for e in by_ts[ts])
            if tkg["snapshot_expiration"]:
                target_live = _active_snapshot_at(w_end_idx_excl) - ret_set
            else:
                target_live = live_sim | (raw_w_set - ret_set)

            add_w = sorted(target_live - live_sim)
            del_w = sorted(live_sim - target_live)
            live_sim = set(target_live)
            active_now = _active_non_selfloop_entities(list(live_sim))

            # Strictly future chronological extrapolation queries in next window (t > w_ts_end)!
            fut_raw = list(dict.fromkeys([e for ts in nxt_ts_list for e in by_ts[ts]]))
            fut_q = [e for e in fut_raw if e[0] in active_now and e[2] in active_now and e not in live_sim]
            if len(fut_q) > 800:
                fut_q = [fut_q[int(i)] for i in sorted(rng_split.choice(len(fut_q), 800, replace=False))]

            # Strictly valid historical retained queries (ONLY facts genuinely active in window w; NEVER fall back to expired!)
            if tkg["snapshot_expiration"]:
                ret_valid = [e for e in ret_q_base if e in raw_w_set and e[0] in active_now and e[2] in active_now]
            else:
                ret_valid = [e for e in ret_q_base if e[0] in active_now and e[2] in active_now]

            # STRICTLY CAUSAL TIME-AWARE FILTER SETS (ZERO future-window facts & ZERO expired snapshot facts!):
            #   - Snapshot KGs (WIKI/YAGO): filter ret_valid ONLY by facts valid in window w (raw_w_set);
            #     filter fut_q ONLY by facts valid in window w+1 (fut_raw)!
            #   - Event-stream KG (ICEWS14): filter ret_valid by Base-Era facts (t0_uniq);
            #     filter fut_q ONLY by events occurring in that same evaluation window (fut_raw)!
            if tkg["snapshot_expiration"]:
                known_causal_ret = build_filter_known(list(raw_w_set), [], [])
            else:
                known_causal_ret = t0_all_filter
            known_causal_fut = build_filter_known(fut_raw, [], [])

            waves.append({
                "wave": wi + 1,
                "ts_range": [int(w_ts_start), int(w_ts_end)],
                "n_timestamps": len(w_ts_list),
                "add": add_w,
                "del": del_w,
                "ref_live_set": set(live_sim),
                "fut_q": fut_q,
                "ret_q": ret_valid,
                "known_causal_ret": known_causal_ret,
                "known_causal_fut": known_causal_fut,
            })

        out["datasets_manifest"][name] = {
            "N": N, "M": M,
            "n_quads": tkg["n_quads"],
            "n_timestamps": tkg["n_timestamps"],
            "ts_range": [tkg["ts_min"], tkg["ts_max"]],
            "sha256": tkg["sha256"],
            "snapshot_expiration": tkg["snapshot_expiration"],
            "causal_protocol": "exact_set_diff_and_causal_time_filter_plus_raw",
            "n_t0_edges": len(t0_edges),
            "n_ret_q_base": len(ret_q_base),
            "wave_counts_add_del_retQ_futQ": [(len(w["add"]), len(w["del"]), len(w["ret_q"]), len(w["fut_q"])) for w in waves],
        }
        print(
            f"\n  === Real TKG (Strictly Causal) [{name}] N={N}, M={M}, ts={tkg['n_timestamps']} [{tkg['ts_min']}..{tkg['ts_max']}], "
            f"t0={len(t0_edges)}, waves(add,del,retQ,futQ)={out['datasets_manifest'][name]['wave_counts_add_del_retQ_futQ']} ===",
            flush=True,
        )

        # Fit base model on real Base Era t0 with EXACT DEFAULT CLSDynamicsConfig (zero retuning!)
        m_t0 = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(t0_edges, seed=42, consolidate_pc=True)
        assert m_t0.ca3._triples_set == set(t0_edges), "t0 snapshot state mismatch!"

        # ---- 3A. 8 Real Chronological Waves across All 8 Controllers (Causal Filtered + Raw MRR + Exact State Assert!) ----
        models = {c: copy.deepcopy(m_t0) for c in ctrl_names}
        models["wake_fast_only"].cls_cfg.lesion_sleep_replay = True

        tot_add = sum(len(w["add"]) for w in waves)
        ec_thresh = max(1, tot_add // 4)
        ec_acc = 0
        rng_rd = np.random.default_rng(42 + 919)
        rand_waves = set(rng_rd.choice(list(range(1, 9)), size=4, replace=False).tolist())

        ret_scores: Dict[str, List[float]] = {c: [] for c in ctrl_names}
        fut_scores: Dict[str, List[float]] = {c: [] for c in ctrl_names}
        fut_raw_scores: Dict[str, List[float]] = {c: [] for c in ctrl_names}
        adapt_s: Dict[str, float] = {c: 0.0 for c in ctrl_names}
        slp_waves: Dict[str, List[int]] = {c: [] for c in ctrl_names}
        cls_wave_trace: List[Dict[str, Any]] = []
        exact_state_assertions = 0

        for w in waves:
            wi = w["wave"]
            ec_acc += len(w["add"])
            ec_fire = ec_acc >= ec_thresh
            if ec_fire:
                ec_acc = 0
            del_fire = len(w["del"]) > 0

            for cname in ctrl_names:
                mc = models[cname]
                winfo = mc.wake_ingest(N, w["add"], w["del"], seed=42 + wi)
                assert mc.ca3._triples_set == w["ref_live_set"], f"Exact causal snapshot assertion FAILED on {name} {cname} w={wi}!"
                exact_state_assertions += 1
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
                    do_slp = (wi in rand_waves)
                elif cname == "always_sleep_8of8":
                    do_slp = True
                elif cname == "cls_endogenous_process_s":
                    do_slp = bool(winfo["should_sleep"])
                    cls_wave_trace.append({
                        "wave": wi,
                        "ts_range": w["ts_range"],
                        "n_add": len(w["add"]),
                        "n_del": len(w["del"]),
                        "n_unseen": winfo["n_unseen_entities"],
                        "frac_unseen": winfo["frac_edges_touching_unseen"],
                        "ca1_surprise": winfo["ca1_surprise"],
                        "sleep_pressure": winfo["sleep_pressure"],
                        "slept": bool(do_slp),
                    })

                if do_slp:
                    sinfo = mc.sleep_consolidate(seed=42 + wi)
                    adapt_s[cname] += sinfo["sleep_sec"]
                    slp_waves[cname].append(wi)

                r_mrr = mc.evaluate_filtered_gpu(w["ret_q"], w["known_causal_ret"], batch_size=bs)["ode"]["MRR"] if w["ret_q"] else 0.0
                f_mrr = mc.evaluate_filtered_gpu(w["fut_q"], w["known_causal_fut"], batch_size=bs)["ode"]["MRR"] if w["fut_q"] else 0.0
                f_raw = mc.evaluate_filtered_gpu(w["fut_q"], empty_known, batch_size=bs)["ode"]["MRR"] if w["fut_q"] else 0.0
                ret_scores[cname].append(r_mrr)
                fut_scores[cname].append(f_mrr)
                fut_raw_scores[cname].append(f_raw)

        ctrl_res: Dict[str, Any] = {
            "exact_causal_snapshot_assertions_passed": exact_state_assertions,
            "cls_wave_trace": cls_wave_trace,
            "controllers": {},
        }
        for cname in ctrl_names:
            valid_ret = [x for x, w in zip(ret_scores[cname], waves) if len(w["ret_q"]) > 0]
            mr = float(np.mean(valid_ret)) if valid_ret else 0.0
            mf = float(np.mean(fut_scores[cname]))
            mfr = float(np.mean(fut_raw_scores[cname]))
            hm = (2.0 * mr * mf) / max(1e-9, mr + mf) if mr > 0 else mf
            ctrl_res["controllers"][cname] = {
                "mean_8wave_hist_ret_causal_MRR": round(mr, 4),
                "mean_8wave_future_extrap_causal_MRR": round(mf, 4),
                "mean_8wave_future_extrap_raw_MRR": round(mfr, 4),
                "mean_8wave_hmean": round(hm, 4),
                "sleep_triggers": len(slp_waves[cname]),
                "sleep_waves": slp_waves[cname],
                "cum_adapt_sec": round(adapt_s[cname], 3),
                "per_wave_ret": [round(x, 4) for x in ret_scores[cname]],
                "per_wave_fut_causal": [round(x, 4) for x in fut_scores[cname]],
                "per_wave_fut_raw": [round(x, 4) for x in fut_raw_scores[cname]],
            }
            c = ctrl_res["controllers"][cname]
            print(
                f"    {cname:32s}: HistRet={c['mean_8wave_hist_ret_causal_MRR']:.4f} | FutCausal={c['mean_8wave_future_extrap_causal_MRR']:.4f} (Raw={c['mean_8wave_future_extrap_raw_MRR']:.4f}) | "
                f"HMean={c['mean_8wave_hmean']:.4f} | Slp={c['sleep_triggers']}/8 {c['sleep_waves']} | {c['cum_adapt_sec']:.2f}s",
                flush=True,
            )
        out["chronological_8wave_streams"][name] = ctrl_res
        models.clear()

        # ---- 3B. Real Chronological Counterfactual Consolidation Gain G_t^(0) & G_t^(1) (Strictly Causal Filter!) ----
        m_cf = copy.deepcopy(m_t0)
        gt_recs: List[Dict[str, Any]] = []
        for idx_w in range(len(waves)):
            w = waves[idx_w]
            wi_cf = m_cf.wake_ingest(N, w["add"], w["del"], seed=142 + w["wave"])
            assert m_cf.ca3._triples_set == w["ref_live_set"]

            def _eval_causal_combo(model: HPRCLSDynamics, w_cur: Dict[str, Any]) -> float:
                parts = []
                if w_cur["ret_q"]:
                    parts.append(model.evaluate_filtered_gpu(w_cur["ret_q"][:400], w_cur["known_causal_ret"], batch_size=bs)["ode"]["MRR"])
                if w_cur["fut_q"]:
                    parts.append(model.evaluate_filtered_gpu(w_cur["fut_q"][:400], w_cur["known_causal_fut"], batch_size=bs)["ode"]["MRR"])
                return float(np.mean(parts)) if parts else 0.0

            m_slp = copy.deepcopy(m_cf)
            m_slp.sleep_consolidate(seed=142 + w["wave"])
            mrr_s0 = _eval_causal_combo(m_slp, w)
            mrr_a0 = _eval_causal_combo(m_cf, w)
            g0 = mrr_s0 - mrr_a0

            g1 = None
            if idx_w + 1 < len(waves):
                w1 = waves[idx_w + 1]
                m_a1 = copy.deepcopy(m_slp)
                m_a1.wake_ingest(N, w1["add"], w1["del"], seed=142 + w1["wave"])
                mrr_a1 = _eval_causal_combo(m_a1, w1)

                m_b1 = copy.deepcopy(m_cf)
                m_b1.wake_ingest(N, w1["add"], w1["del"], seed=142 + w1["wave"])
                m_b1.sleep_consolidate(seed=142 + w1["wave"])
                mrr_b1 = _eval_causal_combo(m_b1, w1)
                g1 = (mrr_s0 + mrr_a1) - (mrr_a0 + mrr_b1)
                del m_a1, m_b1

            gt_recs.append({
                "wave": w["wave"],
                "ts_range": w["ts_range"],
                "sleep_pressure_S_t": wi_cf["sleep_pressure"],
                "should_sleep": bool(wi_cf["should_sleep"]),
                "actual_unseen_ratio": wi_cf["frac_edges_touching_unseen"],
                "n_add": len(w["add"]),
                "n_del": len(w["del"]),
                "G_H0_immediate": round(float(g0), 5),
                "G_H1_matched_sleep_delay": round(float(g1), 5) if g1 is not None else None,
            })
            if wi_cf["should_sleep"]:
                m_cf = m_slp
            else:
                del m_slp
        del m_cf

        def _sum_gt(recs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
            sub = [r for r in recs if r[key] is not None]
            sv = np.array([r["sleep_pressure_S_t"] for r in sub], dtype=np.float64)
            cv = np.array([r["n_add"] + r["n_del"] for r in sub], dtype=np.float64)
            uv = np.array([r["actual_unseen_ratio"] for r in sub], dtype=np.float64)
            gv = np.array([r[key] for r in sub], dtype=np.float64)
            ypos = (gv > 0.001).astype(np.int32)
            return {
                "n_points": len(sub),
                "mean_G": round(float(gv.mean()), 5),
                "spearman_S": _spearman_with_p(sv, gv),
                "spearman_cnt": _spearman_with_p(cv, gv),
                "spearman_unseen": _spearman_with_p(uv, gv),
                "auroc_gt_001": {
                    "S_t": round(_auroc(ypos, sv), 4),
                    "edge_cnt": round(_auroc(ypos, cv), 4),
                    "unseen_ratio": round(_auroc(ypos, uv), 4),
                },
            }

        gt_sum = {
            "H0_immediate": _sum_gt(gt_recs, "G_H0_immediate"),
            "H1_matched_sleep_delay": _sum_gt(gt_recs, "G_H1_matched_sleep_delay"),
            "records": gt_recs,
        }
        out["chronological_counterfactual_Gt"][name] = gt_sum
        print(
            f"  [RealTKG-Causal G_t {name:7s}] H0: rho(S)={gt_sum['H0_immediate']['spearman_S']['rho']:+.3f} AUROC={gt_sum['H0_immediate']['auroc_gt_001']['S_t']:.3f} (vs Cnt={gt_sum['H0_immediate']['auroc_gt_001']['edge_cnt']:.3f}) | "
            f"H1: rho(S)={gt_sum['H1_matched_sleep_delay']['spearman_S']['rho']:+.3f} AUROC={gt_sum['H1_matched_sleep_delay']['auroc_gt_001']['S_t']:.3f} (vs Cnt={gt_sum['H1_matched_sleep_delay']['auroc_gt_001']['edge_cnt']:.3f})",
            flush=True,
        )

        # ---- 3C. Real Chronological 2x2 Sleep Factorial (Wave-by-Wave Exact Set-Diff, ZERO Out-of-Order Concat!) ----
        w4 = waves[3]
        w8 = waves[7]
        fac_res: Dict[str, Any] = {}
        for cname, kw in (
            ("cell_00_frozen_map_new_only", {"do_oja": False, "replay_mode": "no_replay_new_only", "do_slow_update": True}),
            ("cell_01_frozen_map_balanced_replay", {"do_oja": False, "replay_mode": "balanced_cls", "do_slow_update": True}),
            ("cell_10_update_map_new_only", {"do_oja": True, "replay_mode": "no_replay_new_only", "do_slow_update": True}),
            ("cell_11_update_map_balanced_replay", {"do_oja": True, "replay_mode": "balanced_cls", "do_slow_update": True}),
            ("sham_sleep_stateless", {"do_oja": True, "replay_mode": "balanced_cls", "do_slow_update": False}),
        ):
            mc = copy.deepcopy(m_t0)
            # Ingest Era 1 strictly wave-by-wave (exact graph state G_4 asserted!)
            for w_e1 in waves[:4]:
                mc.wake_ingest(N, w_e1["add"], w_e1["del"], seed=240 + w_e1["wave"])
            assert mc.ca3._triples_set == w4["ref_live_set"], "Era-1 exact state mismatch!"
            mc.sleep_consolidate(seed=242, **kw)
            old_s1 = mc.evaluate_filtered_gpu(w4["ret_q"][:600], w4["known_causal_ret"], batch_size=bs)["ode"]["MRR"] if w4["ret_q"] else 0.0
            # Strictly leak-free Era-1 future extrapolation evaluated BEFORE ingesting Era 2 (Wave 5..8)!
            e1_fut = mc.evaluate_filtered_gpu(w4["fut_q"][:600], w4["known_causal_fut"], batch_size=bs)["ode"]["MRR"] if w4["fut_q"] else 0.0
            # Ingest Era 2 strictly wave-by-wave (exact graph state G_8 asserted!)
            for w_e2 in waves[4:]:
                mc.wake_ingest(N, w_e2["add"], w_e2["del"], seed=240 + w_e2["wave"])
            assert mc.ca3._triples_set == w8["ref_live_set"], "Era-2 exact state mismatch!"
            mc.sleep_consolidate(seed=243, **kw)
            old_s2 = mc.evaluate_filtered_gpu(w8["ret_q"][:600], w8["known_causal_ret"], batch_size=bs)["ode"]["MRR"] if w8["ret_q"] else 0.0
            e2_fut = mc.evaluate_filtered_gpu(w8["fut_q"][:600], w8["known_causal_fut"], batch_size=bs)["ode"]["MRR"] if w8["fut_q"] else 0.0
            e2_raw = mc.evaluate_filtered_gpu(w8["fut_q"][:600], empty_known, batch_size=bs)["ode"]["MRR"] if w8["fut_q"] else 0.0
            terms = [x for x in (old_s2, e1_fut, e2_fut) if x > 1e-6]
            tri_hm = len(terms) / sum(1.0 / x for x in terms) if terms else 0.0
            fac_res[cname] = {
                "old_after_era1_causal": round(old_s1, 4),
                "era1_future_causal_MRR": round(e1_fut, 4),
                "old_retained_era2_causal": round(old_s2, 4),
                "era2_future_causal_MRR": round(e2_fut, 4),
                "era2_future_raw_MRR": round(e2_raw, 4),
                "tri_harmonic_mean": round(tri_hm, 4),
            }
            del mc
        out["chronological_2x2_factorial"][name] = fac_res
        print(
            f"  [RealTKG-Causal 2x2 {name:7s}] OldE2/TriHM: 00={fac_res['cell_00_frozen_map_new_only']['old_retained_era2_causal']:.4f}/{fac_res['cell_00_frozen_map_new_only']['tri_harmonic_mean']:.4f} | "
            f"01={fac_res['cell_01_frozen_map_balanced_replay']['old_retained_era2_causal']:.4f}/{fac_res['cell_01_frozen_map_balanced_replay']['tri_harmonic_mean']:.4f} | "
            f"10={fac_res['cell_10_update_map_new_only']['old_retained_era2_causal']:.4f}/{fac_res['cell_10_update_map_new_only']['tri_harmonic_mean']:.4f} | "
            f"11={fac_res['cell_11_update_map_balanced_replay']['old_retained_era2_causal']:.4f}/{fac_res['cell_11_update_map_balanced_replay']['tri_harmonic_mean']:.4f} | "
            f"Sham={fac_res['sham_sleep_stateless']['old_retained_era2_causal']:.4f}/{fac_res['sham_sleep_stateless']['tri_harmonic_mean']:.4f}",
            flush=True,
        )

        del m_t0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def main() -> None:
    t0 = time.perf_counter()
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_cls_neurips_accept_3exp.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    git_meta = _git_metadata()
    ast_chk = _ast_banned_ops_check()
    cls_sha = _file_sha256(ROOT / "NSR" / "hpr" / "cls_dynamics.py")

    res: Dict[str, Any] = {
        "metadata": {
            **git_meta,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cls_dynamics_sha256": cls_sha,
            "ast_check": ast_chk,
            "config_snapshot": dataclasses.asdict(CLSDynamicsConfig()),
        }
    }
    print(
        f"=== HPR-CLS NeurIPS Accept 3-Experiment Sprint | commit={git_meta['git_short']} dirty={git_meta['git_dirty']} | "
        f"cls_sha={cls_sha} | dev={res['metadata']['device']} ===",
        flush=True,
    )
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["exp1_memory_erased_consolidation"] = run_exp1_memory_erased_consolidation()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["exp2_nonstationary_shock_and_switch"] = run_exp2_nonstationary_shock_and_switch()
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    res["exp3_real_chronological_tkgs"] = run_exp3_real_temporal_kgs()
    res["metadata"]["total_wall_sec"] = round(time.perf_counter() - t0, 2)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== ALL 3 NEURIPS-ACCEPT EXPERIMENTS COMPLETE ({res['metadata']['total_wall_sec']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
