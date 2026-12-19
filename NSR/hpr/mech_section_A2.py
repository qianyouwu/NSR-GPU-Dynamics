"""Section A2: Long-Horizon Interference (0/1/3/5 Waves), Nested Retention (0/10/100%),
Existing-Relation Conflict (T_s != 0), 2x2x2 Mechanism Attribution, and Same-Objective
Static Solver + Momentum-Free GD Reference Controls.

Strictly preserves frozen `NSR/hpr/cls_dynamics.py` (`sha256 = b6b52454bf3d3c1a`).
"""

from __future__ import annotations

import copy
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from NSR.hpr.bench_cls_dynamics import build_filter_known, load_kg_dataset
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics
from NSR.hpr.cls_reference_solver import (
    apply_pure_fast_merge,
    classify_verdict,
    disable_fast_readout_post_sleep,
    holm_bonferroni,
    paired_t_ci95,
    sleep_consolidate_configurable,
    zero_all_fast_traces,
)

Triple = Tuple[int, int, int]

PREREG_A2: Dict[str, Any] = {
    "datasets": ["WN18RR", "FB15K-237"],
    "seeds": [42, 43, 44],
    "retention_fracs": [0.0, 0.10, 1.0],
    "interference_horizons": [0, 1, 3, 5],
    "alpha_grid": [0.0, 0.05, 0.15, 0.30, 0.50, 1.0],
    "practical_margin": 0.005,
    "primary_comparison": "full_dynamics_minus_val_best_cheap_linear_merge",
    "secondary_comparison": "full_dynamics_minus_exact_static_solver",
    "primary_metric": "mean_over_horizons_0_1_3_5_of_HM(old_MRR, new_MRR)",
}


def _hmean(a: float, b: float) -> float:
    return (2.0 * a * b) / max(1e-12, a + b) if (a > 0.0 and b > 0.0) else 0.0


def _active_ents(edges: Sequence[Triple]) -> Set[int]:
    s: Set[int] = set()
    for h, _, t in edges:
        if h != t:
            s.add(int(h))
            s.add(int(t))
    return s


@torch.no_grad()
def _eval_both_channels(
    m: HPRCLSDynamics,
    queries: Sequence[Triple],
    all_true: Mapping[Tuple[int, int], Set[int]],
    *,
    batch_size: int = 128,
) -> Dict[str, float]:
    """Evaluate BOTH Full 7-channel MRR and Continuous-Only (ch 3,4,5) MRR + relation macro-average."""
    if not queries:
        return {"full_mrr": 0.0, "cont_mrr": 0.0, "rel_macro_mrr": 0.0, "n": 0}
    dev = m.device
    N = m.N
    q_arr = np.ascontiguousarray(queries, dtype=np.int32)
    Q = len(q_arr)
    rr_full = np.zeros(Q, dtype=np.float64)
    rr_cont = np.zeros(Q, dtype=np.float64)

    def _rr(sc: torch.Tensor, s0: int, s1: int) -> np.ndarray:
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        tgt = torch.from_numpy(q_arr[s0:s1, 2]).to(dev, dtype=torch.int64)
        qhd = torch.from_numpy(q_arr[s0:s1, 0]).to(dev, dtype=torch.int64)
        sc = sc.clone()
        sc[bi, qhd] = -1e9
        ts = sc[bi, tgt].clone()
        for j in range(B):
            kn = all_true.get((int(q_arr[s0 + j, 0]), int(q_arr[s0 + j, 1])))
            if kn:
                t_j = int(q_arr[s0 + j, 2])
                mids = [int(x) for x in kn if int(x) != t_j and int(x) < N]
                if mids:
                    sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
        sc[bi, tgt] = ts
        gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
        eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
        return (1.0 / (1.0 + gt + 0.5 * eq)).cpu().numpy()

    for s0 in range(0, Q, batch_size):
        s1 = min(Q, s0 + batch_size)
        hb = torch.from_numpy(q_arr[s0:s1, 0]).to(dev)
        rb = torch.from_numpy(q_arr[s0:s1, 1]).to(dev)
        vf, _, _ = m.relax_cortical_attractor_gpu(hb, rb, noise_std=0.0)
        rr_full[s0:s1] = _rr(vf, s0, s1)
        ch = m.compute_dendritic_drives_gpu(hb, rb)
        W = m.W_pc[rb.to(torch.int64)]
        sc_c = torch.zeros_like(ch[0])
        for ic in (3, 4, 5):
            sc_c.addcmul_(ch[ic], W[:, ic : ic + 1])
        rr_cont[s0:s1] = _rr(sc_c, s0, s1)

    rels = q_arr[:, 1]
    macro = float(np.mean([rr_full[rels == r].mean() for r in np.unique(rels)]))
    return {
        "full_mrr": float(rr_full.mean()),
        "cont_mrr": float(rr_cont.mean()),
        "rel_macro_mrr": macro,
        "n": Q,
    }


def _nested_retain_edges_by_rel(
    wake_edges: Sequence[Triple],
    frac: float,
    seed: int,
) -> Tuple[List[Triple], List[Triple]]:
    """Nested per-relation edge retention: S_0 ⊂ S_10 ⊂ S_100 using fixed per-relation shuffle!"""
    by_r: Dict[int, List[Triple]] = defaultdict(list)
    for e in wake_edges:
        by_r[int(e[1])].append(e)
    keep: List[Triple] = []
    drop: List[Triple] = []
    for r in sorted(by_r.keys()):
        es = sorted(by_r[r])
        rng = np.random.default_rng(seed * 1009 + r * 37)
        perm = rng.permutation(len(es))
        ordered = [es[int(i)] for i in perm]
        if frac <= 0.0:
            k = 0
        elif frac >= 0.999:
            k = len(ordered)
        else:
            k = max(1, int(round(len(ordered) * float(frac))))
        keep.extend(ordered[:k])
        drop.extend(ordered[k:])
    return keep, drop


def _apply_retention_erasure_strict(
    m: HPRCLSDynamics,
    keep_wake: Sequence[Triple],
    drop_wake: Sequence[Triple],
    base_edges_set: Set[Triple],
) -> Dict[str, int]:
    """Erase dropped Wake edges from CA3 + `_recent_wake_edges` (NEVER restored later!)."""
    for h_e, r_e, t_e in drop_wake:
        m.ca3.stream_delete(int(h_e), int(r_e), int(t_e))
    m.ca3.sync_gpu()
    keep_set = set(keep_wake)
    m._recent_wake_edges = [e for e in keep_wake if e in m.ca3._triples_set]
    m._recent_wake_surprises = [1.0] * len(m._recent_wake_edges)
    expected = base_edges_set | keep_set
    assert m.ca3._triples_set == expected, (
        f"Nested retention graph mismatch: got={len(m.ca3._triples_set)} expected={len(expected)}"
    )
    return {
        "n_ca3_live": len(m.ca3._triples_set),
        "n_wake_kept_for_replay": len(m._recent_wake_edges),
        "n_wake_dropped": len(drop_wake),
    }


def _consolidate_step_for_arm(
    m: HPRCLSDynamics,
    arm: str,
    *,
    seed: int,
    best_alpha: float,
    wmask_cur: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Run one consolidation step for the named arm and strictly disable fast readout afterwards."""
    if arm == "no_transfer_zeroed":
        zero_all_fast_traces(m)
        info = m.sleep_consolidate(seed=seed)
    elif arm == "cheap_direct_copy":
        info = apply_pure_fast_merge(m, alpha=1.0, written_rel_ext_mask=wmask_cur, mode="direct_copy")
    elif arm == "cheap_linear_merge_val":
        info = apply_pure_fast_merge(m, alpha=best_alpha, written_rel_ext_mask=wmask_cur, mode="linear_merge")
    elif arm == "capture_only":
        info = apply_pure_fast_merge(m, alpha=float(m.cls_cfg.fast_consolidation_transfer), written_rel_ext_mask=wmask_cur, mode="linear_merge")
    elif arm == "replay_only":
        info = sleep_consolidate_configurable(m, seed=seed, do_oja=True, do_capture=False, do_fast_salience=False, solver_mode="engine_ode")
    elif arm == "exact_static_solver":
        info = sleep_consolidate_configurable(m, seed=seed, do_oja=True, do_capture=True, do_fast_salience=True, solver_mode="exact_static_solve")
    elif arm == "gd_no_momentum":
        info = sleep_consolidate_configurable(m, seed=seed, do_oja=True, do_capture=True, do_fast_salience=True, solver_mode="gd_no_momentum")
    elif arm == "full_dynamics":
        info = m.sleep_consolidate(seed=seed)
    else:
        raise ValueError(f"Unknown A2 arm: {arm}")
    disable_fast_readout_post_sleep(m)
    assert float(m.T_fast.norm().item()) == 0.0
    return info


def _run_a2_horizon_trajectory(
    m_after_wake_retained: HPRCLSDynamics,
    arm: str,
    interference_waves: Sequence[Sequence[Triple]],
    test_old: Sequence[Triple],
    test_new: Sequence[Triple],
    known_test: Mapping[Tuple[int, int], Set[int]],
    *,
    N: int,
    seed: int,
    best_alpha: float,
    wmask_target: torch.Tensor,
    horizons: Sequence[int],
    batch_size: int,
) -> Dict[str, Any]:
    """Run initial consolidation (h=0) + 5 sequential interference waves (evaluating at h in {0,1,3,5})."""
    m = copy.deepcopy(m_after_wake_retained)
    t_total = 0.0
    by_h: Dict[str, Any] = {}

    # Horizon 0: immediate consolidation after Wake-1 (with nested retention already applied!)
    c0 = _consolidate_step_for_arm(m, arm, seed=seed, best_alpha=best_alpha, wmask_cur=wmask_target)
    t_total += float(c0.get("sleep_sec", c0.get("merge_sec", 0.0)))
    ev_o0 = _eval_both_channels(m, test_old, known_test, batch_size=batch_size)
    ev_n0 = _eval_both_channels(m, test_new, known_test, batch_size=batch_size)
    by_h["h0"] = {
        "old_full_mrr": round(ev_o0["full_mrr"], 5),
        "new_full_mrr": round(ev_n0["full_mrr"], 5),
        "new_cont_mrr": round(ev_n0["cont_mrr"], 5),
        "new_rel_macro_mrr": round(ev_n0["rel_macro_mrr"], 5),
        "hm_old_new": round(_hmean(ev_o0["full_mrr"], ev_n0["full_mrr"]), 5),
        "cont_hm_old_new": round(_hmean(ev_o0["cont_mrr"], ev_n0["cont_mrr"]), 5),
    }

    # Interference waves 1..5 (NEVER restoring dropped target edges!)
    for w_i, w_edges in enumerate(interference_waves, start=1):
        winfo = m.wake_ingest(N, w_edges, [], seed=seed + 50 * w_i)
        t_total += float(winfo.get("wake_sec", 0.0))
        # For cheap merge arms during interference waves, merge ONLY relations written in that wave!
        w_rels_ext = set()
        for _, rr, _ in w_edges:
            w_rels_ext.add(int(rr))
            w_rels_ext.add(int(rr) + m.M)
        wmask_w = torch.zeros(m.K, dtype=torch.bool, device=m.device)
        if w_rels_ext:
            wmask_w[torch.tensor(sorted(w_rels_ext), dtype=torch.int64, device=m.device)] = True
        cw = _consolidate_step_for_arm(m, arm, seed=seed + 50 * w_i, best_alpha=best_alpha, wmask_cur=wmask_w)
        t_total += float(cw.get("sleep_sec", cw.get("merge_sec", 0.0)))

        if w_i in horizons:
            ev_o = _eval_both_channels(m, test_old, known_test, batch_size=batch_size)
            ev_n = _eval_both_channels(m, test_new, known_test, batch_size=batch_size)
            by_h[f"h{w_i}"] = {
                "old_full_mrr": round(ev_o["full_mrr"], 5),
                "new_full_mrr": round(ev_n["full_mrr"], 5),
                "new_cont_mrr": round(ev_n["cont_mrr"], 5),
                "new_rel_macro_mrr": round(ev_n["rel_macro_mrr"], 5),
                "hm_old_new": round(_hmean(ev_o["full_mrr"], ev_n["full_mrr"]), 5),
                "cont_hm_old_new": round(_hmean(ev_o["cont_mrr"], ev_n["cont_mrr"]), 5),
            }

    hm_vals = [by_h[f"h{h}"]["hm_old_new"] for h in horizons]
    cont_hm_vals = [by_h[f"h{h}"]["cont_hm_old_new"] for h in horizons]
    old_loss = by_h["h0"]["old_full_mrr"] - by_h[f"h{horizons[-1]}"]["old_full_mrr"]
    mem_bytes = sum(
        int(t.numel() * t.element_size())
        for t in (m.T_slow, m.T_fast, m.mu_tail_slow, m.mu_tail_fast, m.Phi_grid, m.Phi_sr)
        if t is not None
    )
    del m
    return {
        "mean_horizon_hm": round(float(np.mean(hm_vals)), 5),
        "mean_horizon_cont_hm": round(float(np.mean(cont_hm_vals)), 5),
        "h0_hm": by_h["h0"]["hm_old_new"],
        "h5_hm": by_h[f"h{horizons[-1]}"]["hm_old_new"],
        "h5_new_mrr": by_h[f"h{horizons[-1]}"]["new_full_mrr"],
        "h5_old_mrr": by_h[f"h{horizons[-1]}"]["old_full_mrr"],
        "old_loss_h0_to_h5": round(old_loss, 5),
        "cum_adapt_sec": round(t_total, 4),
        "state_mem_bytes": mem_bytes,
        "by_horizon": by_h,
    }


def _select_best_alpha_val(
    m_retained: HPRCLSDynamics,
    val_old: Sequence[Triple],
    val_new: Sequence[Triple],
    known_val: Mapping[Tuple[int, int], Set[int]],
    wmask_target: torch.Tensor,
    alpha_grid: Sequence[float],
    batch_size: int,
) -> float:
    best_a, best_hm = 0.15, -1.0
    for a in alpha_grid:
        ma = copy.deepcopy(m_retained)
        apply_pure_fast_merge(ma, alpha=float(a), written_rel_ext_mask=wmask_target, mode="linear_merge")
        ev_o = _eval_both_channels(ma, val_old, known_val, batch_size=batch_size)
        ev_n = _eval_both_channels(ma, val_new, known_val, batch_size=batch_size)
        hm = _hmean(ev_o["full_mrr"], ev_n["full_mrr"]) if len(val_new) > 0 else ev_o["full_mrr"]
        if hm > best_hm:
            best_hm = hm
            best_a = float(a)
        del ma
    return best_a


def _run_a2_2x2x2_attribution(
    m_retained: HPRCLSDynamics,
    interference_waves: Sequence[Sequence[Triple]],
    test_old: Sequence[Triple],
    test_new: Sequence[Triple],
    known_test: Mapping[Tuple[int, int], Set[int]],
    *,
    N: int,
    seed: int,
    batch_size: int,
) -> Dict[str, Any]:
    """Full 2x2x2 mechanism attribution (do_oja x do_capture x do_fast_salience) on replayable retention."""
    cells: Dict[str, Any] = {}
    for do_oja in (False, True):
        for do_cap in (False, True):
            for do_sal in (False, True):
                cname = f"oja{int(do_oja)}_cap{int(do_cap)}_sal{int(do_sal)}"
                mc = copy.deepcopy(m_retained)
                inf0 = sleep_consolidate_configurable(
                    mc, seed=seed, do_oja=do_oja, do_capture=do_cap, do_fast_salience=do_sal, solver_mode="engine_ode"
                )
                disable_fast_readout_post_sleep(mc)
                ev_o0 = _eval_both_channels(mc, test_old, known_test, batch_size=batch_size)
                ev_n0 = _eval_both_channels(mc, test_new, known_test, batch_size=batch_size)
                # Run 3 interference waves under identical 2x2x2 setting
                for w_i, w_edges in enumerate(interference_waves[:3], start=1):
                    mc.wake_ingest(N, w_edges, [], seed=seed + 70 * w_i)
                    sleep_consolidate_configurable(
                        mc, seed=seed + 70 * w_i, do_oja=do_oja, do_capture=do_cap, do_fast_salience=do_sal, solver_mode="engine_ode"
                    )
                    disable_fast_readout_post_sleep(mc)
                ev_o3 = _eval_both_channels(mc, test_old, known_test, batch_size=batch_size)
                ev_n3 = _eval_both_channels(mc, test_new, known_test, batch_size=batch_size)
                cells[cname] = {
                    "h0_hm": round(_hmean(ev_o0["full_mrr"], ev_n0["full_mrr"]), 5),
                    "h3_hm": round(_hmean(ev_o3["full_mrr"], ev_n3["full_mrr"]), 5),
                    "h3_old_mrr": round(ev_o3["full_mrr"], 5),
                    "h3_new_mrr": round(ev_n3["full_mrr"], 5),
                    "n_supervised_edges_h0": int(inf0.get("n_total_supervised_edges", 0)),
                    "fast_trace_used_h0": bool(inf0.get("fast_trace_used", False)),
                }
                del mc
    # Compute orthogonal main effects on h3_hm!
    def _mean_cell(filt) -> float:
        return float(np.mean([v["h3_hm"] for k, v in cells.items() if filt(k)]))

    return {
        "cells": cells,
        "main_effects_h3_hm": {
            "oja_main": round(_mean_cell(lambda k: k.startswith("oja1")) - _mean_cell(lambda k: k.startswith("oja0")), 5),
            "capture_main": round(_mean_cell(lambda k: "_cap1_" in k) - _mean_cell(lambda k: "_cap0_" in k), 5),
            "salience_main": round(_mean_cell(lambda k: k.endswith("sal1")) - _mean_cell(lambda k: k.endswith("sal0")), 5),
        },
    }


def _build_existing_rel_conflict_split(
    train: Sequence[Triple],
    valid: Sequence[Triple],
    test: Sequence[Triple],
    M: int,
    seed: int,
) -> Dict[str, Any]:
    """Construct Regime II (Existing Relations Learning New Facts, T_slow[r] != 0!).

    Selects active relations strictly from train+valid counts, splits each target relation's
    training edges into:
      - OldPart (60%): entities in lower/first partition -> fitted in m_t0 (T_slow[r] != 0!)
      - NewPart (40%): distinct entity-neighborhood slice of the SAME relations -> arrives in Wake-1!
    Partitions remaining non-target edges into 75% BaseCore + 25% (5 interference waves).
    """
    cnt_tr: Dict[int, int] = defaultdict(int)
    cnt_va: Dict[int, int] = defaultdict(int)
    for _, r, _ in train:
        cnt_tr[r] += 1
    for _, r, _ in valid:
        cnt_va[r] += 1
    elig = sorted(r for r in range(M) if cnt_tr[r] >= 80 and cnt_va[r] >= 5)
    rng = np.random.default_rng(seed + 4100)
    k_tgt = max(2, min(len(elig), max(3, int(round(0.20 * len(elig))))))
    tgt_rels = set(int(x) for x in rng.choice(elig, size=k_tgt, replace=False))

    # Partition entity IDs hash-deterministically into Old-cluster (60%) vs New-cluster (40%) for target relations
    base_old_tgt: List[Triple] = []
    wake_new_tgt: List[Triple] = []
    other_train: List[Triple] = []
    new_cluster_ents: Set[int] = set()
    for h, r, t in train:
        if r in tgt_rels:
            # Deterministic hash split by head entity so OldPart & NewPart cover distinct entity neighborhoods
            bucket = ((int(h) * 2654435761 + seed * 97) & 0xFFFFFFFF) % 10
            if bucket < 6:
                base_old_tgt.append((h, r, t))
            else:
                wake_new_tgt.append((h, r, t))
                new_cluster_ents.add(int(h))
        else:
            other_train.append((h, r, t))

    rng.shuffle(other_train)
    n_core_other = int(round(0.75 * len(other_train)))
    base_core = other_train[:n_core_other] + base_old_tgt
    int_pool = other_train[n_core_other:]
    seen_base = _active_ents(base_core)
    wake_new_tgt = [e for e in wake_new_tgt if e[0] in seen_base and e[2] in seen_base]
    int_waves = [list(int_pool[i::5]) for i in range(5)]

    def _split_queries(qlist: Sequence[Triple]) -> Tuple[List[Triple], List[Triple]]:
        q_old, q_new = [], []
        for h, r, t in qlist:
            if h not in seen_base or t not in seen_base:
                continue
            if r in tgt_rels:
                if int(h) in new_cluster_ents:
                    q_new.append((h, r, t))
                else:
                    q_old.append((h, r, t))
            else:
                q_old.append((h, r, t))
        return q_old, q_new

    va_old, va_new = _split_queries(valid)
    te_old, te_new = _split_queries(test)
    if len(va_old) > 800:
        va_old = [va_old[int(i)] for i in sorted(rng.choice(len(va_old), 800, replace=False))]
    if len(te_old) > 1200:
        te_old = [te_old[int(i)] for i in sorted(rng.choice(len(te_old), 1200, replace=False))]
    if len(te_new) > 1200:
        te_new = [te_new[int(i)] for i in sorted(rng.choice(len(te_new), 1200, replace=False))]
    return {
        "target_rels": sorted(tgt_rels),
        "base_core": base_core,
        "wake_new": wake_new_tgt,
        "int_waves": int_waves,
        "val_old": va_old,
        "val_new": va_new,
        "test_old": te_old,
        "test_new": te_new,
    }


def _build_novel_rel_interference_split(
    train: Sequence[Triple],
    valid: Sequence[Triple],
    test: Sequence[Triple],
    M: int,
    seed: int,
) -> Dict[str, Any]:
    """Construct Regime I (Novel Relations, T_slow[r] == 0 initially) + 5 interference waves."""
    cnt_tr: Dict[int, int] = defaultdict(int)
    cnt_va: Dict[int, int] = defaultdict(int)
    for _, r, _ in train:
        cnt_tr[r] += 1
    for _, r, _ in valid:
        cnt_va[r] += 1
    min_tr = 50 if M <= 30 else 20
    elig = sorted(r for r in range(M) if cnt_tr[r] >= min_tr and cnt_va[r] >= 3)
    rng = np.random.default_rng(seed + 3100)
    k_tgt = max(2, int(round(0.20 * len(elig))))
    tgt_rels = set(int(x) for x in rng.choice(elig, size=k_tgt, replace=False))

    base_all = [e for e in train if e[1] not in tgt_rels]
    wake_all = [e for e in train if e[1] in tgt_rels]
    rng.shuffle(base_all)
    n_core = int(round(0.75 * len(base_all)))
    base_core = base_all[:n_core]
    int_pool = base_all[n_core:]
    seen_base = _active_ents(base_core)
    wake_new = [e for e in wake_all if e[0] in seen_base and e[2] in seen_base]
    int_waves = [list(int_pool[i::5]) for i in range(5)]

    va_old = [e for e in valid if e[1] not in tgt_rels and e[0] in seen_base and e[2] in seen_base]
    va_new = [e for e in valid if e[1] in tgt_rels and e[0] in seen_base and e[2] in seen_base]
    te_old = [e for e in test if e[1] not in tgt_rels and e[0] in seen_base and e[2] in seen_base]
    te_new = [e for e in test if e[1] in tgt_rels and e[0] in seen_base and e[2] in seen_base]
    if len(va_old) > 800:
        va_old = [va_old[int(i)] for i in sorted(rng.choice(len(va_old), 800, replace=False))]
    if len(te_old) > 1200:
        te_old = [te_old[int(i)] for i in sorted(rng.choice(len(te_old), 1200, replace=False))]
    if len(te_new) > 1200:
        te_new = [te_new[int(i)] for i in sorted(rng.choice(len(te_new), 1200, replace=False))]
    return {
        "target_rels": sorted(tgt_rels),
        "base_core": base_core,
        "wake_new": wake_new,
        "int_waves": int_waves,
        "val_old": va_old,
        "val_new": va_new,
        "test_old": te_old,
        "test_new": te_new,
    }


def run_section_A2(base_meta_fn) -> Dict[str, Any]:
    print("\n================ SECTION A2: NESTED RETENTION (0/10/100%), EXISTING-REL CONFLICT, 2x2x2, STATIC SOLVER & 5-WAVE INTERFERENCE ================", flush=True)
    t0 = time.perf_counter()
    arms = (
        "no_transfer_zeroed",
        "cheap_direct_copy",
        "cheap_linear_merge_val",
        "capture_only",
        "replay_only",
        "exact_static_solver",
        "gd_no_momentum",
        "full_dynamics",
    )
    out: Dict[str, Any] = {"metadata": base_meta_fn("A2"), "prereg": PREREG_A2, "datasets": {}}

    for name in PREREG_A2["datasets"]:
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_val = build_filter_known(train, valid, [])
        known_test = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        ds_out: Dict[str, Any] = {"N": N, "M": M, "regimes": {}}
        for reg_name, builder in (
            ("novel_relations_Ts_eq_0", _build_novel_rel_interference_split),
            ("existing_relations_conflict_Ts_neq_0", _build_existing_rel_conflict_split),
        ):
            reg_out: Dict[str, Any] = {"by_retention": {}, "attribution_2x2x2": {}}
            per_ret_records: Dict[str, List[Dict[str, Any]]] = {
                f"retain_{int(round(rf * 100))}pct": [] for rf in PREREG_A2["retention_fracs"]
            }
            # Fit m_t0 and m_wake ONCE per seed so 0% ⊂ 10% ⊂ 100% branch from the EXACT SAME checkpoint!
            for sd in PREREG_A2["seeds"]:
                sp = builder(train, valid, test, M, sd)
                base_set = set(sp["base_core"])
                m_t0 = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(sp["base_core"], seed=sd, consolidate_pc=True)
                if reg_name == "existing_relations_conflict_Ts_neq_0":
                    nz_norms = [float(m_t0.T_slow[r].norm().item()) for r in sp["target_rels"]]
                    assert min(nz_norms) > 1e-4, f"Expected T_slow != 0 for existing relations, got {nz_norms}"

                m_wake_shared = copy.deepcopy(m_t0)
                m_wake_shared.wake_ingest(N, sp["wake_new"], [], seed=sd)
                ext_tgt = [int(r) for r in sp["target_rels"]] + [int(r) + M for r in sp["target_rels"]]
                wmask_tgt = torch.zeros(m_wake_shared.K, dtype=torch.bool, device=m_wake_shared.device)
                wmask_tgt[torch.tensor(ext_tgt, dtype=torch.int64, device=m_wake_shared.device)] = True

                for ret_f in PREREG_A2["retention_fracs"]:
                    rkey = f"retain_{int(round(ret_f * 100))}pct"
                    m_wake = copy.deepcopy(m_wake_shared)
                    keep_e, drop_e = _nested_retain_edges_by_rel(sp["wake_new"], ret_f, sd)
                    ret_audit = _apply_retention_erasure_strict(m_wake, keep_e, drop_e, base_set)

                    best_a = _select_best_alpha_val(
                        m_wake, sp["val_old"], sp["val_new"], known_val, wmask_tgt, PREREG_A2["alpha_grid"], bs
                    )
                    arm_res: Dict[str, Any] = {}
                    for arm in arms:
                        arm_res[arm] = _run_a2_horizon_trajectory(
                            m_wake,
                            arm,
                            sp["int_waves"],
                            sp["test_old"],
                            sp["test_new"],
                            known_test,
                            N=N,
                            seed=sd,
                            best_alpha=best_a,
                            wmask_target=wmask_tgt,
                            horizons=PREREG_A2["interference_horizons"],
                            batch_size=bs,
                        )

                    if sd == PREREG_A2["seeds"][0] and ret_f > 0.0:
                        reg_out["attribution_2x2x2"][rkey] = _run_a2_2x2x2_attribution(
                            m_wake, sp["int_waves"], sp["test_old"], sp["test_new"], known_test, N=N, seed=sd, batch_size=bs
                        )

                    per_ret_records[rkey].append({
                        "seed": sd,
                        "n_target_rels": len(sp["target_rels"]),
                        "n_test_old": len(sp["test_old"]),
                        "n_test_new": len(sp["test_new"]),
                        "retention_audit": ret_audit,
                        "val_best_alpha": best_a,
                        "arms": arm_res,
                    })
                    del m_wake
                del m_wake_shared, m_t0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            for ret_f in PREREG_A2["retention_fracs"]:
                rkey = f"retain_{int(round(ret_f * 100))}pct"
                per_seed_records = per_ret_records[rkey]

                # Aggregate across seeds with paired CIs & 3-way verdicts!
                sum_arms: Dict[str, Any] = {}
                for arm in arms:
                    mh = [r["arms"][arm]["mean_horizon_hm"] for r in per_seed_records]
                    ch = [r["arms"][arm]["mean_horizon_cont_hm"] for r in per_seed_records]
                    h0 = [r["arms"][arm]["h0_hm"] for r in per_seed_records]
                    h5 = [r["arms"][arm]["h5_hm"] for r in per_seed_records]
                    h5n = [r["arms"][arm]["h5_new_mrr"] for r in per_seed_records]
                    h5o = [r["arms"][arm]["h5_old_mrr"] for r in per_seed_records]
                    ol = [r["arms"][arm]["old_loss_h0_to_h5"] for r in per_seed_records]
                    sec = [r["arms"][arm]["cum_adapt_sec"] for r in per_seed_records]
                    sum_arms[arm] = {
                        "mean_horizon_hm": paired_t_ci95(mh),
                        "mean_horizon_cont_hm": paired_t_ci95(ch),
                        "h0_hm": paired_t_ci95(h0),
                        "h5_hm": paired_t_ci95(h5),
                        "h5_new_mrr": paired_t_ci95(h5n),
                        "h5_old_mrr": paired_t_ci95(h5o),
                        "old_loss_h0_to_h5": paired_t_ci95(ol),
                        "mean_cum_adapt_sec": round(float(np.mean(sec)), 4),
                    }

                comps: Dict[str, Any] = {}
                for cname, a1, a2 in (
                    ("full_minus_val_cheap_linear_merge", "full_dynamics", "cheap_linear_merge_val"),
                    ("full_minus_cheap_direct_copy", "full_dynamics", "cheap_direct_copy"),
                    ("full_minus_exact_static_solver", "full_dynamics", "exact_static_solver"),
                    ("full_minus_gd_no_momentum", "full_dynamics", "gd_no_momentum"),
                    ("full_minus_replay_only", "full_dynamics", "replay_only"),
                    ("full_minus_capture_only", "full_dynamics", "capture_only"),
                    ("full_minus_zeroed", "full_dynamics", "no_transfer_zeroed"),
                ):
                    diffs = [r["arms"][a1]["mean_horizon_hm"] - r["arms"][a2]["mean_horizon_hm"] for r in per_seed_records]
                    diffs_h5 = [r["arms"][a1]["h5_hm"] - r["arms"][a2]["h5_hm"] for r in per_seed_records]
                    comps[cname] = {
                        "per_seed_delta_mean_hm": [round(x, 5) for x in diffs],
                        "delta_mean_hm": paired_t_ci95(diffs),
                        "delta_h5_hm": paired_t_ci95(diffs_h5),
                    }
                p_lin = comps["full_minus_val_cheap_linear_merge"]["delta_mean_hm"]
                p_sta = comps["full_minus_exact_static_solver"]["delta_mean_hm"]
                verdict_lin = classify_verdict(p_lin["ci95_lo"], p_lin["ci95_hi"], practical_margin=PREREG_A2["practical_margin"])
                verdict_sta = classify_verdict(p_sta["ci95_lo"], p_sta["ci95_hi"], practical_margin=PREREG_A2["practical_margin"])

                reg_out["by_retention"][rkey] = {
                    "summary_by_arm": sum_arms,
                    "paired_comparisons": comps,
                    "verdict_vs_val_linear_merge": verdict_lin,
                    "verdict_vs_exact_static_solver": verdict_sta,
                    "per_seed": per_seed_records,
                }
                print(
                    f"  [A2 {name:9s} {reg_name[:12]:12s} {rkey:12s}] "
                    f"Full={sum_arms['full_dynamics']['mean_horizon_hm']['mean']:.4f}(h5={sum_arms['full_dynamics']['h5_hm']['mean']:.4f}) | "
                    f"Static={sum_arms['exact_static_solver']['mean_horizon_hm']['mean']:.4f} | "
                    f"GD0={sum_arms['gd_no_momentum']['mean_horizon_hm']['mean']:.4f} | "
                    f"CheapLin={sum_arms['cheap_linear_merge_val']['mean_horizon_hm']['mean']:.4f}(h5={sum_arms['cheap_linear_merge_val']['h5_hm']['mean']:.4f}) | "
                    f"DirCopy={sum_arms['cheap_direct_copy']['mean_horizon_hm']['mean']:.4f} | "
                    f"RepOnly={sum_arms['replay_only']['mean_horizon_hm']['mean']:.4f} | "
                    f"vsLin={p_lin['mean']:+.4f} [{verdict_lin}] | vsStatic={p_sta['mean']:+.4f} [{verdict_sta}]",
                    flush=True,
                )
            ds_out["regimes"][reg_name] = reg_out
        out["datasets"][name] = ds_out

    out["metadata"]["wall_sec"] = round(time.perf_counter() - t0, 2)
    out_dir = Path(__file__).resolve().parents[2] / "NSR" / "Results" / "mechanism_replacements"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / "section_A2_long_horizon_and_static_solver.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  -> Saved {fp} ({out['metadata']['wall_sec']}s)", flush=True)
    return out
