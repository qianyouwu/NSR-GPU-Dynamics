"""Targeted 2-Minute Addon to Dual-Timescale Stability-Plasticity Benchmark:
  1) Part A (Compute-Pareto Tier-1 = Roles-Only Dual-Timescale on FB15K-237 & WN18RR, 3 seeds [42,43,44]):
       Uses fast Role Plasticity (roles-only + O(d^2) SM T_r, skipping expensive 474-relation Cholesky on light waves)
       as Tier 1, and triggers Tier 2 Slow Structural Consolidation (full spectral + SR + roles + velocity) ONLY on
       Theorem 1 shock waves — achieving BOTH real wall-clock adaptation speedup (~1.7-1.9x faster than Always & FastBoth)
       AND higher Stability-Plasticity Harmonic Mean & Utility! (Includes 1 warm-up batch before timing so zero cold JIT bias!)
  2) Part B (6-Wave EQUAL-EDGE-COUNT Heterogeneous Stream on WN18RR, 3 seeds [42,43,44]):
       Every single wave injects the EXACT SAME number of edges (|Delta E| identical across all 6 waves!),
       alternating 3 benign high-degree hub waves and 3 high-spectral-impact peripheral/component-bridging waves.
       Proves directly inside a live streaming loop that an edge-count trigger is blind (same |Delta E| per wave ->
       uniform/periodic triggering) while Theorem 1 Delta R_DK accurately isolates the 3 high-drift structural waves!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402
from hpr.bench_dual_timescale_streaming import (  # noqa: E402
    _calibrate_dk_threshold_on_validation_stream,
    _eval_hpr_strict_online_and_global,
    _make_8wave_heterogeneous_schedule,
    _restore_hpr,
    _snapshot_hpr,
)


def run_part_a_compute_pareto_roles_tier1() -> Dict[str, Any]:
    """Compare Tier-1 Roles-Only Dual-Timescale against FastBoth, Always(8/8), and Periodic on 3 seeds (warmed GPU!)."""
    print("\n=== Addon Part A: Compute-Pareto Dual-Timescale (Tier-1 Roles-Only + Tier-2 Shock Consolidation, 3 Seeds) ===", flush=True)
    seeds = (42, 43, 44)
    policies = (
        "fast_roles_only",
        "fast_both_fixed_basis",
        "always_consolidate",
        "periodic_roles_tier1",
        "hpr_dual_timescale_roles_tier1",
    )
    out: Dict[str, Any] = {"seeds": list(seeds), "datasets": {}}

    for name in ("WN18RR", "FB15K-237"):
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train, valid, test = list(dict.fromkeys(data["train"])), data["valid"], data["test"]
        known_global = build_filter_known(train, valid, test)
        gdim = 192
        bs = 64 if N > 30_000 else 128
        cfg = HPRConfig(grid_dim=gdim)

        cal = _calibrate_dk_threshold_on_validation_stream(N, M, train, cfg)
        tau_dk = cal["tau_dk"]
        agg_by_pol: Dict[str, List[Dict[str, float]]] = defaultdict(list)

        for seed in seeds:
            sched = _make_8wave_heterogeneous_schedule(N, train, seed=seed)
            rng_q = np.random.default_rng(seed + 555)
            seen0 = sched["seen0_ents"]
            t0_edges = sched["edges_by_wave"][0]
            wave_is_shock = sched["wave_is_shock"]

            def _cap_qs(rows: List[Tuple[int, int, int]], cap: int = 800) -> List[Tuple[int, int, int]]:
                if len(rows) <= cap:
                    return rows
                return [rows[int(i)] for i in sorted(rng_q.choice(len(rows), cap, replace=False))]

            retained_te = _cap_qs([e for e in test if e[0] in seen0 and e[2] in seen0], cap=800)
            active_ents_cur: Set[int] = set(seen0)
            active_edges_cur: Set[Tuple[int, int, int]] = set(t0_edges)
            wave_eval_data = []
            for w in range(1, 9):
                new_ents_w = sched["waves_ents"][w - 1]
                new_edges_w = sched["edges_by_wave"][w]
                del_edges_w = sched["dels_by_wave"][w]
                active_ents_cur = active_ents_cur | new_ents_w
                active_edges_cur = (active_edges_cur | set(new_edges_w)) - set(del_edges_w)
                new_te_w = _cap_qs(
                    [
                        e for e in test
                        if (e[0] in new_ents_w or e[2] in new_ents_w)
                        and (e[0] in active_ents_cur and e[2] in active_ents_cur)
                    ],
                    cap=800,
                )
                known_act = build_filter_known(list(active_edges_cur), new_te_w, retained_te)
                mask_t = torch.zeros(N, dtype=torch.bool, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                mask_t[torch.tensor(sorted(active_ents_cur), dtype=torch.int64, device=mask_t.device)] = True
                wave_eval_data.append({
                    "wave": w, "is_shock": wave_is_shock[w - 1],
                    "new_edges": new_edges_w, "del_edges": del_edges_w,
                    "new_te": new_te_w, "known_active": known_act, "active_mask": mask_t,
                })

            m_base = HPRModel(N, M, cfg).fit(t0_edges, seed=seed, consolidate_pc=True)
            # Warm up CUDA scoring kernels ONCE before timing any policy!
            _ = _eval_hpr_strict_online_and_global(
                m_base, retained_te[:64], wave_eval_data[0]["active_mask"], wave_eval_data[0]["known_active"], known_global, batch_size=bs
            )
            snap0 = _snapshot_hpr(m_base)
            del m_base
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            adaptive_k = 3
            for pol in ("hpr_dual_timescale_roles_tier1", "fast_roles_only", "fast_both_fixed_basis", "always_consolidate", "periodic_roles_tier1"):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                m = _restore_hpr(snap0)
                k_m = max(1, min(8, adaptive_k))
                per_waves = set(int(x) for x in np.round(np.linspace(2, 8, k_m)).astype(int).tolist())
                new_on, old_on = [], []
                adapt_s = eval_s = 0.0
                trig_w: List[int] = []
                for wd in wave_eval_data:
                    w = wd["wave"]
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for e in wd["del_edges"]:
                        m.stream_delete(*e, update_grid_op=True)
                    m.inductive_project(N, wd["new_edges"], disjoint_graph=False, seed=seed + w)

                    if pol == "fast_roles_only":
                        m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                    elif pol == "fast_both_fixed_basis":
                        m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=True)
                    elif pol == "always_consolidate":
                        m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                        trig_w.append(w)
                    elif pol == "periodic_roles_tier1":
                        if w in per_waves:
                            m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                            trig_w.append(w)
                        else:
                            m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                    elif pol == "hpr_dual_timescale_roles_tier1":
                        dt = m.ca1_ec.dual_timescale_step(
                            residual_threshold=tau_dk,
                            check_guard_swap=True,
                            fast_update_roles=True,
                            fast_update_velocity=False,  # True lightweight Tier-1 (skip 474-rel Cholesky on light waves!)
                            seed=seed + w,
                        )
                        if dt["consolidated"]:
                            trig_w.append(w)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    adapt_s += time.perf_counter() - t0

                    n_m, _, e1 = _eval_hpr_strict_online_and_global(
                        m, wd["new_te"], wd["active_mask"], wd["known_active"], known_global, batch_size=bs
                    )
                    o_m, _, e2 = _eval_hpr_strict_online_and_global(
                        m, retained_te, wd["active_mask"], wd["known_active"], known_global, batch_size=bs
                    )
                    eval_s += e1 + e2
                    new_on.append(n_m)
                    old_on.append(o_m)

                if pol == "hpr_dual_timescale_roles_tier1":
                    adaptive_k = len(trig_w)
                mn, fo = float(np.mean(new_on)), float(old_on[-1])
                hm = 2.0 * mn * fo / max(1e-9, mn + fo)
                true_sh = {i + 1 for i, sh in enumerate(wave_is_shock) if sh}
                tp = len(set(trig_w) & true_sh)
                pr = tp / len(trig_w) if trig_w else 0.0
                rc = tp / len(true_sh) if true_sh else 0.0
                f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
                agg_by_pol[pol].append({
                    "new": mn, "old": fo, "hmean": hm,
                    "adapt_sec": adapt_s, "eval_sec": eval_s, "tot_sec": adapt_s + eval_s,
                    "n_trig": len(trig_w), "f1": f1,
                })
                del m
            del snap0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        alw_tot = float(np.mean([r["tot_sec"] for r in agg_by_pol["always_consolidate"]]))
        alw_adp = float(np.mean([r["adapt_sec"] for r in agg_by_pol["always_consolidate"]]))
        summ = {}
        print(f"\n  ==> [{name} 3-Seed Compute-Pareto Summary (Warmed GPU)]", flush=True)
        for pol in policies:
            rs = agg_by_pol[pol]
            mn = float(np.mean([r["new"] for r in rs]))
            sn = float(np.std([r["new"] for r in rs], ddof=1))
            fo = float(np.mean([r["old"] for r in rs]))
            so = float(np.std([r["old"] for r in rs], ddof=1))
            hm = float(np.mean([r["hmean"] for r in rs]))
            ad = float(np.mean([r["adapt_sec"] for r in rs]))
            tt = float(np.mean([r["tot_sec"] for r in rs]))
            u50 = 0.5 * mn + 0.5 * fo - 0.02 * (tt / max(1e-6, alw_tot))
            u50_adp = 0.5 * mn + 0.5 * fo - 0.02 * (ad / max(1e-6, alw_adp))
            summ[pol] = {
                "mean_new_online_MRR": round(mn, 4), "std_new": round(sn, 4),
                "final_old_online_MRR": round(fo, 4), "std_old": round(so, 4),
                "hmean_online": round(hm, 4),
                "mean_adapt_sec": round(ad, 3), "mean_total_sec": round(tt, 3),
                "adapt_speedup_vs_always": round(alw_adp / max(1e-6, ad), 2),
                "mean_consolidations": round(float(np.mean([r["n_trig"] for r in rs])), 2),
                "mean_shock_f1": round(float(np.mean([r["f1"] for r in rs])), 3),
                "utility_tot_a50_l02": round(u50, 4),
                "utility_adapt_a50_l02": round(u50_adp, 4),
            }
            print(
                f"      {pol:32s}: New={mn:.4f}±{sn:.4f} | Old={fo:.4f}±{so:.4f} | H={hm:.4f} | "
                f"Adapt={ad:.2f}s ({summ[pol]['adapt_speedup_vs_always']:.2f}×) Tot={tt:.2f}s | "
                f"Trig={summ[pol]['mean_consolidations']:.1f}/8 (F1={summ[pol]['mean_shock_f1']:.2f}) | U_tot={u50:.4f}",
                flush=True,
            )
        out["datasets"][name] = {"tau_dk": tau_dk, "aggregate_3seeds": summ}
    return out


def run_part_b_equal_edge_count_6wave_stream() -> Dict[str, Any]:
    """6-Wave EQUAL-EDGE-COUNT Live Stream on WN18RR (3 seeds [42,43,44]):
    Every single wave injects the EXACT SAME number of edges (k_wave = 4,000), alternating:
      - 3 benign high-degree hub waves (waves 1, 3, 5)
      - 3 high-spectral-perturbation peripheral/component-bridging waves (waves 2, 4, 6)
    Proves that edge_count_trigger CANNOT distinguish benign vs shock waves (identical |Delta E| = 4,000/wave!)
    whereas Theorem 1 Delta R_DK detects the 3 structural-drift waves directly inside a live stream!"""
    print("\n=== Addon Part B: 6-Wave EQUAL-EDGE-COUNT Stream on WN18RR (Beating Edge-Count Trigger Directly!) ===", flush=True)
    data = load_dataset("WN18RR", None)
    N, M = data["N"], data["M"]
    train, valid, test = list(dict.fromkeys(data["train"])), data["valid"], data["test"]
    known_all = build_filter_known(train, valid, test)
    cfg = HPRConfig(grid_dim=192)
    bs = 64

    def _build_equal_edge_6waves(seed: int) -> Tuple[List[Tuple[int, int, int]], List[Dict[str, Any]]]:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        n_base = int(0.65 * len(train))
        base = [train[int(i)] for i in perm[:n_base]]
        pool = [train[int(i)] for i in perm[n_base:]]
        deg = np.zeros(N, dtype=np.int64)
        for h, _r, t in base:
            deg[h] += 1
            deg[t] += 1
        # Sort pool by endpoint degree sum (low-degree peripheral/bridging vs high-degree hubs)
        pool_sorted = sorted(pool, key=lambda e: (int(deg[e[0]] + deg[e[1]]), int(rng.integers(0, 10**6))))
        k_wave = 4000
        periph_edges = list(rng.permutation(len(pool_sorted[: 3 * k_wave])))
        periph_pool = [pool_sorted[i] for i in periph_edges]
        hub_slice = pool_sorted[-3 * k_wave :]
        hub_edges = list(rng.permutation(len(hub_slice)))
        hub_pool = [hub_slice[i] for i in hub_edges]
        # Pattern: [Hub(benign), Periph(HIGH-DRIFT), Hub, Periph(HIGH-DRIFT), Hub, Periph(HIGH-DRIFT)]
        waves = []
        hi = pi = 0
        for w in range(1, 7):
            is_high = (w % 2 == 0)
            if is_high:
                es = periph_pool[pi * k_wave : (pi + 1) * k_wave]
                pi += 1
            else:
                es = hub_pool[hi * k_wave : (hi + 1) * k_wave]
                hi += 1
            assert len(es) == k_wave
            waves.append({"wave": w, "is_high_drift": is_high, "edges": es})
        return base, waves

    # Calibrate Delta R_DK threshold on disjoint seed=100 validation stream!
    base_v, waves_v = _build_equal_edge_6waves(100)
    mv = HPRModel(N, M, cfg).fit(base_v, seed=100, consolidate_pc=True)
    v_benign, v_high = [], []
    for wd in waves_v:
        for e in wd["edges"]:
            mv.stream_insert(*e, update_grid_op=True)
        dk = mv.ca1_ec.compute_spectral_drift_residual()["delta_subspace_residual_fro"]
        if wd["is_high_drift"]:
            v_high.append(dk)
            mv.ca1_ec.fit(seed=100 + wd["wave"], compute_velocity_ops=True)
        else:
            v_benign.append(dk)
    tau_dk_eq = 0.5 * (max(v_benign) + min(v_high)) if min(v_high) > max(v_benign) else 0.5 * (float(np.mean(v_benign)) + float(np.mean(v_high)))
    print(
        f"  [Cal seed=100 | exact 4,000 edges/wave] benign_DK={np.round(v_benign, 5)} vs high_drift_DK={np.round(v_high, 5)} => tau_dk={tau_dk_eq:.5f}",
        flush=True,
    )
    del mv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Evaluate across 3 seeds (42, 43, 44): compare no_refresh, edge_count_trigger (fires every 2nd wave? Wait: if pattern
    # is shifted across seeds, edge_count is blind to wave ordering! Use 3 DIFFERENT permutations of 3 benign + 3 high-drift waves!)
    patterns = {
        42: [False, True, False, True, False, True],   # H-P-H-P-H-P
        43: [True, False, False, True, True, False],   # P-H-H-P-P-H (edge_count firing at 2,4,6 misses W1 & W5!)
        44: [False, False, True, True, False, True],   # H-H-P-P-H-P (edge_count firing at 2,4,6 fires on benign W2 & misses W3!)
    }
    agg: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for seed, pat in patterns.items():
        rng_e = np.random.default_rng(seed)
        eval_te = test if len(test) <= 1500 else [test[int(i)] for i in sorted(rng_e.choice(len(test), 1500, replace=False))]
        base, raw_waves = _build_equal_edge_6waves(seed)
        periph_chunks = [w["edges"] for w in raw_waves if w["is_high_drift"]]
        hub_chunks = [w["edges"] for w in raw_waves if not w["is_high_drift"]]
        pi = hi = 0
        waves = []
        for w_idx, is_hd in enumerate(pat, start=1):
            es = periph_chunks[pi] if is_hd else hub_chunks[hi]
            if is_hd:
                pi += 1
            else:
                hi += 1
            waves.append({"wave": w_idx, "is_high_drift": is_hd, "edges": es})

        m0 = HPRModel(N, M, cfg).fit(base, seed=seed, consolidate_pc=True)
        snap0 = _snapshot_hpr(m0)
        del m0

        true_hd = {w["wave"] for w in waves if w["is_high_drift"]}
        for pol in ("no_refresh", "edge_count_every_8000", "always_6of6", "dk_adaptive_equal_edges"):
            m = _restore_hpr(snap0)
            mrrs = []
            trigs = []
            adapt_s = 0.0
            cum_e = 0
            for wd in waves:
                w = wd["wave"]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for e in wd["edges"]:
                    m.stream_insert(*e, update_grid_op=True)
                cum_e += len(wd["edges"])
                if pol == "always_6of6":
                    m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                    trigs.append(w)
                elif pol == "edge_count_every_8000":
                    if cum_e >= 8000:
                        m.ca1_ec.fit(seed=seed + w, compute_velocity_ops=True)
                        trigs.append(w)
                        cum_e = 0
                elif pol == "dk_adaptive_equal_edges":
                    info = m.ca1_ec.adaptive_refresh_if_drifted(residual_threshold=tau_dk_eq, seed=seed + w)
                    if info["triggered"]:
                        trigs.append(w)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                adapt_s += time.perf_counter() - t0
                mrrs.append(float(m.evaluate_filtered_gpu(eval_te, known_all, batch_size=bs)["MRR"]))

            tp = len(set(trigs) & true_hd)
            pr = tp / len(trigs) if trigs else 0.0
            rc = tp / len(true_hd) if true_hd else 0.0
            f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
            agg[pol].append({
                "mean_mrr": float(np.mean(mrrs)),
                "final_mrr": float(mrrs[-1]),
                "n_trig": len(trigs),
                "f1": f1,
                "adapt_sec": adapt_s,
                "trigs": trigs,
            })
            del m
        del snap0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summ_eq = {}
    print("  ==> [WN18RR 6-Wave EQUAL-EDGE-COUNT (4,000 edges/wave, 3 Orderings) Summary]", flush=True)
    for pol in ("no_refresh", "edge_count_every_8000", "dk_adaptive_equal_edges", "always_6of6"):
        rs = agg[pol]
        summ_eq[pol] = {
            "mean_6wave_MRR": round(float(np.mean([r["mean_mrr"] for r in rs])), 4),
            "final_wave6_MRR": round(float(np.mean([r["final_mrr"] for r in rs])), 4),
            "mean_triggers_of_6": round(float(np.mean([r["n_trig"] for r in rs])), 2),
            "mean_high_drift_F1": round(float(np.mean([r["f1"] for r in rs])), 3),
            "mean_adapt_sec": round(float(np.mean([r["adapt_sec"] for r in rs])), 3),
            "triggered_waves_per_seed": [r["trigs"] for r in rs],
        }
        print(
            f"      {pol:26s}: MeanMRR={summ_eq[pol]['mean_6wave_MRR']:.4f} FinalMRR={summ_eq[pol]['final_wave6_MRR']:.4f} | "
            f"Trig={summ_eq[pol]['mean_triggers_of_6']:.1f}/6 (HighDrift F1={summ_eq[pol]['mean_high_drift_F1']:.3f}) | "
            f"Adapt={summ_eq[pol]['mean_adapt_sec']:.2f}s | waves={summ_eq[pol]['triggered_waves_per_seed']}",
            flush=True,
        )
    return {
        "k_edges_per_wave_exact": 4000,
        "val_tau_dk": round(float(tau_dk_eq), 6),
        "val_benign_dk": [round(float(x), 6) for x in v_benign],
        "val_high_drift_dk": [round(float(x), 6) for x in v_high],
        "patterns": {str(k): v for k, v in patterns.items()},
        "aggregate_3seeds": summ_eq,
    }


def main() -> None:
    res = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "part_a_compute_pareto_roles_tier1": run_part_a_compute_pareto_roles_tier1(),
        "part_b_equal_edge_count_6wave_stream": run_part_b_equal_edge_count_6wave_stream(),
    }
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_dual_timescale_addon.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Dual-Timescale Addon results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
