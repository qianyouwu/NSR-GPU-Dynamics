"""Targeted CLS Addendum Benchmark:
  1. Calibrated ACh-Gated vs Fixed-Gain Sparse CA1-SR Attractor ODE (Exp 1 + Exp 2 re-verification)
  2. Exp 3C: 3-Seed Irregular-Burst 6-Wave Streaming Schedule (shocks at [1, 5, 6], calm at [2, 3, 4]!)
     — Directly decouples Endogenous CA1-Surprise Sleep from Periodic-Every-2-Waves ([2, 4, 6])
       without changing a single hyperparameter!

Saves untouched JSON -> NSR/Results/hpr_bench_cls_addon.json
"""

from __future__ import annotations

import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "NSR" / "NSR_assistant") not in sys.path:
    sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known  # noqa: E402
from NSR.hpr.bench_cls_dynamics import (  # noqa: E402
    _build_6wave_heterogeneous_schedule,
    load_kg_dataset,
    run_exp1_and_exp2_parity_and_attractor,
)
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics  # noqa: E402


def _build_irregular_burst_schedule(
    N: int,
    train: Sequence[Tuple[int, int, int]],
    test: Sequence[Tuple[int, int, int]],
    *,
    seed: int,
) -> Dict[str, Any]:
    """Reorder the exact 6 waves into an IRREGULAR-BURST timeline:
      Wave 1: Novel Shock #1   (+15% unseen, -1.0% del)  <-- odd! periodic misses!
      Wave 2: Calm Familiar    (+1.5% intra-base)        <-- even! periodic wastes sleep!
      Wave 3: Calm Familiar    (+1.5% intra-base)
      Wave 4: Calm Familiar    (+1.5% intra-base)        <-- even! periodic wastes sleep!
      Wave 5: Moderate Shift   (+10% unseen, -1.0% del)  <-- odd! periodic misses!
      Wave 6: Novel Shock #2   (+20% unseen, -1.5% del)
    """
    base = _build_6wave_heterogeneous_schedule(N, train, test, seed=seed)
    ws = base["waves"]
    # Original order: 0=calm1, 1=shock1, 2=calm2, 3=shift, 4=calm3, 5=shock2
    # Irregular order: shock1 (W1), calm1 (W2), calm2 (W3), calm3 (W4), shift (W5), shock2 (W6)
    reordered = [ws[1], ws[0], ws[2], ws[4], ws[3], ws[5]]
    new_waves = []
    for idx, w in enumerate(reordered, start=1):
        w2 = dict(w)
        w2["wave"] = idx
        new_waves.append(w2)
    base["waves"] = new_waves
    return base


def run_exp3c_irregular_burst_6wave() -> Dict[str, Any]:
    print("\n=== Exp 3C: 3-Seed Irregular-Burst 6-Wave Schedule (Shocks at [1, 5, 6], Calm at [2, 3, 4]!) ===", flush=True)
    out: Dict[str, Any] = {"seeds": [42, 43, 44], "shock_waves": [1, 5, 6], "calm_waves": [2, 3, 4], "datasets": {}}

    ctrl_names = (
        "wake_fast_only_no_sleep",
        "periodic_every_2waves",
        "always_sleep_6of6",
        "raw_edge_count_trigger",
        "cls_pe_gated_uniform",
        "cls_pe_gated_novelty_tag",
    )

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_all = build_filter_known(train, valid, test)
        bs = 256 if N <= 20000 else 128

        per_seed: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ctrl_names}

        for seed in (42, 43, 44):
            sched = _build_irregular_burst_schedule(N, train, test, seed=seed)
            t0_edges = sched["t0_edges"]
            retained_te = sched["retained_te"]
            base_ents = sched["base_ents"]

            m_t0 = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(t0_edges, seed=seed, consolidate_pc=True)
            t0_ret = m_t0.evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["ode"]["MRR"]

            models: Dict[str, HPRCLSDynamics] = {}
            for cname in ctrl_names:
                mc = copy.deepcopy(m_t0)
                if cname == "wake_fast_only_no_sleep":
                    mc.cls_cfg.lesion_sleep_replay = True
                    mc.cls_cfg.use_synaptic_novelty_tag = False
                elif cname == "cls_pe_gated_uniform":
                    mc.cls_cfg.use_synaptic_novelty_tag = False
                elif cname == "cls_pe_gated_novelty_tag":
                    mc.cls_cfg.use_synaptic_novelty_tag = True
                models[cname] = mc
            del m_t0

            active_ents = set(base_ents)
            rng_ev = np.random.default_rng(seed + 99)
            tot_stream_edges = sum(len(w["add"]) for w in sched["waves"])
            ec_thresh = max(1, tot_stream_edges // 3)
            ec_accum = 0

            new_mrrs: Dict[str, List[float]] = {c: [] for c in ctrl_names}
            old_curve: Dict[str, List[float]] = {c: [] for c in ctrl_names}
            adapt_secs: Dict[str, float] = {c: 0.0 for c in ctrl_names}
            sleep_trigs: Dict[str, int] = {c: 0 for c in ctrl_names}
            sleep_waves: Dict[str, List[int]] = {c: [] for c in ctrl_names}

            for w in sched["waves"]:
                wi = w["wave"]
                add_e = w["add"]
                del_e = w["del"]
                new_ents_w = w["new_ents"]
                active_ents |= new_ents_w
                ec_accum += len(add_e)
                ec_fire = ec_accum >= ec_thresh
                if ec_fire:
                    ec_accum = 0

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
                    mc = models[cname]
                    wi_info = mc.wake_ingest(N, add_e, del_e, seed=seed + wi)
                    adapt_secs[cname] += wi_info["wake_sec"]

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
                        sleep_waves[cname].append(wi)

                    if new_te:
                        new_mrrs[cname].append(mc.evaluate_filtered_gpu(new_te, known_all, batch_size=bs)["ode"]["MRR"])
                    # Also measure Old-Knowledge retention RIGHT AFTER every shock wave (W1, W5, W6)!
                    if wi in (1, 5, 6):
                        old_curve[cname].append(mc.evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["ode"]["MRR"])

            for cname in ctrl_names:
                mean_new = float(np.mean(new_mrrs[cname]))
                mean_old_all_shocks = float(np.mean(old_curve[cname]))
                w6_old = float(old_curve[cname][-1])
                h_mean_anytime = (2.0 * mean_new * mean_old_all_shocks) / max(1e-9, mean_new + mean_old_all_shocks)
                h_mean_w6 = (2.0 * mean_new * w6_old) / max(1e-9, mean_new + w6_old)
                # Sleep precision/recall against true shock waves {1, 5, 6}!
                sw_set = set(sleep_waves[cname])
                true_shocks = {1, 5, 6}
                tp = len(sw_set & true_shocks)
                f1 = (2.0 * tp) / max(1, len(sw_set) + len(true_shocks))
                per_seed[cname].append({
                    "seed": seed,
                    "t0_retained_MRR": round(t0_ret, 4),
                    "mean_new_ent_MRR": round(mean_new, 4),
                    "mean_old_across_shocks_MRR": round(mean_old_all_shocks, 4),
                    "w1_old_after_shock1": round(old_curve[cname][0], 4),
                    "w5_old_after_shift": round(old_curve[cname][1], 4),
                    "w6_old_final": round(w6_old, 4),
                    "anytime_sp_harmonic_mean": round(h_mean_anytime, 4),
                    "final_sp_harmonic_mean": round(h_mean_w6, 4),
                    "sleep_triggers_of_6": sleep_trigs[cname],
                    "sleep_waves": sleep_waves[cname],
                    "shock_alignment_f1": round(f1, 4),
                    "cum_adapt_sec": round(adapt_secs[cname], 3),
                })

            models.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        agg: Dict[str, Any] = {}
        print(f"\n  --- [{name} Irregular-Burst [1,5,6] 3-Seed Summary] ---", flush=True)
        for cname in ctrl_names:
            rows = per_seed[cname]
            m_new = float(np.mean([r["mean_new_ent_MRR"] for r in rows]))
            s_new = float(np.std([r["mean_new_ent_MRR"] for r in rows], ddof=1))
            m_old_any = float(np.mean([r["mean_old_across_shocks_MRR"] for r in rows]))
            s_old_any = float(np.std([r["mean_old_across_shocks_MRR"] for r in rows], ddof=1))
            m_w1 = float(np.mean([r["w1_old_after_shock1"] for r in rows]))
            m_w5 = float(np.mean([r["w5_old_after_shift"] for r in rows]))
            m_w6 = float(np.mean([r["w6_old_final"] for r in rows]))
            m_hm = float(np.mean([r["anytime_sp_harmonic_mean"] for r in rows]))
            m_f1 = float(np.mean([r["shock_alignment_f1"] for r in rows]))
            m_tr = float(np.mean([r["sleep_triggers_of_6"] for r in rows]))
            m_sec = float(np.mean([r["cum_adapt_sec"] for r in rows]))
            agg[cname] = {
                "new_MRR_mean": round(m_new, 4), "new_MRR_std": round(s_new, 4),
                "anytime_old_MRR_mean": round(m_old_any, 4), "anytime_old_MRR_std": round(s_old_any, 4),
                "w1_old_mean": round(m_w1, 4), "w5_old_mean": round(m_w5, 4), "w6_old_mean": round(m_w6, 4),
                "anytime_sp_hmean": round(m_hm, 4),
                "shock_alignment_f1": round(m_f1, 4),
                "sleep_triggers_mean_of_6": round(m_tr, 2),
                "sleep_waves_all_seeds": [r["sleep_waves"] for r in rows],
                "cum_adapt_sec_mean": round(m_sec, 3),
                "per_seed": rows,
            }
            print(
                f"    {cname:26s}: New={m_new:.4f} | AnytimeOld={m_old_any:.4f} (W1={m_w1:.4f},W5={m_w5:.4f},W6={m_w6:.4f}) | "
                f"AnyHMean={m_hm:.4f} | AlignF1={m_f1:.2f} | Sleeps={m_tr:.1f}/6 {rows[0]['sleep_waves']} | Time={m_sec:.2f}s",
                flush=True,
            )
        out["datasets"][name] = agg

    return out


def main() -> None:
    t0 = time.perf_counter()
    exp1_v21, exp2_v21 = run_exp1_and_exp2_parity_and_attractor()
    exp3c = run_exp3c_irregular_burst_6wave()
    res = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "exp1_pure_dynamics_parity_calibrated_ach": exp1_v21,
        "exp2_functional_attractor_ode_calibrated_ach": exp2_v21,
        "exp3c_irregular_burst_6wave": exp3c,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_cls_addon.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved CLS addendum results ({res['total_wall_sec']}s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
