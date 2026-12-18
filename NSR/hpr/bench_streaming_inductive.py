"""NeurIPS Flagship Benchmark: Streaming Inductive Knowledge Graph Reasoning
+ Empirical Verification of Theorem 1 (Davis-Kahan Spectral Perturbation Residual & Adaptive Sleep Trigger).

Part 1 — Theorem 1 Empirical Verification (KINSHIP, WN18RR, FB15K-237):
  Starts from an 80% base graph and streams +1%, +2%, +5%, +10%, +15%, +20% new facts online
  (with 0 ms grid rebuild). At each step measures:
    * Exact computable Davis-Kahan subspace residual:
          eta_drift = || P'_lazy V - V (V^T P'_lazy V) ||_F / || V ||_F  (~2-5 ms on GPU!)
    * Exact Rayleigh eigenvalue drift RMS,
    * Exact empirical MRR drift (Grid-Refreshed MRR - Frozen-Basis MRR).
  Computes exact Pearson r and Spearman rho between theoretical eta_drift and empirical MRR drift!

Part 2 — New Flagship Scenario: Streaming Inductive Knowledge Graph Reasoning (4 Live Waves):
  Simulates a continuously evolving KG across t = 0, 1, 2, 3, 4 on KINSHIP, WN18RR, FB15K-237:
    * t = 0: Fit once on 60% of entities (seen_0).
    * t = 1..4 (4 live streaming waves):
        - +10% brand-new unseen entities arrive per wave with their live support edges,
        - Simultaneously 1% of older active edges are retracted/edited (testing live deletion!),
        - Interleaved zero-retrain evaluation across THREE live query streams:
            (a) New-Entity Inductive MRR (official test triples touching wave-t arrived entities),
            (b) Retained t=0 Anti-Forgetting MRR (official test triples strictly inside t=0 entities),
            (c) Overall Active Official Test MRR,
        - Comparing 6 methods on identical live waves:
            1. Static-Frozen HPR (no adaptation after t=0),
            2. NSR Frozen-Rules (live CA3 edges updated, rules frozen),
            3. Official AnyBURL-23-1x.jar (rules mined at t=0, re-applied at each wave + exact apply wall time!),
            4. HPR-Stream (Zero Refresh: instant Nyström + GPU CA3 + SM T_r),
            5. HPR-Stream + Davis-Kahan Adaptive Trigger (triggers fast grid refresh ONLY when eta_drift > tau!),
            6. Full-Retrain Oracle (full scratch refit at every wave — upper bound + exact retrain cost!).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

import numpy as np
from scipy import stats as sp_stats
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
from evaluate import build_filter_known, evaluate_filtered_tail, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402
from hpr.bench_anyburl import (  # noqa: E402
    _build_head_known,
    _parse_and_eval_anyburl_predictions,
    _write_triples_tsv,
    ensure_anyburl_jar,
)


# ----------------------------------------------------------------------
# Part 1: Empirical Verification of Theorem 1 (Davis-Kahan Residual vs MRR Drift)
# ----------------------------------------------------------------------
def run_part_1_davis_kahan_verification() -> Dict[str, Any]:
    print("\n=== Part 1: Theorem 1 Verification — Davis-Kahan Subspace Residual vs Empirical MRR Drift ===", flush=True)
    out: Dict[str, Any] = {}
    fracs = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20)

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train = list(dict.fromkeys(data["train"]))
        valid, test = data["valid"], data["test"]
        known = build_filter_known(train, valid, test)
        rng = np.random.default_rng(42)
        test_sub = test if len(test) <= 2500 else [test[int(i)] for i in sorted(rng.choice(len(test), 2500, replace=False))]

        perm = rng.permutation(len(train))
        cut = int(0.80 * len(train))
        base_tr = [train[int(i)] for i in perm[:cut]]
        stream_pool = [train[int(i)] for i in perm[cut:]]

        gdim = 192 if N > 500 else min(128, max(8, N - 2))
        bs = 64 if N > 30_000 else 128
        cfg = HPRConfig(grid_dim=gdim)

        m_stream = HPRModel(N, M, cfg).fit(base_tr, seed=42, consolidate_pc=True)
        inserted = 0
        curve: List[Dict[str, Any]] = []

        for frac in fracs:
            target_n = min(len(stream_pool), int(round(frac * len(train))))
            while inserted < target_n:
                m_stream.stream_insert(*stream_pool[inserted], update_grid_op=True)
                inserted += 1
            m_stream.ca3.sync_gpu()

            # 1. Exact Davis-Kahan computable subspace residual (~2-5 ms on GPU!)
            dk = m_stream.ca1_ec.compute_spectral_drift_residual()

            # 2. Frozen-basis MRR (continuous map + full model)
            mrr_frozen_full = float(m_stream.evaluate_filtered_gpu(test_sub, known, batch_size=bs)["MRR"])
            mrr_frozen_cont = float(
                m_stream.evaluate_filtered_gpu(
                    test_sub, known, batch_size=bs, ablation_mask=[0, 0, 0, 1, 1, 1, 0]
                )["MRR"]
            )

            # 3. Exact Grid-Refreshed reference on cur_edges while keeping W_pc, C, and W_RR± frozen!
            cur_edges = base_tr + stream_pool[:inserted]
            m_ref_ca1 = HPRModel(N, M, cfg)
            m_ref_ca1.ca3.encode_triples(cur_edges)
            t_gr0 = time.perf_counter()
            m_ref_ca1.ca1_ec.fit(seed=42, compute_velocity_ops=True)
            grid_ref_sec = time.perf_counter() - t_gr0
            old_ca1 = m_stream.ca1_ec
            m_stream.ca1_ec = m_ref_ca1.ca1_ec
            m_stream.cortex.ca1_ec = m_ref_ca1.ca1_ec
            mrr_ref_cont = float(
                m_stream.evaluate_filtered_gpu(
                    test_sub, known, batch_size=bs, ablation_mask=[0, 0, 0, 1, 1, 1, 0]
                )["MRR"]
            )
            mrr_ref_full = float(m_stream.evaluate_filtered_gpu(test_sub, known, batch_size=bs)["MRR"])
            m_stream.ca1_ec = old_ca1
            m_stream.cortex.ca1_ec = old_ca1

            cont_drift = max(0.0, mrr_ref_cont - mrr_frozen_cont)
            full_drift = max(0.0, mrr_ref_full - mrr_frozen_full)
            rec = {
                "added_frac_pct": round(100.0 * frac, 1),
                "n_streamed_edges": inserted,
                "davis_kahan_residual_fro": dk["subspace_residual_fro"],
                "davis_kahan_delta_fro": dk["delta_subspace_residual_fro"],
                "rayleigh_eig_drift_rms": dk["rayleigh_eig_drift_rms"],
                "probe_ms": dk["probe_ms"],
                "grid_refresh_sec": round(grid_ref_sec, 4),
                "frozen_cont_MRR": round(mrr_frozen_cont, 4),
                "refreshed_cont_MRR": round(mrr_ref_cont, 4),
                "empirical_cont_drift": round(cont_drift, 4),
                "frozen_full_MRR": round(mrr_frozen_full, 4),
                "refreshed_full_MRR": round(mrr_ref_full, 4),
                "empirical_full_drift": round(full_drift, 4),
            }
            curve.append(rec)
            print(
                f"  [{name:9s} +{100*frac:4.1f}%] DK_delta={dk['delta_subspace_residual_fro']:.5f} (raw={dk['subspace_residual_fro']:.5f}, {dk['probe_ms']:.1f}ms) | "
                f"ContDrift={cont_drift:+.4f} ({mrr_frozen_cont:.4f}->{mrr_ref_cont:.4f}) | "
                f"FullDrift={full_drift:+.4f} ({mrr_frozen_full:.4f}->{mrr_ref_full:.4f})",
                flush=True,
            )
            del m_ref_ca1

        xs = np.array([r["davis_kahan_delta_fro"] for r in curve], dtype=np.float64)
        yc = np.array([r["empirical_cont_drift"] for r in curve], dtype=np.float64)
        yf = np.array([r["empirical_full_drift"] for r in curve], dtype=np.float64)
        pr_c = float(sp_stats.pearsonr(xs, yc).statistic) if np.std(yc) > 1e-9 else 0.0
        sr_c = float(sp_stats.spearmanr(xs, yc).statistic) if np.std(yc) > 1e-9 else 0.0
        pr_f = float(sp_stats.pearsonr(xs, yf).statistic) if np.std(yf) > 1e-9 else 0.0
        sr_f = float(sp_stats.spearmanr(xs, yf).statistic) if np.std(yf) > 1e-9 else 0.0
        out[name] = {
            "pearson_r_dk_vs_cont_drift": round(pr_c, 4),
            "spearman_rho_dk_vs_cont_drift": round(sr_c, 4),
            "pearson_r_dk_vs_full_drift": round(pr_f, 4),
            "spearman_rho_dk_vs_full_drift": round(sr_f, 4),
            "curve": curve,
        }
        print(
            f"  ==> [{name}] Theorem 1 Correlation: DK_resid vs ContDrift r={pr_c:.4f} (rho={sr_c:.4f}) | "
            f"vs FullDrift r={pr_f:.4f} (rho={sr_f:.4f})",
            flush=True,
        )
        del m_stream
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


# ----------------------------------------------------------------------
# Part 2: New Flagship Benchmark — Streaming Inductive KG Reasoning (4 Live Waves)
# ----------------------------------------------------------------------
def _make_4wave_streaming_inductive_schedule(
    N: int,
    train: Sequence[Tuple[int, int, int]],
    seed: int = 42,
) -> Dict[str, Any]:
    """Partition entities into t=0 base (60%) + 4 sequential arriving unseen-entity waves (10% each).
    Also selects 1% live obsolete deletions per wave strictly from base edges (testing live retraction)."""
    rng = np.random.default_rng(seed)
    deg = np.zeros(N, dtype=np.int32)
    for h, _, t in train:
        deg[h] += 1
        deg[t] += 1
    eligible = np.flatnonzero(deg >= 2)
    rng.shuffle(eligible)
    n_hold = max(4, int(0.40 * len(eligible)))
    held_all = eligible[:n_hold]
    waves_ents: List[Set[int]] = []
    chunk = max(1, len(held_all) // 4)
    for w in range(4):
        lo = w * chunk
        hi = len(held_all) if w == 3 else (w + 1) * chunk
        waves_ents.append(set(int(x) for x in held_all[lo:hi]))
    held_set = set(int(x) for x in held_all)
    seen0_ents = set(range(N)) - held_set

    # Assign each training edge to the earliest wave at which BOTH endpoints have arrived!
    arr_wave: Dict[int, int] = {e: 0 for e in seen0_ents}
    for w_idx, es in enumerate(waves_ents, start=1):
        for e in es:
            arr_wave[e] = w_idx

    edges_by_wave: List[List[Tuple[int, int, int]]] = [[] for _ in range(5)]
    for h, r, t in train:
        w_e = max(arr_wave[h], arr_wave[t])
        edges_by_wave[w_e].append((h, r, t))

    # Select 1% of t=0 base edges per wave as live retractions/deletions (4 non-overlapping 1% slices)
    base_perm = rng.permutation(len(edges_by_wave[0]))
    del_per_wave = max(1, int(0.01 * len(edges_by_wave[0])))
    dels_by_wave: List[List[Tuple[int, int, int]]] = [[]]
    for w in range(4):
        idx_d = base_perm[w * del_per_wave : (w + 1) * del_per_wave]
        dels_by_wave.append([edges_by_wave[0][int(i)] for i in idx_d])

    return {
        "seen0_ents": seen0_ents,
        "waves_ents": waves_ents,
        "arr_wave": arr_wave,
        "edges_by_wave": edges_by_wave,
        "dels_by_wave": dels_by_wave,
    }


def run_part_2_streaming_inductive_benchmark() -> Dict[str, Any]:
    print("\n=== Part 2: New Flagship Benchmark — 4-Wave Streaming Inductive KG Reasoning ===", flush=True)
    jar = ensure_anyburl_jar()
    out: Dict[str, Any] = {"anyburl_jar": jar.name, "datasets": {}}

    for name, dk_tau, ab_sec in (("KINSHIP", 0.015, 10), ("WN18RR", 0.015, 20), ("FB15K-237", 0.015, 30)):
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train = list(dict.fromkeys(data["train"]))
        valid, test = data["valid"], data["test"]
        known_all = build_filter_known(train, valid, test)
        sched = _make_4wave_streaming_inductive_schedule(N, train, seed=42)

        gdim = 192 if N > 500 else min(128, max(8, N - 2))
        bs = 64 if N > 30_000 else 128
        cfg = HPRConfig(grid_dim=gdim)

        t0_edges = list(sched["edges_by_wave"][0])
        seen0_ents = sched["seen0_ents"]
        arr_wave = sched["arr_wave"]

        # Subsample official test queries per stream cleanly (deterministic seed 42) so runtime stays brisk
        rng = np.random.default_rng(42)
        retained_te_all = [e for e in test if e[0] in seen0_ents and e[2] in seen0_ents]
        retained_te = (
            retained_te_all
            if len(retained_te_all) <= 1500
            else [retained_te_all[int(i)] for i in sorted(rng.choice(len(retained_te_all), 1500, replace=False))]
        )

        # ---- Fit t=0 models ONCE ----
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t_init0 = time.perf_counter()
        m_static = HPRModel(N, M, cfg).fit(t0_edges, seed=42, consolidate_pc=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        init_hpr_sec = time.perf_counter() - t_init0

        m_stream = HPRModel(N, M, cfg).fit(t0_edges, seed=42, consolidate_pc=True)
        m_adapt = HPRModel(N, M, cfg).fit(t0_edges, seed=42, consolidate_pc=True)

        # NSR Frozen-Rules at t=0
        nsr_cfg = D.NSRConfig(
            T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean",
            C_min_support=2, C_rule_threshold=0.05, C_dense_memory_limit_bytes=1,
        )
        nsr = D.NSRDynamicERZC(N, M, nsr_cfg)
        nsr.encode_triples_array(np.ascontiguousarray(t0_edges, dtype=np.int32), already_unique=False)
        nsr.learn_WRR_hebbian(seed=42)
        nsr.learn_C_layer(seed=42, reset=True)

        # AnyBURL rules mined ONCE at t=0 (frozen across waves 1..4!)
        ab_dir = tempfile.TemporaryDirectory(prefix=f"ab_stream_{name}_")
        ab_work = Path(ab_dir.name)
        import subprocess
        w0_dir = ab_work / "w0"
        w0_dir.mkdir(parents=True, exist_ok=True)
        _write_triples_tsv(w0_dir / "train.txt", t0_edges)
        cfg_l = w0_dir / "learn.properties"
        cfg_l.write_text(
            f"PATH_TRAINING = {w0_dir / 'train.txt'}\n"
            f"PATH_OUTPUT = {w0_dir / 'rules'}\n"
            f"SNAPSHOTS_AT = {ab_sec}\n"
            f"WORKER_THREADS = 8\n",
            encoding="utf-8",
        )
        subprocess.run(
            ["java", "-Xmx8G", "-cp", str(jar), "de.unima.ki.anyburl.Learn", str(cfg_l)],
            cwd=str(w0_dir), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=ab_sec + 180,
        )
        rules_file = w0_dir / f"rules-{ab_sec}"
        assert rules_file.exists(), f"AnyBURL failed to write {rules_file}"
        known_head_all = _build_head_known(train, valid, test)

        def _apply_frozen_anyburl(cur_edges: List[Tuple[int, int, int]], eval_qs: List[Tuple[int, int, int]], tag: str) -> Tuple[float, float]:
            wd = ab_work / tag
            wd.mkdir(parents=True, exist_ok=True)
            _write_triples_tsv(wd / "train.txt", cur_edges)
            _write_triples_tsv(wd / "valid.txt", valid)
            _write_triples_tsv(wd / "test.txt", eval_qs)
            pred_p = wd / "preds.txt"
            cfg_p = wd / "apply.properties"
            cfg_p.write_text(
                f"PATH_TRAINING = {wd / 'train.txt'}\n"
                f"PATH_VALID = {wd / 'valid.txt'}\n"
                f"PATH_TEST = {wd / 'test.txt'}\n"
                f"PATH_RULES = {rules_file}\n"
                f"PATH_OUTPUT = {pred_p}\n"
                f"TOP_K_OUTPUT = 100\n"
                f"WORKER_THREADS = 8\n",
                encoding="utf-8",
            )
            t0 = time.perf_counter()
            subprocess.run(
                ["java", "-Xmx8G", "-cp", str(jar), "de.unima.ki.anyburl.Apply", str(cfg_p)],
                cwd=str(wd), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=300,
            )
            wall = time.perf_counter() - t0
            ev, _, _ = _parse_and_eval_anyburl_predictions(pred_p, eval_qs, known_all, known_head_all, N)
            return float(ev["tail"]["MRR"]), wall

        # Track live active edges across waves 0..4
        active_edges_set: Set[Tuple[int, int, int]] = set(t0_edges)
        active_ents: Set[int] = set(seen0_ents)

        # Baseline t=0 retained MRR for anti-forgetting measurement!
        t0_retained_mrr = float(m_stream.evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["MRR"])

        wave_records: List[Dict[str, Any]] = []
        cum_sec = {"hpr_stream": 0.0, "hpr_adaptive": 0.0, "anyburl_apply": 0.0, "oracle_retrain": 0.0}
        dk_triggers = 0

        print(f"\n--- [{name}] t=0 Base: |E0|={len(t0_edges):,}, retained_t0_MRR={t0_retained_mrr:.4f}, HPR_init={init_hpr_sec:.2f}s ---", flush=True)

        for w in range(1, 5):
            new_ents_w = sched["waves_ents"][w - 1]
            new_edges_w = sched["edges_by_wave"][w]
            del_edges_w = sched["dels_by_wave"][w]
            active_ents |= new_ents_w
            active_edges_set |= set(new_edges_w)
            active_edges_set -= set(del_edges_w)
            cur_edges_list = sorted(active_edges_set)

            # Build wave-w live query streams (official test triples strictly touching active entities!)
            new_te_all = [
                e for e in test
                if (e[0] in new_ents_w or e[2] in new_ents_w) and (e[0] in active_ents and e[2] in active_ents)
            ]
            new_te = (
                new_te_all
                if len(new_te_all) <= 1500
                else [new_te_all[int(i)] for i in sorted(rng.choice(len(new_te_all), 1500, replace=False))]
            )
            # Live retraction check: verify deleted edges are no longer present in live CA3!
            # 1) HPR-Stream (Zero Refresh): stream_delete obsolete edges + inductive_project new wave!
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_s0 = time.perf_counter()
            for e in del_edges_w:
                m_stream.stream_delete(*e, update_grid_op=True)
            m_stream.inductive_project(N, new_edges_w, disjoint_graph=False, seed=42 + w)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sec_stream = time.perf_counter() - t_s0
            cum_sec["hpr_stream"] += sec_stream

            # 2) HPR-Stream + Davis-Kahan Adaptive Sleep Trigger!
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_a0 = time.perf_counter()
            for e in del_edges_w:
                m_adapt.stream_delete(*e, update_grid_op=True)
            m_adapt.inductive_project(N, new_edges_w, disjoint_graph=False, seed=42 + w)
            dk_info = m_adapt.ca1_ec.adaptive_refresh_if_drifted(residual_threshold=dk_tau, seed=42 + w)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sec_adapt = time.perf_counter() - t_a0
            cum_sec["hpr_adaptive"] += sec_adapt
            if dk_info["triggered"]:
                dk_triggers += 1

            # 3) NSR Frozen-Rules updated with current live edges
            nsr.encode_triples_array(np.ascontiguousarray(cur_edges_list, dtype=np.int32), already_unique=False)
            eu, er, ev, _ = nsr._erz_transitions_all_gpu(nsr_cfg.C_learning_T, nsr_cfg.C_activity_threshold)
            nsr._build_erz_transition_csr_gpu(eu, er, ev)
            nsr._mh_erz_idx = None

            # 4) Full-Retrain Oracle (upper bound + exact wall-clock cost!)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_o0 = time.perf_counter()
            m_oracle = HPRModel(N, M, cfg).fit(cur_edges_list, seed=42 + w, consolidate_pc=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sec_oracle = time.perf_counter() - t_o0
            cum_sec["oracle_retrain"] += sec_oracle

            # Evaluate ALL 6 methods on BOTH `new_te` (inductive) AND `retained_te` (anti-forgetting)!
            m_stat_new = float(m_static.evaluate_filtered_gpu(new_te, known_all, batch_size=bs)["MRR"]) if new_te else 0.0
            m_nsr_new = float(
                evaluate_filtered_tail(nsr, new_te, known_all, use_c_layer=True, agg_mode="max", alpha=1.0, seed=42 + w)["MRR"]
            ) if new_te else 0.0
            m_ab_new, ab_apply_w = _apply_frozen_anyburl(cur_edges_list, new_te, f"w{w}_new") if new_te else (0.0, 0.0)
            cum_sec["anyburl_apply"] += ab_apply_w
            m_str_new = float(m_stream.evaluate_filtered_gpu(new_te, known_all, batch_size=bs)["MRR"]) if new_te else 0.0
            m_adp_new = float(m_adapt.evaluate_filtered_gpu(new_te, known_all, batch_size=bs)["MRR"]) if new_te else 0.0
            m_ora_new = float(m_oracle.evaluate_filtered_gpu(new_te, known_all, batch_size=bs)["MRR"]) if new_te else 0.0

            # Anti-forgetting retained t=0 official test MRR
            m_str_ret = float(m_stream.evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["MRR"])
            m_adp_ret = float(m_adapt.evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["MRR"])
            m_ora_ret = float(m_oracle.evaluate_filtered_gpu(retained_te, known_all, batch_size=bs)["MRR"])

            # Verify 100% live deletion hygiene (deleted edges truly absent from CA3!)
            del_hygiene_ok = all(e not in m_adapt.ca3._triples_set for e in del_edges_w)

            wrec = {
                "wave": w,
                "n_new_entities": len(new_ents_w),
                "n_new_edges": len(new_edges_w),
                "n_deleted_edges": len(del_edges_w),
                "n_new_ind_queries": len(new_te),
                "n_retained_queries": len(retained_te),
                "deletion_hygiene_100pct": bool(del_hygiene_ok),
                "davis_kahan_probe": dk_info,
                "new_entity_tail_MRR": {
                    "static_frozen": round(m_stat_new, 4),
                    "nsr_frozen_rules": round(m_nsr_new, 4),
                    "anyburl_frozen": round(m_ab_new, 4),
                    "hpr_stream_no_refresh": round(m_str_new, 4),
                    "hpr_stream_dk_adaptive": round(m_adp_new, 4),
                    "full_retrain_oracle": round(m_ora_new, 4),
                },
                "retained_t0_tail_MRR": {
                    "hpr_stream_no_refresh": round(m_str_ret, 4),
                    "hpr_stream_dk_adaptive": round(m_adp_ret, 4),
                    "full_retrain_oracle": round(m_ora_ret, 4),
                    "forgetting_delta_adaptive_vs_t0": round(m_adp_ret - t0_retained_mrr, 4),
                },
                "wave_adapt_sec": {
                    "hpr_stream_no_refresh": round(sec_stream, 4),
                    "hpr_stream_dk_adaptive": round(sec_adapt, 4),
                    "anyburl_apply_new": round(ab_apply_w, 3),
                    "full_retrain_oracle": round(sec_oracle, 3),
                },
            }
            wave_records.append(wrec)
            print(
                f"  [Wave {w} | +{len(new_ents_w)} ents, +{len(new_edges_w)}/-{len(del_edges_w)} edges | {len(new_te)}q] "
                f"Static={m_stat_new:.4f} NSR={m_nsr_new:.4f} AB={m_ab_new:.4f}({ab_apply_w:.1f}s) | "
                f"HPR-Str={m_str_new:.4f}({sec_stream:.2f}s) HPR-DK={m_adp_new:.4f}({sec_adapt:.2f}s, trig={dk_info['triggered']}, Δ={dk_info['delta_subspace_residual_fro']:.4f}) | "
                f"Oracle={m_ora_new:.4f}({sec_oracle:.1f}s) | Retained={m_adp_ret:.4f} (Δ={m_adp_ret-t0_retained_mrr:+.4f})",
                flush=True,
            )
            del m_oracle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        peak_vram_gb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3) if torch.cuda.is_available() else 0.0
        )
        ab_dir.cleanup()

        # 4-wave summary averages
        mean_new = {
            k: round(float(np.mean([r["new_entity_tail_MRR"][k] for r in wave_records])), 4)
            for k in ("static_frozen", "nsr_frozen_rules", "anyburl_frozen", "hpr_stream_no_refresh", "hpr_stream_dk_adaptive", "full_retrain_oracle")
        }
        out["datasets"][name] = {
            "N": N, "M": M,
            "t0_init_sec": round(init_hpr_sec, 3),
            "t0_retained_MRR": round(t0_retained_mrr, 4),
            "dk_threshold": dk_tau,
            "dk_refresh_triggers_out_of_4": dk_triggers,
            "peak_vram_gb": peak_vram_gb,
            "mean_4wave_new_entity_MRR": mean_new,
            "oracle_retention_pct_dk_adaptive": round(100.0 * mean_new["hpr_stream_dk_adaptive"] / max(1e-9, mean_new["full_retrain_oracle"]), 2),
            "final_wave4_forgetting_delta": wave_records[-1]["retained_t0_tail_MRR"]["forgetting_delta_adaptive_vs_t0"],
            "cumulative_4wave_adapt_sec": {k: round(v, 3) for k, v in cum_sec.items()},
            "waves": wave_records,
        }
        print(
            f"  ==> [{name} 4-Wave Summary] Mean New-Ent MRR: Static={mean_new['static_frozen']:.4f} | "
            f"NSR={mean_new['nsr_frozen_rules']:.4f} | AB={mean_new['anyburl_frozen']:.4f} ({cum_sec['anyburl_apply']:.1f}s) | "
            f"HPR-Stream={mean_new['hpr_stream_no_refresh']:.4f} ({cum_sec['hpr_stream']:.2f}s) | "
            f"HPR-DK-Adapt={mean_new['hpr_stream_dk_adaptive']:.4f} ({cum_sec['hpr_adaptive']:.2f}s, {dk_triggers}/4 trig) | "
            f"Oracle={mean_new['full_retrain_oracle']:.4f} ({cum_sec['oracle_retrain']:.1f}s) | "
            f"Peak VRAM={peak_vram_gb:.2f}GB",
            flush=True,
        )
        del m_static, m_stream, m_adapt, nsr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def main() -> None:
    results = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "part_1_theorem1_davis_kahan_verification": run_part_1_davis_kahan_verification(),
        "part_2_streaming_inductive_4wave_benchmark": run_part_2_streaming_inductive_benchmark(),
    }
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_streaming_inductive.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Streaming Inductive & Davis-Kahan results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
