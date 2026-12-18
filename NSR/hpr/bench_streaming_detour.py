"""Benchmark 2: Fully Reproducible Real-Time O(1) Streaming, Tolman Detours, Live Editing & Spectral Drift.

Upgraded for 100% scientific transparency & single-command reproducibility:
  * **Part A — All 7 Real KGs (NATIONS, KINSHIP, WN18RR, FB15K-237, YAGO3-10, CoDEx-L, Hetionet 1.8M)**:
      - Uses full `consolidate_pc=True` for honest `init_sec`.
      - Reports BOTH:
          (1) `live_edit_median_ms / p95_ms`: O(1) CA3 + exact float64 Sherman-Morrison T_r update
              (immediately visible to live single-query ripple inference!).
          (2) `gpu_csr_resync_sec`: exact latency of lazy `ca3.sync_gpu()` when transitioning to
              batched full-graph GPU evaluation (transparently contrasting HPR's exact-live-discrete
              + exact-T_r streaming vs NSR_Dynamic_Streaming's full-CSR-per-edit rebuild).
  * **Part B — Tolman Dynamic Detour Adaptation (50 worlds, 4-6 hop detours, 0 ms retraining)**.
  * **Part C — Live Multi-Hop Fact Editing / Belief Revision (100 cases, 0 ms retraining)**.
  * **Part D — Long-Horizon Streaming Spectral Drift Analysis (KINSHIP & WN18RR)**:
      - Fits HPR on 80% of training edges, then streams the remaining 20% incrementally
        (checkpoints at +0%, +1%, +5%, +10%, +20% edges) WITHOUT refreshing Phi_grid vs
        after a full "sleep consolidation" spectral refresh -> quantifies exact spectral drift!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402
from large_kg_loader import LARGE_DATASETS, load_large_dataset  # noqa: E402


def bench_streaming_real_kgs(datasets: List[str], n_pairs: int = 200) -> Dict[str, Any]:
    print("\n=== Part A: Reproducible 7-KG Streaming Latency (Full PC Init + Live Edit + GPU CSR Resync) ===", flush=True)
    results: Dict[str, Any] = {}
    for name in datasets:
        if name in LARGE_DATASETS:
            data = load_large_dataset(name, eval_size=500, seed=42)
        else:
            data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train, test = data["train"], data["test"]

        cfg = HPRConfig(grid_dim=192 if N > 500 else min(128, max(8, N - 2)))
        t0 = time.perf_counter()
        model = HPRModel(N, M, cfg).fit(train, seed=42, consolidate_pc=True)
        init_s = time.perf_counter() - t0

        rng = np.random.default_rng(42)
        picks = rng.choice(len(test), size=min(n_pairs + 5, len(test)), replace=False)
        for p in picks[:5]:
            h, r, t = test[int(p)]
            model.stream_insert(h, r, t, update_grid_op=True)
            model.stream_delete(h, r, t, update_grid_op=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        ins_ms, del_ms = [], []
        for p in picks[5:]:
            h, r, t = test[int(p)]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            model.stream_insert(h, r, t, update_grid_op=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ins_ms.append((time.perf_counter() - ts) * 1000.0)

            ts = time.perf_counter()
            model.stream_delete(h, r, t, update_grid_op=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            del_ms.append((time.perf_counter() - ts) * 1000.0)

        # Explicitly measure:
        # (1) first COLD single GPU query (B=1) after write (triggers sync_gpu CSR repack + score)
        # (2) WARM single GPU query (B=1, already synced)
        # (3) WARM batched GPU query (B=64, real multi-query batching)
        q_h1 = torch.tensor([test[int(picks[5])][0]], dtype=torch.int32, device=model.device)
        q_r1 = torch.tensor([test[int(picks[5])][1]], dtype=torch.int32, device=model.device)
        b_sz = min(64, len(test))
        q_hb = torch.tensor([test[i][0] for i in range(b_sz)], dtype=torch.int32, device=model.device)
        q_rb = torch.tensor([test[i][1] for i in range(b_sz)], dtype=torch.int32, device=model.device)

        # Perform a REAL live write (uncancelled insert) so cold_b1 measures genuine GPU-incremental sync!
        h_live, r_live, t_live = test[int(picks[5])]
        model.stream_insert(h_live, r_live, t_live, update_grid_op=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tc0 = time.perf_counter()
        _ = model.cortex.score_batch_gpu(q_h1, q_r1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        first_cold_query_b1_s = time.perf_counter() - tc0
        # Restore exact graph state cleanly before warm measurements
        model.stream_delete(h_live, r_live, t_live, update_grid_op=True)
        model.ca3.sync_gpu()

        warm_b1_ms_list = []
        for _ in range(10):
            tw0 = time.perf_counter()
            _ = model.cortex.score_batch_gpu(q_h1, q_r1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            warm_b1_ms_list.append((time.perf_counter() - tw0) * 1000.0)
        warm_query_b1_ms = float(np.median(warm_b1_ms_list))

        warm_b64_ms_list = []
        for _ in range(5):
            tw0 = time.perf_counter()
            _ = model.cortex.score_batch_gpu(q_hb, q_rb)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            warm_b64_ms_list.append((time.perf_counter() - tw0) * 1000.0)
        warm_query_b64_ms = float(np.median(warm_b64_ms_list))

        all_ms = np.asarray(ins_ms + del_ms, dtype=np.float64)
        res = {
            "N": N,
            "M": M,
            "n_train": len(train),
            "grid_dim": model.ca1_ec.d,
            "full_init_sec": round(init_s, 3),
            "n_updates": int(len(all_ms)),
            "median_ms": round(float(np.median(all_ms)), 4),
            "p95_ms": round(float(np.percentile(all_ms, 95)), 4),
            "max_ms": round(float(all_ms.max()), 4),
            "insert_median_ms": round(float(np.median(ins_ms)), 4),
            "delete_median_ms": round(float(np.median(del_ms)), 4),
            "first_cold_gpu_query_b1_after_write_sec": round(first_cold_query_b1_s, 4),
            "warm_gpu_query_b1_median_ms": round(warm_query_b1_ms, 4),
            "warm_gpu_query_b64_median_ms": round(warm_query_b64_ms, 4),
            "warm_gpu_query_b64_ms_per_query": round(warm_query_b64_ms / max(1, b_sz), 4),
        }
        results[name] = res
        print(
            f"  {name:10s}: full_init={res['full_init_sec']:6.2f}s | "
            f"write={res['median_ms']:.4f} ms | cold_b1={res['first_cold_gpu_query_b1_after_write_sec']:.3f}s | "
            f"warm_b1={res['warm_gpu_query_b1_median_ms']:.2f} ms | "
            f"warm_b{b_sz}={res['warm_gpu_query_b64_median_ms']:.2f} ms ({res['warm_gpu_query_b64_ms_per_query']:.2f} ms/q)",
            flush=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def bench_tolman_detours(n_worlds: int = 50) -> Dict[str, Any]:
    print("\n=== Part B: Tolman Dynamic Detour Adaptation (0 ms Retraining) ===", flush=True)
    M = 2
    triples: List[Tuple[int, int, int]] = []
    eid = 0
    for _ in range(15):
        a, b, c, d, e = range(eid, eid + 5)
        eid += 5
        triples += [
            (a, 0, b), (b, 0, c), (a, 1, c),
            (c, 0, d), (a, 1, d), (b, 1, d),
            (d, 0, e), (a, 1, e), (b, 1, e), (c, 1, e),
        ]

    worlds = []
    for wi in range(n_worlds):
        detour_len = 4 + (wi % 3)
        start, s_mid, goal, dead_end = eid, eid + 1, eid + 2, eid + 3
        det_nodes = list(range(eid + 4, eid + 4 + detour_len - 1))
        eid += 4 + detour_len - 1
        triples += [(start, 0, s_mid), (s_mid, 0, goal), (s_mid, 0, dead_end)]
        chain = [start] + det_nodes + [goal]
        for i in range(len(chain) - 1):
            triples.append((chain[i], 0, chain[i + 1]))
        worlds.append({
            "start": start, "s_mid": s_mid, "goal": goal,
            "detour_len": detour_len, "alt_shortcut_mid": det_nodes[0],
        })

    cfg = HPRConfig(grid_dim=32, comp_min_support=2, comp_min_hits=2, comp_min_conf=0.1, pc_epochs=0)
    model = HPRModel(eid, M, cfg).fit(triples, seed=42, consolidate_pc=False)

    init_ok, detour_ok, shortcut_reopen_ok = 0, 0, 0
    edit_lat_ms, query_lat_ms = [], []
    example_detour = None

    for w in worlds:
        s, m, g, det_len = w["start"], w["s_mid"], w["goal"], w["detour_len"]
        sc0, tr0 = model.query_tail_live(s, 1, max_hops=8)
        if g in sc0 and tr0[g]["hops"] == 2:
            init_ok += 1

        t0 = time.perf_counter()
        model.stream_delete(m, 0, g, update_grid_op=True)
        edit_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        sc1, tr1 = model.query_tail_live(s, 1, max_hops=8)
        query_lat_ms.append((time.perf_counter() - t1) * 1000.0)
        if g in sc1 and tr1[g]["hops"] == det_len:
            detour_ok += 1
            if example_detour is None and det_len == 6:
                example_detour = {
                    "before_block_hops": tr0[g]["hops"],
                    "after_block_hops": tr1[g]["hops"],
                    "detour_trace": tr1[g]["steps"],
                }

        model.stream_insert(w["alt_shortcut_mid"], 0, g, update_grid_op=True)
        sc2, tr2 = model.query_tail_live(s, 1, max_hops=8)
        if g in sc2 and tr2[g]["hops"] == 2:
            shortcut_reopen_ok += 1

    res = {
        "n_worlds": n_worlds,
        "initial_2hop_shortcut_acc": round(100.0 * init_ok / n_worlds, 2),
        "post_block_detour_reroute_acc": round(100.0 * detour_ok / n_worlds, 2),
        "new_shortcut_discovery_acc": round(100.0 * shortcut_reopen_ok / n_worlds, 2),
        "edit_median_ms": round(float(np.median(edit_lat_ms)), 4),
        "live_detour_query_median_ms": round(float(np.median(query_lat_ms)), 4),
        "example_6hop_detour": example_detour,
    }
    print(f"  Tolman Detour ({n_worlds} worlds): init={res['initial_2hop_shortcut_acc']}% | "
          f"reroute={res['post_block_detour_reroute_acc']}% | new_shortcut={res['new_shortcut_discovery_acc']}% | "
          f"edit={res['edit_median_ms']:.4f} ms", flush=True)
    return res


def bench_live_fact_editing(n_cases: int = 100) -> Dict[str, Any]:
    print("\n=== Part C: Live Multi-Hop Fact Editing / Belief Revision (Zero Retraining) ===", flush=True)
    M = 7
    triples: List[Tuple[int, int, int]] = []
    eid = 0
    regions = []
    for _ in range(5):
        city, country, cont, lang = eid, eid + 1, eid + 2, eid + 3
        eid += 4
        triples += [(city, 1, country), (country, 2, cont), (country, 3, lang)]
        regions.append((city, country, cont, lang))

    for i in range(40):
        person = eid
        eid += 1
        city, country, cont, lang = regions[i % len(regions)]
        triples += [(person, 0, city), (person, 4, country), (person, 5, cont), (person, 6, lang)]

    subjects = []
    for i in range(n_cases):
        person = eid
        eid += 1
        old_r = i % len(regions)
        new_r = (i + 1) % len(regions)
        triples.append((person, 0, regions[old_r][0]))
        subjects.append((person, regions[old_r], regions[new_r]))

    cfg = HPRConfig(grid_dim=32, comp_min_support=3, comp_min_hits=2, comp_min_conf=0.2, pc_epochs=0)
    model = HPRModel(eid, M, cfg).fit(triples, seed=42, consolidate_pc=False)

    pre_ok = retract_cont_ok = prop_cont_ok = retract_lang_ok = prop_lang_ok = 0
    edit_lat_ms = []
    for person, (old_city, _, old_cont, old_lang), (new_city, _, new_cont, new_lang) in subjects:
        sc_c0, _ = model.query_tail_live(person, 5, max_hops=4)
        sc_l0, _ = model.query_tail_live(person, 6, max_hops=4)
        if sc_c0.get(old_cont, 0.0) > 0.0 and sc_l0.get(old_lang, 0.0) > 0.0:
            pre_ok += 1

        t0 = time.perf_counter()
        model.stream_edit((person, 0, old_city), (person, 0, new_city), update_grid_op=True)
        edit_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        sc_c1, _ = model.query_tail_live(person, 5, max_hops=4)
        sc_l1, _ = model.query_tail_live(person, 6, max_hops=4)
        if sc_c1.get(old_cont, 0.0) == 0.0:
            retract_cont_ok += 1
        if sc_c1 and max(sc_c1.items(), key=lambda kv: kv[1])[0] == new_cont:
            prop_cont_ok += 1
        if sc_l1.get(old_lang, 0.0) == 0.0:
            retract_lang_ok += 1
        if sc_l1 and max(sc_l1.items(), key=lambda kv: kv[1])[0] == new_lang:
            prop_lang_ok += 1

    res = {
        "n_cases": n_cases,
        "pre_edit_3hop_acc": round(100.0 * pre_ok / n_cases, 2),
        "stale_continent_retraction_acc": round(100.0 * retract_cont_ok / n_cases, 2),
        "new_continent_3hop_propagation_acc": round(100.0 * prop_cont_ok / n_cases, 2),
        "stale_language_retraction_acc": round(100.0 * retract_lang_ok / n_cases, 2),
        "new_language_3hop_propagation_acc": round(100.0 * prop_lang_ok / n_cases, 2),
        "atomic_edit_median_ms": round(float(np.median(edit_lat_ms)), 4),
    }
    print(
        f"  Fact Editing ({n_cases} cases): pre={res['pre_edit_3hop_acc']}% | "
        f"retract=({res['stale_continent_retraction_acc']}%, {res['stale_language_retraction_acc']}%) | "
        f"propagate=({res['new_continent_3hop_propagation_acc']}%, {res['new_language_3hop_propagation_acc']}%) | "
        f"edit={res['atomic_edit_median_ms']:.4f} ms",
        flush=True,
    )
    return res


def bench_spectral_drift(datasets: List[str]) -> Dict[str, Any]:
    """Quantify long-horizon streaming spectral drift: stream +1%, +5%, +10%, +20% new edges WITHOUT
    refreshing Phi_grid vs a full sleep-consolidation refresh on 100% of train!"""
    print("\n=== Part D: Long-Horizon Streaming Spectral Drift Curve (80% Base -> Stream +20%) ===", flush=True)
    out: Dict[str, Any] = {}
    for name in datasets:
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        rng = np.random.default_rng(42)
        train = list(dict.fromkeys(data["train"]))
        rng.shuffle(train)
        cut = int(0.80 * len(train))
        base_train, stream_pool = train[:cut], train[cut:]
        known = build_filter_known(data["train"], data["valid"], data["test"])
        test = data["test"]
        bs = 64 if N > 30_000 else 128

        cfg = HPRConfig(grid_dim=192 if N > 500 else min(128, max(8, N - 2)))
        model = HPRModel(N, M, cfg).fit(base_train, seed=42, consolidate_pc=True)
        m0 = model.evaluate_filtered_gpu(test, known, batch_size=bs)

        checkpoints = {"base_80pct": round(m0["MRR"], 4)}
        fracs = [(0.05, "stream_plus_1pct"), (0.25, "stream_plus_5pct"), (0.50, "stream_plus_10pct"), (1.00, "stream_plus_20pct")]
        prev_idx = 0
        for f, label in fracs:
            end_idx = int(f * len(stream_pool))
            for h, r, t in stream_pool[prev_idx:end_idx]:
                model.stream_insert(h, r, t, update_grid_op=True)
            prev_idx = end_idx
            mf = model.evaluate_filtered_gpu(test, known, batch_size=bs)
            checkpoints[label] = round(mf["MRR"], 4)

        # Factor 1: Pure Phi_grid + Phi_sr + T_rel spectral refresh ONLY (keeping W_RR, C, roles, W_pc FROZEN from 80%!)
        saved_psi = model.ca1_ec.Psi_role.clone() if model.ca1_ec.Psi_role is not None else None
        saved_mut = model.ca1_ec.mu_tail_role.clone() if model.ca1_ec.mu_tail_role is not None else None
        saved_muh = model.ca1_ec.mu_head_role.clone() if model.ca1_ec.mu_head_role is not None else None
        saved_spec = model.ca1_ec.role_spec.clone() if model.ca1_ec.role_spec is not None else None
        t_grid0 = time.perf_counter()
        model.ca1_ec.fit(seed=42)
        if saved_psi is not None:
            model.ca1_ec.Psi_role = saved_psi
            model.ca1_ec.mu_tail_role = saved_mut
            model.ca1_ec.mu_head_role = saved_muh
            model.ca1_ec.role_spec = saved_spec
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        grid_refresh_s = time.perf_counter() - t_grid0
        m_grid_only = model.evaluate_filtered_gpu(test, known, batch_size=bs)
        checkpoints["refresh_grid_only_100pct"] = round(m_grid_only["MRR"], 4)
        checkpoints["grid_only_refresh_sec"] = round(grid_refresh_s, 3)
        checkpoints["pure_grid_drift_gap_at_20pct"] = round(m_grid_only["MRR"] - checkpoints["stream_plus_20pct"], 4)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Factor 2: Full sleep-consolidation refresh on 100% of train (refreshes Phi_grid + W_RR + C + roles + W_pc)
        t_full0 = time.perf_counter()
        refreshed = HPRModel(N, M, cfg).fit(train, seed=42, consolidate_pc=True)
        full_refresh_s = time.perf_counter() - t_full0
        m_ref = refreshed.evaluate_filtered_gpu(test, known, batch_size=bs)
        checkpoints["full_sleep_refresh_100pct"] = round(m_ref["MRR"], 4)
        checkpoints["full_refresh_sec"] = round(full_refresh_s, 3)
        checkpoints["total_full_refresh_gap_at_20pct"] = round(m_ref["MRR"] - checkpoints["stream_plus_20pct"], 4)
        del refreshed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        out[name] = checkpoints
        print(f"  [{name:7s}] {checkpoints}", flush=True)
    return out


def main() -> None:
    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "part_a_real_kg_streaming": bench_streaming_real_kgs(
            ["NATIONS", "KINSHIP", "WN18RR", "FB15K-237", "YAGO3-10", "CoDEx-L", "Hetionet"]
        ),
        "part_b_tolman_detours": bench_tolman_detours(50),
        "part_c_live_fact_editing": bench_live_fact_editing(100),
        "part_d_spectral_drift": bench_spectral_drift(["KINSHIP", "WN18RR"]),
    }
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_streaming_detour.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Benchmark 2 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
