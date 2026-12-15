"""Comprehensive verification & benchmark suite for the GPU-resident NSR streaming engine.

Covers:
  1. Extra correctness tests (--extra-verify):
     - Empty-graph initialization -> incremental inserts/deletes vs from-scratch retrain
     - Mid-stream explicit compaction (compact()) invariance
     - Interleaved insert/query/delete/query on live Base+Delta GPU state
     - Extreme high-degree hub edits (deg up to 20,000) vs from-scratch retrain
     - Non-standard eta_Z < 1.0 regime (general locality + dynamic compacted-CSR fallback)
     - Optional exact incremental co-occurrence W_RR mode (wrr_mode="cooccurrence")
  2. Real KG benchmarks (--real-kgs): WN18RR, FB15K-237, CoDEx-L, Hetionet (1.8M edges)
     - GPU full retrain (encode + C_layer, and encode + W_RR + C_layer)
     - Streaming init, normal-edge p50/p95/mean/max, top-hub-edge p50/p95/max, compact(), peak VRAM
     - Post-update exactness check against from-scratch retrain on CoDEx-L and Hetionet
  3. Large synthetic benchmarks (--synthetic): 5M, 15M, 20M edges + hub degree sweep + scale crossover sweep.

Run on Colab GPU after compiling with `python NSR/build_cuda.py`:
    python NSR/benchmark_streaming_gpu.py --all
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
import NSR_Dynamic_Streaming as DS  # noqa: E402


def _sync() -> None:
    torch.cuda.synchronize()


def _peak_gb() -> float:
    _sync()
    return torch.cuda.max_memory_allocated() / (1024 ** 3)


def _reset_mem() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _rules_of(model) -> Dict[Tuple[int, int, int], float]:
    out: Dict[Tuple[int, int, int], float] = {}
    for rk, (ris, rjs, cfs) in model._rules_by_rk.items():
        for ri, rj, cf in zip(ris.tolist(), rjs.tolist(), cfs.tolist()):
            out[(int(rk), int(ri), int(rj))] = float(cf)
    return out


def _dict_max_diff(a: Dict[int, float], b: Dict[int, float]) -> float:
    return max((abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)), default=0.0)


def _assert_matches_retrain(
    stream: DS.NSRDynamicStreaming,
    label: str,
    queries: List[Tuple[int, int]],
    *,
    check_dense_hits: bool = True,
    ht_cap: int = 4096,
) -> None:
    cfg = copy.copy(stream.cfg)
    if check_dense_hits:
        cfg.C_dense_memory_limit_bytes = max(int(cfg.C_dense_memory_limit_bytes), 512 * 1024 * 1024)
    ref = DS._DynModel(stream.N, stream.M, cfg)
    ref.encode_triples_array(stream.triples_arr(), already_unique=True)
    if stream.learn_wrr and stream.wrr_mode == "oja":
        ref.learn_WRR_hebbian(seed=stream.seed)
    else:
        ref._sync_wrr_gpu()
    ref.learn_C_layer(seed=stream.seed, reset=True)
    _sync()

    sup_eq = bool(np.array_equal(stream.C_support, ref.C_support))
    hits_eq = bool(np.array_equal(stream.C_hits.to_dense(), ref.C_hit_count)) if (check_dense_hits and ref._use_dense_c) else True
    r_ref = _rules_of(ref)
    same_keys = set(stream.rules) == set(r_ref)
    conf_diff = max((abs(stream.rules[k] - r_ref[k]) for k in r_ref), default=0.0) if same_keys else float("inf")

    q_diff = 0.0
    if queries:
        got = stream.query_batch([h for h, _ in queries], [r for _, r in queries], use_WRR=False, use_C_layer=True, agg_mode="max", ht_cap=ht_cap)
        ref_q = ref.query_batch_faithful_gpu([h for h, _ in queries], [r for _, r in queries], use_WRR=False, use_C_layer=True, agg_mode="max", ht_cap=ht_cap)
        q_diff = max(_dict_max_diff(g, r) for g, r in zip(got, ref_q))

    ok = sup_eq and hits_eq and same_keys and conf_diff < 1e-6 and q_diff < 1e-5
    print(
        f"  [{'OK' if ok else 'FAIL'}] {label:<42s} |T|={len(stream.triples):,} "
        f"sup_eq={sup_eq} hits_eq={hits_eq} rules_eq={same_keys} ({len(r_ref):,}) "
        f"conf_diff={conf_diff:.1e} q_diff={q_diff:.1e}",
        flush=True,
    )
    assert ok, f"{label}: mismatch"
    del ref
    _reset_mem()


# ----------------------------------------------------------------------------
# 1. Extra correctness checks
# ----------------------------------------------------------------------------
def run_extra_verify() -> None:
    print("=" * 78)
    print("EXTRA VERIFICATION: empty init, compact(), interleaved query, hubs, eta_Z<1, cooc W_RR")
    print("=" * 78, flush=True)

    # 1a. Empty graph start + compact() + interleaved single queries
    rng = np.random.default_rng(101)
    n, m = 50, 4
    cfg = D.NSRConfig(
        T_thresh=0.0, C_hebbian_mode="running_mean", C_min_support=0, C_rule_threshold=0.0,
        C_dense_memory_limit_bytes=64 * 1024 * 1024, erz_arena_cap=1024, erz_batch_size=4096,
    )
    stream = DS.NSRDynamicStreaming(n, m, cfg, [], seed=42, compact_threshold=64)
    queries = [(int(rng.integers(0, n)), int(rng.integers(0, m))) for _ in range(25)]
    _assert_matches_retrain(stream, "empty graph init", queries)

    for step in range(80):
        h, t = int(rng.integers(0, n)), int(rng.integers(0, n))
        if rng.random() < 0.15:
            t = h
        r = int(rng.integers(0, m))
        stream.insert_fact(h, r, t)
        if step in (15, 45, 79):
            q0 = stream.query(queries[0][0], queries[0][1], use_WRR=False)
            assert isinstance(q0, dict)
    _assert_matches_retrain(stream, "empty->80 inserts (pre-compact)", queries)
    stream.compact()
    _assert_matches_retrain(stream, "after explicit compact()", queries)

    # Delete 30 triples + re-insert 10 of them (tests tombstone toggle + delta reuse)
    live = sorted(stream.triples)
    deleted = live[:30]
    for h, r, t in deleted:
        stream.delete_fact(h, r, t)
    _assert_matches_retrain(stream, "after 30 deletes post-compact", queries)
    for h, r, t in deleted[:10]:
        stream.insert_fact(h, r, t)
    _assert_matches_retrain(stream, "after 10 re-inserts of tombstoned base", queries)
    del stream

    # 1b. Extreme Hub Graph (deg 20,000 and 5,000)
    from verify_erz_kernels_exact import build_hub_graph
    nh, mh, hub_arr = build_hub_graph(seed=7)
    cfg_h = D.NSRConfig(
        T_thresh=0.2, C_hebbian_mode="running_mean", C_min_support=2, C_rule_threshold=0.1,
        C_dense_memory_limit_bytes=64 * 1024 * 1024, erz_arena_cap=1024, erz_batch_size=2048,
    )
    stream_h = DS.NSRDynamicStreaming(nh, mh, cfg_h, hub_arr, seed=42, learn_wrr=False)
    hub_queries = [(0, 0), (1, 1), (0, 1), (1, 0), (5, 2), (10, 0), (20, 1)]
    # Edit edges directly touching mega-hub entity 0 (deg 20,000) and entity 1 (deg 5,000)!
    hub_ops = [
        ("insert", 0, 0, 1),
        ("insert", 1, 1, 0),
        ("insert", 123, 0, 0),
        ("insert", 1, 1, 456),
        ("delete", 0, 0, 1),
        ("delete", 1, 1, 0),
    ]
    for op, hh, rr, tt in hub_ops:
        u = stream_h.insert_fact(hh, rr, tt) if op == "insert" else stream_h.delete_fact(hh, rr, tt)
        print(f"    hub op {op:6s} ({hh},{rr},{tt}): applied={u.applied} lat={u.latency_ms:.2f}ms "
              f"erz={u.erz_cells_rerun} trans={u.transitions_changed}", flush=True)
    _assert_matches_retrain(stream_h, "hub graph (deg 20k/5k) after hub ops", hub_queries, ht_cap=65536)
    del stream_h

    # 1c. Non-standard eta_Z = 0.5 < 1.0 (asymmetric ERZ graph + general locality + compacted-CSR fallback)
    cfg_sub = D.NSRConfig(
        eta_Z=0.5, T_thresh=0.0, C_hebbian_mode="running_mean", C_min_support=0, C_rule_threshold=0.0,
        C_dense_memory_limit_bytes=64 * 1024 * 1024, erz_arena_cap=512, erz_batch_size=256,
    )
    init_sub = [(int(rng.integers(0, 25)), int(rng.integers(0, 3)), int(rng.integers(0, 25))) for _ in range(55)]
    stream_sub = DS.NSRDynamicStreaming(25, 3, cfg_sub, init_sub, seed=42, learn_wrr=False)
    sub_q = [(int(rng.integers(0, 25)), int(rng.integers(0, 3))) for _ in range(15)]
    for _ in range(10):
        stream_sub.insert_fact(int(rng.integers(0, 25)), int(rng.integers(0, 3)), int(rng.integers(0, 25)))
    for h, r, t in sorted(stream_sub.triples)[:5]:
        stream_sub.delete_fact(h, r, t)
    sup_pre = stream_sub.C_support.copy()
    hits_pre = stream_sub.C_hits.to_dense().copy()
    rules_pre = dict(stream_sub.rules)
    got_sub = stream_sub.query_batch([h for h, _ in sub_q], [r for _, r in sub_q], use_WRR=False, use_C_layer=True, agg_mode="max")
    stream_sub.retrain()
    ref_sub = stream_sub.query_batch([h for h, _ in sub_q], [r for _, r in sub_q], use_WRR=False, use_C_layer=True, agg_mode="max")
    sup_eq_s = bool(np.array_equal(sup_pre, stream_sub.C_support))
    hits_eq_s = bool(np.array_equal(hits_pre, stream_sub.C_hits.to_dense()))
    rules_eq_s = (set(rules_pre) == set(stream_sub.rules))
    conf_diff_s = max((abs(rules_pre[k] - stream_sub.rules[k]) for k in rules_pre), default=0.0) if rules_eq_s else float("inf")
    q_diff_s = max(_dict_max_diff(g, r) for g, r in zip(got_sub, ref_sub))
    ok_sub = sup_eq_s and hits_eq_s and rules_eq_s and conf_diff_s == 0.0 and q_diff_s < 1e-5
    print(
        f"  [{'OK' if ok_sub else 'FAIL'}] non-standard eta_Z=0.5 (asymmetric)        |T|={len(stream_sub.triples):,} "
        f"sup_eq={sup_eq_s} hits_eq={hits_eq_s} rules_eq={rules_eq_s} ({len(rules_pre):,}) "
        f"conf_diff={conf_diff_s:.1e} q_diff={q_diff_s:.1e}",
        flush=True,
    )
    assert ok_sub, "non-standard eta_Z=0.5 mismatch"
    del stream_sub

    # 1d. Optional exact incremental co-occurrence W_RR mode
    cfg_c = D.NSRConfig(
        T_thresh=0.0, W_RR_normalize="none", C_hebbian_mode="running_mean",
        C_min_support=0, C_rule_threshold=0.0, C_dense_memory_limit_bytes=64 * 1024 * 1024,
    )
    init_c = [(int(rng.integers(0, 30)), int(rng.integers(0, 4)), int(rng.integers(0, 30))) for _ in range(90)]
    sc = DS.NSRDynamicStreaming(30, 4, cfg_c, init_c, seed=42, wrr_mode="cooccurrence")
    for _ in range(40):
        h, t = int(rng.integers(0, 30)), int(rng.integers(0, 30))
        if rng.random() < 0.25:
            t = h
        sc.insert_fact(h, int(rng.integers(0, 4)), t)
    for h, r, t in sorted(sc.triples)[:20]:
        sc.delete_fact(h, r, t)
    sc._sync_model_weights_for_query()
    w_stream = sc.model.W_RR.copy()
    sc.refresh_W_RR()
    w_ref = sc.model.W_RR.copy()
    w_diff = float(np.max(np.abs(w_stream - w_ref)))
    print(f"  [{'OK' if w_diff == 0.0 else 'FAIL'}] incremental co-occurrence W_RR max|diff|={w_diff:.1e}", flush=True)
    assert w_diff == 0.0
    del sc
    _reset_mem()
    print("ALL EXTRA VERIFICATION CHECKS PASSED!\n", flush=True)


# ----------------------------------------------------------------------------
# 2. Real KG Benchmarks (WN18RR, FB15K-237, CoDEx-L, Hetionet)
# ----------------------------------------------------------------------------
REAL_KG_CONFIGS: Dict[str, Dict[str, Any]] = {
    "WN18RR": dict(T_thresh=0.12, W_RR_sigmoid_k=0.90, C_hebbian_mode="running_mean", C_min_support=2,
                   C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=1024, erz_batch_size=4096),
    "FB15K-237": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean", C_min_support=2,
                      C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=2048),
    "CoDEx-L": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean", C_min_support=2,
                    C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=1024),
    "Hetionet": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean", C_min_support=2,
                     C_rule_threshold=0.1, C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=1024),
}


def _load_kg(name: str) -> Dict[str, Any]:
    if name in ("WN18RR", "FB15K-237"):
        from evaluate import load_dataset
        return load_dataset(name, ROOT / "KINSHIP_1990")
    from large_kg_loader import load_large_dataset
    return load_large_dataset(name, eval_size=2000, seed=42)


def bench_real_kg(name: str, n_normal: int = 100, n_hub: int = 20, verify_exact: bool = True) -> Dict[str, Any]:
    print(f"\n=== Real KG Benchmark: {name} ===", flush=True)
    data = _load_kg(name)
    N, M = int(data["N"]), int(data["M"])
    train_arr = np.ascontiguousarray(data["train"], dtype=np.int32)
    test_pool = data.get("filter_splits", {}).get("test", data["test"])
    cfg_kw = REAL_KG_CONFIGS[name]
    print(f"  N={N:,}, M={M:,} (K={2*M}), |train|={len(train_arr):,}", flush=True)

    # A. Baseline GPU Full Retrain (NSR_Dynamic_Scalable)
    _reset_mem()
    m = D.NSRDynamicERZC(N, M, D.NSRConfig(**cfg_kw))
    t0 = time.perf_counter()
    m.encode_triples_array(train_arr, already_unique=False)
    _sync()
    t_enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    m.learn_WRR_hebbian(seed=42)
    _sync()
    t_wrr = time.perf_counter() - t0

    t0 = time.perf_counter()
    m.learn_C_layer(seed=42, reset=True)
    _sync()
    t_c = time.perf_counter() - t0
    peak_retrain_gb = _peak_gb()
    retrain_enc_c_ms = (t_enc + t_c) * 1e3
    retrain_full_ms = (t_enc + t_wrr + t_c) * 1e3
    print(
        f"  [Full Retrain] encode={t_enc*1e3:.1f}ms, W_RR={t_wrr*1e3:.1f}ms, C_layer={t_c*1e3:.1f}ms | "
        f"enc+C={retrain_enc_c_ms:.1f}ms, total={retrain_full_ms:.1f}ms | peak VRAM={peak_retrain_gb:.2f} GB",
        flush=True,
    )
    del m

    # B. New GPU-Resident Incremental Streaming Engine
    _reset_mem()
    t0 = time.perf_counter()
    stream = DS.NSRDynamicStreaming(N, M, D.NSRConfig(**cfg_kw), train_arr, seed=42)
    _sync()
    t_init = time.perf_counter() - t0
    peak_init_gb = _peak_gb()

    # Compute entity degrees in train_arr to pick top-hub entities
    deg = np.bincount(train_arr[:, 0], minlength=N) + np.bincount(train_arr[:, 2], minlength=N)
    top_hubs = np.argsort(deg)[-10:][::-1]
    max_deg = int(deg[top_hubs[0]])
    top10_deg_min = int(deg[top_hubs[-1]])

    rng = np.random.default_rng(42)
    # Pick held-out non-training triples for normal updates
    cand_normal: List[Triple] = []
    perm = rng.permutation(len(test_pool))
    for idx in perm:
        h, r, t = test_pool[int(idx)]
        if not stream.has_triple(int(h), int(r), int(t)):
            cand_normal.append((int(h), int(r), int(t)))
            if len(cand_normal) >= n_normal + 5:
                break

    # Warmup 5 insert+delete pairs (not timed)
    for h, r, t in cand_normal[:5]:
        stream.insert_fact(h, r, t)
        stream.delete_fact(h, r, t)
    _sync()

    # Time normal single-fact updates (insert + delete)
    torch.cuda.reset_peak_memory_stats()
    lat_ins: List[float] = []
    lat_del: List[float] = []
    for h, r, t in cand_normal[5 : 5 + n_normal]:
        t0 = time.perf_counter()
        u1 = stream.insert_fact(h, r, t)
        _sync()
        lat_ins.append((time.perf_counter() - t0) * 1e3)
        assert u1.applied
        t0 = time.perf_counter()
        u2 = stream.delete_fact(h, r, t)
        _sync()
        lat_del.append((time.perf_counter() - t0) * 1e3)
        assert u2.applied
    lat_norm = np.asarray(lat_ins + lat_del, dtype=np.float64)

    # Time TOP-HUB single-fact updates (connecting top-10 highest-degree hubs to random & other top hubs!)
    cand_hub: List[Triple] = []
    for i in range(n_hub * 4):
        hub_e = int(top_hubs[i % len(top_hubs)])
        # Half hub-to-normal, half hub-to-hub (worst case!)
        other_e = int(top_hubs[(i + 1) % len(top_hubs)]) if (i % 2 == 1) else int(rng.integers(0, N))
        if other_e == hub_e:
            continue
        r = int(rng.integers(0, M))
        h, t = (hub_e, other_e) if (i % 2 == 0) else (other_e, hub_e)
        if not stream.has_triple(h, r, t):
            cand_hub.append((h, r, t))
            if len(cand_hub) >= n_hub:
                break

    lat_hub_all: List[float] = []
    lat_hub_2hub: List[float] = []
    for idx_h, (h, r, t) in enumerate(cand_hub):
        t0 = time.perf_counter()
        stream.insert_fact(h, r, t)
        _sync()
        dt_i = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        stream.delete_fact(h, r, t)
        _sync()
        dt_d = (time.perf_counter() - t0) * 1e3
        lat_hub_all.extend([dt_i, dt_d])
        if deg[h] >= top10_deg_min and deg[t] >= top10_deg_min:
            lat_hub_2hub.extend([dt_i, dt_d])

    lat_hub_arr = np.asarray(lat_hub_all, dtype=np.float64)
    lat_h2h_arr = np.asarray(lat_hub_2hub, dtype=np.float64) if lat_hub_2hub else lat_hub_arr
    peak_upd_gb = _peak_gb()
    peak_gb = max(peak_init_gb, peak_upd_gb)

    # Measure compact() time
    t_comp_ms = stream.compact() * 1e3

    # Spot-check exactness vs from-scratch retrain after 10 inserts + 5 deletes (even on CoDEx-L & Hetionet!)
    exact_ok = True
    if verify_exact:
        for h, r, t in cand_normal[5:15]:
            stream.insert_fact(h, r, t)
        for h, r, t in cand_normal[5:10]:
            stream.delete_fact(h, r, t)
        qs = [(int(h), int(r)) for h, r, _ in test_pool[:50]]
        _assert_matches_retrain(
            stream, f"{name} post-stream spot-check", qs,
            check_dense_hits=(M <= 80),
            ht_cap=32768 if name in ("CoDEx-L", "Hetionet") else 8192,
        )

    res = {
        "dataset": name,
        "N": N,
        "M": M,
        "edges": int(len(train_arr)),
        "max_entity_degree": max_deg,
        "top10_hub_deg_min": top10_deg_min,
        "retrain_encode_s": t_enc,
        "retrain_wrr_s": t_wrr,
        "retrain_c_layer_s": t_c,
        "retrain_enc_c_ms": retrain_enc_c_ms,
        "retrain_full_ms": retrain_full_ms,
        "retrain_peak_gb": peak_retrain_gb,
        "stream_init_s": t_init,
        "stream_peak_gb": peak_gb,
        "normal_n": int(len(lat_norm)),
        "normal_p50_ms": float(np.median(lat_norm)),
        "normal_p95_ms": float(np.percentile(lat_norm, 95)),
        "normal_mean_ms": float(lat_norm.mean()),
        "normal_max_ms": float(lat_norm.max()),
        "hub_n": int(len(lat_hub_arr)),
        "hub_p50_ms": float(np.median(lat_hub_arr)),
        "hub_p95_ms": float(np.percentile(lat_hub_arr, 95)),
        "hub_max_ms": float(lat_hub_arr.max()),
        "hub2hub_p50_ms": float(np.median(lat_h2h_arr)),
        "hub2hub_max_ms": float(lat_h2h_arr.max()),
        "compact_ms": t_comp_ms,
        "speedup_vs_retrain_enc_c": retrain_enc_c_ms / max(float(np.median(lat_norm)), 1e-6),
        "speedup_vs_retrain_full": retrain_full_ms / max(float(np.median(lat_norm)), 1e-6),
        "exact_spotcheck": exact_ok,
    }
    print(
        f"  [Streaming] init={t_init:.2f}s | normal p50={res['normal_p50_ms']:.2f}ms "
        f"p95={res['normal_p95_ms']:.2f}ms max={res['normal_max_ms']:.2f}ms | "
        f"hub(deg<={max_deg:,}) p50={res['hub_p50_ms']:.2f}ms p95={res['hub_p95_ms']:.2f}ms "
        f"hub2hub_p50={res['hub2hub_p50_ms']:.2f}ms | compact={t_comp_ms:.1f}ms | "
        f"peak VRAM={peak_gb:.2f} GB | vs retrain(enc+C)={res['speedup_vs_retrain_enc_c']:.1f}x",
        flush=True,
    )
    del stream
    _reset_mem()
    return res


# ----------------------------------------------------------------------------
# 3. Synthetic Large-Scale Benchmarks (5M / 15M / 20M) & Crossover Sweeps
# ----------------------------------------------------------------------------
def _gen_synthetic(N: int, M: int, E_bg: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    from stress_test_dynamic_15m_20m import generate
    return generate(N, M, E_bg, seed=seed)


def bench_synthetic_scale(label: str, N: int, M: int, E_bg: int, n_updates: int = 50, hub_deg: int = 10_000) -> Dict[str, Any]:
    print(f"\n=== Synthetic Scale {label}: N={N:,}, M={M}, target_edges~{E_bg + 61_500:,} ===", flush=True)
    _reset_mem()
    train, test_q = _gen_synthetic(N, M, E_bg, seed=42)
    # Inject ONE known hub entity (entity 0) with hub_deg edges so we can test mega-hub streaming at scale!
    rng = np.random.default_rng(123)
    if hub_deg > 0 and N > hub_deg + 10:
        hub_tails = rng.choice(np.arange(1, N, dtype=np.int32), size=hub_deg, replace=False)
        hub_rels = rng.integers(5, M, size=hub_deg, dtype=np.int32)
        hub_edges = np.stack([np.zeros(hub_deg, dtype=np.int32), hub_rels, hub_tails], axis=1)
        train = np.concatenate([train, hub_edges], axis=0)

    n_edges = int(len(train))
    cfg = D.NSRConfig(
        T_thresh=0.2, C_hebbian_mode="running_mean", C_min_support=10, C_rule_threshold=0.5,
        C_dense_memory_limit_bytes=1, erz_arena_cap=512, erz_batch_size=8192,
    )

    # A. GPU Full Retrain (encode + learn_C_layer)
    _reset_mem()
    m = D.NSRDynamicERZC(N, M, cfg)
    t0 = time.perf_counter()
    m.encode_triples_array(train, already_unique=False)
    _sync()
    t_enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    m.learn_C_layer(seed=42, reset=True)
    _sync()
    t_c = time.perf_counter() - t0
    peak_retrain_gb = _peak_gb()
    retrain_ms = (t_enc + t_c) * 1e3
    print(
        f"  [Full Retrain] |T|={n_edges:,} | encode={t_enc*1e3:.1f}ms + C_layer={t_c*1e3:.1f}ms "
        f"= {retrain_ms:.1f}ms | peak VRAM={peak_retrain_gb:.2f} GB",
        flush=True,
    )
    del m

    # B. Streaming Engine (learn_wrr=False, matching stress_test_dynamic_15m_20m.py)
    _reset_mem()
    t0 = time.perf_counter()
    stream = DS.NSRDynamicStreaming(N, M, cfg, train, seed=42, learn_wrr=False)
    _sync()
    t_init = time.perf_counter() - t0
    peak_init_gb = _peak_gb()

    # Warmup 5 updates
    for _ in range(5):
        h, t = int(rng.integers(10, N)), int(rng.integers(10, N))
        if h != t and not stream.has_triple(h, 5, t):
            stream.insert_fact(h, 5, t)
            stream.delete_fact(h, 5, t)
    _sync()

    # Normal edge updates
    torch.cuda.reset_peak_memory_stats()
    lat_norm_l: List[float] = []
    done = 0
    while done < n_updates:
        h, t = int(rng.integers(10, N)), int(rng.integers(10, N))
        r = int(rng.integers(0, M))
        if h == t or stream.has_triple(h, r, t):
            continue
        t0 = time.perf_counter()
        stream.insert_fact(h, r, t)
        _sync()
        lat_norm_l.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        stream.delete_fact(h, r, t)
        _sync()
        lat_norm_l.append((time.perf_counter() - t0) * 1e3)
        done += 1
    lat_norm = np.asarray(lat_norm_l, dtype=np.float64)

    # Mega-hub entity 0 updates (deg ~ hub_deg)
    lat_hub_l: List[float] = []
    done_h = 0
    while done_h < 10:
        t = int(rng.integers(10, N))
        r = int(rng.integers(5, M))
        if stream.has_triple(0, r, t):
            continue
        t0 = time.perf_counter()
        stream.insert_fact(0, r, t)
        _sync()
        lat_hub_l.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        stream.delete_fact(0, r, t)
        _sync()
        lat_hub_l.append((time.perf_counter() - t0) * 1e3)
        done_h += 1
    lat_hub = np.asarray(lat_hub_l, dtype=np.float64)
    peak_gb = max(peak_init_gb, _peak_gb())

    # Verify live query Hits@1 on held-out planted 2-hop queries!
    dicts = stream.query_batch(
        test_q[:, 0].tolist(), test_q[:, 1].tolist(),
        use_WRR=False, use_C_layer=True, agg_mode="max", ht_cap=1024,
    )
    h1 = 100.0 * float(np.mean([
        (max(d.items(), key=lambda kv: kv[1])[0] == int(t)) if d else False
        for d, (_, _, t) in zip(dicts, test_q)
    ]))

    t_comp_ms = stream.compact() * 1e3
    res = {
        "scale": label,
        "N": N,
        "M": M,
        "edges": n_edges,
        "injected_hub_deg": hub_deg,
        "retrain_encode_ms": t_enc * 1e3,
        "retrain_c_layer_ms": t_c * 1e3,
        "retrain_total_ms": retrain_ms,
        "retrain_peak_gb": peak_retrain_gb,
        "stream_init_s": t_init,
        "stream_peak_gb": peak_gb,
        "normal_p50_ms": float(np.median(lat_norm)),
        "normal_p95_ms": float(np.percentile(lat_norm, 95)),
        "normal_mean_ms": float(lat_norm.mean()),
        "normal_max_ms": float(lat_norm.max()),
        "hub_p50_ms": float(np.median(lat_hub)),
        "hub_p95_ms": float(np.percentile(lat_hub, 95)),
        "hub_max_ms": float(lat_hub.max()),
        "compact_ms": t_comp_ms,
        "heldout_hits1": h1,
        "speedup_vs_retrain": retrain_ms / max(float(np.median(lat_norm)), 1e-6),
        "breakeven_batch_ops": retrain_ms / max(float(lat_norm.mean()), 1e-6),
    }
    print(
        f"  [Streaming] init={t_init:.2f}s | normal p50={res['normal_p50_ms']:.2f}ms "
        f"p95={res['normal_p95_ms']:.2f}ms | hub(deg={hub_deg:,}) p50={res['hub_p50_ms']:.2f}ms "
        f"max={res['hub_max_ms']:.2f}ms | compact={t_comp_ms:.1f}ms | peak VRAM={peak_gb:.2f} GB | "
        f"Hits@1={h1:.1f}% | vs retrain={res['speedup_vs_retrain']:.1f}x "
        f"(breakeven B*={res['breakeven_batch_ops']:.0f} ops)",
        flush=True,
    )
    assert h1 > 90.0, f"Scale {label}: held-out Hits@1 dropped to {h1:.1f}%"
    del stream, train, test_q, dicts
    _reset_mem()
    return res


def run_crossover_sweep() -> Dict[str, Any]:
    """Measure exact scale & hub-degree crossover curves vs GPU full retrain."""
    print("\n" + "=" * 78)
    print("CROSSOVER SWEEP: Graph Size (10K -> 2M) & Hub Degree (10 -> 50K)")
    print("=" * 78, flush=True)
    scale_curve = []
    for label, N, E in [
        ("200", 100, 200),
        ("1K", 500, 1_000),
        ("5K", 2_000, 5_000),
        ("10K", 5_000, 10_000),
        ("50K", 20_000, 50_000),
        ("200K", 50_000, 200_000),
        ("1M", 250_000, 1_000_000),
    ]:
        rng = np.random.default_rng(77)
        M = 10 if E < 1_000 else 50
        h = rng.integers(0, N, size=E, dtype=np.int32)
        t = rng.integers(0, N, size=E, dtype=np.int32)
        r = rng.integers(0, M, size=E, dtype=np.int32)
        keep = h != t
        arr = np.stack([h[keep], r[keep], t[keep]], axis=1)
        cfg = D.NSRConfig(
            T_thresh=0.2, C_hebbian_mode="running_mean", C_min_support=2, C_rule_threshold=0.1,
            C_dense_memory_limit_bytes=1, erz_arena_cap=512, erz_batch_size=8192,
        )
        retrain_runs = []
        for _r in range(3):
            _reset_mem()
            m = D.NSRDynamicERZC(N, M, cfg)
            t0 = time.perf_counter()
            m.encode_triples_array(arr, already_unique=False)
            m.learn_C_layer(seed=42, reset=True)
            _sync()
            retrain_runs.append((time.perf_counter() - t0) * 1e3)
            del m
        retrain_ms = float(np.median(retrain_runs))

        _reset_mem()
        t0 = time.perf_counter()
        st = DS.NSRDynamicStreaming(N, M, cfg, arr, seed=42, learn_wrr=False)
        _sync()
        init_ms = (time.perf_counter() - t0) * 1e3
        lats = []
        for _ in range(30):
            hh, tt, rr = int(rng.integers(0, N)), int(rng.integers(0, N)), int(rng.integers(0, M))
            if hh == tt or st.has_triple(hh, rr, tt):
                continue
            t0 = time.perf_counter()
            st.insert_fact(hh, rr, tt)
            _sync()
            lats.append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            st.delete_fact(hh, rr, tt)
            _sync()
            lats.append((time.perf_counter() - t0) * 1e3)
        la = np.asarray(lats)
        row = {
            "label": label, "N": N, "M": M, "edges": int(len(arr)),
            "retrain_ms": retrain_ms, "init_ms": init_ms,
            "inc_p50_ms": float(np.median(la)), "inc_p95_ms": float(np.percentile(la, 95)),
            "speedup": retrain_ms / max(float(np.median(la)), 1e-6),
        }
        print(f"  [Scale {label:>4s}] retrain={retrain_ms:7.2f}ms | inc p50={row['inc_p50_ms']:.2f}ms "
              f"p95={row['inc_p95_ms']:.2f}ms | speedup={row['speedup']:6.1f}x", flush=True)
        scale_curve.append(row)
        del st
        _reset_mem()

    # Hub-degree sweep on a fixed 500K-edge graph (N=100K, M=25): hub-to-normal AND hub-to-hub!
    hub_curve = []
    N_h, M_h, E_base = 100_000, 25, 450_000
    rng = np.random.default_rng(99)
    bh = rng.integers(2, N_h, size=E_base, dtype=np.int32)
    bt = rng.integers(2, N_h, size=E_base, dtype=np.int32)
    br = rng.integers(0, M_h, size=E_base, dtype=np.int32)
    base_arr = np.stack([bh[bh != bt], br[bh != bt], bt[bh != bt]], axis=1)
    cfg_h = D.NSRConfig(
        T_thresh=0.2, C_hebbian_mode="running_mean", C_min_support=2, C_rule_threshold=0.1,
        C_dense_memory_limit_bytes=1, erz_arena_cap=2048, erz_batch_size=4096,
    )
    for d in (10, 100, 1_000, 5_000, 10_000, 50_000, 80_000):
        # Entity 0 has degree d, Entity 1 has degree d (both concentrated under relation 0 for worst-case ERZ + triangle!)
        nbrs0 = rng.choice(np.arange(2, N_h, dtype=np.int32), size=d, replace=False)
        nbrs1 = rng.choice(np.arange(2, N_h, dtype=np.int32), size=d, replace=False)
        e0 = np.stack([np.zeros(d, dtype=np.int32), np.zeros(d, dtype=np.int32), nbrs0], axis=1)
        e1 = np.stack([np.ones(d, dtype=np.int32), np.zeros(d, dtype=np.int32), nbrs1], axis=1)
        arr = np.concatenate([base_arr, e0, e1], axis=0)
        retrain_runs = []
        for _r in range(3):
            _reset_mem()
            m = D.NSRDynamicERZC(N_h, M_h, cfg_h)
            t0 = time.perf_counter()
            m.encode_triples_array(arr, already_unique=False)
            m.learn_C_layer(seed=42, reset=True)
            _sync()
            retrain_runs.append((time.perf_counter() - t0) * 1e3)
            del m
        retrain_ms = float(np.median(retrain_runs))

        _reset_mem()
        st = DS.NSRDynamicStreaming(N_h, M_h, cfg_h, arr, seed=42, learn_wrr=False)
        # Warmup
        st.insert_fact(0, 1, 2)
        st.delete_fact(0, 1, 2)
        _sync()

        # Hub(deg=d) <-> Normal(deg~10)
        lat_hn = []
        done_hn = 0
        cand_u = 10
        while done_hn < 10 and cand_u < N_h:
            if not st.has_triple(0, 0, cand_u):
                t0 = time.perf_counter()
                u_i = st.insert_fact(0, 0, cand_u)
                _sync()
                lat_hn.append((time.perf_counter() - t0) * 1e3)
                assert u_i.applied
                t0 = time.perf_counter()
                u_d = st.delete_fact(0, 0, cand_u)
                _sync()
                lat_hn.append((time.perf_counter() - t0) * 1e3)
                assert u_d.applied
                done_hn += 1
            cand_u += 1
        # Hub(deg=d) <-> Hub(deg=d) worst case (both endpoints have deg=d on the SAME relation 0!)
        lat_hh = []
        for k in range(5):
            r_test = 0 if k < 3 else (1 + k)
            if st.has_triple(0, r_test, 1):
                continue
            t0 = time.perf_counter()
            u_i = st.insert_fact(0, r_test, 1)
            _sync()
            lat_hh.append((time.perf_counter() - t0) * 1e3)
            assert u_i.applied
            t0 = time.perf_counter()
            u_d = st.delete_fact(0, r_test, 1)
            _sync()
            lat_hh.append((time.perf_counter() - t0) * 1e3)
            assert u_d.applied

        row = {
            "hub_deg": d,
            "edges": int(len(arr)),
            "retrain_ms": retrain_ms,
            "hub_normal_p50_ms": float(np.median(lat_hn)),
            "hub_normal_max_ms": float(np.max(lat_hn)),
            "hub_hub_p50_ms": float(np.median(lat_hh)),
            "hub_hub_max_ms": float(np.max(lat_hh)),
        }
        print(
            f"  [Hub deg={d:6,d}] retrain={retrain_ms:6.1f}ms | hub-normal p50={row['hub_normal_p50_ms']:5.2f}ms | "
            f"hub-hub p50={row['hub_hub_p50_ms']:5.2f}ms max={row['hub_hub_max_ms']:5.2f}ms",
            flush=True,
        )
        hub_curve.append(row)
        del st
        _reset_mem()

    # Empirical batch-size crossover sweep on Hetionet (1.8M edges) vs 1 GPU full retrain
    batch_curve = []
    het = _load_kg("Hetionet")
    het_train = np.ascontiguousarray(het["train"], dtype=np.int32)
    het_test = het.get("filter_splits", {}).get("test", het["test"])
    het_cfg = D.NSRConfig(**REAL_KG_CONFIGS["Hetionet"])
    _reset_mem()
    mh = D.NSRDynamicERZC(int(het["N"]), int(het["M"]), het_cfg)
    t0 = time.perf_counter()
    mh.encode_triples_array(het_train, already_unique=False)
    mh.learn_C_layer(seed=42, reset=True)
    _sync()
    het_retrain_enc_c_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    mh.learn_WRR_hebbian(seed=42)
    _sync()
    het_retrain_full_ms = het_retrain_enc_c_ms + (time.perf_counter() - t0) * 1e3
    del mh
    _reset_mem()
    sth = DS.NSRDynamicStreaming(int(het["N"]), int(het["M"]), het_cfg, het_train, seed=42)
    cand_b: List[Triple] = []
    for h, r, t in het_test:
        if not sth.has_triple(int(h), int(r), int(t)):
            cand_b.append((int(h), int(r), int(t)))
            if len(cand_b) >= 510:
                break
    # Warmup
    sth.insert_fact(*cand_b[0]); sth.delete_fact(*cand_b[0]); _sync()
    for B_sz in (1, 10, 50, 100, 250, 500):
        ops_ins = [("insert", h, r, t) for h, r, t in cand_b[:B_sz]]
        t0 = time.perf_counter()
        sth.apply_batch(ops_ins)
        _sync()
        dt_ms = (time.perf_counter() - t0) * 1e3
        # Restore state
        sth.apply_batch([("delete", h, r, t) for h, r, t in cand_b[:B_sz]])
        _sync()
        row_b = {
            "dataset": "Hetionet",
            "batch_size": B_sz,
            "stream_batch_ms": dt_ms,
            "retrain_enc_c_ms": het_retrain_enc_c_ms,
            "retrain_full_ms": het_retrain_full_ms,
            "speedup_vs_enc_c": het_retrain_enc_c_ms / max(dt_ms, 1e-6),
            "speedup_vs_full": het_retrain_full_ms / max(dt_ms, 1e-6),
        }
        print(
            f"  [Hetionet Batch B={B_sz:3d}] stream={dt_ms:7.1f}ms | retrain(enc+C)={het_retrain_enc_c_ms:5.1f}ms "
            f"({row_b['speedup_vs_enc_c']:5.2f}x) | retrain(full)={het_retrain_full_ms:5.1f}ms ({row_b['speedup_vs_full']:5.2f}x)",
            flush=True,
        )
        batch_curve.append(row_b)
    del sth, het, het_train
    _reset_mem()

    return {"scale_curve": scale_curve, "hub_curve": hub_curve, "hetionet_batch_curve": batch_curve}


def _warmup_cuda() -> None:
    """Eliminate one-time CUDA/PyTorch/cuSPARSE context initialization overhead before timed runs."""
    rng = np.random.default_rng(0)
    arr = np.stack([
        rng.integers(0, 100, size=200, dtype=np.int32),
        rng.integers(0, 5, size=200, dtype=np.int32),
        rng.integers(0, 100, size=200, dtype=np.int32),
    ], axis=1)
    arr = arr[arr[:, 0] != arr[:, 2]]
    cfg = D.NSRConfig(T_thresh=0.2, C_hebbian_mode="running_mean", C_min_support=2, C_rule_threshold=0.1)
    m = D.NSRDynamicERZC(100, 5, cfg)
    m.encode_triples_array(arr, already_unique=False)
    m.learn_WRR_hebbian(seed=0)
    m.learn_C_layer(seed=0, reset=True)
    st = DS.NSRDynamicStreaming(100, 5, cfg, arr, seed=0)
    st.insert_fact(0, 0, 1)
    st.delete_fact(0, 0, 1)
    _sync()
    del m, st
    _reset_mem()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--extra-verify", action="store_true")
    ap.add_argument("--real-kgs", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--crossover", action="store_true")
    ap.add_argument("--output", type=Path, default=ROOT / "NSR" / "Results" / "streaming_gpu_benchmark.json")
    args = ap.parse_args()

    if not any((args.all, args.extra_verify, args.real_kgs, args.synthetic, args.crossover)):
        args.all = True

    gpu_name = torch.cuda.get_device_name(0)
    gpu_cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {gpu_name} (sm_{gpu_cap[0]}{gpu_cap[1]}), torch={torch.__version__}, cuda={torch.version.cuda}", flush=True)
    _warmup_cuda()

    results: Dict[str, Any] = {
        "gpu_name": gpu_name,
        "compute_cap": f"sm_{gpu_cap[0]}{gpu_cap[1]}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }

    if args.all or args.extra_verify:
        run_extra_verify()
        results["extra_verify"] = "PASSED"

    if args.all or args.real_kgs:
        results["real_kgs"] = []
        for nm in ("WN18RR", "FB15K-237", "CoDEx-L", "Hetionet"):
            results["real_kgs"].append(bench_real_kg(nm, n_normal=100, n_hub=20, verify_exact=True))

    if args.all or args.synthetic:
        results["synthetic"] = [
            bench_synthetic_scale("5M", 1_000_000, 50, 4_940_000, n_updates=50, hub_deg=10_000),
            bench_synthetic_scale("15M", 1_500_000, 50, 14_940_000, n_updates=50, hub_deg=10_000),
            bench_synthetic_scale("20M", 2_000_000, 50, 19_940_000, n_updates=50, hub_deg=10_000),
        ]

    if args.all or args.crossover:
        results["crossover"] = run_crossover_sweep()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
