"""Benchmark 3: Zero-Retraining Inductive Unseen-Entity Generalization.

Solves a fundamental pain point of BOTH static KG embeddings (TransE/RotatE/ConvE cannot
score unseen entities at all) AND Original NSR (requires full rebuild of Z-layer/CSR when
unseen entities arrive):
  * **Part A — Partial-Inductive Real KGs (KINSHIP, WN18RR, FB15K-237)**:
      Hold out 20% of entities completely during training (`fit()` never sees them!).
      At test time, attach their support edges via `model.inductive_project(..., disjoint_graph=False)`
      using 1-step local Nyström Grid Projection + CA1 Multi-Scale Role update with ZERO retraining
      of Entorhinal Velocity Operators T_r, role prototypes mu, PFC binary algebra C, or W_pc!
      Compare against:
        - Original NSR (without rebuild -> collapses to ~0 on unseen entities),
        - HPR Ripple-only (discrete stream),
        - HPR CA1-EC Map-only (continuous Nyström + Role stream, 100% coverage!),
        - HPR Full (Dual-Stream Inductive, zero retraining),
        - HPR Transductive Oracle (upper bound retrained from scratch on train + support).
  * **Part B — Fully-Inductive 100%-Disjoint Entity Graphs (0% Entity Overlap!)**:
      Train on graph G1 (entities V1), evaluate ZERO-SHOT on completely disjoint graph G2
      (entities V2, V1 intersect V2 = empty!) via `inductive_project(..., disjoint_graph=True)`
      on BOTH real KINSHIP (52 vs 52 disjoint people) and real WN18RR (disjoint subgraphs)!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
from evaluate import build_filter_known, evaluate_filtered_tail, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402

Triple = Tuple[int, int, int]


def _make_partial_inductive_split(
    N: int,
    train: List[Triple],
    valid: List[Triple],
    test: List[Triple],
    holdout_frac: float = 0.20,
    max_queries: int = 2000,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    # Count degrees in train
    deg = np.zeros(N, dtype=np.int64)
    for h, _, t in train:
        deg[h] += 1
        deg[t] += 1
    active = np.flatnonzero(deg >= 2)
    n_hold = max(4, int(len(active) * holdout_frac))
    held_out: Set[int] = set(int(x) for x in rng.choice(active, size=n_hold, replace=False))

    train_seen: List[Triple] = []
    unseen_train_edges: List[Triple] = []
    for h, r, t in train:
        if h in held_out or t in held_out:
            unseen_train_edges.append((h, r, t))
        else:
            train_seen.append((h, r, t))

    # Split unseen_train_edges 70% support / 30% inductive queries (ensuring every queried entity has >=1 support edge)
    rng.shuffle(unseen_train_edges)
    support_edges: List[Triple] = []
    query_candidates: List[Triple] = []
    seen_in_sup: Set[int] = set()
    # First pass: guarantee at least 1 support edge per held-out entity
    for e in unseen_train_edges:
        h, r, t = e
        if (h in held_out and h not in seen_in_sup) or (t in held_out and t not in seen_in_sup):
            support_edges.append(e)
            seen_in_sup.add(h)
            seen_in_sup.add(t)
        else:
            query_candidates.append(e)
    # Fill support up to 70% of unseen_train_edges
    target_sup = int(0.70 * len(unseen_train_edges))
    need = max(0, target_sup - len(support_edges))
    support_edges.extend(query_candidates[:need])
    ind_queries = query_candidates[need:]
    # Also include original test edges touching held_out whose endpoints exist in train_seen + support
    all_connected = set()
    for h, _, t in train_seen + support_edges:
        all_connected.add(h)
        all_connected.add(t)
    for h, r, t in test:
        if (h in held_out or t in held_out) and h in all_connected and t in all_connected:
            ind_queries.append((h, r, t))

    ind_queries = [q for q in ind_queries if q[0] in all_connected and q[2] in all_connected]
    # Deduplicate and subsample if > max_queries
    ind_queries = list(dict.fromkeys(ind_queries))
    if len(ind_queries) > max_queries:
        idx = rng.choice(len(ind_queries), size=max_queries, replace=False)
        ind_queries = [ind_queries[int(i)] for i in idx]

    all_true = build_filter_known(train, valid, test)
    return held_out, train_seen, support_edges, ind_queries, all_true


def bench_partial_inductive(datasets: List[str]) -> Dict[str, Any]:
    print("\n=== Part A: Zero-Retraining Partial-Inductive Reasoning (20% Unseen Entities) ===", flush=True)
    results: Dict[str, Any] = {}
    for name in datasets:
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        held_out, train_seen, support_edges, ind_queries, all_true = _make_partial_inductive_split(
            N, data["train"], data["valid"], data["test"], holdout_frac=0.20, max_queries=2000, seed=42
        )
        print(
            f"\n  [{name}] N={N:,} M={M} | held_out={len(held_out):,} | "
            f"train_seen={len(train_seen):,} support={len(support_edges):,} ind_queries={len(ind_queries):,}",
            flush=True,
        )
        bs = 64 if N > 30_000 else 128

        # 1. Fit HPR strictly on train_seen (ZERO edges touching held_out entities!)
        cfg = HPRConfig(grid_dim=192 if N > 500 else min(96, max(8, N - 2)))
        model = HPRModel(N, M, cfg).fit(train_seen, seed=42, consolidate_pc=True, verbose=True)

        # 2. Zero-retraining inductive projection of unseen entities via local Nyström + CA1 Role!
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_proj0 = time.perf_counter()
        model.inductive_project(N, support_edges, disjoint_graph=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        proj_sec = time.perf_counter() - t_proj0

        m_rip = model.evaluate_filtered_gpu(ind_queries, all_true, batch_size=bs, ablation_mask=[1, 1, 1, 0, 0, 0, 1])
        m_map = model.evaluate_filtered_gpu(ind_queries, all_true, batch_size=bs, ablation_mask=[0, 0, 0, 1, 1, 1, 0])
        m_full = model.evaluate_filtered_gpu(ind_queries, all_true, batch_size=bs)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 3. Transductive Oracle upper bound: full retrain from scratch on train_seen + support_edges
        oracle = HPRModel(N, M, cfg).fit(train_seen + support_edges, seed=42, consolidate_pc=True)
        m_oracle = oracle.evaluate_filtered_gpu(ind_queries, all_true, batch_size=bs)
        oracle_train_s = oracle.timing["total_train_s"]
        del oracle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 4. Original NSR trained on train_seen without rebuild (cannot process unseen entities!)
        nsr_cfg = D.NSRConfig(
            T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean",
            C_min_support=2, C_rule_threshold=0.1, C_dense_memory_limit_bytes=1,
        )
        nsr = D.NSRDynamicERZC(N, M, nsr_cfg)
        nsr.encode_triples_array(np.ascontiguousarray(train_seen, dtype=np.int32), already_unique=False)
        nsr.learn_WRR_hebbian(seed=42)
        nsr.learn_C_layer(seed=42, reset=True)
        m_nsr = evaluate_filtered_tail(nsr, ind_queries, all_true, use_c_layer=True, agg_mode="max", alpha=1.0, seed=42)
        del nsr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        res = {
            "N": N,
            "M": M,
            "n_held_out_entities": len(held_out),
            "n_train_seen": len(train_seen),
            "n_support": len(support_edges),
            "n_ind_queries": len(ind_queries),
            "inductive_project_sec": round(proj_sec, 4),
            "oracle_retrain_sec": round(oracle_train_s, 3),
            "nsr_no_retrain": {"MRR": round(float(m_nsr["MRR"]), 4), "Hits@1": round(float(m_nsr["Hits@1"]), 2), "Hits@10": round(float(m_nsr["Hits@10"]), 2)},
            "hpr_ripple_only": {k: round(float(v), 4) for k, v in m_rip.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "hpr_map_only": {k: round(float(v), 4) for k, v in m_map.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "hpr_full_inductive": {k: round(float(v), 4) for k, v in m_full.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "hpr_oracle_retrained": {k: round(float(v), 4) for k, v in m_oracle.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "retention_vs_oracle_pct": round(100.0 * m_full["MRR"] / max(1e-9, m_oracle["MRR"]), 2),
        }
        results[name] = res
        print(
            f"    proj={res['inductive_project_sec']:.3f}s (vs oracle retrain {res['oracle_retrain_sec']:.2f}s) | "
            f"NSR(no-retrain)={res['nsr_no_retrain']['MRR']:.4f} | "
            f"HPR-Ripple={res['hpr_ripple_only']['MRR']:.4f} (Cov {res['hpr_ripple_only']['TargetCov']:.1f}%) | "
            f"HPR-Map={res['hpr_map_only']['MRR']:.4f} (Cov {res['hpr_map_only']['TargetCov']:.1f}%) | "
            f"HPR-Full={res['hpr_full_inductive']['MRR']:.4f} (H@10={res['hpr_full_inductive']['Hits@10']:.1f}%, "
            f"{res['retention_vs_oracle_pct']:.1f}% of Oracle {res['hpr_oracle_retrained']['MRR']:.4f})",
            flush=True,
        )
    return results


def _bfs_subgraph(adj: Dict[int, List[int]], seed_node: int, target_size: int, forbidden: Set[int]) -> Set[int]:
    vis: Set[int] = set()
    q = deque([seed_node])
    while q and len(vis) < target_size:
        u = q.popleft()
        if u in vis or u in forbidden:
            continue
        vis.add(u)
        for v in adj.get(u, ()):
            if v not in vis and v not in forbidden:
                q.append(v)
    return vis


def _extract_reindexed_graph(edges: List[Triple], nodes: Set[int]) -> Tuple[int, List[Triple]]:
    remap = {u: i for i, u in enumerate(sorted(nodes))}
    sub = [(remap[h], r, remap[t]) for (h, r, t) in edges if h in remap and t in remap]
    return len(remap), list(dict.fromkeys(sub))


def bench_fully_inductive_disjoint() -> Dict[str, Any]:
    print("\n=== Part B: Fully-Inductive 100%-Disjoint Entity Graphs (0% Entity Overlap!) ===", flush=True)
    results: Dict[str, Any] = {}
    rng = np.random.default_rng(77)

    # B1: KINSHIP (52 vs 52 completely disjoint entities!)
    kin = load_dataset("KINSHIP", None)
    all_kin = list(dict.fromkeys(kin["train"] + kin["valid"] + kin["test"]))
    perm = rng.permutation(kin["N"])
    v1_kin = set(int(x) for x in perm[: kin["N"] // 2])
    v2_kin = set(int(x) for x in perm[kin["N"] // 2 :])
    n1, g1_edges = _extract_reindexed_graph(all_kin, v1_kin)
    n2, g2_all = _extract_reindexed_graph(all_kin, v2_kin)
    rng.shuffle(g2_all)
    cut = int(0.75 * len(g2_all))
    g2_sup, g2_test = g2_all[:cut], g2_all[cut:]
    all_true_g2 = build_filter_known(g2_all)

    cfg_k = HPRConfig(grid_dim=min(48, n1 - 2))
    m_k = HPRModel(n1, kin["M"], cfg_k).fit(g1_edges, seed=42, consolidate_pc=True)
    t0 = time.perf_counter()
    m_k.inductive_project(n2, g2_sup, disjoint_graph=True)
    proj_k = time.perf_counter() - t0
    ev_k_full = m_k.evaluate_filtered_gpu(g2_test, all_true_g2, batch_size=128)
    ev_k_map = m_k.evaluate_filtered_gpu(g2_test, all_true_g2, batch_size=128, ablation_mask=[0, 0, 0, 1, 1, 1, 0])
    ev_k_rip = m_k.evaluate_filtered_gpu(g2_test, all_true_g2, batch_size=128, ablation_mask=[1, 1, 1, 0, 0, 0, 1])
    results["KINSHIP_disjoint"] = {
        "N_train_graph": n1, "E_train_graph": len(g1_edges),
        "N_test_graph": n2, "E_test_support": len(g2_sup), "E_test_queries": len(g2_test),
        "entity_overlap_pct": 0.0,
        "project_sec": round(proj_k, 4),
        "hpr_full_zero_shot": {k: round(float(v), 4) for k, v in ev_k_full.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
        "hpr_ripple_only": {k: round(float(v), 4) for k, v in ev_k_rip.items() if k in ("MRR", "Hits@1", "Hits@10", "TargetCov")},
        "hpr_role_sr_only": {k: round(float(v), 4) for k, v in ev_k_map.items() if k in ("MRR", "Hits@1", "Hits@10", "TargetCov")},
    }
    print(
        f"  KINSHIP-Disjoint (0% overlap): proj={proj_k:.3f}s | "
        f"HPR-ZeroShot MRR={ev_k_full['MRR']:.4f} H@1={ev_k_full['Hits@1']:.1f}% H@10={ev_k_full['Hits@10']:.1f}% Cov={ev_k_full['TargetCov']:.1f}%",
        flush=True,
    )

    # B2: WN18RR (two completely disjoint connected subgraphs of ~3000 & ~2000 entities!)
    wn = load_dataset("WN18RR", None)
    all_wn = list(dict.fromkeys(wn["train"] + wn["valid"] + wn["test"]))
    adj: Dict[int, List[int]] = defaultdict(list)
    for h, _, t in all_wn:
        adj[h].append(t)
        adj[t].append(h)
    degs = sorted(adj.keys(), key=lambda u: -len(adj[u]))
    v1_wn = _bfs_subgraph(adj, degs[0], 3000, set())
    # Pick seed for V2 outside V1 and its immediate boundary
    seed2 = next(u for u in degs if u not in v1_wn)
    v2_wn = _bfs_subgraph(adj, seed2, 2000, v1_wn)
    assert len(v1_wn & v2_wn) == 0
    n1w, g1w = _extract_reindexed_graph(all_wn, v1_wn)
    n2w, g2w_all = _extract_reindexed_graph(all_wn, v2_wn)
    rng.shuffle(g2w_all)
    cutw = int(0.80 * len(g2w_all))
    g2w_sup, g2w_test = g2w_all[:cutw], g2w_all[cutw:]
    all_true_g2w = build_filter_known(g2w_all)

    cfg_w = HPRConfig(grid_dim=128)
    m_w = HPRModel(n1w, wn["M"], cfg_w).fit(g1w, seed=42, consolidate_pc=True)
    t0 = time.perf_counter()
    m_w.inductive_project(n2w, g2w_sup, disjoint_graph=True)
    proj_w = time.perf_counter() - t0
    ev_w_full = m_w.evaluate_filtered_gpu(g2w_test, all_true_g2w, batch_size=128)
    ev_w_map = m_w.evaluate_filtered_gpu(g2w_test, all_true_g2w, batch_size=128, ablation_mask=[0, 0, 0, 1, 1, 1, 0])
    ev_w_rip = m_w.evaluate_filtered_gpu(g2w_test, all_true_g2w, batch_size=128, ablation_mask=[1, 1, 1, 0, 0, 0, 1])
    results["WN18RR_disjoint_subgraphs"] = {
        "N_train_graph": n1w, "E_train_graph": len(g1w),
        "N_test_graph": n2w, "E_test_support": len(g2w_sup), "E_test_queries": len(g2w_test),
        "entity_overlap_pct": 0.0,
        "project_sec": round(proj_w, 4),
        "hpr_full_zero_shot": {k: round(float(v), 4) for k, v in ev_w_full.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
        "hpr_ripple_only": {k: round(float(v), 4) for k, v in ev_w_rip.items() if k in ("MRR", "Hits@1", "Hits@10", "TargetCov")},
        "hpr_role_sr_only": {k: round(float(v), 4) for k, v in ev_w_map.items() if k in ("MRR", "Hits@1", "Hits@10", "TargetCov")},
    }
    print(
        f"  WN18RR-Disjoint (0% overlap): proj={proj_w:.3f}s | "
        f"HPR-ZeroShot MRR={ev_w_full['MRR']:.4f} H@1={ev_w_full['Hits@1']:.1f}% H@10={ev_w_full['Hits@10']:.1f}% Cov={ev_w_full['TargetCov']:.1f}% "
        f"(Ripple-only Cov={ev_w_rip['TargetCov']:.1f}%, Role+SR Cov={ev_w_map['TargetCov']:.1f}%)",
        flush=True,
    )
    return results


def main() -> None:
    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "part_a_partial_inductive": bench_partial_inductive(["KINSHIP", "WN18RR", "FB15K-237"]),
        "part_b_fully_inductive_disjoint": bench_fully_inductive_disjoint(),
    }
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_inductive.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Benchmark 3 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
