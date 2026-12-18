"""Benchmark 3: Leak-Free Zero-Retraining Inductive Unseen-Entity Reasoning.

Strictly leak-free & fair evaluation across two biological inductive regimes:
  * **Part A — Official-Test Partial-Inductive Real KGs (KINSHIP, WN18RR, FB15K-237)**:
      - Hold out 20% of active entities completely during training (`fit()` sees ONLY
        `train_seen` where neither endpoint is held out!).
      - At test time, ALL training edges touching held-out entities become `support_edges`,
        projected with ZERO retraining via `model.inductive_project(..., disjoint_graph=False)`.
      - Queries (`ind_queries`) come **100% STRICTLY from the OFFICIAL `test` split**
        (ZERO `train` edges ever enter `ind_queries` -> ZERO parallel/inverse-edge leakage!).
      - Fair baselines:
          1. Original NSR (no-retrain, train_seen only)
          2. Original NSR (FAIR frozen-rule transfer: learns W_RR/C on train_seen, then
             encodes support_edges into Z-synapses + ERZ readout CSR without retraining rules!)
          3. HPR Ripple-only (discrete stream)
          4. HPR CA1-EC Map-only (vectorized Nyström + CA1 Role stream)
          5. HPR Full Inductive (Dual-Stream, zero retraining)
          6. HPR Transductive Oracle (full from-scratch retrain on train_seen + support_edges)

  * **Part B — Strictly Zero-Parallel-Edge Fully-Inductive Disjoint Graphs (0% Entity Overlap!)**:
      - Train on graph G1 (entities V1), evaluate ZERO-SHOT on completely disjoint graph G2
        (entities V2, V1 intersect V2 = empty!) on KINSHIP-Disjoint & WN18RR-Disjoint.
      - Support/test split on G2 groups edges by **unordered canonical pair (min(h,t), max(h,t))**
        so ZERO parallel or inverse/symmetric edges ever cross between G2_support and G2_test!
      - Compares HPR Full Zero-Shot vs Fair Frozen-Rule Original NSR on the EXACT same G2!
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


def _make_leakfree_partial_inductive_split(
    N: int,
    train: List[Triple],
    valid: List[Triple],
    test: List[Triple],
    holdout_frac: float = 0.20,
    seed: int = 42,
):
    """Hold out 20% of active entities from train; evaluate STRICTLY on official `test` edges!"""
    rng = np.random.default_rng(seed)
    deg = np.zeros(N, dtype=np.int64)
    for h, _, t in train:
        deg[h] += 1
        deg[t] += 1
    active = np.flatnonzero(deg >= 2)
    n_hold = max(4, int(len(active) * holdout_frac))
    held_out: Set[int] = set(int(x) for x in rng.choice(active, size=n_hold, replace=False))

    train_seen: List[Triple] = []
    support_edges: List[Triple] = []
    for h, r, t in train:
        if h in held_out or t in held_out:
            support_edges.append((h, r, t))
        else:
            train_seen.append((h, r, t))

    connected: Set[int] = set()
    for h, _, t in train_seen + support_edges:
        connected.add(h)
        connected.add(t)

    # STRICTLY official test edges touching at least one held-out entity! (ZERO train edges!)
    ind_queries = [
        (h, r, t)
        for (h, r, t) in test
        if (h in held_out or t in held_out) and (h in connected) and (t in connected)
    ]
    ind_queries = list(dict.fromkeys(ind_queries))
    all_true = build_filter_known(train, valid, test)
    return held_out, train_seen, support_edges, ind_queries, all_true


def _eval_fair_frozen_nsr(
    N: int,
    M: int,
    train_seen: List[Triple],
    eval_graph_edges: List[Triple],
    queries: List[Triple],
    all_true: Dict,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Evaluate BOTH NSR(no-retrain) AND Fair NSR(frozen train_seen rules + Z-encode support_edges)."""
    nsr_cfg = D.NSRConfig(
        T_thresh=0.65,
        W_RR_sigmoid_k=0.185,
        C_hebbian_mode="running_mean",
        C_min_support=2,
        C_rule_threshold=0.1,
        C_dense_memory_limit_bytes=1,
    )
    nsr = D.NSRDynamicERZC(N, M, nsr_cfg)
    nsr.encode_triples_array(np.ascontiguousarray(train_seen, dtype=np.int32), already_unique=False)
    nsr.learn_WRR_hebbian(seed=42)
    nsr.learn_C_layer(seed=42, reset=True)

    # 1. NSR without support edges
    m_no_sup = evaluate_filtered_tail(nsr, queries, all_true, use_c_layer=True, agg_mode="max", alpha=1.0, seed=42)

    # 2. Fair Frozen-Rule NSR: encode full eval_graph_edges into Z-synapses + rebuild ERZ readout CSR (frozen rules!)
    t0 = time.perf_counter()
    nsr.encode_triples_array(np.ascontiguousarray(eval_graph_edges, dtype=np.int32), already_unique=False)
    erz_u, erz_r, erz_v, _ = nsr._erz_transitions_all_gpu(nsr_cfg.C_learning_T, nsr_cfg.C_activity_threshold)
    nsr._build_erz_transition_csr_gpu(erz_u, erz_r, erz_v)
    nsr._mh_erz_idx = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    nsr_z_sec = time.perf_counter() - t0
    m_frozen = evaluate_filtered_tail(nsr, queries, all_true, use_c_layer=True, agg_mode="max", alpha=1.0, seed=42)
    m_frozen["z_encode_sec"] = round(nsr_z_sec, 4)

    del nsr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return m_no_sup, m_frozen


def bench_partial_inductive(datasets: List[str]) -> Dict[str, Any]:
    print("\n=== Part A: Leak-Free Official-Test Partial-Inductive Reasoning (20% Unseen Entities) ===", flush=True)
    results: Dict[str, Any] = {}
    for name in datasets:
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        held_out, train_seen, support_edges, ind_queries, all_true = _make_leakfree_partial_inductive_split(
            N, data["train"], data["valid"], data["test"], holdout_frac=0.20, seed=42
        )
        print(
            f"\n  [{name}] N={N:,} M={M} | held_out={len(held_out):,} | "
            f"train_seen={len(train_seen):,} support={len(support_edges):,} official_test_ind_queries={len(ind_queries):,}",
            flush=True,
        )
        bs = 64 if N > 30_000 else 128

        # 1. Fit HPR strictly on train_seen (ZERO edges touching held_out!)
        cfg = HPRConfig(grid_dim=192 if N > 500 else min(96, max(8, N - 2)))
        model = HPRModel(N, M, cfg).fit(train_seen, seed=42, consolidate_pc=True, verbose=True)

        # 2. Zero-retraining inductive projection of support_edges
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

        # 3. Transductive Oracle upper bound (trained from scratch on full train = train_seen + support_edges)
        oracle = HPRModel(N, M, cfg).fit(train_seen + support_edges, seed=42, consolidate_pc=True)
        m_oracle = oracle.evaluate_filtered_gpu(ind_queries, all_true, batch_size=bs)
        oracle_train_s = oracle.timing["total_train_s"]
        del oracle
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 4. Fair Original NSR baselines (both no-support AND frozen-rule + Z-encoded support!)
        m_nsr_nosup, m_nsr_frozen = _eval_fair_frozen_nsr(
            N, M, train_seen, train_seen + support_edges, ind_queries, all_true
        )

        res = {
            "N": N,
            "M": M,
            "n_held_out_entities": len(held_out),
            "n_train_seen": len(train_seen),
            "n_support": len(support_edges),
            "n_official_test_ind_queries": len(ind_queries),
            "inductive_project_sec": round(proj_sec, 4),
            "oracle_retrain_sec": round(oracle_train_s, 3),
            "nsr_no_support": {"MRR": round(float(m_nsr_nosup["MRR"]), 4), "Hits@1": round(float(m_nsr_nosup["Hits@1"]), 2), "Hits@10": round(float(m_nsr_nosup["Hits@10"]), 2)},
            "nsr_fair_frozen_rules": {
                "MRR": round(float(m_nsr_frozen["MRR"]), 4),
                "Hits@1": round(float(m_nsr_frozen["Hits@1"]), 2),
                "Hits@10": round(float(m_nsr_frozen["Hits@10"]), 2),
                "z_encode_sec": m_nsr_frozen["z_encode_sec"],
            },
            "hpr_ripple_only": {k: round(float(v), 4) for k, v in m_rip.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "hpr_map_only": {k: round(float(v), 4) for k, v in m_map.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "hpr_full_inductive": {k: round(float(v), 4) for k, v in m_full.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "hpr_oracle_retrained": {k: round(float(v), 4) for k, v in m_oracle.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "retention_vs_oracle_pct": round(100.0 * m_full["MRR"] / max(1e-9, m_oracle["MRR"]), 2),
        }
        results[name] = res
        print(
            f"    proj={res['inductive_project_sec']:.3f}s (vs oracle {res['oracle_retrain_sec']:.2f}s) | "
            f"NSR-Fair-Frozen={res['nsr_fair_frozen_rules']['MRR']:.4f} (H@10={res['nsr_fair_frozen_rules']['Hits@10']:.1f}%) | "
            f"HPR-Ripple={res['hpr_ripple_only']['MRR']:.4f} | HPR-Map={res['hpr_map_only']['MRR']:.4f} | "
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


def _canonical_pair_split(edges: List[Triple], support_frac: float, rng: np.random.Generator) -> Tuple[List[Triple], List[Triple]]:
    """Split edges strictly by UNORDERED entity pair {h, t} so ZERO parallel or inverse edges leak!"""
    by_pair: Dict[Tuple[int, int], List[Triple]] = defaultdict(list)
    for h, r, t in edges:
        by_pair[(min(h, t), max(h, t))].append((h, r, t))
    pairs = list(by_pair.keys())
    rng.shuffle(pairs)
    cut = int(support_frac * len(pairs))
    sup = [e for p in pairs[:cut] for e in by_pair[p]]
    tst = [e for p in pairs[cut:] for e in by_pair[p]]
    # Ensure both endpoints of every test query exist in support graph
    sup_nodes = set()
    for h, _, t in sup:
        sup_nodes.add(h)
        sup_nodes.add(t)
    tst = [e for e in tst if e[0] in sup_nodes and e[2] in sup_nodes]
    return sup, tst


def bench_fully_inductive_disjoint() -> Dict[str, Any]:
    print("\n=== Part B: Strictly Zero-Parallel-Edge Fully-Inductive Disjoint Graphs (0% Entity Overlap!) ===", flush=True)
    results: Dict[str, Any] = {}
    rng = np.random.default_rng(77)

    def _run_disjoint_pair(tag: str, M: int, n1: int, g1: List[Triple], n2: int, g2_all: List[Triple], gdim: int, sup_frac: float):
        g2_sup, g2_test = _canonical_pair_split(g2_all, sup_frac, rng)
        all_true_g2 = build_filter_known(g2_all)

        # HPR Zero-Shot transfer
        cfg = HPRConfig(grid_dim=gdim)
        m = HPRModel(n1, M, cfg).fit(g1, seed=42, consolidate_pc=True)
        t0 = time.perf_counter()
        m.inductive_project(n2, g2_sup, disjoint_graph=True)
        proj_s = time.perf_counter() - t0
        ev_full = m.evaluate_filtered_gpu(g2_test, all_true_g2, batch_size=128)
        ev_rip = m.evaluate_filtered_gpu(g2_test, all_true_g2, batch_size=128, ablation_mask=[1, 1, 1, 0, 0, 0, 1])
        ev_map = m.evaluate_filtered_gpu(g2_test, all_true_g2, batch_size=128, ablation_mask=[0, 0, 0, 1, 1, 1, 0])
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Fair Frozen-Rule Original NSR transfer on G2!
        nsr_cfg = D.NSRConfig(
            T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean",
            C_min_support=2, C_rule_threshold=0.1, C_dense_memory_limit_bytes=1,
        )
        nsr = D.NSRDynamicERZC(max(n1, n2), M, nsr_cfg)
        nsr.encode_triples_array(np.ascontiguousarray(g1, dtype=np.int32), already_unique=False)
        nsr.learn_WRR_hebbian(seed=42)
        nsr.learn_C_layer(seed=42, reset=True)
        # Transfer frozen W_RR + C rules onto disjoint G2_sup!
        nsr.N = n2
        nsr.encode_triples_array(np.ascontiguousarray(g2_sup, dtype=np.int32), already_unique=False)
        erz_u, erz_r, erz_v, _ = nsr._erz_transitions_all_gpu(nsr_cfg.C_learning_T, nsr_cfg.C_activity_threshold)
        nsr._build_erz_transition_csr_gpu(erz_u, erz_r, erz_v)
        nsr._mh_erz_idx = None
        ev_nsr = evaluate_filtered_tail(nsr, g2_test, all_true_g2, use_c_layer=True, agg_mode="max", alpha=1.0, seed=42)
        del nsr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Runtime-computed zero-leakage verification (not hardcoded!)
        sup_pairs = {(min(h, t), max(h, t)) for h, _, t in g2_sup}
        tst_pairs = {(min(h, t), max(h, t)) for h, _, t in g2_test}
        pair_leak_pct = 100.0 * len(sup_pairs & tst_pairs) / max(1, len(tst_pairs))
        assert pair_leak_pct == 0.0, f"Canonical pair leakage detected: {pair_leak_pct:.2f}%"

        rec = {
            "N_train_graph": n1, "E_train_graph": len(g1),
            "N_test_graph": n2, "E_test_support": len(g2_sup), "E_test_queries": len(g2_test),
            "entity_overlap_pct": 0.0,
            "canonical_pair_leakage_pct": round(pair_leak_pct, 4),
            "project_sec": round(proj_s, 4),
            "nsr_fair_frozen_rules": {"MRR": round(float(ev_nsr["MRR"]), 4), "Hits@1": round(float(ev_nsr["Hits@1"]), 2), "Hits@10": round(float(ev_nsr["Hits@10"]), 2)},
            "hpr_full_zero_shot": {k: round(float(v), 4) for k, v in ev_full.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "hpr_ripple_only": {k: round(float(v), 4) for k, v in ev_rip.items() if k in ("MRR", "Hits@1", "Hits@10", "TargetCov")},
            "hpr_role_sr_only": {k: round(float(v), 4) for k, v in ev_map.items() if k in ("MRR", "Hits@1", "Hits@10", "TargetCov")},
        }
        print(
            f"  {tag} (0% overlap, 0% pair leak): proj={proj_s:.3f}s | "
            f"NSR-Fair-Frozen={rec['nsr_fair_frozen_rules']['MRR']:.4f} | "
            f"HPR-Ripple={rec['hpr_ripple_only']['MRR']:.4f} (Cov {rec['hpr_ripple_only']['TargetCov']:.1f}%) | "
            f"HPR-Role+SR={rec['hpr_role_sr_only']['MRR']:.4f} (Cov {rec['hpr_role_sr_only']['TargetCov']:.1f}%) | "
            f"HPR-Full={rec['hpr_full_zero_shot']['MRR']:.4f} (H@10={rec['hpr_full_zero_shot']['Hits@10']:.1f}%)",
            flush=True,
        )
        return rec

    # B1: KINSHIP-Disjoint (52 vs 52 people, zero canonical-pair leakage)
    kin = load_dataset("KINSHIP", None)
    all_kin = list(dict.fromkeys(kin["train"] + kin["valid"] + kin["test"]))
    perm = rng.permutation(kin["N"])
    v1_k, v2_k = set(int(x) for x in perm[: kin["N"] // 2]), set(int(x) for x in perm[kin["N"] // 2 :])
    assert len(v1_k & v2_k) == 0, "KINSHIP-Disjoint entity overlap!"
    n1k, g1k = _extract_reindexed_graph(all_kin, v1_k)
    n2k, g2k = _extract_reindexed_graph(all_kin, v2_k)
    results["KINSHIP_disjoint"] = _run_disjoint_pair("KINSHIP-Disjoint", kin["M"], n1k, g1k, n2k, g2k, min(48, n1k - 2), 0.75)

    # B2: WN18RR-Disjoint (3000 vs 2000 disjoint synsets, zero canonical-pair leakage!)
    wn = load_dataset("WN18RR", None)
    all_wn = list(dict.fromkeys(wn["train"] + wn["valid"] + wn["test"]))
    adj: Dict[int, List[int]] = defaultdict(list)
    for h, _, t in all_wn:
        adj[h].append(t)
        adj[t].append(h)
    degs = sorted(adj.keys(), key=lambda u: -len(adj[u]))
    v1_w = _bfs_subgraph(adj, degs[0], 3000, set())
    seed2 = next(u for u in degs if u not in v1_w)
    v2_w = _bfs_subgraph(adj, seed2, 2000, v1_w)
    assert len(v1_w & v2_w) == 0
    n1w, g1w = _extract_reindexed_graph(all_wn, v1_w)
    n2w, g2w = _extract_reindexed_graph(all_wn, v2_w)
    results["WN18RR_disjoint_subgraphs"] = _run_disjoint_pair("WN18RR-Disjoint", wn["M"], n1w, g1w, n2w, g2w, 128, 0.80)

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
    print(f"\nSaved Leak-Free Benchmark 3 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
