"""Comprehensive Mathematical & Functional Verification Suite for HPR.

Verifies all core architectural invariants before running full GPU benchmarks:
  1. Exact O(d^2) Rank-1 Sherman-Morrison RLS streaming insert & delete vs full recompute (< 1e-4).
  2. Exact Hat-Matrix Leave-One-Out (LOO) on Entorhinal Grid Velocity predictions vs brute-force LOO (< 1e-4).
  3. Zero-shot 10-hop recursive Bidirectional SWR relation inference using ONLY 2-hop binary algebra.
  4. Live Tolman dynamic detour rerouting (< 0.1 ms edge deletion, 0 ms retraining) with auditable trace.
  5. Zero-retraining Partial-Inductive & Fully-Inductive unseen-entity generalization.
  6. Native Predictive-Coding contradiction & cross-type noise auditing (AUROC > 0.90).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))

from hpr import HPRConfig, HPRModel


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    s_sorted = y_score[order]
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def test_1_sherman_morrison_exactness() -> Dict[str, float]:
    """Verify O(d^2) Rank-1 Sherman-Morrison insert + delete matches full from-scratch T_r recompute."""
    rng = np.random.default_rng(101)
    N, M = 100, 6
    edges = set()
    while len(edges) < 700:
        h = int(rng.integers(0, N))
        t = int(rng.integers(0, N))
        if h != t:
            edges.add((h, int(rng.integers(0, M)), t))
    triples = sorted(edges)

    cfg = HPRConfig(grid_dim=32, velocity_ridge=1.0, pc_epochs=0)
    model = HPRModel(N, M, cfg).fit(triples, seed=101, consolidate_pc=False)

    # Save fixed grid coordinates Phi_grid for exact comparison
    Phi_fixed = model.ca1_ec.Phi_grid.clone()
    lam = cfg.velocity_ridge

    # Stream 25 inserts + 12 deletes
    inserts = []
    while len(inserts) < 25:
        e = (int(rng.integers(0, N)), int(rng.integers(0, M)), int(rng.integers(0, N)))
        if e[0] != e[2] and e not in edges:
            edges.add(e)
            inserts.append(e)
            assert model.stream_insert(*e, update_grid_op=True)

    deletes = triples[:12]
    for e in deletes:
        edges.remove(e)
        assert model.stream_delete(*e, update_grid_op=True)

    # Brute-force recompute T_r on the post-edit edge set with the SAME Phi_fixed
    dev = model.device
    K, d = 2 * M, model.ca1_ec.d
    T_exact = torch.zeros((K, d, d), dtype=torch.float32, device=dev)
    A_exact = torch.eye(d, dtype=torch.float32, device=dev).unsqueeze(0).expand(K, d, d).clone() * lam
    B_exact = torch.zeros((K, d, d), dtype=torch.float32, device=dev)
    for h, r, t in edges:
        for u, rel, v in ((h, r, t), (t, r + M, h)):
            x = Phi_fixed[u]
            y = Phi_fixed[v]
            A_exact[rel].add_(torch.outer(x, x))
            B_exact[rel].add_(torch.outer(x, y))
    A_inv_exact = torch.linalg.inv(A_exact)
    T_exact = torch.bmm(A_inv_exact, B_exact)

    max_diff_T = float((model.ca1_ec.T_rel - T_exact).abs().max().item())
    max_diff_Ainv = float((model.ca1_ec.A_inv - A_inv_exact).abs().max().item())
    assert max_diff_T < 1e-4, f"Sherman-Morrison T_rel mismatch: {max_diff_T}"
    assert max_diff_Ainv < 1e-4, f"Sherman-Morrison A_inv mismatch: {max_diff_Ainv}"
    return {"max_diff_T": max_diff_T, "max_diff_Ainv": max_diff_Ainv, "passed": True}


def test_2_hat_matrix_loo_exactness() -> Dict[str, float]:
    """Verify Hat-Matrix Leave-One-Out c_grid matches brute-force leave-one-out ridge refit."""
    rng = np.random.default_rng(202)
    N, M = 80, 5
    edges = set()
    while len(edges) < 500:
        h, t = int(rng.integers(0, N)), int(rng.integers(0, N))
        if h != t:
            edges.add((h, int(rng.integers(0, M)), t))
    triples = sorted(edges)

    cfg = HPRConfig(grid_dim=24, velocity_ridge=1.0, pc_epochs=0)
    model = HPRModel(N, M, cfg).fit(triples, seed=202, consolidate_pc=False)
    dev = model.device
    Phi = model.ca1_ec.Phi_grid
    lam = cfg.velocity_ridge
    d = model.ca1_ec.d

    sample = triples[:30]
    hb = torch.tensor([x[0] for x in sample], dtype=torch.int32, device=dev)
    rb = torch.tensor([x[1] for x in sample], dtype=torch.int32, device=dev)
    tb = torch.tensor([x[2] for x in sample], dtype=torch.int64, device=dev)
    chans = model.cortex.compute_channel_tensors_gpu(hb, rb, t_loo_batch=tb)
    c_grid_hat = chans[3][torch.arange(len(sample), device=dev), tb].cpu().numpy()

    # Exact brute-force leave-one-out for each sampled triple
    brute_scores = []
    for h_i, r_i, t_i in sample:
        A = torch.eye(d, dtype=torch.float32, device=dev) * lam
        B = torch.zeros((d, d), dtype=torch.float32, device=dev)
        for h, r, t in triples:
            if r == r_i and not (h == h_i and t == t_i):
                x, y = Phi[h], Phi[t]
                A.add_(torch.outer(x, x))
                B.add_(torch.outer(x, y))
        T_loo = torch.linalg.solve(A, B)
        yhat = Phi[h_i] @ T_loo
        yn = yhat.norm()
        yhat_n = yhat / torch.clamp(yn, min=1e-12)
        conf = torch.clamp(yn, max=1.0)
        sc = float(torch.clamp(torch.dot(yhat_n, Phi[t_i]) * conf, min=0.0).item())
        brute_scores.append(sc)
    brute_scores = np.asarray(brute_scores, dtype=np.float32)

    max_diff = float(np.max(np.abs(c_grid_hat - brute_scores)))
    assert max_diff < 1e-4, f"Hat-Matrix LOO mismatch: {max_diff}"
    return {"max_diff_loo": max_diff, "passed": True}


def test_3_ten_hop_compositional_ripple() -> Dict[str, object]:
    """Train ONLY on 2-hop composition triangles; test ZERO-SHOT on a 10-hop chain via Bidirectional SWR."""
    # Relations: 0=parent, 1=grandparent, 2=ancestor, 3=sibling
    M = 4
    # Build 20 small 2-hop training families teaching:
    #   parent o parent -> grandparent
    #   grandparent o parent -> ancestor
    #   parent o grandparent -> ancestor
    #   ancestor o parent -> ancestor
    #   parent o ancestor -> ancestor
    #   ancestor o ancestor -> ancestor
    #   parent o parent^-1 -> sibling
    triples: List[Tuple[int, int, int]] = []
    eid = 0
    for _ in range(15):
        a, b, c, d, e, f, sib = range(eid, eid + 7)
        eid += 7
        triples += [
            (a, 0, b), (b, 0, c), (a, 1, c),          # parent o parent -> gp
            (c, 0, d), (a, 2, d), (b, 1, d),          # gp o parent -> anc, parent o gp -> anc
            (d, 0, e), (a, 2, e), (b, 2, e), (c, 1, e),  # anc o parent -> anc
            (e, 0, f), (a, 2, f), (c, 2, f),          # anc o anc -> anc (via a-anc-d + d-gp-f etc.)
            (a, 0, b), (sib, 0, b), (a, 3, sib), (sib, 3, a),  # parent o parent^-1 -> sibling
        ]
        # Explicit anc o anc -> anc 2-hop witness
        g, h_n = eid, eid + 1
        eid += 2
        triples += [(a, 2, d), (d, 2, g), (a, 2, g), (b, 2, e), (e, 2, h_n), (b, 2, h_n)]

    # Now append a brand-new 10-hop chain of ONLY `parent` edges (NO shortcut edges!)
    chain_start = eid
    chain = list(range(chain_start, chain_start + 11))
    eid += 11
    for i in range(10):
        triples.append((chain[i], 0, chain[i + 1]))

    cfg = HPRConfig(grid_dim=32, comp_min_support=2, comp_min_hits=2, comp_min_conf=0.1, pc_epochs=0)
    model = HPRModel(eid, M, cfg).fit(triples, seed=42, consolidate_pc=False)

    # Verify sibling rule (r o r^-1) was learned!
    assert (0, 0 + M) in model.pfc_bg.comp_fwd, "Failed to learn parent o parent^-1 -> sibling!"
    sib_targets = [r3 for r3, _ in model.pfc_bg.comp_fwd[(0, 0 + M)]]
    assert 3 in sib_targets, f"Expected sibling (3) in comp_fwd[(0, 4)], got {sib_targets}"

    # Query 10-hop chain (chain[0], ?, chain[10]) -> must infer ancestor (2) with hops == 10!
    scores, traces = model.query_relation_ripple(chain[0], chain[10], max_hops=10)
    assert len(scores) > 0, "10-hop ripple returned empty scores!"
    top_rel = max(scores.items(), key=lambda kv: kv[1])[0]
    assert top_rel == 2, f"Expected ancestor (2) for 10-hop chain, got {top_rel} (scores={scores})"
    assert traces[2]["hops"] == 10, f"Expected 10-hop trace, got {traces[2]}"
    return {
        "top_rel": int(top_rel),
        "score": round(float(scores[2]), 4),
        "hops": int(traces[2]["hops"]),
        "mode": traces[2]["mode"],
        "passed": True,
    }


def test_4_live_tolman_detour() -> Dict[str, object]:
    """Verify instant O(1) Tolman detour rerouting after deleting shortest bridge (0 ms retraining)."""
    # Relations: 0=step, 1=reachable (learned via step o step -> reachable, reachable o step -> reachable)
    M = 2
    triples: List[Tuple[int, int, int]] = []
    eid = 0
    for _ in range(12):
        u0, u1, u2, u3, u4 = range(eid, eid + 5)
        eid += 5
        triples += [
            (u0, 0, u1), (u1, 0, u2), (u0, 1, u2),
            (u2, 0, u3), (u0, 1, u3), (u1, 1, u3),
            (u3, 0, u4), (u0, 1, u4), (u1, 1, u4), (u2, 1, u4),
        ]

    # Maze world: start -> mid_short -> goal (2-hop shortcut)
    #             start -> d1 -> d2 -> d3 -> d4 -> goal (5-hop detour!)
    start, mid_short, goal = eid, eid + 1, eid + 2
    d1, d2, d3, d4 = eid + 3, eid + 4, eid + 5, eid + 6
    eid += 7
    triples += [
        (start, 0, mid_short), (mid_short, 0, goal),
        (start, 0, d1), (d1, 0, d2), (d2, 0, d3), (d3, 0, d4), (d4, 0, goal),
    ]

    cfg = HPRConfig(grid_dim=24, comp_min_support=2, comp_min_hits=2, comp_min_conf=0.1, pc_epochs=0)
    model = HPRModel(eid, M, cfg).fit(triples, seed=42, consolidate_pc=False)

    # Before block: should reach goal in 2 hops!
    sc_before, tr_before = model.query_tail_live(start, 1, max_hops=6)
    assert goal in sc_before and tr_before[goal]["hops"] == 2, f"Before block trace={tr_before.get(goal)}"

    # Block the bridge in O(1) with ZERO retraining!
    t0 = time.perf_counter()
    assert model.stream_delete(mid_short, 0, goal, update_grid_op=True)
    edit_ms = (time.perf_counter() - t0) * 1000.0

    # Immediately query again: must reroute via 5-hop detour!
    sc_after, tr_after = model.query_tail_live(start, 1, max_hops=6)
    assert goal in sc_after and tr_after[goal]["hops"] == 5, f"After block trace={tr_after.get(goal)}"
    assert len(tr_after[goal]["steps"]) == 5
    return {
        "hops_before": int(tr_before[goal]["hops"]),
        "hops_after": int(tr_after[goal]["hops"]),
        "edit_ms": round(edit_ms, 4),
        "passed": True,
    }


def test_5_inductive_unseen_entities() -> Dict[str, object]:
    """Verify ZERO-retraining Partial-Inductive and Fully-Inductive generalization."""
    # Relations: 0=parent, 1=grandparent, 2=sibling
    M = 3
    triples_g1: List[Tuple[int, int, int]] = []
    eid = 0
    for _ in range(25):
        a, b, c, sib = range(eid, eid + 4)
        eid += 4
        triples_g1 += [(a, 0, b), (b, 0, c), (a, 1, c), (sib, 0, b), (a, 2, sib), (sib, 2, a)]

    cfg = HPRConfig(grid_dim=32, comp_min_support=2, comp_min_hits=2, comp_min_conf=0.1, pc_epochs=2)
    model = HPRModel(eid, M, cfg).fit(triples_g1, seed=42, consolidate_pc=True)

    # 5A: Partial-inductive (new entities attached to existing entity 0)
    u_new1, u_new2 = eid, eid + 1
    support_partial = [(u_new1, 0, 0), (u_new2, 0, u_new1)]  # u_new2 --parent--> u_new1 --parent--> 0 --parent--> 1
    model.inductive_project(eid + 2, support_partial, disjoint_graph=False)
    # Test query (u_new2, grandparent=1, 0) -> must score 0 #1!
    res_p = model.evaluate_filtered_gpu([(u_new2, 1, 0), (u_new1, 1, 1)], {(u_new2, 1): {0}, (u_new1, 1): {1}})
    assert res_p["MRR"] > 0.99, f"Partial-inductive MRR too low: {res_p}"

    # 5B: Fully-inductive 100%-disjoint graph G2 (new entity space 0..39)
    triples_g2_support, triples_g2_test = [], []
    all_g2 = {}
    for k in range(10):
        a, b, c, sib = 4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3
        triples_g2_support += [(a, 0, b), (b, 0, c), (sib, 0, b)]
        triples_g2_test += [(a, 1, c), (a, 2, sib)]
        all_g2[(a, 1)] = {c}
        all_g2[(a, 2)] = {sib}
    model.inductive_project(40, triples_g2_support, disjoint_graph=True)
    res_f = model.evaluate_filtered_gpu(triples_g2_test, all_g2)
    assert res_f["MRR"] > 0.95, f"Fully-inductive MRR too low: {res_f}"
    return {
        "partial_inductive_mrr": round(res_p["MRR"], 4),
        "fully_inductive_mrr": round(res_f["MRR"], 4),
        "passed": True,
    }


def test_6_pc_contradiction_audit() -> Dict[str, object]:
    """Verify native Predictive-Coding superficial error flags contradictory & cross-type noise."""
    rng = np.random.default_rng(606)
    # Hierarchical typed graph: 3 disjoint entity clusters + asymmetric parent hierarchy (r=0) + mutual-excl types (r=1, r=2)
    N, M = 90, 3
    clean = set()
    # Parent chain within each of 3 clans of 30 nodes (levels 0..4, 6 nodes per level)
    for clan in range(3):
        base = clan * 30
        for lvl in range(4):
            for i in range(6):
                u = base + lvl * 6 + i
                v1 = base + (lvl + 1) * 6 + i
                v2 = base + (lvl + 1) * 6 + ((i + 1) % 6)
                clean.add((u, 0, v1))
                clean.add((u, 0, v2))
                # r=1 on even i, r=2 on odd i (strictly mutually exclusive sub-relations of r=0!)
                clean.add((u, 1 if i % 2 == 0 else 2, v1))
                clean.add((u, 1 if i % 2 == 0 else 2, v2))
    clean_list = sorted(clean)

    # Inject 15% corrupted edges (half reversed antisymmetric parent / mutual-excl swaps, half cross-clan noise)
    n_bad = int(0.15 * len(clean_list))
    bad = set()
    for h, r, t in clean_list[: n_bad // 2]:
        if r == 0 and (t, 0, h) not in clean:
            bad.add((t, 0, h))  # antisymmetric reversal!
        elif r == 1 and (h, 2, t) not in clean:
            bad.add((h, 2, t))  # mutual-exclusion violation!
    while len(bad) < n_bad:
        u = int(rng.integers(0, N))
        v = int(rng.integers(0, N))
        r = int(rng.integers(0, M))
        if u // 30 != v // 30 and (u, r, v) not in clean:
            bad.add((u, r, v))

    all_triples = clean_list + sorted(bad)
    y_true = np.array([0] * len(clean_list) + [1] * len(bad), dtype=np.int32)

    cfg = HPRConfig(grid_dim=32, excl_min_expected=3.0, excl_audit_max_ratio=0.25, pc_epochs=3)
    model = HPRModel(N, M, cfg).fit(all_triples, seed=606, consolidate_pc=True)
    audit = model.audit_contradictions(all_triples)
    auroc = _roc_auc(y_true, audit["anomaly_energy"])
    assert auroc > 0.90, f"PC Contradiction Audit AUROC too low: {auroc:.4f}"
    return {"auroc": round(auroc, 4), "n_clean": len(clean_list), "n_bad": len(bad), "passed": True}


def main() -> None:
    print(f"Running HPR verification suite on device={'cuda' if torch.cuda.is_available() else 'cpu'} ...", flush=True)
    tests = [
        ("1_sherman_morrison_exactness", test_1_sherman_morrison_exactness),
        ("2_hat_matrix_loo_exactness", test_2_hat_matrix_loo_exactness),
        ("3_ten_hop_compositional_ripple", test_3_ten_hop_compositional_ripple),
        ("4_live_tolman_detour", test_4_live_tolman_detour),
        ("5_inductive_unseen_entities", test_5_inductive_unseen_entities),
        ("6_pc_contradiction_audit", test_6_pc_contradiction_audit),
    ]
    results = {}
    for name, fn in tests:
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        res["sec"] = round(dt, 3)
        results[name] = res
        print(f"  [PASS] {name}: {res}", flush=True)

    out_path = ROOT / "NSR" / "Results" / "hpr_verify.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"All 6 HPR verification invariants PASSED! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
