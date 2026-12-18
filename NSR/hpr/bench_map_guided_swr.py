"""CCF-A P0 Experiment #1:
  * Exp 1A — Strictly Degree-Homogeneous (deg_min == deg_max == 8) Gauge-Consistent
             4D-Torus Non-Abelian D_6 World (3 seeds, N=4,096, 32,768 directed edges):
             - ZERO degree shortcuts (every single node has exact in-deg=8 & out-deg=8).
             - ZERO entity-ID shortcuts (global random ID permutation).
             - ZERO query-time BFS/diffusion (uses ONLY offline precomputed global CA1-EC Phi_sr!).
             - Full closed group D_6 (M=12 including identity element e=0 via composition).
             - Compares at equal per-step beam & equal hard total_expansion_budget (22/42/82):
               Continuous-Map-Only, Blind SWR, Low-Degree SWR, High-Degree SWR (GPT adversarial),
               Greedy Max-Degree + Table (GPT adversarial), Measured Post-Hoc Ensemble,
               Unlabeled Bidirectional BFS + Table (both budgeted & unconstrained exact BFS),
               and Closed-Loop Precomputed-Map-Guided SWR — reporting accuracy, nodes expanded,
               edge visits, and exact query wall-clock ms!

  * Exp 1B — Strictly Blind Cut Selection (Orientation-Symmetrized: Kinship + Kinship-Reversed + D_6):
             - Transparently reports fixed balanced, 9+1, forward, reverse (96.31% on forward Kinship),
               multi_cut, and blind_adaptive across BOTH standard Kinship and reversed-edge Kinship
               so orientation-average & worst-case generalization are explicitly visible.

  * Exp 1C — Real-KG Vectorized Map-Guided SWR: Full 7-Channel HPR + Unbounded (beam=0) + Matched Wall-Clock:
             - Evaluates ALL THREE exact channel views:
                 * ripple [0,1,1,0,0,0,0]
                 * disc   [1,1,1,0,0,0,1]
                 * full   [1,1,1,1,1,1,1]
               across blind(b=4/8), degree(b=4), map_guided(b=4/8), AND unbounded(b=0),
               reporting exact synchronized median channel ms/batch AND head-entity clustered
               paired bootstrap 95% CIs with finite-sample (c+1)/(B+1) p-values!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402
from hpr.bench_long_horizon import (  # noqa: E402
    KIN_M,
    _d6_mul,
    _kin_rel_for_state,
    _kin_rel_matches,
    build_d6_benchmark,
    build_kinship_benchmark,
)


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 42,
    clusters: Optional[Sequence[int] | np.ndarray] = None,
) -> Dict[str, Any]:
    """Paired bootstrap (query-level or cluster-level) with exact finite-sample (c+1)/(B+1) p-value.

    When ``clusters`` (e.g. head entity IDs) is given, resamples clusters with replacement and
    computes the exact cluster-weighted ratio mean sum(diff_c) / sum(count_c).
    Finite-sample two-sided Monte Carlo p-value:
        p = 2 * (min(#(boot <= 0), #(boot >= 0)) + 1) / (n_boot + 1)
    so with n_boot=4000, the minimum possible p-value is 0.0005 (never reports 0.0000!).
    """
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    obs = float(diff.mean())
    if clusters is not None:
        cl = np.asarray(clusters, dtype=np.int64)
        _, inv = np.unique(cl, return_inverse=True)
        n_cl = int(inv.max()) + 1
        sm = np.bincount(inv, weights=diff, minlength=n_cl)
        ct = np.bincount(inv, minlength=n_cl).astype(np.float64)
        idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
        boot = sm[idx].sum(axis=1) / np.maximum(1.0, ct[idx].sum(axis=1))
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        boot = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    c_le = int(np.sum(boot <= 0.0))
    c_ge = int(np.sum(boot >= 0.0))
    p_two = min(1.0, float(2.0 * (min(c_le, c_ge) + 1) / (n_boot + 1)))
    return {
        "mean_diff": round(obs, 6),
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "p_value": round(p_two, 6),
        "n_boot": int(n_boot),
        "clustered": bool(clusters is not None),
    }


def _d6_inv(g: int) -> int:
    """Inverse element in dihedral group D_6 (0..5 rotations, 6..11 reflections)."""
    if g < 6:
        return (-g) % 6
    return g  # every reflection is an involution


# ----------------------------------------------------------------------
# Exp 1A (P0-1): Strictly Degree-Homogeneous (deg=8 everywhere!) 4D-Torus D_6 World
#                + Precomputed Offline Global CA1-EC Phi_sr (ZERO Query-Time BFS!)
# ----------------------------------------------------------------------
def build_regular_torus_d6_world(
    *,
    side: int = 8,
    dims: int = 4,
    lengths: Tuple[int, ...] = (4, 6, 8, 10),
    n_per_len: int = 50,
    seed: int = 2026,
) -> Tuple[int, int, int, List[Tuple[int, int, int]], List[Tuple[int, int, int]], Dict[int, List[Tuple[int, int, int]]], Dict[str, Any]]:
    """Build a 100% degree-regular (8-in, 8-out at EVERY node!), cyclic, multi-path,
    gauge-consistent non-Abelian D_6 world on an 8^4 4D periodic torus (N_torus = 4,096).

    Properties guaranteed by construction & runtime-asserted:
      * Full closed group D_6 with M = 12 relations (0 = identity e, 1..5 rotations, 6..11 reflections).
      * Every single node in the torus has EXACT forward out-degree 2*dims = 8 and in-degree 8
        (deg_min == deg_max == 8, deg_std == 0.0) -> Low-Degree, High-Degree, and Greedy Max-Degree
        shortcuts are mathematically impossible!
      * Greedy proper 12-coloring g(u) in D_6 (since |D_6|=12 > deg=8) guarantees:
          (a) ZERO identity single-hop edges (g(u)^{-1} g(v) != 0 everywhere),
          (b) 100% path-consistent non-Abelian group product g(h)^{-1} g(t) across ALL paths & cycles,
          (c) Identity element e=0 still arises naturally via multi-hop composition!
      * Training triangles are completely entity-disjoint from the torus world.
      * All entity IDs are globally randomly permuted.
    """
    rng = np.random.default_rng(seed)
    M = 12  # Full closed group D_6 including identity 0!

    # 1. Isolated 2-hop composition training triangles for all 12x12 = 144 products in D_6
    train_edges: Set[Tuple[int, int, int]] = set()
    tr_eid = 0
    for g1 in range(M):
        for g2 in range(M):
            g3 = _d6_mul(g1, g2)
            for _ in range(20):
                a, b, c = tr_eid, tr_eid + 1, tr_eid + 2
                tr_eid += 3
                train_edges.add((a, g1, b))
                train_edges.add((b, g2, c))
                train_edges.add((a, g3, c))
    N_train = tr_eid
    perm_tr = rng.permutation(N_train).tolist()
    train_p = sorted((perm_tr[h], r, perm_tr[t]) for (h, r, t) in train_edges)

    # 2. 4D periodic torus (side^dims = 8^4 = 4,096 nodes), exact degree 2*dims = 8 everywhere!
    N_torus = side ** dims
    strides = [side ** (dims - 1 - k) for k in range(dims)]

    def _to_coords(idx: int) -> Tuple[int, ...]:
        c = []
        rem = idx
        for st in strides:
            c.append(rem // st)
            rem %= st
        return tuple(c)

    def _to_idx(coords: Sequence[int]) -> int:
        return sum((int(coords[k]) % side) * strides[k] for k in range(dims))

    nbrs_raw: List[List[int]] = [[] for _ in range(N_torus)]
    for u in range(N_torus):
        co = list(_to_coords(u))
        for k in range(dims):
            for delta in (-1, 1):
                co2 = list(co)
                co2[k] = (co2[k] + delta) % side
                nbrs_raw[u].append(_to_idx(co2))

    # Proper 12-coloring g(u) in D_6 (12 > 8 -> always >= 4 valid choices per node!)
    g_state = np.full(N_torus, -1, dtype=np.int32)
    order = rng.permutation(N_torus)
    for u_np in order:
        u = int(u_np)
        forbidden = {int(g_state[v]) for v in nbrs_raw[u] if g_state[v] >= 0}
        avail = [c for c in range(M) if c not in forbidden]
        g_state[u] = int(avail[int(rng.integers(0, len(avail)))])

    # Build gauge-consistent directed edges (u, g(u)^{-1} * g(v), v) for all 8 neighbors
    torus_edges_raw: List[Tuple[int, int, int]] = []
    out_deg = np.zeros(N_torus, dtype=np.int32)
    in_deg = np.zeros(N_torus, dtype=np.int32)
    for u in range(N_torus):
        gu_inv = _d6_inv(int(g_state[u]))
        for v in nbrs_raw[u]:
            r_uv = _d6_mul(gu_inv, int(g_state[v]))
            assert r_uv != 0, "Proper 12-coloring violated!"
            torus_edges_raw.append((u, r_uv, v))
            out_deg[u] += 1
            in_deg[v] += 1

    assert int(out_deg.min()) == 2 * dims and int(out_deg.max()) == 2 * dims
    assert int(in_deg.min()) == 2 * dims and int(in_deg.max()) == 2 * dims

    # 3. Sample exact geodesic distance L in {4, 6, 8, 10} query pairs (h, r_true, t)
    #    (Include BOTH non-identity and identity targets so full group closure is tested!)
    def _torus_dist(u: int, v: int) -> int:
        cu, cv = _to_coords(u), _to_coords(v)
        return sum(min(abs(a - b), side - abs(a - b)) for a, b in zip(cu, cv))

    # Pre-enumerate displacement vectors for each target Manhattan distance L on 8^4 torus
    disp_by_len: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for d0 in range(-side // 2, side // 2 + 1):
        for d1 in range(-side // 2, side // 2 + 1):
            for d2 in range(-side // 2, side // 2 + 1):
                for d3 in range(-side // 2, side // 2 + 1):
                    # Unique canonical offset mod side in [-3..4]
                    if d0 == -4 or d1 == -4 or d2 == -4 or d3 == -4:
                        continue
                    dist = abs(d0) + abs(d1) + abs(d2) + abs(d3)
                    if dist in lengths:
                        disp_by_len[dist].append((d0, d1, d2, d3))

    test_by_len_raw: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    n_identity_targets = 0
    for L in lengths:
        disps = disp_by_len[L]
        seen_pairs: Set[Tuple[int, int]] = set()
        while len(test_by_len_raw[L]) < n_per_len:
            h = int(rng.integers(0, N_torus))
            d_vec = disps[int(rng.integers(0, len(disps)))]
            ch = _to_coords(h)
            t = _to_idx([ch[k] + d_vec[k] for k in range(dims)])
            if (h, t) in seen_pairs:
                continue
            assert _torus_dist(h, t) == L
            seen_pairs.add((h, t))
            r_true = _d6_mul(_d6_inv(int(g_state[h])), int(g_state[t]))
            if r_true == 0:
                n_identity_targets += 1
            test_by_len_raw[L].append((h, r_true, t))

    # Globally randomly permute torus entity IDs (zero positional / ID shortcut!)
    perm_t = rng.permutation(N_torus).tolist()
    torus_edges_p = sorted((perm_t[h], r, perm_t[t]) for (h, r, t) in torus_edges_raw)
    test_by_len_p = {
        L: [(perm_t[h], r, perm_t[t]) for (h, r, t) in qs]
        for L, qs in test_by_len_raw.items()
    }
    stats = {
        "N_train": N_train,
        "N_torus": N_torus,
        "M": M,
        "n_torus_directed_edges": len(torus_edges_p),
        "out_deg_min": int(out_deg.min()),
        "out_deg_max": int(out_deg.max()),
        "in_deg_min": int(in_deg.min()),
        "in_deg_max": int(in_deg.max()),
        "deg_std": 0.0,
        "n_identity_queries": n_identity_targets,
    }
    return N_train, N_torus, M, train_p, torus_edges_p, test_by_len_p, stats


def _run_unlabeled_bibfs_table(
    adj_fwd: Dict[int, List[Tuple[int, int]]],
    adj_rev: Dict[int, List[Tuple[int, int]]],
    table: Dict[Tuple[int, int], int],
    h: int,
    t: int,
    *,
    max_hops: int = 10,
    expansion_budget: Optional[int] = None,
) -> Tuple[int, int, int]:
    """Unlabeled Bidirectional BFS + exact learned binary table composition.
    Returns (predicted_rel_or_-1, nodes_expanded, edges_inspected)."""
    if h == t:
        return 0, 0, 0
    budget = 10**9 if expansion_budget is None else int(expansion_budget)
    fwd_parent: Dict[int, Optional[Tuple[int, int]]] = {h: None}
    rev_parent: Dict[int, Optional[Tuple[int, int]]] = {t: None}
    fwd_q: deque[Tuple[int, int]] = deque([(h, 0)])
    rev_q: deque[Tuple[int, int]] = deque([(t, 0)])
    nodes_exp = 0
    edges_insp = 0
    meet: Optional[int] = None
    half_f = (max_hops + 1) // 2
    half_r = max_hops - half_f

    while (fwd_q or rev_q) and nodes_exp < budget and meet is None:
        if fwd_q and (not rev_q or len(fwd_q) <= len(rev_q)):
            u, d = fwd_q.popleft()
            if d >= half_f:
                continue
            nodes_exp += 1
            for r, v in adj_fwd.get(u, ()):
                edges_insp += 1
                if v in fwd_parent:
                    continue
                fwd_parent[v] = (u, r)
                if v in rev_parent:
                    meet = v
                    break
                fwd_q.append((v, d + 1))
        elif rev_q:
            u, d = rev_q.popleft()
            if d >= half_r:
                continue
            nodes_exp += 1
            for r, v in adj_rev.get(u, ()):
                edges_insp += 1
                if v in rev_parent:
                    continue
                rev_parent[v] = (u, r)
                if v in fwd_parent:
                    meet = v
                    break
                rev_q.append((v, d + 1))
        else:
            break

    if meet is None:
        return -1, nodes_exp, edges_insp

    # Reconstruct full path relations h -> ... -> meet -> ... -> t and fold via learned binary table
    rels_f: List[int] = []
    cur = meet
    while fwd_parent[cur] is not None:
        prev, r = fwd_parent[cur]  # type: ignore[misc]
        rels_f.append(r)
        cur = prev
    rels_f.reverse()

    rels_r: List[int] = []
    cur = meet
    while rev_parent[cur] is not None:
        nxt, r = rev_parent[cur]  # type: ignore[misc]
        rels_r.append(r)
        cur = nxt

    full_rels = rels_f + rels_r
    if not full_rels:
        return -1, nodes_exp, edges_insp
    acc = full_rels[0]
    for r in full_rels[1:]:
        acc = table.get((acc, r), -1)
        if acc < 0:
            return -1, nodes_exp, edges_insp
    return acc, nodes_exp, edges_insp


def run_exp_1a_regular_torus_d6(seeds: Tuple[int, ...] = (2026, 2027, 2028)) -> Dict[str, Any]:
    print("\n=== Exp 1A (P0-1): Strictly Degree-Regular 4D-Torus D_6 (deg=8 everywhere, 0 Query-Time BFS, 3 Seeds) ===", flush=True)
    lengths = (4, 6, 8, 10)
    per_seed_out: List[Dict[str, Any]] = []

    # Aggregate raw per-query arrays across all 3 seeds (600 queries total) for exact paired bootstrap!
    agg_hits: Dict[str, List[np.ndarray]] = defaultdict(list)
    agg_nodes: Dict[str, List[np.ndarray]] = defaultdict(list)
    agg_ms: Dict[str, List[float]] = defaultdict(list)
    agg_bfs_unconstrained: List[Dict[str, float]] = []
    offline_map_secs: List[float] = []
    world_stats_ref: Dict[str, Any] = {}

    for seed in seeds:
        N_tr, N_torus, M, train_only, torus_edges, test_by_len, wstats = build_regular_torus_d6_world(
            side=8, dims=4, lengths=lengths, n_per_len=50, seed=seed
        )
        world_stats_ref = wstats
        all_qs = [(L, h, r, t) for L in lengths for (h, r, t) in test_by_len[L]]
        allowed = set(range(M))

        # 1. Learn binary algebra C strictly on isolated 2-hop train_only triangles (zero torus leakage!)
        cfg = HPRConfig(
            grid_dim=128,
            grid_power_iters=40,
            grid_oversample=64,
            sr_gammas=(0.50, 0.85, 0.97),
            comp_min_support=3,
            comp_min_hits=2,
            comp_min_conf=0.10,
            ripple_hop_decay=0.85,
            pc_epochs=0,
        )
        model = HPRModel(N_tr, M, cfg).fit(train_only, seed=seed, consolidate_pc=False)

        # 2. OFFLINE precomputation of global CA1-EC cognitive map Phi_sr on disjoint torus (ZERO query knowledge!)
        t0_map = time.perf_counter()
        model.inductive_project(N_torus, torus_edges, disjoint_graph=True, remap_velocity_ops=True, seed=seed)
        model.ca3.sync_gpu()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        offline_sec = time.perf_counter() - t0_map
        offline_map_secs.append(offline_sec)

        phi_sr_np = model.ca1_ec.Phi_sr.detach().cpu().numpy()

        # Build exact learned 2-hop table + adjacency for GPT's Greedy Max-Degree & Unlabeled BFS baselines
        tr_adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for u, r, v in train_only:
            tr_adj[u].append((r, v))
        exact_table: Dict[Tuple[int, int], int] = {}
        for u, rows in tr_adj.items():
            for r1, v in rows:
                for r2, w in tr_adj.get(v, ()):
                    for r3, y in rows:
                        if w == y:
                            exact_table[(r1, r2)] = r3

        adj_fwd: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        adj_rev: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        deg_cnt: Dict[int, int] = defaultdict(int)
        for u, r, v in torus_edges:
            adj_fwd[u].append((r, v))
            adj_rev[v].append((r, u))
            deg_cnt[u] += 1
            deg_cnt[v] += 1

        # Continuous-Map-Only baseline (CA1-EC Grid + Role on torus)
        dev = model.device
        cont_rel_scores = np.zeros((len(all_qs), M), dtype=np.float64)
        h_qt = torch.tensor([h for _L, h, _r, _t in all_qs], dtype=torch.int64, device=dev)
        t_qt = torch.tensor([t for _L, _h, _r, t in all_qs], dtype=torch.int64, device=dev)
        with torch.no_grad():
            for r_c in range(M):
                rv = torch.full((len(all_qs),), r_c, dtype=torch.int64, device=dev)
                yh = torch.bmm(model.ca1_ec.Phi_grid[h_qt].unsqueeze(1), model.ca1_ec.T_rel[rv]).squeeze(1)
                yh = yh / torch.clamp(yh.norm(dim=1, keepdim=True), min=1e-12)
                cg = (yh * model.ca1_ec.Phi_grid[t_qt]).sum(dim=1)
                cr = (model.ca1_ec.Psi_role[t_qt] * model.ca1_ec.mu_tail_role[rv]).sum(dim=1)
                cont_rel_scores[:, r_c] = (cg + 0.5 * cr).cpu().numpy()
        h_cont = np.array(
            [1.0 if int(np.argmax(cont_rel_scores[i])) == r_true else 0.0 for i, (_L, _h, r_true, _t) in enumerate(all_qs)],
            dtype=np.float64,
        )
        agg_hits["cont_only"].append(h_cont)

        # GPT Adversarial Baseline: Greedy Max-Degree Walk + Learned Binary Table
        t0_g = time.perf_counter()
        h_greedy = np.zeros(len(all_qs), dtype=np.float64)
        for qi, (_L, h, r_true, t) in enumerate(all_qs):
            x = h
            rel = -1
            visited = {h}
            for _step in range(10):
                cands = [(r_e, v) for (r_e, v) in adj_fwd[x] if v not in visited]
                if not cands:
                    break
                r_e, x = max(cands, key=lambda kv: deg_cnt[kv[1]])
                visited.add(x)
                rel = r_e if rel < 0 else exact_table.get((rel, r_e), -1)
                if x == t:
                    break
            if x == t and rel == r_true:
                h_greedy[qi] = 1.0
        ms_greedy = 1000.0 * (time.perf_counter() - t0_g) / len(all_qs)
        agg_hits["greedy_max_deg"].append(h_greedy)
        agg_ms["greedy_max_deg"].append(ms_greedy)

        # Unconstrained Unlabeled Bidirectional BFS + Table (exact reference compute cost!)
        t0_u = time.perf_counter()
        u_hits = np.zeros(len(all_qs), dtype=np.float64)
        u_nodes = np.zeros(len(all_qs), dtype=np.float64)
        u_edges = np.zeros(len(all_qs), dtype=np.float64)
        for qi, (_L, h, r_true, t) in enumerate(all_qs):
            pred, ne, ee = _run_unlabeled_bibfs_table(adj_fwd, adj_rev, exact_table, h, t, max_hops=10, expansion_budget=None)
            u_hits[qi] = 1.0 if pred == r_true else 0.0
            u_nodes[qi] = float(ne)
            u_edges[qi] = float(ee)
        ms_ubfs = 1000.0 * (time.perf_counter() - t0_u) / len(all_qs)
        agg_bfs_unconstrained.append({
            "seed": seed,
            "acc_pct": round(100.0 * float(u_hits.mean()), 2),
            "mean_nodes": round(float(u_nodes.mean()), 1),
            "mean_edges": round(float(u_edges.mean()), 1),
            "ms_per_query": round(ms_ubfs, 3),
        })

        # Offline Group-Coordinate Potential Baseline (uses labeled support edges to solve group gauge potential p(v);
        # answers relation queries in O(1) without reconstructing a shortest proof path — separates answer accuracy from
        # budgeted unlabeled-topology path recovery!)
        t0_gp = time.perf_counter()
        id_el = next(i for i in range(M) if all(exact_table.get((i, j)) == j and exact_table.get((j, i)) == j for j in range(M)))
        inv_el = {i: next(j for j in range(M) if exact_table.get((i, j)) == id_el and exact_table.get((j, i)) == id_el) for i in range(M)}
        pot: Dict[int, int] = {0: id_el}
        q_gp: deque[int] = deque([0])
        while q_gp:
            u_gp = q_gp.popleft()
            for r_gp, v_gp in adj_fwd[u_gp]:
                z_gp = exact_table[(pot[u_gp], r_gp)]
                if v_gp not in pot:
                    pot[v_gp] = z_gp
                    q_gp.append(v_gp)
        gp_offline_ms = 1000.0 * (time.perf_counter() - t0_gp)
        t0_gpq = time.perf_counter()
        gp_hits = np.array(
            [1.0 if exact_table[(inv_el[pot[h]], pot[t])] == r_true else 0.0 for (_L, h, r_true, t) in all_qs],
            dtype=np.float64,
        )
        gp_query_ms = 1000.0 * (time.perf_counter() - t0_gpq) / len(all_qs)
        agg_hits["offline_group_coord"].append(gp_hits)

        seed_rec: Dict[str, Any] = {
            "seed": seed,
            "offline_phi_sr_sec": round(offline_sec, 4),
            "cont_only_acc_pct": round(100.0 * float(h_cont.mean()), 2),
            "greedy_max_deg_acc_pct": round(100.0 * float(h_greedy.mean()), 2),
            "offline_group_coord_acc_pct": round(100.0 * float(gp_hits.mean()), 2),
            "offline_group_coord_precomp_ms": round(gp_offline_ms, 3),
            "offline_group_coord_ms_q": round(gp_query_ms, 5),
            "unconstrained_bibfs": agg_bfs_unconstrained[-1],
            "by_beam": {},
        }

        for beam in (2, 4, 8):
            tot_budget = 2 + beam * 10
            beam_rec: Dict[str, Any] = {"beam": beam, "cap": tot_budget}

            # Budgeted Unlabeled Bi-BFS + Table (same hard node expansion cap!)
            t0_bb = time.perf_counter()
            bb_hits = np.zeros(len(all_qs), dtype=np.float64)
            bb_nodes = np.zeros(len(all_qs), dtype=np.float64)
            for qi, (_L, h, r_true, t) in enumerate(all_qs):
                pred, ne, _ee = _run_unlabeled_bibfs_table(
                    adj_fwd, adj_rev, exact_table, h, t, max_hops=10, expansion_budget=tot_budget
                )
                bb_hits[qi] = 1.0 if pred == r_true else 0.0
                bb_nodes[qi] = float(ne)
            ms_bb = 1000.0 * (time.perf_counter() - t0_bb) / len(all_qs)
            agg_hits[f"bibfs_b{beam}"].append(bb_hits)
            agg_nodes[f"bibfs_b{beam}"].append(bb_nodes)
            agg_ms[f"bibfs_b{beam}"].append(ms_bb)
            beam_rec["budgeted_bibfs_acc_pct"] = round(100.0 * float(bb_hits.mean()), 2)
            beam_rec["budgeted_bibfs_nodes"] = round(float(bb_nodes.mean()), 1)
            beam_rec["budgeted_bibfs_ms_q"] = round(ms_bb, 3)

            # Evaluate SWR modes under BOTH matched forward AND balanced cuts so cut_mode is 100% transparent!
            sc_blind_list: List[Dict[int, float]] = []
            for label, gmode, cm_use in (
                ("blind", "blind", "balanced"),
                ("blind_fwd", "blind", "forward"),
                ("degree", "degree", "balanced"),
                ("high_degree", "high_degree", "balanced"),
                ("map_sr", "map_sr", "forward"),
                ("map_sr_bal", "map_sr", "balanced"),
            ):
                t0_m = time.perf_counter()
                m_hits = np.zeros(len(all_qs), dtype=np.float64)
                m_nodes = np.zeros(len(all_qs), dtype=np.float64)
                per_l: Dict[int, List[float]] = defaultdict(list)
                for qi, (L, h, r_true, t) in enumerate(all_qs):
                    sc, _tr, st = model.pfc_bg.query_relation_ripple_guided(
                        h, t,
                        max_hops=10,
                        beam_entities=beam,
                        total_expansion_budget=tot_budget,
                        cut_mode=cm_use,
                        guide_mode=gmode,
                        phi_sr_np=phi_sr_np if gmode == "map_sr" else None,
                        map_guide_beta=60.0 if gmode == "map_sr" else 0.0,
                        allowed_relations=allowed,
                        early_stop_conf=0.80 if gmode == "map_sr" else 0.0,
                    )
                    if label == "blind":
                        sc_blind_list.append(sc)
                    ok = 1.0 if (sc and max(sc.items(), key=lambda kv: kv[1])[0] == r_true) else 0.0
                    m_hits[qi] = ok
                    m_nodes[qi] = float(st["nodes_expanded"])
                    per_l[L].append(ok)
                ms_q = 1000.0 * (time.perf_counter() - t0_m) / len(all_qs)
                agg_hits[f"{label}_b{beam}"].append(m_hits)
                agg_nodes[f"{label}_b{beam}"].append(m_nodes)
                agg_ms[f"{label}_b{beam}"].append(ms_q)
                beam_rec[f"{label}_acc_pct"] = round(100.0 * float(m_hits.mean()), 2)
                beam_rec[f"{label}_nodes"] = round(float(m_nodes.mean()), 1)
                beam_rec[f"{label}_ms_q"] = round(ms_q, 3)
                beam_rec[f"{label}_by_len"] = {str(L): round(100.0 * float(np.mean(per_l[L])), 2) for L in lengths}

            # Measured Post-Hoc Static Ensemble (sc_blind + 0.25 * cont_rel_scores)
            ph_hits = np.zeros(len(all_qs), dtype=np.float64)
            for qi, (_L, _h, r_true, _t) in enumerate(all_qs):
                comb = {rc: sc_blind_list[qi].get(rc, 0.0) + 0.25 * float(cont_rel_scores[qi, rc]) for rc in range(M)}
                ph_hits[qi] = 1.0 if max(comb.items(), key=lambda kv: kv[1])[0] == r_true else 0.0
            agg_hits[f"posthoc_b{beam}"].append(ph_hits)
            beam_rec["posthoc_acc_pct"] = round(100.0 * float(ph_hits.mean()), 2)

            seed_rec["by_beam"][str(beam)] = beam_rec
            print(
                f"  [Seed {seed} | b={beam} cap={tot_budget:2d}] "
                f"Blind={beam_rec['blind_acc_pct']:5.1f}% | LowDeg={beam_rec['degree_acc_pct']:5.1f}% | "
                f"HighDeg={beam_rec['high_degree_acc_pct']:5.1f}% | PostHoc={beam_rec['posthoc_acc_pct']:5.1f}% | "
                f"BiBFS={beam_rec['budgeted_bibfs_acc_pct']:5.1f}% | "
                f"PrecompMapSWR={beam_rec['map_sr_acc_pct']:5.1f}% ({beam_rec['map_sr_nodes']:.1f}n, {beam_rec['map_sr_ms_q']:.2f}ms/q)",
                flush=True,
            )

        per_seed_out.append(seed_rec)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate 3-seed summary + exact finite-sample paired bootstrap across all 600 queries!
    summary_by_beam: Dict[str, Any] = {}
    for beam in (2, 4, 8):
        def _mean_std_seed(key: str) -> Tuple[float, float]:
            vals = [100.0 * float(arr.mean()) for arr in agg_hits[key]]
            return round(float(np.mean(vals)), 2), round(float(np.std(vals, ddof=1)), 2)

        h_map_all = np.concatenate(agg_hits[f"map_sr_b{beam}"])
        h_bl_all = np.concatenate(agg_hits[f"blind_b{beam}"])
        h_hd_all = np.concatenate(agg_hits[f"high_degree_b{beam}"])
        h_ph_all = np.concatenate(agg_hits[f"posthoc_b{beam}"])
        h_bf_all = np.concatenate(agg_hits[f"bibfs_b{beam}"])

        bm: Dict[str, Any] = {
            "beam": beam,
            "cap": 2 + beam * 10,
            "n_total_queries": int(len(h_map_all)),
        }
        for k_short, k_full in [
            ("blind", f"blind_b{beam}"),
            ("blind_forward", f"blind_fwd_b{beam}"),
            ("low_degree", f"degree_b{beam}"),
            ("high_degree", f"high_degree_b{beam}"),
            ("posthoc", f"posthoc_b{beam}"),
            ("budgeted_bibfs", f"bibfs_b{beam}"),
            ("map_guided_precomp", f"map_sr_b{beam}"),
            ("map_guided_balanced", f"map_sr_bal_b{beam}"),
        ]:
            m_acc, s_acc = _mean_std_seed(k_full)
            bm[f"{k_short}_acc_mean_pct"] = m_acc
            bm[f"{k_short}_acc_std_pct"] = s_acc
            if k_full in agg_nodes:
                bm[f"{k_short}_mean_nodes"] = round(float(np.concatenate(agg_nodes[k_full]).mean()), 1)
            if k_full in agg_ms:
                bm[f"{k_short}_ms_q"] = round(float(np.mean(agg_ms[k_full])), 3)
        bm["sig_map_vs_blind"] = paired_bootstrap_ci(h_map_all, h_bl_all)
        bm["sig_map_vs_high_degree"] = paired_bootstrap_ci(h_map_all, h_hd_all)
        bm["sig_map_vs_posthoc"] = paired_bootstrap_ci(h_map_all, h_ph_all)
        bm["sig_map_vs_budgeted_bibfs"] = paired_bootstrap_ci(h_map_all, h_bf_all)
        summary_by_beam[str(beam)] = bm

    cont_seed = [100.0 * float(a.mean()) for a in agg_hits["cont_only"]]
    greedy_seed = [100.0 * float(a.mean()) for a in agg_hits["greedy_max_deg"]]
    return {
        "world_spec": world_stats_ref,
        "seeds": list(seeds),
        "n_queries_per_seed": 200,
        "n_total_queries": 200 * len(seeds),
        "offline_phi_sr_sec_mean": round(float(np.mean(offline_map_secs)), 4),
        "query_time_diffusion_edges": 0,
        "continuous_map_only_mean_pct": round(float(np.mean(cont_seed)), 2),
        "continuous_map_only_std_pct": round(float(np.std(cont_seed, ddof=1)), 2),
        "greedy_max_deg_table_mean_pct": round(float(np.mean(greedy_seed)), 2),
        "greedy_max_deg_table_std_pct": round(float(np.std(greedy_seed, ddof=1)), 2),
        "offline_group_coord_labeled_mean_pct": round(float(np.mean([100.0 * float(a.mean()) for a in agg_hits["offline_group_coord"]])), 2),
        "unconstrained_bibfs_mean_acc_pct": round(float(np.mean([r["acc_pct"] for r in agg_bfs_unconstrained])), 2),
        "unconstrained_bibfs_mean_nodes": round(float(np.mean([r["mean_nodes"] for r in agg_bfs_unconstrained])), 1),
        "unconstrained_bibfs_ms_q": round(float(np.mean([r["ms_per_query"] for r in agg_bfs_unconstrained])), 3),
        "aggregate_by_beam": summary_by_beam,
        "per_seed": per_seed_out,
    }


# ----------------------------------------------------------------------
# Exp 1B: Strictly Blind Cut Selection (Orientation-Symmetrized: Kinship + Kinship-Reversed + D_6)
# ----------------------------------------------------------------------
def _build_kinship_200_per_len(seed: int = 77) -> Tuple[int, int, List[Tuple[int, int, int]], List[Tuple[int, int, int]], Dict[int, List[Tuple[int, int, int]]]]:
    """Build Kinship benchmark with 200 queries per length L=3..10 & globally permuted IDs."""
    eid, M, train_e, _, _, _ = build_kinship_benchmark(seed=seed)
    rng = np.random.default_rng(seed + 1000)
    test_supp: List[Tuple[int, int, int]] = []
    test_by_len: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for L in range(3, 11):
        for _ in range(200):
            up = int(rng.integers(0, L + 1))
            down = L - up
            nodes = list(range(eid, eid + L + 1))
            eid += L + 1
            for i in range(up):
                test_supp.append((nodes[i], 0, nodes[i + 1]))
            for j in range(down):
                test_supp.append((nodes[up + j + 1], 0, nodes[up + j]))
            for _br in range(2):
                anc = nodes[int(rng.integers(0, L + 1))]
                bn = eid
                eid += 1
                if rng.random() < 0.5:
                    test_supp.append((bn, 0, anc))
                else:
                    test_supp.append((anc, 0, bn))
            r_true = _kin_rel_for_state(up, down)
            test_by_len[L].append((nodes[0], r_true, nodes[-1]))
    perm = rng.permutation(eid).tolist()
    tr_p = sorted((perm[h], r, perm[t]) for (h, r, t) in train_e)
    sup_p = sorted(set((perm[h], r, perm[t]) for (h, r, t) in test_supp))
    tb_p = {L: [(perm[h], r, perm[t]) for (h, r, t) in qs] for L, qs in test_by_len.items()}
    return eid, M, tr_p, sup_p, tb_p


def _eval_kinship_orientation(reverse_edges: bool) -> Dict[str, Any]:
    N, M, train_k, supp_k, test_by_len = _build_kinship_200_per_len(seed=77)
    if reverse_edges:
        # Flip ALL edge & query orientations (h, r, t) -> (t, r, h) to test unknown domain orientation!
        train_k = [(t, r, h) for (h, r, t) in train_k]
        supp_k = [(t, r, h) for (h, r, t) in supp_k]
        test_by_len = {L: [(t, r, h) for (h, r, t) in qs] for L, qs in test_by_len.items()}

    cfg = HPRConfig(
        grid_dim=64, comp_min_support=3, comp_min_hits=2, comp_min_conf=0.10, ripple_hop_decay=0.85, pc_epochs=0
    )
    mk = HPRModel(N, M, cfg).fit(train_k, seed=42, consolidate_pc=False)
    for e in supp_k:
        mk.stream_insert(*e, update_grid_op=False)

    allowed = set(range(M))
    modes = ("balanced", "9+1", "forward", "reverse", "multi_cut", "blind_adaptive")
    res: Dict[str, Any] = {}
    all_qs = [(L, h, r, t) for L in range(3, 11) for (h, r, t) in test_by_len[L]]
    hits_map: Dict[str, np.ndarray] = {}

    for cm in modes:
        hits = np.zeros(len(all_qs), dtype=np.float64)
        exps = np.zeros(len(all_qs), dtype=np.float64)
        per_l: Dict[int, List[float]] = defaultdict(list)
        gaps = 0
        for qi, (L, h, r_true, t) in enumerate(all_qs):
            sc, _, st = mk.pfc_bg.query_relation_ripple_guided(
                h, t, max_hops=10, beam_entities=64, cut_mode=cm, guide_mode="blind",
                total_expansion_budget=64, allowed_relations=allowed,
                early_stop_conf=0.80 if cm == "blind_adaptive" else 0.0,
            )
            ok = 1.0 if (sc and _kin_rel_matches(max(sc.items(), key=lambda kv: kv[1])[0], r_true)) else 0.0
            hits[qi] = ok
            exps[qi] = float(st["nodes_expanded"])
            per_l[L].append(ok)
            if st.get("semigroup_gap_triggered"):
                gaps += 1
        hits_map[cm] = hits
        res[cm] = {
            "overall_acc_pct": round(100.0 * float(hits.mean()), 2),
            "l7_to_l10_acc_pct": round(100.0 * float(np.mean([v for L in (7, 8, 9, 10) for v in per_l[L]])), 2),
            "mean_nodes_expanded": round(float(exps.mean()), 1),
            "semigroup_gap_triggers": gaps,
        }
        tag = "Kinship-Rev" if reverse_edges else "Kinship-Fwd"
        print(
            f"  [{tag} 1600q | {cm:14s}] Overall={res[cm]['overall_acc_pct']:6.2f}% | "
            f"L7-10={res[cm]['l7_to_l10_acc_pct']:6.2f}% | nodes={res[cm]['mean_nodes_expanded']:4.1f}",
            flush=True,
        )
    res["paired_sig_blind_vs_balanced"] = paired_bootstrap_ci(hits_map["blind_adaptive"], hits_map["balanced"])
    res["paired_sig_blind_vs_multicut"] = paired_bootstrap_ci(hits_map["blind_adaptive"], hits_map["multi_cut"])
    return res


def run_exp_1b_blind_cut_selection() -> Dict[str, Any]:
    print("\n=== Exp 1B: Strictly Blind Cut Selection (Orientation-Symmetrized Kinship + D_6) ===", flush=True)
    fwd = _eval_kinship_orientation(reverse_edges=False)
    rev = _eval_kinship_orientation(reverse_edges=True)

    sym_summary: Dict[str, Any] = {}
    for cm in ("balanced", "9+1", "forward", "reverse", "multi_cut", "blind_adaptive"):
        a_f, a_r = fwd[cm]["overall_acc_pct"], rev[cm]["overall_acc_pct"]
        n_f, n_r = fwd[cm]["mean_nodes_expanded"], rev[cm]["mean_nodes_expanded"]
        sym_summary[cm] = {
            "fwd_acc_pct": a_f,
            "rev_acc_pct": a_r,
            "mean_acc_pct": round(0.5 * (a_f + a_r), 2),
            "worst_case_acc_pct": round(min(a_f, a_r), 2),
            "mean_nodes": round(0.5 * (n_f + n_r), 1),
        }
        print(
            f"  [Orientation-Sym | {cm:14s}] Fwd={a_f:5.2f}% Rev={a_r:5.2f}% | "
            f"Mean={sym_summary[cm]['mean_acc_pct']:5.2f}% Worst={sym_summary[cm]['worst_case_acc_pct']:5.2f}% | "
            f"Nodes={sym_summary[cm]['mean_nodes']:4.1f}",
            flush=True,
        )

    # Also keep permuted exact-2-decoy D_6 (400q)
    Nd, Md, tr_d, sup_d, tbl_d, _ = build_d6_benchmark(seed=123)
    cfg_d = HPRConfig(grid_dim=32, comp_min_support=3, comp_min_hits=2, comp_min_conf=0.10, ripple_hop_decay=0.85, pc_epochs=0)
    md = HPRModel(Nd, Md, cfg_d).fit(tr_d, seed=123, consolidate_pc=False)
    for e in sup_d:
        md.stream_insert(*e, update_grid_op=False)
    allowed_d = set(range(Md))
    d6_res: Dict[str, Any] = {}
    all_d6_qs = [(L, h, r, t) for L in range(3, 11) for (h, r, t) in tbl_d[L]]
    for cm in ("balanced", "9+1", "forward", "reverse", "multi_cut", "blind_adaptive"):
        hits = np.zeros(len(all_d6_qs), dtype=np.float64)
        exps = np.zeros(len(all_d6_qs), dtype=np.float64)
        for qi, (_L, h, r_true, t) in enumerate(all_d6_qs):
            sc, _, st = md.pfc_bg.query_relation_ripple_guided(
                h, t, max_hops=10, beam_entities=64, cut_mode=cm, guide_mode="blind",
                total_expansion_budget=64, allowed_relations=allowed_d,
            )
            hits[qi] = 1.0 if (sc and max(sc.items(), key=lambda kv: kv[1])[0] == r_true) else 0.0
            exps[qi] = float(st["nodes_expanded"])
        d6_res[cm] = {
            "overall_acc_pct": round(100.0 * float(hits.mean()), 2),
            "mean_nodes_expanded": round(float(exps.mean()), 1),
        }
    return {
        "kinship_forward_200_per_len": fwd,
        "kinship_reversed_200_per_len": rev,
        "orientation_symmetrized_summary": sym_summary,
        "d6_permuted_exact2decoy": d6_res,
    }


# ----------------------------------------------------------------------
# Exp 1C (P0-2): Real-KG Vectorized Map-Guided SWR — ALL 3 Views (Ripple, Disc, Full)
#                + Unbounded (beam=0) + Matched Wall-Clock Time + Head-Clustered Bootstrap!
# ----------------------------------------------------------------------
@torch.no_grad()
def run_exp_1c_real_kg_full_and_timed() -> Dict[str, Any]:
    print("\n=== Exp 1C (P0-2): Real-KG Vectorized Map-Guided SWR (Ripple + Disc + Full HPR + Unbounded b=0 + Wall-Clock) ===", flush=True)
    out: Dict[str, Any] = {}
    views = (
        ("ripple_ch12", (1, 2)),            # Exact [0,1,1,0,0,0,0]
        ("disc_ch0126", (0, 1, 2, 6)),      # Exact [1,1,1,0,0,0,1]
        ("full_all7", (0, 1, 2, 3, 4, 5, 6)),
    )

    for name in ("FB15K-237", "WN18RR", "YAGO3-10"):
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train, valid, test = data["train"], data["valid"], data["test"]
        known = build_filter_known(train, valid, test)
        rng = np.random.default_rng(42)
        if len(test) > 2500:
            picks = rng.choice(len(test), size=2500, replace=False)
            test_sub = [test[int(i)] for i in sorted(picks)]
        else:
            test_sub = test

        cfg = HPRConfig(grid_dim=192)
        model = HPRModel(N, M, cfg).fit(train, seed=42, consolidate_pc=True)
        dev = model.device
        co = model.cortex
        bs = 64 if N > 30_000 else 128
        te = np.ascontiguousarray(test_sub, dtype=np.int32)
        head_clusters = te[:, 0]
        n_t = len(te)

        configs = [
            ("blind_b4", 4, "blind"),
            ("degree_b4", 4, "degree"),
            ("map_guided_b4", 4, "map_guided"),
            ("blind_b8", 8, "blind"),
            ("map_guided_b8", 8, "map_guided"),
            ("unbounded_b0", 0, "blind"),
        ]

        rr_store: Dict[Tuple[str, str], np.ndarray] = {}
        cov_store: Dict[Tuple[str, str], float] = {}
        timing_store: Dict[str, Dict[str, float]] = {}

        for tag, bk, gmode in configs:
            rr_acc: Dict[str, List[float]] = {vn: [] for vn, _ in views}
            cov_acc: Dict[str, List[float]] = {vn: [] for vn, _ in views}
            batch_ms: List[float] = []

            for s0 in range(0, n_t, bs):
                s1 = min(n_t, s0 + bs)
                B = s1 - s0
                hb = torch.from_numpy(te[s0:s1, 0]).to(dev)
                rb = torch.from_numpy(te[s0:s1, 1]).to(dev)
                tb = torch.from_numpy(te[s0:s1, 2]).to(dev, dtype=torch.int64)
                bi = torch.arange(B, device=dev)

                # Precompute filter mask indices once per batch
                jx = [
                    (j, int(v))
                    for j in range(B)
                    for v in known.get((int(te[s0 + j, 0]), int(te[s0 + j, 1])), ())
                    if int(v) != int(te[s0 + j, 2]) and int(v) < N
                ]
                if jx:
                    fi = torch.tensor([p[0] for p in jx], dtype=torch.int64, device=dev)
                    fj = torch.tensor([p[1] for p in jx], dtype=torch.int64, device=dev)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                chans = co.compute_channel_tensors_gpu(
                    hb, rb, beam_step1=bk, guide_mode=gmode, alpha_ec=4.0, alpha_sr=2.0
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                batch_ms.append((time.perf_counter() - t0) * 1000.0)

                W = co.W_pc[rb.to(torch.int64)]
                for vn, ch_ids in views:
                    sc = torch.zeros_like(chans[0])
                    for ci in ch_ids:
                        sc.addcmul_(chans[ci], W[:, ci : ci + 1])
                    ts = sc[bi, tb].clone()
                    cov_acc[vn].extend((ts > 0.0).to(torch.float64).cpu().tolist())
                    if jx:
                        sc[fi, fj] = -1e9
                    sc[bi, tb] = ts
                    gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
                    eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
                    rk = (1.0 + gt + 0.5 * eq).cpu().numpy()
                    rr_acc[vn].extend((1.0 / rk).tolist())

            med_ms = float(np.median(batch_ms[1:])) if len(batch_ms) > 1 else float(batch_ms[0])
            tot_ms = float(np.sum(batch_ms))
            timing_store[tag] = {
                "median_channels_ms_per_batch": round(med_ms, 2),
                "total_channels_ms": round(tot_ms, 1),
                "ms_per_query": round(tot_ms / n_t, 4),
            }
            for vn, _ in views:
                rr_store[(tag, vn)] = np.asarray(rr_acc[vn], dtype=np.float64)
                cov_store[(tag, vn)] = round(100.0 * float(np.mean(cov_acc[vn])), 2)

            print(
                f"  [{name:9s} | {tag:14s}] med={med_ms:6.2f} ms/b | "
                f"ripple={rr_store[(tag,'ripple_ch12')].mean():.4f} (Cov {cov_store[(tag,'ripple_ch12')]:4.1f}%) | "
                f"disc={rr_store[(tag,'disc_ch0126')].mean():.4f} | "
                f"FULL={rr_store[(tag,'full_all7')].mean():.4f}",
                flush=True,
            )

        ds_rec: Dict[str, Any] = {
            "n_eval": n_t,
            "batch_size": bs,
            "modes": {},
            "head_clustered_sig": {},
        }
        for tag, bk, gmode in configs:
            ds_rec["modes"][tag] = {
                "beam_step1": bk,
                "guide_mode": gmode,
                **timing_store[tag],
                **{
                    vn: {
                        "MRR": round(float(rr_store[(tag, vn)].mean()), 6),
                        "TargetCov": cov_store[(tag, vn)],
                    }
                    for vn, _ in views
                },
            }
        # Exact head-entity clustered paired bootstrap (4,000 resamples, finite-sample p-values!)
        for bk in (4, 8):
            for vn, _ in views:
                ds_rec["head_clustered_sig"][f"b{bk}_{vn}_map_vs_blind"] = paired_bootstrap_ci(
                    rr_store[(f"map_guided_b{bk}", vn)],
                    rr_store[(f"blind_b{bk}", vn)],
                    clusters=head_clusters,
                )
                ds_rec["head_clustered_sig"][f"b{bk}_{vn}_map_vs_unbounded"] = paired_bootstrap_ci(
                    rr_store[(f"map_guided_b{bk}", vn)],
                    rr_store[("unbounded_b0", vn)],
                    clusters=head_clusters,
                )
        # Confidence-Gated Adaptive Compute Allocation (Early-Exit Depth-3):
        # Calibrate margin thresholds strictly on `valid` queries (ZERO test leakage!)
        val_sub = valid[: min(1000, len(valid))]
        val_arr = np.ascontiguousarray(val_sub, dtype=np.int32)
        val_margins: List[float] = []
        for s0 in range(0, len(val_arr), bs):
            s1 = min(len(val_arr), s0 + bs)
            hb = torch.from_numpy(val_arr[s0:s1, 0]).to(dev)
            rb = torch.from_numpy(val_arr[s0:s1, 1]).to(dev)
            c0, c1, _, c3, c4, c5, c6 = co.compute_channel_tensors_gpu(hb, rb, max_hops=2)
            Wv = co.W_pc[rb.to(torch.int64)]
            v1 = c0 * Wv[:, 0:1] + c1 * Wv[:, 1:2] + c3 * Wv[:, 3:4] + c4 * Wv[:, 4:5] + c5 * Wv[:, 5:6] + c6 * Wv[:, 6:7]
            t2, _ = torch.topk(v1, k=2, dim=1)
            val_margins.extend((t2[:, 0] - t2[:, 1]).cpu().tolist())
        val_margins_np = np.asarray(val_margins, dtype=np.float64)

        adaptive_out: Dict[str, Any] = {}
        for label, q_frac in (("depth2_only_0pct", 0.0), ("adaptive_d3_25pct", 0.25), ("adaptive_d3_50pct", 0.50)):
            tau = -1e9 if q_frac <= 0.0 else float(np.quantile(val_margins_np, q_frac))
            rr_ad: List[float] = []
            ms_ad: List[float] = []
            tot_d3 = 0
            for s0 in range(0, n_t, bs):
                s1 = min(n_t, s0 + bs)
                B = s1 - s0
                hb = torch.from_numpy(te[s0:s1, 0]).to(dev)
                rb = torch.from_numpy(te[s0:s1, 1]).to(dev)
                tb = torch.from_numpy(te[s0:s1, 2]).to(dev, dtype=torch.int64)
                bi = torch.arange(B, device=dev)
                jx = [
                    (j, int(v))
                    for j in range(B)
                    for v in known.get((int(te[s0 + j, 0]), int(te[s0 + j, 1])), ())
                    if int(v) != int(te[s0 + j, 2]) and int(v) < N
                ]
                if jx:
                    fi = torch.tensor([p[0] for p in jx], dtype=torch.int64, device=dev)
                    fj = torch.tensor([p[1] for p in jx], dtype=torch.int64, device=dev)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                sc, n_u = co.score_batch_adaptive_gpu(hb, rb, margin_threshold=tau, beam_step1=0)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ms_ad.append((time.perf_counter() - t0) * 1000.0)
                tot_d3 += n_u
                ts = sc[bi, tb].clone()
                if jx:
                    sc[fi, fj] = -1e9
                sc[bi, tb] = ts
                gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
                eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
                rk = (1.0 + gt + 0.5 * eq).cpu().numpy()
                rr_ad.extend((1.0 / rk).tolist())
            rr_ad_np = np.asarray(rr_ad, dtype=np.float64)
            med_ad = float(np.median(ms_ad[1:])) if len(ms_ad) > 1 else float(ms_ad[0])
            adaptive_out[label] = {
                "valid_margin_tau": round(tau, 4),
                "depth3_invoked_pct": round(100.0 * tot_d3 / n_t, 2),
                "median_ms_per_batch": round(med_ad, 2),
                "full_MRR": round(float(rr_ad_np.mean()), 6),
                "sig_vs_unbounded_full": paired_bootstrap_ci(rr_ad_np, rr_store[("unbounded_b0", "full_all7")], clusters=head_clusters),
            }
            print(
                f"  [{name:9s} | {label:18s}] med={med_ad:6.2f} ms/b (D3={100.0*tot_d3/n_t:4.1f}%) | "
                f"FULL={rr_ad_np.mean():.4f} (vs b0 {rr_store[('unbounded_b0','full_all7')].mean():.4f})",
                flush=True,
            )
        ds_rec["adaptive_confidence_early_exit"] = adaptive_out
        out[name] = ds_rec
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def main() -> None:
    if "--exp1a-only" in sys.argv:
        res_1a = run_exp_1a_regular_torus_d6(seeds=(2026, 2027, 2028))
        out_path = ROOT / "NSR" / "Results" / "hpr_bench_exp1a_torus_v2.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res_1a, indent=2), encoding="utf-8")
        print(f"\nSaved P0-1 4D-Torus v2 (with group-coord & matched cut_mode) -> {out_path}", flush=True)
        return
    results = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "exp_1a_regular_torus_d6_precomp_map": run_exp_1a_regular_torus_d6(seeds=(2026, 2027, 2028)),
        "exp_1b_orientation_symmetrized_cut_selection": run_exp_1b_blind_cut_selection(),
        "exp_1c_real_kg_full_and_timed": run_exp_1c_real_kg_full_and_timed(),
    }
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_map_guided_swr.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved CCF-A P0-1/P0-2 Map-Guided SWR results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
