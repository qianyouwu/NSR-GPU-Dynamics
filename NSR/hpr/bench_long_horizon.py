"""Benchmark 1: Arbitrary-Depth Systematic Compositional Generalization (L = 2..10 Hops).

Demonstrates HPR's breakthrough over NSR's O(K^L) rule-explosion wall:
  * **Suite 1A (CLUTRR-Style Family Kinship Semigroup, L = 2..10 hops)**:
      - Exact tree-kinship semigroup with 9 forward + 9 inverse = 18 relations covering
        parent/child, grandparent/grandchild, ancestor/descendant, sibling, aunt_uncle/niece_nephew,
        great_aunt_uncle/grand_niece_nephew, first_cousin, cousin_up/cousin_down, distant_cousin.
      - Trained ONLY on L <= 2-hop compositional witnesses (ZERO L >= 3 rules ever seen!).
      - Evaluated ZERO-SHOT on L = 2, 3, 4, 5, 6, 7, 8, 9, 10-hop unseen family chains!
      - Head-to-head comparison against Original NSR (2-hop & 3-hop) on the exact same
        multi-hop tail-prediction queries (h, r_L, ?) AND relation inference (h, ?, t).
  * **Suite 1B (Non-Abelian Dihedral Group D_6 Path Integration, L = 2..10 hops)**:
      - Order-dependent 12-element non-abelian algebra (rotations + reflections, r1 o r2 != r2 o r1!).
      - Trained ONLY on 2-hop triangles (g1, g2 -> g1 * g2), tested ZERO-SHOT up to L = 10 hops!
      - Saves full auditable 8-hop & 10-hop Bidirectional SWR midpoint-collision traces!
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

import NSR_Dynamic_Scalable as D  # noqa: E402
from evaluate import evaluate_filtered_tail  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402

# ----------------------------------------------------------------------
# Suite 1A: Exact Tree-Kinship Semigroup (up in 0..3+, down in 0..3+)
# ----------------------------------------------------------------------
# 9 forward relations (0..8) and their 9 inverses (9..17):
#   0: parent (1,0)           <->  9: child (0,1)
#   1: grandparent (2,0)      <-> 10: grandchild (0,2)
#   2: ancestor (3,0)         <-> 11: descendant (0,3)
#   3: sibling (1,1)          <-> 12: sibling_inv (1,1) [symmetric]
#   4: aunt_uncle (2,1)       <-> 13: niece_nephew (1,2)
#   5: great_aunt_uncle (3,1) <-> 14: grand_niece_nephew (1,3)
#   6: first_cousin (2,2)     <-> 15: first_cousin_inv (2,2) [symmetric]
#   7: cousin_up (3,2)        <-> 16: cousin_down (2,3)
#   8: distant_cousin (3,3)   <-> 17: distant_cousin_inv (3,3) [symmetric]
KIN_M = 9
KIN_NAMES = [
    "parent", "grandparent", "ancestor", "sibling", "aunt_uncle",
    "great_aunt_uncle", "first_cousin", "cousin_up", "distant_cousin",
    "child", "grandchild", "descendant", "sibling_inv", "niece_nephew",
    "grand_niece_nephew", "first_cousin_inv", "cousin_down", "distant_cousin_inv",
]
STATE_TO_REL: Dict[Tuple[int, int], int] = {
    (1, 0): 0, (2, 0): 1, (3, 0): 2,
    (0, 1): 9, (0, 2): 10, (0, 3): 11,
    (1, 1): 3, (2, 1): 4, (3, 1): 5,
    (1, 2): 13, (2, 2): 6, (3, 2): 7,
    (1, 3): 14, (2, 3): 16, (3, 3): 8,
}
SYM_EQUIV = {3: {3, 12}, 12: {3, 12}, 6: {6, 15}, 15: {6, 15}, 8: {8, 17}, 17: {8, 17}}


def _kin_state(up: int, down: int) -> Tuple[int, int]:
    return (min(3, up), min(3, down))


def _kin_rel_for_state(up: int, down: int) -> int:
    return STATE_TO_REL[_kin_state(up, down)]


def _kin_rel_matches(pred: int, true_r: int) -> bool:
    if pred == true_r:
        return True
    return pred in SYM_EQUIV.get(true_r, set())


def _canonical_fwd(h: int, r_ext: int, t: int) -> Tuple[int, int, int]:
    if r_ext < KIN_M:
        return (h, r_ext, t)
    return (t, r_ext - KIN_M, h)


def build_kinship_benchmark(seed: int = 42):
    """Build 2-hop-only training witnesses + unseen L=2..10 test chains (with realistic branches!)."""
    rng = np.random.default_rng(seed)
    train_edges = set()
    eid = 0

    # 1. Realistic branching family training trees (25 small 5-gen binary family trees, 31 nodes each!)
    #    Depth-4 trees are the minimal tree height where `ancestor` (up=3) has a parent (up=4 -> ancestor),
    #    allowing HPR to discover the transitive closure rule `ancestor o parent -> ancestor` purely from
    #    local 2-hop loops inside compact training trees, then generalize ZERO-SHOT to L=5..10 base chains!
    for _ in range(25):
        # Complete binary tree of 31 nodes (depth 0..4): node i has parent (i-1)//2 (root=0)
        n_tree = 31
        base = eid
        eid += n_tree
        parent_of = [-1] * n_tree
        for idx in range(1, n_tree):
            p = (idx - 1) // 2
            parent_of[idx] = p
            train_edges.add((base + idx, 0, base + p))  # child --parent--> parent
        ancestors = []
        for idx in range(n_tree):
            chain = [idx]
            cur = idx
            while parent_of[cur] != -1:
                cur = parent_of[cur]
                chain.append(cur)
            ancestors.append(chain)
        for u in range(n_tree):
            anc_u = {node: d for d, node in enumerate(ancestors[u])}
            for v in range(n_tree):
                if u == v:
                    continue
                for d_v, node in enumerate(ancestors[v]):
                    if node in anc_u:
                        up_s, down_s = anc_u[node], d_v
                        if up_s + down_s >= 2:
                            r_uv = _kin_rel_for_state(up_s, down_s)
                            train_edges.add(_canonical_fwd(base + u, r_uv, base + v))
                        break

    # 2. Build completely UNSEEN test family trees for L = 2, 3, 4, 5, 6, 7, 8, 9, 10!
    #    Each test family has ONLY base 1-hop `parent` edges (NO shortcut edges!) plus realistic side branches.
    test_by_len: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    test_support_edges: List[Tuple[int, int, int]] = []
    test_valid_tails: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    n_per_len = 50

    for L in range(2, 11):
        for _ in range(n_per_len):
            up = int(rng.integers(0, L + 1))
            down = L - up
            nodes = list(range(eid, eid + L + 1))
            eid += L + 1
            for i in range(up):
                test_support_edges.append((nodes[i], 0, nodes[i + 1]))
            for j in range(down):
                test_support_edges.append((nodes[up + j + 1], 0, nodes[up + j]))
            # Record ALL genuinely valid tails along this path for exact filtered Tail-MRR!
            for k_idx in range(1, L + 1):
                u_k = min(up, k_idx)
                d_k = max(0, k_idx - up)
                r_k = _kin_rel_for_state(u_k, d_k)
                if r_k < KIN_M:
                    test_valid_tails[(nodes[0], r_k)].add(nodes[k_idx])
            # Add 2 distractor side branches along the tree
            for _br in range(2):
                anchor_i = int(rng.integers(0, L + 1))
                anchor = nodes[anchor_i]
                b_node = eid
                eid += 1
                if rng.random() < 0.5:
                    test_support_edges.append((b_node, 0, anchor))
                    # b_node is a child of anchor -> exact state from nodes[0]: (min(up, anchor_i), max(0, anchor_i - up) + 1)
                    rb = _kin_rel_for_state(min(up, anchor_i), max(0, anchor_i - up) + 1)
                    if rb < KIN_M:
                        test_valid_tails[(nodes[0], rb)].add(b_node)
                else:
                    test_support_edges.append((anchor, 0, b_node))
                    if anchor_i <= up:
                        rb = _kin_rel_for_state(anchor_i + 1, 0)
                        if rb < KIN_M:
                            test_valid_tails[(nodes[0], rb)].add(b_node)

            r_true = _kin_rel_for_state(up, down)
            test_by_len[L].append((nodes[0], r_true, nodes[-1]))

    # Globally randomly permute ALL entity IDs so entity numbering carries ZERO positional shortcut!
    perm = rng.permutation(eid).tolist()
    train_perm = sorted((perm[h], r, perm[t]) for (h, r, t) in train_edges)
    supp_perm = sorted(set((perm[h], r, perm[t]) for (h, r, t) in test_support_edges))
    test_perm = {L: [(perm[h], r, perm[t]) for (h, r, t) in qs] for L, qs in test_by_len.items()}
    vt_perm: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for (h, r), ts in test_valid_tails.items():
        vt_perm[(perm[h], r)] = {perm[x] for x in ts}

    return eid, KIN_M, train_perm, supp_perm, test_perm, vt_perm


# ----------------------------------------------------------------------
# Suite 1B: Non-Abelian Dihedral Group D_6 (12 elements: 6 rotations + 6 reflections!)
# ----------------------------------------------------------------------
# Elements indexed 0..11:
#   rot k in 0..5 -> id k   (0 is identity; we use 11 non-identity forward relations 0..10!)
#   ref k in 0..5 -> id 6+k (order 2: ref_k * ref_k = identity)
# Non-abelian multiplication:
#   (0, a) * (0, b) = (0, (a + b) % 6)
#   (0, a) * (1, b) = (1, (a + b) % 6)   [convention: r^a * (r^b s) = r^{a+b} s]
#   (1, a) * (0, b) = (1, (a - b) % 6)   [(r^a s) * r^b = r^{a-b} s]
#   (1, a) * (1, b) = (0, (a - b) % 6)   [(r^a s) * (r^b s) = r^{a-b}]
def _d6_mul(g1: int, g2: int) -> int:
    s1, k1 = (0, g1) if g1 < 6 else (1, g1 - 6)
    s2, k2 = (0, g2) if g2 < 6 else (1, g2 - 6)
    if s1 == 0 and s2 == 0:
        return (k1 + k2) % 6
    if s1 == 0 and s2 == 1:
        return 6 + ((k1 + k2) % 6)
    if s1 == 1 and s2 == 0:
        return 6 + ((k1 - k2) % 6)
    return (k1 - k2) % 6


def _d6_inv(g: int) -> int:
    if g < 6:
        return (-g) % 6
    return g  # every reflection is self-inverse!


# Map non-identity elements 1..11 -> relation IDs 0..10 (M = 11)
D6_M = 11
D6_NAMES = [f"rot{k}" for k in range(1, 6)] + [f"ref{k}" for k in range(6)]


def _d6_elem_to_rel(g: int) -> int:
    assert g != 0
    return g - 1


def _d6_rel_to_elem(r: int) -> int:
    if r < D6_M:
        return r + 1
    return _d6_inv((r - D6_M) + 1)


def build_d6_benchmark(seed: int = 123):
    """Build non-abelian D_6 group benchmark: 2-hop triangles in train, L=2..10 chains in test."""
    rng = np.random.default_rng(seed)
    train_edges = set()
    eid = 0

    # 1. Train ONLY on 2-hop composition triangles (g1, g2 -> g1 * g2) where g1*g2 != identity!
    for g1 in range(1, 12):
        for g2 in range(1, 12):
            g3 = _d6_mul(g1, g2)
            if g3 == 0:
                continue
            r1, r2, r3 = _d6_elem_to_rel(g1), _d6_elem_to_rel(g2), _d6_elem_to_rel(g3)
            for _ in range(25):
                a, b, c = eid, eid + 1, eid + 2
                eid += 3
                train_edges.add((a, r1, b))
                train_edges.add((b, r2, c))
                train_edges.add((a, r3, c))

    # 2. Test chains of length L = 2..10 using random non-abelian generators {rot1, rot2, ref0, ref1}
    #    requiring non-identity prefix & suffix products (so every valid subpath maps to a non-identity group element!)
    gens = [1, 2, 6, 7]
    test_by_len: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    test_support: List[Tuple[int, int, int]] = []
    test_valid_tails: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    n_per_len = 50
    for L in range(2, 11):
        cnt = 0
        while cnt < n_per_len:
            steps = [int(gens[int(rng.integers(0, len(gens)))]) for _ in range(L)]
            # Check all prefix products and suffix products are non-identity
            ok = True
            pref = 0
            pref_list = []
            for s in steps:
                pref = _d6_mul(pref, s)
                if pref == 0:
                    ok = False
                    break
                pref_list.append(pref)
            if not ok:
                continue
            suff = 0
            for s in reversed(steps):
                suff = _d6_mul(s, suff)
                if suff == 0:
                    ok = False
                    break
            if not ok:
                continue
            nodes = list(range(eid, eid + L + 1))
            eid += L + 1
            for i, g_step in enumerate(steps):
                test_support.append((nodes[i], _d6_elem_to_rel(g_step), nodes[i + 1]))
            for i, p_g in enumerate(pref_list):
                test_valid_tails[(nodes[0], _d6_elem_to_rel(p_g))].add(nodes[i + 1])
            # Strictly attach EXACTLY 2 distinct same-distance length-L decoy branches from nodes[0]
            # with DIFFERENT final group products & non-identity prefixes (retrying until exact 2 built!).
            used_dec_prods = {pref_list[-1]}
            n_decoys_built = 0
            for _attempt in range(64):
                if n_decoys_built >= 2:
                    break
                dec_steps = list(steps)
                # Mutate last step (or last 2 steps on later attempts) to guarantee non-identity & distinct final product
                pos_to_flip = -1 if _attempt < 16 else -int(rng.integers(1, L + 1))
                alt_gens = [g for g in gens if g != dec_steps[pos_to_flip]]
                dec_steps[pos_to_flip] = int(alt_gens[int(rng.integers(0, len(alt_gens)))])
                d_prod = 0
                d_ok = True
                for ds in dec_steps:
                    d_prod = _d6_mul(d_prod, ds)
                    if d_prod == 0:
                        d_ok = False
                        break
                if d_ok and d_prod not in used_dec_prods:
                    used_dec_prods.add(d_prod)
                    d_nodes = [nodes[0]] + list(range(eid, eid + L))
                    eid += L
                    for i, dg in enumerate(dec_steps):
                        test_support.append((d_nodes[i], _d6_elem_to_rel(dg), d_nodes[i + 1]))
                    dp = 0
                    for i, dg in enumerate(dec_steps):
                        dp = _d6_mul(dp, dg)
                        if dp != 0:
                            test_valid_tails[(nodes[0], _d6_elem_to_rel(dp))].add(d_nodes[i + 1])
                    n_decoys_built += 1
            assert n_decoys_built == 2, f"Failed to build exact 2 decoy branches at L={L}"
            test_by_len[L].append((nodes[0], _d6_elem_to_rel(pref_list[-1]), nodes[-1]))
            cnt += 1

    # Globally randomly permute ALL entity IDs so min-entity-ID endpoint heuristics collapse to ~33%!
    perm = rng.permutation(eid).tolist()
    train_perm = sorted((perm[h], r, perm[t]) for (h, r, t) in train_edges)
    supp_perm = sorted(set((perm[h], r, perm[t]) for (h, r, t) in test_support))
    test_perm = {L: [(perm[h], r, perm[t]) for (h, r, t) in qs] for L, qs in test_by_len.items()}
    vt_perm: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for (h, r), ts in test_valid_tails.items():
        vt_perm[(perm[h], r)] = {perm[x] for x in ts}

    # Exact edge count check: 50 chains * sum_{L=2..10} (3 * L) = 50 * 3 * 54 = 8,100 edges!
    assert len(supp_perm) == 8100, f"Expected exact 8100 D6 support edges, got {len(supp_perm)}"
    return eid, D6_M, train_perm, supp_perm, test_perm, vt_perm


def _eval_nsr_tail_by_len(
    N: int,
    M: int,
    train_only: List[Tuple[int, int, int]],
    test_support: List[Tuple[int, int, int]],
    test_by_len: Dict[int, List[Tuple[int, int, int]]],
    valid_tails: Dict[Tuple[int, int], Set[int]],
    hops: int = 2,
) -> Dict[str, Any]:
    """Run 100% FAIR Original NSR (NSRDynamicERZC) 2-hop or 3-hop baseline:
    learns W_RR & C-layer STRICTLY on train_only (zero dilution from unlabelled test chains!),
    then freezes those rules, encodes train_only + test_support into ERZ readout CSR, and evaluates!
    """
    cfg = D.NSRConfig(
        T_thresh=0.65,
        W_RR_sigmoid_k=0.185,
        C_hebbian_mode="running_mean",
        C_min_support=2,
        C_rule_threshold=0.05,
        C_dense_memory_limit_bytes=1,
        C_max_hop=int(hops),
        C_multihop_min_hits=2,
        C_multihop_min_support=2,
        C_multihop_rule_threshold=0.05,
    )
    t0 = time.perf_counter()
    model = D.NSRDynamicERZC(N, M, cfg)
    # 1. Learn W_RR and C-layer strictly on clean train_only (matching HPR 100%!)
    model.encode_triples_array(np.ascontiguousarray(train_only, dtype=np.int32), already_unique=True)
    model.learn_WRR_hebbian(seed=42)
    model.learn_C_layer(seed=42, reset=True)
    # 2. Freeze learned rules and encode test_support chains into Z-synapses + ERZ readout CSR!
    combined = sorted(set(train_only) | set(test_support))
    model.encode_triples_array(np.ascontiguousarray(combined, dtype=np.int32), already_unique=True)
    erz_u, erz_r, erz_v, _ = model._erz_transitions_all_gpu(cfg.C_learning_T, cfg.C_activity_threshold)
    model._build_erz_transition_csr_gpu(erz_u, erz_r, erz_v)
    model._mh_erz_idx = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0

    known = defaultdict(set)
    for h, r, t in combined:
        known[(h, r)].add(t)
    for k, s in valid_tails.items():
        known[k].update(s)
    for L, qs in test_by_len.items():
        for h, r, t in qs:
            if r < M:
                known[(h, r)].add(t)

    per_len = {}
    for L in range(2, 11):
        fwd_qs = [(h, r, t) for (h, r, t) in test_by_len[L] if r < M]
        if not fwd_qs:
            continue
        m = evaluate_filtered_tail(model, fwd_qs, known, use_c_layer=True, agg_mode="sum" if hops >= 3 else "max", alpha=1.0, seed=42)
        per_len[str(L)] = {
            "n_queries": len(fwd_qs),
            "MRR": round(float(m["MRR"]), 4),
            "Hits@1": round(float(m["Hits@1"]), 2),
            "Hits@10": round(float(m["Hits@10"]), 2),
        }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"train_sec": round(train_s, 3), "per_len_tail": per_len}


def run_suite_kinship() -> Dict[str, Any]:
    print("\n=== Suite 1A: CLUTRR-Style Kinship Semigroup (Small 4-Gen Trees -> Zero-Shot L=2..10 Base Chains) ===", flush=True)
    N, M, train_only, test_support, test_by_len, valid_tails = build_kinship_benchmark(seed=42)
    print(f"  Graph: N={N:,}, M={M} (K={2*M}), |train_small_trees|={len(train_only):,}, |test_chains|={len(test_support):,}", flush=True)

    cfg = HPRConfig(
        grid_dim=64,
        comp_min_support=3,
        comp_min_hits=2,
        comp_min_conf=0.10,
        ripple_hop_decay=0.85,
        pc_epochs=0,
    )
    # Train HPR STRICTLY on 2-hop training witnesses (zero test chains seen during training!)
    hpr = HPRModel(N, M, cfg).fit(train_only, seed=42, consolidate_pc=False, verbose=True)
    # Stream unseen L=2..10 test chains into live CA3 with ZERO retraining!
    t_ins0 = time.perf_counter()
    for e in test_support:
        hpr.stream_insert(*e, update_grid_op=False)
    stream_ms = (time.perf_counter() - t_ins0) * 1000.0
    print(f"  Streamed {len(test_support):,} unseen test-chain edges into CA3 in {stream_ms:.2f} ms (0 ms rule retrain)", flush=True)

    hpr_rel_acc: Dict[str, Dict[str, Any]] = {}
    hpr_tail_acc: Dict[str, Dict[str, Any]] = {}
    sample_traces: Dict[str, Any] = {}

    for L in range(2, 11):
        qs = test_by_len[L]
        rel_hits, rel_cov, tail_hits, tail_mrr = 0, 0, 0, 0.0
        n_fwd = 0
        t0 = time.perf_counter()
        for h, r_true, t in qs:
            # 1. Relation inference (h, ?, t) via Bidirectional SWR!
            sc_r, tr_r = hpr.query_relation_ripple(h, t, max_hops=10)
            if sc_r:
                rel_cov += 1
                pred_r = max(sc_r.items(), key=lambda kv: kv[1])[0]
                if _kin_rel_matches(pred_r, r_true):
                    rel_hits += 1
                    if str(L) not in sample_traces and L in (4, 6, 8, 10):
                        sample_traces[str(L)] = {
                            "query": {"h": h, "t": t, "true_rel": KIN_NAMES[r_true], "pred_rel": KIN_NAMES[pred_r]},
                            "score": round(float(sc_r[pred_r]), 4),
                            "trace": tr_r[pred_r],
                        }
            # 2. Exact filtered Tail inference (h, r_true, ?) via Striatal-Gated Live Recursive Ripple!
            if r_true < M:
                n_fwd += 1
                sc_t, _ = hpr.query_tail_live(h, r_true, max_hops=10)
                if t in sc_t:
                    ts = sc_t[t]
                    filt = valid_tails.get((h, r_true), set())
                    gt = sum(1 for e, v in sc_t.items() if e != t and e not in filt and v > ts)
                    eq = sum(1 for e, v in sc_t.items() if e != t and e not in filt and v == ts)
                    rk = 1.0 + gt + 0.5 * eq
                    tail_mrr += 1.0 / rk
                    if rk <= 1.0:
                        tail_hits += 1
        dt = time.perf_counter() - t0
        hpr_rel_acc[str(L)] = {
            "n_queries": len(qs),
            "Top1_Acc": round(100.0 * rel_hits / len(qs), 2),
            "Coverage": round(100.0 * rel_cov / len(qs), 2),
            "ms_per_query": round(1000.0 * dt / len(qs), 2),
        }
        hpr_tail_acc[str(L)] = {
            "n_queries": n_fwd,
            "MRR": round(tail_mrr / max(1, n_fwd), 4),
            "Hits@1": round(100.0 * tail_hits / max(1, n_fwd), 2),
        }
        print(
            f"  HPR L={L:2d}: Rel-Top1={hpr_rel_acc[str(L)]['Top1_Acc']:6.2f}% "
            f"(Cov={hpr_rel_acc[str(L)]['Coverage']:5.1f}%) | "
            f"Tail-MRR={hpr_tail_acc[str(L)]['MRR']:.4f} H@1={hpr_tail_acc[str(L)]['Hits@1']:6.2f}%",
            flush=True,
        )

    # Head-to-head FAIR Original NSR baselines (2-hop & 3-hop: rules learned strictly on train_only!)
    print("  Running FAIR Original NSR (2-hop & 3-hop, train_only rules -> test_support ERZ)...", flush=True)
    nsr2 = _eval_nsr_tail_by_len(N, M, train_only, test_support, test_by_len, valid_tails, hops=2)
    nsr3 = _eval_nsr_tail_by_len(N, M, train_only, test_support, test_by_len, valid_tails, hops=3)
    for L in range(2, 11):
        sL = str(L)
        m2 = nsr2["per_len_tail"].get(sL, {}).get("MRR", 0.0)
        m3 = nsr3["per_len_tail"].get(sL, {}).get("MRR", 0.0)
        mh = hpr_tail_acc[sL]["MRR"]
        print(f"    Tail MRR @ L={L:2d}: HPR={mh:.4f} | NSR-2hop={m2:.4f} | NSR-3hop={m3:.4f}", flush=True)

    return {
        "N": N,
        "M": M,
        "n_train_2hop": len(train_only),
        "n_test_support": len(test_support),
        "stream_test_chains_ms": round(stream_ms, 2),
        "hpr_train_sec": round(hpr.timing["total_train_s"], 3),
        "hpr_binary_rules": int(hpr.pfc_bg.n_binary_rules),
        "hpr_rel_inference": hpr_rel_acc,
        "hpr_tail_inference": hpr_tail_acc,
        "nsr_2hop": nsr2,
        "nsr_3hop": nsr3,
        "sample_traces": sample_traces,
    }


def run_suite_d6() -> Dict[str, Any]:
    print("\n=== Suite 1B: Non-Abelian Dihedral Group D_6 (L = 2..10 Hops, 2-Hop Training Only) ===", flush=True)
    N, M, train_only, test_support, test_by_len, valid_tails = build_d6_benchmark(seed=123)
    print(f"  Graph: N={N:,}, M={M} (K={2*M}), |train_2hop|={len(train_only):,}, |test_chains|={len(test_support):,}", flush=True)

    cfg = HPRConfig(
        grid_dim=64,
        comp_min_support=3,
        comp_min_hits=2,
        comp_min_conf=0.10,
        ripple_hop_decay=0.85,
        pc_epochs=0,
    )
    hpr = HPRModel(N, M, cfg).fit(train_only, seed=123, consolidate_pc=False, verbose=True)
    for e in test_support:
        hpr.stream_insert(*e, update_grid_op=False)

    hpr_rel_acc: Dict[str, Dict[str, Any]] = {}
    hpr_tail_acc: Dict[str, Dict[str, Any]] = {}
    sample_traces: Dict[str, Any] = {}

    for L in range(2, 11):
        qs = test_by_len[L]
        rel_hits, rel_cov, tail_hits, tail_mrr = 0, 0, 0, 0.0
        for h, r_true, t in qs:
            # Restrict output to canonical forward D6 elements 0..10 (since every element has a unique forward ID!)
            sc_r, tr_r = hpr.query_relation_ripple(h, t, max_hops=10, allowed_relations=set(range(M)))
            if sc_r:
                rel_cov += 1
                pred_r = max(sc_r.items(), key=lambda kv: kv[1])[0]
                if pred_r == r_true:
                    rel_hits += 1
                    if str(L) not in sample_traces and L in (5, 8, 10):
                        sample_traces[str(L)] = {
                            "query": {"h": h, "t": t, "true_elem": D6_NAMES[r_true], "pred_elem": D6_NAMES[pred_r]},
                            "score": round(float(sc_r[pred_r]), 4),
                            "trace": tr_r[pred_r],
                        }
            sc_t, _ = hpr.query_tail_live(h, r_true, max_hops=10)
            if t in sc_t:
                ts = sc_t[t]
                filt = valid_tails.get((h, r_true), set())
                gt = sum(1 for e, v in sc_t.items() if e != t and e not in filt and v > ts)
                eq = sum(1 for e, v in sc_t.items() if e != t and e not in filt and v == ts)
                rk = 1.0 + gt + 0.5 * eq
                tail_mrr += 1.0 / rk
                if rk <= 1.0:
                    tail_hits += 1
        hpr_rel_acc[str(L)] = {
            "n_queries": len(qs),
            "Top1_Acc": round(100.0 * rel_hits / len(qs), 2),
            "Coverage": round(100.0 * rel_cov / len(qs), 2),
        }
        hpr_tail_acc[str(L)] = {
            "n_queries": len(qs),
            "MRR": round(tail_mrr / len(qs), 4),
            "Hits@1": round(100.0 * tail_hits / len(qs), 2),
        }
        print(
            f"  HPR D_6 L={L:2d}: Rel-Top1={hpr_rel_acc[str(L)]['Top1_Acc']:6.2f}% | "
            f"Tail-MRR={hpr_tail_acc[str(L)]['MRR']:.4f} H@1={hpr_tail_acc[str(L)]['Hits@1']:6.2f}%",
            flush=True,
        )

    # Explicit shortcut-detector & symbolic baselines on the exact same 450 permuted D_6 queries:
    #   1) min_entity_id_endpoint: picks smallest entity ID among all distance-L endpoints (must drop to ~33%!)
    #   2) random_same_dist_endpoint: expected accuracy 1 / |endpoints at distance L| (exact 33.33%!)
    #   3) binary_table_left_fold: pure empirical 2-hop lookup table folded left-to-right (symbolic baseline!)
    out_adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for u, r, v in test_support:
        out_adj[u].append((r, v))
    # Build empirical binary table strictly from train_only 2-hop triangles
    tr_out: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    tr_direct: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for u, r, v in train_only:
        tr_out[u].append((r, v))
        tr_direct[(u, v)].add(r)
    bin_counts: Dict[Tuple[int, int], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for u, nbrs1 in tr_out.items():
        for r1, x in nbrs1:
            for r2, v in tr_out.get(x, []):
                for r3 in tr_direct.get((u, v), ()):
                    bin_counts[(r1, r2)][r3] += 1
    bin_table: Dict[Tuple[int, int], int] = {
        k: max(v.items(), key=lambda kv: kv[1])[0] for k, v in bin_counts.items()
    }

    min_id_hits, rand_end_acc_sum, lfold_rel_hits, lfold_tail_hits, n_total_d6 = 0, 0.0, 0, 0, 0
    for L in range(2, 11):
        for h, r_true, t in test_by_len[L]:
            n_total_d6 += 1
            # BFS/DFS along exact directed paths of length L from h
            frontier: List[Tuple[int, Optional[int]]] = [(h, None)]
            for _step in range(L):
                nxt: List[Tuple[int, Optional[int]]] = []
                for u, cur_r in frontier:
                    for r_step, v in out_adj.get(u, []):
                        nr = r_step if cur_r is None else bin_table.get((cur_r, r_step))
                        nxt.append((v, nr))
                frontier = nxt
            endpoints = [v for (v, _) in frontier]
            assert len(endpoints) == 3, f"Expected exact 3 endpoints at distance L={L}, got {len(endpoints)}"
            if min(endpoints) == t:
                min_id_hits += 1
            rand_end_acc_sum += 1.0 / len(endpoints)
            # Left-fold binary table predictions
            for v, nr in frontier:
                if v == t and nr == r_true:
                    lfold_rel_hits += 1
            matched_tails = [v for (v, nr) in frontier if nr == r_true]
            if len(matched_tails) == 1 and matched_tails[0] == t:
                lfold_tail_hits += 1

    d6_controls = {
        "n_total_queries": n_total_d6,
        "exact_decoys_per_chain": 2,
        "entity_ids_globally_permuted": True,
        "baseline_min_entity_id_endpoint_pct": round(100.0 * min_id_hits / n_total_d6, 2),
        "baseline_random_same_dist_endpoint_pct": round(100.0 * rand_end_acc_sum / n_total_d6, 2),
        "baseline_binary_table_left_fold_rel_pct": round(100.0 * lfold_rel_hits / n_total_d6, 2),
        "baseline_binary_table_left_fold_tail_pct": round(100.0 * lfold_tail_hits / n_total_d6, 2),
    }
    print(
        f"  [D_6 Shortcut & Symbolic Controls] min-ID endpoint={d6_controls['baseline_min_entity_id_endpoint_pct']:.2f}% "
        f"(random={d6_controls['baseline_random_same_dist_endpoint_pct']:.2f}%) | "
        f"binary-table left-fold: Rel={d6_controls['baseline_binary_table_left_fold_rel_pct']:.2f}%, "
        f"Tail={d6_controls['baseline_binary_table_left_fold_tail_pct']:.2f}%",
        flush=True,
    )

    nsr2 = _eval_nsr_tail_by_len(N, M, train_only, test_support, test_by_len, valid_tails, hops=2)
    nsr3 = _eval_nsr_tail_by_len(N, M, train_only, test_support, test_by_len, valid_tails, hops=3)
    for L in range(2, 11):
        sL = str(L)
        m2 = nsr2["per_len_tail"].get(sL, {}).get("MRR", 0.0)
        m3 = nsr3["per_len_tail"].get(sL, {}).get("MRR", 0.0)
        mh = hpr_tail_acc[sL]["MRR"]
        print(f"    D_6 Tail MRR @ L={L:2d}: HPR={mh:.4f} | NSR-2hop={m2:.4f} | NSR-3hop={m3:.4f}", flush=True)
    return {
        "N": N,
        "M": M,
        "n_train_2hop": len(train_only),
        "n_test_support": len(test_support),
        "hpr_train_sec": round(hpr.timing["total_train_s"], 3),
        "hpr_binary_rules": int(hpr.pfc_bg.n_binary_rules),
        "controls": d6_controls,
        "hpr_rel_inference": hpr_rel_acc,
        "hpr_tail_inference": hpr_tail_acc,
        "nsr_2hop": nsr2,
        "nsr_3hop": nsr3,
        "sample_traces": sample_traces,
    }


def main() -> None:
    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "suite_1a_kinship_l2_to_l10": run_suite_kinship(),
        "suite_1b_nonabelian_d6_l2_to_l10": run_suite_d6(),
    }
    out_path = ROOT / "NSR" / "Results" / "hpr_bench_long_horizon.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Benchmark 1 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
