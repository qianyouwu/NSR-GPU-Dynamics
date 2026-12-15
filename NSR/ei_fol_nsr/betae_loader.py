"""Loaders for Official BetaE Complex Logical Query Answering Benchmarks & Synthetic FOL Suites.

Supports:
  1. Official Stanford SNAP BetaE datasets (``FB15k-237-betae``, ``NELL-betae``, ``FB15k-betae``)
     downloaded from ``http://snap.stanford.edu/betae/KG_data.zip``.
     Handles exact relation-ID remapping between BetaE's interleaved even/odd inverse convention
     ``(2*r, 2*r+1)`` and NSR's split forward/inverse convention ``(r, r + M)``.
  2. Controlled Synthetic FOL Benchmark generator over any KG (e.g. KINSHIP, NATIONS) for
     fast unit verification and exact ground-truth proof-DAG auditing.
"""

from __future__ import annotations

import pickle
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

# Official BetaE query structure signature -> human name
BETAE_QUERY_NAME_DICT: Dict[Any, str] = {
    ("e", ("r",)): "1p",
    ("e", ("r", "r")): "2p",
    ("e", ("r", "r", "r")): "3p",
    (("e", ("r",)), ("e", ("r",))): "2i",
    (("e", ("r",)), ("e", ("r",)), ("e", ("r",))): "3i",
    ((("e", ("r",)), ("e", ("r",))), ("r",)): "ip",
    (("e", ("r", "r")), ("e", ("r",))): "pi",
    (("e", ("r",)), ("e", ("r",)), ("u",)): "2u",
    ((("e", ("r",)), ("e", ("r",)), ("u",)), ("r",)): "up",
    (("e", ("r",)), ("e", ("r", "n"))): "2in",
    (("e", ("r",)), ("e", ("r",)), ("e", ("r", "n"))): "3in",
    ((("e", ("r",)), ("e", ("r", "n"))), ("r",)): "inp",
    (("e", ("r", "r")), ("e", ("r", "n"))): "pin",
    (("e", ("r", "r", "n")), ("e", ("r",))): "pni",
}
BETAE_NAME_TO_STRUCT: Dict[str, Any] = {v: k for k, v in BETAE_QUERY_NAME_DICT.items()}

EPFO_TYPES = ("1p", "2p", "3p", "2i", "3i", "ip", "pi", "2u", "up")
NEG_TYPES = ("2in", "3in", "inp", "pin", "pni")
ALL_14_TYPES = EPFO_TYPES + NEG_TYPES


def betae_rel_to_nsr(betae_r: int, M: int) -> int:
    """Map BetaE interleaved relation ID (2*r forward, 2*r+1 inverse) to NSR ID (r or r+M)."""
    if betae_r < 0:
        return int(betae_r)  # special operator tokens: -1 (union), -2 (negation)
    if (betae_r & 1) == 0:
        return int(betae_r >> 1)
    return int((betae_r >> 1) + M)


def remap_betae_query_to_nsr(query: Any, struct: Any, M: int) -> Any:
    """Recursively remap every relation ID in a BetaE query tuple to NSR's [0..2M-1] convention."""
    if struct == "e":
        return int(query)
    if struct == "r":
        return betae_rel_to_nsr(int(query), M)
    if struct in ("n", "u"):
        return int(query)
    assert isinstance(query, tuple) and isinstance(struct, tuple) and len(query) == len(struct), (
        f"Query/struct mismatch: {query} vs {struct}"
    )
    return tuple(remap_betae_query_to_nsr(q_c, s_c, M) for q_c, s_c in zip(query, struct))


def _read_betae_triples(path: Path, M: int) -> np.ndarray:
    """Read BetaE train/valid/test.txt and return forward-only NSR triples (h, r, t) in [0..M-1].

    BetaE stores both (h, 2*r, t) and (t, 2*r+1, h) in train.txt (or only forward / both).
    We canonicalize every even relation (h, 2*r, t) -> (h, r, t) and every odd relation
    (h, 2*r+1, t) -> (t, r, h), then deduplicate so NSR's bidirectional encoding reproduces
    the EXACT full BetaE edge set (both forward and inverse!).
    """
    rows: List[Tuple[int, int, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            h, r_b, t = int(parts[0]), int(parts[1]), int(parts[2])
            if (r_b & 1) == 0:
                rows.append((h, r_b >> 1, t))
            else:
                rows.append((t, r_b >> 1, h))
    if not rows:
        return np.zeros((0, 3), dtype=np.int32)
    arr = np.asarray(rows, dtype=np.int32)
    return np.ascontiguousarray(np.unique(arr, axis=0), dtype=np.int32)


def load_betae_dataset(
    data_dir: str | Path,
    *,
    splits: Sequence[str] = ("valid", "test"),
    query_types: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Load an official BetaE dataset directory (e.g. ``FB15k-237-betae`` or ``NELL-betae``).

    Returns a dictionary containing:
      * ``N``, ``M`` (forward relation count; ``2*M == nrelation`` in BetaE ``stats.txt``)
      * ``train``, ``valid``, ``test``: canonical forward-only triple arrays ``[T, 3]`` int32
      * ``entity_names``, ``relation_names`` (if ``id2ent.pkl`` / ``id2rel.pkl`` present)
      * ``queries[split][qtype]``: list of remapped query tuples in NSR relation IDs
      * ``easy_answers[split][qtype]``: list of ``set[int]`` aligned with ``queries``
      * ``hard_answers[split][qtype]``: list of ``set[int]`` aligned with ``queries``
    """
    d = Path(data_dir)
    stats: Dict[str, int] = {}
    with open(d / "stats.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                k, v = line.split(":", 1)
                stats[k.strip()] = int(v.strip())
    N = int(stats.get("numentity", stats.get("nentity")))
    nrel_betae = int(stats.get("numrelations", stats.get("nrelation")))
    if nrel_betae % 2 != 0:
        raise ValueError(f"Expected even nrelation in BetaE stats.txt, got {nrel_betae}")
    M = nrel_betae // 2

    train = _read_betae_triples(d / "train.txt", M)
    valid = _read_betae_triples(d / "valid.txt", M)
    test = _read_betae_triples(d / "test.txt", M)

    entity_names: Optional[List[str]] = None
    relation_names: Optional[List[str]] = None
    if (d / "id2ent.pkl").exists():
        with open(d / "id2ent.pkl", "rb") as f:
            id2ent = pickle.load(f)
        entity_names = [str(id2ent.get(i, f"E{i}")) for i in range(N)]
    if (d / "id2rel.pkl").exists():
        with open(d / "id2rel.pkl", "rb") as f:
            id2rel = pickle.load(f)
        # Forward relations are even indices 0, 2, ..., 2M-2
        relation_names = [str(id2rel.get(2 * i, f"R{i}")) for i in range(M)]

    wanted = set(ALL_14_TYPES if query_types is None else query_types)
    queries_out: Dict[str, Dict[str, List[Any]]] = {}
    easy_out: Dict[str, Dict[str, List[Set[int]]]] = {}
    hard_out: Dict[str, Dict[str, List[Set[int]]]] = {}

    for sp in splits:
        q_path = d / f"{sp}-queries.pkl"
        e_path = d / f"{sp}-easy-answers.pkl"
        h_path = d / f"{sp}-hard-answers.pkl"
        if not q_path.exists():
            continue
        with open(q_path, "rb") as f:
            raw_q = pickle.load(f)
        with open(e_path, "rb") as f:
            raw_easy = pickle.load(f)
        with open(h_path, "rb") as f:
            raw_hard = pickle.load(f)

        queries_out[sp] = {}
        easy_out[sp] = {}
        hard_out[sp] = {}
        for struct, q_set in raw_q.items():
            qname = BETAE_QUERY_NAME_DICT.get(struct)
            if qname is None or qname not in wanted:
                continue
            q_list_nsr: List[Any] = []
            easy_list: List[Set[int]] = []
            hard_list: List[Set[int]] = []
            for q in q_set:
                ha = set(int(x) for x in raw_hard.get(q, set()))
                if not ha:
                    continue
                ea = set(int(x) for x in raw_easy.get(q, set()))
                q_list_nsr.append(remap_betae_query_to_nsr(q, struct, M))
                easy_list.append(ea)
                hard_list.append(ha)
            queries_out[sp][qname] = q_list_nsr
            easy_out[sp][qname] = easy_list
            hard_out[sp][qname] = hard_list

    return {
        "name": d.name,
        "N": N,
        "M": M,
        "train": train,
        "valid": valid,
        "test": test,
        "entity_names": entity_names,
        "relation_names": relation_names,
        "queries": queries_out,
        "easy_answers": easy_out,
        "hard_answers": hard_out,
    }


def generate_synthetic_fol_benchmark(
    train_triples: Sequence[Tuple[int, int, int]] | np.ndarray,
    full_triples: Sequence[Tuple[int, int, int]] | np.ndarray,
    N: int,
    M: int,
    *,
    max_per_type: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sample exact FOL queries across all 14 BetaE types from any (train, full) KG split.

    Guarantees every sampled query has >= 1 hard answer (derivable in ``full_triples``
    but NOT in ``train_triples``) and exact ``easy_answers`` / ``hard_answers`` sets.
    """
    rng = np.random.default_rng(seed)

    def _build_adj(triples_in) -> Dict[int, Dict[int, Set[int]]]:
        adj: Dict[int, Dict[int, Set[int]]] = defaultdict(lambda: defaultdict(set))
        for h, r, t in np.asarray(triples_in, dtype=np.int32).tolist():
            adj[h][r].add(t)
            adj[t][r + M].add(h)
        return adj

    adj_tr = _build_adj(train_triples)
    adj_full = _build_adj(full_triples)
    tr_edges = set((int(h), int(r), int(t)) for h, r, t in np.asarray(train_triples, dtype=np.int32).tolist())
    test_only = [
        (int(h), int(r), int(t))
        for h, r, t in np.asarray(full_triples, dtype=np.int32).tolist()
        if (int(h), int(r), int(t)) not in tr_edges
    ]
    # Also include inverse test edges as extended triples
    test_ext = test_only + [(t, r + M, h) for h, r, t in test_only]
    rng.shuffle(test_ext)

    def _exec_exact(adj: Dict[int, Dict[int, Set[int]]], q: Any, struct: Any) -> Set[int]:
        qname = BETAE_QUERY_NAME_DICT.get(struct)
        if qname == "1p":
            e, (r,) = q
            return set(adj[e].get(r, set()))
        if qname == "2p":
            e, (r1, r2) = q
            s1 = adj[e].get(r1, set())
            out: Set[int] = set()
            for x in s1:
                out.update(adj[x].get(r2, set()))
            return out
        if qname == "3p":
            e, (r1, r2, r3) = q
            s1 = adj[e].get(r1, set())
            s2: Set[int] = set()
            for x in s1:
                s2.update(adj[x].get(r2, set()))
            out = set()
            for y in s2:
                out.update(adj[y].get(r3, set()))
            return out
        if qname == "2i":
            return _exec_exact(adj, q[0], ("e", ("r",))) & _exec_exact(adj, q[1], ("e", ("r",)))
        if qname == "3i":
            return (
                _exec_exact(adj, q[0], ("e", ("r",)))
                & _exec_exact(adj, q[1], ("e", ("r",)))
                & _exec_exact(adj, q[2], ("e", ("r",)))
            )
        if qname == "ip":
            inter = _exec_exact(adj, q[0], (("e", ("r",)), ("e", ("r",))))
            (r3,) = q[1]
            out = set()
            for x in inter:
                out.update(adj[x].get(r3, set()))
            return out
        if qname == "pi":
            return _exec_exact(adj, q[0], ("e", ("r", "r"))) & _exec_exact(adj, q[1], ("e", ("r",)))
        if qname == "2u":
            return _exec_exact(adj, q[0], ("e", ("r",))) | _exec_exact(adj, q[1], ("e", ("r",)))
        if qname == "up":
            uni = _exec_exact(adj, q[0], (("e", ("r",)), ("e", ("r",)), ("u",)))
            (r3,) = q[1]
            out = set()
            for x in uni:
                out.update(adj[x].get(r3, set()))
            return out
        if qname == "2in":
            pos = _exec_exact(adj, q[0], ("e", ("r",)))
            neg = _exec_exact(adj, (q[1][0], (q[1][1][0],)), ("e", ("r",)))
            return pos - neg
        if qname == "3in":
            pos = _exec_exact(adj, q[0], ("e", ("r",))) & _exec_exact(adj, q[1], ("e", ("r",)))
            neg = _exec_exact(adj, (q[2][0], (q[2][1][0],)), ("e", ("r",)))
            return pos - neg
        if qname == "inp":
            inter = _exec_exact(adj, q[0], (("e", ("r",)), ("e", ("r", "n"))))
            (r3,) = q[1]
            out = set()
            for x in inter:
                out.update(adj[x].get(r3, set()))
            return out
        if qname == "pin":
            pos = _exec_exact(adj, q[0], ("e", ("r", "r")))
            neg = _exec_exact(adj, (q[1][0], (q[1][1][0],)), ("e", ("r",)))
            return pos - neg
        if qname == "pni":
            neg = _exec_exact(adj, (q[0][0], (q[0][1][0], q[0][1][1])), ("e", ("r", "r")))
            pos = _exec_exact(adj, q[1], ("e", ("r",)))
            return pos - neg
        raise ValueError(f"Unknown struct: {struct}")

    queries: Dict[str, List[Any]] = {qt: [] for qt in ALL_14_TYPES}
    easy_ans: Dict[str, List[Set[int]]] = {qt: [] for qt in ALL_14_TYPES}
    hard_ans: Dict[str, List[Set[int]]] = {qt: [] for qt in ALL_14_TYPES}
    seen: Dict[str, Set[Any]] = {qt: set() for qt in ALL_14_TYPES}

    def _inv(r: int) -> int:
        return r + M if r < M else r - M

    def _try_add(qt: str, q: Any) -> bool:
        if len(queries[qt]) >= max_per_type or q in seen[qt]:
            return False
        st = BETAE_NAME_TO_STRUCT[qt]
        full_s = _exec_exact(adj_full, q, st)
        if not full_s:
            return False
        easy_s = _exec_exact(adj_tr, q, st)
        hard_s = full_s - easy_s
        if not hard_s:
            return False
        seen[qt].add(q)
        queries[qt].append(q)
        easy_ans[qt].append(easy_s)
        hard_ans[qt].append(hard_s)
        return True

    def _pick_in_edge(node: int) -> Optional[Tuple[int, int]]:
        """Return a random (src, rel) such that (src, rel, node) in adj_full."""
        rels = list(adj_full[node].keys())
        if not rels:
            return None
        r_inv = rels[int(rng.integers(len(rels)))]
        srcs = list(adj_full[node][r_inv])
        src = srcs[int(rng.integers(len(srcs)))]
        return src, _inv(r_inv)

    def _pick_neg_branch(avoid_node: int, pos_set: Set[int]) -> Optional[Tuple[int, Tuple[int, int]]]:
        r"""Pick a negated branch (e_n, (r_n, -2)) that excludes at least one distractor in pos_set \ {avoid_node}."""
        cands = [x for x in pos_set if x != avoid_node]
        if cands:
            d = cands[int(rng.integers(len(cands)))]
            edge = _pick_in_edge(d)
            if edge is not None:
                en, rn = edge
                if avoid_node not in adj_full[en].get(rn, set()):
                    return (en, (rn, -2))
        return None

    # Sample anchored on missing edges (h, r, t) in test_ext so hard answers are guaranteed!
    for h, r, t in test_ext:
        _try_add("1p", (h, (r,)))

        # 2p: e0 --r0--> h --r--> t  OR  h --r--> t --r2--> t2
        e0_edge = _pick_in_edge(h)
        if e0_edge is not None:
            e0, r0 = e0_edge
            _try_add("2p", (e0, (r0, r)))
            # 3p
            e_m1 = _pick_in_edge(e0)
            if e_m1 is not None:
                _try_add("3p", (e_m1[0], (e_m1[1], r0, r)))

        # 2i / 3i / 2u / 2in / 3in anchored on t
        b2 = _pick_in_edge(t)
        if b2 is not None and b2 != (h, r):
            _try_add("2i", ((h, (r,)), (b2[0], (b2[1],))))
            _try_add("2u", ((h, (r,)), (b2[0], (b2[1],)), (-1,)))
            # ip & up: project one more hop from t
            out_rels = list(adj_full[t].keys())
            if out_rels:
                r3 = out_rels[int(rng.integers(len(out_rels)))]
                _try_add("ip", (((h, (r,)), (b2[0], (b2[1],))), (r3,)))
                _try_add("up", (((h, (r,)), (b2[0], (b2[1],)), (-1,)), (r3,)))
            b3 = _pick_in_edge(t)
            if b3 is not None and b3 != (h, r) and b3 != b2:
                _try_add("3i", ((h, (r,)), (b2[0], (b2[1],)), (b3[0], (b3[1],))))
            # pi: (e0 --r0--> h --r--> t) & (b2 -> t)
            if e0_edge is not None:
                _try_add("pi", ((e0_edge[0], (e0_edge[1], r)), (b2[0], (b2[1],))))
            # 2in / 3in / inp / pin / pni
            pos1 = adj_full[h].get(r, set())
            neg_b = _pick_neg_branch(t, pos1)
            if neg_b is not None:
                _try_add("2in", ((h, (r,)), neg_b))
                _try_add("3in", ((h, (r,)), (b2[0], (b2[1],)), neg_b))
                if out_rels:
                    _try_add("inp", (((h, (r,)), neg_b), (out_rels[int(rng.integers(len(out_rels)))],)))
                if e0_edge is not None:
                    _try_add("pin", ((e0_edge[0], (e0_edge[1], r)), neg_b))
            # pni: neg 2p branch & pos 1p branch (h, r) -> t
            if neg_b is not None:
                en, (rn, _) = neg_b
                e_pre = _pick_in_edge(en)
                if e_pre is not None:
                    _try_add("pni", ((e_pre[0], (e_pre[1], rn, -2)), (h, (r,))))

        if all(len(queries[qt]) >= max_per_type for qt in ALL_14_TYPES):
            break

    return {
        "queries": queries,
        "easy_answers": easy_ans,
        "hard_answers": hard_ans,
    }
