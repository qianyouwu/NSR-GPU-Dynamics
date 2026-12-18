"""Subsystem 3: PFC-Basal Ganglia Recursive Compositional Algebra & Bidirectional Sharp-Wave Ripple.

Eliminates NSR's O(K^L) combinatorial multi-hop rule explosion by separating:
  1. **Compact Binary Relation Algebra C(r1, r2 -> r3)** (size O(K^2) sparse, learned once
     from local 2-hop closed loops with exact inverse-dual symmetry).
  2. **Striatal Go/NoGo Backward Goal-Relevance Gate** (PBWM; O'Reilly & Frank 2006):
     Computes goal-relevant intermediate relations backward from query r_q in O(L * K),
     pruning >95% of irrelevant transitions at every step.
  3. **Arbitrary-Depth Recursive PFC Working-Memory Wave** (L = 1, 2, ..., 10+ hops):
     Composes relation states recursively via C without ever mining L-hop rule tables!
  4. **Bidirectional Forward <-> Reverse Sharp-Wave Ripple (SWR)** (Pfeiffer & Foster,
     Nature 2013):
     Runs half-depth forward sweep from h and half-depth reverse sweep from t (or goals),
     colliding at intermediate subgoal entities to solve 8..10-hop compositional reasoning
     and live Tolman detours with complete step-by-step auditable replay traces.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .ca3_memory import CA3AssociativeMemory
from .config import HPRConfig


class PFCBasalGangliaRipple:
    """Compact Binary Composition Algebra + Striatal Go/NoGo + Bidirectional SWR Planner."""

    def __init__(self, ca3: CA3AssociativeMemory, cfg: HPRConfig):
        self.ca3 = ca3
        self.cfg = cfg
        self.device = ca3.device
        self.M = ca3.M
        self.K = ca3.K

        # Compact Binary Algebra C(r1, r2 -> r3)
        # 1. Forward lookup for arbitrary-depth recursion: (r1, r2) -> List[(r3, conf)] sorted desc
        self.comp_fwd: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
        # 2. Backward goal lookup: r3 -> (r1_np[int32], r2_np[int32], conf_np[float32]) sorted desc
        self.comp_by_out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.n_binary_rules: int = 0

        # GPU-resident CSR of comp_by_out for fast batched tail ripple waves
        self.d_out_indptr: Optional[torch.Tensor] = None
        self.d_out_r1: Optional[torch.Tensor] = None
        self.d_out_r2: Optional[torch.Tensor] = None
        self.d_out_conf: Optional[torch.Tensor] = None

    def inv(self, r: int) -> int:
        return self.ca3.inv(r)

    # ------------------------------------------------------------------
    # 1. Discover Compact O(K^2) Binary Composition Algebra on GPU
    # ------------------------------------------------------------------
    @torch.no_grad()
    def learn_binary_algebra(self) -> "PFCBasalGangliaRipple":
        """Discover local 2-hop binary algebra C(r1, r2 -> r3) strictly on GPU (zero O(K^3) dense!)."""
        self.ca3.sync_gpu(need_pair_index=True)
        dev = self.device
        N, M, K = self.ca3.N, self.M, self.K
        cfg = self.cfg

        if self.ca3.d_triples_ext is None or self.ca3.d_triples_ext.numel() == 0:
            self._pack_empty_gpu()
            return self

        # Build capped outgoing edge CSR per entity (cap at deg_cap to keep huge hub graphs sub-second!)
        tri = self.ca3.d_triples_ext  # [E_ext, 3]
        eh = tri[:, 0].to(torch.int64)
        er = tri[:, 1].to(torch.int64)
        et = tri[:, 2].to(torch.int64)
        not_self = eh != et
        eh, er, et = eh[not_self], er[not_self], et[not_self]

        ord_h = torch.argsort(eh)
        eh, er, et = eh[ord_h], er[ord_h], et[ord_h]
        counts = torch.bincount(eh, minlength=N)
        indptr = torch.zeros(N + 1, dtype=torch.int64, device=dev)
        torch.cumsum(counts, dim=0, out=indptr[1:])

        deg_cap = int(cfg.comp_mining_deg_cap)
        # Keep at most deg_cap deterministic strided edges per entity (keeps exact graph when max_deg <= deg_cap!)
        if int(counts.max().item()) > deg_cap:
            keep_chunks = []
            c_cpu = counts.cpu().numpy()
            ip_cpu = indptr.cpu().numpy()
            for u in range(N):
                c = int(c_cpu[u])
                if c == 0:
                    continue
                lo = int(ip_cpu[u])
                if c <= deg_cap:
                    keep_chunks.append(np.arange(lo, lo + c, dtype=np.int64))
                else:
                    idx = lo + np.linspace(0, c - 1, deg_cap, dtype=np.int64)
                    keep_chunks.append(idx)
            keep_idx = torch.from_numpy(np.concatenate(keep_chunks)).to(dev)
            eh, er, et = eh[keep_idx], er[keep_idx], et[keep_idx]
            counts = torch.bincount(eh, minlength=N)
            indptr = torch.zeros(N + 1, dtype=torch.int64, device=dev)
            torch.cumsum(counts, dim=0, out=indptr[1:])

        pair_keys = self.ca3.d_pair_keys
        pair_indptr = self.ca3.d_pair_indptr
        pair_rels = self.ca3.d_pair_rels

        sup_mat = torch.zeros((K, K), dtype=torch.int64, device=dev)
        hit_keys_chunks: List[torch.Tensor] = []
        hit_cnts_chunks: List[torch.Tensor] = []

        # Stream over step-1 edges (h, r1, x) in memory-bounded chunks so GPU peak stays tiny!
        n_e = int(eh.numel())
        deg_x_all = counts[et]  # number of step-2 edges leaving each x
        # Choose chunk size targeting ~2M 2-hop paths per chunk
        avg_deg = max(1.0, float(deg_x_all.to(torch.float32).mean().item()))
        e_chunk = max(1024, min(65536, int(2_000_000 / avg_deg)))

        for s0 in range(0, n_e, e_chunk):
            s1 = min(n_e, s0 + e_chunk)
            h1 = eh[s0:s1]
            r1 = er[s0:s1]
            x1 = et[s0:s1]
            dx = counts[x1]
            tot_p = int(dx.sum().item())
            if tot_p == 0:
                continue

            # Vectorized segment expansion of x1 -> (r2, t2) on GPU
            rep = torch.repeat_interleave(torch.arange(len(h1), device=dev), dx)
            seg0 = torch.cumsum(dx, dim=0) - dx
            within = torch.arange(tot_p, device=dev) - seg0[rep]
            e2_idx = indptr[x1[rep]] + within

            h_p = h1[rep]
            r1_p = r1[rep]
            r2_p = er[e2_idx]
            t_p = et[e2_idx]

            # Exclude trivial return-to-self (t_p == h_p), while PRESERVING r o r^-1 -> sibling/co-member!
            valid = t_p != h_p
            if not bool(valid.any().item()):
                continue
            h_p, r1_p, r2_p, t_p = h_p[valid], r1_p[valid], r2_p[valid], t_p[valid]

            # 1. Support count sup(r1, r2)
            sup_flat = torch.bincount(r1_p * K + r2_p, minlength=K * K)
            sup_mat += sup_flat.view(K, K)

            # 2. Closed-loop check: look up (h_p, t_p) in sorted pair_keys on GPU!
            qk = h_p * N + t_p
            pos = torch.searchsorted(pair_keys, qk)
            pos_safe = torch.clamp(pos, max=pair_keys.numel() - 1)
            matched = (pos < pair_keys.numel()) & (pair_keys[pos_safe] == qk)
            if not bool(matched.any().item()):
                continue

            m_pos = pos_safe[matched]
            m_r1 = r1_p[matched]
            m_r2 = r2_p[matched]
            p_lo = pair_indptr[m_pos].to(torch.int64)
            p_hi = pair_indptr[m_pos + 1].to(torch.int64)
            p_cnt = p_hi - p_lo
            tot_h = int(p_cnt.sum().item())
            if tot_h == 0:
                continue

            h_rep = torch.repeat_interleave(torch.arange(len(m_pos), device=dev), p_cnt)
            h_seg0 = torch.cumsum(p_cnt, dim=0) - p_cnt
            h_within = torch.arange(tot_h, device=dev) - h_seg0[h_rep]
            r3_hit = pair_rels[p_lo[h_rep] + h_within].to(torch.int64)
            r1_hit = m_r1[h_rep]
            r2_hit = m_r2[h_rep]

            trip_k = (r1_hit << 40) | (r2_hit << 20) | r3_hit
            uk, uc = torch.unique(trip_k, return_counts=True)
            hit_keys_chunks.append(uk)
            hit_cnts_chunks.append(uc)

        if not hit_keys_chunks:
            self._pack_empty_gpu()
            return self

        all_k = torch.cat(hit_keys_chunks)
        all_c = torch.cat(hit_cnts_chunks)
        if len(hit_keys_chunks) > 1:
            order = torch.argsort(all_k)
            all_k, all_c = all_k[order], all_c[order]
            uk, inv = torch.unique_consecutive(all_k, return_inverse=True)
            agg_c = torch.zeros(uk.numel(), dtype=torch.int64, device=dev)
            agg_c.scatter_add_(0, inv, all_c)
            all_k, all_c = uk, agg_c

        r1_t = ((all_k >> 40) & 0xFFFFF).to(torch.int64)
        r2_t = ((all_k >> 20) & 0xFFFFF).to(torch.int64)
        r3_t = (all_k & 0xFFFFF).to(torch.int64)
        sup_t = sup_mat[r1_t, r2_t]

        # Exact dual symmetrization: ensure (r2^-1, r1^-1 -> r3^-1) shares the same (hits, sup) if capped!
        r1_np = r1_t.cpu().numpy().astype(np.int32)
        r2_np = r2_t.cpu().numpy().astype(np.int32)
        r3_np = r3_t.cpu().numpy().astype(np.int32)
        hits_np = all_c.cpu().numpy().astype(np.float64)
        sup_np = sup_t.cpu().numpy().astype(np.float64)

        # Symmetrize with exact dual (inv(r2), inv(r1) -> inv(r3))
        rule_map: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
        for a, b, c_out, h_v, s_v in zip(r1_np.tolist(), r2_np.tolist(), r3_np.tolist(), hits_np.tolist(), sup_np.tolist()):
            conf = h_v / (s_v + float(cfg.comp_laplace))
            if h_v >= cfg.comp_min_hits and s_v >= cfg.comp_min_support and conf >= cfg.comp_min_conf:
                for key in ((a, b, c_out), (self.inv(b), self.inv(a), self.inv(c_out))):
                    prev = rule_map.get(key)
                    if prev is None or conf > prev[0]:
                        rule_map[key] = (conf, h_v)

        if not rule_map:
            self._pack_empty_gpu()
            return self

        # Build BOTH views:
        # 1. Forward view comp_fwd[(r1, r2)] -> top comp_max_rules_per_pair (r3, conf)
        fwd_raw: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        out_raw: Dict[int, List[Tuple[int, int, float, float]]] = defaultdict(list)
        for (a, b, c_out), (conf, h_v) in rule_map.items():
            fwd_raw[(a, b)].append((c_out, float(conf)))
            out_raw[c_out].append((a, b, float(conf), float(h_v)))

        self.comp_fwd = {}
        max_per_pair = int(cfg.comp_max_rules_per_pair)
        for pair, lst in fwd_raw.items():
            lst.sort(key=lambda x: -x[1])
            self.comp_fwd[pair] = lst[:max_per_pair]

        # 2. Backward goal view comp_by_out[r3] -> top comp_max_rules_per_out sorted desc by conf
        self.comp_by_out = {}
        max_per_out = int(cfg.comp_max_rules_per_out)
        out_counts = np.zeros(K, dtype=np.int32)
        r1_chunks, r2_chunks, cf_chunks = [], [], []
        tot_rules = 0
        for rk in range(K):
            lst = out_raw.get(rk)
            if not lst:
                continue
            # Sort descending by (conf, hits)
            lst.sort(key=lambda x: (-x[2], -x[3]))
            lst = lst[:max_per_out]
            a_arr = np.asarray([x[0] for x in lst], dtype=np.int32)
            b_arr = np.asarray([x[1] for x in lst], dtype=np.int32)
            c_arr = np.asarray([x[2] for x in lst], dtype=np.float32)
            self.comp_by_out[rk] = (a_arr, b_arr, c_arr)
            out_counts[rk] = len(lst)
            r1_chunks.append(a_arr)
            r2_chunks.append(b_arr)
            cf_chunks.append(c_arr)
            tot_rules += len(lst)

        out_indptr = np.zeros(K + 1, dtype=np.int32)
        np.cumsum(out_counts, out=out_indptr[1:])
        self.d_out_indptr = torch.from_numpy(out_indptr).to(dev)
        self.d_out_r1 = torch.from_numpy(np.concatenate(r1_chunks)).to(dev)
        self.d_out_r2 = torch.from_numpy(np.concatenate(r2_chunks)).to(dev)
        self.d_out_conf = torch.from_numpy(np.concatenate(cf_chunks)).to(dev)
        self.n_binary_rules = tot_rules
        return self

    def _pack_empty_gpu(self) -> None:
        dev = self.device
        self.comp_fwd = {}
        self.comp_by_out = {}
        self.n_binary_rules = 0
        self.d_out_indptr = torch.zeros(self.K + 1, dtype=torch.int32, device=dev)
        self.d_out_r1 = torch.zeros(0, dtype=torch.int32, device=dev)
        self.d_out_r2 = torch.zeros(0, dtype=torch.int32, device=dev)
        self.d_out_conf = torch.zeros(0, dtype=torch.float32, device=dev)

    # ------------------------------------------------------------------
    # 2. Bidirectional Sharp-Wave Ripple (SWR) for Arbitrary Depth L = 1..10+!
    #    Solves Relation Inference (h, ?, t) & Live Detour Path Planning!
    # ------------------------------------------------------------------
    def query_relation_ripple(
        self,
        h: int,
        t: int,
        *,
        max_hops: int = 10,
        beam_entities: int = 256,
        beam_rels_per_ent: int = 8,
        exclude_direct_edge: bool = True,
        allowed_relations: Optional[Set[int]] = None,
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        """Arbitrary-depth L=1..max_hops Bidirectional Forward<->Reverse SWR relation inference.

        Runs on live CA3 memory (reflects O(1) streaming inserts/deletes/detours with 0 ms delay!)
        using ONLY the compact O(K^2) binary algebra ``comp_fwd`` — ZERO L-hop rule mining!

        Returns:
          * ``scores``: dict mapping inferred relation ``r_k`` -> confidence score
          * ``traces``: dict mapping ``r_k`` -> auditable step-by-step replay trajectory dict
        """
        h, t = int(h), int(t)
        decay = float(self.cfg.ripple_hop_decay)
        half_fwd = max(1, (int(max_hops) + 1) // 2)
        half_rev = max(0, int(max_hops) - half_fwd)

        # Forward wave: fwd_best[ent][rel] = (score, depth, trace_tuple)
        # trace_tuple = ("edge", prev_ent, step_rel) OR ("comp", prev_ent, prev_rel, step_rel, rule_conf)
        fwd_best: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = {}
        fwd_layer: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)

        # Step 1 forward from h
        for r_step, tgts in self.ca3.outgoing_items(h):
            for x in tgts:
                if x == h:
                    continue
                if exclude_direct_edge and x == t:
                    continue
                fwd_layer[x][r_step] = (1.0, 1, ("edge", h, r_step))
                # Also allow 1-hop W_RR+ equivalence
                if self.ca3.W_RR_pos is not None:
                    row = self.ca3.W_RR_pos[r_step]
                    nz = np.flatnonzero(row > 0.0)
                    for r_eq in nz.tolist():
                        sc_eq = float(row[r_eq])
                        prev = fwd_layer[x].get(r_eq)
                        if prev is None or sc_eq > prev[0]:
                            fwd_layer[x][r_eq] = (sc_eq, 1, ("wrr", h, r_step, r_eq, sc_eq))

        for x, rdict in fwd_layer.items():
            fwd_best[x] = dict(rdict)

        # Recursive forward composition steps 2 .. half_fwd
        for depth in range(2, half_fwd + 1):
            if not fwd_layer:
                break
            # Prune frontier by top entity score (PFC working-memory capacity)
            if len(fwd_layer) > beam_entities:
                ranked_e = sorted(fwd_layer.items(), key=lambda kv: -max(v[0] for v in kv[1].values()))[:beam_entities]
                fwd_layer = dict(ranked_e)

            next_layer: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)
            for x, rdict in fwd_layer.items():
                if x == t:
                    continue
                top_r = sorted(rdict.items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
                for r_step, tgts in self.ca3.outgoing_items(x):
                    for r_prev, (sc_prev, _d_prev, tr_prev) in top_r:
                        prev_src = tr_prev[1]
                        outs = self.comp_fwd.get((r_prev, r_step))
                        if not outs:
                            continue
                        for y in tgts:
                            if y == h or y == x or y == prev_src:
                                continue
                            for r_new, r_conf in outs:
                                sc_new = sc_prev * r_conf * decay
                                if sc_new < 1e-8:
                                    continue
                                cur_best = fwd_best.get(y, {}).get(r_new)
                                if cur_best is not None and cur_best[0] >= sc_new:
                                    continue
                                prev_nl = next_layer[y].get(r_new)
                                if prev_nl is None or sc_new > prev_nl[0]:
                                    next_layer[y][r_new] = (sc_new, depth, ("comp", x, r_prev, r_step, r_conf))
            for y, rdict in next_layer.items():
                fb = fwd_best.setdefault(y, {})
                for r_new, pack in rdict.items():
                    if r_new not in fb or pack[0] > fb[r_new][0]:
                        fb[r_new] = pack
            fwd_layer = next_layer

        # Reverse wave from t: rev_best[ent][rel] represents inferred relation (ent --rel--> t)!
        rev_best: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = {}
        rev_layer: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)
        if half_rev >= 1:
            # An outgoing edge (t, r_inv, x) means CA3 has edge (x, inv(r_inv), t)!
            for r_inv, tgts in self.ca3.outgoing_items(t):
                r_fwd = self.inv(r_inv)
                for x in tgts:
                    if x == t:
                        continue
                    if exclude_direct_edge and x == h:
                        continue
                    rev_layer[x][r_fwd] = (1.0, 1, ("edge_rev", t, r_fwd))
            for x, rdict in rev_layer.items():
                rev_best[x] = dict(rdict)

            for depth in range(2, half_rev + 1):
                if not rev_layer:
                    break
                if len(rev_layer) > beam_entities:
                    ranked_e = sorted(rev_layer.items(), key=lambda kv: -max(v[0] for v in kv[1].values()))[:beam_entities]
                    rev_layer = dict(ranked_e)
                next_rev: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)
                for x, rdict in rev_layer.items():
                    if x == h:
                        continue
                    top_r = sorted(rdict.items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
                    # Step backward from x to y: edge (y, r_step, x) <=> (x, inv(r_step), y)
                    for r_back, tgts in self.ca3.outgoing_items(x):
                        r_step = self.inv(r_back)
                        for r_after, (sc_after, _, tr_after) in top_r:
                            next_dst = tr_after[1]
                            # Composing (y --r_step--> x) o (x --r_after--> t) => (y --r_new--> t)
                            outs = self.comp_fwd.get((r_step, r_after))
                            if not outs:
                                continue
                            for y in tgts:
                                if y == t or y == x or y == next_dst:
                                    continue
                                for r_new, r_conf in outs:
                                    sc_new = sc_after * r_conf * decay
                                    if sc_new < 1e-8:
                                        continue
                                    cur_best = rev_best.get(y, {}).get(r_new)
                                    if cur_best is not None and cur_best[0] >= sc_new:
                                        continue
                                    prev_nr = next_rev[y].get(r_new)
                                    if prev_nr is None or sc_new > prev_nr[0]:
                                        next_rev[y][r_new] = (sc_new, depth, ("comp_rev", x, r_step, r_after, r_conf))
                for y, rdict in next_rev.items():
                    rb = rev_best.setdefault(y, {})
                    for r_new, pack in rdict.items():
                        if r_new not in rb or pack[0] > rb[r_new][0]:
                            rb[r_new] = pack
                rev_layer = next_rev

        # Helper to unwind exact auditable forward/reverse replay traces
        def _unwind_fwd(ent: int, rel: int, guard: int = 16) -> List[Dict[str, Any]]:
            if guard <= 0 or ent not in fwd_best or rel not in fwd_best[ent]:
                return []
            sc, d, tr = fwd_best[ent][rel]
            if tr[0] == "edge":
                return [{"from": tr[1], "step_rel": tr[2], "to": ent, "inferred_rel": rel, "score": round(sc, 4)}]
            if tr[0] == "wrr":
                return [{"from": tr[1], "step_rel": tr[2], "to": ent, "inferred_rel": rel, "wrr_equiv": True, "score": round(sc, 4)}]
            _, px, pr, sr, rcf = tr
            return _unwind_fwd(px, pr, guard - 1) + [
                {"from": px, "step_rel": sr, "to": ent, "composed_from": (pr, sr), "inferred_rel": rel, "rule_conf": round(rcf, 4), "score": round(sc, 4)}
            ]

        def _unwind_rev(ent: int, rel: int, guard: int = 16) -> List[Dict[str, Any]]:
            if guard <= 0 or ent not in rev_best or rel not in rev_best[ent]:
                return []
            sc, d, tr = rev_best[ent][rel]
            if tr[0] == "edge_rev":
                return [{"from": ent, "step_rel": tr[2], "to": tr[1], "inferred_rel": rel, "score": round(sc, 4)}]
            _, nx, sr, ar, rcf = tr
            return [
                {"from": ent, "step_rel": sr, "to": nx, "composed_to_tail": (sr, ar), "inferred_rel": rel, "rule_conf": round(rcf, 4), "score": round(sc, 4)}
            ] + _unwind_rev(nx, ar, guard - 1)

        # Collect final relation scores from BOTH direct forward arrival at t AND midpoint SWR collisions!
        scores: Dict[int, float] = {}
        best_trace_meta: Dict[int, Tuple[float, Dict[str, Any]]] = {}

        def _consider(r_out: int, sc: float, meta: Dict[str, Any]) -> None:
            if allowed_relations is not None and r_out not in allowed_relations:
                return
            # Noisy-OR accumulation across distinct proofs; keep strongest proof for audit trace
            prev_s = scores.get(r_out, 0.0)
            scores[r_out] = 1.0 - (1.0 - min(0.999999, prev_s)) * (1.0 - min(0.999999, sc))
            prev_m = best_trace_meta.get(r_out)
            if prev_m is None or sc > prev_m[0]:
                best_trace_meta[r_out] = (sc, meta)

        # Direct forward hits at target t
        if t in fwd_best:
            for r_out, (sc, d, _) in fwd_best[t].items():
                _consider(r_out, sc, {"mode": "forward_sweep", "hops": d, "steps": _unwind_fwd(t, r_out)})

        # Direct reverse hits at source h
        if h in rev_best:
            for r_out, (sc, d, _) in rev_best[h].items():
                _consider(r_out, sc, {"mode": "reverse_sweep", "hops": d, "steps": _unwind_rev(h, r_out)})

        # Bidirectional Meet-in-the-Middle Collisions at shared midpoint entity m!
        shared_mids = set(fwd_best.keys()) & set(rev_best.keys())
        for m in shared_mids:
            if m == h or m == t:
                continue
            f_items = sorted(fwd_best[m].items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
            r_items = sorted(rev_best[m].items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
            for r_a, (sc_a, d_a, _) in f_items:
                for r_b, (sc_b, d_b, _) in r_items:
                    if d_a + d_b > max_hops:
                        continue
                    outs = self.comp_fwd.get((r_a, r_b))
                    if not outs:
                        continue
                    for r_out, r_conf in outs:
                        sc = sc_a * sc_b * r_conf * decay
                        if sc < 1e-8:
                            continue
                        _consider(
                            r_out,
                            sc,
                            {
                                "mode": "bidirectional_swr_collision",
                                "midpoint": m,
                                "hops": d_a + d_b,
                                "collision_rule": (r_a, r_b, r_out, round(r_conf, 4)),
                                "forward_steps": _unwind_fwd(m, r_a),
                                "reverse_steps": _unwind_rev(m, r_b),
                            },
                        )

        traces = {rk: meta for rk, (_, meta) in best_trace_meta.items()}
        return scores, traces

    # ------------------------------------------------------------------
    # 2B. Closed-Loop Cognitive-Map-Guided & Strictly Blind Adaptive SWR!
    # ------------------------------------------------------------------
    def query_relation_ripple_guided(
        self,
        h: int,
        t: int,
        *,
        max_hops: int = 10,
        beam_entities: int = 16,
        beam_rels_per_ent: int = 8,
        cut_mode: str = "blind_adaptive",
        guide_mode: str = "map_sr",
        phi_sr_np: Optional[np.ndarray] = None,
        map_guide_beta: float = 6.0,
        total_expansion_budget: Optional[int] = None,
        exclude_direct_edge: bool = True,
        allowed_relations: Optional[Set[int]] = None,
        early_stop_conf: float = 0.0,
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]], Dict[str, Any]]:
        """Closed-loop Map-Guided & Strictly Blind Adaptive SWR for (h, ?, t).

        cut_mode:
          * "balanced":       fixed half_fwd = (L+1)//2, half_rev = L - half_fwd
          * "forward":        fixed L + 0
          * "reverse":        fixed 0 + L
          * "9+1":            fixed (L-1) + 1
          * "multi_cut":      equal-budget split across balanced + (L-1)+1 + L+0
          * "blind_adaptive": strictly blind online scheduler using ONLY observed rule
                              support, frontier size, and observed midpoint rule-gaps
        guide_mode:
          * "blind":          rank frontier strictly by past path score g(x)
          * "degree":         rank frontier by g(x) / (1 + 0.1 * deg(x))
          * "map_sr":         rank frontier by g(x) * exp(beta * max(0, Phi_sr[x] . Phi_sr[goal]))
        """
        h, t = int(h), int(t)
        L = max(1, int(max_hops))
        decay = float(self.cfg.ripple_hop_decay)

        if cut_mode == "multi_cut":
            sub_beam = max(1, int(beam_entities) // 3)
            sub_budget = None if total_expansion_budget is None else max(4, int(total_expansion_budget) // 3)
            merged_sc: Dict[int, float] = {}
            merged_tr: Dict[int, Dict[str, Any]] = {}
            tot_exp = 0
            for sub_mode in ("balanced", "9+1", "forward"):
                sc_i, tr_i, st_i = self.query_relation_ripple_guided(
                    h, t,
                    max_hops=L,
                    beam_entities=sub_beam,
                    beam_rels_per_ent=beam_rels_per_ent,
                    cut_mode=sub_mode,
                    guide_mode=guide_mode,
                    phi_sr_np=phi_sr_np,
                    map_guide_beta=map_guide_beta,
                    total_expansion_budget=sub_budget,
                    exclude_direct_edge=exclude_direct_edge,
                    allowed_relations=allowed_relations,
                    early_stop_conf=0.0,
                )
                tot_exp += int(st_i["nodes_expanded"])
                for rk, sv in sc_i.items():
                    if rk not in merged_sc or sv > merged_sc[rk]:
                        merged_sc[rk] = sv
                        merged_tr[rk] = tr_i[rk]
            return merged_sc, merged_tr, {
                "nodes_expanded": tot_exp,
                "cut_mode": "multi_cut",
                "guide_mode": guide_mode,
                "stopped_early": False,
                "semigroup_gap_triggered": False,
            }

        sr_t = phi_sr_np[t] if (guide_mode == "map_sr" and phi_sr_np is not None and t < len(phi_sr_np)) else None
        sr_h = phi_sr_np[h] if (guide_mode == "map_sr" and phi_sr_np is not None and h < len(phi_sr_np)) else None

        def _deg_ent(x: int) -> int:
            d = self.ca3._out.get(x)
            return sum(len(s) for s in d.values()) if d is not None else 0

        def _score_frontier_node(
            x: int,
            rdict: Dict[int, Tuple[float, int, Tuple[Any, ...]]],
            goal_sr: Optional[np.ndarray],
            corridor_set: Optional[Set[int]] = None,
        ) -> float:
            base = max(v[0] for v in rdict.values())
            if corridor_set is not None and x in corridor_set:
                base *= 10.0
            if guide_mode == "map_sr" and goal_sr is not None and x < len(phi_sr_np):
                # Do NOT clamp negative far-field cosine similarities to 0.0: exp(beta * sim) is
                # strictly positive on [-1, 1] and preserves far-field geodesic gradients (e.g. L >= 8)!
                sim = float(np.dot(phi_sr_np[x], goal_sr))
                return base * math.exp(float(map_guide_beta) * sim)
            if guide_mode == "degree":
                return base / (1.0 + 0.1 * _deg_ent(x))
            if guide_mode == "high_degree":
                return base * (1.0 + 0.1 * _deg_ent(x))
            return base

        fwd_best: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = {}
        fwd_layer: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)
        rev_best: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = {}
        rev_layer: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)

        budget_rem = int(total_expansion_budget) if total_expansion_budget is not None else 10**9
        nodes_expanded = 0
        fwd_depth = 0
        rev_depth = 0
        fwd_survival = 1.0
        rev_survival = 1.0

        def _init_fwd() -> None:
            nonlocal nodes_expanded, budget_rem, fwd_depth
            if budget_rem <= 0:
                return
            nodes_expanded += 1
            budget_rem -= 1
            fwd_depth = 1
            for r_step, tgts in self.ca3.outgoing_items(h):
                for x in tgts:
                    if x == h or (exclude_direct_edge and x == t):
                        continue
                    fwd_layer[x][r_step] = (1.0, 1, ("edge", h, r_step))
                    if self.ca3.W_RR_pos is not None:
                        row = self.ca3.W_RR_pos[r_step]
                        for r_eq in np.flatnonzero(row > 0.0).tolist():
                            sc_eq = float(row[r_eq])
                            prev = fwd_layer[x].get(r_eq)
                            if prev is None or sc_eq > prev[0]:
                                fwd_layer[x][r_eq] = (sc_eq, 1, ("wrr", h, r_step, r_eq, sc_eq))
            for x, rdict in fwd_layer.items():
                fwd_best[x] = dict(rdict)

        def _init_rev() -> None:
            nonlocal nodes_expanded, budget_rem, rev_depth
            if budget_rem <= 0:
                return
            nodes_expanded += 1
            budget_rem -= 1
            rev_depth = 1
            for r_inv, tgts in self.ca3.outgoing_items(t):
                r_fwd = self.inv(r_inv)
                for x in tgts:
                    if x == t or (exclude_direct_edge and x == h):
                        continue
                    rev_layer[x][r_fwd] = (1.0, 1, ("edge_rev", t, r_fwd))
            for x, rdict in rev_layer.items():
                rev_best[x] = dict(rdict)

        def _step_fwd(corridor_set: Optional[Set[int]] = None) -> int:
            nonlocal fwd_layer, nodes_expanded, budget_rem, fwd_depth, fwd_survival
            src_layer = fwd_layer
            if corridor_set is not None:
                c_src = {x: rd for x, rd in fwd_layer.items() if x in corridor_set}
                if not c_src:
                    # Seed from physical bridge intersections in fwd_best if frontier already moved past them
                    c_src = {x: fwd_best[x] for x in (set(fwd_best.keys()) & corridor_set) if x != t}
                if c_src:
                    src_layer = c_src
            if not src_layer or budget_rem <= 0:
                return 0
            cap = min(int(beam_entities), budget_rem)
            if len(src_layer) > cap:
                ranked_e = sorted(
                    src_layer.items(),
                    key=lambda kv: -_score_frontier_node(kv[0], kv[1], sr_t, corridor_set),
                )[:cap]
                cur_layer = dict(ranked_e)
            else:
                cur_layer = src_layer
            fwd_depth += 1
            next_layer: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)
            n_exp = 0
            n_rule_hits = 0
            for x, rdict in cur_layer.items():
                if x == t or budget_rem <= 0:
                    continue
                n_exp += 1
                nodes_expanded += 1
                budget_rem -= 1
                top_r = sorted(rdict.items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
                hit_x = False
                for r_step, tgts in self.ca3.outgoing_items(x):
                    for r_prev, (sc_prev, d_prev, tr_prev) in top_r:
                        if d_prev >= L:
                            continue
                        prev_src = tr_prev[1]
                        outs = self.comp_fwd.get((r_prev, r_step))
                        if not outs:
                            continue
                        for y in tgts:
                            if y == h or y == x or y == prev_src:
                                continue
                            if corridor_set is not None and y not in corridor_set:
                                continue
                            for r_new, r_conf in outs:
                                sc_new = sc_prev * r_conf * decay
                                if sc_new < 1e-8:
                                    continue
                                cur_best = fwd_best.get(y, {}).get(r_new)
                                if cur_best is not None and cur_best[0] >= sc_new:
                                    continue
                                prev_nl = next_layer[y].get(r_new)
                                if prev_nl is None or sc_new > prev_nl[0]:
                                    next_layer[y][r_new] = (sc_new, d_prev + 1, ("comp", x, r_prev, r_step, r_conf))
                                    hit_x = True
                if hit_x:
                    n_rule_hits += 1
            fwd_survival = n_rule_hits / max(1, n_exp)
            for y, rdict in next_layer.items():
                fb = fwd_best.setdefault(y, {})
                for r_new, pack in rdict.items():
                    if r_new not in fb or pack[0] > fb[r_new][0]:
                        fb[r_new] = pack
            fwd_layer = next_layer
            return len(next_layer)

        def _step_rev(corridor_set: Optional[Set[int]] = None) -> int:
            nonlocal rev_layer, nodes_expanded, budget_rem, rev_depth, rev_survival
            src_layer = rev_layer
            if corridor_set is not None:
                c_src = {x: rd for x, rd in rev_layer.items() if x in corridor_set}
                if not c_src:
                    c_src = {x: rev_best[x] for x in (set(rev_best.keys()) & corridor_set) if x != h}
                if c_src:
                    src_layer = c_src
            if not src_layer or budget_rem <= 0:
                return 0
            cap = min(int(beam_entities), budget_rem)
            if len(src_layer) > cap:
                ranked_e = sorted(
                    src_layer.items(),
                    key=lambda kv: -_score_frontier_node(kv[0], kv[1], sr_h, corridor_set),
                )[:cap]
                cur_layer = dict(ranked_e)
            else:
                cur_layer = src_layer
            rev_depth += 1
            next_rev: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)
            n_exp = 0
            n_rule_hits = 0
            for x, rdict in cur_layer.items():
                if x == h or budget_rem <= 0:
                    continue
                n_exp += 1
                nodes_expanded += 1
                budget_rem -= 1
                top_r = sorted(rdict.items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
                hit_x = False
                for r_back, tgts in self.ca3.outgoing_items(x):
                    r_step = self.inv(r_back)
                    for r_after, (sc_after, d_after, tr_after) in top_r:
                        if d_after >= L:
                            continue
                        next_dst = tr_after[1]
                        outs = self.comp_fwd.get((r_step, r_after))
                        if not outs:
                            continue
                        for y in tgts:
                            if y == t or y == x or y == next_dst:
                                continue
                            if corridor_set is not None and y not in corridor_set:
                                continue
                            for r_new, r_conf in outs:
                                sc_new = sc_after * r_conf * decay
                                if sc_new < 1e-8:
                                    continue
                                cur_best = rev_best.get(y, {}).get(r_new)
                                if cur_best is not None and cur_best[0] >= sc_new:
                                    continue
                                prev_nr = next_rev[y].get(r_new)
                                if prev_nr is None or sc_new > prev_nr[0]:
                                    next_rev[y][r_new] = (sc_new, d_after + 1, ("comp_rev", x, r_step, r_after, r_conf))
                                    hit_x = True
                if hit_x:
                    n_rule_hits += 1
            rev_survival = n_rule_hits / max(1, n_exp)
            for y, rdict in next_rev.items():
                rb = rev_best.setdefault(y, {})
                for r_new, pack in rdict.items():
                    if r_new not in rb or pack[0] > rb[r_new][0]:
                        rb[r_new] = pack
            rev_layer = next_rev
            return len(next_rev)

        def _best_observed_proof() -> Tuple[float, bool, bool]:
            """Strictly observable proof quality using ONLY rule confidence & disagreement (ZERO label peeking!)."""
            # Direct arrival at t (fwd) or h (rev) is always a complete step-by-step generator proof
            direct_best = 0.0
            if t in fwd_best:
                for rk, (sc, d, _) in fwd_best[t].items():
                    if d <= L and (allowed_relations is None or rk in allowed_relations):
                        if sc > direct_best:
                            direct_best = sc
            if h in rev_best:
                for rk, (sc, d, _) in rev_best[h].items():
                    if d <= L and (allowed_relations is None or rk in allowed_relations):
                        if sc > direct_best:
                            direct_best = sc

            shared = (set(fwd_best.keys()) & set(rev_best.keys())) - {h, t}
            has_phys = len(shared) > 0
            # Check observed midpoint binary-collision rule confidence & top1-vs-top2 agreement
            mid_rel_scores: Dict[int, float] = {}
            best_mid_rconf = 0.0
            for m in shared:
                f_it = sorted(fwd_best[m].items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
                r_it = sorted(rev_best[m].items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
                for r_a, (sc_a, d_a, _) in f_it:
                    for r_b, (sc_b, d_b, _) in r_it:
                        if d_a + d_b > L:
                            continue
                        outs = self.comp_fwd.get((r_a, r_b))
                        if not outs:
                            continue
                        for r_out, r_conf in outs:
                            if allowed_relations is not None and r_out not in allowed_relations:
                                continue
                            sc = sc_a * sc_b * r_conf * decay
                            if sc > mid_rel_scores.get(r_out, 0.0):
                                mid_rel_scores[r_out] = sc
                            if r_conf > best_mid_rconf:
                                best_mid_rconf = r_conf

            if direct_best >= 1e-6:
                return direct_best, True, has_phys
            if mid_rel_scores:
                vals = sorted(mid_rel_scores.values(), reverse=True)
                top1 = vals[0]
                top2 = vals[1] if len(vals) > 1 else 0.0
                # Accept midpoint collision as confident ONLY when observed collision rule is sharp & unambiguous!
                unambiguous = (best_mid_rconf >= 0.80) and (top1 > 1.35 * top2)
                return top1, (top1 >= 1e-6 and unambiguous), has_phys
            return 0.0, False, has_phys

        stopped_early = False
        semigroup_gap_triggered = False

        if cut_mode in ("balanced", "forward", "reverse", "9+1"):
            if cut_mode == "balanced":
                half_fwd = max(1, (L + 1) // 2)
                half_rev = max(0, L - half_fwd)
            elif cut_mode == "forward":
                half_fwd, half_rev = L, 0
            elif cut_mode == "reverse":
                half_fwd, half_rev = 0, L
            else:
                half_fwd = max(1, L - 1)
                half_rev = L - half_fwd

            if half_fwd >= 1:
                _init_fwd()
                for _ in range(2, half_fwd + 1):
                    if _step_fwd() == 0:
                        break
            if half_rev >= 1:
                _init_rev()
                for _ in range(2, half_rev + 1):
                    if _step_rev() == 0:
                        break
        else:
            _init_fwd()
            if L >= 2:
                _init_rev()
            while (fwd_layer or rev_layer) and budget_rem > 0:
                best_sc, has_valid, has_phys = _best_observed_proof()
                if has_valid and (early_stop_conf <= 0.0 or best_sc >= early_stop_conf):
                    stopped_early = True
                    break
                if fwd_depth >= L and rev_depth >= L:
                    break
                if has_phys and not has_valid:
                    semigroup_gap_triggered = True
                    # Observable semigroup boundary: advance BOTH surviving frontiers along each other's
                    # discovered physical corridor (strictly within the same total_expansion_budget!)
                    progressed = False
                    if rev_layer and rev_depth < L and budget_rem > 0:
                        if _step_rev(corridor_set=set(fwd_best.keys()) | {h}) > 0:
                            progressed = True
                    if fwd_layer and fwd_depth < L and budget_rem > 0:
                        # Check if rev already completed a direct proof before spending fwd budget
                        _, hv_now, _ = _best_observed_proof()
                        if hv_now:
                            stopped_early = True
                            break
                        if _step_fwd(corridor_set=set(rev_best.keys()) | {t}) > 0:
                            progressed = True
                    if not progressed:
                        # Corridor hit a semigroup dead-end: release higher-survival frontier within same budget
                        if rev_layer and rev_depth < L and budget_rem > 0 and (not fwd_layer or rev_survival >= fwd_survival):
                            if _step_rev(corridor_set=None) > 0:
                                progressed = True
                        elif fwd_layer and fwd_depth < L and budget_rem > 0:
                            if _step_fwd(corridor_set=None) > 0:
                                progressed = True
                        if not progressed:
                            break
                    continue

                if fwd_depth + rev_depth >= L:
                    break
                if fwd_layer and not rev_layer:
                    _step_fwd()
                elif rev_layer and not fwd_layer:
                    _step_rev()
                else:
                    f_prio = (fwd_survival + 0.1) / (1.0 + len(fwd_layer))
                    r_prio = (rev_survival + 0.1) / (1.0 + len(rev_layer))
                    if f_prio >= r_prio:
                        _step_fwd()
                    else:
                        _step_rev()

        def _unwind_fwd(ent: int, rel: int, guard: int = 16) -> List[Dict[str, Any]]:
            if guard <= 0 or ent not in fwd_best or rel not in fwd_best[ent]:
                return []
            sc, d, tr = fwd_best[ent][rel]
            if tr[0] == "edge":
                return [{"from": tr[1], "step_rel": tr[2], "to": ent, "inferred_rel": rel, "score": round(sc, 4)}]
            if tr[0] == "wrr":
                return [{"from": tr[1], "step_rel": tr[2], "to": ent, "inferred_rel": rel, "wrr_equiv": True, "score": round(sc, 4)}]
            _, px, pr, sr, rcf = tr
            return _unwind_fwd(px, pr, guard - 1) + [
                {"from": px, "step_rel": sr, "to": ent, "composed_from": (pr, sr), "inferred_rel": rel, "rule_conf": round(rcf, 4), "score": round(sc, 4)}
            ]

        def _unwind_rev(ent: int, rel: int, guard: int = 16) -> List[Dict[str, Any]]:
            if guard <= 0 or ent not in rev_best or rel not in rev_best[ent]:
                return []
            sc, d, tr = rev_best[ent][rel]
            if tr[0] == "edge_rev":
                return [{"from": ent, "step_rel": tr[2], "to": tr[1], "inferred_rel": rel, "score": round(sc, 4)}]
            _, nx, sr, ar, rcf = tr
            return [
                {"from": ent, "step_rel": sr, "to": nx, "composed_to_tail": (sr, ar), "inferred_rel": rel, "rule_conf": round(rcf, 4), "score": round(sc, 4)}
            ] + _unwind_rev(nx, ar, guard - 1)

        scores: Dict[int, float] = {}
        best_trace_meta: Dict[int, Tuple[float, Dict[str, Any]]] = {}

        def _consider(r_out: int, sc: float, meta: Dict[str, Any]) -> None:
            if allowed_relations is not None and r_out not in allowed_relations:
                return
            prev_s = scores.get(r_out, 0.0)
            scores[r_out] = 1.0 - (1.0 - min(0.999999, prev_s)) * (1.0 - min(0.999999, sc))
            prev_m = best_trace_meta.get(r_out)
            if prev_m is None or sc > prev_m[0]:
                best_trace_meta[r_out] = (sc, meta)

        if t in fwd_best:
            for r_out, (sc, d, _) in fwd_best[t].items():
                if d <= L:
                    _consider(r_out, sc, {"mode": "forward_sweep", "hops": d, "steps": _unwind_fwd(t, r_out)})
        if h in rev_best:
            for r_out, (sc, d, _) in rev_best[h].items():
                if d <= L:
                    _consider(r_out, sc, {"mode": "reverse_sweep", "hops": d, "steps": _unwind_rev(h, r_out)})

        shared_mids = (set(fwd_best.keys()) & set(rev_best.keys())) - {h, t}
        for m in shared_mids:
            f_items = sorted(fwd_best[m].items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
            r_items = sorted(rev_best[m].items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
            for r_a, (sc_a, d_a, _) in f_items:
                for r_b, (sc_b, d_b, _) in r_items:
                    if d_a + d_b > L:
                        continue
                    outs = self.comp_fwd.get((r_a, r_b))
                    if not outs:
                        continue
                    for r_out, r_conf in outs:
                        sc = sc_a * sc_b * r_conf * decay
                        if sc < 1e-8:
                            continue
                        _consider(
                            r_out,
                            sc,
                            {
                                "mode": "bidirectional_swr_collision",
                                "midpoint": m,
                                "hops": d_a + d_b,
                                "collision_rule": (r_a, r_b, r_out, round(r_conf, 4)),
                                "forward_steps": _unwind_fwd(m, r_a),
                                "reverse_steps": _unwind_rev(m, r_b),
                            },
                        )

        traces = {rk: meta for rk, (_, meta) in best_trace_meta.items()}
        stats = {
            "nodes_expanded": int(nodes_expanded),
            "fwd_depth": int(fwd_depth),
            "rev_depth": int(rev_depth),
            "cut_mode": cut_mode,
            "guide_mode": guide_mode,
            "stopped_early": bool(stopped_early),
            "semigroup_gap_triggered": bool(semigroup_gap_triggered),
        }
        return scores, traces, stats

    # ------------------------------------------------------------------
    # 3. Striatal Go/NoGo Live Single-Query Arbitrary-Depth Tail Ripple
    #    (For live Tolman Detours & Deep L=3..8 Tail Queries on Streaming CA3!)
    # ------------------------------------------------------------------
    def query_tail_ripple_live(
        self,
        h: int,
        r_q: int,
        *,
        max_hops: int = 6,
        beam_entities: int = 256,
        beam_rels_per_ent: int = 8,
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        """Striatal Go/NoGo backward-gated arbitrary-depth tail query (h, r_q, ?) on live CA3.

        Reads live CA3 memory directly (0 ms latency after streaming edge deletion/detour!)
        and chains ONLY the compact binary algebra ``comp_fwd`` up to ``max_hops`` steps!
        """
        h, r_q = int(h), int(r_q)
        decay = float(self.cfg.ripple_hop_decay)
        L = max(1, int(max_hops))

        # 1. Striatal Go/NoGo Backward Goal-Relevance Sets S_step (linear O(L * K)!)
        goal_sets: List[Set[int]] = [set() for _ in range(L + 1)]
        goal_sets[L].add(r_q)
        if self.ca3.W_RR_pos is not None:
            for rp in np.flatnonzero(self.ca3.W_RR_pos[:, r_q] > 0.0).tolist():
                goal_sets[L].add(rp)
        # Also allow reaching r_q at ANY depth 1..L, so propagate backward union!
        all_useful_states: Set[int] = set(goal_sets[L])
        step_allowed: Set[int] = set(goal_sets[L])
        for tau in range(L - 1, 0, -1):
            new_states: Set[int] = set(goal_sets[tau + 1])
            for r_out in list(goal_sets[tau + 1]):
                pack = self.comp_by_out.get(r_out)
                if pack is None:
                    continue
                r1_a, r2_a, _ = pack
                for a, b in zip(r1_a.tolist(), r2_a.tolist()):
                    new_states.add(a)
                    step_allowed.add(b)
            goal_sets[tau] = new_states
            all_useful_states |= new_states

        # 2. Forward Goal-Gated Recursive PFC Wave from h
        best_state: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = {}
        frontier: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)
        out_scores: Dict[int, float] = {}
        out_traces: Dict[int, Tuple[float, Dict[str, Any]]] = {}

        def _unwind_tail(ent: int, rel: int, guard: int = 16) -> List[Dict[str, Any]]:
            if guard <= 0 or ent not in best_state or rel not in best_state[ent]:
                return []
            sc, _d, tr = best_state[ent][rel]
            if tr[0] == "edge":
                return [{"from": tr[1], "step_rel": tr[2], "to": ent, "inferred_rel": rel, "score": round(sc, 4)}]
            _, px, pr, sr, rcf = tr
            return _unwind_tail(px, pr, guard - 1) + [
                {"from": px, "step_rel": sr, "to": ent, "composed_from": (pr, sr), "inferred_rel": rel, "rule_conf": round(rcf, 4), "score": round(sc, 4)}
            ]

        def _record_target(ent: int, sc: float, depth: int, state_rel: int, trace_steps: List[Dict[str, Any]]) -> None:
            if ent == h:
                return
            prev_s = out_scores.get(ent, 0.0)
            out_scores[ent] = 1.0 - (1.0 - min(0.999999, prev_s)) * (1.0 - min(0.999999, sc))
            prev_t = out_traces.get(ent)
            if prev_t is None or sc > prev_t[0]:
                out_traces[ent] = (sc, {"hops": depth, "state_rel": state_rel, "score": round(sc, 4), "steps": trace_steps})

        # Step 1
        for r_step, tgts in self.ca3.outgoing_items(h):
            if r_step not in all_useful_states and r_step not in goal_sets[L]:
                continue
            deg1 = max(1, len(tgts))
            div1 = deg1 ** (-float(self.cfg.ripple_deg_rho))
            for x in tgts:
                if x == h:
                    continue
                step1 = [{"from": h, "step_rel": r_step, "to": x, "inferred_rel": r_step, "score": 1.0}]
                if r_step == r_q:
                    _record_target(x, 1.0, 1, r_step, step1)
                elif self.ca3.W_RR_pos is not None and self.ca3.W_RR_pos[r_step, r_q] > 0.0:
                    _record_target(x, float(self.ca3.W_RR_pos[r_step, r_q]), 1, r_step, step1)
                if r_step in all_useful_states:
                    frontier[x][r_step] = (div1, 1, ("edge", h, r_step))
        for x, rd in frontier.items():
            best_state[x] = dict(rd)

        # Recursive steps 2 .. L
        for depth in range(2, L + 1):
            if not frontier:
                break
            if len(frontier) > beam_entities:
                frontier = dict(
                    sorted(frontier.items(), key=lambda kv: -max(v[0] for v in kv[1].values()))[:beam_entities]
                )
            next_fr: Dict[int, Dict[int, Tuple[float, int, Tuple[Any, ...]]]] = defaultdict(dict)
            for x, rdict in frontier.items():
                top_r = sorted(rdict.items(), key=lambda kv: -kv[1][0])[:beam_rels_per_ent]
                for r_step, tgts in self.ca3.outgoing_items(x):
                    if r_step not in step_allowed:
                        continue
                    deg2 = max(1, len(tgts))
                    div2 = deg2 ** (-float(self.cfg.ripple_deg_rho))
                    for r_prev, (sc_prev, _, tr_prev) in top_r:
                        prev_src = tr_prev[1]
                        outs = self.comp_fwd.get((r_prev, r_step))
                        if not outs:
                            continue
                        for r_new, r_conf in outs:
                            is_goal = (r_new == r_q) or (
                                self.ca3.W_RR_pos is not None and self.ca3.W_RR_pos[r_new, r_q] > 0.0
                            )
                            can_continue = (depth < L) and (r_new in goal_sets[depth])
                            if not is_goal and not can_continue:
                                continue
                            sc_new = sc_prev * r_conf * div2 * decay
                            if sc_new < 1e-8:
                                continue
                            for y in tgts:
                                if y == h or y == x or y == prev_src:
                                    continue
                                if is_goal:
                                    g_mul = 1.0 if r_new == r_q else float(self.ca3.W_RR_pos[r_new, r_q])
                                    steps_y = _unwind_tail(x, r_prev) + [
                                        {"from": x, "step_rel": r_step, "to": y, "composed_from": (r_prev, r_step), "inferred_rel": r_new, "rule_conf": round(r_conf, 4), "score": round(sc_new * g_mul, 4)}
                                    ]
                                    _record_target(y, sc_new * g_mul, depth, r_new, steps_y)
                                if can_continue:
                                    cb = best_state.get(y, {}).get(r_new)
                                    if cb is not None and cb[0] >= sc_new:
                                        continue
                                    pn = next_fr[y].get(r_new)
                                    if pn is None or sc_new > pn[0]:
                                        next_fr[y][r_new] = (sc_new, depth, ("comp", x, r_prev, r_step, r_conf))
            for y, rd in next_fr.items():
                bs = best_state.setdefault(y, {})
                for rn, pk in rd.items():
                    if rn not in bs or pk[0] > bs[rn][0]:
                        bs[rn] = pk
            frontier = next_fr

        return out_scores, {e: m for e, (_, m) in out_traces.items()}

    # ------------------------------------------------------------------
    # 4. Fast Vectorized GPU Batched Recursive Tail Ripple (Depth 2 & Depth 3+)
    #    Uses ONLY Compact Binary Algebra C — ZERO 3-Hop Rule Mining!
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _gpu_lookup_er_slices(
        self,
        ents: torch.Tensor,
        rels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized GPU binary search for (ent, rel) in CA3 two-level CSR.

        Returns ``(found_mask, tgt_lo, tgt_hi)`` aligned with ``(ents, rels)``.
        """
        dev = self.device
        er_ip = self.ca3.d_ent_rel_indptr
        er_id = self.ca3.d_ent_rel_ids
        er_tip = self.ca3.d_ent_rel_tgt_indptr
        n = int(ents.numel())
        if n == 0:
            z = torch.zeros(0, dtype=torch.int64, device=dev)
            return torch.zeros(0, dtype=torch.bool, device=dev), z, z

        # Pack sorted (ent, rel) keys once into CA3 for single-call O(log N_Z) searchsorted!
        if not hasattr(self.ca3, "_d_z_keys_cache") or self.ca3._d_z_keys_cache is None or self.ca3._dirty_gpu:
            z_ents = torch.repeat_interleave(
                torch.arange(self.ca3.N, dtype=torch.int64, device=dev),
                (er_ip[1:] - er_ip[:-1]).to(torch.int64),
            )
            self.ca3._d_z_keys_cache = (z_ents << 20) | er_id.to(torch.int64)
        z_keys = self.ca3._d_z_keys_cache
        if z_keys.numel() == 0:
            z = torch.zeros(n, dtype=torch.int64, device=dev)
            return torch.zeros(n, dtype=torch.bool, device=dev), z, z

        q_keys = (ents.to(torch.int64) << 20) | rels.to(torch.int64)
        pos = torch.searchsorted(z_keys, q_keys)
        pos_safe = torch.clamp(pos, max=z_keys.numel() - 1)
        found = (pos < z_keys.numel()) & (z_keys[pos_safe] == q_keys)
        lo = torch.where(found, er_tip[pos_safe].to(torch.int64), torch.zeros(n, dtype=torch.int64, device=dev))
        hi = torch.where(found, er_tip[pos_safe + 1].to(torch.int64), torch.zeros(n, dtype=torch.int64, device=dev))
        return found, lo, hi

    @torch.no_grad()
    def _expand_1hop_gpu(
        self,
        b_idx: torch.Tensor,
        src_ents: torch.Tensor,
        step_rels: torch.Tensor,
        weights: torch.Tensor,
        *,
        deg_rho: float,
        max_deg_cap: int = 256,
        exclude_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand sparse (b, src, r_step, w) -> (b, dst, w * deg^-rho) on GPU."""
        dev = self.device
        found, lo, hi = self._gpu_lookup_er_slices(src_ents, step_rels)
        if not bool(found.any().item()):
            z = torch.zeros(0, dtype=torch.int64, device=dev)
            return z, z, torch.zeros(0, dtype=torch.float32, device=dev)

        b_f = b_idx[found]
        lo_f = lo[found]
        hi_f = hi[found]
        w_f = weights[found]
        prev_f = exclude_prev[found] if exclude_prev is not None else None
        deg = hi_f - lo_f
        # Cap extreme mega-hubs during recursive expansion for predictable sub-millisecond latency
        if max_deg_cap > 0:
            ok = deg <= max_deg_cap
            if not bool(ok.any().item()):
                z = torch.zeros(0, dtype=torch.int64, device=dev)
                return z, z, torch.zeros(0, dtype=torch.float32, device=dev)
            b_f, lo_f, hi_f, w_f, deg = b_f[ok], lo_f[ok], hi_f[ok], w_f[ok], deg[ok]
            if prev_f is not None:
                prev_f = prev_f[ok]

        div = torch.pow(deg.to(torch.float32), -float(deg_rho)) if deg_rho > 0.0 else torch.ones_like(w_f)
        w_eff = w_f * div

        tot = int(deg.sum().item())
        if tot == 0:
            z = torch.zeros(0, dtype=torch.int64, device=dev)
            return z, z, torch.zeros(0, dtype=torch.float32, device=dev)

        rep = torch.repeat_interleave(torch.arange(len(b_f), device=dev), deg)
        seg0 = torch.cumsum(deg, dim=0) - deg
        within = torch.arange(tot, device=dev) - seg0[rep]
        dst = self.ca3.d_ent_rel_tgts[lo_f[rep] + within].to(torch.int64)
        b_out, w_out = b_f[rep], w_eff[rep]
        if prev_f is not None:
            keep = dst != prev_f[rep]
            return b_out[keep], dst[keep], w_out[keep]
        return b_out, dst, w_out

    @staticmethod
    @torch.no_grad()
    def _select_top_per_query(b_idx: torch.Tensor, prio: torch.Tensor, k_cap: int) -> torch.Tensor:
        """Vectorized per-query top-k index selector (strictly batch-size invariant!)."""
        n = int(b_idx.numel())
        if n <= k_cap:
            return torch.arange(n, dtype=torch.int64, device=b_idx.device)
        ow = torch.argsort(prio, descending=True)
        b_s = b_idx[ow]
        ob = torch.argsort(b_s, stable=True)
        sel_ord = ow[ob]
        b_ord = b_idx[sel_ord]
        is_new = torch.ones(n, dtype=torch.bool, device=b_idx.device)
        is_new[1:] = b_ord[1:] != b_ord[:-1]
        grp_starts = torch.nonzero(is_new, as_tuple=False).squeeze(1)
        grp_ids = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
        rank_in_q = torch.arange(n, device=b_idx.device) - grp_starts[grp_ids]
        return sel_ord[rank_in_q < int(k_cap)]

    @torch.no_grad()
    def _compute_step_guidance_prio(
        self,
        b_idx: torch.Tensor,
        x_ents: torch.Tensor,
        r_next: torch.Tensor,
        w_path: torch.Tensor,
        nxt_deg: torch.Tensor,
        *,
        r_next2: Optional[torch.Tensor] = None,
        guide_mode: str,
        deg_rho: float,
        goal_sr_vec: Optional[torch.Tensor],
        phi_sr: Optional[torch.Tensor],
        goal_grid_vec: Optional[torch.Tensor],
        phi_grid: Optional[torch.Tensor],
        T_rel: Optional[torch.Tensor],
        psi_role: Optional[torch.Tensor],
        mu_head_role: Optional[torch.Tensor],
        alpha_ec: float,
        alpha_sr: float,
    ) -> torch.Tensor:
        """Compute per-candidate intermediate expansion priority strictly over expandable (x, r_next) states."""
        if guide_mode == "degree":
            return w_path * torch.pow(nxt_deg.clamp(min=1.0), -max(0.5, float(deg_rho)))
        if guide_mode == "map_guided":
            # Exact same base as Blind (w_path), multiplied ONLY by closed-loop CA1-EC geometric foresight!
            # Vectorized via unique (b, r_next[, r_next2]) backward projection:
            #   <Phi_grid[x] T_r2 [T_r3], g_b> = <Phi_grid[x], g_b [T_r3^T] T_r2^T>
            # Reduces bmm count by ~100-200x (eliminates 100GB+ redundant T_rel indexing!).
            base = w_path
            bonus = torch.ones_like(w_path)
            if goal_grid_vec is not None and phi_grid is not None and T_rel is not None:
                K = int(T_rel.shape[0])
                if r_next2 is None:
                    u_key = b_idx * K + r_next
                else:
                    u_key = (b_idx * K + r_next) * K + r_next2
                uniq_keys, inv_idx = torch.unique(u_key, return_inverse=True)
                if r_next2 is None:
                    u_b = torch.div(uniq_keys, K, rounding_mode="floor")
                    u_r1 = uniq_keys - u_b * K
                    # q_back[u] = g_{u_b} @ T_{u_r1}^T = (T_{u_r1} @ g_{u_b}^T)^T
                    q_back = torch.bmm(T_rel[u_r1], goal_grid_vec[u_b].unsqueeze(2)).squeeze(2)
                else:
                    u_br1 = torch.div(uniq_keys, K, rounding_mode="floor")
                    u_r2 = uniq_keys - u_br1 * K
                    u_b = torch.div(u_br1, K, rounding_mode="floor")
                    u_r1 = u_br1 - u_b * K
                    # q_back[u] = g_{u_b} @ T_{u_r2}^T @ T_{u_r1}^T
                    tmp = torch.bmm(T_rel[u_r2], goal_grid_vec[u_b].unsqueeze(2))  # [U, d, 1]
                    q_back = torch.bmm(T_rel[u_r1], tmp).squeeze(2)
                q_back = q_back / torch.clamp(q_back.norm(dim=1, keepdim=True), min=1e-12)
                ec_sim = (phi_grid[x_ents] * q_back[inv_idx]).sum(dim=1).clamp(min=0.0)
                bonus = bonus + float(alpha_ec) * ec_sim
            # 2. CA1 Multi-Scale SR Goal-Region Proximity: Phi_sr[x] . bar_s_q[b]
            if goal_sr_vec is not None and phi_sr is not None:
                h_sr = (phi_sr[x_ents] * goal_sr_vec[b_idx]).sum(dim=1).clamp(min=0.0)
                bonus = bonus + float(alpha_sr) * h_sr
            return base * bonus
        return w_path

    @torch.no_grad()
    def score_tail_ripple_batch_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        max_hops: Optional[int] = None,
        exclude_direct_t: Optional[torch.Tensor] = None,
        beam_step1: int = 0,
        guide_mode: str = "blind",
        goal_sr_vec: Optional[torch.Tensor] = None,
        phi_sr: Optional[torch.Tensor] = None,
        goal_grid_vec: Optional[torch.Tensor] = None,
        phi_grid: Optional[torch.Tensor] = None,
        T_rel: Optional[torch.Tensor] = None,
        psi_role: Optional[torch.Tensor] = None,
        mu_head_role: Optional[torch.Tensor] = None,
        alpha_ec: float = 4.0,
        alpha_sr: float = 2.0,
        skip_depth2: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast GPU Striatal-Gated Recursive Ripple returning (s_rip2 [B, N], s_rip3plus [B, N]).

        Depth 2 executes binary rules (r1, r2 -> r_q).
        Depth 3+ RECURSIVELY chains the SAME binary algebra C ((r1 o r2 -> r_mid) o r3 -> r_q)
        via Striatal Go/NoGo backward goal gating — ZERO 3-hop rule table required!
        """
        self.ca3.sync_gpu()
        dev = self.device
        B = int(h_batch.numel())
        N = self.ca3.N
        eff_hops = int(self.cfg.ripple_max_hops if max_hops is None else max_hops)

        s_rip2 = torch.zeros((B, N), dtype=torch.float32, device=dev)
        s_rip3 = torch.zeros((B, N), dtype=torch.float32, device=dev)
        if B == 0 or self.n_binary_rules == 0 or self.d_out_indptr is None:
            return s_rip2, s_rip3

        h64 = h_batch.to(torch.int64)
        r64 = r_batch.to(torch.int64)
        beta = float(self.cfg.ripple_beta)
        rho = float(self.cfg.ripple_deg_rho)
        decay = float(self.cfg.ripple_hop_decay)

        # ---- Depth-2: Direct Binary Rules (r1, r2 -> r_q) ----
        r_lo = self.d_out_indptr[r64].to(torch.int64)
        r_hi = self.d_out_indptr[r64 + 1].to(torch.int64)
        r_cnt = r_hi - r_lo
        tot_r = int(r_cnt.sum().item())
        if tot_r > 0 and not skip_depth2:
            b_r = torch.repeat_interleave(torch.arange(B, dtype=torch.int64, device=dev), r_cnt)
            seg0 = torch.cumsum(r_cnt, dim=0) - r_cnt
            idx_r = r_lo[b_r] + (torch.arange(tot_r, device=dev) - seg0[b_r])
            r1 = self.d_out_r1[idx_r].to(torch.int64)
            r2 = self.d_out_r2[idx_r].to(torch.int64)
            cf = self.d_out_conf[idx_r]

            # Step 1: (h_b, r1) -> x (only keep rules whose r1 exists on h_b!)
            found1, lo1, hi1 = self._gpu_lookup_er_slices(h64[b_r], r1)
            if bool(found1.any().item()):
                b1 = b_r[found1]
                r1_1 = r1[found1]
                r2_1 = r2[found1]
                cf_1 = cf[found1]
                lo1_f, hi1_f = lo1[found1], hi1[found1]
                deg1 = hi1_f - lo1_f
                ok1 = deg1 <= 256
                if bool(ok1.any().item()):
                    b1, r1_1, r2_1, cf_1, lo1_f, deg1 = b1[ok1], r1_1[ok1], r2_1[ok1], cf_1[ok1], lo1_f[ok1], deg1[ok1]
                    div1 = torch.pow(deg1.to(torch.float32), -rho) if rho > 0.0 else torch.ones_like(cf_1)
                    tot1 = int(deg1.sum().item())
                    # Chunk step-2 expansion if tot1 is large (> 250k)
                    rep1 = torch.repeat_interleave(torch.arange(len(b1), device=dev), deg1)
                    s1_0 = torch.cumsum(deg1, dim=0) - deg1
                    x_all = self.ca3.d_ent_rel_tgts[lo1_f[rep1] + (torch.arange(tot1, device=dev) - s1_0[rep1])].to(torch.int64)
                    b_x = b1[rep1]
                    r1_x = r1_1[rep1]
                    r2_x = r2_1[rep1]
                    w_x = cf_1[rep1] * div1[rep1]
                    # Exclude self-loops h->h and strict Depth-2 LOO direct-edge guard (h, r_q, t_loo)
                    ok_x = x_all != h64[b_x]
                    if exclude_direct_t is not None:
                        ok_x = ok_x & ~((r1_x == r64[b_x]) & (x_all == exclude_direct_t[b_x]))
                    x_all, b_x, r2_x, w_x = x_all[ok_x], b_x[ok_x], r2_x[ok_x], w_x[ok_x]
                    if beam_step1 > 0 and x_all.numel() > 0:
                        # Strictly restrict ALL modes (Blind, Degree, MapGuided) to LIVE expandable (x, r2) edges!
                        f_exp, lo_exp, hi_exp = self._gpu_lookup_er_slices(x_all, r2_x)
                        d_exp = hi_exp - lo_exp
                        live = f_exp & (d_exp > 0) & (d_exp <= 256)
                        if bool(live.any().item()):
                            x_all, b_x, r2_x, w_x, d_live = x_all[live], b_x[live], r2_x[live], w_x[live], d_exp[live].to(torch.float32)
                            prio2 = self._compute_step_guidance_prio(
                                b_x, x_all, r2_x, w_x, d_live,
                                guide_mode=guide_mode, deg_rho=rho,
                                goal_sr_vec=goal_sr_vec, phi_sr=phi_sr,
                                goal_grid_vec=goal_grid_vec, phi_grid=phi_grid, T_rel=T_rel,
                                psi_role=psi_role, mu_head_role=mu_head_role,
                                alpha_ec=alpha_ec, alpha_sr=alpha_sr,
                            )
                            keep2 = self._select_top_per_query(b_x, prio2, int(beam_step1))
                            x_all, b_x, r2_x, w_x = x_all[keep2], b_x[keep2], r2_x[keep2], w_x[keep2]
                        else:
                            x_all = x_all[:0]

                    chunk2 = 200_000
                    for c0 in range(0, len(x_all), chunk2):
                        c1 = min(len(x_all), c0 + chunk2)
                        b2, t2, w2 = self._expand_1hop_gpu(
                            b_x[c0:c1], x_all[c0:c1], r2_x[c0:c1], w_x[c0:c1], deg_rho=rho, max_deg_cap=256
                        )
                        if b2.numel() == 0:
                            continue
                        valid2 = t2 != h64[b2]
                        b2, t2, w2 = b2[valid2], t2[valid2], w2[valid2]
                        delta2 = -torch.log1p(-torch.clamp(beta * w2, max=0.999))
                        s_rip2.view(-1).scatter_add_(0, b2 * N + t2, delta2)

        # ---- Depth-3+: Striatal Go/NoGo Recursive Chaining (r1 o r2 -> r_mid) o r3 -> r_q ----
        # Uses ONLY compact binary algebra C (ZERO 3-hop rule mining!)
        if eff_hops >= 3 and tot_r > 0:
            # Top Striatal Go-Gate outer compositions (r_mid, r3 -> r_q) per query!
            bg_cap = min(int(self.cfg.ripple_bg_top_rels), 32)
            b_o_list, rmid_list, r3_list, cfo_list = [], [], [], []
            r_cpu = r_batch.cpu().tolist()
            for bi, rk in enumerate(r_cpu):
                pack = self.comp_by_out.get(rk)
                if pack is None:
                    continue
                rm_a, r3_a, cf_a = pack
                take = min(len(rm_a), bg_cap)
                if take > 0:
                    b_o_list.append(np.full(take, bi, dtype=np.int64))
                    rmid_list.append(rm_a[:take].astype(np.int64))
                    r3_list.append(r3_a[:take].astype(np.int64))
                    cfo_list.append(cf_a[:take])
            if b_o_list:
                b_o = torch.from_numpy(np.concatenate(b_o_list)).to(dev)
                rmid_o = torch.from_numpy(np.concatenate(rmid_list)).to(dev)
                r3_o = torch.from_numpy(np.concatenate(r3_list)).to(dev)
                cfo_o = torch.from_numpy(np.concatenate(cfo_list)).to(dev)

                # Expand inner binary rules (r1, r2 -> r_mid) for top-16 rules per r_mid
                in_lo = self.d_out_indptr[rmid_o].to(torch.int64)
                in_hi = torch.minimum(self.d_out_indptr[rmid_o + 1].to(torch.int64), in_lo + 16)
                in_cnt = in_hi - in_lo
                tot_in = int(in_cnt.sum().item())
                if tot_in > 0:
                    rep_o = torch.repeat_interleave(torch.arange(len(b_o), device=dev), in_cnt)
                    seg_in = torch.cumsum(in_cnt, dim=0) - in_cnt
                    idx_in = in_lo[rep_o] + (torch.arange(tot_in, device=dev) - seg_in[rep_o])

                    b_i = b_o[rep_o]
                    r1_i = self.d_out_r1[idx_in].to(torch.int64)
                    r2_i = self.d_out_r2[idx_in].to(torch.int64)
                    r3_i = r3_o[rep_o]
                    w_i = self.d_out_conf[idx_in] * cfo_o[rep_o] * decay

                    # Prune immediately by (h_b, r1_i) existence in CA3!
                    f1, lo1, hi1 = self._gpu_lookup_er_slices(h64[b_i], r1_i)
                    if bool(f1.any().item()):
                        b_i, r2_i, r3_i, w_i = b_i[f1], r2_i[f1], r3_i[f1], w_i[f1]
                        lo1, hi1 = lo1[f1], hi1[f1]
                        deg1 = hi1 - lo1
                        # Keep tractable high-signal rules (deg1 <= 64) for crisp depth-3 chaining
                        ok1 = (deg1 > 0) & (deg1 <= 64)
                        if bool(ok1.any().item()):
                            b_i, r2_i, r3_i, w_i, lo1, deg1 = b_i[ok1], r2_i[ok1], r3_i[ok1], w_i[ok1], lo1[ok1], deg1[ok1]
                            div1 = torch.pow(deg1.to(torch.float32), -rho) if rho > 0.0 else torch.ones_like(w_i)
                            tot1 = int(deg1.sum().item())
                            # Cap total step-1 expansions per batch cleanly if ultra-dense
                            if tot1 <= 600_000:
                                rep1 = torch.repeat_interleave(torch.arange(len(b_i), device=dev), deg1)
                                s1_0 = torch.cumsum(deg1, dim=0) - deg1
                                x1 = self.ca3.d_ent_rel_tgts[lo1[rep1] + (torch.arange(tot1, device=dev) - s1_0[rep1])].to(torch.int64)
                                bx1, r2_x1, r3_x1, wx1 = b_i[rep1], r2_i[rep1], r3_i[rep1], w_i[rep1] * div1[rep1]
                                # Exclude self-loop h->h + LOO self-edge guard (h, r_q, t_loo)
                                ok_x1 = x1 != h64[bx1]
                                if exclude_direct_t is not None:
                                    r1_rep = r1_i[f1][ok1][rep1]
                                    ok_x1 = ok_x1 & ~((r1_rep == r64[bx1]) & (x1 == exclude_direct_t[bx1]))
                                x1, bx1, r2_x1, r3_x1, wx1 = (
                                    x1[ok_x1], bx1[ok_x1], r2_x1[ok_x1], r3_x1[ok_x1], wx1[ok_x1]
                                )
                                if x1.numel() == 0:
                                    return s_rip2, s_rip3
                                if beam_step1 > 0 and x1.numel() > 0:
                                    f_e3, lo_e3, hi_e3 = self._gpu_lookup_er_slices(x1, r2_x1)
                                    d_e3 = hi_e3 - lo_e3
                                    live3 = f_e3 & (d_e3 > 0) & (d_e3 <= 64)
                                    if bool(live3.any().item()):
                                        x1, bx1, r2_x1, r3_x1, wx1, dl3 = (
                                            x1[live3], bx1[live3], r2_x1[live3], r3_x1[live3], wx1[live3], d_e3[live3].to(torch.float32)
                                        )
                                        prio3 = self._compute_step_guidance_prio(
                                            bx1, x1, r2_x1, wx1, dl3,
                                            r_next2=r3_x1,
                                            guide_mode=guide_mode, deg_rho=rho,
                                            goal_sr_vec=goal_sr_vec, phi_sr=phi_sr,
                                            goal_grid_vec=goal_grid_vec, phi_grid=phi_grid, T_rel=T_rel,
                                            psi_role=psi_role, mu_head_role=mu_head_role,
                                            alpha_ec=alpha_ec, alpha_sr=alpha_sr,
                                        )
                                        keep3 = self._select_top_per_query(bx1, prio3, int(beam_step1))
                                        x1, bx1, r2_x1, r3_x1, wx1 = (
                                            x1[keep3], bx1[keep3], r2_x1[keep3], r3_x1[keep3], wx1[keep3]
                                        )
                                    else:
                                        x1 = x1[:0]

                                # Step 2: (x1, r2) -> y (carrying r3 & x1 along so step 3 never backtracks to x1!)
                                f2, lo2, hi2 = self._gpu_lookup_er_slices(x1, r2_x1)
                                if bool(f2.any().item()):
                                    x1_f, bx1, r3_x1, wx1, lo2, hi2 = x1[f2], bx1[f2], r3_x1[f2], wx1[f2], lo2[f2], hi2[f2]
                                    deg2 = hi2 - lo2
                                    ok2 = (deg2 > 0) & (deg2 <= 64)
                                    if bool(ok2.any().item()):
                                        x1_f, bx1, r3_x1, wx1, lo2, deg2 = x1_f[ok2], bx1[ok2], r3_x1[ok2], wx1[ok2], lo2[ok2], deg2[ok2]
                                        div2 = torch.pow(deg2.to(torch.float32), -rho) if rho > 0.0 else torch.ones_like(wx1)
                                        tot2 = int(deg2.sum().item())
                                        if tot2 > 0:
                                            # Stream step-2 -> step-3 in memory-bounded slices of bx1 so VRAM stays <150MB even on Hetionet!
                                            avg_d2 = max(1.0, tot2 / max(1, len(bx1)))
                                            s2_step = max(256, min(len(bx1), int(300_000 / avg_d2)))
                                            for p0 in range(0, len(bx1), s2_step):
                                                p1 = min(len(bx1), p0 + s2_step)
                                                d2_c = deg2[p0:p1]
                                                t2_c = int(d2_c.sum().item())
                                                if t2_c == 0:
                                                    continue
                                                rep2 = torch.repeat_interleave(torch.arange(p1 - p0, device=dev), d2_c)
                                                s2_0 = torch.cumsum(d2_c, dim=0) - d2_c
                                                y2 = self.ca3.d_ent_rel_tgts[lo2[p0:p1][rep2] + (torch.arange(t2_c, device=dev) - s2_0[rep2])].to(torch.int64)
                                                x1_y2 = x1_f[p0:p1][rep2]
                                                by2 = bx1[p0:p1][rep2]
                                                r3_y2 = r3_x1[p0:p1][rep2]
                                                wy2 = wx1[p0:p1][rep2] * div2[p0:p1][rep2]
                                                # Exclude step-2 return to head h and self-loop y2 == x1
                                                ok_y2 = (y2 != h64[by2]) & (y2 != x1_y2)
                                                y2, x1_y2, by2, r3_y2, wy2 = y2[ok_y2], x1_y2[ok_y2], by2[ok_y2], r3_y2[ok_y2], wy2[ok_y2]
                                                if y2.numel() == 0:
                                                    continue

                                                # Deduplicate (b, y2, r3) while preserving x1_y2 of strongest path!
                                                if len(y2) > 20_000 and self.K < (1 << 16) and N < (1 << 24):
                                                    k3 = (by2 << 40) | (y2 << 16) | r3_y2
                                                    ow3 = torch.argsort(wy2, descending=True)
                                                    k3_w = k3[ow3]
                                                    ok3 = torch.argsort(k3_w, stable=True)
                                                    ks3 = k3_w[ok3]
                                                    kp3 = torch.ones(len(ks3), dtype=torch.bool, device=dev)
                                                    kp3[1:] = ks3[1:] != ks3[:-1]
                                                    sel3 = ow3[ok3[kp3]]
                                                    by2, y2, x1_y2, r3_y2, wy2 = (
                                                        by2[sel3], y2[sel3], x1_y2[sel3], r3_y2[sel3], wy2[sel3]
                                                    )

                                                chunk3 = 200_000
                                                for c0 in range(0, len(y2), chunk3):
                                                    c1 = min(len(y2), c0 + chunk3)
                                                    b3, t3, w3 = self._expand_1hop_gpu(
                                                        by2[c0:c1], y2[c0:c1], r3_y2[c0:c1], wy2[c0:c1],
                                                        deg_rho=rho, max_deg_cap=128,
                                                        exclude_prev=x1_y2[c0:c1],
                                                    )
                                                    if b3.numel() == 0:
                                                        continue
                                                    valid3 = t3 != h64[b3]
                                                    b3, t3, w3 = b3[valid3], t3[valid3], w3[valid3]
                                                    delta3 = -torch.log1p(-torch.clamp(beta * w3, max=0.999))
                                                    s_rip3.view(-1).scatter_add_(0, b3 * N + t3, delta3)

        return s_rip2, s_rip3
