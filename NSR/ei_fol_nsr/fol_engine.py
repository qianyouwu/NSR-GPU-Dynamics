"""Zero-Shot First-Order Logical Query Engine (NSR-FOL) over EI-NSR Neural Dynamics.

Executes arbitrary First-Order Logic (FOL) query computation graphs — covering all
14 official BetaE query types (``1p, 2p, 3p, 2i, 3i, ip, pi, 2u, up, 2in, 3in,
inp, pin, pni``) as well as deeper/wider unseen compositions — **zero-shot** using
only an EI-NSR model trained on atomic 1-hop triples (zero query-template training!).

Biophysical Operator Mapping:
  * **Existential Projection (p)**: Two-channel neural wave propagation combining
    exact observed hippocampal-entorhinal connectivity (``W_ZZ``, weight 1.0) with
    deductive EI-NSR reasoning (``W_RR+``, ``L_C^AND``, 2/3-hop ``L_C``, ``L_I``),
    guided by top-down domain-profile PFC working-memory attention.
  * **Conjunction (i / AND)**: Pyramidal dendritic apical-basal coincidence with
    biophysical tonic conductance floor ``eps``: ``prod_b (eps + (1 - eps) * X_b)``.
  * **Disjunction (u / OR)**: Excitatory spatial summation (``max`` or ``Noisy-OR``).
  * **Negation (n / NOT)**: GABAergic feedforward shunting inhibition:
    ``X_pos * (1 - gamma_inh * X_neg)``.
  * **Auditable Neural Proof DAGs**: ``explain_fol_query`` reconstructs the exact
    intermediate witnesses, observed vs. rule-bridged edges, and inhibitory
    suppressions that produced any predicted answer.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .betae_loader import ALL_14_TYPES, EPFO_TYPES, NEG_TYPES
from .config import EIFOLConfig
from .ei_nsr import EINSRModel


# ======================================================================
# 1. Recursive First-Order Logic Query AST & Parser (BetaE Tuple Syntax)
# ======================================================================
@dataclass(frozen=True)
class FOLNode:
    kind: str  # "anchor" | "project" | "negate" | "intersect" | "union"
    entity: int = -1
    rel: int = -1
    child: Optional["FOLNode"] = None
    children: Tuple["FOLNode", ...] = ()


def parse_betae_query(q: Any) -> FOLNode:
    """Parse any BetaE query tuple (in NSR relation IDs) into a canonical FOLNode AST.

    Handles all 14 official BetaE structures plus arbitrary unseen compositions
    (e.g., 4p, 4i, nested negations/unions).
    """
    if isinstance(q, (int, np.integer)):
        return FOLNode(kind="anchor", entity=int(q))

    assert isinstance(q, tuple) and len(q) >= 2, f"Invalid FOL query tuple: {q!r}"

    # Union form: (sub1, sub2, ..., (-1,))
    if isinstance(q[-1], tuple) and len(q[-1]) == 1 and q[-1][0] == -1:
        subs = tuple(parse_betae_query(c) for c in q[:-1])
        return FOLNode(kind="union", children=subs)

    # Projection / relation-chain form: (sub_or_entity, (r1, r2, ..., [optional -2]))
    # Every element of q[1] must be an integer (relation ID or -2); unlike a 2i branch (e2, (r2,))!
    if (
        len(q) == 2
        and isinstance(q[1], tuple)
        and len(q[1]) > 0
        and all(isinstance(x, (int, np.integer)) for x in q[1])
    ):
        base = parse_betae_query(q[0])
        rel_seq = q[1]
        node = base
        for tok in rel_seq:
            tok_i = int(tok)
            if tok_i == -2:
                node = FOLNode(kind="negate", child=node)
            elif tok_i >= 0:
                node = FOLNode(kind="project", rel=tok_i, child=node)
            else:
                raise ValueError(f"Unexpected operator token {tok_i} in relation path {rel_seq!r}")
        return node

    # Otherwise: Intersection of >= 2 subqueries (may contain Negate children!)
    subs = tuple(parse_betae_query(c) for c in q)
    return FOLNode(kind="intersect", children=subs)


def _final_positive_rel(node: FOLNode) -> Optional[int]:
    """Return the final positive projection relation ID of a query (for optional range floor)."""
    if node.kind == "project":
        return node.rel
    if node.kind in ("intersect", "union"):
        for ch in node.children:
            if ch.kind != "negate":
                r = _final_positive_rel(ch)
                if r is not None:
                    return r
    return None


# ======================================================================
# 2. Sparse Neural Population Wave State & Proof DAG Dataclass
# ======================================================================
@dataclass
class SparseWave:
    """Sparse Entity-Layer (L_E) population activity with exact uniform background floor.

    Every entity ``e in scores`` has activation ``scores[e]`` (which may be ABOVE ``floor``
    for excitatory candidates or BELOW ``floor`` for GABAergically inhibited entities).
    Every entity ``e not in scores`` has exact activation ``floor``.
    """
    scores: Dict[int, float]
    floor: float = 0.0
    # Optional lightweight witness backpointers (populated only in explain mode)
    provenance: Optional[Dict[int, Dict[str, Any]]] = None


@dataclass
class FOLProofNode:
    """Human-readable step-by-step neural proof DAG node for an answered FOL query."""
    op: str
    summary: str
    activation: float
    details: Dict[str, Any] = field(default_factory=dict)
    children: List["FOLProofNode"] = field(default_factory=list)


# ======================================================================
# 3. Zero-Shot GPU-Accelerated NSR-FOL Reasoning Engine
# ======================================================================
class NSRFOLEngine:
    """Zero-shot First-Order Logical Query Reasoner powered by EI-NSR neural dynamics."""

    def __init__(
        self,
        model: EINSRModel,
        *,
        cfg: Optional[EIFOLConfig] = None,
        extra_observed_triples: Optional[np.ndarray | Sequence[Tuple[int, int, int]]] = None,
        use_deductive: bool = True,
        ded_use_raw_shunt: bool = True,
    ):
        """Initialize the FOL engine around a trained ``EINSRModel``.

        Parameters
        ----------
        model : EINSRModel
            Already-fitted EI-NSR model (trained on ``train`` triples only).
        cfg : EIFOLConfig, optional
            Overrides ``model.ei_cfg`` for FOL inference parameters.
        extra_observed_triples : array-like, optional
            Optional additional observed edges (e.g. ``valid`` triples under the standard
            transductive BetaE test protocol where ``test-easy-answers`` are computed on
            ``train + valid``). When ``None``, observed ``W_ZZ`` edges come strictly from
            ``model``'s training graph.
        use_deductive : bool
            If ``False``, runs an Observed-Only ablation (symbolic ``W_ZZ`` traversal only;
            cannot bridge missing edges, useful as a strict ablation control).
        ded_use_raw_shunt : bool
            If ``True``, uses unnormalized biophysical shunting conductance
            ``1 - exp(-S_raw / tau)`` for cross-frontier probability calibration in multi-hop
            waves so strong deductive hubs naturally beat weak ones.
        """
        self.model = model
        self.N = model.N
        self.M = model.M
        self.K = model.K
        self.cfg = model.ei_cfg if cfg is None else cfg
        self.use_deductive = bool(use_deductive)
        self.ded_use_raw_shunt = bool(ded_use_raw_shunt)

        # Build fast CPU observed adjacency CSR (from real ERZ readout + optional extra observed triples)
        self._obs_adj: Dict[Tuple[int, int], np.ndarray] = {}
        self._build_observed_lookup(extra_observed_triples)

        # Deductive cache: (u, r) -> (ents_np[int32], probs_np[float32]) sorted descending by prob
        self._ded_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._ded_cache_max_entries: int = 300_000

        # Precompute CPU/GPU domain-compatibility helper for PFC working-memory frontier selection
        self._U_f16 = model._d_U_norm_f16
        self._mu_head = model._d_mu_head
        self._mu_tail = model._d_mu_tail

        # Build deductive EI config (preserve cross-head evidence magnitude when ded_use_raw_shunt=True)
        self._ded_ei_cfg = EIFOLConfig.from_dict(self.cfg.to_dict())
        if self.ded_use_raw_shunt:
            self._ded_ei_cfg.use_compartment_norm = False

    def _build_observed_lookup(
        self,
        extra_observed_triples: Optional[np.ndarray | Sequence[Tuple[int, int, int]]],
    ) -> None:
        """Populate fast (u, r) -> sorted unique observed targets lookup from ERZ CSR."""
        M = self.M
        obs_sets: Dict[Tuple[int, int], Set[int]] = {}
        # Start from the real ERZ readout CSR of the fitted model
        if self.model.base._d_erz_ent_rel_indptr is not None:
            er_ip = self.model.base._d_erz_ent_rel_indptr.cpu().numpy()
            er_id = self.model.base._d_erz_ent_rel_ids.cpu().numpy()
            er_tip = self.model.base._d_erz_ent_rel_tgt_indptr.cpu().numpy()
            er_tg = self.model.base._d_erz_ent_rel_tgts.cpu().numpy()
            for u in range(self.N):
                lo, hi = int(er_ip[u]), int(er_ip[u + 1])
                for pos in range(lo, hi):
                    r = int(er_id[pos])
                    tgts = er_tg[int(er_tip[pos]) : int(er_tip[pos + 1])]
                    if len(tgts) > 0:
                        if extra_observed_triples is None:
                            self._obs_adj[(u, r)] = tgts
                        else:
                            obs_sets[(u, r)] = set(tgts.tolist())

        if extra_observed_triples is not None:
            arr = np.asarray(extra_observed_triples, dtype=np.int32)
            for h, r, t in arr.tolist():
                obs_sets.setdefault((h, r), set()).add(t)
                obs_sets.setdefault((t, r + M), set()).add(h)
            for k, s in obs_sets.items():
                self._obs_adj[k] = np.asarray(sorted(s), dtype=np.int32)

    def clear_cache(self) -> None:
        self._ded_cache.clear()

    # ------------------------------------------------------------------
    # Batched GPU Deductive Projection Cache Warming
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _ensure_deductive_batch(self, pairs: Iterable[Tuple[int, int]], *, batch_size: int = 512) -> None:
        """Compute & cache calibrated deductive EI-NSR distributions for all missing (u, r) pairs."""
        if not self.use_deductive:
            return
        missing = [p for p in set(pairs) if p not in self._ded_cache]
        if not missing:
            return

        # Evict cache cleanly if growing very large
        if len(self._ded_cache) + len(missing) > self._ded_cache_max_entries:
            self._ded_cache.clear()

        cfg = self.cfg
        topk = int(cfg.fol_ded_topk)
        scale = float(cfg.fol_ded_scale)
        tau = max(1e-6, float(cfg.fol_cal_tau))

        # Sort missing pairs by relation r for optimal GPU warp cache locality!
        missing.sort(key=lambda x: (x[1], x[0]))
        h_all = np.fromiter((p[0] for p in missing), dtype=np.int32, count=len(missing))
        r_all = np.fromiter((p[1] for p in missing), dtype=np.int32, count=len(missing))
        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_f32 = np.zeros(0, dtype=np.float32)

        for s in range(0, len(missing), batch_size):
            e = min(len(missing), s + batch_size)
            indptr, ents, vals = self.model.query_batch_ei_tensors_gpu(
                h_all[s:e], r_all[s:e],
                cfg=self._ded_ei_cfg,
                include_direct_self=False,
            )
            ip_cpu = indptr.cpu().numpy()
            en_cpu = ents.cpu().numpy()
            vl_cpu = vals.cpu().numpy()
            for bi in range(e - s):
                lo, hi = int(ip_cpu[bi]), int(ip_cpu[bi + 1])
                pair = missing[s + bi]
                if hi <= lo:
                    self._ded_cache[pair] = (empty_i32, empty_f32)
                    continue
                e_row = en_cpu[lo:hi]
                v_row = vl_cpu[lo:hi]
                if len(e_row) > topk:
                    idx = np.argpartition(v_row, -topk)[-topk:]
                    e_row = e_row[idx]
                    v_row = v_row[idx]
                # Calibrate raw biophysical shunting score -> neural firing probability in (0, scale)
                if self.ded_use_raw_shunt:
                    probs = (scale * (1.0 - np.exp(-np.clip(v_row, 0.0, 50.0) / tau))).astype(np.float32)
                else:
                    # Normalized score already ~[0, sum_w]; map via 1 - exp(-v / tau)
                    probs = (scale * (1.0 - np.exp(-np.clip(v_row, 0.0, 50.0) / tau))).astype(np.float32)
                order = np.argsort(-probs)
                self._ded_cache[pair] = (
                    np.ascontiguousarray(e_row[order], dtype=np.int32),
                    np.ascontiguousarray(probs[order], dtype=np.float32),
                )

    @torch.no_grad()
    def _select_deductive_frontier(self, wave: SparseWave, rel: int, beam: int) -> List[Tuple[int, float]]:
        """Select top-``beam`` frontier entities for deductive expansion.

        Breaks ties among observed entities (activation 1.0) using local top-down
        domain compatibility ``cos(U_norm[u], mu_head[rel])`` (PFC attention!).
        """
        if not wave.scores:
            return []
        items = [(u, sc) for u, sc in wave.scores.items() if sc > max(wave.floor, 1e-6)]
        if len(items) <= beam:
            return items

        # Check if many entities share the top score (e.g., > beam observed neighbors at 1.0)
        items.sort(key=lambda x: -x[1])
        cutoff_val = items[beam - 1][1]
        if items[beam][1] < cutoff_val - 1e-7 or self._U_f16 is None or self._mu_head is None:
            return items[:beam]

        # Tie-break entities at/above cutoff using top-down domain compatibility with `rel`
        strict_above = [x for x in items if x[1] > cutoff_val + 1e-7]
        tied = [x for x in items if abs(x[1] - cutoff_val) <= 1e-7]
        need = beam - len(strict_above)
        if need <= 0:
            return strict_above[:beam]

        u_ids = torch.tensor([x[0] for x in tied], dtype=torch.int64, device=self.model.device)
        mu_h = self._mu_head[rel].to(torch.float32)
        dom_sim = (self._U_f16[u_ids].to(torch.float32) @ mu_h).clamp(min=0.0).cpu().numpy()
        tie_order = np.argsort(-dom_sim)[:need]
        return strict_above + [tied[int(i)] for i in tie_order.tolist()]

    # ------------------------------------------------------------------
    # Batched Recursive AST Evaluation (Level-by-Level GPU Deduplication!)
    # ------------------------------------------------------------------
    def _project_wave_single(
        self,
        wave: SparseWave,
        rel: int,
        ded_frontier: List[Tuple[int, float]],
        *,
        record_prov: bool = False,
    ) -> SparseWave:
        """Execute existential projection P(wave, rel) using observed W_ZZ + cached EI-NSR."""
        cfg = self.cfg
        exist_mode = cfg.fol_exist_mode
        obs_cap = int(cfg.fol_obs_frontier_cap)
        out_scores: Dict[int, float] = {}
        prov: Optional[Dict[int, Dict[str, Any]]] = {} if record_prov else None

        # Helper to combine incoming path activation `val` into `out_scores[v]`
        def _push(v: int, val: float, src_u: int, src_act: float, link_act: float, mode_tag: str) -> None:
            if val <= 0.0:
                return
            prev = out_scores.get(v)
            if prev is None:
                out_scores[v] = val
                if prov is not None:
                    prov[v] = {
                        "src": src_u,
                        "src_act": src_act,
                        "link_act": link_act,
                        "mode": mode_tag,
                        "rel": rel,
                    }
            elif exist_mode == "noisy_or":
                # Probabilistic existential union over distinct witnesses
                merged = 1.0 - (1.0 - min(0.999999, prev)) * (1.0 - min(0.999999, val))
                out_scores[v] = merged
                if prov is not None and val > prov[v]["src_act"] * prov[v]["link_act"]:
                    prov[v] = {
                        "src": src_u,
                        "src_act": src_act,
                        "link_act": link_act,
                        "mode": mode_tag,
                        "rel": rel,
                    }
            else:
                if val > prev:
                    out_scores[v] = val
                    if prov is not None:
                        prov[v] = {
                            "src": src_u,
                            "src_act": src_act,
                            "link_act": link_act,
                            "mode": mode_tag,
                            "rel": rel,
                        }

        # 1. Observed W_ZZ channel over ALL active frontier entities (capped only at obs_cap)
        obs_items = [(u, sc) for u, sc in wave.scores.items() if sc > max(wave.floor, 1e-6)]
        if len(obs_items) > obs_cap:
            obs_items.sort(key=lambda x: -x[1])
            obs_items = obs_items[:obs_cap]

        for u, a_u in obs_items:
            tgts = self._obs_adj.get((u, rel))
            if tgts is not None and len(tgts) > 0:
                for v in tgts.tolist():
                    _push(v, a_u, u, a_u, 1.0, "observed_W_ZZ")

        # 2. Deductive EI-NSR channel over PFC working-memory frontier `ded_frontier`
        if self.use_deductive and ded_frontier:
            for u, a_u in ded_frontier:
                pair = (u, rel)
                cached = self._ded_cache.get(pair)
                if cached is None:
                    continue
                e_arr, p_arr = cached
                if len(e_arr) == 0:
                    continue
                for v, p_uv in zip(e_arr.tolist(), p_arr.tolist()):
                    _push(v, a_u * p_uv, u, a_u, p_uv, "deductive_EI_NSR")

        return SparseWave(scores=out_scores, floor=0.0, provenance=prov)

    def _combine_intersect(
        self,
        pos_waves: Sequence[SparseWave],
        neg_waves: Sequence[SparseWave],
        *,
        record_prov: bool = False,
    ) -> SparseWave:
        """Biophysical Dendritic Coincidence (AND) + GABAergic Shunting Inhibition (NOT)."""
        eps = float(self.cfg.fol_tonic_eps)
        gamma_inh = float(self.cfg.fol_neg_gamma)
        n_pos = len(pos_waves)
        assert n_pos >= 1, "Domain-safe FOL intersection requires >= 1 positive branch"

        # Background floor for entities inactive in every positive branch and every negative branch
        bg_floor = 1.0
        for pw in pos_waves:
            bg_floor *= (eps + (1.0 - eps) * pw.floor)
        for nw in neg_waves:
            bg_floor *= max(0.0, 1.0 - gamma_inh * nw.floor)

        # Active entity union across all positive AND negative branches
        active_ents: Set[int] = set()
        for pw in pos_waves:
            active_ents.update(pw.scores.keys())
        for nw in neg_waves:
            active_ents.update(nw.scores.keys())

        out_scores: Dict[int, float] = {}
        prov: Optional[Dict[int, Dict[str, Any]]] = {} if record_prov else None

        for v in active_ents:
            val = 1.0
            pos_vals = []
            for pw in pos_waves:
                xv = pw.scores.get(v, pw.floor)
                val *= (eps + (1.0 - eps) * xv)
                if record_prov:
                    pos_vals.append(xv)
            neg_vals = []
            for nw in neg_waves:
                nv = nw.scores.get(v, nw.floor)
                val *= max(0.0, 1.0 - gamma_inh * nv)
                if record_prov:
                    neg_vals.append(nv)
            out_scores[v] = val
            if prov is not None:
                prov[v] = {"pos_branch_acts": pos_vals, "neg_branch_acts": neg_vals}

        return SparseWave(scores=out_scores, floor=bg_floor, provenance=prov)

    def _combine_union(self, waves: Sequence[SparseWave], *, record_prov: bool = False) -> SparseWave:
        """Excitatory Spatial Summation (OR): ``max`` or ``noisy_or``."""
        mode = self.cfg.fol_union_mode
        active_ents: Set[int] = set()
        for w in waves:
            active_ents.update(w.scores.keys())

        if mode == "noisy_or":
            bg_floor = 1.0
            for w in waves:
                bg_floor *= (1.0 - min(0.999999, w.floor))
            bg_floor = 1.0 - bg_floor
        else:
            bg_floor = max(w.floor for w in waves)

        out_scores: Dict[int, float] = {}
        prov: Optional[Dict[int, Dict[str, Any]]] = {} if record_prov else None
        for v in active_ents:
            vals = [w.scores.get(v, w.floor) for w in waves]
            if mode == "noisy_or":
                surv = 1.0
                for xv in vals:
                    surv *= (1.0 - min(0.999999, xv))
                out_scores[v] = 1.0 - surv
            else:
                out_scores[v] = max(vals)
            if prov is not None:
                prov[v] = {"branch_acts": vals, "winning_branch": int(np.argmax(vals))}
        return SparseWave(scores=out_scores, floor=bg_floor, provenance=prov)

    def execute_batch(
        self,
        queries: Sequence[Any],
        *,
        batch_size: int = 512,
    ) -> List[SparseWave]:
        """Execute a batch of homogeneous OR heterogeneous FOL queries with GPU deduplication.

        All queries in ``queries`` are parsed into ASTs and evaluated bottom-up by tree depth,
        so every projection layer across all queries in the batch is deduplicated and dispatched
        to GPU in one vectorized call!
        """
        nodes = [parse_betae_query(q) for q in queries]
        if not nodes:
            return []

        # Collect all unique AST sub-nodes across the batch, grouped by depth (bottom-up!)
        depth_memo: Dict[FOLNode, int] = {}

        def _get_depth(nd: FOLNode) -> int:
            d = depth_memo.get(nd)
            if d is not None:
                return d
            if nd.kind == "anchor":
                d = 0
            elif nd.kind in ("project", "negate"):
                assert nd.child is not None
                d = 1 + _get_depth(nd.child)
            else:
                d = 1 + max(_get_depth(c) for c in nd.children)
            depth_memo[nd] = d
            return d

        max_d = 0
        for nd in nodes:
            d = _get_depth(nd)
            if d > max_d:
                max_d = d

        by_depth: List[List[FOLNode]] = [[] for _ in range(max_d + 1)]
        for nd, d in depth_memo.items():
            by_depth[d].append(nd)

        results: Dict[FOLNode, SparseWave] = {}
        beam = int(self.cfg.fol_frontier_beam)

        for d in range(max_d + 1):
            layer = by_depth[d]
            # 1. Warm GPU deductive cache for ALL `project` nodes at depth `d` in ONE batched pass!
            proj_frontiers: Dict[FOLNode, List[Tuple[int, float]]] = {}
            pairs_needed: List[Tuple[int, int]] = []
            for nd in layer:
                if nd.kind == "project":
                    assert nd.child is not None
                    child_wave = results[nd.child]
                    fr = self._select_deductive_frontier(child_wave, nd.rel, beam) if self.use_deductive else []
                    proj_frontiers[nd] = fr
                    for u, _ in fr:
                        pairs_needed.append((u, nd.rel))
            if pairs_needed:
                self._ensure_deductive_batch(pairs_needed, batch_size=batch_size)

            # 2. Materialize all nodes at depth `d`
            for nd in layer:
                if nd.kind == "anchor":
                    results[nd] = SparseWave(scores={nd.entity: 1.0}, floor=0.0)
                elif nd.kind == "project":
                    assert nd.child is not None
                    results[nd] = self._project_wave_single(results[nd.child], nd.rel, proj_frontiers[nd])
                elif nd.kind == "negate":
                    # Handled directly when consumed by parent `intersect`; also support standalone NOT!
                    assert nd.child is not None
                    cw = results[nd.child]
                    gamma = float(self.cfg.fol_neg_gamma)
                    neg_sc = {e: max(0.0, 1.0 - gamma * v) for e, v in cw.scores.items()}
                    results[nd] = SparseWave(scores=neg_sc, floor=max(0.0, 1.0 - gamma * cw.floor))
                elif nd.kind == "intersect":
                    pos_w: List[SparseWave] = []
                    neg_w: List[SparseWave] = []
                    for ch in nd.children:
                        if ch.kind == "negate":
                            assert ch.child is not None
                            neg_w.append(results[ch.child])
                        else:
                            pos_w.append(results[ch])
                    results[nd] = self._combine_intersect(pos_w, neg_w)
                elif nd.kind == "union":
                    results[nd] = self._combine_union([results[ch] for ch in nd.children])
                else:
                    raise ValueError(f"Unknown FOLNode kind: {nd.kind}")

        return [results[nd] for nd in nodes]

    # ------------------------------------------------------------------
    # Exact BetaE Filtered Evaluation Protocol
    # ------------------------------------------------------------------
    def _rank_hard_answers(
        self,
        wave: SparseWave,
        easy_ans: Set[int],
        hard_ans: Set[int],
        *,
        final_rel: Optional[int] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Exact BetaE filtered MRR, H@1, H@3, H@10, and target coverage for one query."""
        scores = wave.scores
        floor = wave.floor
        N = self.N

        # Optional tiny somatic range prior strictly for tie-breaking zero-evidence background entities
        range_floor_w = float(self.cfg.fol_use_range_prior_floor)
        if range_floor_w > 0.0 and final_rel is not None and self._U_f16 is not None and self._mu_tail is not None:
            # Dense exact ranking on CPU/GPU when range prior floor is explicitly requested in ablation
            mu_t = self._mu_tail[final_rel].to(torch.float32)
            r_prior = (self._U_f16.to(torch.float32) @ mu_t).clamp(min=0.0).cpu().numpy() * range_floor_w
            full = np.full(N, floor, dtype=np.float64) + r_prior
            for e, sc in scores.items():
                full[e] = sc + r_prior[e]
            all_ans = easy_ans | hard_ans
            mrr_s = h1_s = h3_s = h10_s = cov_s = 0.0
            for a in hard_ans:
                sa = float(full[a])
                if scores.get(a, floor) > floor:
                    cov_s += 1.0
                # Mask other easy + hard answers
                # Count strictly greater & equal among non-answer entities
                gt = int(np.sum(full > sa))
                eq = int(np.sum(full == sa)) - 1  # exclude self
                for other in all_ans:
                    if other == a:
                        continue
                    so = float(full[other])
                    if so > sa:
                        gt -= 1
                    elif so == sa:
                        eq -= 1
                rank = 1.0 + gt + 0.5 * max(0, eq)
                mrr_s += 1.0 / rank
                if rank <= 1.0:
                    h1_s += 1.0
                if rank <= 3.0:
                    h3_s += 1.0
                if rank <= 10.0:
                    h10_s += 1.0
            nh = float(len(hard_ans))
            return mrr_s / nh, h1_s / nh, h3_s / nh, h10_s / nh, cov_s / nh

        # Fast exact sparse ranking: O(|scores| + |all_ans|), bit-identical to full dense array!
        all_ans = easy_ans | hard_ans
        # Pre-extract non-answer sparse scores once per query
        non_ans_vals = [sc for e, sc in scores.items() if e not in all_ans]
        n_non_ans_sparse = len(non_ans_vals)
        n_bg = (N - len(all_ans)) - n_non_ans_sparse  # non-answer entities at exact `floor`
        if non_ans_vals:
            na_arr = np.asarray(non_ans_vals, dtype=np.float64)
        else:
            na_arr = np.zeros(0, dtype=np.float64)

        mrr_s = h1_s = h3_s = h10_s = cov_s = 0.0
        for a in hard_ans:
            sa = float(scores.get(a, floor))
            if sa > floor:
                cov_s += 1.0
            if len(na_arr) > 0:
                gt = int(np.sum(na_arr > sa))
                eq = int(np.sum(na_arr == sa))
            else:
                gt = 0
                eq = 0
            if floor > sa:
                gt += n_bg
            elif floor == sa:
                eq += n_bg
            rank = 1.0 + gt + 0.5 * eq
            mrr_s += 1.0 / rank
            if rank <= 1.0:
                h1_s += 1.0
            if rank <= 3.0:
                h3_s += 1.0
            if rank <= 10.0:
                h10_s += 1.0

        nh = float(len(hard_ans))
        return mrr_s / nh, h1_s / nh, h3_s / nh, h10_s / nh, cov_s / nh

    def evaluate_fol_queries(
        self,
        queries_by_type: Mapping[str, Sequence[Any]],
        easy_by_type: Mapping[str, Sequence[Set[int]]],
        hard_by_type: Mapping[str, Sequence[Set[int]]],
        *,
        query_types: Optional[Sequence[str]] = None,
        chunk_size: int = 512,
        max_queries_per_type: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate zero-shot FOL reasoning across query types under the exact BetaE protocol."""
        qtypes = list(ALL_14_TYPES if query_types is None else query_types)
        per_type: Dict[str, Dict[str, float]] = {}
        t_all0 = time.perf_counter()

        for qt in qtypes:
            if qt not in queries_by_type or not queries_by_type[qt]:
                continue
            qs = list(queries_by_type[qt])
            eas = list(easy_by_type[qt])
            has = list(hard_by_type[qt])
            if max_queries_per_type is not None and len(qs) > max_queries_per_type:
                qs = qs[:max_queries_per_type]
                eas = eas[:max_queries_per_type]
                has = has[:max_queries_per_type]

            t0 = time.perf_counter()
            mrr_tot = h1_tot = h3_tot = h10_tot = cov_tot = 0.0
            n_q = len(qs)
            for s in range(0, n_q, chunk_size):
                e = min(n_q, s + chunk_size)
                waves = self.execute_batch(qs[s:e], batch_size=chunk_size)
                for bi, w in enumerate(waves):
                    f_rel = _final_positive_rel(parse_betae_query(qs[s + bi])) if self.cfg.fol_use_range_prior_floor > 0 else None
                    mrr, h1, h3, h10, cov = self._rank_hard_answers(w, eas[s + bi], has[s + bi], final_rel=f_rel)
                    mrr_tot += mrr
                    h1_tot += h1
                    h3_tot += h3
                    h10_tot += h10
                    cov_tot += cov
            dt = time.perf_counter() - t0
            res = {
                "MRR": (mrr_tot / n_q) * 100.0,
                "Hits@1": (h1_tot / n_q) * 100.0,
                "Hits@3": (h3_tot / n_q) * 100.0,
                "Hits@10": (h10_tot / n_q) * 100.0,
                "HardCov": (cov_tot / n_q) * 100.0,
                "n_queries": n_q,
                "eval_sec": dt,
            }
            per_type[qt] = res
            if verbose:
                print(
                    f"  [NSR-FOL {qt:>3s}] n={n_q:5d} | MRR={res['MRR']:5.2f} | "
                    f"H@1={res['Hits@1']:5.2f} H@3={res['Hits@3']:5.2f} H@10={res['Hits@10']:5.2f} | "
                    f"Cov={res['HardCov']:5.1f}% | {dt:.2f}s"
                )

        epfo_present = [qt for qt in EPFO_TYPES if qt in per_type]
        neg_present = [qt for qt in NEG_TYPES if qt in per_type]
        all_present = [qt for qt in qtypes if qt in per_type]

        def _avg(keys: Sequence[str], metric: str) -> float:
            return float(np.mean([per_type[k][metric] for k in keys])) if keys else 0.0

        summary = {
            "Avg_p_MRR": _avg(epfo_present, "MRR"),
            "Avg_n_MRR": _avg(neg_present, "MRR"),
            "Avg_all_MRR": _avg(all_present, "MRR"),
            "Avg_p_H1": _avg(epfo_present, "Hits@1"),
            "Avg_n_H1": _avg(neg_present, "Hits@1"),
            "Avg_p_H3": _avg(epfo_present, "Hits@3"),
            "Avg_n_H3": _avg(neg_present, "Hits@3"),
            "Avg_p_H10": _avg(epfo_present, "Hits@10"),
            "Avg_n_H10": _avg(neg_present, "Hits@10"),
            "total_eval_sec": time.perf_counter() - t_all0,
            "ded_cache_size": len(self._ded_cache),
        }
        return {"per_type": per_type, "summary": summary}

    # ------------------------------------------------------------------
    # Step-by-Step Auditable Neural Proof DAG Extraction!
    # ------------------------------------------------------------------
    def explain_fol_query(
        self,
        query: Any,
        target_entity: Optional[int] = None,
        *,
        entity_names: Optional[Sequence[str]] = None,
        relation_names: Optional[Sequence[str]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Execute a single FOL query with full provenance and emit a human-readable Proof DAG."""
        def _ename(e: int) -> str:
            return entity_names[e] if entity_names is not None and 0 <= e < len(entity_names) else f"E{e}"

        def _rname(r: int) -> str:
            if relation_names is not None:
                if 0 <= r < self.M:
                    return str(relation_names[r])
                if self.M <= r < self.K:
                    return f"{relation_names[r - self.M]}^-1"
            return f"R{r}" if r < self.M else f"R{r - self.M}^-1"

        root = parse_betae_query(query)
        waves: Dict[FOLNode, SparseWave] = {}
        beam = int(self.cfg.fol_frontier_beam)

        def _eval_with_prov(nd: FOLNode) -> SparseWave:
            if nd in waves:
                return waves[nd]
            if nd.kind == "anchor":
                w = SparseWave(scores={nd.entity: 1.0}, floor=0.0, provenance={nd.entity: {"op": "anchor"}})
            elif nd.kind == "project":
                assert nd.child is not None
                cw = _eval_with_prov(nd.child)
                fr = self._select_deductive_frontier(cw, nd.rel, beam) if self.use_deductive else []
                if fr:
                    self._ensure_deductive_batch([(u, nd.rel) for u, _ in fr])
                w = self._project_wave_single(cw, nd.rel, fr, record_prov=True)
            elif nd.kind == "negate":
                assert nd.child is not None
                cw = _eval_with_prov(nd.child)
                gamma = float(self.cfg.fol_neg_gamma)
                w = SparseWave(
                    scores={e: max(0.0, 1.0 - gamma * v) for e, v in cw.scores.items()},
                    floor=max(0.0, 1.0 - gamma * cw.floor),
                )
            elif nd.kind == "intersect":
                pos_w, neg_w = [], []
                for ch in nd.children:
                    if ch.kind == "negate":
                        assert ch.child is not None
                        neg_w.append(_eval_with_prov(ch.child))
                    else:
                        pos_w.append(_eval_with_prov(ch))
                w = self._combine_intersect(pos_w, neg_w, record_prov=True)
            elif nd.kind == "union":
                w = self._combine_union([_eval_with_prov(ch) for ch in nd.children], record_prov=True)
            else:
                raise ValueError(f"Unknown kind: {nd.kind}")
            waves[nd] = w
            return w

        root_wave = _eval_with_prov(root)
        ranked = sorted(root_wave.scores.items(), key=lambda x: -x[1])
        top_preds = [{"entity_id": e, "entity": _ename(e), "score": round(sc, 5)} for e, sc in ranked[:top_k]]

        if target_entity is None:
            if not ranked:
                return {"top_predictions": [], "proof_dag": None}
            target_entity = ranked[0][0]

        def _build_proof(nd: FOLNode, ent: int) -> FOLProofNode:
            w = waves[nd]
            act = float(w.scores.get(ent, w.floor))
            if nd.kind == "anchor":
                return FOLProofNode(
                    op="ANCHOR",
                    summary=f"Clamp entity {_ename(nd.entity)} in L_E",
                    activation=round(act, 4),
                )
            if nd.kind == "project":
                assert nd.child is not None
                p_info = (w.provenance or {}).get(ent)
                if p_info is None:
                    return FOLProofNode(
                        op="PROJECT_MISS",
                        summary=f"No active path to {_ename(ent)} via {_rname(nd.rel)}",
                        activation=round(act, 4),
                    )
                src = int(p_info["src"])
                mode = str(p_info["mode"])
                details: Dict[str, Any] = {
                    "source": _ename(src),
                    "relation": _rname(nd.rel),
                    "target": _ename(ent),
                    "channel": mode,
                    "link_activation": round(float(p_info["link_act"]), 4),
                }
                if mode == "deductive_EI_NSR":
                    details["ei_nsr_bridge_rules"] = self.model.explain_link(
                        src, nd.rel, ent, entity_names=entity_names, relation_names=relation_names, max_paths=3
                    )
                return FOLProofNode(
                    op="PROJECT",
                    summary=f"{_ename(src)} --[{_rname(nd.rel)} | {mode}]--> {_ename(ent)} (act={act:.4f})",
                    activation=round(act, 4),
                    details=details,
                    children=[_build_proof(nd.child, src)],
                )
            if nd.kind == "intersect":
                kids = []
                for ch in nd.children:
                    if ch.kind == "negate":
                        assert ch.child is not None
                        cw = waves[ch.child]
                        neg_act = float(cw.scores.get(ent, cw.floor))
                        kids.append(
                            FOLProofNode(
                                op="GABA_NEGATE",
                                summary=f"NOT branch activation on {_ename(ent)} = {neg_act:.4f} -> gate {(1.0 - self.cfg.fol_neg_gamma * neg_act):.4f}",
                                activation=round(1.0 - self.cfg.fol_neg_gamma * neg_act, 4),
                                children=[_build_proof(ch.child, ent)] if neg_act > 0.0 else [],
                            )
                        )
                    else:
                        kids.append(_build_proof(ch, ent))
                return FOLProofNode(
                    op="DENDRITIC_AND_EI",
                    summary=f"Dendritic coincidence + E/I gating on {_ename(ent)} -> act={act:.4f}",
                    activation=round(act, 4),
                    children=kids,
                )
            if nd.kind == "union":
                kids = [_build_proof(ch, ent) for ch in nd.children]
                return FOLProofNode(
                    op="EXCITATORY_OR",
                    summary=f"Spatial summation on {_ename(ent)} -> act={act:.4f}",
                    activation=round(act, 4),
                    children=kids,
                )
            return FOLProofNode(op=nd.kind.upper(), summary=f"{_ename(ent)}", activation=round(act, 4))

        def _node_to_dict(pn: FOLProofNode) -> Dict[str, Any]:
            return {
                "op": pn.op,
                "summary": pn.summary,
                "activation": pn.activation,
                "details": pn.details,
                "children": [_node_to_dict(c) for c in pn.children],
            }

        proof = _build_proof(root, int(target_entity))
        return {
            "target_entity_id": int(target_entity),
            "target_entity": _ename(int(target_entity)),
            "target_score": round(float(root_wave.scores.get(int(target_entity), root_wave.floor)), 5),
            "top_predictions": top_preds,
            "proof_dag": _node_to_dict(proof),
        }
