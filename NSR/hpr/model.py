"""Unified HPRModel orchestrating all four biological subsystems:
  1. CA3 Dynamic Sparse Associative Memory
  2. CA1-EC Multi-Scale Predictive Cognitive Map & Grid Velocity Operators
  3. PFC-Basal Ganglia Recursive Compositional Ripple Planner
  4. Cortical Predictive-Coding Local Readout & Error Plasticity
"""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .ca1_ec_map import CA1ECPredictiveMap
from .ca3_memory import CA3AssociativeMemory, Triple
from .config import HPRConfig
from .pc_cortex import CHANNEL_NAMES, PredictiveCodingCortex
from .pfc_bg_ripple import PFCBasalGangliaRipple


class HPRModel:
    """Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner (HPR)."""

    def __init__(self, num_entities: int, num_relations: int, cfg: Optional[HPRConfig] = None):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.cfg = cfg if cfg is not None else HPRConfig()

        self.ca3 = CA3AssociativeMemory(self.N, self.M, self.cfg)
        self.device = self.ca3.device
        self.ca1_ec = CA1ECPredictiveMap(self.ca3, self.cfg)
        self.pfc_bg = PFCBasalGangliaRipple(self.ca3, self.cfg)
        self.cortex = PredictiveCodingCortex(self.ca3, self.ca1_ec, self.pfc_bg, self.cfg)
        self.timing: Dict[str, float] = {}

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------
    # 1. End-to-End Zero-Backprop Local Training Pipeline
    # ------------------------------------------------------------------
    @torch.no_grad()
    def fit(
        self,
        triples: Sequence[Triple] | np.ndarray,
        *,
        seed: int = 42,
        consolidate_pc: bool = True,
        verbose: bool = False,
    ) -> "HPRModel":
        """Fit all four biological subsystems via strictly local plasticity (zero backprop)."""
        self._sync()
        t0 = time.perf_counter()

        # 1. CA3 Episodic Encoding
        self.ca3.encode_triples(triples)
        self._sync()
        t1 = time.perf_counter()

        # 2. CA1-EC Multi-Scale Predictive Map + Entorhinal Grid Velocity Operators T_r
        self.ca1_ec.fit(seed=seed, compute_velocity_ops=True)
        self._sync()
        t2 = time.perf_counter()

        # 3. CA3 Local Excitatory W_RR^+ & Anti-Hebbian W_RR^-
        self.ca3.learn_local_wrr(mu_head=self.ca1_ec.mu_head_role, mu_tail=self.ca1_ec.mu_tail_role)
        self._sync()
        t3 = time.perf_counter()

        # 4. PFC-BG Compact O(K^2) Binary Compositional Algebra C(r1, r2 -> r3)
        self.pfc_bg.learn_binary_algebra()
        self._sync()
        t4 = time.perf_counter()

        # 5. Cortical Predictive-Coding Local 3-Factor Consolidation
        #    For graphs with >= 500 training facts, use Complementary Learning Systems (CLS)
        #    Episodic Replay: calibrate W_pc on a 15% out-of-fold episodic buffer against an 85%
        #    core cortical map (zero in-sample Phi_sr/Phi_grid inflation, zero valid/test leakage!).
        if consolidate_pc:
            n_tr = self.ca3.num_triples()
            if n_tr >= 500 and self.cfg.pc_epochs > 0:
                tr_arr = self.ca3.forward_triples_array()
                rng_pc = np.random.default_rng(seed + 9001)
                perm_pc = rng_pc.permutation(len(tr_arr))
                cut_pc = int(0.85 * len(tr_arr))
                core_tri = tr_arr[perm_pc[:cut_pc]]
                replay_tri = tr_arr[perm_pc[cut_pc:]]
                core = HPRModel(self.N, self.M, self.cfg)
                core.fit(core_tri, seed=seed, consolidate_pc=False, verbose=False)
                core.cortex.consolidate_local_pc(seed=seed, oof_triples=replay_tri)
                self.cortex.W_pc = core.cortex.W_pc.clone()
                del core
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                self.cortex.consolidate_local_pc(seed=seed)
        self._sync()
        t5 = time.perf_counter()

        self.timing = {
            "ca3_encode_s": t1 - t0,
            "ca1_ec_map_s": t2 - t1,
            "wrr_ei_s": t3 - t2,
            "pfc_algebra_s": t4 - t3,
            "pc_consolidate_s": t5 - t4,
            "total_train_s": t5 - t0,
        }
        if verbose:
            print(
                f"[HPR] N={self.N:,} M={self.M:,} T={self.ca3.num_triples():,} d={self.ca1_ec.d} | "
                f"train={self.timing['total_train_s']:.3f}s "
                f"(map={self.timing['ca1_ec_map_s']:.2f}s alg={self.timing['pfc_algebra_s']:.2f}s "
                f"pc={self.timing['pc_consolidate_s']:.2f}s) | "
                f"binary_rules={self.pfc_bg.n_binary_rules:,}"
            )
        return self

    # ------------------------------------------------------------------
    # 2. True O(1) Streaming Single-Fact Insert / Delete / Edit (< 0.5 ms!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def stream_insert(self, h: int, r: int, t: int, *, update_grid_op: bool = True) -> bool:
        """O(1) single-fact insertion into CA3 + exact O(d^2) Sherman-Morrison update of T_r."""
        added = self.ca3.stream_insert(h, r, t)
        if added and update_grid_op:
            self.ca1_ec.stream_update_velocity_op(h, r, t, sign=+1)
        return added

    @torch.no_grad()
    def stream_delete(self, h: int, r: int, t: int, *, update_grid_op: bool = True) -> bool:
        """O(1) single-fact deletion from CA3 + exact O(d^2) Sherman-Morrison downdate of T_r."""
        removed = self.ca3.stream_delete(h, r, t)
        if removed and update_grid_op:
            self.ca1_ec.stream_update_velocity_op(h, r, t, sign=-1)
        return removed

    @torch.no_grad()
    def stream_edit(self, old_triple: Triple, new_triple: Triple, *, update_grid_op: bool = True) -> Tuple[bool, bool]:
        """Atomic O(1) belief update: retract old_triple and insert new_triple."""
        rem = self.stream_delete(*old_triple, update_grid_op=update_grid_op)
        add = self.stream_insert(*new_triple, update_grid_op=update_grid_op)
        return rem, add

    # ------------------------------------------------------------------
    # 3. Zero-Retraining Inductive Entity Projection
    # ------------------------------------------------------------------
    @torch.no_grad()
    def inductive_project(
        self,
        new_num_entities: int,
        new_edges: Sequence[Triple],
        *,
        disjoint_graph: bool = False,
        remap_velocity_ops: bool = False,
        seed: int = 42,
    ) -> "HPRModel":
        """Project unseen entities onto CA1-EC Cognitive Map & CA3 with ZERO retraining."""
        self.ca1_ec.project_inductive_entities(
            new_num_entities,
            new_edges,
            disjoint_graph=disjoint_graph,
            remap_velocity_ops=remap_velocity_ops,
            seed=seed,
        )
        self.N = self.ca3.N
        return self

    # ------------------------------------------------------------------
    # 4. Reasoning APIs: Arbitrary-Depth SWR Relation Inference, Live Detour, Batched Tail Eval
    # ------------------------------------------------------------------
    def query_relation_ripple(
        self,
        h: int,
        t: int,
        *,
        max_hops: int = 10,
        exclude_direct_edge: bool = True,
        allowed_relations: Optional[Set[int]] = None,
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        """Bidirectional Forward<->Reverse Sharp-Wave Ripple for arbitrary-depth (h, ?, t)."""
        return self.pfc_bg.query_relation_ripple(
            h, t, max_hops=max_hops, exclude_direct_edge=exclude_direct_edge, allowed_relations=allowed_relations
        )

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
        """Closed-loop CA1-SR Map-Guided & Strictly Blind Adaptive SWR for (h, ?, t)."""
        if phi_sr_np is None and guide_mode == "map_sr" and self.ca1_ec.Phi_sr is not None:
            phi_sr_np = self.ca1_ec.Phi_sr.detach().cpu().numpy()
        return self.pfc_bg.query_relation_ripple_guided(
            h, t,
            max_hops=max_hops,
            beam_entities=beam_entities,
            beam_rels_per_ent=beam_rels_per_ent,
            cut_mode=cut_mode,
            guide_mode=guide_mode,
            phi_sr_np=phi_sr_np,
            map_guide_beta=map_guide_beta,
            total_expansion_budget=total_expansion_budget,
            exclude_direct_edge=exclude_direct_edge,
            allowed_relations=allowed_relations,
            early_stop_conf=early_stop_conf,
        )

    def query_tail_live(
        self,
        h: int,
        r_q: int,
        *,
        max_hops: int = 6,
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        """Live streaming-aware arbitrary-depth tail query (h, r_q, ?) with 0 ms CSR rebuild."""
        return self.pfc_bg.query_tail_ripple_live(h, r_q, max_hops=max_hops)

    @torch.no_grad()
    def evaluate_filtered_gpu(
        self,
        test_triples: Sequence[Triple] | np.ndarray,
        all_true: Mapping[Tuple[int, int], Iterable[int]],
        *,
        batch_size: int = 128,
        max_hops: Optional[int] = None,
        ablation_mask: Optional[Sequence[float]] = None,
        use_learned_weights: bool = True,
        beam_step1: int = 0,
        guide_mode: str = "blind",
        alpha_ec: float = 4.0,
        alpha_sr: float = 2.0,
        uncertainty_gate: bool = False,
        gate_strength: float = 0.5,
    ) -> Dict[str, float]:
        """Exact filtered tail-prediction evaluation across ALL N entities on GPU."""
        te = np.ascontiguousarray(test_triples, dtype=np.int32)
        n_test = len(te)
        if n_test == 0:
            return {"MR": 0.0, "MRR": 0.0, "Hits@1": 0.0, "Hits@3": 0.0, "Hits@10": 0.0, "TargetCov": 0.0, "n_eval": 0, "eval_sec": 0.0}

        dev = self.device
        N = self.ca3.N
        d_h = torch.from_numpy(np.ascontiguousarray(te[:, 0])).to(dev)
        d_r = torch.from_numpy(np.ascontiguousarray(te[:, 1])).to(dev)
        d_t = torch.from_numpy(np.ascontiguousarray(te[:, 2])).to(dev, dtype=torch.int64)

        ranks = np.empty(n_test, dtype=np.float64)
        covs = np.empty(n_test, dtype=np.float64)

        self._sync()
        t0 = time.perf_counter()
        bs = max(1, int(batch_size))
        for s0 in range(0, n_test, bs):
            s1 = min(n_test, s0 + bs)
            B = s1 - s0
            scores = self.cortex.score_batch_gpu(
                d_h[s0:s1], d_r[s0:s1],
                max_hops=max_hops,
                ablation_mask=ablation_mask,
                use_learned_weights=use_learned_weights,
                beam_step1=beam_step1,
                guide_mode=guide_mode,
                alpha_ec=alpha_ec,
                alpha_sr=alpha_sr,
                uncertainty_gate=uncertainty_gate,
                gate_strength=gate_strength,
            )  # [B, N]
            bi = torch.arange(B, device=dev)
            tgt = d_t[s0:s1]
            t_scores = scores[bi, tgt].clone()
            covs[s0:s1] = (t_scores > 0.0).to(torch.float64).cpu().numpy()

            # Mask all other known true tails for exact filtered evaluation
            for j in range(B):
                h_j = int(te[s0 + j, 0])
                r_j = int(te[s0 + j, 1])
                t_j = int(te[s0 + j, 2])
                known = all_true.get((h_j, r_j))
                if known:
                    mask_ids = [int(x) for x in known if int(x) != t_j and int(x) < N]
                    if mask_ids:
                        scores[j, torch.tensor(mask_ids, dtype=torch.int64, device=dev)] = -1e9
            scores[bi, tgt] = t_scores

            gt = (scores > t_scores[:, None]).sum(dim=1).to(torch.float64)
            eq = ((scores == t_scores[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
            ranks[s0:s1] = (1.0 + gt + 0.5 * eq).cpu().numpy()

        self._sync()
        eval_sec = time.perf_counter() - t0
        return {
            "MR": float(ranks.mean()),
            "MRR": float((1.0 / ranks).mean()),
            "Hits@1": float((ranks <= 1.0).mean() * 100.0),
            "Hits@3": float((ranks <= 3.0).mean() * 100.0),
            "Hits@10": float((ranks <= 10.0).mean() * 100.0),
            "TargetCov": float(covs.mean() * 100.0),
            "n_eval": n_test,
            "eval_sec": eval_sec,
        }

    def audit_contradictions(
        self,
        triples: Optional[Sequence[Triple] | np.ndarray] = None,
        *,
        batch_size: int = 128,
    ) -> Dict[str, np.ndarray]:
        arr = self.ca3.forward_triples_array() if triples is None else np.ascontiguousarray(triples, dtype=np.int32)
        return self.cortex.audit_triples_pc(arr, batch_size=batch_size)
