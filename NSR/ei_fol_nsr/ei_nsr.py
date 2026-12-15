"""Excitatory-Inhibitory Dendritic Neural Structural Reasoner (EI-NSR).

Built directly on top of the GPU-accelerated faithful neural-dynamics engine
``NSRDynamicERZC`` (``NSR/NSR_Dynamic_Scalable.py``) without altering any base
ERZ / return-hop / WTA equations. Adds:

  * Pillar 1: Biophysical Dendritic Shunting (Noisy-OR) + Presynaptic Hub
    Divisive Normalization + Carandini-Heeger Compartmental Normalization.
  * Pillar 2a: Parallel Conjunctive Dendritic Rules L_C^AND (r_p & r_q => r_k).
  * Pillar 2b: Anti-Hebbian Mutual-Exclusion Interneurons W_RR^- (GABAergic).
  * Pillar 2c: Top-Down Somatic Range/Type Inhibitory Gating L_I^range.
  * Pillar 2d: Optional CA3 Auto-Associative Structural Resonance (ablated).
  * Pillar 3: Leave-One-Out E/I Predictive-Coding Contradiction & Corruption Audit.
"""

from __future__ import annotations

import ctypes
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

_NSR_DIR = Path(__file__).resolve().parent.parent
if str(_NSR_DIR) not in sys.path:
    sys.path.insert(0, str(_NSR_DIR))

from NSR_Dynamic_Scalable import NSRConfig, NSRDynamicERZC, _get_dyn_lib  # noqa: E402
from .config import EIFOLConfig  # noqa: E402

Triple = Tuple[int, int, int]

_EI_LIB: Optional[ctypes.CDLL] = None


def _next_pow2(n: int) -> int:
    p = 256
    while p < n:
        p <<= 1
    return p


def _get_ei_lib() -> ctypes.CDLL:
    global _EI_LIB
    if _EI_LIB is not None:
        return _EI_LIB
    lib_path = _NSR_DIR / "libnsr_ei.so"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Compiled EI CUDA library not found at {lib_path}. "
            "Compile it with: python NSR/build_cuda.py ei"
        )
    lib = ctypes.CDLL(str(lib_path))
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    f32 = ctypes.c_float

    lib.launch_ei_query_1hop_shunting.argtypes = [
        i32, i32, vp, vp, i32, f32, f32, f32, f32,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
    ]
    lib.launch_ei_query_1hop_shunting.restype = ctypes.c_int

    lib.launch_ei_query_2hop_shunting.argtypes = [
        i32, i32, vp, vp, f32, f32, f32, f32, f32, i32, f32,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp,
    ]
    lib.launch_ei_query_2hop_shunting.restype = ctypes.c_int

    lib.launch_ei_query_lhop_shunting.argtypes = [
        i32, i32, i32, vp, vp, f32, f32, f32,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp,
    ]
    lib.launch_ei_query_lhop_shunting.restype = ctypes.c_int

    lib.launch_ei_query_conjunctive.argtypes = [
        i32, i32, vp, vp, f32,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp,
    ]
    lib.launch_ei_query_conjunctive.restype = ctypes.c_int

    lib.launch_ei_query_ca3_resonance.argtypes = [
        i32, i32, i32, i32, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp,
    ]
    lib.launch_ei_query_ca3_resonance.restype = ctypes.c_int

    lib.launch_ei_compact_arena.argtypes = [
        i32, i32, vp, vp, vp, vp, vp, vp,
    ]
    lib.launch_ei_compact_arena.restype = ctypes.c_int

    _EI_LIB = lib
    return lib


class EINSRModel:
    """Excitatory-Inhibitory Dendritic Neural Structural Reasoner on GPU."""

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        nsr_cfg: Optional[NSRConfig] = None,
        ei_cfg: Optional[EIFOLConfig] = None,
    ):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.nsr_cfg = nsr_cfg if nsr_cfg is not None else NSRConfig()
        self.ei_cfg = ei_cfg if ei_cfg is not None else EIFOLConfig()
        self.base = NSRDynamicERZC(self.N, self.M, self.nsr_cfg)
        self.device = self.base.device

        # Cached unique training triples (forward only, [T, 3] int32)
        self._triples_np = np.zeros((0, 3), dtype=np.int32)

        # Pillar 1/2 GPU structures
        self._d_wrr_pos_indptr: Optional[torch.Tensor] = None
        self._d_wrr_pos_rp: Optional[torch.Tensor] = None
        self._d_wrr_pos_val: Optional[torch.Tensor] = None

        # Pillar 2a: Conjunctive L_C^AND rules
        self.conj_rules_by_rk: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._d_conj_rk_indptr: Optional[torch.Tensor] = None
        self._d_conj_rp: Optional[torch.Tensor] = None
        self._d_conj_rq: Optional[torch.Tensor] = None
        self._d_conj_conf: Optional[torch.Tensor] = None
        self.n_conj_rules: int = 0

        # Pillar 2b: Anti-Hebbian Mutual-Exclusion W_RR^-
        self.W_RR_neg = np.zeros((self.K, self.K), dtype=np.float32)
        self._d_wrr_neg_indptr: Optional[torch.Tensor] = None
        self._d_wrr_neg_rp: Optional[torch.Tensor] = None
        self._d_wrr_neg_val: Optional[torch.Tensor] = None
        self.n_excl_pairs: int = 0

        # Pillar 2c: Top-Down Range/Domain Profiles (L_I^range, L_I^domain)
        self._d_U_norm_f16: Optional[torch.Tensor] = None  # [N, K] float16 when compact
        self._d_U_csr_indptr: Optional[torch.Tensor] = None
        self._d_U_csr_cols: Optional[torch.Tensor] = None
        self._d_U_csr_vals: Optional[torch.Tensor] = None
        self._d_U_cnt_csr_vals: Optional[torch.Tensor] = None  # raw counts for exact LOO audit
        self._d_mu_tail: Optional[torch.Tensor] = None  # [K, K] float32
        self._d_mu_head: Optional[torch.Tensor] = None  # [K, K] float32
        self._d_range_spec: Optional[torch.Tensor] = None  # [K] float32 adaptive specificity
        self._d_ent_deg_sqrt: Optional[torch.Tensor] = None  # [N] float32 for CA3 resonance

        # Reusable GPU arena scratchpad (two arenas for pos/neg or single pass)
        self._arena_scratch: Optional[Tuple[Any, ...]] = None

        # Timing breakdown
        self.timing: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # 1. End-to-End Local Training Pipeline (Zero Backprop!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def fit(
        self,
        triples: Sequence[Triple] | np.ndarray,
        *,
        seed: int = 42,
        max_hop: Optional[int] = None,
        use_walks_for_3hop: bool = False,
        verbose: bool = False,
    ) -> "EINSRModel":
        """Encode triples, learn base NSR (W_RR+, 2..L-hop C-layer), and learn E/I extensions."""
        dev = self.device
        eff_max_hop = int(self.nsr_cfg.C_max_hop if max_hop is None else max_hop)
        self.nsr_cfg.C_max_hop = eff_max_hop

        arr = np.asarray(triples, dtype=np.int32)
        if arr.ndim == 2 and len(arr) > 0:
            # Deduplicate deterministically
            arr_u = np.unique(arr, axis=0)
        else:
            arr_u = np.zeros((0, 3), dtype=np.int32)
        self._triples_np = np.ascontiguousarray(arr_u, dtype=np.int32)

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        self.base.encode_triples_array(self._triples_np, already_unique=True)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()

        self.base.learn_WRR_hebbian(seed=seed)
        torch.cuda.synchronize(dev)
        t2 = time.perf_counter()

        # Always run 2-hop C-layer first, then optional 3..max_hop
        orig_max_hop = self.nsr_cfg.C_max_hop
        self.nsr_cfg.C_max_hop = 2
        self.base.learn_C_layer(verbose=verbose)
        torch.cuda.synchronize(dev)
        t3 = time.perf_counter()

        self.nsr_cfg.C_max_hop = orig_max_hop
        if eff_max_hop >= 3:
            if use_walks_for_3hop:
                self.base.register_hop_miner(3, self.base._learn_lhop_walks_from_erz_gpu)
            self.base.learn_multihop_C_layer(max_hop=eff_max_hop)
        # Mirror exact mathematical dual rules for inverse consequents rk in [M..2M-1]:
        # (r_1 o ... o r_L => r_k)  <=>  (r_L^-1 o ... o r_1^-1 => r_k^-1)
        # Required because base return_hop only populates forward r_k < M, while
        # FOL queries and LOO bidirectional audits query both forward and inverse relations!
        self._mirror_inverse_c_rules()
        torch.cuda.synchronize(dev)
        t4 = time.perf_counter()

        # Pre-warm WTA-verified CSRs on GPU (including newly mirrored inverse rules!)
        self.base._wta_csr_frac = None
        self.base._d_wta_rk_indptr = None
        self.base._wta_verified_rules_cache.clear()
        self.base._d_wta_multihop_csr.clear()
        self.base._wta_multihop_cache.clear()
        self.base._ensure_wta_verified_csr_gpu(1.0)
        for L in range(3, eff_max_hop + 1):
            if L in self.base._multihop_rules_by_rk:
                self.base._ensure_wta_multihop_csr_gpu(L, 1.0)

        # Learn E/I cortical-hippocampal extensions (purely local, sub-second on GPU!)
        self._build_wrr_pos_csr_gpu()
        self.learn_range_profiles()
        if self.ei_cfg.enable_conjunctive:
            self.learn_conjunctive_rules()
        else:
            self._set_empty_conj_gpu()
        if self.ei_cfg.enable_anti_hebbian:
            self.learn_inhibitory_wrr()
        else:
            self._set_empty_wrr_neg_gpu()
        torch.cuda.synchronize(dev)
        t5 = time.perf_counter()

        self.timing = {
            "encode_s": t1 - t0,
            "wrr_s": t2 - t1,
            "c2_s": t3 - t2,
            "c_multihop_s": t4 - t3,
            "ei_ext_s": t5 - t4,
            "total_train_s": t5 - t0,
        }
        if verbose:
            print(
                f"[EINSR] N={self.N:,} M={self.M:,} T={len(self._triples_np):,} | "
                f"train={self.timing['total_train_s']:.3f}s (ei_ext={self.timing['ei_ext_s']:.3f}s) | "
                f"conj_rules={self.n_conj_rules:,} excl_pairs={self.n_excl_pairs:,}"
            )
        return self

    def _mirror_inverse_c_rules(self) -> None:
        """Populate exact dual inverse compositional rules for rk in [M..2M-1].

        By bidirectional triple encoding (Paper Eq. 3), every closed loop for
        (r_1 o ... o r_L => r_k) is bijectively a closed loop for the dual rule
        (r_L^-1 o ... o r_1^-1 => r_k^-1) with identical hits, support, and confidence.
        """
        M = self.M

        def _inv_arr(a: np.ndarray) -> np.ndarray:
            return np.where(a < M, a + M, a - M).astype(np.int32, copy=False)

        # 2-hop rules: (ri, rj => rk)  <=>  (rj^-1, ri^-1 => rk + M)
        for rk in range(M):
            rk_inv = rk + M
            pack = self.base._rules_by_rk.get(rk)
            if pack is None or len(pack[0]) == 0:
                continue
            existing_inv = self.base._rules_by_rk.get(rk_inv)
            if existing_inv is not None and len(existing_inv[0]) > 0:
                continue
            ri_np, rj_np, cf_np = pack
            self.base._rules_by_rk[rk_inv] = (
                np.ascontiguousarray(_inv_arr(rj_np), dtype=np.int32),
                np.ascontiguousarray(_inv_arr(ri_np), dtype=np.int32),
                np.ascontiguousarray(cf_np, dtype=np.float32),
            )

        # L-hop rules (L >= 3): (r_0..r_{L-1} => rk)  <=>  (r_{L-1}^-1..r_0^-1 => rk + M)
        for L, by_rk in self.base._multihop_rules_by_rk.items():
            for rk in range(M):
                rk_inv = rk + M
                pack = by_rk.get(rk)
                if pack is None or len(pack[0]) == 0:
                    continue
                existing_inv = by_rk.get(rk_inv)
                if existing_inv is not None and len(existing_inv[0]) > 0:
                    continue
                bodies, confs, hits, sups = pack
                dual_bodies = np.ascontiguousarray(_inv_arr(bodies[:, ::-1]), dtype=np.int32)
                by_rk[rk_inv] = (
                    dual_bodies,
                    np.ascontiguousarray(confs, dtype=np.float32),
                    np.ascontiguousarray(hits, dtype=np.int64),
                    np.ascontiguousarray(sups, dtype=np.int64),
                )

    def _build_wrr_pos_csr_gpu(self) -> None:
        """Pack positive W_RR (above T_thresh, off-diagonal) into GPU CSR indexed by query rk."""
        K = self.K
        t_th = float(self.nsr_cfg.T_thresh)
        W = np.asarray(self.base.W_RR, dtype=np.float32)
        mask = (W > 0.0) & (W >= t_th)
        np.fill_diagonal(mask, False)
        # W_RR[rp, rk] activates rp when rk is queried (symmetric in NSR, index by column rk)
        cols, rows = np.nonzero(mask.T)
        vals = W[rows, cols].astype(np.float32, copy=False)
        counts = np.bincount(cols, minlength=K).astype(np.int32)
        indptr = np.zeros(K + 1, dtype=np.int32)
        np.cumsum(counts, out=indptr[1:])
        self._d_wrr_pos_indptr = torch.from_numpy(indptr).to(self.device)
        self._d_wrr_pos_rp = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.int32)).to(self.device)
        self._d_wrr_pos_val = torch.from_numpy(np.ascontiguousarray(vals, dtype=np.float32)).to(self.device)

    def _set_empty_conj_gpu(self) -> None:
        dev = self.device
        self._d_conj_rk_indptr = torch.zeros(self.K + 1, dtype=torch.int32, device=dev)
        self._d_conj_rp = torch.zeros(0, dtype=torch.int32, device=dev)
        self._d_conj_rq = torch.zeros(0, dtype=torch.int32, device=dev)
        self._d_conj_conf = torch.zeros(0, dtype=torch.float32, device=dev)
        self.conj_rules_by_rk = {}
        self.n_conj_rules = 0

    def _set_empty_wrr_neg_gpu(self) -> None:
        dev = self.device
        self.W_RR_neg.fill(0.0)
        self._d_wrr_neg_indptr = torch.zeros(self.K + 1, dtype=torch.int32, device=dev)
        self._d_wrr_neg_rp = torch.zeros(0, dtype=torch.int32, device=dev)
        self._d_wrr_neg_val = torch.zeros(0, dtype=torch.float32, device=dev)
        self.n_excl_pairs = 0

    def _group_extended_pairs_gpu(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Group all extended edges (forward + inverse) by unique directed (h, t) pair on GPU.

        Returns (uniq_h, uniq_t, indptr, rels, single_cnt[K]).
        """
        dev = self.device
        N, M, K = self.N, self.M, self.K
        if len(self._triples_np) == 0:
            z = torch.zeros(0, dtype=torch.int32, device=dev)
            return z, z, torch.zeros(1, dtype=torch.int32, device=dev), z, torch.zeros(K, dtype=torch.int64, device=dev)

        t_arr = torch.from_numpy(self._triples_np).to(dev)
        th = t_arr[:, 0].to(torch.int64)
        tr = t_arr[:, 1].to(torch.int64)
        tt = t_arr[:, 2].to(torch.int64)
        a = torch.cat([th, tt])
        b = torch.cat([tt, th])
        rel = torch.cat([tr, tr + M])
        del t_arr, th, tr, tt

        pair_key = a * N + b
        if N * N * K <= (1 << 62):
            order = torch.argsort(pair_key * K + rel)
        else:
            order = torch.argsort(rel)
            order = order[torch.argsort(pair_key[order], stable=True)]
        s_key = pair_key[order]
        s_rel = rel[order]
        del order, pair_key, rel, a, b

        keep = torch.ones(len(s_key), dtype=torch.bool, device=dev)
        if len(s_key) > 1:
            keep[1:] = (s_key[1:] != s_key[:-1]) | (s_rel[1:] != s_rel[:-1])
        s_key = s_key[keep]
        s_rel = s_rel[keep]
        del keep

        single_cnt = torch.bincount(s_rel, minlength=K).to(torch.int64)

        is_new = torch.ones(len(s_key), dtype=torch.bool, device=dev)
        if len(s_key) > 1:
            is_new[1:] = s_key[1:] != s_key[:-1]
        starts = torch.nonzero(is_new).squeeze(1)
        uniq_keys = s_key[starts]
        uniq_h = (uniq_keys // N).to(torch.int32)
        uniq_t = (uniq_keys % N).to(torch.int32)
        n_pairs = int(starts.numel())
        indptr = torch.empty(n_pairs + 1, dtype=torch.int32, device=dev)
        indptr[:-1] = starts.to(torch.int32)
        indptr[-1] = len(s_rel)
        return uniq_h, uniq_t, indptr, s_rel.to(torch.int32), single_cnt

    # ------------------------------------------------------------------
    # 2a. Parallel Conjunctive Dendritic Rules L_C^AND: r_p & r_q => r_k
    # ------------------------------------------------------------------
    @torch.no_grad()
    def learn_conjunctive_rules(self) -> "EINSRModel":
        """Locally discover synergistic parallel conjunctive rules r_p(h,t) & r_q(h,t) => r_k(h,t)."""
        dev = self.device
        K = self.K
        cfg = self.ei_cfg
        _, _, indptr, s_rel, single_cnt = self._group_extended_pairs_gpu()
        counts = indptr[1:] - indptr[:-1]
        multi_idx = torch.nonzero(counts >= 2).squeeze(1)
        if multi_idx.numel() == 0:
            self._set_empty_conj_gpu()
            return self

        # Gather pairwise co-occurrences (p < q) and triple co-occurrences (p < q, k != p,q)
        # Process grouped by pair multiplicity m (fast vectorized broadcasting on GPU!)
        indptr_np = indptr.cpu().numpy()
        rel_np = s_rel.cpu().numpy()
        single_np = single_cnt.cpu().numpy().astype(np.float64)

        # First compute exact pairwise co-occurrence matrix O[K, K] for all pairs with m >= 2
        pair_mat = torch.zeros((K, K), dtype=torch.int64, device=dev)
        triple_keys_chunks: List[torch.Tensor] = []
        triple_cnts_chunks: List[torch.Tensor] = []

        # Bucket pair indices by m = min(count, conj_max_rels_per_pair)
        max_m = int(cfg.conj_max_rels_per_pair)
        m_all = counts[multi_idx].cpu().numpy()
        idx_all = multi_idx.cpu().numpy()

        # Group indices by exact length m for vectorized tensor slicing
        buckets: Dict[int, List[int]] = {}
        for p_idx, m in zip(idx_all.tolist(), m_all.tolist()):
            m_eff = min(m, max_m)
            buckets.setdefault(m_eff, []).append(p_idx)

        K64 = int(K)
        for m, p_list in buckets.items():
            # Build matrix R of shape [P, m] on GPU
            P = len(p_list)
            rows = np.empty((P, m), dtype=np.int32)
            for row_i, p_idx in enumerate(p_list):
                lo = int(indptr_np[p_idx])
                rows[row_i] = rel_np[lo : lo + m]
            R_t = torch.from_numpy(rows).to(dev, dtype=torch.int64)  # sorted ascending per row

            # All (i < j) pairs in [0..m-1]
            iu, ju = torch.triu_indices(m, m, offset=1, device=dev)
            rp = R_t[:, iu].reshape(-1)
            rq = R_t[:, ju].reshape(-1)
            flat_pq = rp * K64 + rq
            uniq_pq, cnt_pq = torch.unique(flat_pq, return_counts=True)
            up = uniq_pq // K64
            uq = uniq_pq % K64
            pair_mat[up, uq] += cnt_pq
            pair_mat[uq, up] += cnt_pq

            # Triples (p < q, k != p, q) only exist when m >= 3
            if m >= 3:
                # Generate all (i < j, l != i, l != j) indices within [0..m-1]
                # For m <= 32, m*(m-1)*(m-2)/2 <= 14,880 per pair; chunk P to stay within ~32M elements
                n_tri_per_row = (m * (m - 1) // 2) * (m - 2)
                chunk_p = max(1, min(P, 8_000_000 // max(1, n_tri_per_row)))
                # Precompute index triples on device
                ii_l, jj_l, kk_l = [], [], []
                for a_i in range(m):
                    for b_i in range(a_i + 1, m):
                        for c_i in range(m):
                            if c_i != a_i and c_i != b_i:
                                ii_l.append(a_i)
                                jj_l.append(b_i)
                                kk_l.append(c_i)
                ti = torch.tensor(ii_l, dtype=torch.int64, device=dev)
                tj = torch.tensor(jj_l, dtype=torch.int64, device=dev)
                tk = torch.tensor(kk_l, dtype=torch.int64, device=dev)

                for c0 in range(0, P, chunk_p):
                    sub = R_t[c0 : c0 + chunk_p]
                    gp = sub[:, ti].reshape(-1)
                    gq = sub[:, tj].reshape(-1)
                    gk = sub[:, tk].reshape(-1)
                    keys = (gp << 40) | (gq << 20) | gk
                    uk, uc = torch.unique(keys, return_counts=True)
                    triple_keys_chunks.append(uk)
                    triple_cnts_chunks.append(uc)

        if not triple_keys_chunks:
            self._set_empty_conj_gpu()
            return self

        # Aggregate all chunks cleanly on GPU
        all_k = torch.cat(triple_keys_chunks)
        all_c = torch.cat(triple_cnts_chunks)
        if len(triple_keys_chunks) > 1:
            order = torch.argsort(all_k)
            all_k = all_k[order]
            all_c = all_c[order]
            uniq_k, inv = torch.unique_consecutive(all_k, return_inverse=True)
            agg_c = torch.zeros(uniq_k.numel(), dtype=torch.int64, device=dev)
            agg_c.scatter_add_(0, inv, all_c)
            all_k, all_c = uniq_k, agg_c

        # Decode (p, q, k) and evaluate confidence + synergy lift
        p_t = ((all_k >> 40) & 0xFFFFF).to(torch.int64)
        q_t = ((all_k >> 20) & 0xFFFFF).to(torch.int64)
        k_t = (all_k & 0xFFFFF).to(torch.int64)
        sup_t = pair_mat[p_t, q_t]

        mask_sup = sup_t >= int(cfg.conj_min_support)
        if not bool(mask_sup.any().item()):
            self._set_empty_conj_gpu()
            return self

        p_np = p_t[mask_sup].cpu().numpy().astype(np.int32)
        q_np = q_t[mask_sup].cpu().numpy().astype(np.int32)
        k_np = k_t[mask_sup].cpu().numpy().astype(np.int32)
        hits_np = all_c[mask_sup].cpu().numpy().astype(np.float64)
        sup_np = sup_t[mask_sup].cpu().numpy().astype(np.float64)
        pair_np = pair_mat.cpu().numpy().astype(np.float64)

        conf_np = hits_np / (sup_np + float(cfg.conj_laplace))
        p_k_p = pair_np[p_np, k_np] / np.maximum(1.0, single_np[p_np])
        p_k_q = pair_np[q_np, k_np] / np.maximum(1.0, single_np[q_np])
        lift_np = conf_np - np.maximum(p_k_p, p_k_q)

        keep_r = (conf_np >= float(cfg.conj_min_conf)) & (lift_np >= float(cfg.conj_min_lift))
        if not np.any(keep_r):
            self._set_empty_conj_gpu()
            return self

        p_np = p_np[keep_r]
        q_np = q_np[keep_r]
        k_np = k_np[keep_r]
        conf_np = conf_np[keep_r].astype(np.float32)
        lift_np = lift_np[keep_r].astype(np.float32)

        # Group by consequent rk, keep top conj_max_per_rk by (conf * (1 + lift))
        score_rank = conf_np * (1.0 + lift_np)
        order = np.lexsort((score_rank, k_np))
        p_np, q_np, k_np, conf_np, lift_np = p_np[order], q_np[order], k_np[order], conf_np[order], lift_np[order]

        max_per = int(cfg.conj_max_per_rk)
        is_new = np.empty(len(k_np), dtype=bool)
        is_new[0] = True
        is_new[1:] = k_np[1:] != k_np[:-1]
        starts = np.nonzero(is_new)[0]
        ends = np.append(starts[1:], len(k_np))

        rk_counts = np.zeros(K, dtype=np.int32)
        rp_chunks, rq_chunks, cf_chunks = [], [], []
        self.conj_rules_by_rk = {}
        total_rules = 0
        for s, e in zip(starts.tolist(), ends.tolist()):
            if e - s > max_per:
                s = e - max_per
            rk = int(k_np[s])
            rp_s = np.ascontiguousarray(p_np[s:e], dtype=np.int32)
            rq_s = np.ascontiguousarray(q_np[s:e], dtype=np.int32)
            cf_s = np.ascontiguousarray(conf_np[s:e], dtype=np.float32)
            lf_s = np.ascontiguousarray(lift_np[s:e], dtype=np.float32)
            self.conj_rules_by_rk[rk] = (rp_s, rq_s, cf_s, lf_s)
            rk_counts[rk] = len(rp_s)
            rp_chunks.append(rp_s)
            rq_chunks.append(rq_s)
            cf_chunks.append(cf_s)
            total_rules += len(rp_s)

        rk_indptr = np.zeros(K + 1, dtype=np.int32)
        np.cumsum(rk_counts, out=rk_indptr[1:])
        self._d_conj_rk_indptr = torch.from_numpy(rk_indptr).to(dev)
        self._d_conj_rp = torch.from_numpy(np.concatenate(rp_chunks)).to(dev)
        self._d_conj_rq = torch.from_numpy(np.concatenate(rq_chunks)).to(dev)
        self._d_conj_conf = torch.from_numpy(np.concatenate(cf_chunks)).to(dev)
        self.n_conj_rules = total_rules
        return self

    # ------------------------------------------------------------------
    # 2b. Anti-Hebbian Mutual-Exclusion Interneurons W_RR^-
    # ------------------------------------------------------------------
    @torch.no_grad()
    def learn_inhibitory_wrr(self, *, max_ratio: Optional[float] = None) -> "EINSRModel":
        """Learn anti-Hebbian mutual exclusion W_RR^-(rp, rk) on type-eligible (h, t) pairs."""
        dev = self.device
        N, M, K = self.N, self.M, self.K
        cfg = self.ei_cfg
        eff_max_ratio = float(cfg.excl_max_ratio if max_ratio is None else max_ratio)
        strict_mode = (eff_max_ratio <= 0.05)
        if len(self._triples_np) == 0:
            self._set_empty_wrr_neg_gpu()
            return self

        uniq_h, uniq_t, indptr, s_rel, single_cnt = self._group_extended_pairs_gpu()
        n_pairs = int(uniq_h.numel())
        if n_pairs == 0:
            self._set_empty_wrr_neg_gpu()
            return self

        # Exact pairwise co-occurrence O[p, k]
        O_pk = torch.zeros((K, K), dtype=torch.float32, device=dev)
        counts = indptr[1:] - indptr[:-1]
        multi_idx = torch.nonzero(counts >= 2).squeeze(1)
        if multi_idx.numel() > 0:
            indptr_np = indptr.cpu().numpy()
            rel_np = s_rel.cpu().numpy()
            m_all = counts[multi_idx].cpu().numpy()
            idx_all = multi_idx.cpu().numpy()
            buckets: Dict[int, List[int]] = {}
            for p_idx, m in zip(idx_all.tolist(), m_all.tolist()):
                buckets.setdefault(min(m, 64), []).append(p_idx)
            for m, p_list in buckets.items():
                rows = np.empty((len(p_list), m), dtype=np.int32)
                for ri, p_idx in enumerate(p_list):
                    lo = int(indptr_np[p_idx])
                    rows[ri] = rel_np[lo : lo + m]
                R_t = torch.from_numpy(rows).to(dev, dtype=torch.int64)
                iu, ju = torch.triu_indices(m, m, offset=1, device=dev)
                rp = R_t[:, iu].reshape(-1)
                rq = R_t[:, ju].reshape(-1)
                uniq_pq, cnt_pq = torch.unique(rp * K + rq, return_counts=True)
                up = uniq_pq // K
                uq = uniq_pq % K
                c_f = cnt_pq.to(torch.float32)
                O_pk[up, uq] += c_f
                O_pk[uq, up] += c_f

        # Build exact domain & range binary masks when N * K <= 128M (covers all 8 KGs)
        t_arr = torch.from_numpy(self._triples_np).to(dev, dtype=torch.int64)
        eh = torch.cat([t_arr[:, 0], t_arr[:, 2]])
        et = torch.cat([t_arr[:, 2], t_arr[:, 0]])
        er = torch.cat([t_arr[:, 1], t_arr[:, 1] + M])
        del t_arr

        if N * K <= 128_000_000:
            dom_mask = torch.zeros((N, K), dtype=torch.bool, device=dev)
            rng_mask = torch.zeros((N, K), dtype=torch.bool, device=dev)
            dom_mask[eh, er] = True
            rng_mask[et, er] = True

            # Type-eligible pair counts:
            # E_any[k] = |{(h, t) in unique_pairs : h in Dom(k) and t in Rng(k)}|
            E_any = torch.zeros(K, dtype=torch.float32, device=dev)
            chunk = max(1024, min(32768, 32_000_000 // max(1, K)))
            uh64 = uniq_h.to(torch.int64)
            ut64 = uniq_t.to(torch.int64)
            for c0 in range(0, n_pairs, chunk):
                elig = (dom_mask[uh64[c0 : c0 + chunk]] & rng_mask[ut64[c0 : c0 + chunk]]).to(torch.float32)
                E_any += elig.sum(dim=0)

            # E_pk[p, k] = |{(h, r_p, t) : h in Dom(k) and t in Rng(k)}|
            E_pk = torch.zeros((K, K), dtype=torch.float32, device=dev)
            n_edges = int(eh.numel())
            for c0 in range(0, n_edges, chunk):
                elig = (dom_mask[eh[c0 : c0 + chunk]] & rng_mask[et[c0 : c0 + chunk]]).to(torch.float32)
                E_pk.index_add_(0, er[c0 : c0 + chunk], elig)
            del dom_mask, rng_mask
        else:
            # Scalable fallback for ultra-massive graphs using domain/range prototype overlap
            assert self._d_mu_head is not None and self._d_mu_tail is not None
            dom_ov = torch.clamp(self._d_mu_head @ self._d_mu_head.t(), min=0.0)
            rng_ov = torch.clamp(self._d_mu_tail @ self._d_mu_tail.t(), min=0.0)
            sc = single_cnt.to(torch.float32)
            E_pk = sc[:, None] * (dom_ov * rng_ov)
            E_any = torch.full((K,), float(n_pairs), dtype=torch.float32, device=dev)

        bar_p = single_cnt.to(torch.float32) / torch.clamp(E_any, min=1.0)
        mu_pk = E_pk * bar_p[None, :]  # expected co-occurrences under independence on eligible pairs
        ratio = O_pk / torch.clamp(mu_pk, min=1e-9)

        tau_e = float(cfg.excl_min_expected)
        # Rule 1: Exact eligible-pair negative correlation (anti-Hebbian depression)
        w_stat = torch.clamp(1.0 - ratio, min=0.0) * (1.0 - torch.exp(-mu_pk / max(1e-6, tau_e)))
        valid_stat = (mu_pk >= tau_e) & (ratio <= eff_max_ratio) & (w_stat >= float(cfg.excl_min_weight))
        w_neg = torch.where(valid_stat, w_stat, torch.zeros_like(w_stat))

        # Rule 2: Structural antisymmetry (r vs r^-1 on same-type hierarchies, e.g. hypernym, parent_of)
        sc_f = single_cnt.to(torch.float32)
        if self._d_mu_head is not None and self._d_mu_tail is not None:
            ht_sim = (self._d_mu_head * self._d_mu_tail).sum(dim=1).clamp(min=0.0)
        else:
            ht_sim = torch.ones(K, dtype=torch.float32, device=dev)
        asym_tol = 0.01 if strict_mode else min(0.15, eff_max_ratio)
        for r in range(M):
            r_inv = r + M
            cnt_r = float(sc_f[r].item())
            o_sym = float(O_pk[r, r_inv].item())
            if cnt_r >= max(5.0, tau_e * 2.0) and (o_sym / cnt_r) <= asym_tol and float(ht_sim[r].item()) >= 0.25:
                w_asym = float((1.0 - o_sym / cnt_r) * (1.0 - math.exp(-cnt_r / max(1.0, tau_e * 2.0))))
                if w_asym > float(w_neg[r, r_inv].item()):
                    w_neg[r, r_inv] = w_asym
                if w_asym > float(w_neg[r_inv, r].item()):
                    w_neg[r_inv, r] = w_asym

        # Rule 3: Shared-super-relation partition exclusion (e.g. male_parent & female_parent both imply parent)
        cond_sup = O_pk / torch.clamp(sc_f[:, None], min=1.0)
        cond_sup.fill_diagonal_(0.0)
        is_sub = cond_sup >= 0.50  # [K, K]: p => s
        shared_super = (is_sub.to(torch.float32) @ is_sub.to(torch.float32).t()) > 0.0  # [K, K]
        min_cnt_pk = torch.minimum(sc_f[:, None], sc_f[None, :])
        part_ratio = O_pk / torch.clamp(min_cnt_pk, min=1.0)
        part_tol = 0.02 if strict_mode else eff_max_ratio
        valid_part = shared_super & (min_cnt_pk >= max(3.0, tau_e)) & (part_ratio <= part_tol)
        valid_part.fill_diagonal_(False)
        w_part = torch.clamp(1.0 - part_ratio, min=0.0) * (1.0 - torch.exp(-min_cnt_pk / max(1.0, tau_e)))
        w_neg = torch.where(valid_part, torch.maximum(w_neg, w_part), w_neg)

        w_neg.fill_diagonal_(0.0)
        # Never inhibit a positively correlated excitatory W_RR+ pair!
        pos_ratio = O_pk / torch.clamp(min_cnt_pk, min=1.0)
        w_pos_raw = torch.from_numpy((self.base.W_RR > max(1e-6, float(self.nsr_cfg.T_thresh)))).to(dev)
        w_pos_mask = w_pos_raw if strict_mode else (w_pos_raw & (pos_ratio > max(0.20, eff_max_ratio)))
        w_neg = torch.where(w_pos_mask, torch.zeros_like(w_neg), w_neg)
        w_neg = torch.where(w_neg >= float(cfg.excl_min_weight), w_neg, torch.zeros_like(w_neg))
        self.W_RR_neg = w_neg.cpu().numpy().astype(np.float32)

        # Pack columns rk into CSR: for query rk, list mutually exclusive rp with W_RR_neg[rp, rk] > 0
        cols, rows = np.nonzero(self.W_RR_neg.T > 0.0)
        vals = self.W_RR_neg[rows, cols].astype(np.float32, copy=False)
        cnts = np.bincount(cols, minlength=K).astype(np.int32)
        neg_indptr = np.zeros(K + 1, dtype=np.int32)
        np.cumsum(cnts, out=neg_indptr[1:])

        self._d_wrr_neg_indptr = torch.from_numpy(neg_indptr).to(dev)
        self._d_wrr_neg_rp = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.int32)).to(dev)
        self._d_wrr_neg_val = torch.from_numpy(np.ascontiguousarray(vals, dtype=np.float32)).to(dev)
        self.n_excl_pairs = int(len(rows))
        return self

    # ------------------------------------------------------------------
    # 2c. Top-Down Range/Domain Profiles L_I^range & L_I^domain
    # ------------------------------------------------------------------
    @torch.no_grad()
    def learn_range_profiles(self) -> "EINSRModel":
        """Compute local W_{Z<->R} entity relational signatures and relation tail/head prototypes."""
        dev = self.device
        N, M, K = self.N, self.M, self.K
        if len(self._triples_np) == 0:
            self._d_mu_tail = torch.zeros((K, K), dtype=torch.float32, device=dev)
            self._d_mu_head = torch.zeros((K, K), dtype=torch.float32, device=dev)
            self._d_range_spec = torch.zeros(K, dtype=torch.float32, device=dev)
            self._d_ent_deg_sqrt = torch.ones(N, dtype=torch.float32, device=dev)
            return self

        t_arr = torch.from_numpy(self._triples_np).to(dev, dtype=torch.int64)
        eh = torch.cat([t_arr[:, 0], t_arr[:, 2]])
        et = torch.cat([t_arr[:, 2], t_arr[:, 0]])
        er = torch.cat([t_arr[:, 1], t_arr[:, 1] + M])
        del t_arr

        # Entity total outgoing extended degree (for CA3 resonance)
        ent_deg = torch.bincount(eh, minlength=N).to(torch.float32)
        self._d_ent_deg_sqrt = torch.sqrt(torch.clamp(ent_deg, min=1.0))

        # Sparse entity-relation incidence counts (e, r) -> cnt
        er_key = eh * K + er
        uniq_er, cnt_er = torch.unique(er_key, return_counts=True)
        ue = (uniq_er // K).to(torch.int64)
        ur = (uniq_er % K).to(torch.int64)
        log_v = torch.log1p(cnt_er.to(torch.float32))

        # Row L2 norms per entity
        sq_sum = torch.zeros(N, dtype=torch.float32, device=dev)
        sq_sum.scatter_add_(0, ue, log_v * log_v)
        inv_norm = torch.rsqrt(torch.clamp(sq_sum, min=1e-12))
        norm_v = log_v * inv_norm[ue]

        # Build CSR for exact LOO audit and large-graph fallback
        e_counts = torch.bincount(ue, minlength=N).to(torch.int32)
        u_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
        torch.cumsum(e_counts, dim=0, out=u_indptr[1:])
        self._d_U_csr_indptr = u_indptr
        self._d_U_csr_cols = ur.to(torch.int32)
        self._d_U_csr_vals = norm_v
        self._d_U_cnt_csr_vals = cnt_er.to(torch.float32)

        # Compact float16 dense table when <= 256 MB (all 8 real benchmarks fit easily!)
        if N * K * 2 <= 256_000_000:
            U_f16 = torch.zeros((N, K), dtype=torch.float16, device=dev)
            U_f16[ue, ur] = norm_v.to(torch.float16)
            self._d_U_norm_f16 = U_f16
        else:
            self._d_U_norm_f16 = None

        # Hebbian prototype accumulation:
        # mu_tail[r] = normalize(sum_{(h, r, t)} U_norm[t])
        # mu_head[r] = normalize(sum_{(h, r, t)} U_norm[h])
        mu_tail = torch.zeros((K, K), dtype=torch.float32, device=dev)
        mu_head = torch.zeros((K, K), dtype=torch.float32, device=dev)
        if self._d_U_norm_f16 is not None:
            chunk = max(1024, min(32768, 32_000_000 // max(1, K)))
            n_edges = int(eh.numel())
            for c0 in range(0, n_edges, chunk):
                c1 = min(n_edges, c0 + chunk)
                r_c = er[c0:c1]
                mu_tail.index_add_(0, r_c, self._d_U_norm_f16[et[c0:c1]].to(torch.float32))
                mu_head.index_add_(0, r_c, self._d_U_norm_f16[eh[c0:c1]].to(torch.float32))
        else:
            # Scalable chunked fallback when dense [N, K] float16 exceeds 256 MB
            U_sp = torch.sparse_coo_tensor(torch.stack([ue, ur]), norm_v, size=(N, K), device=dev).coalesce()
            idx_t = torch.stack([er, et])
            val_o = torch.ones(er.numel(), dtype=torch.float32, device=dev)
            E_t = torch.sparse_coo_tensor(idx_t, val_o, size=(K, N), device=dev).coalesce()
            idx_h = torch.stack([er, eh])
            E_h = torch.sparse_coo_tensor(idx_h, val_o, size=(K, N), device=dev).coalesce()
            # Materialize small column chunks of U_sp -> dense [N, C] and multiply by E_t/E_h
            col_chunk = max(16, min(K, 32_000_000 // max(1, N)))
            for k0 in range(0, K, col_chunk):
                k1 = min(K, k0 + col_chunk)
                mask_c = (ur >= k0) & (ur < k1)
                U_blk = torch.zeros((N, k1 - k0), dtype=torch.float32, device=dev)
                U_blk[ue[mask_c], ur[mask_c] - k0] = norm_v[mask_c]
                mu_tail[:, k0:k1] = torch.sparse.mm(E_t, U_blk)
                mu_head[:, k0:k1] = torch.sparse.mm(E_h, U_blk)

        mu_tail = mu_tail / torch.clamp(mu_tail.norm(dim=1, keepdim=True), min=1e-12)
        mu_head = mu_head / torch.clamp(mu_head.norm(dim=1, keepdim=True), min=1e-12)
        self._d_mu_tail = mu_tail
        self._d_mu_head = mu_head

        # Adaptive type specificity per relation:
        # Compare positive tails' mean cosine similarity to random background entities' mean cosine!
        rng = np.random.default_rng(42)
        n_bg = min(N, 4096)
        bg_ids = torch.from_numpy(rng.choice(N, size=n_bg, replace=False).astype(np.int64)).to(dev)
        if self._d_U_norm_f16 is not None:
            bg_U = self._d_U_norm_f16[bg_ids].to(torch.float32)  # [n_bg, K]
            bg_mean = (bg_U @ mu_tail.t()).clamp(min=0.0).mean(dim=0)  # [K]
            # Sample up to 65536 edges to estimate positive mean cosine
            n_edges = int(er.numel())
            if n_edges > 65536:
                e_sub = torch.from_numpy(rng.choice(n_edges, size=65536, replace=False).astype(np.int64)).to(dev)
                er_s, et_s = er[e_sub], et[e_sub]
            else:
                er_s, et_s = er, et
            pos_cos = (self._d_U_norm_f16[et_s].to(torch.float32) * mu_tail[er_s]).sum(dim=1).clamp(min=0.0)
            pos_sum = torch.zeros(K, dtype=torch.float32, device=dev)
            pos_cnt = torch.zeros(K, dtype=torch.float32, device=dev)
            pos_sum.scatter_add_(0, er_s, pos_cos)
            pos_cnt.scatter_add_(0, er_s, torch.ones_like(pos_cos))
            pos_mean = pos_sum / torch.clamp(pos_cnt, min=1.0)
            spec = torch.clamp((pos_mean - bg_mean) / torch.clamp(pos_mean, min=1e-6), 0.0, 1.0)
            self._d_range_spec = spec
        else:
            self._d_range_spec = torch.ones(K, dtype=torch.float32, device=dev)
        return self

    @torch.no_grad()
    def _compute_range_gate_gpu(
        self,
        cand_b: torch.Tensor,
        cand_e: torch.Tensor,
        d_q_r: torch.Tensor,
        *,
        range_lambda: float,
        range_gamma: float,
    ) -> torch.Tensor:
        """Compute somatic range compatibility gate g_range(cand_e | q_r[cand_b]) on GPU."""
        if cand_e.numel() == 0 or range_lambda <= 0.0 or self._d_mu_tail is None:
            return torch.ones(cand_e.numel(), dtype=torch.float32, device=self.device)
        dev = self.device
        rk_per = d_q_r[cand_b.to(torch.int64)].to(torch.int64)
        e_per = cand_e.to(torch.int64)

        if self._d_U_norm_f16 is not None:
            # Chunked dot product to keep peak memory small even on huge candidate batches
            M_cand = int(e_per.numel())
            sim = torch.empty(M_cand, dtype=torch.float32, device=dev)
            chunk = max(4096, min(131072, 32_000_000 // max(1, self.K)))
            mu_f16 = self._d_mu_tail.to(torch.float16)
            for c0 in range(0, M_cand, chunk):
                c1 = min(M_cand, c0 + chunk)
                u_c = self._d_U_norm_f16[e_per[c0:c1]].to(torch.float32)
                m_c = mu_f16[rk_per[c0:c1]].to(torch.float32)
                sim[c0:c1] = (u_c * m_c).sum(dim=1).clamp(min=0.0, max=1.0)
        else:
            sim = torch.ones(e_per.numel(), dtype=torch.float32, device=dev)

        if range_gamma != 1.0:
            sim = torch.pow(sim, float(range_gamma))

        if self.ei_cfg.range_adaptive_specificity and self._d_range_spec is not None:
            lam = float(range_lambda) * self._d_range_spec[rk_per]
        else:
            lam = torch.full_like(sim, float(range_lambda))
        return (1.0 - lam) + lam * sim

    # ------------------------------------------------------------------
    # 3. GPU Batched E/I Biophysical Dendritic Query Execution
    # ------------------------------------------------------------------
    def _get_arenas(self, B: int, ht_cap: int):
        ht_cap = _next_pow2(int(ht_cap))
        dev = self.device
        if self._arena_scratch is None or self._arena_scratch[0] < B or self._arena_scratch[1] != ht_cap:
            cap_tot = B * ht_cap
            a_keys = torch.full((B, ht_cap), -1, dtype=torch.int32, device=dev)
            a_vals = torch.zeros((B, ht_cap), dtype=torch.float32, device=dev)
            b_keys = torch.full((B, ht_cap), -1, dtype=torch.int32, device=dev)
            b_vals = torch.zeros((B, ht_cap), dtype=torch.float32, device=dev)
            out_b = torch.empty(cap_tot, dtype=torch.int32, device=dev)
            out_e = torch.empty(cap_tot, dtype=torch.int32, device=dev)
            out_v = torch.empty(cap_tot, dtype=torch.float32, device=dev)
            out_cnt = torch.zeros(1, dtype=torch.int32, device=dev)
            self._arena_scratch = (B, ht_cap, a_keys, a_vals, b_keys, b_vals, out_b, out_e, out_v, out_cnt)
        _, _, a_keys, a_vals, b_keys, b_vals, out_b, out_e, out_v, out_cnt = self._arena_scratch
        return ht_cap, a_keys[:B], a_vals[:B], b_keys[:B], b_vals[:B], out_b, out_e, out_v, out_cnt

    def _compact_arena(
        self,
        B: int,
        ht_cap: int,
        keys: torch.Tensor,
        vals: torch.Tensor,
        out_b: torch.Tensor,
        out_e: torch.Tensor,
        out_v: torch.Tensor,
        out_cnt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lib = _get_ei_lib()
        out_cnt.zero_()
        rc = lib.launch_ei_compact_arena(
            B, ht_cap,
            keys.data_ptr(), vals.data_ptr(),
            out_b.data_ptr(), out_e.data_ptr(), out_v.data_ptr(), out_cnt.data_ptr(),
        )
        if rc != 0:
            keys.fill_(-1)
            vals.zero_()
            raise RuntimeError(f"launch_ei_compact_arena failed: {rc}")
        n = int(out_cnt.item())
        if n == 0:
            dev = self.device
            return (
                torch.zeros(0, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.float32, device=dev),
            )
        return out_b[:n].clone(), out_e[:n].clone(), out_v[:n].clone()

    @staticmethod
    def _compartment_divisive_norm(
        rb: torch.Tensor,
        rv: torch.Tensor,
        B: int,
        sigma: float,
        use_norm: bool,
    ) -> torch.Tensor:
        """Apply Carandini-Heeger per-query divisive normalization: v / (sigma + max_t v)."""
        if rb.numel() == 0 or not use_norm:
            return rv
        dev = rv.device
        row_max = torch.zeros(B, dtype=torch.float32, device=dev)
        row_max.scatter_reduce_(0, rb.to(torch.int64), rv, reduce="amax", include_self=True)
        return rv / (float(sigma) + row_max[rb.to(torch.int64)])

    @torch.no_grad()
    def query_batch_ei_tensors_gpu(
        self,
        h_list: Sequence[int] | torch.Tensor,
        r_list: Sequence[int] | torch.Tensor,
        *,
        cfg: Optional[EIFOLConfig] = None,
        include_direct_self: bool = False,
        max_hop: Optional[int] = None,
        top_rules_fraction: float = 1.0,
        ht_cap: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-GPU batched EI-NSR inference returning CSR (indptr, entities, scores[float64]).

        Combines:
          1. 1-hop Excitatory Noisy-OR (W_RR+)
          2. Parallel Conjunctive Dendritic Rules (L_C^AND)
          3. 2-hop WTA-verified Compositional Rules (per-rule saturation + hub divisive Noisy-OR)
          4. 3..max_hop WTA-verified Compositional Rules (hop divisive Noisy-OR)
          5. Optional CA3 Structural Resonance (when w_ca3 > 0)
          6. Top-Down Somatic Range/Type Gating (L_I^range)
          7. Anti-Hebbian Mutual-Exclusion Shunting Inhibition (W_RR^-)
        """
        c = self.ei_cfg if cfg is None else cfg
        dev = self.device
        lib = _get_ei_lib()

        d_q_h = h_list.to(device=dev, dtype=torch.int32).contiguous() if isinstance(h_list, torch.Tensor) else torch.tensor(h_list, dtype=torch.int32, device=dev)
        d_q_r = r_list.to(device=dev, dtype=torch.int32).contiguous() if isinstance(r_list, torch.Tensor) else torch.tensor(r_list, dtype=torch.int32, device=dev)
        B = int(d_q_h.numel())
        if B == 0 or self.base._d_erz_ent_rel_indptr is None:
            return (
                torch.zeros(B + 1, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.float64, device=dev),
            )

        cap = _next_pow2(int(c.ht_cap if ht_cap is None else ht_cap))
        cap, a_keys, a_vals, b_keys, b_vals, out_b, out_e, out_v, out_cnt = self._get_arenas(B, cap)

        er_ip = self.base._d_erz_ent_rel_indptr.data_ptr()
        er_id = self.base._d_erz_ent_rel_ids.data_ptr()
        er_tip = self.base._d_erz_ent_rel_tgt_indptr.data_ptr()
        er_tg = self.base._d_erz_ent_rel_tgts.data_ptr()

        exc_b_parts: List[torch.Tensor] = []
        exc_e_parts: List[torch.Tensor] = []
        exc_v_parts: List[torch.Tensor] = []

        # --- Compartment 1: 1-hop Excitatory Noisy-OR (W_RR+) & Anti-Hebbian Exclusion (W_RR-) ---
        run_1hop = (c.w_1hop > 0.0) or include_direct_self
        run_inh = c.enable_anti_hebbian and c.excl_strength_lambda > 0.0 and self.n_excl_pairs > 0
        if run_1hop or run_inh:
            rc = lib.launch_ei_query_1hop_shunting(
                B, cap,
                d_q_h.data_ptr(), d_q_r.data_ptr(),
                1 if include_direct_self else 0, 1.0,
                float(c.beta_1hop), float(c.deg_gamma), float(c.deg_rho_1hop),
                self._d_wrr_pos_indptr.data_ptr() if (run_1hop and self._d_wrr_pos_indptr is not None) else 0,
                self._d_wrr_pos_rp.data_ptr() if (run_1hop and self._d_wrr_pos_rp is not None) else 0,
                self._d_wrr_pos_val.data_ptr() if (run_1hop and self._d_wrr_pos_val is not None) else 0,
                self._d_wrr_neg_indptr.data_ptr() if run_inh else 0,
                self._d_wrr_neg_rp.data_ptr() if run_inh else 0,
                self._d_wrr_neg_val.data_ptr() if run_inh else 0,
                er_ip, er_id, er_tip, er_tg,
                a_keys.data_ptr() if run_1hop else 0,
                a_vals.data_ptr() if run_1hop else 0,
                b_keys.data_ptr() if run_inh else 0,
                b_vals.data_ptr() if run_inh else 0,
            )
            if rc != 0:
                a_keys.fill_(-1); a_vals.zero_(); b_keys.fill_(-1); b_vals.zero_()
                raise RuntimeError(f"launch_ei_query_1hop_shunting failed: {rc}")
            if run_1hop:
                rb, re, rv = self._compact_arena(B, cap, a_keys, a_vals, out_b, out_e, out_v, out_cnt)
                if rb.numel() > 0:
                    rv = self._compartment_divisive_norm(rb, rv, B, c.sigma_1hop, c.use_compartment_norm)
                    exc_b_parts.append(rb)
                    exc_e_parts.append(re)
                    exc_v_parts.append(rv * float(c.w_1hop))
            if run_inh:
                inh_b, inh_e, inh_v = self._compact_arena(B, cap, b_keys, b_vals, out_b, out_e, out_v, out_cnt)
            else:
                inh_b = torch.zeros(0, dtype=torch.int32, device=dev)
                inh_e = torch.zeros(0, dtype=torch.int32, device=dev)
                inh_v = torch.zeros(0, dtype=torch.float32, device=dev)
        else:
            inh_b = torch.zeros(0, dtype=torch.int32, device=dev)
            inh_e = torch.zeros(0, dtype=torch.int32, device=dev)
            inh_v = torch.zeros(0, dtype=torch.float32, device=dev)

        # --- Compartment 2: Parallel Conjunctive Dendritic Rules L_C^AND ---
        if c.enable_conjunctive and c.w_conj > 0.0 and self.n_conj_rules > 0:
            rc = lib.launch_ei_query_conjunctive(
                B, cap,
                d_q_h.data_ptr(), d_q_r.data_ptr(),
                float(c.beta_conj),
                self._d_conj_rk_indptr.data_ptr(),
                self._d_conj_rp.data_ptr(),
                self._d_conj_rq.data_ptr(),
                self._d_conj_conf.data_ptr(),
                er_ip, er_id, er_tip, er_tg,
                a_keys.data_ptr(), a_vals.data_ptr(),
            )
            if rc != 0:
                a_keys.fill_(-1); a_vals.zero_()
                raise RuntimeError(f"launch_ei_query_conjunctive failed: {rc}")
            rb, re, rv = self._compact_arena(B, cap, a_keys, a_vals, out_b, out_e, out_v, out_cnt)
            if rb.numel() > 0:
                rv = self._compartment_divisive_norm(rb, rv, B, c.sigma_conj, c.use_compartment_norm)
                exc_b_parts.append(rb)
                exc_e_parts.append(re)
                exc_v_parts.append(rv * float(c.w_conj))

        # --- Compartment 3: 2-Hop WTA-Verified Shunting + Hub Divisive Norm ---
        if c.w_2hop > 0.0:
            self.base._ensure_wta_verified_csr_gpu(top_rules_fraction)
            if self.base._d_wta_ri is not None and self.base._d_wta_ri.numel() > 0:
                rc = lib.launch_ei_query_2hop_shunting(
                    B, cap,
                    d_q_h.data_ptr(), d_q_r.data_ptr(),
                    float(top_rules_fraction), float(c.beta_2hop),
                    float(c.deg_gamma), float(c.deg_rho_2hop_1), float(c.deg_rho_2hop_2),
                    int(c.per_rule_sat_mode), float(c.mm_kappa),
                    self.base._d_wta_rk_indptr.data_ptr(),
                    self.base._d_wta_ri.data_ptr(),
                    self.base._d_wta_rj.data_ptr(),
                    self.base._d_wta_conf.data_ptr(),
                    er_ip, er_id, er_tip, er_tg,
                    a_keys.data_ptr(), a_vals.data_ptr(),
                )
                if rc != 0:
                    a_keys.fill_(-1); a_vals.zero_()
                    raise RuntimeError(f"launch_ei_query_2hop_shunting failed: {rc}")
                rb, re, rv = self._compact_arena(B, cap, a_keys, a_vals, out_b, out_e, out_v, out_cnt)
                if rb.numel() > 0:
                    rv = self._compartment_divisive_norm(rb, rv, B, c.sigma_2hop, c.use_compartment_norm)
                    exc_b_parts.append(rb)
                    exc_e_parts.append(re)
                    exc_v_parts.append(rv * float(c.w_2hop))

        # --- Compartment 4: 3..max_hop WTA-Verified Shunting + Hop Divisive Norm ---
        eff_max_hop = max(2, int(self.nsr_cfg.C_max_hop if max_hop is None else max_hop))
        if c.w_3hop > 0.0 and eff_max_hop >= 3 and self.base._multihop_rules_by_rk:
            ran_mh = False
            for L in range(3, eff_max_hop + 1):
                pack_gpu = self.base._ensure_wta_multihop_csr_gpu(L, top_rules_fraction)
                if pack_gpu is None or pack_gpu[2].numel() == 0:
                    continue
                d_rk_ip, d_body_flat, d_sc_cf = pack_gpu
                rc = lib.launch_ei_query_lhop_shunting(
                    B, L, cap,
                    d_q_h.data_ptr(), d_q_r.data_ptr(),
                    float(c.beta_3hop), float(c.deg_gamma), float(c.deg_rho_3hop),
                    d_rk_ip.data_ptr(), d_body_flat.data_ptr(), d_sc_cf.data_ptr(),
                    er_ip, er_id, er_tip, er_tg,
                    a_keys.data_ptr(), a_vals.data_ptr(),
                )
                if rc != 0:
                    a_keys.fill_(-1); a_vals.zero_()
                    raise RuntimeError(f"launch_ei_query_lhop_shunting (L={L}) failed: {rc}")
                ran_mh = True
            if ran_mh:
                rb, re, rv = self._compact_arena(B, cap, a_keys, a_vals, out_b, out_e, out_v, out_cnt)
                if rb.numel() > 0:
                    rv = self._compartment_divisive_norm(rb, rv, B, c.sigma_3hop, c.use_compartment_norm)
                    exc_b_parts.append(rb)
                    exc_e_parts.append(re)
                    exc_v_parts.append(rv * float(c.w_3hop))

        # --- Compartment 5 (Optional Ablated): CA3 Structural Resonance ---
        if c.w_ca3 > 0.0 and self._d_ent_deg_sqrt is not None:
            rc = lib.launch_ei_query_ca3_resonance(
                B, self.M, cap, int(c.ca3_max_fanout),
                d_q_h.data_ptr(), d_q_r.data_ptr(),
                self._d_ent_deg_sqrt.data_ptr(),
                er_ip, er_id, er_tip, er_tg,
                a_keys.data_ptr(), a_vals.data_ptr(),
            )
            if rc != 0:
                a_keys.fill_(-1); a_vals.zero_()
                raise RuntimeError(f"launch_ei_query_ca3_resonance failed: {rc}")
            rb, re, rv = self._compact_arena(B, cap, a_keys, a_vals, out_b, out_e, out_v, out_cnt)
            if rb.numel() > 0:
                rv = self._compartment_divisive_norm(rb, rv, B, c.sigma_ca3, c.use_compartment_norm)
                exc_b_parts.append(rb)
                exc_e_parts.append(re)
                exc_v_parts.append(rv * float(c.w_ca3))

        if not exc_b_parts:
            return (
                torch.zeros(B + 1, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.int32, device=dev),
                torch.zeros(0, dtype=torch.float64, device=dev),
            )

        # --- Somatic Summation across Excitatory Compartments ---
        all_b = torch.cat(exc_b_parts)
        all_e = torch.cat(exc_e_parts)
        all_v = torch.cat(exc_v_parts)
        key = (all_b.to(torch.int64) << 32) | all_e.to(torch.int64)
        ord_k = torch.argsort(key)
        sk = key[ord_k]
        sv = all_v[ord_k]
        uniq_k, inv = torch.unique_consecutive(sk, return_inverse=True)
        agg_v = torch.zeros(uniq_k.numel(), dtype=torch.float32, device=dev)
        agg_v.scatter_add_(0, inv, sv)
        sb = (uniq_k >> 32).to(torch.int32)
        se = (uniq_k & 0xFFFFFFFF).to(torch.int32)

        # --- Top-Down Somatic Range/Type Gating (L_I^range) ---
        if c.enable_range_gate and c.range_lambda > 0.0:
            g_range = self._compute_range_gate_gpu(
                sb, se, d_q_r,
                range_lambda=float(c.range_lambda),
                range_gamma=float(c.range_gamma),
            )
            agg_v = agg_v * g_range

        # --- Anti-Hebbian GABAergic Mutual-Exclusion Shunting Inhibition (W_RR^-) ---
        if inh_b.numel() > 0 and c.excl_strength_lambda > 0.0:
            inh_key = (inh_b.to(torch.int64) << 32) | inh_e.to(torch.int64)
            inh_ord = torch.argsort(inh_key)
            inh_key = inh_key[inh_ord]
            inh_val = inh_v[inh_ord]
            # Searchsorted match against sorted uniq_k
            pos = torch.searchsorted(inh_key, uniq_k)
            pos_safe = torch.clamp(pos, max=inh_key.numel() - 1)
            matched = (pos < inh_key.numel()) & (inh_key[pos_safe] == uniq_k)
            if bool(matched.any().item()):
                inh_pen = torch.where(matched, inh_val[pos_safe], torch.zeros_like(agg_v))
                agg_v = agg_v / (1.0 + float(c.excl_strength_lambda) * inh_pen)

        indptr = torch.zeros(B + 1, dtype=torch.int32, device=dev)
        torch.cumsum(torch.bincount(sb.to(torch.int64), minlength=B).to(torch.int32), dim=0, out=indptr[1:])
        return indptr, se.contiguous(), agg_v.to(torch.float64).contiguous()

    # ------------------------------------------------------------------
    # 4. Exact Filtered Link-Prediction Evaluation (GPU avg-tie & Paper tie)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_filtered_gpu(
        self,
        test_triples: np.ndarray | Sequence[Triple],
        all_true: Mapping[Tuple[int, int], Iterable[int]],
        *,
        cfg: Optional[EIFOLConfig] = None,
        batch_size: int = 256,
        max_hop: Optional[int] = None,
        top_rules_fraction: float = 1.0,
        ht_cap: Optional[int] = None,
        paper_tie_seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Exact filtered link prediction on GPU (both avg-tie and optional paper Uniform(0,1e-6) tie)."""
        te = np.ascontiguousarray(test_triples, dtype=np.int32)
        n_test = int(len(te))
        if n_test == 0:
            return {"MR": 0.0, "MRR": 0.0, "Hits@1": 0.0, "Hits@3": 0.0, "Hits@10": 0.0, "TargetCov": 0.0, "n_eval": 0, "eval_sec": 0.0}

        filt_counts = np.zeros(n_test, dtype=np.int32)
        filt_chunks: List[np.ndarray] = []
        cached_sorted: Dict[Tuple[int, int], np.ndarray] = {}
        for i, (h, r) in enumerate(zip(te[:, 0].tolist(), te[:, 1].tolist())):
            key = (h, r)
            arr_f = cached_sorted.get(key)
            if arr_f is None:
                raw_f = all_true.get(key)
                arr_f = np.unique(np.asarray(list(raw_f), dtype=np.int32)) if raw_f else np.zeros(0, dtype=np.int32)
                cached_sorted[key] = arr_f
            filt_counts[i] = len(arr_f)
            if len(arr_f) > 0:
                filt_chunks.append(arr_f)
        filt_indptr_np = np.zeros(n_test + 1, dtype=np.int32)
        np.cumsum(filt_counts, out=filt_indptr_np[1:])
        filt_ents_np = np.concatenate(filt_chunks) if filt_chunks else np.zeros(0, dtype=np.int32)

        dev = self.device
        d_te_h = torch.from_numpy(np.ascontiguousarray(te[:, 0])).to(dev)
        d_te_r = torch.from_numpy(np.ascontiguousarray(te[:, 1])).to(dev)
        d_te_t = torch.from_numpy(np.ascontiguousarray(te[:, 2])).to(dev)
        d_filt_ents = torch.from_numpy(filt_ents_np).to(dev)
        d_ranks = torch.empty(n_test, dtype=torch.float64, device=dev)
        d_cov = torch.empty(n_test, dtype=torch.int32, device=dev)

        dyn_lib = _get_dyn_lib()
        rng = np.random.default_rng(paper_tie_seed) if paper_tie_seed is not None else None
        paper_ranks: List[float] = []

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        bs = max(1, int(batch_size))
        for s in range(0, n_test, bs):
            e = min(n_test, s + bs)
            B = e - s
            indptr, ents, vals = self.query_batch_ei_tensors_gpu(
                d_te_h[s:e], d_te_r[s:e],
                cfg=cfg,
                include_direct_self=False,
                max_hop=max_hop,
                top_rules_fraction=top_rules_fraction,
                ht_cap=ht_cap,
            )
            f_off = int(filt_indptr_np[s])
            f_ip_local = torch.from_numpy(np.ascontiguousarray(filt_indptr_np[s : e + 1] - f_off, dtype=np.int32)).to(dev)
            p_fe = d_filt_ents[f_off:].data_ptr() if f_off < int(d_filt_ents.numel()) else 0
            rc = dyn_lib.launch_eval_filtered_ranks_csr_f64(
                B, self.N, d_te_t[s:e].data_ptr(),
                indptr.data_ptr(), ents.data_ptr(), vals.data_ptr(),
                f_ip_local.data_ptr(), p_fe,
                d_ranks[s:e].data_ptr(), d_cov[s:e].data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_eval_filtered_ranks_csr_f64 failed: {rc}")

            if rng is not None:
                # Exact paper Appendix C.3/C.5 Uniform(0, 1e-6) tie-breaking
                ip_cpu = indptr.cpu().numpy()
                en_cpu = ents.cpu().numpy()
                vl_cpu = vals.cpu().numpy()
                for bi in range(B):
                    qi = s + bi
                    target = int(te[qi, 2])
                    lo, hi = int(ip_cpu[bi]), int(ip_cpu[bi + 1])
                    filt_arr = filt_ents_np[int(filt_indptr_np[qi]) : int(filt_indptr_np[qi + 1])]
                    scores_full = rng.uniform(0.0, 1e-6, size=self.N)
                    if hi > lo:
                        scores_full[en_cpu[lo:hi]] += vl_cpu[lo:hi]
                    t_sc = float(scores_full[target])
                    if len(filt_arr) > 0:
                        scores_full[filt_arr] = -1.0
                    scores_full[target] = t_sc
                    rank = int(np.sum(scores_full > t_sc)) + 1
                    paper_ranks.append(float(rank))

        torch.cuda.synchronize(dev)
        eval_sec = time.perf_counter() - t0
        out = {
            "MR": float(d_ranks.mean().item()),
            "MRR": float((1.0 / d_ranks).mean().item()),
            "Hits@1": float((d_ranks <= 1.0).to(torch.float64).mean().item()) * 100.0,
            "Hits@3": float((d_ranks <= 3.0).to(torch.float64).mean().item()) * 100.0,
            "Hits@10": float((d_ranks <= 10.0).to(torch.float64).mean().item()) * 100.0,
            "TargetCov": float(d_cov.to(torch.float64).mean().item()) * 100.0,
            "n_eval": n_test,
            "eval_sec": eval_sec,
        }
        if rng is not None:
            pr = np.asarray(paper_ranks, dtype=np.float64)
            out["paper_tie"] = {
                "MR": float(pr.mean()),
                "MRR": float((1.0 / pr).mean()),
                "Hits@1": float((pr <= 1.0).mean() * 100.0),
                "Hits@3": float((pr <= 3.0).mean() * 100.0),
                "Hits@10": float((pr <= 10.0).mean() * 100.0),
                "TargetCov": out["TargetCov"],
            }
        return out

    # ------------------------------------------------------------------
    # 5. Pillar 3: Leave-One-Out E/I Predictive-Coding Contradiction Audit
    # ------------------------------------------------------------------
    @torch.no_grad()
    def audit_triples_ei(
        self,
        triples: Optional[Sequence[Triple] | np.ndarray] = None,
        *,
        batch_size: int = 512,
        cfg: Optional[EIFOLConfig] = None,
    ) -> Dict[str, np.ndarray]:
        """Leave-one-out E/I predictive-coding audit over encoded triples.

        For each triple e = (h, r, t), strictly excluding e itself from direct 1-hop,
        computes:
          * ``supp_loo``: leave-one-out excitatory structural support S_LOO^+(e)
          * ``inh_excl``: anti-Hebbian contradiction energy I^-(e) from W_RR^-
          * ``type_compat_loo``: leave-one-out domain+range profile compatibility in [0, 1]
          * ``anomaly_energy``: combined corruption/contradiction score (higher = more anomalous)
        """
        c = self.ei_cfg if cfg is None else cfg
        arr = self._triples_np if triples is None else np.ascontiguousarray(triples, dtype=np.int32)
        n = len(arr)
        if n == 0:
            z = np.zeros(0, dtype=np.float32)
            return {"supp_loo": z, "inh_excl": z, "type_compat_loo": z, "anomaly_energy": z}

        dev = self.device
        M, K = self.M, self.K
        d_h = torch.from_numpy(np.ascontiguousarray(arr[:, 0])).to(dev)
        d_r = torch.from_numpy(np.ascontiguousarray(arr[:, 1])).to(dev)
        d_t = torch.from_numpy(np.ascontiguousarray(arr[:, 2])).to(dev)

        # 1. Leave-one-out excitatory support S_LOO^+(e) (both forward (h,r)->t and inverse (t,r+M)->h)
        #    Disable range gate & exclusion inside raw support so the 3 signals stay orthogonal!
        supp_cfg = EIFOLConfig.from_dict(c.to_dict())
        supp_cfg.enable_range_gate = False
        supp_cfg.enable_anti_hebbian = False
        supp_cfg.use_compartment_norm = False  # raw absolute evidence strength!

        supp_fwd = torch.zeros(n, dtype=torch.float32, device=dev)
        supp_rev = torch.zeros(n, dtype=torch.float32, device=dev)
        for direction, qh, qr, qt, out_buf in [
            ("fwd", d_h, d_r, d_t, supp_fwd),
            ("rev", d_t, d_r + M, d_h, supp_rev),
        ]:
            for s in range(0, n, batch_size):
                e = min(n, s + batch_size)
                B = e - s
                indptr, ents, vals = self.query_batch_ei_tensors_gpu(
                    qh[s:e], qr[s:e],
                    cfg=supp_cfg,
                    include_direct_self=False,
                )
                if ents.numel() == 0:
                    continue
                # Vectorized binary lookup of target qt[s+b] in sorted row [indptr[b]:indptr[b+1]]
                row_b = torch.repeat_interleave(
                    torch.arange(B, dtype=torch.int64, device=dev),
                    (indptr[1:] - indptr[:-1]).to(torch.int64),
                )
                keys = (row_b << 32) | ents.to(torch.int64)
                q_keys = (torch.arange(B, dtype=torch.int64, device=dev) << 32) | qt[s:e].to(torch.int64)
                pos = torch.searchsorted(keys, q_keys)
                pos_safe = torch.clamp(pos, max=keys.numel() - 1)
                hit = (pos < keys.numel()) & (keys[pos_safe] == q_keys)
                out_buf[s:e] = torch.where(hit, vals[pos_safe].to(torch.float32), torch.zeros(B, dtype=torch.float32, device=dev))
        supp_loo = 0.5 * (supp_fwd + supp_rev)

        # 2. Anti-Hebbian contradiction energy I^-(e) using corruption-tolerant margin
        inh_excl = torch.zeros(n, dtype=torch.float32, device=dev)
        if c.enable_anti_hebbian:
            # Temporarily compute corruption-tolerant W_RR^- for auditing, then restore strict inference W_RR^-
            saved_neg = (self.W_RR_neg.copy(), self._d_wrr_neg_indptr, self._d_wrr_neg_rp, self._d_wrr_neg_val, self.n_excl_pairs)
            self.learn_inhibitory_wrr(max_ratio=float(c.excl_audit_max_ratio))
            try:
                if self.n_excl_pairs > 0:
                    lib = _get_ei_lib()
                    er_ip = self.base._d_erz_ent_rel_indptr.data_ptr()
                    er_id = self.base._d_erz_ent_rel_ids.data_ptr()
                    er_tip = self.base._d_erz_ent_rel_tgt_indptr.data_ptr()
                    er_tg = self.base._d_erz_ent_rel_tgts.data_ptr()
                    cap = _next_pow2(int(c.ht_cap))
                    for s in range(0, n, batch_size):
                        e = min(n, s + batch_size)
                        B = e - s
                        cap, _, _, b_keys, b_vals, out_b, out_e, out_v, out_cnt = self._get_arenas(B, cap)
                        rc = lib.launch_ei_query_1hop_shunting(
                            B, cap,
                            d_h[s:e].data_ptr(), d_r[s:e].data_ptr(),
                            0, 0.0, 0.0, 0.0, 0.0,
                            0, 0, 0,
                            self._d_wrr_neg_indptr.data_ptr(),
                            self._d_wrr_neg_rp.data_ptr(),
                            self._d_wrr_neg_val.data_ptr(),
                            er_ip, er_id, er_tip, er_tg,
                            0, 0, b_keys.data_ptr(), b_vals.data_ptr(),
                        )
                        if rc != 0:
                            b_keys.fill_(-1); b_vals.zero_()
                            raise RuntimeError(f"audit inh kernel failed: {rc}")
                        ib, ie, iv = self._compact_arena(B, cap, b_keys, b_vals, out_b, out_e, out_v, out_cnt)
                        if ib.numel() > 0:
                            ik = (ib.to(torch.int64) << 32) | ie.to(torch.int64)
                            ord_i = torch.argsort(ik)
                            ik, iv = ik[ord_i], iv[ord_i]
                            qk = (torch.arange(B, dtype=torch.int64, device=dev) << 32) | d_t[s:e].to(torch.int64)
                            pos = torch.searchsorted(ik, qk)
                            ps = torch.clamp(pos, max=ik.numel() - 1)
                            hit = (pos < ik.numel()) & (ik[ps] == qk)
                            inh_excl[s:e] = torch.where(hit, iv[ps], torch.zeros(B, dtype=torch.float32, device=dev))
            finally:
                self.W_RR_neg, self._d_wrr_neg_indptr, self._d_wrr_neg_rp, self._d_wrr_neg_val, self.n_excl_pairs = saved_neg

        # 3. Exact Leave-One-Out Domain & Range Type Compatibility (exact count-minus-1 on (h, r) and (t, r+M)!)
        type_compat = torch.ones(n, dtype=torch.float32, device=dev)
        if self._d_U_norm_f16 is not None and self._d_mu_head is not None and self._d_mu_tail is not None:
            # Reconstruct exact unnormalized log1p counts [N, K] from CSR for exact count-minus-1 LOO!
            # Compact: reuse U_raw = expm1(log_v) via CSR counts
            mu_h = self._d_mu_head
            mu_t = self._d_mu_tail
            U_log = torch.zeros((self.N, K), dtype=torch.float16, device=dev)
            if self._d_U_csr_indptr is not None and self._d_U_csr_cols is not None and self._d_U_cnt_csr_vals is not None:
                row_e = torch.repeat_interleave(
                    torch.arange(self.N, dtype=torch.int64, device=dev),
                    (self._d_U_csr_indptr[1:] - self._d_U_csr_indptr[:-1]).to(torch.int64),
                )
                U_log[row_e, self._d_U_csr_cols.to(torch.int64)] = torch.log1p(self._d_U_cnt_csr_vals).to(torch.float16)
            else:
                U_log = self._d_U_norm_f16

            chunk = max(2048, min(32768, 32_000_000 // max(1, K)))
            for c0 in range(0, n, chunk):
                c1 = min(n, c0 + chunk)
                h_c = d_h[c0:c1].to(torch.int64)
                r_c = d_r[c0:c1].to(torch.int64)
                t_c = d_t[c0:c1].to(torch.int64)
                ri_c = r_c + M
                b_idx = torch.arange(c1 - c0, device=dev)

                uh = U_log[h_c].to(torch.float32)
                cnt_hr = torch.expm1(uh[b_idx, r_c])
                uh[b_idx, r_c] = torch.log1p(torch.clamp(cnt_hr - 1.0, min=0.0))
                uh_n = uh.norm(dim=1, keepdim=True)
                uh_ok = (uh_n.squeeze(1) > 1e-6)
                uh = uh / torch.clamp(uh_n, min=1e-6)
                sim_h = torch.where(uh_ok, (uh * mu_h[r_c]).sum(dim=1).clamp(min=0.0, max=1.0), torch.zeros(c1 - c0, device=dev))

                ut = U_log[t_c].to(torch.float32)
                cnt_tr = torch.expm1(ut[b_idx, ri_c])
                ut[b_idx, ri_c] = torch.log1p(torch.clamp(cnt_tr - 1.0, min=0.0))
                ut_n = ut.norm(dim=1, keepdim=True)
                ut_ok = (ut_n.squeeze(1) > 1e-6)
                ut = ut / torch.clamp(ut_n, min=1e-6)
                sim_t = torch.where(ut_ok, (ut * mu_t[r_c]).sum(dim=1).clamp(min=0.0, max=1.0), torch.zeros(c1 - c0, device=dev))

                type_compat[c0:c1] = 0.5 * (sim_h + sim_t)
            del U_log

        # Combined anomaly energy: high contradiction + low type compat + low structural support
        anomaly = (
            float(c.audit_w_inh) * inh_excl
            + float(c.audit_w_type) * (1.0 - type_compat)
            + float(c.audit_w_supp) * (1.0 - torch.tanh(float(c.audit_supp_kappa) * supp_loo))
        )
        return {
            "supp_loo": supp_loo.cpu().numpy(),
            "inh_excl": inh_excl.cpu().numpy(),
            "type_compat_loo": type_compat.cpu().numpy(),
            "anomaly_energy": anomaly.cpu().numpy(),
        }

    # ------------------------------------------------------------------
    # 6. Human-Readable Explanation Trace for Any Single Link (h, r, t)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def explain_link(
        self,
        h: int,
        r_k: int,
        t: int,
        *,
        entity_names: Optional[Sequence[str]] = None,
        relation_names: Optional[Sequence[str]] = None,
        max_paths: int = 5,
    ) -> Dict[str, Any]:
        """Return an auditable neural explanation trace for candidate link (h, r_k, t)."""
        def _ename(e: int) -> str:
            return entity_names[e] if entity_names is not None and 0 <= e < len(entity_names) else f"E{e}"

        def _rname(r: int) -> str:
            if relation_names is not None:
                if 0 <= r < self.M:
                    return str(relation_names[r])
                if self.M <= r < self.K:
                    return f"{relation_names[r - self.M]}^-1"
            return f"R{r}" if r < self.M else f"R{r - self.M}^-1"

        # Helper to look up ERZ neighbors on CPU quickly
        er_ip = self.base._d_erz_ent_rel_indptr.cpu().numpy()
        er_id = self.base._d_erz_ent_rel_ids.cpu().numpy()
        er_tip = self.base._d_erz_ent_rel_tgt_indptr.cpu().numpy()
        er_tg = self.base._d_erz_ent_rel_tgts.cpu().numpy()

        def _erz_nbrs(ent: int, rel: int) -> np.ndarray:
            lo, hi = int(er_ip[ent]), int(er_ip[ent + 1])
            rels = er_id[lo:hi]
            idx = int(np.searchsorted(rels, rel))
            if idx < len(rels) and rels[idx] == rel:
                pos = lo + idx
                return er_tg[int(er_tip[pos]) : int(er_tip[pos + 1])]
            return np.zeros(0, dtype=np.int32)

        direct_obs = bool(np.isin(t, _erz_nbrs(h, r_k)))
        wrr_hits: List[Dict[str, Any]] = []
        t_th = float(self.nsr_cfg.T_thresh)
        for rp in range(self.K):
            if rp == r_k:
                continue
            w = float(self.base.W_RR[rp, r_k])
            if w >= t_th and w > 0.0 and np.isin(t, _erz_nbrs(h, rp)):
                wrr_hits.append({"rel": _rname(rp), "rel_id": rp, "weight": round(w, 4)})
        wrr_hits.sort(key=lambda x: -x["weight"])

        conj_hits: List[Dict[str, Any]] = []
        if r_k in self.conj_rules_by_rk:
            rp_a, rq_a, cf_a, lf_a = self.conj_rules_by_rk[r_k]
            for rp, rq, cf, lf in zip(rp_a.tolist(), rq_a.tolist(), cf_a.tolist(), lf_a.tolist()):
                if np.isin(t, _erz_nbrs(h, rp)) and np.isin(t, _erz_nbrs(h, rq)):
                    conj_hits.append({
                        "rule": f"{_rname(rp)} & {_rname(rq)} => {_rname(r_k)}",
                        "conf": round(float(cf), 4),
                        "lift": round(float(lf), 4),
                    })
        conj_hits.sort(key=lambda x: -x["conf"])

        c2_hits: List[Dict[str, Any]] = []
        rules2 = self.base._wta_verified_rules_cache.get((r_k, 1.0), [])
        for ri, rj, cf in sorted(rules2, key=lambda x: -x[2]):
            mids = _erz_nbrs(h, ri)
            if len(mids) == 0:
                continue
            witnesses = []
            for x in mids.tolist():
                if x != h and np.isin(t, _erz_nbrs(x, rj)):
                    witnesses.append(_ename(x))
                    if len(witnesses) >= 3:
                        break
            if witnesses:
                c2_hits.append({
                    "rule": f"{_rname(ri)} -> {_rname(rj)} => {_rname(r_k)}",
                    "conf": round(float(cf), 4),
                    "witnesses": witnesses,
                })
                if len(c2_hits) >= max_paths:
                    break

        c3_hits: List[Dict[str, Any]] = []
        if 3 in self.base._multihop_rules_by_rk and r_k in self.base._multihop_rules_by_rk[3]:
            bodies, confs, _, _ = self.base._multihop_rules_by_rk[3][r_k]
            order3 = np.argsort(-confs)
            for idx3 in order3.tolist():
                r1, r2, r3 = bodies[idx3].tolist()
                cf = float(confs[idx3])
                found_w = None
                for x1 in _erz_nbrs(h, r1).tolist():
                    if x1 == h:
                        continue
                    for x2 in _erz_nbrs(x1, r2).tolist():
                        if x2 == h or x2 == x1:
                            continue
                        if np.isin(t, _erz_nbrs(x2, r3)):
                            found_w = (_ename(x1), _ename(x2))
                            break
                    if found_w is not None:
                        break
                if found_w is not None:
                    c3_hits.append({
                        "rule": f"{_rname(r1)} -> {_rname(r2)} -> {_rname(r3)} => {_rname(r_k)}",
                        "conf": round(cf, 4),
                        "witness": list(found_w),
                    })
                    if len(c3_hits) >= max_paths:
                        break

        excl_hits: List[Dict[str, Any]] = []
        for rp in range(self.K):
            w_inh = float(self.W_RR_neg[rp, r_k])
            if w_inh > 0.0 and np.isin(t, _erz_nbrs(h, rp)):
                excl_hits.append({"excl_rel": _rname(rp), "w_neg": round(w_inh, 4)})
        excl_hits.sort(key=lambda x: -x["w_neg"])

        g_range = float(
            self._compute_range_gate_gpu(
                torch.tensor([0], dtype=torch.int32, device=self.device),
                torch.tensor([t], dtype=torch.int32, device=self.device),
                torch.tensor([r_k], dtype=torch.int32, device=self.device),
                range_lambda=float(self.ei_cfg.range_lambda),
                range_gamma=float(self.ei_cfg.range_gamma),
            ).item()
        )
        return {
            "query": (_ename(h), _rname(r_k), _ename(t)),
            "observed_direct": direct_obs,
            "wrr_pos": wrr_hits[:max_paths],
            "conjunctive_rules": conj_hits[:max_paths],
            "c2_rules": c2_hits[:max_paths],
            "c3_rules": c3_hits[:max_paths],
            "wrr_neg_inhibitions": excl_hits[:max_paths],
            "range_gate": round(g_range, 4),
        }
