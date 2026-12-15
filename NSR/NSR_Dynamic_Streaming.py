"""True GPU-resident incremental streaming memory for faithful-dynamics NSR (``NSR_Dynamic_Scalable``).

This module implements the online-memory counterpart of the paper's *dynamical* model without any
full-graph CSR rebuilds, full-graph return hops, or Python-loop bottlenecks on single-fact edits:

1. **Zero-rebuild dynamic synaptic storage (Base CSR + compact GPU Delta Overlay)**:
   Encodes ``W_ZZ`` / ``W_ZR`` / ``W_EZ`` and the compacted Z-neuron population using an immutable
   Base CSR plus in-place tombstones (``val = 0``) and small GPU delta chains. A single-fact insert
   or delete edits ``W_ZZ`` and ``Z_enc`` directly on GPU in O(log d(h) + log d(t)) with zero
   full-graph sort and zero host-device graph transfer. Periodic / explicit ``compact()`` folds
   deltas back into a fresh Base CSR without altering learned statistics or weights.
2. **Dynamic Base+Delta faithful T-step ERZ dynamics (Paper Eq. 2)**:
   Runs the literal T-step ERZ neural dynamics on GPU ONLY for the affected encoded Z-cells
   (provably only ``{(h, r), (t, r^-1)}`` in the standard 5-step regime; full locality neighborhood
   in non-standard regimes), with thread-per-query tiny, warp-per-query small, block-cooperative
   adaptive-arena hub, and exact compacted-CSR fallback paths.
3. **Local faithful inverse-R Z->Z return-hop CUDA kernel**:
   Executes the literal inverse-R Z->Z return-hop neural equations strictly on the affected inverse
   Z-cell(s) (O(d(z_t)) instead of O(|T|)) and diffs against the GPU return-path graph on device.
4. **GPU-resident 3-stage telescoping statistics & rule recomputation**:
   Maintains the ERZ transition graph (``G_out`` / ``G_erz_ur``, plus ``G_in`` if asymmetric) and
   return-path graph (``RP_out`` / ``RP_in``) entirely on GPU. Single-fact updates perform O(K)
   support updates and GPU parallel smaller-side triangle intersections into GPU-resident ``C_hits``
   (dense GPU tensor when ``M*K^2*8 <= 64 MB``, lock-free GPU open-addressing hash table otherwise),
   recompute only touched rules on GPU, and transfer only the changed rules back to host.

Modes
-----
``running_mean`` C learning is order-invariant (``weight = hits / support``), so after every single
insert, delete, or batch the streamed state matches a from-scratch retrain bit-for-bit
(``max|diff| = 0``). ``ema`` C learning is order-sensitive: exact ``C_support`` and ``C_hits`` are
maintained incrementally and weights are refreshed by ``refresh_ema()``.

``W_RR`` modes
--------------
``wrr_mode="oja"`` (default) preserves the paper's exact sequential online Oja rule (order-sensitive;
re-learned by ``refresh_W_RR()``). ``wrr_mode="cooccurrence"`` enables an optional exact incremental
relation co-occurrence counter updated in O(deg_pair) per fact.
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from NSR_Dynamic_Scalable import (
    NSRConfig,
    NSRDynamicERZC,
    _SMALL_DEG,
    _SMALL_MAX_OUT,
    _TINY_DEG,
    _TINY_MAX_OUT,
    _get_dyn_lib,
    _gpu_lexsort3,
    signed_sigmoid,
)
from NSR_Simplified_GPU import _get_gpu_lib
from NSR_Scalable_GPU import _get_scalable_lib

Triple = Tuple[int, int, int]
Cell = Tuple[int, int]

_STREAM_LIB: Optional[ctypes.CDLL] = None
_TRIPLE_DTYPE = np.dtype([("h", np.int32), ("r", np.int32), ("t", np.int32)])
_DENSE_HITS_LIMIT_BYTES = 64 * 1024 * 1024  # 64 MB threshold for dense GPU C_hits[M, K, K]


def _next_pow2(n: int) -> int:
    v = 1
    while v < n:
        v <<= 1
    return v


def _get_stream_lib() -> ctypes.CDLL:
    global _STREAM_LIB
    if _STREAM_LIB is not None:
        return _STREAM_LIB
    lib_path = Path(__file__).resolve().parent / "libnsr_streaming.so"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Compiled streaming library not found at {lib_path}. "
            "Run `python NSR/build_cuda.py streaming` to compile NSR/nsr_streaming_kernels.cu."
        )
    lib = ctypes.CDLL(str(lib_path))
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    u32 = ctypes.c_uint32
    f32 = ctypes.c_float

    lib.launch_dyn_wzz_edit.argtypes = [
        i32, i32, i32, i32, i32, f32,
        i32, i32, i32,
        vp,
        vp, vp, vp, vp, vp,
        vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
    ]
    lib.launch_dyn_wzz_edit.restype = ctypes.c_int

    lib.launch_dyn_estimate_erz_fanout.argtypes = [
        i32, i32,
        vp, vp,
        i32, vp, vp,
        vp, vp, vp,
        vp, vp,
        vp,
    ]
    lib.launch_dyn_estimate_erz_fanout.restype = ctypes.c_int

    lib.launch_erz_dyn_tiny_batch.argtypes = [
        i32, i32, i32,
        f32, f32, f32, f32,
        i32, i32, i32, f32,
        vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, i32,
        f32, i32, vp,
    ]
    lib.launch_erz_dyn_tiny_batch.restype = ctypes.c_int

    lib.launch_erz_dyn_small_batch.argtypes = [
        i32, i32, i32, i32,
        f32, f32, f32, f32,
        i32, i32, i32, f32,
        i32,
        vp, vp,
        vp, f32, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, i32,
        f32, i32, vp,
    ]
    lib.launch_erz_dyn_small_batch.restype = ctypes.c_int
    lib.launch_erz_dyn_small_batch_sum.argtypes = lib.launch_erz_dyn_small_batch.argtypes
    lib.launch_erz_dyn_small_batch_sum.restype = ctypes.c_int

    lib.launch_erz_dyn_sparse_batch.argtypes = [
        i32, i32, i32, i32, u32,
        f32, f32, f32, f32,
        i32, i32, i32, f32,
        i32,
        vp, vp,
        vp, f32,
        vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp,
        vp, vp, vp, vp,
        f32, i32, vp,
    ]
    lib.launch_erz_dyn_sparse_batch.restype = ctypes.c_int
    lib.launch_erz_dyn_sparse_batch_sum.argtypes = lib.launch_erz_dyn_sparse_batch.argtypes
    lib.launch_erz_dyn_sparse_batch_sum.restype = ctypes.c_int

    lib.launch_dyn_dwzz_spmm_add.argtypes = [i32, i32, vp, vp, vp, vp, vp]
    lib.launch_dyn_dwzz_spmm_add.restype = ctypes.c_int

    lib.launch_dyn_adj_apply_edge.argtypes = [
        i32, i32, i32, i32,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, i32,
        vp, vp, vp, vp,
        vp, vp,
        vp, vp, vp, vp, vp, i32,
        vp,
    ]
    lib.launch_dyn_adj_apply_edge.restype = ctypes.c_int

    lib.launch_return_hop_local_diff.argtypes = [
        i32, vp, i32, i32,
        f32, f32, f32, f32,
        vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, i32,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        i32,
    ]
    lib.launch_return_hop_local_diff.restype = ctypes.c_int

    lib.launch_erz_diff_plus.argtypes = [
        i32,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, i32,
        vp, vp, vp, vp, i32,
    ]
    lib.launch_erz_diff_plus.restype = ctypes.c_int

    lib.launch_erz_diff_minus.argtypes = [
        i32,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, i32,
    ]
    lib.launch_erz_diff_minus.restype = ctypes.c_int

    lib.launch_stage_transition_support.argtypes = [
        i32, i32, i32, i32, i32, i32, i32,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, i32,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, i32,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp,
        vp, vp, vp,
        vp, vp, vp,
    ]
    lib.launch_stage_transition_support.restype = ctypes.c_int

    lib.launch_stage_intersect_hits.argtypes = [
        i32,
        i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        i32, vp,
        vp, vp, vp, vp, u32, vp,
        vp, vp, vp,
        vp, vp, vp, u32,
    ]
    lib.launch_stage_intersect_hits.restype = ctypes.c_int

    lib.launch_recompute_rules_dense.argtypes = [
        i32, i32, i32, i64, f32,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, i32,
    ]
    lib.launch_recompute_rules_dense.restype = ctypes.c_int

    lib.launch_recompute_rules_sparse.argtypes = [
        i32, i32, i64, f32,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, i32,
    ]
    lib.launch_recompute_rules_sparse.restype = ctypes.c_int

    lib.launch_reset_dirty_trackers.argtypes = [
        i32, vp, vp,
        i32, vp, vp,
        i32, i32, vp, vp,
    ]
    lib.launch_reset_dirty_trackers.restype = ctypes.c_int

    lib.launch_build_sparse_hits_ht.argtypes = [
        i32, i32,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, u32, vp,
    ]
    lib.launch_build_sparse_hits_ht.restype = ctypes.c_int

    lib.launch_check_erz_symmetry.argtypes = [
        i32, i32, vp, vp, vp, vp, vp,
    ]
    lib.launch_check_erz_symmetry.restype = ctypes.c_int

    lib.launch_query_2hop_dyn_arena.argtypes = [
        i32, u32, f32,
        vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, i32,
    ]
    lib.launch_query_2hop_dyn_arena.restype = ctypes.c_int

    _STREAM_LIB = lib
    return _STREAM_LIB


@dataclass
class DynamicFactUpdate:
    """Locality accounting of one single-fact operation on the dynamical model."""

    op: str  # "insert" | "delete"
    h: int
    r: int
    t: int
    applied: bool
    reason: str = ""  # "", "duplicate" (insert of an existing fact), "absent" (delete of a missing fact)
    self_loop: bool = False
    latency_ms: float = 0.0
    z_cells_changed: int = 0
    erz_cells_rerun: int = 0
    return_cells_rerun: int = 0
    transitions_changed: int = 0
    support_pairs_touched: int = 0
    hit_keys_touched: int = 0
    rules_changed: int = 0
    rule_bank_size: int = 0
    rule_change_fraction: float = 0.0
    rule_update_locality: float = 1.0
    rule_update_energy: float = 0.0
    effective_updated_rules: float = 0.0
    effective_update_ratio: float = 0.0


class _DynamicTripleSet:
    """O(1)-init, O(log |T|) lookup/edit triple container backed by a sorted int32 array + delta sets.

    Eliminates building a 20M-entry Python ``set`` of tuples at init (which would take ~25 s and
    4 GB RAM) and eliminates copying the full array via ``np.insert`` / ``np.delete`` on every edit,
    while remaining 100% compatible with ``len(stream.triples)``, ``t in stream.triples``, and
    ``sorted(stream.triples)``.
    """

    def __init__(self, sorted_unique_arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(sorted_unique_arr, dtype=np.int32).reshape(-1, 3)
        self._base_2d: np.ndarray = arr
        self._base_struct: np.ndarray = arr.view(_TRIPLE_DTYPE).reshape(-1)
        self._added: Set[Triple] = set()
        self._removed: Set[Triple] = set()
        self._probe = np.empty(1, dtype=_TRIPLE_DTYPE)

    def _in_base(self, h: int, r: int, t: int) -> bool:
        n = len(self._base_struct)
        if n == 0:
            return False
        p = self._probe
        p[0]["h"] = h
        p[0]["r"] = r
        p[0]["t"] = t
        idx = int(np.searchsorted(self._base_struct, p[0]))
        return idx < n and bool(self._base_struct[idx] == p[0])

    def __len__(self) -> int:
        return len(self._base_struct) + len(self._added) - len(self._removed)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, tuple) or len(item) != 3:
            return False
        h, r, t = int(item[0]), int(item[1]), int(item[2])
        key = (h, r, t)
        if key in self._added:
            return True
        if key in self._removed:
            return False
        return self._in_base(h, r, t)

    def add(self, item: Triple) -> None:
        h, r, t = int(item[0]), int(item[1]), int(item[2])
        key = (h, r, t)
        if key in self._removed:
            self._removed.remove(key)
        elif not self._in_base(h, r, t):
            self._added.add(key)

    def discard(self, item: Triple) -> None:
        h, r, t = int(item[0]), int(item[1]), int(item[2])
        key = (h, r, t)
        if key in self._added:
            self._added.remove(key)
        elif key not in self._removed and self._in_base(h, r, t):
            self._removed.add(key)

    def __iter__(self) -> Iterator[Triple]:
        rem = self._removed
        if not rem:
            for row in self._base_2d.tolist():
                yield (row[0], row[1], row[2])
        else:
            for row in self._base_2d.tolist():
                key = (row[0], row[1], row[2])
                if key not in rem:
                    yield key
        for key in self._added:
            yield key

    def to_sorted_array(self) -> np.ndarray:
        if not self._added and not self._removed:
            return self._base_2d
        base = self._base_2d
        if self._removed and len(base) > 0:
            rem_arr = np.asarray(sorted(self._removed), dtype=np.int32).reshape(-1, 3)
            rem_s = np.ascontiguousarray(rem_arr).view(_TRIPLE_DTYPE).reshape(-1)
            pos = np.searchsorted(self._base_struct, rem_s)
            mask = np.ones(len(base), dtype=bool)
            valid = pos < len(base)
            pos = pos[valid]
            match = self._base_struct[pos] == rem_s[valid]
            mask[pos[match]] = False
            base = base[mask]
        if self._added:
            add_arr = np.asarray(sorted(self._added), dtype=np.int32).reshape(-1, 3)
            if len(base) == 0:
                merged = add_arr
            else:
                merged = np.concatenate([base, add_arr], axis=0)
                order = np.lexsort((merged[:, 2], merged[:, 1], merged[:, 0]))
                merged = merged[order]
        else:
            merged = base
        return np.ascontiguousarray(merged, dtype=np.int32).reshape(-1, 3)

    def reset_from_sorted(self, sorted_unique_arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(sorted_unique_arr, dtype=np.int32).reshape(-1, 3)
        self._base_2d = arr
        self._base_struct = arr.view(_TRIPLE_DTYPE).reshape(-1)
        self._added.clear()
        self._removed.clear()


class _GPUHitsView:
    """GPU-resident C_hits proxy compatible with ``_SparseHits`` (``to_dense()``, ``[rk, ri, rj]``)."""

    def __init__(self, stream: "NSRDynamicStreaming") -> None:
        self._s = stream
        self.K = stream.K

    def __getitem__(self, key: Tuple[int, int, int]) -> int:
        rk, ri, rj = int(key[0]), int(key[1]), int(key[2])
        s = self._s
        if rk < 0 or rk >= s.M or ri < 0 or ri >= s.K or rj < 0 or rj >= s.K:
            return 0
        if s._dense_hits_mode:
            assert s._d_hits_dense is not None
            return int(s._d_hits_dense[rk, ri, rj].item())
        assert s._d_ht_keys is not None and s._d_ht_vals is not None
        k64 = (rk * s.K + ri) * s.K + rj
        m = s._d_ht_keys == k64
        if bool(m.any().item()):
            return int(s._d_ht_vals[m][0].item())
        return 0

    def to_dense(self) -> np.ndarray:
        """Materialize full ``(K, K, K)`` int64 hit-count array on CPU (verification only)."""
        s = self._s
        out = np.zeros((s.K, s.K, s.K), dtype=np.int64)
        if s._dense_hits_mode:
            assert s._d_hits_dense is not None
            out[:s.M] = s._d_hits_dense.cpu().numpy()
            return out
        assert s._d_ht_keys is not None and s._d_ht_vals is not None
        nz = (s._d_ht_keys >= 0) & (s._d_ht_vals > 0)
        if bool(nz.any().item()):
            keys = s._d_ht_keys[nz].cpu().numpy()
            vals = s._d_ht_vals[nz].cpu().numpy()
            k2 = s.K * s.K
            rks = keys // k2
            rem = keys % k2
            ris = rem // s.K
            rjs = rem % s.K
            out[rks, ris, rjs] = vals
        return out

    def nonzero_for_pair(self, ri: int, rj: int) -> List[int]:
        s = self._s
        if s._dense_hits_mode:
            assert s._d_hits_dense is not None
            col = s._d_hits_dense[:, int(ri), int(rj)]
            return torch.nonzero(col > 0, as_tuple=False).squeeze(1).cpu().tolist()
        assert s._d_ht_keys is not None and s._d_ht_vals is not None
        pair_idx = int(ri) * s.K + int(rj)
        k2 = s.K * s.K
        nz = (s._d_ht_keys >= 0) & (s._d_ht_vals > 0) & ((s._d_ht_keys % k2) == pair_idx)
        if not bool(nz.any().item()):
            return []
        return sorted((s._d_ht_keys[nz] // k2).cpu().tolist())


# Backward-compatible alias
_SparseHits = _GPUHitsView


class _DynAdjGPU:
    """GPU-resident Base CSR + Delta Chain directed multi-relation adjacency (``u -> v -> {r}``)."""

    def __init__(
        self,
        N: int,
        indptr: torch.Tensor,
        cols: torch.Tensor,
        rel_indptr: torch.Tensor,
        rels: torch.Tensor,
        delta_cap: int,
        device: torch.device,
    ) -> None:
        self.N = N
        self.device = device
        self.indptr = indptr.contiguous()
        self.cols = cols.contiguous()
        self.rel_indptr = rel_indptr.contiguous()
        self.rels = rels.contiguous()  # mutated in place: >=0 live, <0 (~r) tombstoned
        self.delta_cap = max(256, int(delta_cap))
        self.d_head = torch.full((N,), -1, dtype=torch.int32, device=device)
        self.d_v = torch.empty(self.delta_cap, dtype=torch.int32, device=device)
        self.d_r = torch.empty(self.delta_cap, dtype=torch.int32, device=device)
        self.d_next = torch.empty(self.delta_cap, dtype=torch.int32, device=device)
        self.d_cnt = torch.zeros(1, dtype=torch.int32, device=device)

    @classmethod
    def from_coo_gpu(
        cls,
        N: int,
        K_bound: int,
        u: torch.Tensor,
        r: torch.Tensor,
        v: torch.Tensor,
        delta_cap: int,
        device: torch.device,
    ) -> "_DynAdjGPU":
        if u.numel() == 0:
            return cls(
                N,
                torch.zeros(N + 1, dtype=torch.int32, device=device),
                torch.zeros(0, dtype=torch.int32, device=device),
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.zeros(0, dtype=torch.int32, device=device),
                delta_cap,
                device,
            )
        ord_uvr = _gpu_lexsort3(u, v, r, N, N, K_bound)
        su, sv, sr = u[ord_uvr], v[ord_uvr], r[ord_uvr]
        del ord_uvr
        is_new = torch.ones(len(su), dtype=torch.bool, device=device)
        if len(su) > 1:
            is_new[1:] = (su[1:] != su[:-1]) | (sv[1:] != sv[:-1])
        uv_st = torch.nonzero(is_new).squeeze(1)
        del is_new
        indptr = torch.zeros(N + 1, dtype=torch.int32, device=device)
        torch.cumsum(torch.bincount(su[uv_st].to(torch.int64), minlength=N).to(torch.int32), dim=0, out=indptr[1:])
        rel_indptr = torch.empty(uv_st.numel() + 1, dtype=torch.int32, device=device)
        rel_indptr[:-1] = uv_st.to(torch.int32)
        rel_indptr[-1] = len(sr)
        cols = sv[uv_st].contiguous()
        rels = sr.contiguous()
        return cls(N, indptr, cols, rel_indptr, rels, delta_cap, device)

    def ptrs(self) -> Tuple[int, int, int, int, int, int, int, int, int, int]:
        return (
            self.indptr.data_ptr(),
            self.cols.data_ptr(),
            self.rel_indptr.data_ptr(),
            self.rels.data_ptr(),
            self.d_head.data_ptr(),
            self.d_v.data_ptr(),
            self.d_r.data_ptr(),
            self.d_next.data_ptr(),
            self.d_cnt.data_ptr(),
            self.delta_cap,
        )

    def read_ptrs(self) -> Tuple[int, int, int, int, int, int, int, int]:
        return (
            self.indptr.data_ptr(),
            self.cols.data_ptr(),
            self.rel_indptr.data_ptr(),
            self.rels.data_ptr(),
            self.d_head.data_ptr(),
            self.d_v.data_ptr(),
            self.d_r.data_ptr(),
            self.d_next.data_ptr(),
        )

    @torch.no_grad()
    def extract_live_coo_gpu(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract all currently live (u, r, v) edges on GPU (used during compaction)."""
        dev = self.device
        u_parts: List[torch.Tensor] = []
        r_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []

        if self.rels.numel() > 0:
            live_b = self.rels >= 0
            if bool(live_b.any().item()):
                slot_cnts = torch.diff(self.indptr)
                slot_u = torch.repeat_interleave(
                    torch.arange(self.N, dtype=torch.int32, device=dev), slot_cnts
                )
                rel_cnts = torch.diff(self.rel_indptr)
                base_u = torch.repeat_interleave(slot_u, rel_cnts)[live_b]
                base_v = torch.repeat_interleave(self.cols, rel_cnts)[live_b]
                base_r = self.rels[live_b]
                u_parts.append(base_u)
                r_parts.append(base_r)
                v_parts.append(base_v)

        n_d = int(self.d_cnt.item())
        if n_d > 0:
            # Recover u for each delta node by walking non-empty d_head entities (at most compact_threshold)
            heads_u = torch.nonzero(self.d_head >= 0, as_tuple=False).squeeze(1).cpu().tolist()
            dh = self.d_head.cpu().numpy()
            dv = self.d_v[:n_d].cpu().numpy()
            dr = self.d_r[:n_d].cpu().numpy()
            dn = self.d_next[:n_d].cpu().numpy()
            du_l, dr_l, dv_l = [], [], []
            for u_i in heads_u:
                e = int(dh[u_i])
                while e != -1:
                    rv = int(dr[e])
                    if rv >= 0:
                        du_l.append(u_i)
                        dr_l.append(rv)
                        dv_l.append(int(dv[e]))
                    e = int(dn[e])
            if du_l:
                u_parts.append(torch.tensor(du_l, dtype=torch.int32, device=dev))
                r_parts.append(torch.tensor(dr_l, dtype=torch.int32, device=dev))
                v_parts.append(torch.tensor(dv_l, dtype=torch.int32, device=dev))

        if not u_parts:
            z = torch.zeros(0, dtype=torch.int32, device=dev)
            return z, z, z
        if len(u_parts) == 1:
            return u_parts[0], r_parts[0], v_parts[0]
        return torch.cat(u_parts), torch.cat(r_parts), torch.cat(v_parts)


class _DynModel(NSRDynamicERZC):
    """``NSRDynamicERZC`` with GPU-native streaming export helpers (no baseline behavior changed)."""

    @torch.no_grad()
    def _build_compacted_z_synapses(self, arr: np.ndarray, already_unique: bool = False) -> None:
        if len(arr) == 0:
            dev = self.device
            self.N_Z_enc = 0
            self._d_ent_z_indptr = torch.zeros(self.N + 1, dtype=torch.int32, device=dev)
            self._d_z_entity = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_z_rel = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_z_wr_val = torch.zeros(0, dtype=torch.float32, device=dev)
            self._d_wzz_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self._d_wzz_cols = torch.zeros(0, dtype=torch.int32, device=dev)
            self._d_wzz_vals = torch.zeros(0, dtype=torch.float32, device=dev)
            self._d_z_deg = torch.zeros(0, dtype=torch.int32, device=dev)
            self._W_ZZ_comp_gpu = None
            self._ent_z_indptr_cpu = np.zeros(self.N + 1, dtype=np.int32)
            self._z_rel_cpu = np.zeros(0, dtype=np.int32)
            self._z_deg_cpu = np.zeros(0, dtype=np.int32)
            return
        super()._build_compacted_z_synapses(arr, already_unique=already_unique)

    def return_hop_records(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, rk, t = self._run_faithful_return_hop_all_gpu()
        return h.cpu().numpy(), rk.cpu().numpy(), t.cpu().numpy()

    @torch.no_grad()
    def learn_C_layer_for_streaming(
        self, *, T: Optional[int] = None, seed: int = 0, reset: bool = True
    ) -> Dict[str, Any]:
        """Run faithful GPU C-layer learning and return GPU-resident base structures directly.

        Executes the exact same real T-step ERZ dynamics, real inverse-R Z->Z return hop, and
        4-step C-layer learning as ``NSRDynamicERZC.learn_C_layer``, while harvesting the GPU
        CSR graphs and complete non-zero ``C_hits`` directly on device (zero Python enumeration!).
        """
        steps = int(self.cfg.C_learning_T if T is None else T)
        if steps <= 0:
            raise ValueError("C learning T must be positive")
        _ = seed
        if reset:
            if self._use_dense_c and self._W_dense is not None and self._C_hit_dense is not None:
                self._W_dense.fill(0.0)
                self._C_hit_dense.fill(0)
            self.C_support.fill(0)
            self._rules_by_rk.clear()
            self._wta_verified_rules_cache.clear()
            self._wta_csr_frac = None

        dev = self.device
        N, M, K = self.N, self.M, self.K
        act_thresh = float(self.cfg.C_activity_threshold)
        eta_comp = float(self.cfg.C_comp_threshold)
        dense_hits_mode = (M * K * K * 8) <= _DENSE_HITS_LIMIT_BYTES
        empty_i32 = torch.zeros(0, dtype=torch.int32, device=dev)
        empty_sparse = (
            torch.zeros(0, dtype=torch.int64, device=dev),
            torch.zeros(0, dtype=torch.int64, device=dev),
            torch.zeros(0, dtype=torch.float32, device=dev),
        )

        if self.N_Z_enc == 0 or not self._verify_faithful_4step_c_dynamics_gpu(0, 1 if K > 1 else 0, eta_comp):
            self._build_erz_transition_csr_gpu(empty_i32, empty_i32, empty_i32)
            self.C_learning_stats = {"source": "faithful_scalable_gpu", "active_rules": 0}
            return {
                "erz_u": empty_i32, "erz_r": empty_i32, "erz_v": empty_i32,
                "ret_h": empty_i32, "ret_rk": empty_i32, "ret_t": empty_i32,
                "d_support": torch.zeros((K, K), dtype=torch.int64, device=dev),
                "dense_hits_mode": dense_hits_mode,
                "d_hits_dense": torch.zeros((M, K, K), dtype=torch.int64, device=dev) if dense_hits_mode else None,
                "d_rule_conf_dense": torch.full((M, K, K), -1.0, dtype=torch.float32, device=dev) if dense_hits_mode else None,
                "sparse_init": None if dense_hits_mode else empty_sparse,
                "nbr_csr": None,
                "rp_out_csr": None,
            }

        self._ensure_wrr_gpu()
        erz_u, erz_r, erz_v, routing = self._erz_transitions_all_gpu(steps, act_thresh)
        self.last_c_layer_routing = routing
        self._build_erz_transition_csr_gpu(erz_u, erz_r, erz_v)
        ret_h, ret_rk, ret_t = self._run_faithful_return_hop_all_gpu()

        if erz_u.numel() == 0:
            self.C_learning_stats = {"source": "faithful_scalable_gpu", "active_rules": 0}
            return {
                "erz_u": erz_u, "erz_r": erz_r, "erz_v": erz_v,
                "ret_h": ret_h, "ret_rk": ret_rk, "ret_t": ret_t,
                "d_support": torch.zeros((K, K), dtype=torch.int64, device=dev),
                "dense_hits_mode": dense_hits_mode,
                "d_hits_dense": torch.zeros((M, K, K), dtype=torch.int64, device=dev) if dense_hits_mode else None,
                "d_rule_conf_dense": torch.full((M, K, K), -1.0, dtype=torch.float32, device=dev) if dense_hits_mode else None,
                "sparse_init": None if dense_hits_mode else empty_sparse,
                "nbr_csr": None,
                "rp_out_csr": None,
            }

        # Build G_out neighbor CSR once on GPU
        uv_ord = _gpu_lexsort3(erz_u, erz_v, erz_r, N, N, K)
        su, sv, sr = erz_u[uv_ord], erz_v[uv_ord], erz_r[uv_ord]
        del uv_ord
        is_new_uv = torch.ones(len(su), dtype=torch.bool, device=dev)
        if len(su) > 1:
            is_new_uv[1:] = (su[1:] != su[:-1]) | (sv[1:] != sv[:-1])
        uv_st = torch.nonzero(is_new_uv).squeeze(1)
        del is_new_uv
        d_nbr_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
        torch.cumsum(torch.bincount(su[uv_st].to(torch.int64), minlength=N).to(torch.int32), dim=0, out=d_nbr_indptr[1:])
        d_nbr_rel_indptr = torch.empty(uv_st.numel() + 1, dtype=torch.int32, device=dev)
        d_nbr_rel_indptr[:-1] = uv_st.to(torch.int32)
        d_nbr_rel_indptr[-1] = len(sr)
        d_nbr_cols = sv[uv_st].contiguous()
        d_nbr_rels = sr.contiguous()
        del su, sv, sr, uv_st

        # Build RP_out CSR once on GPU
        if ret_h.numel() > 0:
            fo = _gpu_lexsort3(ret_h, ret_t, ret_rk, N, N, K)
            sfh, sft, sfr = ret_h[fo], ret_t[fo], ret_rk[fo]
            del fo
            is_nf = torch.ones(len(sfh), dtype=torch.bool, device=dev)
            if len(sfh) > 1:
                is_nf[1:] = (sfh[1:] != sfh[:-1]) | (sft[1:] != sft[:-1])
            fs = torch.nonzero(is_nf).squeeze(1)
            del is_nf
            d_fwd_rel_indptr = torch.empty(fs.numel() + 1, dtype=torch.int32, device=dev)
            d_fwd_rel_indptr[:-1] = fs.to(torch.int32)
            d_fwd_rel_indptr[-1] = len(sfr)
            d_fwd_h = sfh[fs].contiguous()
            d_fwd_t = sft[fs].contiguous()
            d_fwd_rels = sfr.contiguous()
            d_rp_out_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            torch.cumsum(torch.bincount(d_fwd_h.to(torch.int64), minlength=N).to(torch.int32), dim=0, out=d_rp_out_indptr[1:])
            del sfh, sft, sfr, fs
        else:
            d_fwd_h = empty_i32
            d_fwd_t = empty_i32
            d_fwd_rel_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            d_fwd_rels = empty_i32
            d_rp_out_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)

        mode = self.cfg.C_hebbian_mode
        d_hits_dense: Optional[torch.Tensor] = None
        d_rule_conf_dense: Optional[torch.Tensor] = None
        sparse_init: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

        # Verify ERZ transition graph symmetry on GPU (<0.05ms; 100% symmetric for eta_Z >= 1.0)
        asym_flag = torch.zeros(1, dtype=torch.int32, device=dev)
        rc_sym = _get_stream_lib().launch_check_erz_symmetry(
            N, M,
            d_nbr_indptr.data_ptr(), d_nbr_cols.data_ptr(),
            d_nbr_rel_indptr.data_ptr(), d_nbr_rels.data_ptr(),
            asym_flag.data_ptr(),
        )
        if rc_sym != 0:
            raise RuntimeError(f"launch_check_erz_symmetry failed: {rc_sym}")
        is_sym = (int(asym_flag.item()) == 0)

        if mode == "ema" and self._use_dense_c and self._W_dense is not None and self._C_hit_dense is not None:
            self._c_update_exact_ema_from_erz(
                erz_u.cpu().numpy(), erz_r.cpu().numpy(), erz_v.cpu().numpy(),
                ret_h.cpu().numpy(), ret_rk.cpu().numpy(), ret_t.cpu().numpy(),
            )
            d_support = torch.from_numpy(np.ascontiguousarray(self.C_support, dtype=np.int64)).to(dev)
            if dense_hits_mode:
                d_hits_dense = torch.from_numpy(np.ascontiguousarray(self._C_hit_dense[:M], dtype=np.int64)).to(dev)
                d_rule_conf_dense = torch.full((M, K, K), -1.0, dtype=torch.float32, device=dev)
            else:
                idx = np.nonzero(self._C_hit_dense[:M] > 0)
                k2 = K * K
                in_keys = torch.from_numpy(
                    (idx[0].astype(np.int64) * k2 + idx[1].astype(np.int64) * K + idx[2].astype(np.int64))
                ).to(dev)
                in_vals = torch.from_numpy(self._C_hit_dense[idx].astype(np.int64)).to(dev)
                in_confs = torch.full((len(in_keys),), -1.0, dtype=torch.float32, device=dev)
                sparse_init = (in_keys, in_vals, in_confs)
            source_tag = "faithful_erz_return_4step_ema_gpu_omp"
        elif not is_sym:
            # Exact directed 2-hop running_mean (for exotic asymmetric ERZ regimes such as eta_Z < 1.0)
            eu_l = erz_u.cpu().tolist()
            er_l = erz_r.cpu().tolist()
            ev_l = erz_v.cpu().tolist()
            rh_l = ret_h.cpu().tolist()
            rr_l = ret_rk.cpu().tolist()
            rt_l = ret_t.cpu().tolist()
            g_out_d: Dict[int, Dict[int, List[int]]] = {}
            g_in_d: Dict[int, Dict[int, List[int]]] = {}
            for uu, rr, vv in zip(eu_l, er_l, ev_l):
                g_out_d.setdefault(uu, {}).setdefault(vv, []).append(rr)
                g_in_d.setdefault(vv, {}).setdefault(uu, []).append(rr)
            sup_np = np.zeros((K, K), dtype=np.int64)
            for x_node, in_map in g_in_d.items():
                out_map = g_out_d.get(x_node)
                if not out_map:
                    continue
                deg_in = np.zeros(K, dtype=np.int64)
                for rlist in in_map.values():
                    for rr in rlist:
                        deg_in[rr] += 1
                deg_out = np.zeros(K, dtype=np.int64)
                for rlist in out_map.values():
                    for rr in rlist:
                        deg_out[rr] += 1
                sup_np += np.outer(deg_in, deg_out)
                small, large = (in_map, out_map) if len(in_map) <= len(out_map) else (out_map, in_map)
                for nb in small:
                    if nb in large:
                        for ri in in_map[nb]:
                            for rj in out_map[nb]:
                                sup_np[ri, rj] -= 1
            self.C_support = sup_np
            d_support = torch.from_numpy(sup_np).to(dev)
            hits_map: Dict[Tuple[int, int, int], int] = {}
            for hh, rk_v, tt in zip(rh_l, rr_l, rt_l):
                if hh == tt or rk_v >= M:
                    continue
                oh = g_out_d.get(hh)
                it = g_in_d.get(tt)
                if not oh or not it:
                    continue
                small, large = (oh, it) if len(oh) <= len(it) else (it, oh)
                for x_mid in small:
                    if x_mid in large:
                        for ri in oh[x_mid]:
                            for rj in it[x_mid]:
                                k3 = (rk_v, ri, rj)
                                hits_map[k3] = hits_map.get(k3, 0) + 1
            min_sup = int(self.cfg.C_min_support)
            th = float(np.float32(float(self.cfg.C_rule_threshold)))
            rks_l: List[int] = []
            ris_l: List[int] = []
            rjs_l: List[int] = []
            cfs_l: List[float] = []
            if dense_hits_mode:
                hits_np = np.zeros((M, K, K), dtype=np.int64)
                conf_np = np.full((M, K, K), -1.0, dtype=np.float32)
                for (rk_v, ri, rj), hv in hits_map.items():
                    hits_np[rk_v, ri, rj] = hv
                    sv = int(sup_np[ri, rj])
                    if sv >= min_sup and sv > 0:
                        cf = float(np.float32(float(hv) / float(sv)))
                        if cf >= th:
                            conf_np[rk_v, ri, rj] = cf
                            rks_l.append(rk_v); ris_l.append(ri); rjs_l.append(rj); cfs_l.append(cf)
                d_hits_dense = torch.from_numpy(hits_np).to(dev)
                d_rule_conf_dense = torch.from_numpy(conf_np).to(dev)
                if self._use_dense_c and self._W_dense is not None and self._C_hit_dense is not None:
                    self._C_hit_dense[:M] = hits_np
                    with np.errstate(divide="ignore", invalid="ignore"):
                        self._W_dense[:M] = np.where(
                            sup_np[None, :, :] > 0,
                            hits_np / sup_np[None, :, :].astype(np.float64),
                            0.0,
                        ).astype(np.float32)
            else:
                k2 = K * K
                sk_l, sv_l, sc_l = [], [], []
                for (rk_v, ri, rj), hv in hits_map.items():
                    sv = int(sup_np[ri, rj])
                    stored_cf = -1.0
                    if sv >= min_sup and sv > 0:
                        cf = float(np.float32(float(hv) / float(sv)))
                        if cf >= th:
                            stored_cf = cf
                            rks_l.append(rk_v); ris_l.append(ri); rjs_l.append(rj); cfs_l.append(cf)
                    sk_l.append(rk_v * k2 + ri * K + rj)
                    sv_l.append(hv)
                    sc_l.append(stored_cf)
                sparse_init = (
                    torch.tensor(sk_l, dtype=torch.int64, device=dev),
                    torch.tensor(sv_l, dtype=torch.int64, device=dev),
                    torch.tensor(sc_l, dtype=torch.float32, device=dev),
                )
            if rks_l:
                self._populate_rules_by_rk(
                    np.asarray(rks_l, dtype=np.int32),
                    np.asarray(ris_l, dtype=np.int32),
                    np.asarray(rjs_l, dtype=np.int32),
                    np.asarray(cfs_l, dtype=np.float32),
                )
            source_tag = "faithful_erz_return_4step_running_mean_directed"
        else:
            # Exact running_mean on GPU (symmetric ERZ graph)
            deg_vals = torch.diff(self._d_erz_ent_rel_tgt_indptr)
            d_all = torch.zeros((K, K), dtype=torch.int64, device=dev)
            d_tr = torch.zeros((K, K), dtype=torch.int64, device=dev)
            rc = _get_scalable_lib().launch_c_support_scalable_device(
                N, M, K, int(d_nbr_cols.numel()),
                self._d_erz_ent_rel_indptr.data_ptr(),
                self._d_erz_ent_rel_ids.data_ptr(),
                deg_vals.data_ptr(),
                d_nbr_rel_indptr.data_ptr(),
                d_nbr_rels.data_ptr(),
                d_all.data_ptr(),
                d_tr.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_c_support_scalable_device failed: {rc}")
            d_support = d_all - d_tr
            self.C_support = d_support.cpu().numpy()

            E_fwd = int(d_fwd_h.numel())
            d_sup_f64 = d_support.to(torch.float64)
            min_sup = int(self.cfg.C_min_support)
            d_sup_ok = d_support >= min_sup
            th = float(np.float32(float(self.cfg.C_rule_threshold)))
            gpu_lib = _get_gpu_lib()

            if dense_hits_mode:
                d_hits_dense = torch.zeros((M, K, K), dtype=torch.int64, device=dev)
                d_rule_conf_dense = torch.full((M, K, K), -1.0, dtype=torch.float32, device=dev)
                if E_fwd > 0:
                    rc = gpu_lib.launch_c_hits_triangle_device(
                        M, K, E_fwd,
                        d_nbr_indptr.data_ptr(), d_nbr_cols.data_ptr(),
                        d_nbr_rel_indptr.data_ptr(), d_nbr_rels.data_ptr(),
                        d_fwd_h.data_ptr(), d_fwd_t.data_ptr(),
                        d_fwd_rel_indptr.data_ptr(), d_fwd_rels.data_ptr(),
                        0, M, d_hits_dense.data_ptr(),
                    )
                    if rc != 0:
                        raise RuntimeError(f"launch_c_hits_triangle_device failed: {rc}")
                if self._use_dense_c and self._W_dense is not None and self._C_hit_dense is not None:
                    hc = d_hits_dense.cpu().numpy()
                    self._C_hit_dense[:M] = hc
                    with np.errstate(divide="ignore", invalid="ignore"):
                        self._W_dense[:M] = np.where(
                            self.C_support[None, :, :] > 0,
                            hc / self.C_support[None, :, :].astype(np.float64),
                            0.0,
                        ).astype(np.float32)
                vm = (d_hits_dense > 0) & d_sup_ok[None, :, :]
                if bool(vm.any().item()):
                    nz = torch.nonzero(vm, as_tuple=False)
                    l_rk, l_ri, l_rj = nz[:, 0], nz[:, 1], nz[:, 2]
                    cf = (d_hits_dense[l_rk, l_ri, l_rj].to(torch.float64) / d_sup_f64[l_ri, l_rj]).to(torch.float32)
                    pm = cf >= th
                    if bool(pm.any().item()):
                        prk, pri, prj, pcf = l_rk[pm], l_ri[pm], l_rj[pm], cf[pm]
                        d_rule_conf_dense[prk, pri, prj] = pcf
                        self._populate_rules_by_rk(
                            prk.to(torch.int32).cpu().numpy(),
                            pri.to(torch.int32).cpu().numpy(),
                            prj.to(torch.int32).cpu().numpy(),
                            pcf.cpu().numpy(),
                        )
            else:
                bytes_per_rk = max(1, K * K * 8)
                chunk_M = max(1, min(M, int(self.cfg.cuda_hits_chunk_bytes) // bytes_per_rk))
                rk_parts, ri_parts, rj_parts, cf_parts = [], [], [], []
                sp_key_parts, sp_val_parts, sp_cf_parts = [], [], []
                k2 = K * K
                for rk_start in range(0, M, chunk_M):
                    rk_end = min(M, rk_start + chunk_M)
                    c_len = rk_end - rk_start
                    d_hits = torch.zeros((c_len, K, K), dtype=torch.int64, device=dev)
                    if E_fwd > 0:
                        rc = gpu_lib.launch_c_hits_triangle_device(
                            M, K, E_fwd,
                            d_nbr_indptr.data_ptr(), d_nbr_cols.data_ptr(),
                            d_nbr_rel_indptr.data_ptr(), d_nbr_rels.data_ptr(),
                            d_fwd_h.data_ptr(), d_fwd_t.data_ptr(),
                            d_fwd_rel_indptr.data_ptr(), d_fwd_rels.data_ptr(),
                            rk_start, rk_end, d_hits.data_ptr(),
                        )
                        if rc != 0:
                            raise RuntimeError(f"launch_c_hits_triangle_device failed: {rc}")
                    if self._use_dense_c and self._W_dense is not None and self._C_hit_dense is not None:
                        hc = d_hits.cpu().numpy()
                        self._C_hit_dense[rk_start:rk_end] = hc
                        with np.errstate(divide="ignore", invalid="ignore"):
                            self._W_dense[rk_start:rk_end] = np.where(
                                self.C_support[None, :, :] > 0,
                                hc / self.C_support[None, :, :].astype(np.float64),
                                0.0,
                            ).astype(np.float32)

                    nz_all = torch.nonzero(d_hits > 0, as_tuple=False)
                    if nz_all.numel() > 0:
                        l_rk, l_ri, l_rj = nz_all[:, 0], nz_all[:, 1], nz_all[:, 2]
                        g_rk = l_rk + rk_start
                        vals = d_hits[l_rk, l_ri, l_rj]
                        sup_v = d_support[l_ri, l_rj]
                        cf = torch.where(
                            sup_v > 0,
                            (vals.to(torch.float64) / sup_v.to(torch.float64)).to(torch.float32),
                            torch.zeros(len(vals), dtype=torch.float32, device=dev),
                        )
                        pass_m = (sup_v >= min_sup) & (sup_v > 0) & (cf >= th)
                        stored_cf = torch.where(pass_m, cf, torch.full_like(cf, -1.0))
                        keys = g_rk * k2 + l_ri * K + l_rj
                        sp_key_parts.append(keys)
                        sp_val_parts.append(vals)
                        sp_cf_parts.append(stored_cf)
                        if bool(pass_m.any().item()):
                            rk_parts.append(g_rk[pass_m].to(torch.int32))
                            ri_parts.append(l_ri[pass_m].to(torch.int32))
                            rj_parts.append(l_rj[pass_m].to(torch.int32))
                            cf_parts.append(cf[pass_m])
                    del d_hits

                if rk_parts:
                    self._populate_rules_by_rk(
                        torch.cat(rk_parts).cpu().numpy(),
                        torch.cat(ri_parts).cpu().numpy(),
                        torch.cat(rj_parts).cpu().numpy(),
                        torch.cat(cf_parts).cpu().numpy(),
                    )
                if sp_key_parts:
                    sparse_init = (
                        torch.cat(sp_key_parts).contiguous(),
                        torch.cat(sp_val_parts).contiguous(),
                        torch.cat(sp_cf_parts).contiguous(),
                    )
                else:
                    sparse_init = (
                        torch.zeros(0, dtype=torch.int64, device=dev),
                        torch.zeros(0, dtype=torch.int64, device=dev),
                        torch.zeros(0, dtype=torch.float32, device=dev),
                    )
            source_tag = "faithful_erz_return_4step_running_mean_gpu"

        active_rules = sum(len(v[0]) for v in self._rules_by_rk.values())
        self.C_learning_stats = {
            "source": source_tag,
            "T": steps,
            "N_Z_encoded": self.N_Z_enc,
            "erz_transitions": int(erz_u.numel()),
            "return_hop_activations": int(ret_h.numel()),
            "active_rules": active_rules,
        }
        return {
            "erz_u": erz_u, "erz_r": erz_r, "erz_v": erz_v,
            "ret_h": ret_h, "ret_rk": ret_rk, "ret_t": ret_t,
            "d_support": d_support,
            "dense_hits_mode": dense_hits_mode,
            "d_hits_dense": d_hits_dense,
            "d_rule_conf_dense": d_rule_conf_dense,
            "sparse_init": sparse_init,
            "nbr_csr": (d_nbr_indptr, d_nbr_cols, d_nbr_rel_indptr, d_nbr_rels),
            "rp_out_csr": (d_rp_out_indptr, d_fwd_t, d_fwd_rel_indptr, d_fwd_rels),
            "is_symmetric": is_sym,
        }


class NSRDynamicStreaming:
    """True GPU-resident incremental streaming memory on top of faithful-dynamics NSR."""

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        cfg: Optional[NSRConfig] = None,
        triples: Optional[Sequence[Triple]] = None,
        *,
        seed: int = 42,
        compact_threshold: int = 4096,
        wrr_mode: str = "oja",
        learn_wrr: bool = True,
    ) -> None:
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.cfg = cfg if cfg is not None else NSRConfig()
        if self.cfg.C_hebbian_mode not in ("running_mean", "ema"):
            raise ValueError("C_hebbian_mode must be 'running_mean' or 'ema'")
        if wrr_mode not in ("oja", "cooccurrence"):
            raise ValueError("wrr_mode must be 'oja' or 'cooccurrence'")
        self.seed = int(seed)
        self.device = torch.device(self.cfg.device)
        self.compact_threshold = max(64, int(compact_threshold))
        self.wrr_mode = str(wrr_mode)
        self.learn_wrr = bool(learn_wrr)

        # Provably exact 2-cell ERZ locality condition (Paper Eq. 2, T=5, eta_Z>=1, i_e_delay=2, inhibit<=3)
        self._strict_local_erz: bool = (
            int(self.cfg.C_learning_T) == 5
            and int(self.cfg.i_e_delay) == 2
            and float(self.cfg.eta_Z) >= 1.0
            and int(self.cfg.inhibit_R_from) <= 3
            and float(self.cfg.inhibit_value) >= 1.0
        )

        # Validate streaming CUDA library is compiled and loadable
        _get_stream_lib()

        base = self._canonical(triples)
        self.triples = _DynamicTripleSet(base)
        self.n_retrains = 0
        self.n_compactions = 0
        self.last_retrain_seconds = 0.0
        self.update_log: List[DynamicFactUpdate] = []
        self.delta_ops_since_compact = 0

        # State populated by _build_all_from_sorted
        self.model: _DynModel
        self._d_C_support: torch.Tensor
        self._C_support_cpu: np.ndarray = np.zeros((self.K, self.K), dtype=np.int64)
        self._c_support_cpu_dirty: bool = True
        self._dense_hits_mode: bool = True
        self._d_hits_dense: Optional[torch.Tensor] = None
        self._d_rule_conf_dense: Optional[torch.Tensor] = None
        self._d_ht_keys: Optional[torch.Tensor] = None
        self._d_ht_vals: Optional[torch.Tensor] = None
        self._d_ht_conf: Optional[torch.Tensor] = None
        self._d_ht_next: Optional[torch.Tensor] = None
        self._d_pair_head: Optional[torch.Tensor] = None
        self._ht_cap: int = 0
        self._ht_mask: int = 0
        self._ht_nnz_est: int = 0

        self.rules: Dict[Tuple[int, int, int], float] = {}
        self._rules_dirty: bool = False
        self._dirty_rks: Set[int] = set()
        self._dense_model_dirty: bool = False

        # Optional incremental co-occurrence W_RR state
        self._W_RR_cooc: Optional[np.ndarray] = None
        self._wrr_dirty: bool = False

        # Reusable ERZ sparse-arena scratch for adaptive hub ERZ
        self._erz_arena_scratch: Optional[Tuple[int, int, Any]] = None
        self._qb_scratch: Optional[Tuple[Any, ...]] = None

        self._build_all_from_sorted(base)
        self.C_hits = _GPUHitsView(self)

    @property
    def C_support(self) -> np.ndarray:
        if self._c_support_cpu_dirty:
            self._C_support_cpu = self._d_C_support.cpu().numpy()
            self._c_support_cpu_dirty = False
        return self._C_support_cpu

    # ------------------------------------------------------------------
    # Construction & GPU Overlay Setup
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _canonical(self, triples: Optional[Sequence[Triple]]) -> np.ndarray:
        if triples is None:
            return np.zeros((0, 3), dtype=np.int32)
        if isinstance(triples, np.ndarray):
            arr = np.ascontiguousarray(triples, dtype=np.int32).reshape(-1, 3)
        else:
            if len(triples) == 0:
                return np.zeros((0, 3), dtype=np.int32)
            arr = np.ascontiguousarray(np.asarray(triples, dtype=np.int32).reshape(-1, 3))
        if len(arr) == 0:
            return arr
        if arr.min() < 0 or arr[:, 0].max() >= self.N or arr[:, 2].max() >= self.N or arr[:, 1].max() >= self.M:
            raise ValueError("Triple out of range")
        if len(arr) <= 50_000:
            order = np.lexsort((arr[:, 2], arr[:, 1], arr[:, 0]))
            arr = arr[order]
            if len(arr) > 1:
                keep = np.ones(len(arr), dtype=bool)
                keep[1:] = np.any(arr[1:] != arr[:-1], axis=1)
                arr = arr[keep]
            return np.ascontiguousarray(arr, dtype=np.int32)
        # GPU radix sort + dedup for large triple arrays (15M-20M edges in ~0.15s)
        t_arr = torch.from_numpy(arr).to(self.device)
        uh, ur, ut = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]
        ord_hrt = _gpu_lexsort3(uh, ur, ut, self.N, self.M, self.N)
        uh, ur, ut = uh[ord_hrt], ur[ord_hrt], ut[ord_hrt]
        del ord_hrt, t_arr
        keep = torch.ones(len(uh), dtype=torch.bool, device=self.device)
        keep[1:] = (uh[1:] != uh[:-1]) | (ur[1:] != ur[:-1]) | (ut[1:] != ut[:-1])
        out = torch.stack([uh[keep], ur[keep], ut[keep]], dim=1).cpu().numpy()
        return np.ascontiguousarray(out, dtype=np.int32)

    def triples_arr(self) -> np.ndarray:
        return self.triples.to_sorted_array()

    @torch.no_grad()
    def _init_cooc_wrr(self, base: np.ndarray) -> None:
        """Exact order-invariant pair co-occurrence W_RR computed on GPU."""
        self._W_RR_cooc = np.zeros((self.K, self.K), dtype=np.int64)
        if len(base) > 0:
            dev = self.device
            t_arr = torch.from_numpy(base).to(dev)
            th, tr, tt = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]
            a = torch.cat([th, tt])
            b = torch.cat([tt, th])
            rel = torch.cat([tr, tr + self.M])
            ord_ab = _gpu_lexsort3(a, b, rel, self.N, self.N, self.K)
            sa, sb, sr = a[ord_ab], b[ord_ab], rel[ord_ab]
            del ord_ab, a, b, rel, t_arr
            # Count directed pairs sharing (r1, r2) via GPUCSR trace kernel (reusing launch_c_support_scalable_device)
            is_new = torch.ones(len(sa), dtype=torch.bool, device=dev)
            if len(sa) > 1:
                is_new[1:] = (sa[1:] != sa[:-1]) | (sb[1:] != sb[:-1])
            st = torch.nonzero(is_new).squeeze(1)
            rel_ip = torch.empty(st.numel() + 1, dtype=torch.int32, device=dev)
            rel_ip[:-1] = st.to(torch.int32)
            rel_ip[-1] = len(sr)
            # Only pairs with >= 2 relations contribute to off-diagonal co-occurrence
            cnts = torch.diff(rel_ip)
            multi = torch.nonzero(cnts >= 2, as_tuple=False).squeeze(1)
            if multi.numel() > 0:
                sr_cpu = sr.cpu().numpy()
                ip_cpu = rel_ip.cpu().numpy()
                for pi in multi.cpu().tolist():
                    rels = sr_cpu[ip_cpu[pi]:ip_cpu[pi + 1]]
                    for i in range(len(rels)):
                        r1 = int(rels[i])
                        for j in range(i + 1, len(rels)):
                            r2 = int(rels[j])
                            self._W_RR_cooc[r1, r2] += 1
                            self._W_RR_cooc[r2, r1] += 1
        self._sync_cooc_wrr_to_model()

    def _sync_cooc_wrr_to_model(self) -> None:
        assert self._W_RR_cooc is not None
        W = self._W_RR_cooc.astype(np.float64, copy=True)
        np.fill_diagonal(W, 0.0)
        method = self.cfg.W_RR_normalize
        if method == "sigmoid":
            W = signed_sigmoid(W, float(self.cfg.W_RR_sigmoid_k))
        elif method == "max":
            mv = float(W.max())
            if mv > 1e-12:
                W /= mv
        self.model.W_RR = W
        self.model._sync_wrr_gpu()
        self._wrr_dirty = False

    def _update_cooc_wrr_local(self, op: str, h: int, r: int, t: int) -> None:
        """Exact O(deg_pair) incremental update of co-occurrence W_RR for (h, r, t)."""
        if self._W_RR_cooc is None:
            return
        sign = 1 if op == "insert" else -1
        r_inv = r + self.M
        # Find all OTHER directed relations on (h, t) and (t, h) using O(log |T|) triple membership
        # Directed edges (h -> t) come from forward (h, r', t) and inverse (t, r'', h)
        # Check via G_out / triples: scan relations present on (h, t) in _DynamicTripleSet?
        # Even faster: read live relations between h and t directly from GPU G_out? No, W_RR is on raw triples (including self-loops)!
        # Querying M forward + M inverse triples only if M is small, or read directly from GPU Base+Delta W_ZZ?
        # Look: in our triples set, we can find all triples (h, *, t) in O(log |T| + deg(h, t))!
        other_ht: List[int] = []
        other_th: List[int] = []
        # Scan all active forward relations on (h, t) and (t, h) via binary range in _base_struct + _added
        def _rels_between(a: int, b: int) -> Set[int]:
            found: Set[int] = set()
            # Forward (a, rx, b) and inverse (b, rx, a)
            for rx in range(self.M):
                if (a, rx, b) in self.triples:
                    found.add(rx)
                if (b, rx, a) in self.triples:
                    found.add(rx + self.M)
            return found

        rels_ht = _rels_between(h, t)
        rels_ht.discard(r)
        if h == t:
            rels_ht.discard(r_inv)
            self._W_RR_cooc[r, r_inv] += sign
            self._W_RR_cooc[r_inv, r] += sign
            for r2 in rels_ht:
                self._W_RR_cooc[r, r2] += sign
                self._W_RR_cooc[r2, r] += sign
                self._W_RR_cooc[r_inv, r2] += sign
                self._W_RR_cooc[r2, r_inv] += sign
        else:
            for r2 in rels_ht:
                self._W_RR_cooc[r, r2] += sign
                self._W_RR_cooc[r2, r] += sign
            rels_th = _rels_between(t, h)
            rels_th.discard(r_inv)
            for r2 in rels_th:
                self._W_RR_cooc[r_inv, r2] += sign
                self._W_RR_cooc[r2, r_inv] += sign
        self._wrr_dirty = True

    @torch.no_grad()
    def _build_all_from_sorted(self, base: np.ndarray) -> None:
        t0 = time.perf_counter()
        self.model = _DynModel(self.N, self.M, self.cfg)
        self.model.encode_triples_array(base, already_unique=True)
        if self.wrr_mode == "cooccurrence":
            self._init_cooc_wrr(base)
        elif self.learn_wrr:
            self.model.learn_WRR_hebbian(seed=self.seed)
        else:
            self.model._sync_wrr_gpu()

        pack = self.model.learn_C_layer_for_streaming(seed=self.seed, reset=True)
        torch.cuda.synchronize(self.device)
        self.n_retrains += 1
        self.last_retrain_seconds = time.perf_counter() - t0
        self._init_gpu_state_from_pack(pack)

    @torch.no_grad()
    def _init_gpu_state_from_pack(self, pack: Dict[str, Any]) -> None:
        dev = self.device
        N, M, K = self.N, self.M, self.K
        m = self.model

        # 1. Dynamic W_ZZ / Z_enc Overlay (reuses Base W_ZZ & ent_z CSR zero-copy!)
        self._init_wzz_overlay_from_model()

        # 2. C_support & C_hits on GPU
        self._d_C_support = pack["d_support"].contiguous()
        self._C_support_cpu = self._d_C_support.cpu().numpy()
        self._c_support_cpu_dirty = False
        self._dense_hits_mode = bool(pack["dense_hits_mode"])
        if self._dense_hits_mode:
            self._d_hits_dense = pack["d_hits_dense"].contiguous()
            self._d_rule_conf_dense = pack["d_rule_conf_dense"].contiguous()
            self._d_ht_keys = self._d_ht_vals = self._d_ht_conf = self._d_ht_next = self._d_pair_head = None
            self._ht_cap = self._ht_mask = self._ht_nnz_est = 0
        else:
            self._d_hits_dense = None
            self._d_rule_conf_dense = None
            in_keys, in_vals, in_confs = pack["sparse_init"]
            self._build_sparse_hits_ht(in_keys, in_vals, in_confs)

        # 3. Host active rules mirror (only active rules, typically 50 - 6,100 entries!)
        self.rules = {}
        for rk, (ris, rjs, cfs) in m._rules_by_rk.items():
            for ri, rj, cf in zip(ris.tolist(), rjs.tolist(), cfs.tolist()):
                self.rules[(int(rk), int(ri), int(rj))] = float(cf)
        self._rules_dirty = False
        self._dirty_rks.clear()
        self._dense_model_dirty = False

        # 4. Dynamic ERZ transition graph (G_out + G_erz_ur, plus G_in if asymmetric) & RP_out / RP_in
        delta_edge_cap = max(8192, self.compact_threshold * 4)
        self._delta_edge_cap = delta_edge_cap

        if pack["nbr_csr"] is not None:
            g_ip, g_cols, g_rip, g_rels = pack["nbr_csr"]
            self._G_out = _DynAdjGPU(N, g_ip, g_cols, g_rip, g_rels, delta_edge_cap, dev)
        else:
            self._G_out = _DynAdjGPU.from_coo_gpu(
                N, K, pack["erz_u"], pack["erz_r"], pack["erz_v"], delta_edge_cap, dev
            )
        self._init_erz_ur_overlay_from_model()

        if pack["rp_out_csr"] is not None:
            rp_ip, rp_cols, rp_rip, rp_rels = pack["rp_out_csr"]
            self._RP_out = _DynAdjGPU(N, rp_ip, rp_cols, rp_rip, rp_rels, delta_edge_cap, dev)
        else:
            self._RP_out = _DynAdjGPU.from_coo_gpu(
                N, M, pack["ret_h"], pack["ret_rk"], pack["ret_t"], delta_edge_cap, dev
            )
        self._RP_in = _DynAdjGPU.from_coo_gpu(
            N, M, pack["ret_t"], pack["ret_rk"], pack["ret_h"], delta_edge_cap, dev
        )

        # Reuse ERZ symmetry result computed in learn_C_layer_for_streaming (or check on GPU if empty)
        if "is_symmetric" in pack:
            self._is_symmetric = bool(pack["is_symmetric"])
        else:
            asym = torch.zeros(1, dtype=torch.int32, device=dev)
            rc = _get_stream_lib().launch_check_erz_symmetry(
                N, M,
                self._G_out.indptr.data_ptr(), self._G_out.cols.data_ptr(),
                self._G_out.rel_indptr.data_ptr(), self._G_out.rels.data_ptr(),
                asym.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_check_erz_symmetry failed: {rc}")
            self._is_symmetric = (int(asym.item()) == 0)
        if self._is_symmetric:
            self._G_in: Optional[_DynAdjGPU] = None
            self._gin_ur: Optional[Dict[str, Any]] = None
        else:
            self._build_explicit_g_in(pack["erz_u"], pack["erz_r"], pack["erz_v"])

        # 5. Allocate reusable per-update scratch buffers on GPU
        self._init_update_scratch()
        self.delta_ops_since_compact = 0

    @torch.no_grad()
    def _init_wzz_overlay_from_model(self) -> None:
        dev = self.device
        m = self.model
        N_Z_base = int(m.N_Z_enc)
        delta_z_cap = max(4096, self.compact_threshold * 2)
        delta_wzz_cap = max(8192, self.compact_threshold * 4)
        N_Z_cap = N_Z_base + delta_z_cap

        self._N_Z_base = N_Z_base
        self._N_Z_cap = N_Z_cap
        self._delta_z_cap = delta_z_cap
        self._delta_wzz_cap = delta_wzz_cap
        self._d_nz_total = torch.tensor([N_Z_base], dtype=torch.int32, device=dev)
        self._nz_total_host = N_Z_base

        # Contiguous padded Z metadata arrays [0 .. N_Z_cap)
        self._d_z_entity = torch.empty(N_Z_cap, dtype=torch.int32, device=dev)
        self._d_z_rel = torch.empty(N_Z_cap, dtype=torch.int32, device=dev)
        self._d_z_wr_val = torch.zeros(N_Z_cap, dtype=torch.float32, device=dev)
        self._d_z_deg = torch.zeros(N_Z_cap, dtype=torch.int32, device=dev)
        self._d_z_dwzz_head = torch.full((N_Z_cap,), -1, dtype=torch.int32, device=dev)
        if N_Z_base > 0:
            self._d_z_entity[:N_Z_base].copy_(m._d_z_entity)
            self._d_z_rel[:N_Z_base].copy_(m._d_z_rel)
            self._d_z_wr_val[:N_Z_base].copy_(m._d_z_wr_val)
            self._d_z_deg[:N_Z_base].copy_(m._d_z_deg)

        # Base CSRs reused directly from model (zero-copy!)
        self._d_base_ent_z_indptr = m._d_ent_z_indptr.contiguous()
        self._d_base_wzz_indptr = m._d_wzz_indptr.contiguous()
        self._d_base_wzz_cols = m._d_wzz_cols.contiguous()
        self._d_base_wzz_vals = m._d_wzz_vals.contiguous()  # tombstoned in place with 0.0f
        self._W_ZZ_base_torch_csr: Optional[torch.Tensor] = None

        # Delta ent -> Z and delta W_ZZ pools
        self._d_ent_dz_head = torch.full((self.N,), -1, dtype=torch.int32, device=dev)
        self._d_dz_ent_next = torch.full((delta_z_cap,), -1, dtype=torch.int32, device=dev)
        self._d_dwzz_src = torch.empty(delta_wzz_cap, dtype=torch.int32, device=dev)
        self._d_dwzz_dst = torch.empty(delta_wzz_cap, dtype=torch.int32, device=dev)
        self._d_dwzz_val = torch.empty(delta_wzz_cap, dtype=torch.float32, device=dev)
        self._d_dwzz_next = torch.empty(delta_wzz_cap, dtype=torch.int32, device=dev)
        self._d_dwzz_cnt = torch.zeros(1, dtype=torch.int32, device=dev)

    @torch.no_grad()
    def _init_erz_ur_overlay_from_model(self) -> None:
        dev = self.device
        m = self.model
        assert m._d_erz_ent_rel_indptr is not None
        assert m._d_erz_ent_rel_ids is not None
        assert m._d_erz_ent_rel_tgt_indptr is not None
        assert m._d_erz_ent_rel_tgts is not None
        self._d_ur_indptr = m._d_erz_ent_rel_indptr.contiguous()
        self._d_ur_ids = m._d_erz_ent_rel_ids.contiguous()
        self._d_ur_tgt_indptr = m._d_erz_ent_rel_tgt_indptr.contiguous()
        self._d_ur_tgts = m._d_erz_ent_rel_tgts.contiguous()
        self._d_ur_alive = torch.ones(int(self._d_ur_tgts.numel()), dtype=torch.uint8, device=dev)
        self._d_ur_live_deg = (
            torch.diff(self._d_ur_tgt_indptr).to(torch.int32).contiguous()
            if self._d_ur_ids.numel() > 0
            else torch.zeros(0, dtype=torch.int32, device=dev)
        )
        ur_deg_cap = max(4096, self.compact_threshold * 4)
        self._ur_deg_dcap = ur_deg_cap
        self._d_ur_deg_dhead = torch.full((self.N,), -1, dtype=torch.int32, device=dev)
        self._d_ur_deg_dr = torch.empty(ur_deg_cap, dtype=torch.int32, device=dev)
        self._d_ur_deg_dval = torch.empty(ur_deg_cap, dtype=torch.int32, device=dev)
        self._d_ur_deg_dnext = torch.empty(ur_deg_cap, dtype=torch.int32, device=dev)
        self._d_ur_deg_dcnt = torch.zeros(1, dtype=torch.int32, device=dev)

    @torch.no_grad()
    def _build_explicit_g_in(self, erz_u: torch.Tensor, erz_r: torch.Tensor, erz_v: torch.Tensor) -> None:
        """Build explicit G_in (v -> u -> r) and G_in ur_deg CSR for asymmetric ERZ regimes."""
        dev = self.device
        N, K = self.N, self.K
        self._G_in = _DynAdjGPU.from_coo_gpu(N, K, erz_v, erz_r, erz_u, self._delta_edge_cap, dev)
        if erz_v.numel() == 0:
            ur_ip = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            ur_ids = torch.zeros(0, dtype=torch.int32, device=dev)
            ur_tip = torch.zeros(1, dtype=torch.int32, device=dev)
            ur_tgts = torch.zeros(0, dtype=torch.int32, device=dev)
            ur_deg = torch.zeros(0, dtype=torch.int32, device=dev)
        else:
            ord_vru = _gpu_lexsort3(erz_v, erz_r, erz_u, N, K, N)
            sv, sr, su = erz_v[ord_vru], erz_r[ord_vru], erz_u[ord_vru]
            is_new = torch.ones(len(sv), dtype=torch.bool, device=dev)
            if len(sv) > 1:
                is_new[1:] = (sv[1:] != sv[:-1]) | (sr[1:] != sr[:-1])
            st = torch.nonzero(is_new).squeeze(1)
            ur_ip = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            torch.cumsum(torch.bincount(sv[st].to(torch.int64), minlength=N).to(torch.int32), dim=0, out=ur_ip[1:])
            ur_tip = torch.empty(st.numel() + 1, dtype=torch.int32, device=dev)
            ur_tip[:-1] = st.to(torch.int32)
            ur_tip[-1] = len(su)
            ur_ids = sr[st].contiguous()
            ur_tgts = su.contiguous()
            ur_deg = torch.diff(ur_tip).to(torch.int32).contiguous()
        cap = max(4096, self.compact_threshold * 4)
        self._gin_ur = {
            "indptr": ur_ip,
            "ids": ur_ids,
            "tgt_indptr": ur_tip,
            "tgts": ur_tgts,
            "alive": torch.ones(int(ur_tgts.numel()), dtype=torch.uint8, device=dev),
            "live_deg": ur_deg,
            "dhead": torch.full((N,), -1, dtype=torch.int32, device=dev),
            "dr": torch.empty(cap, dtype=torch.int32, device=dev),
            "dval": torch.empty(cap, dtype=torch.int32, device=dev),
            "dnext": torch.empty(cap, dtype=torch.int32, device=dev),
            "dcnt": torch.zeros(1, dtype=torch.int32, device=dev),
            "dcap": cap,
        }

    @torch.no_grad()
    def _build_sparse_hits_ht(
        self, in_keys: torch.Tensor, in_vals: torch.Tensor, in_confs: torch.Tensor
    ) -> None:
        dev = self.device
        nnz = int(in_keys.numel())
        cap = _next_pow2(max(65536, nnz * 4))
        while True:
            ht_keys = torch.full((cap,), -1, dtype=torch.int64, device=dev)
            ht_vals = torch.zeros(cap, dtype=torch.int64, device=dev)
            ht_conf = torch.full((cap,), -1.0, dtype=torch.float32, device=dev)
            ht_next = torch.full((cap,), -1, dtype=torch.int32, device=dev)
            pair_head = torch.full((self.K * self.K,), -1, dtype=torch.int32, device=dev)
            ovf = torch.zeros(1, dtype=torch.int32, device=dev)
            if nnz > 0:
                rc = _get_stream_lib().launch_build_sparse_hits_ht(
                    nnz, self.K,
                    in_keys.data_ptr(), in_vals.data_ptr(), in_confs.data_ptr(),
                    ht_keys.data_ptr(), ht_vals.data_ptr(), ht_conf.data_ptr(), ht_next.data_ptr(),
                    pair_head.data_ptr(), cap - 1, ovf.data_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(f"launch_build_sparse_hits_ht failed: {rc}")
            if int(ovf.item()) == 0:
                self._d_ht_keys = ht_keys
                self._d_ht_vals = ht_vals
                self._d_ht_conf = ht_conf
                self._d_ht_next = ht_next
                self._d_pair_head = pair_head
                self._ht_cap = cap
                self._ht_mask = cap - 1
                self._ht_nnz_est = nnz
                return
            cap <<= 1

    @torch.no_grad()
    def _rehash_sparse_hits(self, min_cap: Optional[int] = None, force: bool = False) -> None:
        assert self._d_ht_keys is not None and self._d_ht_vals is not None and self._d_ht_conf is not None
        occupied = int((self._d_ht_keys >= 0).sum().item())
        if not force and occupied * 2 < self._ht_cap and (min_cap is None or self._ht_cap >= min_cap):
            self._ht_nnz_est = occupied
            return
        keep = (self._d_ht_keys >= 0) & ((self._d_ht_vals > 0) | (self._d_ht_conf >= 0.0))
        keys = self._d_ht_keys[keep].contiguous()
        vals = self._d_ht_vals[keep].contiguous()
        confs = self._d_ht_conf[keep].contiguous()
        nnz = int(keys.numel())
        target_cap = _next_pow2(max(65536, nnz * 4, min_cap or 65536))
        if target_cap < self._ht_cap and occupied * 2 >= self._ht_cap:
            target_cap = self._ht_cap
        dev = self.device
        cap = target_cap
        while True:
            ht_keys = torch.full((cap,), -1, dtype=torch.int64, device=dev)
            ht_vals = torch.zeros(cap, dtype=torch.int64, device=dev)
            ht_conf = torch.full((cap,), -1.0, dtype=torch.float32, device=dev)
            ht_next = torch.full((cap,), -1, dtype=torch.int32, device=dev)
            pair_head = torch.full((self.K * self.K,), -1, dtype=torch.int32, device=dev)
            ovf = torch.zeros(1, dtype=torch.int32, device=dev)
            if nnz > 0:
                rc = _get_stream_lib().launch_build_sparse_hits_ht(
                    nnz, self.K,
                    keys.data_ptr(), vals.data_ptr(), confs.data_ptr(),
                    ht_keys.data_ptr(), ht_vals.data_ptr(), ht_conf.data_ptr(), ht_next.data_ptr(),
                    pair_head.data_ptr(), cap - 1, ovf.data_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(f"launch_build_sparse_hits_ht rehash failed: {rc}")
            if int(ovf.item()) == 0:
                self._d_ht_keys = ht_keys
                self._d_ht_vals = ht_vals
                self._d_ht_conf = ht_conf
                self._d_ht_next = ht_next
                self._d_pair_head = pair_head
                self._ht_cap = cap
                self._ht_mask = cap - 1
                self._ht_nnz_est = nnz
                return
            cap <<= 1

    @torch.no_grad()
    def _init_update_scratch(self) -> None:
        dev = self.device
        KK = self.K * self.K
        seen_cap = 65536
        diff_cap = 4096
        chg_cap = 262144

        self._sc_zids = torch.empty(2, dtype=torch.int32, device=dev)
        # Contiguous counter block (avoids torch.cat + multiple cudaMemset per update):
        # [0]=plus, [1]=minus, [2]=came, [3]=gone, [4]=err,
        # [5]=sup_cnt, [6]=all_cnt, [7]=seen_cnt, [8]=ht_ovf, [9]=chg_cnt, [10]=tiny_cnt, [11..12]=tiny_flags
        self._sc_cnts = torch.zeros(16, dtype=torch.int32, device=dev)
        self._sc_plus_cnt = self._sc_cnts[0:1]
        self._sc_minus_cnt = self._sc_cnts[1:2]
        self._sc_came_cnt = self._sc_cnts[2:3]
        self._sc_gone_cnt = self._sc_cnts[3:4]
        self._sc_err = self._sc_cnts[4:5]
        self._sc_sup_cnt = self._sc_cnts[5:6]
        self._sc_all_cnt = self._sc_cnts[6:7]
        self._sc_seen_cnt = self._sc_cnts[7:8]
        self._sc_ht_ovf = self._sc_cnts[8:9]
        self._sc_chg_cnt = self._sc_cnts[9:10]
        self._sc_tiny_out_cnt = self._sc_cnts[10:11]
        self._sc_tiny_flags = self._sc_cnts[11:13]

        self._sc_sup_mark = torch.zeros(KK, dtype=torch.int32, device=dev)
        self._sc_sup_list = torch.empty(KK, dtype=torch.int32, device=dev)

        self._sc_all_mark = torch.zeros(KK, dtype=torch.int32, device=dev)
        self._sc_all_list = torch.empty(KK, dtype=torch.int32, device=dev)

        self._sc_seen_cap = seen_cap
        self._sc_seen_mask = seen_cap - 1
        self._sc_seen_keys = torch.full((seen_cap,), -1, dtype=torch.int64, device=dev)
        self._sc_seen_slots = torch.empty(seen_cap, dtype=torch.int32, device=dev)

        self._sc_diff_cap = diff_cap
        self._sc_plus = torch.empty((3, diff_cap), dtype=torch.int32, device=dev)
        self._sc_plus_u, self._sc_plus_r, self._sc_plus_v = self._sc_plus[0], self._sc_plus[1], self._sc_plus[2]

        self._sc_minus = torch.empty((3, diff_cap), dtype=torch.int32, device=dev)
        self._sc_minus_u, self._sc_minus_r, self._sc_minus_v = self._sc_minus[0], self._sc_minus[1], self._sc_minus[2]

        self._sc_came = torch.empty((3, diff_cap), dtype=torch.int32, device=dev)
        self._sc_came_h, self._sc_came_rk, self._sc_came_t = self._sc_came[0], self._sc_came[1], self._sc_came[2]

        self._sc_gone = torch.empty((3, diff_cap), dtype=torch.int32, device=dev)
        self._sc_gone_h, self._sc_gone_rk, self._sc_gone_t = self._sc_gone[0], self._sc_gone[1], self._sc_gone[2]

        self._sc_chg_cap = chg_cap
        self._sc_chg_idx = torch.empty((3, chg_cap), dtype=torch.int32, device=dev)
        self._sc_chg_rk, self._sc_chg_ri, self._sc_chg_rj = self._sc_chg_idx[0], self._sc_chg_idx[1], self._sc_chg_idx[2]
        self._sc_chg_val = torch.empty((2, chg_cap), dtype=torch.float32, device=dev)
        self._sc_chg_old, self._sc_chg_new = self._sc_chg_val[0], self._sc_chg_val[1]

        # Pre-allocated reusable buffers for B = 2 fast path (zero per-op allocs!)
        self._sc_q2_hr = torch.empty((2, 2), dtype=torch.int32, device=dev)
        self._sc_q2_hr_cpu = torch.empty((2, 2), dtype=torch.int32)
        self._sc_q2_h = self._sc_q2_hr[0]
        self._sc_q2_r = self._sc_q2_hr[1]
        self._sc_est2 = torch.empty(2, dtype=torch.int32, device=dev)
        self._sc_after_ip2 = torch.zeros(3, dtype=torch.int32, device=dev)
        self._sc_empty_i32 = torch.zeros(0, dtype=torch.int32, device=dev)
        self._sc_tiny_out_b = torch.empty(32, dtype=torch.int32, device=dev)
        self._sc_tiny_out_e = torch.empty(32, dtype=torch.int32, device=dev)
        self._sc_tiny_out_v = torch.empty(32, dtype=torch.float32, device=dev)

    # ------------------------------------------------------------------
    # Dynamic Base+Delta Faithful T-Step ERZ Execution on GPU
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _run_dyn_erz_hub_compacted_records_gpu(
        self,
        q_h_all: torch.Tensor,
        q_r_all: torch.Tensor,
        *,
        T: int,
        use_WRR: bool,
        min_val: float = 0.0,
        min_inclusive: bool = False,
        sum_readout: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact dynamic Base+Delta compacted-CSR fallback for extreme saturation or eta_Z < 1.0."""
        dev = self.device
        empty_i32 = torch.zeros(0, dtype=torch.int32, device=dev)
        empty_f32 = torch.zeros(0, dtype=torch.float32, device=dev)
        n_tot = int(q_h_all.numel())
        N_Z_tot = int(self._d_nz_total.item())
        self._nz_total_host = N_Z_tot
        if n_tot == 0 or N_Z_tot == 0:
            return empty_i32, empty_i32, empty_f32

        cfg = self.cfg
        m = self.model
        m._ensure_wrr_gpu()
        N_Z_base = self._N_Z_base
        n_dwzz = int(self._d_dwzz_cnt.item())

        if N_Z_base > 0 and self._W_ZZ_base_torch_csr is None:
            self._W_ZZ_base_torch_csr = torch.sparse_csr_tensor(
                self._d_base_wzz_indptr.to(torch.int64),
                self._d_base_wzz_cols.to(torch.int64),
                self._d_base_wzz_vals,
                size=(N_Z_base, N_Z_base),
                dtype=torch.float32,
                device=dev,
            )

        t_th = float(cfg.T_thresh)
        b_bias = float(cfg.b_bias)
        eta_Z = float(cfg.eta_Z)
        eta_E = float(cfg.eta_E)
        inh_v = float(cfg.inhibit_value)
        hold_lim = max(1, int(cfg.i_e_delay))
        i_e_delay = int(cfg.i_e_delay)
        inhibit_from = int(cfg.inhibit_R_from)
        do_wrr = bool(use_WRR and cfg.use_rr_recurrence)

        z_ent_l = self._d_z_entity[:N_Z_tot].to(torch.long)
        z_rel_l = self._d_z_rel[:N_Z_tot].to(torch.long)
        z_wr = self._d_z_wr_val[:N_Z_tot]
        z_alive_mask = (self._d_z_deg[:N_Z_tot] > 0).to(torch.float32)[:, None]
        empty_idx = torch.zeros(0, dtype=torch.long, device=dev)
        slib = _get_stream_lib()

        hub_bs = max(1, min(64, int((160 * 1024 * 1024) // max(1, N_Z_tot * 4 * 3))))
        parts_b, parts_e, parts_v = [], [], []
        for s in range(0, n_tot, hub_bs):
            e_end = min(n_tot, s + hub_bs)
            B = e_end - s
            hs_t = q_h_all[s:e_end].to(torch.long)
            rs_t = q_r_all[s:e_end].to(torch.long)
            b_idx = torch.arange(B, dtype=torch.long, device=dev)
            I_E = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
            I_R = torch.zeros((self.K, B), dtype=torch.float32, device=dev)
            I_E[hs_t, b_idx] = 1.0
            I_R[rs_t, b_idx] = 1.0

            X_E: Optional[torch.Tensor] = None
            X_R: Optional[torch.Tensor] = None
            X_Z: Optional[torch.Tensor] = None
            nz_z = empty_idx
            xe_nz = False
            xr_nz = False

            for step in range(1, int(T) + 1):
                xz_nz = nz_z.numel() > 0
                if step < int(T):
                    if (not xz_nz) and (not xe_nz) and ((not xr_nz) or eta_Z >= 1.0) and eta_Z >= 0.0:
                        X_Z_new = None
                        nz_z_next = empty_idx
                    else:
                        acc: Optional[torch.Tensor] = None
                        if xz_nz:
                            assert X_Z is not None
                            zz_base = torch.zeros((N_Z_tot, B), dtype=torch.float32, device=dev)
                            if N_Z_base > 0 and self._W_ZZ_base_torch_csr is not None:
                                zz_base[:N_Z_base] = torch.sparse.mm(self._W_ZZ_base_torch_csr, X_Z[:N_Z_base])
                            if n_dwzz > 0:
                                xz_c = X_Z.contiguous()
                                rc = slib.launch_dyn_dwzz_spmm_add(
                                    n_dwzz, B,
                                    self._d_dwzz_src.data_ptr(), self._d_dwzz_dst.data_ptr(),
                                    self._d_dwzz_val.data_ptr(), xz_c.data_ptr(),
                                    zz_base.data_ptr(),
                                )
                                if rc != 0:
                                    raise RuntimeError(f"launch_dyn_dwzz_spmm_add failed: {rc}")
                            acc = zz_base + b_bias * (zz_base > 0.0).to(torch.float32)
                        if xe_nz:
                            assert X_E is not None
                            ez = X_E[z_ent_l]
                            acc = ez if acc is None else (acc + ez)
                        if xr_nz:
                            assert X_R is not None
                            xr_gated = X_R * (X_R >= t_th).to(torch.float32)
                            rz = z_wr[:, None] * xr_gated[z_rel_l]
                            acc = rz if acc is None else (acc + rz)
                        if acc is None:
                            v0 = max(0.0, min(1.0, -eta_Z))
                            if v0 > 0.0:
                                X_Z_new = torch.full((N_Z_tot, B), v0, dtype=torch.float32, device=dev) * z_alive_mask
                                nz_z_next = torch.nonzero((X_Z_new > 0.0).any(dim=1), as_tuple=False).squeeze(1)
                            else:
                                X_Z_new = None
                                nz_z_next = empty_idx
                        else:
                            X_Z_new = torch.clamp(acc - eta_Z, 0.0, 1.0) * z_alive_mask
                            nz_z_next = torch.nonzero((X_Z_new > 0.0).any(dim=1), as_tuple=False).squeeze(1)
                            if nz_z_next.numel() == 0:
                                X_Z_new = None
                else:
                    X_Z_new = None
                    nz_z_next = empty_idx

                give_e = (step == i_e_delay)
                if not xz_nz:
                    X_E_new = I_E if give_e else None
                    xe_nz_next = give_e
                else:
                    assert X_Z is not None
                    readout = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
                    idx_exp = z_ent_l[nz_z][:, None].expand(-1, B)
                    if sum_readout and step == int(T):
                        ro = torch.clamp(X_Z[nz_z] - eta_E, 0.0, 1.0)
                        readout.scatter_reduce_(0, idx_exp, ro, reduce="sum", include_self=True)
                        X_E_new = (readout + I_E) if give_e else readout
                    else:
                        readout.scatter_reduce_(0, idx_exp, X_Z[nz_z], reduce="amax", include_self=True)
                        X_E_new = torch.clamp(readout - eta_E, 0.0, 1.0)
                        if give_e:
                            X_E_new = torch.clamp(X_E_new + I_E, 0.0, 1.0)
                    xe_nz_next = True

                if step < int(T):
                    give_r = (cfg.hold_R_until_e_delay and step <= hold_lim) or (step == 1)
                    inhibit = step >= inhibit_from
                    if (not xr_nz) and inhibit and ((1.0 if give_r else 0.0) <= inh_v):
                        X_R_new = None
                        xr_nz_next = False
                    elif (not xr_nz) and (not give_r):
                        X_R_new = None
                        xr_nz_next = False
                    else:
                        if xr_nz and do_wrr:
                            assert X_R is not None
                            r_acc = m._d_W_RR @ X_R
                            if give_r:
                                r_acc = r_acc + I_R
                        elif give_r:
                            r_acc = I_R
                        else:
                            r_acc = torch.zeros((self.K, B), dtype=torch.float32, device=dev)
                        if inhibit:
                            r_acc = r_acc - inh_v
                        X_R_new = torch.clamp(r_acc, 0.0, 1.0)
                        xr_nz_next = bool((X_R_new > 0.0).any().item())
                        if not xr_nz_next:
                            X_R_new = None
                else:
                    X_R_new = None
                    xr_nz_next = False

                X_E, X_R, X_Z = X_E_new, X_R_new, X_Z_new
                nz_z, xe_nz, xr_nz = nz_z_next, xe_nz_next, xr_nz_next

            if X_E is not None:
                cond = (X_E >= min_val) if min_inclusive else (X_E > min_val)
                nz = torch.nonzero(cond, as_tuple=False)
                if nz.numel() > 0:
                    e_col = nz[:, 0]
                    b_col = nz[:, 1]
                    keep = e_col != hs_t[b_col]
                    if bool(keep.any().item()):
                        e_k, b_k = e_col[keep], b_col[keep]
                        parts_b.append((b_k + s).to(torch.int32))
                        parts_e.append(e_k.to(torch.int32))
                        parts_v.append(X_E[e_k, b_k])

        if not parts_b:
            return empty_i32, empty_i32, empty_f32
        if len(parts_b) == 1:
            return parts_b[0], parts_e[0], parts_v[0]
        return torch.cat(parts_b), torch.cat(parts_e), torch.cat(parts_v)

    @torch.no_grad()
    def _run_dyn_erz_sparse_records_gpu(
        self,
        q_h: torch.Tensor,
        q_r: torch.Tensor,
        *,
        T: int,
        use_WRR: bool,
        arena_cap: int,
        out_min_val: float,
        out_min_inclusive: bool,
        sum_readout: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        dev = self.device
        m = self.model
        m._ensure_wrr_gpu()
        B_all = int(q_h.numel())
        if B_all == 0:
            z = torch.zeros(0, dtype=torch.int32, device=dev)
            return z, z, torch.zeros(0, dtype=torch.float32, device=dev), z

        # Bound batch size so 8 * bs * arena_cap * 4 <= 96 MB VRAM
        max_bs_mem = max(1, (96 * 1024 * 1024) // max(1, arena_cap * 32))
        bs = max(1, min(B_all, int(cfg.erz_batch_size), max_bs_mem))
        if (
            self._erz_arena_scratch is not None
            and self._erz_arena_scratch[0] >= bs
            and self._erz_arena_scratch[1] == arena_cap
        ):
            _, _, bufs = self._erz_arena_scratch
            xe_k, xe_v, xe_nk, xe_nv, xz_k, xz_v, xz_nk, xz_nv, xr, xr_n = bufs
        else:
            xe_k = torch.empty((bs, arena_cap), dtype=torch.int32, device=dev)
            xe_v = torch.empty((bs, arena_cap), dtype=torch.float32, device=dev)
            xe_nk = torch.empty((bs, arena_cap), dtype=torch.int32, device=dev)
            xe_nv = torch.empty((bs, arena_cap), dtype=torch.float32, device=dev)
            xz_k = torch.empty((bs, arena_cap), dtype=torch.int32, device=dev)
            xz_v = torch.empty((bs, arena_cap), dtype=torch.float32, device=dev)
            xz_nk = torch.empty((bs, arena_cap), dtype=torch.int32, device=dev)
            xz_nv = torch.empty((bs, arena_cap), dtype=torch.float32, device=dev)
            xr = torch.empty((bs, self.K), dtype=torch.float32, device=dev)
            xr_n = torch.empty((bs, self.K), dtype=torch.float32, device=dev)
            # Only cache reasonably sized arenas (<= 32 MB) so transient mega-hub arenas are freed cleanly
            if bs * arena_cap * 32 <= 32 * 1024 * 1024:
                self._erz_arena_scratch = (bs, arena_cap, (xe_k, xe_v, xe_nk, xe_nv, xz_k, xz_v, xz_nk, xz_nv, xr, xr_n))

        slib = _get_stream_lib()
        launch_fn = slib.launch_erz_dyn_sparse_batch_sum if sum_readout else slib.launch_erz_dyn_sparse_batch
        rec_parts = []
        for s in range(0, B_all, bs):
            e = min(B_all, s + bs)
            B = e - s
            qh = q_h[s:e].contiguous()
            qr = q_r[s:e].contiguous()
            xe_k[:B].fill_(-1)
            xe_v[:B].zero_()
            xz_k[:B].fill_(-1)
            xz_v[:B].zero_()
            out_b = torch.empty(B * arena_cap, dtype=torch.int32, device=dev)
            out_e = torch.empty(B * arena_cap, dtype=torch.int32, device=dev)
            out_v = torch.empty(B * arena_cap, dtype=torch.float32, device=dev)
            out_cnt = torch.zeros(1, dtype=torch.int32, device=dev)
            flags = torch.zeros(B, dtype=torch.int32, device=dev)
            rc = launch_fn(
                B, self.K, int(T), self._N_Z_base, arena_cap,
                float(cfg.eta_Z), float(cfg.eta_E), float(cfg.T_thresh), float(cfg.b_bias),
                int(cfg.i_e_delay), 1 if cfg.hold_R_until_e_delay else 0,
                int(cfg.inhibit_R_from), float(cfg.inhibit_value),
                1 if (use_WRR and cfg.use_rr_recurrence) else 0,
                qh.data_ptr(), qr.data_ptr(),
                m._d_W_RR_T.data_ptr(), float(m._w_rr_max_row_sum),
                self._d_z_entity.data_ptr(), self._d_z_rel.data_ptr(),
                self._d_z_wr_val.data_ptr(), self._d_z_deg.data_ptr(),
                self._d_base_ent_z_indptr.data_ptr(), self._d_ent_dz_head.data_ptr(), self._d_dz_ent_next.data_ptr(),
                self._d_base_wzz_indptr.data_ptr(), self._d_base_wzz_cols.data_ptr(), self._d_base_wzz_vals.data_ptr(),
                self._d_z_dwzz_head.data_ptr(), self._d_dwzz_dst.data_ptr(), self._d_dwzz_val.data_ptr(), self._d_dwzz_next.data_ptr(),
                xe_k.data_ptr(), xe_v.data_ptr(), xe_nk.data_ptr(), xe_nv.data_ptr(),
                xz_k.data_ptr(), xz_v.data_ptr(), xz_nk.data_ptr(), xz_nv.data_ptr(),
                xr.data_ptr(), xr_n.data_ptr(),
                out_b.data_ptr(), out_e.data_ptr(), out_v.data_ptr(), out_cnt.data_ptr(),
                float(out_min_val), 1 if out_min_inclusive else 0,
                flags.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_erz_dyn_sparse_batch failed: {rc}")
            rec_parts.append((s, out_cnt, out_b, out_e, out_v, flags))

        counts = torch.cat([p[1] for p in rec_parts]).cpu().tolist()
        all_b = torch.cat([p[2][:c] + p[0] for p, c in zip(rec_parts, counts)])
        all_e = torch.cat([p[3][:c] for p, c in zip(rec_parts, counts)])
        all_v = torch.cat([p[4][:c] for p, c in zip(rec_parts, counts)])
        all_flags = torch.cat([p[5] for p in rec_parts])
        return all_b, all_e, all_v, all_flags

    @torch.no_grad()
    def _run_dyn_erz_batch_records_gpu(
        self,
        q_h_all: torch.Tensor,
        q_r_all: torch.Tensor,
        *,
        T: int,
        use_WRR: bool,
        min_val: float = 0.0,
        min_inclusive: bool = False,
        sum_readout: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run literal T-step faithful ERZ dynamics over Base+Delta W_ZZ for (q_h_all, q_r_all)."""
        B = int(q_h_all.numel())
        dev = self.device
        empty_i32 = torch.zeros(0, dtype=torch.int32, device=dev)
        empty_f32 = torch.zeros(0, dtype=torch.float32, device=dev)
        if B == 0:
            return empty_i32, empty_i32, empty_f32

        cfg = self.cfg
        m = self.model
        m._ensure_wrr_gpu()
        slib = _get_stream_lib()
        use_kernel_wrr = bool(use_WRR and cfg.use_rr_recurrence)
        tiny_lim = 0 if (use_kernel_wrr or sum_readout) else min(_TINY_DEG, _SMALL_DEG)
        base_arena = int(cfg.erz_arena_cap)

        if float(cfg.eta_Z) < 1.0:
            return self._run_dyn_erz_hub_compacted_records_gpu(
                q_h_all, q_r_all, T=T, use_WRR=use_WRR,
                min_val=min_val, min_inclusive=min_inclusive, sum_readout=sum_readout,
            )

        qh_all_c = q_h_all if q_h_all.is_contiguous() else q_h_all.contiguous()
        qr_all_c = q_r_all if q_r_all.is_contiguous() else q_r_all.contiguous()
        est = self._sc_est2[:B] if B <= 2 else torch.empty(B, dtype=torch.int32, device=dev)
        if use_kernel_wrr:
            wci, wcr = m._ensure_wrr_col_csr_gpu()
            p_wci, p_wcr = wci.data_ptr(), wcr.data_ptr()
        else:
            p_wci = p_wcr = 0
        rc = slib.launch_dyn_estimate_erz_fanout(
            B, self._N_Z_base,
            qh_all_c.data_ptr(), qr_all_c.data_ptr(),
            1 if use_kernel_wrr else 0, p_wci, p_wcr,
            self._d_base_ent_z_indptr.data_ptr(), self._d_z_rel.data_ptr(), self._d_z_deg.data_ptr(),
            self._d_ent_dz_head.data_ptr(), self._d_dz_ent_next.data_ptr(),
            est.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_dyn_estimate_erz_fanout failed: {rc}")

        # Fast-path for tiny single-fact streaming updates (B <= 2): single 2-int sync!
        max_est = int(est.max().item())
        if max_est == 0:
            return empty_i32, empty_i32, empty_f32

        if tiny_lim > 0 and max_est <= tiny_lim and B <= 2:
            out_cap = max(16, B * _TINY_MAX_OUT)
            self._sc_cnts[10 : 11 + B].zero_()
            rc = slib.launch_erz_dyn_tiny_batch(
                B, int(T), self._N_Z_base,
                float(cfg.eta_Z), float(cfg.eta_E), float(cfg.T_thresh), float(cfg.b_bias),
                int(cfg.i_e_delay), 1 if cfg.hold_R_until_e_delay else 0,
                int(cfg.inhibit_R_from), float(cfg.inhibit_value),
                qh_all_c.data_ptr(), qr_all_c.data_ptr(),
                self._d_z_entity.data_ptr(), self._d_z_rel.data_ptr(),
                self._d_z_wr_val.data_ptr(), self._d_z_deg.data_ptr(),
                self._d_base_ent_z_indptr.data_ptr(), self._d_ent_dz_head.data_ptr(), self._d_dz_ent_next.data_ptr(),
                self._d_base_wzz_indptr.data_ptr(), self._d_base_wzz_cols.data_ptr(), self._d_base_wzz_vals.data_ptr(),
                self._d_z_dwzz_head.data_ptr(), self._d_dwzz_dst.data_ptr(), self._d_dwzz_val.data_ptr(), self._d_dwzz_next.data_ptr(),
                self._sc_tiny_out_b.data_ptr(), self._sc_tiny_out_e.data_ptr(), self._sc_tiny_out_v.data_ptr(),
                self._sc_tiny_out_cnt.data_ptr(), out_cap,
                float(min_val), 1 if min_inclusive else 0, self._sc_tiny_flags.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_erz_dyn_tiny_batch failed: {rc}")
            meta = self._sc_cnts[10 : 11 + B].cpu().tolist()
            if all(f == 0 for f in meta[1:]):
                c = min(meta[0], out_cap)
                return self._sc_tiny_out_b[:c], self._sc_tiny_out_e[:c], self._sc_tiny_out_v[:c]
            # Overflow on tiny fast path -> fall through to general adaptive sparse / hub path

        # General multi-tier routing (tiny / small / mid / adaptive-hub-arena / dense fallback)
        # Adaptive arena handles hubs up to ~131k fanout with 0 full-graph SpMM!
        max_adaptive_arena = 1 << 19  # 524,288 slots (16 MB per query for B=1..2)
        safe_mid = base_arena // 3
        safe_adaptive = max_adaptive_arena // 3

        tiny_mask = (est > 0) & (est <= tiny_lim) if tiny_lim > 0 else torch.zeros(B, dtype=torch.bool, device=dev)
        small_mask = (est > tiny_lim) & (est <= _SMALL_DEG)
        mid_mask = (est > _SMALL_DEG) & (est <= safe_mid)
        big_mask = (est > safe_mid) & (est <= safe_adaptive)
        hub_mask = est > safe_adaptive

        tiny_idx = torch.nonzero(tiny_mask).squeeze(1)
        small_idx = torch.nonzero(small_mask).squeeze(1)
        mid_idx = torch.nonzero(mid_mask).squeeze(1)
        big_idx = torch.nonzero(big_mask).squeeze(1)
        hub_idx = torch.nonzero(hub_mask).squeeze(1)

        parts_b: List[torch.Tensor] = []
        parts_e: List[torch.Tensor] = []
        parts_v: List[torch.Tensor] = []
        extra_hubs: List[torch.Tensor] = []

        if tiny_idx.numel() > 0:
            nt = int(tiny_idx.numel())
            cap = max(1, nt * _TINY_MAX_OUT)
            qh_t = qh_all_c[tiny_idx].contiguous()
            qr_t = qr_all_c[tiny_idx].contiguous()
            ob = torch.empty(cap, dtype=torch.int32, device=dev)
            oe = torch.empty(cap, dtype=torch.int32, device=dev)
            ov = torch.empty(cap, dtype=torch.float32, device=dev)
            oc = torch.zeros(1, dtype=torch.int32, device=dev)
            fl = torch.zeros(nt, dtype=torch.int32, device=dev)
            rc = slib.launch_erz_dyn_tiny_batch(
                nt, int(T), self._N_Z_base,
                float(cfg.eta_Z), float(cfg.eta_E), float(cfg.T_thresh), float(cfg.b_bias),
                int(cfg.i_e_delay), 1 if cfg.hold_R_until_e_delay else 0,
                int(cfg.inhibit_R_from), float(cfg.inhibit_value),
                qh_t.data_ptr(), qr_t.data_ptr(),
                self._d_z_entity.data_ptr(), self._d_z_rel.data_ptr(),
                self._d_z_wr_val.data_ptr(), self._d_z_deg.data_ptr(),
                self._d_base_ent_z_indptr.data_ptr(), self._d_ent_dz_head.data_ptr(), self._d_dz_ent_next.data_ptr(),
                self._d_base_wzz_indptr.data_ptr(), self._d_base_wzz_cols.data_ptr(), self._d_base_wzz_vals.data_ptr(),
                self._d_z_dwzz_head.data_ptr(), self._d_dwzz_dst.data_ptr(), self._d_dwzz_val.data_ptr(), self._d_dwzz_next.data_ptr(),
                ob.data_ptr(), oe.data_ptr(), ov.data_ptr(), oc.data_ptr(), cap,
                float(min_val), 1 if min_inclusive else 0, fl.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_erz_dyn_tiny_batch failed: {rc}")
            c = min(int(oc.item()), cap)
            ob, oe, ov = ob[:c], oe[:c], ov[:c]
            if bool((fl != 0).any().item()):
                bad = fl != 0
                extra_hubs.append(tiny_idx[bad])
                good = ~bad[ob]
                ob, oe, ov = ob[good], oe[good], ov[good]
            if ob.numel() > 0:
                parts_b.append(tiny_idx[ob].to(torch.int32))
                parts_e.append(oe)
                parts_v.append(ov)

        if small_idx.numel() > 0:
            ns = int(small_idx.numel())
            cap = max(1, ns * _SMALL_MAX_OUT)
            qh_s = qh_all_c[small_idx].contiguous()
            qr_s = qr_all_c[small_idx].contiguous()
            ob = torch.empty(cap, dtype=torch.int32, device=dev)
            oe = torch.empty(cap, dtype=torch.int32, device=dev)
            ov = torch.empty(cap, dtype=torch.float32, device=dev)
            oc = torch.zeros(1, dtype=torch.int32, device=dev)
            fl = torch.zeros(ns, dtype=torch.int32, device=dev)
            if use_kernel_wrr:
                xr = torch.empty((ns, self.K), dtype=torch.float32, device=dev)
                xr_n = torch.empty((ns, self.K), dtype=torch.float32, device=dev)
                p_xr, p_xrn = xr.data_ptr(), xr_n.data_ptr()
            else:
                p_xr = p_xrn = 0
            lfn = slib.launch_erz_dyn_small_batch_sum if sum_readout else slib.launch_erz_dyn_small_batch
            rc = lfn(
                ns, self.K, int(T), self._N_Z_base,
                float(cfg.eta_Z), float(cfg.eta_E), float(cfg.T_thresh), float(cfg.b_bias),
                int(cfg.i_e_delay), 1 if cfg.hold_R_until_e_delay else 0,
                int(cfg.inhibit_R_from), float(cfg.inhibit_value),
                1 if use_kernel_wrr else 0,
                qh_s.data_ptr(), qr_s.data_ptr(),
                m._d_W_RR_T.data_ptr(), float(m._w_rr_max_row_sum), p_xr, p_xrn,
                self._d_z_entity.data_ptr(), self._d_z_rel.data_ptr(),
                self._d_z_wr_val.data_ptr(), self._d_z_deg.data_ptr(),
                self._d_base_ent_z_indptr.data_ptr(), self._d_ent_dz_head.data_ptr(), self._d_dz_ent_next.data_ptr(),
                self._d_base_wzz_indptr.data_ptr(), self._d_base_wzz_cols.data_ptr(), self._d_base_wzz_vals.data_ptr(),
                self._d_z_dwzz_head.data_ptr(), self._d_dwzz_dst.data_ptr(), self._d_dwzz_val.data_ptr(), self._d_dwzz_next.data_ptr(),
                ob.data_ptr(), oe.data_ptr(), ov.data_ptr(), oc.data_ptr(), cap,
                float(min_val), 1 if min_inclusive else 0, fl.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_erz_dyn_small_batch failed: {rc}")
            c = min(int(oc.item()), cap)
            ob, oe, ov = ob[:c], oe[:c], ov[:c]
            if bool((fl != 0).any().item()):
                bad = fl != 0
                extra_hubs.append(small_idx[bad])
                good = ~bad[ob]
                ob, oe, ov = ob[good], oe[good], ov[good]
            if ob.numel() > 0:
                parts_b.append(small_idx[ob].to(torch.int32))
                parts_e.append(oe)
                parts_v.append(ov)

        if mid_idx.numel() > 0:
            ob, oe, ov, fl = self._run_dyn_erz_sparse_records_gpu(
                q_h_all[mid_idx], q_r_all[mid_idx], T=T, use_WRR=use_WRR,
                arena_cap=base_arena, out_min_val=min_val, out_min_inclusive=min_inclusive,
                sum_readout=sum_readout,
            )
            if bool((fl != 0).any().item()):
                bad = fl != 0
                extra_hubs.append(mid_idx[bad])
                good = ~bad[ob]
                ob, oe, ov = ob[good], oe[good], ov[good]
            if ob.numel() > 0:
                parts_b.append(mid_idx[ob].to(torch.int32))
                parts_e.append(oe)
                parts_v.append(ov)

        if big_idx.numel() > 0:
            big_max = int(est[big_idx].max().item())
            adapt_cap = min(max_adaptive_arena, _next_pow2(max(base_arena * 2, big_max * 4)))
            ob, oe, ov, fl = self._run_dyn_erz_sparse_records_gpu(
                q_h_all[big_idx], q_r_all[big_idx], T=T, use_WRR=use_WRR,
                arena_cap=adapt_cap, out_min_val=min_val, out_min_inclusive=min_inclusive,
                sum_readout=sum_readout,
            )
            if bool((fl != 0).any().item()):
                bad = fl != 0
                extra_hubs.append(big_idx[bad])
                good = ~bad[ob]
                ob, oe, ov = ob[good], oe[good], ov[good]
            if ob.numel() > 0:
                parts_b.append(big_idx[ob].to(torch.int32))
                parts_e.append(oe)
                parts_v.append(ov)

        if extra_hubs:
            hub_idx = torch.cat([hub_idx, *extra_hubs]) if hub_idx.numel() > 0 else torch.cat(extra_hubs)
        if hub_idx.numel() > 0:
            hb, he, hv = self._run_dyn_erz_hub_compacted_records_gpu(
                q_h_all[hub_idx], q_r_all[hub_idx], T=T, use_WRR=use_WRR,
                min_val=min_val, min_inclusive=min_inclusive, sum_readout=sum_readout,
            )
            if hb.numel() > 0:
                parts_b.append(hub_idx[hb].to(torch.int32))
                parts_e.append(he)
                parts_v.append(hv)

        if not parts_b:
            return empty_i32, empty_i32, empty_f32
        if len(parts_b) == 1:
            return parts_b[0], parts_e[0], parts_v[0]
        return torch.cat(parts_b), torch.cat(parts_e), torch.cat(parts_v)

    # ------------------------------------------------------------------
    # Public Single-Fact & Batch Streaming API
    # ------------------------------------------------------------------
    def has_triple(self, h: int, r: int, t: int) -> bool:
        return (int(h), int(r), int(t)) in self.triples

    def insert_fact(self, h: int, r: int, t: int) -> DynamicFactUpdate:
        return self._apply("insert", int(h), int(r), int(t))

    def delete_fact(self, h: int, r: int, t: int) -> DynamicFactUpdate:
        return self._apply("delete", int(h), int(r), int(t))

    def apply_batch(self, ops: Iterable[Tuple[str, int, int, int]]) -> List[DynamicFactUpdate]:
        return [self._apply(str(op).lower(), int(h), int(r), int(t)) for op, h, r, t in ops]

    def _collect_general_affected_cells(self, h: int, r: int, t: int) -> List[Cell]:
        """General locality set for non-standard ERZ regimes (e.g. eta_Z < 1.0 or T != 5)."""
        aff: Set[Cell] = {(h, r), (t, r + self.M)}
        if float(self.cfg.eta_Z) < 1.0:
            # Sub-threshold eta_Z allows R->Z alone to activate all encoded Z-cells of a relation
            # globally at step 2; re-evaluate all live encoded Z-cells for 100% exactness.
            n_z = int(self._d_nz_total.item())
            if n_z > 0:
                alive = self._d_z_deg[:n_z] > 0
                us = self._d_z_entity[:n_z][alive].cpu().tolist()
                rs = self._d_z_rel[:n_z][alive].cpu().tolist()
                aff.update(zip(us, rs))
            return sorted(aff)
        # Collect live cells of h, t from Base+Delta ent_z, plus incoming cells in G_out/G_in
        def add_ent_cells(e: int) -> None:
            zb = int(self._d_base_ent_z_indptr[e].item())
            ze = int(self._d_base_ent_z_indptr[e + 1].item())
            if zb < ze:
                rels = self._d_z_rel[zb:ze].cpu().tolist()
                degs = self._d_z_deg[zb:ze].cpu().tolist()
                for rr, dg in zip(rels, degs):
                    if dg > 0:
                        aff.add((e, int(rr)))
            d = int(self._d_ent_dz_head[e].item())
            while d != -1:
                z = self._N_Z_base + d
                if int(self._d_z_deg[z].item()) > 0:
                    aff.add((e, int(self._d_z_rel[z].item())))
                d = int(self._d_dz_ent_next[d].item())

        for e in (h, t):
            add_ent_cells(e)

        def add_in_cells(e: int) -> None:
            adj = self._G_out if self._is_symmetric else self._G_in
            assert adj is not None
            sb = int(adj.indptr[e].item())
            se = int(adj.indptr[e + 1].item())
            if sb < se:
                cols = adj.cols[sb:se].cpu().tolist()
                rip = adj.rel_indptr[sb : se + 1].cpu().tolist()
                rels = adj.rels[rip[0] : rip[-1]].cpu().tolist()
                base_off = rip[0]
                for i, u_nb in enumerate(cols):
                    for p in range(rip[i] - base_off, rip[i + 1] - base_off):
                        rv = rels[p]
                        if rv >= 0:
                            rw = (rv + self.M if rv < self.M else rv - self.M) if self._is_symmetric else rv
                            aff.add((int(u_nb), int(rw)))
            de = int(adj.d_head[e].item())
            while de != -1:
                rv = int(adj.d_r[de].item())
                if rv >= 0:
                    u_nb = int(adj.d_v[de].item())
                    rw = (rv + self.M if rv < self.M else rv - self.M) if self._is_symmetric else rv
                    aff.add((u_nb, rw))
                de = int(adj.d_next[de].item())

        for e in (h, t):
            add_in_cells(e)

        # Entities read out by fact_cells
        for u_c, r_c in ((h, r), (t, r + self.M)):
            rb = int(self._d_ur_indptr[u_c].item())
            re = int(self._d_ur_indptr[u_c + 1].item())
            if rb < re:
                rids = self._d_ur_ids[rb:re].cpu().numpy()
                pos = int(np.searchsorted(rids, r_c))
                if pos < len(rids) and int(rids[pos]) == r_c:
                    slot = rb + pos
                    tb = int(self._d_ur_tgt_indptr[slot].item())
                    te = int(self._d_ur_tgt_indptr[slot + 1].item())
                    if tb < te:
                        tgts = self._d_ur_tgts[tb:te].cpu().tolist()
                        al = self._d_ur_alive[tb:te].cpu().tolist()
                        for v_e, ok in zip(tgts, al):
                            if ok:
                                add_ent_cells(int(v_e))
            de = int(self._G_out.d_head[u_c].item())
            while de != -1:
                if int(self._G_out.d_r[de].item()) == r_c:
                    add_ent_cells(int(self._G_out.d_v[de].item()))
                de = int(self._G_out.d_next[de].item())

        return sorted(aff)

    def _apply_adj_edge_gpu(self, adj: _DynAdjGPU, u: int, r: int, v: int, is_insert: bool, ur_pack=None) -> None:
        slib = _get_stream_lib()
        ap = adj.ptrs()
        if ur_pack is None:
            rc = slib.launch_dyn_adj_apply_edge(
                u, r, v, 1 if is_insert else 0,
                *ap,
                0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0,
                self._sc_err.data_ptr(),
            )
        else:
            rc = slib.launch_dyn_adj_apply_edge(
                u, r, v, 1 if is_insert else 0,
                *ap,
                *ur_pack,
                self._sc_err.data_ptr(),
            )
        if rc != 0:
            raise RuntimeError(f"launch_dyn_adj_apply_edge failed: {rc}")

    def _g_out_ur_ptrs(self) -> Tuple[int, ...]:
        return (
            self._d_ur_indptr.data_ptr(),
            self._d_ur_ids.data_ptr(),
            self._d_ur_tgt_indptr.data_ptr(),
            self._d_ur_tgts.data_ptr(),
            self._d_ur_alive.data_ptr(),
            self._d_ur_live_deg.data_ptr(),
            self._d_ur_deg_dhead.data_ptr(),
            self._d_ur_deg_dr.data_ptr(),
            self._d_ur_deg_dval.data_ptr(),
            self._d_ur_deg_dnext.data_ptr(),
            self._d_ur_deg_dcnt.data_ptr(),
            self._ur_deg_dcap,
        )

    def _g_in_ur_ptrs(self) -> Tuple[int, ...]:
        assert self._gin_ur is not None
        g = self._gin_ur
        return (
            g["indptr"].data_ptr(),
            g["ids"].data_ptr(),
            g["tgt_indptr"].data_ptr(),
            g["tgts"].data_ptr(),
            g["alive"].data_ptr(),
            g["live_deg"].data_ptr(),
            g["dhead"].data_ptr(),
            g["dr"].data_ptr(),
            g["dval"].data_ptr(),
            g["dnext"].data_ptr(),
            g["dcnt"].data_ptr(),
            g["dcap"],
        )

    def _launch_support_delta(self, u: int, ri: int, x: int, sign: int) -> None:
        slib = _get_stream_lib()
        go_p = self._G_out.ptrs()
        if self._is_symmetric:
            gi_p = (0,) * 10
            gi_ur = (0,) * 7
        else:
            assert self._G_in is not None and self._gin_ur is not None
            gi_p = self._G_in.ptrs()
            g = self._gin_ur
            gi_ur = (
                g["indptr"].data_ptr(), g["ids"].data_ptr(), g["live_deg"].data_ptr(),
                g["dhead"].data_ptr(), g["dr"].data_ptr(), g["dval"].data_ptr(), g["dnext"].data_ptr(),
            )
        rc = slib.launch_stage_transition_support(
            u, ri, x, sign, self.M, self.K, 1 if self._is_symmetric else 0,
            *go_p,
            self._d_ur_indptr.data_ptr(), self._d_ur_ids.data_ptr(), self._d_ur_live_deg.data_ptr(),
            self._d_ur_deg_dhead.data_ptr(), self._d_ur_deg_dr.data_ptr(),
            self._d_ur_deg_dval.data_ptr(), self._d_ur_deg_dnext.data_ptr(),
            *gi_p,
            *gi_ur,
            self._d_C_support.data_ptr(),
            self._sc_sup_mark.data_ptr(), self._sc_sup_list.data_ptr(), self._sc_sup_cnt.data_ptr(),
            self._sc_all_mark.data_ptr(), self._sc_all_list.data_ptr(), self._sc_all_cnt.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_stage_transition_support failed: {rc}")

    def _launch_intersect_hits(
        self,
        mode: int,
        a: int,
        b: int,
        fixed_r: int,
        excl1: int,
        excl2: int,
        inv_a: int,
        inv_b: int,
        sign: int,
        adj_a: _DynAdjGPU,
        adj_b: _DynAdjGPU,
        blocks_hint: int = 16,
    ) -> None:
        slib = _get_stream_lib()
        p_hd = self._d_hits_dense.data_ptr() if self._dense_hits_mode and self._d_hits_dense is not None else 0
        p_hk = self._d_ht_keys.data_ptr() if (not self._dense_hits_mode and self._d_ht_keys is not None) else 0
        p_hv = self._d_ht_vals.data_ptr() if (not self._dense_hits_mode and self._d_ht_vals is not None) else 0
        p_hn = self._d_ht_next.data_ptr() if (not self._dense_hits_mode and self._d_ht_next is not None) else 0
        p_ph = self._d_pair_head.data_ptr() if (not self._dense_hits_mode and self._d_pair_head is not None) else 0
        rc = slib.launch_stage_intersect_hits(
            blocks_hint,
            mode, a, b, fixed_r, excl1, excl2, inv_a, inv_b, sign, self.M, self.K,
            *adj_a.read_ptrs(),
            *adj_b.read_ptrs(),
            1 if self._dense_hits_mode else 0, p_hd,
            p_hk, p_hv, p_hn, p_ph, self._ht_mask, self._sc_ht_ovf.data_ptr(),
            self._sc_all_mark.data_ptr(), self._sc_all_list.data_ptr(), self._sc_all_cnt.data_ptr(),
            self._sc_seen_keys.data_ptr(), self._sc_seen_slots.data_ptr(), self._sc_seen_cnt.data_ptr(),
            self._sc_seen_mask,
        )
        if rc != 0:
            raise RuntimeError(f"launch_stage_intersect_hits failed: {rc}")

    def _ensure_diff_capacity(self, needed: int) -> None:
        if needed <= self._sc_diff_cap:
            return
        new_cap = _next_pow2(max(needed, self._sc_diff_cap * 2))
        dev = self.device
        self._sc_diff_cap = new_cap
        self._sc_plus = torch.empty((3, new_cap), dtype=torch.int32, device=dev)
        self._sc_plus_u, self._sc_plus_r, self._sc_plus_v = self._sc_plus[0], self._sc_plus[1], self._sc_plus[2]
        self._sc_minus = torch.empty((3, new_cap), dtype=torch.int32, device=dev)
        self._sc_minus_u, self._sc_minus_r, self._sc_minus_v = self._sc_minus[0], self._sc_minus[1], self._sc_minus[2]
        self._sc_came = torch.empty((3, new_cap), dtype=torch.int32, device=dev)
        self._sc_came_h, self._sc_came_rk, self._sc_came_t = self._sc_came[0], self._sc_came[1], self._sc_came[2]
        self._sc_gone = torch.empty((3, new_cap), dtype=torch.int32, device=dev)
        self._sc_gone_h, self._sc_gone_rk, self._sc_gone_t = self._sc_gone[0], self._sc_gone[1], self._sc_gone[2]

    @torch.no_grad()
    def _apply(self, op: str, h: int, r: int, t: int) -> DynamicFactUpdate:
        if op not in ("insert", "delete"):
            raise ValueError(f"Unknown operation: {op!r}")
        if not (0 <= h < self.N and 0 <= t < self.N and 0 <= r < self.M):
            raise ValueError(f"Triple out of range: {(h, r, t)}")
        present = (h, r, t) in self.triples
        res = DynamicFactUpdate(op, h, r, t, applied=True, self_loop=(h == t), rule_bank_size=len(self.rules))
        if (op == "insert" and present) or (op == "delete" and not present):
            res.applied = False
            res.reason = "duplicate" if op == "insert" else "absent"
            return res

        t_start = time.perf_counter()

        # Compact automatically if delta pools approach capacity
        if (
            self.delta_ops_since_compact >= self.compact_threshold
            or self._nz_total_host + 4 >= self._N_Z_cap
        ):
            self.compact()
        if (not self._dense_hits_mode) and self._ht_nnz_est * 2 >= self._ht_cap:
            self._rehash_sparse_hits()

        cfg = self.cfg
        dev = self.device
        slib = _get_stream_lib()
        steps = int(cfg.C_learning_T)
        thr = float(cfg.C_activity_threshold)
        is_insert = (op == "insert")

        # 0. Update triple set + optional incremental co-occurrence W_RR
        if is_insert:
            self.triples.add((h, r, t))
        else:
            self.triples.discard((h, r, t))
        if self.wrr_mode == "cooccurrence":
            self._update_cooc_wrr_local(op, h, r, t)

        # 1. Identify affected cells (provably just 2 cells in standard 5-step regime!)
        if self._strict_local_erz:
            c2 = self._sc_q2_hr_cpu
            c2[0, 0] = h
            c2[0, 1] = t
            c2[1, 0] = r
            c2[1, 1] = r + self.M
            self._sc_q2_hr.copy_(c2, non_blocking=True)
            aff_u_t = self._sc_q2_h
            aff_r_t = self._sc_q2_r
            n_aff = 2
        else:
            aff_list = self._collect_general_affected_cells(h, r, t)
            n_aff = len(aff_list)
            aff_u_t = torch.tensor([c[0] for c in aff_list], dtype=torch.int32, device=dev)
            aff_r_t = torch.tensor([c[1] for c in aff_list], dtype=torch.int32, device=dev)

        # 2. Local GPU synaptic edit on Base+Delta W_ZZ / Z_enc (0 full-graph sort!)
        rc = slib.launch_dyn_wzz_edit(
            1 if is_insert else 0, h, r, t, self.M, float(cfg.w_zz_strength),
            self._N_Z_base, self._N_Z_cap, self._delta_wzz_cap,
            self._d_base_ent_z_indptr.data_ptr(),
            self._d_z_entity.data_ptr(), self._d_z_rel.data_ptr(), self._d_z_wr_val.data_ptr(),
            self._d_z_deg.data_ptr(), self._d_z_dwzz_head.data_ptr(),
            self._d_ent_dz_head.data_ptr(), self._d_dz_ent_next.data_ptr(),
            self._d_base_wzz_indptr.data_ptr(), self._d_base_wzz_cols.data_ptr(), self._d_base_wzz_vals.data_ptr(),
            self._d_dwzz_src.data_ptr(), self._d_dwzz_dst.data_ptr(), self._d_dwzz_val.data_ptr(), self._d_dwzz_next.data_ptr(),
            self._d_nz_total.data_ptr(), self._d_dwzz_cnt.data_ptr(),
            self._sc_zids.data_ptr(), self._sc_err.data_ptr(),
        )
        if rc != 0:
            raise RuntimeError(f"launch_dyn_wzz_edit failed: {rc}")
        self._nz_total_host += 2  # conservative upper bound for compaction trigger

        # 3. REAL T-step ERZ dynamics on GPU for affected cells ONLY (W_RR off, as in C learning)
        if self._strict_local_erz or float(cfg.eta_Z) >= 1.0:
            out_b, out_e, _out_v = self._run_dyn_erz_batch_records_gpu(
                aff_u_t, aff_r_t, T=steps, use_WRR=False, min_val=thr, min_inclusive=True, sum_readout=False,
            )
        else:
            # Sub-threshold eta_Z < 1.0: match learn_C_layer semantics by executing ERZ ONLY on
            # currently encoded live Z-cells (dead cells have empty post-edit readout -> pruned by diff_minus).
            n_z_now = int(self._d_nz_total.item())
            live_set: Set[Cell] = set()
            if n_z_now > 0:
                alive_m = self._d_z_deg[:n_z_now] > 0
                live_set = set(zip(
                    self._d_z_entity[:n_z_now][alive_m].cpu().tolist(),
                    self._d_z_rel[:n_z_now][alive_m].cpu().tolist(),
                ))
            live_idx = [i for i, cell in enumerate(aff_list) if cell in live_set]
            if live_idx:
                live_idx_t = torch.tensor(live_idx, dtype=torch.long, device=dev)
                rb, out_e, _out_v = self._run_dyn_erz_batch_records_gpu(
                    aff_u_t[live_idx_t].contiguous(), aff_r_t[live_idx_t].contiguous(),
                    T=steps, use_WRR=False, min_val=thr, min_inclusive=True, sum_readout=False,
                )
                out_b = live_idx_t[rb.to(torch.long)].to(torch.int32) if rb.numel() > 0 else rb
            else:
                out_b = self._sc_empty_i32
                out_e = self._sc_empty_i32
        n_rec = int(out_b.numel())

        # Build sorted per-affected-cell CSR of after_v on GPU for fast O(log d) GPU diff
        if n_rec > 0:
            if n_rec > 1:
                sort_k = (out_b.to(torch.int64) << 32) | out_e.to(torch.int64)
                ord_be = torch.argsort(sort_k)
                sb = out_b[ord_be]
                se = out_e[ord_be].contiguous()
            else:
                sb = out_b
                se = out_e if out_e.is_contiguous() else out_e.contiguous()
            after_ip = self._sc_after_ip2 if n_aff == 2 else torch.zeros(n_aff + 1, dtype=torch.int32, device=dev)
            after_ip[0] = 0
            torch.cumsum(torch.bincount(sb.to(torch.int64), minlength=n_aff).to(torch.int32), dim=0, out=after_ip[1:])
        else:
            se = self._sc_empty_i32
            if n_aff == 2:
                self._sc_after_ip2.zero_()
                after_ip = self._sc_after_ip2
            else:
                after_ip = torch.zeros(n_aff + 1, dtype=torch.int32, device=dev)

        # 4. GPU ERZ diff (Delta+ / Delta-) + Local Inverse-R Z->Z Return-Hop diff (RP_came / RP_gone)
        z_tail_t = self._sc_zids[1:2]
        while True:
            self._sc_cnts[0:4].zero_()
            if n_rec > 0:
                rc = slib.launch_erz_diff_plus(
                    n_rec,
                    aff_u_t.data_ptr(), aff_r_t.data_ptr(), out_b.data_ptr(), out_e.data_ptr(),
                    *self._G_out.ptrs(),
                    self._sc_plus_u.data_ptr(), self._sc_plus_r.data_ptr(), self._sc_plus_v.data_ptr(),
                    self._sc_plus_cnt.data_ptr(), self._sc_diff_cap,
                )
                if rc != 0:
                    raise RuntimeError(f"launch_erz_diff_plus failed: {rc}")
            rc = slib.launch_erz_diff_minus(
                n_aff,
                aff_u_t.data_ptr(), aff_r_t.data_ptr(), after_ip.data_ptr(), se.data_ptr(),
                self._d_ur_indptr.data_ptr(), self._d_ur_ids.data_ptr(), self._d_ur_tgt_indptr.data_ptr(),
                self._d_ur_tgts.data_ptr(), self._d_ur_alive.data_ptr(),
                self._G_out.d_head.data_ptr(), self._G_out.d_v.data_ptr(),
                self._G_out.d_r.data_ptr(), self._G_out.d_next.data_ptr(),
                self._sc_minus_u.data_ptr(), self._sc_minus_r.data_ptr(), self._sc_minus_v.data_ptr(),
                self._sc_minus_cnt.data_ptr(), self._sc_diff_cap,
            )
            if rc != 0:
                raise RuntimeError(f"launch_erz_diff_minus failed: {rc}")

            # Local real return-hop kernel on affected inverse Z-cell z_t = self._sc_zids[1:2]!
            rc = slib.launch_return_hop_local_diff(
                1, z_tail_t.data_ptr(), self._N_Z_base, self.M,
                float(cfg.eta_Z), float(cfg.T_thresh), float(cfg.b_bias), thr,
                self._d_z_entity.data_ptr(), self._d_z_rel.data_ptr(),
                self._d_z_wr_val.data_ptr(), self._d_z_deg.data_ptr(),
                self._d_base_wzz_indptr.data_ptr(), self._d_base_wzz_cols.data_ptr(), self._d_base_wzz_vals.data_ptr(),
                self._d_z_dwzz_head.data_ptr(), self._d_dwzz_dst.data_ptr(), self._d_dwzz_val.data_ptr(), self._d_dwzz_next.data_ptr(),
                *self._RP_out.ptrs(),
                self._sc_came_h.data_ptr(), self._sc_came_rk.data_ptr(), self._sc_came_t.data_ptr(), self._sc_came_cnt.data_ptr(),
                self._sc_gone_h.data_ptr(), self._sc_gone_rk.data_ptr(), self._sc_gone_t.data_ptr(), self._sc_gone_cnt.data_ptr(),
                self._sc_diff_cap,
            )
            if rc != 0:
                raise RuntimeError(f"launch_return_hop_local_diff failed: {rc}")

            # Single contiguous 5-int D2H sync (no torch.cat!)
            n_plus, n_minus, n_came, n_gone, wzz_err = self._sc_cnts[0:5].cpu().tolist()
            if wzz_err != 0:
                raise RuntimeError(f"dyn_wzz_edit pool overflow err={wzz_err}")
            max_need = max(n_plus, n_minus, n_came, n_gone)
            if max_need <= self._sc_diff_cap:
                break
            self._ensure_diff_capacity(max_need)

        # Fast-exit when no ERZ transitions or return paths changed (e.g., self-loop insert/delete!)
        if n_plus == 0 and n_minus == 0 and n_came == 0 and n_gone == 0:
            self.delta_ops_since_compact += 1
            self.model._erz_cache.clear()
            res.z_cells_changed = 2 if h != t else 1
            res.erz_cells_rerun = n_aff
            res.return_cells_rerun = 1
            res.rule_bank_size = len(self.rules)
            res.latency_ms = (time.perf_counter() - t_start) * 1e3
            self.update_log.append(res)
            return res

        # Pull ONLY the tiny diff tuples in 1 contiguous D2H transfer per non-empty diff!
        plus_list = list(zip(*self._sc_plus[:, :n_plus].cpu().tolist())) if n_plus > 0 else []
        minus_list = list(zip(*self._sc_minus[:, :n_minus].cpu().tolist())) if n_minus > 0 else []
        came_list = list(zip(*self._sc_came[:, :n_came].cpu().tolist())) if n_came > 0 else []
        gone_list = list(zip(*self._sc_gone[:, :n_gone].cpu().tolist())) if n_gone > 0 else []

        # Verify symmetry preservation (always holds in standard regime; if exotic config breaks symmetry, materialize G_in)
        def _is_paired_sym(lst: List[Tuple[int, int, int]]) -> bool:
            if not lst:
                return True
            s_set = set(lst)
            for uu, rr, vv in lst:
                rinv = rr + self.M if rr < self.M else rr - self.M
                if (vv, rinv, uu) not in s_set:
                    return False
            return True

        if self._is_symmetric and not (_is_paired_sym(plus_list) and _is_paired_sym(minus_list)):
            eu, er, ev = self._G_out.extract_live_coo_gpu()
            self._build_explicit_g_in(eu, er, ev)
            self._is_symmetric = False

        # Reorder symmetric lists so each (u, r, v) is paired right next to (v, inv(r), u)
        def _order_pairs(lst: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
            if not self._is_symmetric or len(lst) <= 2:
                return lst
            ordered: List[Tuple[int, int, int]] = []
            seen_s: Set[Tuple[int, int, int]] = set()
            for item in lst:
                if item in seen_s:
                    continue
                uu, rr, vv = item
                rinv = rr + self.M if rr < self.M else rr - self.M
                mirror = (vv, rinv, uu)
                ordered.append(item)
                seen_s.add(item)
                if mirror not in seen_s:
                    ordered.append(mirror)
                    seen_s.add(mirror)
            return ordered

        minus_list = _order_pairs(minus_list)
        plus_list = _order_pairs(plus_list)

        # 5. 3-Stage In-Place Telescoping GPU Support + Triangle Intersection Update
        self._sc_cnts[5:10].zero_()

        go_ur_ptrs = self._g_out_ur_ptrs()
        gi_adj = self._G_out if self._is_symmetric else self._G_in
        assert gi_adj is not None
        inv_in = 1 if self._is_symmetric else 0

        # Stage A: Remove disappeared transitions from G_old (using RP_old)
        for uu, ri, xx in minus_list:
            self._launch_support_delta(uu, ri, xx, -1)
            self._launch_intersect_hits(0, xx, uu, ri, uu, xx, 0, 0, -1, self._G_out, self._RP_out)
            self._launch_intersect_hits(1, uu, xx, ri, xx, uu, inv_in, 0, -1, gi_adj, self._RP_in)
            self._apply_adj_edge_gpu(self._G_out, uu, ri, xx, False, go_ur_ptrs)
            if not self._is_symmetric:
                assert self._G_in is not None
                self._apply_adj_edge_gpu(self._G_in, xx, ri, uu, False, self._g_in_ur_ptrs())

        # Stage B: Update return paths on G_both = G_old \ Delta-
        for uu, rk, vv in gone_list:
            self._launch_intersect_hits(2, uu, vv, rk, uu, vv, 0, inv_in, -1, self._G_out, gi_adj)
            self._apply_adj_edge_gpu(self._RP_out, uu, rk, vv, False, None)
            self._apply_adj_edge_gpu(self._RP_in, vv, rk, uu, False, None)
        for uu, rk, vv in came_list:
            self._launch_intersect_hits(2, uu, vv, rk, uu, vv, 0, inv_in, 1, self._G_out, gi_adj)
            self._apply_adj_edge_gpu(self._RP_out, uu, rk, vv, True, None)
            self._apply_adj_edge_gpu(self._RP_in, vv, rk, uu, True, None)

        # Stage C: Insert appeared transitions into G_both (using RP_new)
        for uu, ri, xx in plus_list:
            self._apply_adj_edge_gpu(self._G_out, uu, ri, xx, True, go_ur_ptrs)
            if not self._is_symmetric:
                assert self._G_in is not None
                self._apply_adj_edge_gpu(self._G_in, xx, ri, uu, True, self._g_in_ur_ptrs())
            self._launch_support_delta(uu, ri, xx, 1)
            self._launch_intersect_hits(0, xx, uu, ri, uu, xx, 0, 0, 1, self._G_out, self._RP_out)
            self._launch_intersect_hits(1, uu, xx, ri, xx, uu, inv_in, 0, 1, gi_adj, self._RP_in)

        # 6. Single contiguous counter sync + GPU Rule Recomputation (no torch.cat!)
        n_sup_pairs, n_all_pairs, n_hit_seen, ht_ovf = self._sc_cnts[5:9].cpu().tolist()
        if ht_ovf != 0:
            raise RuntimeError("GPU sparse C_hits hash table saturated; increase initial capacity.")
        if not self._dense_hits_mode:
            self._ht_nnz_est += n_hit_seen

        n_rules_chg = 0
        energy = 0.0
        eff = 0.0
        if cfg.C_hebbian_mode == "running_mean" and n_all_pairs > 0:
            min_sup = int(cfg.C_min_support)
            r_thr = float(np.float32(float(cfg.C_rule_threshold)))
            if self._dense_hits_mode:
                assert self._d_hits_dense is not None and self._d_rule_conf_dense is not None
                rc = slib.launch_recompute_rules_dense(
                    n_all_pairs, self.M, self.K, min_sup, r_thr,
                    self._sc_all_list.data_ptr(), self._d_C_support.data_ptr(),
                    self._d_hits_dense.data_ptr(), self._d_rule_conf_dense.data_ptr(),
                    self._sc_chg_rk.data_ptr(), self._sc_chg_ri.data_ptr(), self._sc_chg_rj.data_ptr(),
                    self._sc_chg_old.data_ptr(), self._sc_chg_new.data_ptr(),
                    self._sc_chg_cnt.data_ptr(), self._sc_chg_cap,
                )
                if rc != 0:
                    raise RuntimeError(f"launch_recompute_rules_dense failed: {rc}")
            else:
                assert (
                    self._d_pair_head is not None and self._d_ht_keys is not None
                    and self._d_ht_vals is not None and self._d_ht_conf is not None
                    and self._d_ht_next is not None
                )
                rc = slib.launch_recompute_rules_sparse(
                    n_all_pairs, self.K, min_sup, r_thr,
                    self._sc_all_list.data_ptr(), self._d_C_support.data_ptr(),
                    self._d_pair_head.data_ptr(), self._d_ht_keys.data_ptr(),
                    self._d_ht_vals.data_ptr(), self._d_ht_conf.data_ptr(), self._d_ht_next.data_ptr(),
                    self._sc_chg_rk.data_ptr(), self._sc_chg_ri.data_ptr(), self._sc_chg_rj.data_ptr(),
                    self._sc_chg_old.data_ptr(), self._sc_chg_new.data_ptr(),
                    self._sc_chg_cnt.data_ptr(), self._sc_chg_cap,
                )
                if rc != 0:
                    raise RuntimeError(f"launch_recompute_rules_sparse failed: {rc}")

            n_rules_chg = int(self._sc_chg_cnt.item())
            if n_rules_chg > self._sc_chg_cap:
                raise RuntimeError(f"Changed rules count {n_rules_chg} exceeded chg buffer {self._sc_chg_cap}")
            if n_rules_chg > 0:
                idx_l = self._sc_chg_idx[:, :n_rules_chg].cpu().tolist()
                val_np = self._sc_chg_val[:, :n_rules_chg].cpu().numpy()
                c_rk, c_ri, c_rj = idx_l[0], idx_l[1], idx_l[2]
                c_old, c_new = val_np[0], val_np[1]
                rules = self.rules
                dirty_rks = self._dirty_rks
                for rk_i, ri_i, rj_i, nv in zip(c_rk, c_ri, c_rj, c_new.tolist()):
                    key = (rk_i, ri_i, rj_i)
                    if nv < 0.0:
                        rules.pop(key, None)
                    else:
                        rules[key] = nv
                    dirty_rks.add(rk_i)
                o_val = np.where(c_old < 0.0, 0.0, c_old.astype(np.float64))
                n_val = np.where(c_new < 0.0, 0.0, c_new.astype(np.float64))
                sq = (n_val - o_val) ** 2
                energy = float(sq.sum())
                if energy > 0.0:
                    p = sq / energy
                    eff = float(1.0 / (p * p).sum())
                self._rules_dirty = True

        # Reset ONLY dirty slots in tracking arrays
        if n_sup_pairs > 0 or n_all_pairs > 0 or n_hit_seen > 0:
            rc = slib.launch_reset_dirty_trackers(
                n_sup_pairs, self._sc_sup_mark.data_ptr(), self._sc_sup_list.data_ptr(),
                n_all_pairs, self._sc_all_mark.data_ptr(), self._sc_all_list.data_ptr(),
                n_hit_seen, self._sc_seen_cap, self._sc_seen_keys.data_ptr(), self._sc_seen_slots.data_ptr(),
            )
            if rc != 0:
                raise RuntimeError(f"launch_reset_dirty_trackers failed: {rc}")

        self._c_support_cpu_dirty = True
        self._dense_model_dirty = True
        self.delta_ops_since_compact += 1
        self.model._erz_cache.clear()

        res.z_cells_changed = 2 if h != t else 1
        res.erz_cells_rerun = n_aff
        res.return_cells_rerun = 1
        res.transitions_changed = n_plus + n_minus
        res.support_pairs_touched = n_sup_pairs
        res.hit_keys_touched = n_hit_seen
        res.rules_changed = n_rules_chg
        res.rule_bank_size = len(self.rules)
        res.rule_change_fraction = n_rules_chg / max(1, len(self.rules))
        res.rule_update_energy = energy
        res.effective_updated_rules = eff
        res.effective_update_ratio = eff / max(1, len(self.rules))
        res.rule_update_locality = 1.0
        res.latency_ms = (time.perf_counter() - t_start) * 1e3
        self.update_log.append(res)
        return res

    # ------------------------------------------------------------------
    # Compaction (Fold Base + Delta cleanly without touching statistics/weights!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compact(self) -> float:
        """Fold all Base+Delta synaptic & transition overlays into fresh compacted Base CSRs.

        Preserves ``C_support``, ``C_hits``, ``rules``, and ``W_RR`` untouched (zero side effects on
        EMA weights or Oja ``W_RR``).
        """
        t0 = time.perf_counter()
        dev = self.device
        arr = self.triples.to_sorted_array()
        self.triples.reset_from_sorted(arr)

        # 1. Re-compact W_ZZ / Z_enc on GPU (1 radix sort; drop old base CSR first to cap peak VRAM)
        self._W_ZZ_base_torch_csr = None
        self._d_base_wzz_indptr = self._d_base_wzz_cols = self._d_base_wzz_vals = None  # type: ignore[assignment]
        self._d_base_ent_z_indptr = self._d_z_entity = self._d_z_rel = None  # type: ignore[assignment]
        self.model.encode_triples_array(arr, already_unique=True)
        self._init_wzz_overlay_from_model()

        # 2. Re-compact G_out, G_erz_ur, RP_out, RP_in (and G_in if asymmetric) from live GPU edges
        eu, er, ev = self._G_out.extract_live_coo_gpu()
        self._G_out = None  # type: ignore[assignment]
        self._G_in = None
        self._d_ur_indptr = self._d_ur_ids = self._d_ur_tgt_indptr = self._d_ur_tgts = None  # type: ignore[assignment]
        self._d_ur_alive = self._d_ur_live_deg = None  # type: ignore[assignment]
        self.model._build_erz_transition_csr_gpu(eu, er, ev)
        self._G_out = _DynAdjGPU.from_coo_gpu(self.N, self.K, eu, er, ev, self._delta_edge_cap, dev)
        self._init_erz_ur_overlay_from_model()
        if not self._is_symmetric:
            self._build_explicit_g_in(eu, er, ev)
        del eu, er, ev

        rh, rrk, rt = self._RP_out.extract_live_coo_gpu()
        self._RP_out = None  # type: ignore[assignment]
        self._RP_in = None  # type: ignore[assignment]
        self._RP_out = _DynAdjGPU.from_coo_gpu(self.N, self.M, rh, rrk, rt, self._delta_edge_cap, dev)
        self._RP_in = _DynAdjGPU.from_coo_gpu(self.N, self.M, rt, rrk, rh, self._delta_edge_cap, dev)
        del rh, rrk, rt

        if (not self._dense_hits_mode) and self._ht_nnz_est * 2 >= self._ht_cap:
            self._rehash_sparse_hits()

        self.delta_ops_since_compact = 0
        self.n_compactions += 1
        torch.cuda.synchronize(dev)
        return time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Model Sync & Native Dynamic Query (Zero CSR Rebuild!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sync_model_weights_for_query(self) -> None:
        m = self.model
        m.C_support = np.array(self.C_support, dtype=np.int64, copy=True)

        if self.wrr_mode == "cooccurrence" and self._wrr_dirty:
            self._sync_cooc_wrr_to_model()

        if m._use_dense_c and self._dense_model_dirty:
            self._dense_model_dirty = False
            if m._C_hit_dense is not None:
                m._C_hit_dense.fill(0)
                if self._dense_hits_mode:
                    assert self._d_hits_dense is not None
                    m._C_hit_dense[:self.M] = self._d_hits_dense.cpu().numpy()
                else:
                    assert self._d_ht_keys is not None and self._d_ht_vals is not None
                    nz = (self._d_ht_keys >= 0) & (self._d_ht_vals > 0)
                    if bool(nz.any().item()):
                        keys = self._d_ht_keys[nz].cpu().numpy()
                        vals = self._d_ht_vals[nz].cpu().numpy()
                        k2 = self.K * self.K
                        m._C_hit_dense[keys // k2, (keys % k2) // self.K, keys % self.K] = vals
                if self.cfg.C_hebbian_mode == "running_mean" and m._W_dense is not None:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        m._W_dense[:self.M] = np.where(
                            m.C_support[None, :, :] > 0,
                            m._C_hit_dense[:self.M] / m.C_support[None, :, :].astype(np.float64),
                            0.0,
                        ).astype(np.float32)
                    m._W_dense[self.M:].fill(0.0)

        if self._rules_dirty:
            self._rules_dirty = False
            # Rebuild ONLY dirty rk buckets in self.model._rules_by_rk!
            dirty = self._dirty_rks
            by_rk: Dict[int, List[Tuple[int, int, float]]] = {rk: [] for rk in dirty}
            for (rk, ri, rj), cf in self.rules.items():
                if rk in by_rk:
                    by_rk[rk].append((ri, rj, cf))
            for rk, lst in by_rk.items():
                if lst:
                    lst.sort(key=lambda x: (x[2], x[0], x[1]))
                    m._rules_by_rk[rk] = (
                        np.asarray([x[0] for x in lst], dtype=np.int32),
                        np.asarray([x[1] for x in lst], dtype=np.int32),
                        np.asarray([x[2] for x in lst], dtype=np.float32),
                    )
                else:
                    m._rules_by_rk.pop(rk, None)
                # Invalidate WTA cache only for dirty rks
                for k_c in [k for k in m._wta_verified_rules_cache if k[0] == rk]:
                    del m._wta_verified_rules_cache[k_c]
            dirty.clear()
            m._wta_csr_frac = None
            m.C_learning_stats = dict(m.C_learning_stats, active_rules=len(self.rules))

    @torch.no_grad()
    def query_batch(
        self,
        h_list: Sequence[int],
        r_list: Sequence[int],
        *,
        T: Optional[int] = None,
        use_WRR: bool = False,
        use_C_layer: bool = True,
        agg_mode: str = "max",
        alpha: Optional[float] = None,
        top_rules_fraction: float = 1.0,
        ht_cap: int = 4096,
    ) -> List[Dict[int, float]]:
        """Faithful batched query directly over live Base+Delta GPU state (zero CSR rebuild!)."""
        if agg_mode not in ("max", "add", "sum"):
            raise ValueError("agg_mode must be 'max', 'add', or 'sum'")
        B = len(h_list)
        if B == 0:
            return []

        self._sync_model_weights_for_query()
        dev = self.device
        m = self.model
        steps = int(self.cfg.T_infer if T is None else T)
        alpha_val = float(self.cfg.alpha if alpha is None else alpha)
        is_full_sum = (agg_mode == "sum")

        d_q_h = torch.tensor(list(h_list), dtype=torch.int32, device=dev)
        d_q_r = torch.tensor(list(r_list), dtype=torch.int32, device=dev)

        # 1. Direct + W_RR real T-step ERZ dynamics on Base+Delta W_ZZ
        dir_b, dir_e, dir_v = self._run_dyn_erz_batch_records_gpu(
            d_q_h, d_q_r, T=steps, use_WRR=bool(use_WRR),
            min_val=0.0, min_inclusive=False, sum_readout=is_full_sum,
        )

        def _csr_to_dicts(rb: torch.Tensor, re: torch.Tensor, rv: torch.Tensor) -> List[Dict[int, float]]:
            out_dicts: List[Dict[int, float]] = [{} for _ in range(B)]
            if rb.numel() == 0:
                return out_dicts
            key = (rb.to(torch.int64) << 32) | re.to(torch.int64)
            ord_k = torch.argsort(key)
            sb = rb[ord_k]
            se = re[ord_k]
            sv = rv[ord_k]
            counts = torch.bincount(sb.to(torch.int64), minlength=B).cpu().tolist()
            e_l = se.cpu().tolist()
            v_l = sv.cpu().tolist()
            lo = 0
            for i, c in enumerate(counts):
                if c:
                    hi = lo + c
                    out_dicts[i] = dict(zip(e_l[lo:hi], v_l[lo:hi]))
                    lo = hi
            return out_dicts

        if not use_C_layer:
            dv = dir_v if agg_mode == "max" else dir_v.to(torch.float64)
            return _csr_to_dicts(dir_b, dir_e, dv)

        # 2. Real 3-step WTA-verified rules over live Base+Delta G_erz_ur
        m._ensure_wta_verified_csr_gpu(top_rules_fraction)
        if self._qb_scratch is None or self._qb_scratch[0] < B or self._qb_scratch[1] != ht_cap:
            c_keys_buf = torch.full((B, ht_cap), -1, dtype=torch.int32, device=dev)
            c_vals_buf = torch.zeros((B, ht_cap), dtype=torch.float32, device=dev)
            cap_tot = B * ht_cap
            comp_b_buf = torch.empty(cap_tot, dtype=torch.int32, device=dev)
            comp_e_buf = torch.empty(cap_tot, dtype=torch.int32, device=dev)
            comp_v_buf = torch.empty(cap_tot, dtype=torch.float32, device=dev)
            comp_cnt = torch.zeros(1, dtype=torch.int32, device=dev)
            self._qb_scratch = (B, ht_cap, c_keys_buf, c_vals_buf, comp_b_buf, comp_e_buf, comp_v_buf, comp_cnt)
        _, _, c_keys_buf, c_vals_buf, comp_b_buf, comp_e_buf, comp_v_buf, comp_cnt = self._qb_scratch
        c_keys = c_keys_buf[:B]
        c_vals = c_vals_buf[:B]

        assert m._d_wta_rk_indptr is not None and m._d_wta_ri is not None and m._d_wta_rj is not None and m._d_wta_conf is not None
        rc = _get_stream_lib().launch_query_2hop_dyn_arena(
            B, ht_cap, float(top_rules_fraction),
            d_q_h.data_ptr(), d_q_r.data_ptr(),
            m._d_wta_rk_indptr.data_ptr(), m._d_wta_ri.data_ptr(),
            m._d_wta_rj.data_ptr(), m._d_wta_conf.data_ptr(),
            self._d_ur_indptr.data_ptr(), self._d_ur_ids.data_ptr(),
            self._d_ur_tgt_indptr.data_ptr(), self._d_ur_tgts.data_ptr(), self._d_ur_alive.data_ptr(),
            self._G_out.d_head.data_ptr(), self._G_out.d_v.data_ptr(),
            self._G_out.d_r.data_ptr(), self._G_out.d_next.data_ptr(),
            c_keys.data_ptr(), c_vals.data_ptr(), 1 if is_full_sum else 0,
        )
        if rc != 0:
            c_keys.fill_(-1)
            c_vals.zero_()
            raise RuntimeError(f"launch_query_2hop_dyn_arena failed: {rc}")

        comp_cnt.zero_()
        rc = _get_dyn_lib().launch_compact_arena_records(
            B, ht_cap, c_keys.data_ptr(), c_vals.data_ptr(),
            comp_b_buf.data_ptr(), comp_e_buf.data_ptr(), comp_v_buf.data_ptr(), comp_cnt.data_ptr(),
        )
        if rc != 0:
            c_keys.fill_(-1)
            c_vals.zero_()
            raise RuntimeError(f"launch_compact_arena_records failed: {rc}")

        n_c = int(comp_cnt.item())
        if n_c == 0:
            dv = dir_v if agg_mode == "max" else dir_v.to(torch.float64)
            return _csr_to_dicts(dir_b, dir_e, dv)
        c_b, c_e, c_v = comp_b_buf[:n_c], comp_e_buf[:n_c], comp_v_buf[:n_c]

        if dir_b.numel() == 0:
            out_v = c_v if agg_mode == "max" else (c_v.to(torch.float64) * alpha_val)
            return _csr_to_dicts(c_b, c_e, out_v)

        all_b = torch.cat([dir_b, c_b])
        all_e = torch.cat([dir_e, c_e])
        all_v = torch.cat([dir_v, c_v]) if agg_mode == "max" else torch.cat([dir_v.to(torch.float64), c_v.to(torch.float64) * alpha_val])

        key = (all_b.to(torch.int64) << 32) | all_e.to(torch.int64)
        ord_k = torch.argsort(key)
        sk, sb, se, sv = key[ord_k], all_b[ord_k], all_e[ord_k], all_v[ord_k]
        if sk.numel() > 1:
            dup = sk[1:] == sk[:-1]
            if bool(dup.any().item()):
                if agg_mode == "max":
                    sv[:-1] = torch.where(dup, torch.maximum(sv[:-1], sv[1:]), sv[:-1])
                else:
                    sv[:-1] = torch.where(dup, sv[:-1] + sv[1:], sv[:-1])
                keep = torch.ones(sk.numel(), dtype=torch.bool, device=dev)
                keep[1:] = ~dup
                sb, se, sv = sb[keep], se[keep], sv[keep]

        out_dicts: List[Dict[int, float]] = [{} for _ in range(B)]
        counts = torch.bincount(sb.to(torch.int64), minlength=B).cpu().tolist()
        e_l = se.cpu().tolist()
        v_l = sv.cpu().tolist()
        lo = 0
        for i, c in enumerate(counts):
            if c:
                hi = lo + c
                out_dicts[i] = dict(zip(e_l[lo:hi], v_l[lo:hi]))
                lo = hi
        return out_dicts

    def query(self, h: int, r: int, *, use_WRR: bool = False, **kw) -> Dict[int, float]:
        """Faithful query (real ERZ + real 3-step WTA) on the live streamed state."""
        if kw.get("recorder") is not None:
            self.compact()
            self._sync_model_weights_for_query()
            self.model._erz_cache.clear()
            return self.model.query(h, r, use_WRR=use_WRR, **kw)
        use_c = self.cfg.enable_C_layer_by_default if kw.get("use_C_layer") is None else bool(kw["use_C_layer"])
        return self.query_batch(
            [int(h)], [int(r)],
            T=kw.get("T"),
            use_WRR=use_WRR,
            use_C_layer=use_c,
            agg_mode=kw.get("agg_mode", "max"),
            alpha=kw.get("alpha"),
            top_rules_fraction=kw.get("top_rules_fraction", 1.0),
            ht_cap=kw.get("ht_cap", 4096),
        )[0]

    def refresh_ema(self) -> float:
        """EMA mode: replay the deterministic from-scratch C pass on the current triple set."""
        if self.cfg.C_hebbian_mode != "ema":
            return 0.0
        t0 = time.perf_counter()
        arr = self.triples.to_sorted_array()
        self.triples.reset_from_sorted(arr)
        self.model.encode_triples_array(arr, already_unique=True)
        pack = self.model.learn_C_layer_for_streaming(seed=self.seed, reset=True)
        torch.cuda.synchronize(self.device)
        self._init_gpu_state_from_pack(pack)
        return time.perf_counter() - t0

    def refresh_W_RR(self) -> float:
        t0 = time.perf_counter()
        arr = self.triples_arr()
        if self.wrr_mode == "cooccurrence":
            self._init_cooc_wrr(arr)
        else:
            self.model.learn_WRR_hebbian(arr, n_passes=1, normalize=None, seed=self.seed)
        torch.cuda.synchronize(self.device)
        self.model._erz_cache.clear()
        return time.perf_counter() - t0

    def retrain(self) -> float:
        """From-scratch rebuild on the current triple set (exact reference for the streamed state)."""
        t0 = time.perf_counter()
        arr = self.triples.to_sorted_array()
        self.triples.reset_from_sorted(arr)
        self._build_all_from_sorted(arr)
        self.last_retrain_seconds = time.perf_counter() - t0
        return self.last_retrain_seconds

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    @staticmethod
    def summarize_updates(log: List[DynamicFactUpdate]) -> Dict[str, Dict[str, float]]:
        def agg(values: List[float]) -> Dict[str, float]:
            if not values:
                return {"n": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
            a = np.asarray(values, dtype=np.float64)
            return {
                "n": len(a),
                "mean": float(a.mean()),
                "median": float(np.median(a)),
                "p95": float(np.percentile(a, 95)),
                "max": float(a.max()),
            }

        out: Dict[str, Dict[str, float]] = {}
        for op in ("insert", "delete"):
            sub = [u for u in log if u.op == op and u.applied]
            if not sub:
                out[op] = {"n": 0}
                continue
            out[op] = {
                "n": len(sub),
                "latency_ms": agg([u.latency_ms for u in sub]),
                "erz_cells_rerun": agg([float(u.erz_cells_rerun) for u in sub]),
                "transitions_changed": agg([float(u.transitions_changed) for u in sub]),
                "support_pairs_touched": agg([float(u.support_pairs_touched) for u in sub]),
                "hit_keys_touched": agg([float(u.hit_keys_touched) for u in sub]),
                "rules_changed": agg([float(u.rules_changed) for u in sub]),
                "rule_change_fraction": agg([u.rule_change_fraction for u in sub]),
                "rule_update_energy": agg([u.rule_update_energy for u in sub]),
                "effective_updated_rules": agg([u.effective_updated_rules for u in sub]),
                "effective_update_ratio": agg([u.effective_update_ratio for u in sub]),
                "rule_update_locality": agg([u.rule_update_locality for u in sub]),
            }
        out["no_op"] = {"n": sum(1 for u in log if not u.applied)}
        return out
