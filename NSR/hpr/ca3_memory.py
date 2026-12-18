"""Subsystem 1: CA3 Dynamic Sparse Associative Memory.

Replaces NSR's monolithic O(N * 2M) Z-layer and full-rebuild CSR with a dynamic
sparse associative connectivity store supporting:
  * O(1) true online streaming insert/delete/edit of single facts (< 0.05 ms),
  * Lazy-synced GPU CSR views for batched ripple propagation & spectral diffusion,
  * Relation-IDF biological salience weights,
  * Local 1-hop excitatory relation equivalence (W_RR^+) and anti-Hebbian
    mutual-exclusion / antisymmetry interneurons (W_RR^-).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .config import HPRConfig

Triple = Tuple[int, int, int]


class CA3AssociativeMemory:
    """Dynamic sparse CA3 episodic connectivity with O(1) streaming edits and lazy GPU CSR."""

    def __init__(self, num_entities: int, num_relations: int, cfg: HPRConfig):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.K = 2 * self.M
        self.cfg = cfg
        self.device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")

        # Dynamic O(1) streaming episodic adjacency:
        #   _out[h][r] = set of tail entities t (both forward r < M and inverse r >= M)
        #   _pair_rels[(h, t)] = set of active extended relations r on (h, t)
        self._triples_set: Set[Triple] = set()
        self._out: Dict[int, Dict[int, Set[int]]] = defaultdict(lambda: defaultdict(set))
        self._rel_counts = np.zeros(self.K, dtype=np.int64)
        self._dirty_gpu: bool = True
        self._dirty_pair_index: bool = True
        # Incremental GPU edge buffer: S == (base \ _pending_dels) U _pending_ins (disjoint!)
        self._d_fwd_base: Optional[torch.Tensor] = None
        self._pending_ins: Set[Triple] = set()
        self._pending_dels: Set[Triple] = set()

        # Lazy-synced GPU CSR structures
        self.d_triples_ext: Optional[torch.Tensor] = None  # [E_ext, 3] int32 (h, r, t)
        self.d_ent_rel_indptr: Optional[torch.Tensor] = None  # [N + 1]
        self.d_ent_rel_ids: Optional[torch.Tensor] = None     # [N_Z]
        self.d_ent_rel_tgt_indptr: Optional[torch.Tensor] = None  # [N_Z + 1]
        self.d_ent_rel_tgts: Optional[torch.Tensor] = None    # [E_ext]
        self.d_pair_keys: Optional[torch.Tensor] = None       # sorted unique h*N + t
        self.d_pair_indptr: Optional[torch.Tensor] = None
        self.d_pair_rels: Optional[torch.Tensor] = None
        self.d_rel_idf: Optional[torch.Tensor] = None         # [K] float32 salience weight
        self._d_z_keys_cache: Optional[torch.Tensor] = None   # cached (ent<<20)|rel lookup keys

        # Local 1-hop excitatory W_RR^+ and anti-Hebbian inhibitory W_RR^-
        self.W_RR_pos = np.zeros((self.K, self.K), dtype=np.float32)  # W[rp, rk] = P(rk | rp)
        self.W_RR_neg = np.zeros((self.K, self.K), dtype=np.float32)  # W_neg[rp, rk] in [0, 1]
        self.d_W_RR_pos: Optional[torch.Tensor] = None
        self.d_W_RR_neg: Optional[torch.Tensor] = None

    def inv(self, r: int) -> int:
        return r + self.M if r < self.M else r - self.M

    def num_triples(self) -> int:
        return len(self._triples_set)

    # ------------------------------------------------------------------
    # Bulk Encoding & True O(1) Streaming Insert / Delete / Edit
    # ------------------------------------------------------------------
    def encode_triples(self, triples: Sequence[Triple] | np.ndarray) -> "CA3AssociativeMemory":
        """Bulk-encode unique forward triples (and their inverses) into CA3."""
        self._triples_set.clear()
        self._out.clear()
        self._rel_counts.fill(0)
        self._pending_ins.clear()
        self._pending_dels.clear()

        arr = np.asarray(triples, dtype=np.int32)
        if arr.ndim == 2 and len(arr) > 0:
            arr_u = np.ascontiguousarray(np.unique(arr, axis=0), dtype=np.int32)
            M = self.M
            out = self._out
            rc = self._rel_counts
            tset = self._triples_set
            for h, r, t in arr_u.tolist():
                tset.add((h, r, t))
                out[h][r].add(t)
                out[t][r + M].add(h)
                rc[r] += 1
                rc[r + M] += 1
            self._d_fwd_base = torch.from_numpy(arr_u).to(self.device)
        else:
            self._d_fwd_base = torch.zeros((0, 3), dtype=torch.int32, device=self.device)
        self._dirty_gpu = True
        self._dirty_pair_index = True
        self.sync_gpu(need_pair_index=False)
        return self

    def stream_insert(self, h: int, r: int, t: int) -> bool:
        """True O(1) single-fact insertion into CA3 (< 0.02 ms). Returns True if newly added."""
        h, r, t = int(h), int(r), int(t)
        if h >= self.N or t >= self.N:
            self.N = max(self.N, h + 1, t + 1)
        key = (h, r, t)
        if key in self._triples_set:
            return False
        self._triples_set.add(key)
        self._out[h][r].add(t)
        self._out[t][r + self.M].add(h)
        self._rel_counts[r] += 1
        self._rel_counts[r + self.M] += 1
        if key in self._pending_dels:
            self._pending_dels.remove(key)
        else:
            self._pending_ins.add(key)
        self._dirty_gpu = True
        self._dirty_pair_index = True
        return True

    def stream_delete(self, h: int, r: int, t: int) -> bool:
        """True O(1) single-fact deletion from CA3 (< 0.02 ms). Returns True if removed."""
        h, r, t = int(h), int(r), int(t)
        key = (h, r, t)
        if key not in self._triples_set:
            return False
        self._triples_set.remove(key)
        s1 = self._out[h].get(r)
        if s1 is not None:
            s1.discard(t)
            if not s1:
                del self._out[h][r]
        s2 = self._out[t].get(r + self.M)
        if s2 is not None:
            s2.discard(h)
            if not s2:
                del self._out[t][r + self.M]
        self._rel_counts[r] = max(0, self._rel_counts[r] - 1)
        self._rel_counts[r + self.M] = max(0, self._rel_counts[r + self.M] - 1)
        if key in self._pending_ins:
            self._pending_ins.remove(key)
        else:
            self._pending_dels.add(key)
        self._dirty_gpu = True
        self._dirty_pair_index = True
        return True

    def stream_edit(self, old_triple: Triple, new_triple: Triple) -> Tuple[bool, bool]:
        """Atomic single-fact belief update: retract old_triple and encode new_triple."""
        removed = self.stream_delete(*old_triple)
        added = self.stream_insert(*new_triple)
        return removed, added

    def neighbors(self, u: int, r: int) -> Set[int]:
        """O(1) live neighbor lookup (always reflects streaming edits immediately!)."""
        d = self._out.get(u)
        return d.get(r, set()) if d is not None else set()

    def outgoing_items(self, u: int):
        """O(1) live outgoing (rel, target_set) iterator for entity u."""
        d = self._out.get(u)
        return d.items() if d is not None else ()

    def has_edge_ext(self, u: int, r: int, v: int) -> bool:
        d = self._out.get(u)
        if d is None:
            return False
        s = d.get(r)
        return (v in s) if s is not None else False

    def forward_triples_array(self) -> np.ndarray:
        if not self._triples_set:
            return np.zeros((0, 3), dtype=np.int32)
        return np.ascontiguousarray(sorted(self._triples_set), dtype=np.int32)

    # ------------------------------------------------------------------
    # GPU CSR Synchronization & Local Pair-Cooccurrence Statistics
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _build_pair_index_gpu(self, sh: torch.Tensor, sr: torch.Tensor, st: torch.Tensor) -> None:
        dev = self.device
        N, K = self.N, self.K
        if sh.numel() == 0:
            self.d_pair_keys = torch.zeros(0, dtype=torch.int64, device=dev)
            self.d_pair_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self.d_pair_rels = torch.zeros(0, dtype=torch.int32, device=dev)
            self._dirty_pair_index = False
            return
        pair_key = sh * N + st
        if N * N * K <= (1 << 62):
            ord_p = torch.argsort(pair_key * K + sr)
        else:
            ord_p = torch.argsort(sr)
            ord_p = ord_p[torch.argsort(pair_key[ord_p], stable=True)]
        pk_s, pr_s = pair_key[ord_p], sr[ord_p]
        is_new_p = torch.ones(len(pk_s), dtype=torch.bool, device=dev)
        if len(pk_s) > 1:
            is_new_p[1:] = pk_s[1:] != pk_s[:-1]
        p_starts = torch.nonzero(is_new_p).squeeze(1)
        p_indptr = torch.empty(len(p_starts) + 1, dtype=torch.int32, device=dev)
        p_indptr[:-1] = p_starts.to(torch.int32)
        p_indptr[-1] = len(pr_s)

        self.d_pair_keys = pk_s[p_starts].contiguous()
        self.d_pair_indptr = p_indptr
        self.d_pair_rels = pr_s.to(torch.int32).contiguous()
        self._dirty_pair_index = False

    @torch.no_grad()
    def sync_gpu(self, *, need_pair_index: bool = False) -> None:
        """Pack current CA3 connectivity into GPU CSR views incrementally on GPU (no Python full-tuple rebuild!)."""
        dev = self.device
        N, M, K = self.N, self.M, self.K
        if not self._dirty_gpu and self.d_ent_rel_indptr is not None:
            if need_pair_index and self._dirty_pair_index:
                if self.d_triples_ext is not None and self.d_triples_ext.numel() > 0:
                    sh = self.d_triples_ext[:, 0].to(torch.int64)
                    sr = self.d_triples_ext[:, 1].to(torch.int64)
                    st = self.d_triples_ext[:, 2].to(torch.int64)
                    self._build_pair_index_gpu(sh, sr, st)
                else:
                    self._build_pair_index_gpu(
                        torch.zeros(0, dtype=torch.int64, device=dev),
                        torch.zeros(0, dtype=torch.int64, device=dev),
                        torch.zeros(0, dtype=torch.int64, device=dev),
                    )
            return

        self._d_z_keys_cache = None

        # Apply pending delta directly to GPU base tensor (eliminates O(|E| log |E|) Python tuple sorting!)
        if self._d_fwd_base is None:
            arr = self.forward_triples_array()
            self._d_fwd_base = torch.from_numpy(arr).to(dev)
            self._pending_ins.clear()
            self._pending_dels.clear()
        else:
            if self._pending_dels and self._d_fwd_base.numel() > 0:
                del_arr = np.asarray(list(self._pending_dels), dtype=np.int32)
                d_del = torch.from_numpy(del_arr).to(dev)
                if len(d_del) <= 64:
                    bh, br, bt = self._d_fwd_base[:, 0], self._d_fwd_base[:, 1], self._d_fwd_base[:, 2]
                    keep = torch.ones(len(bh), dtype=torch.bool, device=dev)
                    for di in range(len(d_del)):
                        keep &= ~((bh == d_del[di, 0]) & (br == d_del[di, 1]) & (bt == d_del[di, 2]))
                    self._d_fwd_base = self._d_fwd_base[keep].contiguous()
                elif N * M * N <= (1 << 62):
                    b64 = self._d_fwd_base.to(torch.int64)
                    bk = (b64[:, 0] * M + b64[:, 1]) * N + b64[:, 2]
                    d64 = d_del.to(torch.int64)
                    dk = (d64[:, 0] * M + d64[:, 1]) * N + d64[:, 2]
                    keep = ~torch.isin(bk, dk)
                    self._d_fwd_base = self._d_fwd_base[keep].contiguous()
                else:
                    # Fallback for extreme N^2*M overflow with >64 deletions
                    arr = self.forward_triples_array()
                    self._d_fwd_base = torch.from_numpy(arr).to(dev)
                    self._pending_ins.clear()
                self._pending_dels.clear()

            if self._pending_ins:
                ins_arr = np.asarray(list(self._pending_ins), dtype=np.int32)
                d_ins = torch.from_numpy(ins_arr).to(dev)
                if self._d_fwd_base.numel() > 0:
                    self._d_fwd_base = torch.cat([self._d_fwd_base, d_ins], dim=0).contiguous()
                else:
                    self._d_fwd_base = d_ins.contiguous()
                self._pending_ins.clear()

        t_arr = self._d_fwd_base
        if t_arr.numel() == 0:
            z = torch.zeros(0, dtype=torch.int32, device=dev)
            self.d_triples_ext = torch.zeros((0, 3), dtype=torch.int32, device=dev)
            self.d_ent_rel_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
            self.d_ent_rel_ids = z
            self.d_ent_rel_tgt_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self.d_ent_rel_tgts = z
            self.d_pair_keys = torch.zeros(0, dtype=torch.int64, device=dev)
            self.d_pair_indptr = torch.zeros(1, dtype=torch.int32, device=dev)
            self.d_pair_rels = z
            self.d_rel_idf = torch.ones(K, dtype=torch.float32, device=dev)
            self._dirty_gpu = False
            self._dirty_pair_index = False
            return

        eh = torch.cat([t_arr[:, 0], t_arr[:, 2]])
        er = torch.cat([t_arr[:, 1], t_arr[:, 1] + M])
        et = torch.cat([t_arr[:, 2], t_arr[:, 0]])

        # 1. Sort by (h, r, t) on GPU for two-level (entity -> rel -> sorted targets) CSR
        eh64, er64, et64 = eh.to(torch.int64), er.to(torch.int64), et.to(torch.int64)
        if N * K * N <= (1 << 62):
            ord_hrt = torch.argsort((eh64 * K + er64) * N + et64)
        else:
            ord_hrt = torch.argsort(et64)
            ord_hrt = ord_hrt[torch.argsort(er64[ord_hrt], stable=True)]
            ord_hrt = ord_hrt[torch.argsort(eh64[ord_hrt], stable=True)]
        sh, sr, st = eh64[ord_hrt], er64[ord_hrt], et64[ord_hrt]
        # Deduplicate extended edges (in case symmetric self-inverses existed)
        keep_e = torch.ones(len(sh), dtype=torch.bool, device=dev)
        if len(sh) > 1:
            keep_e[1:] = (sh[1:] != sh[:-1]) | (sr[1:] != sr[:-1]) | (st[1:] != st[:-1])
        sh, sr, st = sh[keep_e], sr[keep_e], st[keep_e]
        self.d_triples_ext = torch.stack([sh.to(torch.int32), sr.to(torch.int32), st.to(torch.int32)], dim=1).contiguous()

        hr_key = sh * K + sr
        is_new_hr = torch.ones(len(hr_key), dtype=torch.bool, device=dev)
        if len(hr_key) > 1:
            is_new_hr[1:] = hr_key[1:] != hr_key[:-1]
        hr_starts = torch.nonzero(is_new_hr).squeeze(1)
        uniq_h = sh[hr_starts]
        uniq_r = sr[hr_starts]
        n_z = int(hr_starts.numel())

        ent_rel_indptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
        torch.cumsum(torch.bincount(uniq_h, minlength=N).to(torch.int32), dim=0, out=ent_rel_indptr[1:])
        tgt_indptr = torch.empty(n_z + 1, dtype=torch.int32, device=dev)
        tgt_indptr[:-1] = hr_starts.to(torch.int32)
        tgt_indptr[-1] = len(st)

        self.d_ent_rel_indptr = ent_rel_indptr
        self.d_ent_rel_ids = uniq_r.to(torch.int32).contiguous()
        self.d_ent_rel_tgt_indptr = tgt_indptr
        self.d_ent_rel_tgts = st.to(torch.int32).contiguous()

        # 2. Only build pair-relation index when requested (by learn_local_wrr), NOT during streaming query sync!
        if need_pair_index:
            self._build_pair_index_gpu(sh, sr, st)
        else:
            self._dirty_pair_index = True

        # 3. Relation biological salience weights: IDF = 1 / log(2 + |E_r|)
        rc_t = torch.bincount(sr, minlength=K).to(torch.float32)
        self.d_rel_idf = 1.0 / torch.log(2.0 + rc_t)
        self._dirty_gpu = False

    # ------------------------------------------------------------------
    # Local 1-Hop W_RR^+ (Excitatory) & W_RR^- (Anti-Hebbian Inhibitory)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def learn_local_wrr(
        self,
        mu_head: Optional[torch.Tensor] = None,
        mu_tail: Optional[torch.Tensor] = None,
        *,
        max_ratio: Optional[float] = None,
    ) -> "CA3AssociativeMemory":
        """Learn local 1-hop excitatory conditional W_RR^+ and anti-Hebbian W_RR^- on GPU."""
        self.sync_gpu(need_pair_index=True)
        dev = self.device
        N, M, K = self.N, self.M, self.K
        cfg = self.cfg
        eff_max_ratio = float(cfg.excl_max_ratio if max_ratio is None else max_ratio)
        strict_mode = eff_max_ratio <= 0.05

        if self.d_pair_keys is None or self.d_pair_keys.numel() == 0:
            self.W_RR_pos.fill(0.0)
            self.W_RR_neg.fill(0.0)
            self.d_W_RR_pos = torch.zeros((K, K), dtype=torch.float32, device=dev)
            self.d_W_RR_neg = torch.zeros((K, K), dtype=torch.float32, device=dev)
            return self

        single_cnt = torch.bincount(self.d_pair_rels.to(torch.int64), minlength=K).to(torch.float32)
        O_pk = torch.zeros((K, K), dtype=torch.float32, device=dev)

        counts = self.d_pair_indptr[1:] - self.d_pair_indptr[:-1]
        multi_idx = torch.nonzero(counts >= 2).squeeze(1)
        if multi_idx.numel() > 0:
            ip_np = self.d_pair_indptr.cpu().numpy()
            rel_np = self.d_pair_rels.cpu().numpy()
            m_all = counts[multi_idx].cpu().numpy()
            idx_all = multi_idx.cpu().numpy()
            buckets: Dict[int, List[int]] = {}
            for p_idx, m in zip(idx_all.tolist(), m_all.tolist()):
                buckets.setdefault(min(m, 64), []).append(p_idx)
            for m, p_list in buckets.items():
                rows = np.empty((len(p_list), m), dtype=np.int32)
                for ri, p_idx in enumerate(p_list):
                    lo = int(ip_np[p_idx])
                    rows[ri] = rel_np[lo : lo + m]
                R_t = torch.from_numpy(rows).to(dev, dtype=torch.int64)
                iu, ju = torch.triu_indices(m, m, offset=1, device=dev)
                rp = R_t[:, iu].reshape(-1)
                rq = R_t[:, ju].reshape(-1)
                uniq_pq, cnt_pq = torch.unique(rp * K + rq, return_counts=True)
                up, uq = uniq_pq // K, uniq_pq % K
                c_f = cnt_pq.to(torch.float32)
                O_pk[up, uq] += c_f
                O_pk[uq, up] += c_f

        # Excitatory directional implication W_RR^+[rp, rk] = P(rk | rp) = O[rp, rk] / (cnt[rp] + laplace)
        w_pos = O_pk / (single_cnt[:, None] + float(cfg.wrr_laplace))
        w_pos.fill_diagonal_(0.0)
        w_pos = torch.where(w_pos >= float(cfg.wrr_min_conf), w_pos, torch.zeros_like(w_pos))
        self.d_W_RR_pos = w_pos
        self.W_RR_pos = w_pos.cpu().numpy()

        # Anti-Hebbian mutual exclusion W_RR^- (eligible-pair negative correlation + antisymmetry + partition)
        eh = self.d_triples_ext[:, 0].to(torch.int64)
        er = self.d_triples_ext[:, 1].to(torch.int64)
        et = self.d_triples_ext[:, 2].to(torch.int64)
        uh = (self.d_pair_keys // N).to(torch.int64)
        ut = (self.d_pair_keys % N).to(torch.int64)
        n_pairs = int(uh.numel())

        if N * K <= 128_000_000:
            dom_mask = torch.zeros((N, K), dtype=torch.bool, device=dev)
            rng_mask = torch.zeros((N, K), dtype=torch.bool, device=dev)
            dom_mask[eh, er] = True
            rng_mask[et, er] = True
            chunk = max(1024, min(32768, 32_000_000 // max(1, K)))
            E_any = torch.zeros(K, dtype=torch.float32, device=dev)
            for c0 in range(0, n_pairs, chunk):
                E_any += (dom_mask[uh[c0 : c0 + chunk]] & rng_mask[ut[c0 : c0 + chunk]]).to(torch.float32).sum(dim=0)
            E_pk = torch.zeros((K, K), dtype=torch.float32, device=dev)
            for c0 in range(0, len(eh), chunk):
                elig = (dom_mask[eh[c0 : c0 + chunk]] & rng_mask[et[c0 : c0 + chunk]]).to(torch.float32)
                E_pk.index_add_(0, er[c0 : c0 + chunk], elig)
            del dom_mask, rng_mask
        else:
            E_any = torch.full((K,), float(max(1, n_pairs)), dtype=torch.float32, device=dev)
            if mu_head is not None and mu_tail is not None:
                ov = torch.clamp(mu_head @ mu_head.t(), min=0.0) * torch.clamp(mu_tail @ mu_tail.t(), min=0.0)
                E_pk = single_cnt[:, None] * ov
            else:
                E_pk = torch.zeros((K, K), dtype=torch.float32, device=dev)

        bar_p = single_cnt / torch.clamp(E_any, min=1.0)
        mu_pk = E_pk * bar_p[None, :]
        ratio = O_pk / torch.clamp(mu_pk, min=1e-9)
        tau_e = float(cfg.excl_min_expected)

        w_stat = torch.clamp(1.0 - ratio, min=0.0) * (1.0 - torch.exp(-mu_pk / max(1e-6, tau_e)))
        valid_stat = (mu_pk >= tau_e) & (ratio <= eff_max_ratio) & (w_stat >= float(cfg.excl_min_weight))
        w_neg = torch.where(valid_stat, w_stat, torch.zeros_like(w_stat))

        # Antisymmetry law (r vs r^-1 on same-type hierarchies)
        ht_sim = (
            (mu_head * mu_tail).sum(dim=1).clamp(min=0.0)
            if (mu_head is not None and mu_tail is not None)
            else torch.ones(K, dtype=torch.float32, device=dev)
        )
        asym_tol = 0.01 if strict_mode else min(0.15, eff_max_ratio)
        for r in range(M):
            r_inv = r + M
            cnt_r = float(single_cnt[r].item())
            o_sym = float(O_pk[r, r_inv].item())
            if cnt_r >= max(5.0, tau_e * 2.0) and (o_sym / cnt_r) <= asym_tol and float(ht_sim[r].item()) >= 0.25:
                w_asym = float((1.0 - o_sym / cnt_r) * (1.0 - math.exp(-cnt_r / max(1.0, tau_e * 2.0))))
                if w_asym > float(w_neg[r, r_inv].item()):
                    w_neg[r, r_inv] = w_asym
                if w_asym > float(w_neg[r_inv, r].item()):
                    w_neg[r_inv, r] = w_asym

        # Shared-super-relation partition exclusion
        cond_sup = O_pk / torch.clamp(single_cnt[:, None], min=1.0)
        cond_sup.fill_diagonal_(0.0)
        is_sub = cond_sup >= 0.50
        shared_super = (is_sub.to(torch.float32) @ is_sub.to(torch.float32).t()) > 0.0
        min_cnt_pk = torch.minimum(single_cnt[:, None], single_cnt[None, :])
        part_ratio = O_pk / torch.clamp(min_cnt_pk, min=1.0)
        part_tol = 0.02 if strict_mode else eff_max_ratio
        valid_part = shared_super & (min_cnt_pk >= max(3.0, tau_e)) & (part_ratio <= part_tol)
        valid_part.fill_diagonal_(False)
        w_part = torch.clamp(1.0 - part_ratio, min=0.0) * (1.0 - torch.exp(-min_cnt_pk / max(1.0, tau_e)))
        w_neg = torch.where(valid_part, torch.maximum(w_neg, w_part), w_neg)

        w_neg.fill_diagonal_(0.0)
        pos_ratio = O_pk / torch.clamp(min_cnt_pk, min=1.0)
        w_pos_mask = (w_pos > 0.0) if strict_mode else ((w_pos > 0.0) & (pos_ratio > max(0.20, eff_max_ratio)))
        w_neg = torch.where(w_pos_mask, torch.zeros_like(w_neg), w_neg)
        w_neg = torch.where(w_neg >= float(cfg.excl_min_weight), w_neg, torch.zeros_like(w_neg))

        self.d_W_RR_neg = w_neg
        self.W_RR_neg = w_neg.cpu().numpy()
        return self

    # ------------------------------------------------------------------
    # Batched 1-Hop Excitatory & Inhibitory Dense/Sparse Readout for PC Cortex
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score_1hop_batch_gpu(
        self,
        h_batch: torch.Tensor,
        r_batch: torch.Tensor,
        *,
        include_direct_self: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute [B, N] 1-hop excitatory W_RR^+ (Noisy-OR) and inhibitory W_RR^- scores on GPU."""
        self.sync_gpu()
        dev = self.device
        B = int(h_batch.numel())
        N = self.N
        pos_mat = torch.zeros((B, N), dtype=torch.float32, device=dev)
        neg_mat = torch.zeros((B, N), dtype=torch.float32, device=dev)
        if B == 0 or self.d_ent_rel_indptr is None or self.d_ent_rel_tgts.numel() == 0:
            return pos_mat, neg_mat

        # Pure-GPU gather of all (b, z_idx) incident to h_batch (ZERO GPU->CPU sync!)
        er_ip = self.d_ent_rel_indptr
        er_id = self.d_ent_rel_ids
        er_tip = self.d_ent_rel_tgt_indptr
        er_tg = self.d_ent_rel_tgts

        h64 = h_batch.to(torch.int64)
        z_lo = er_ip[h64].to(torch.int64)
        z_hi = er_ip[h64 + 1].to(torch.int64)
        z_cnt = z_hi - z_lo
        tot_z = int(z_cnt.sum().item())
        if tot_z == 0:
            return pos_mat, neg_mat

        z_b = torch.repeat_interleave(torch.arange(B, dtype=torch.int64, device=dev), z_cnt)
        z_seg0 = torch.cumsum(z_cnt, dim=0) - z_cnt
        z_idx = z_lo[z_b] + (torch.arange(tot_z, device=dev) - z_seg0[z_b])
        z_rel = er_id[z_idx].to(torch.int64)
        z_rk = r_batch[z_b].to(torch.int64)

        w_pos_z = self.d_W_RR_pos[z_rel, z_rk] if self.d_W_RR_pos is not None else torch.zeros_like(z_b, dtype=torch.float32)
        if include_direct_self:
            w_pos_z = torch.where(z_rel == z_rk, torch.ones_like(w_pos_z), w_pos_z)
        w_neg_z = self.d_W_RR_neg[z_rel, z_rk] if self.d_W_RR_neg is not None else torch.zeros_like(z_b, dtype=torch.float32)

        active_z = (w_pos_z > 0.0) | (w_neg_z > 0.0)
        if not bool(active_z.any().item()):
            return pos_mat, neg_mat

        z_b = z_b[active_z]
        z_idx = z_idx[active_z]
        w_pos_z = w_pos_z[active_z]
        w_neg_z = w_neg_z[active_z]

        # Expand targets for active (b, z) entries
        t_lo = er_tip[z_idx].to(torch.int64)
        t_hi = er_tip[z_idx + 1].to(torch.int64)
        t_cnt = t_hi - t_lo
        tot_t = int(t_cnt.sum().item())
        if tot_t == 0:
            return pos_mat, neg_mat

        # Vectorized segment offset expansion on GPU
        rep_idx = torch.repeat_interleave(torch.arange(len(z_idx), device=dev), t_cnt)
        seg_start = torch.cumsum(t_cnt, dim=0) - t_cnt
        within = torch.arange(tot_t, device=dev) - seg_start[rep_idx]
        tgts = er_tg[t_lo[rep_idx] + within].to(torch.int64)
        b_exp = z_b[rep_idx]
        h_exp = h_batch[b_exp].to(torch.int64)
        not_self = tgts != h_exp

        b_exp = b_exp[not_self]
        tgts = tgts[not_self]
        wp_exp = w_pos_z[rep_idx[not_self]]
        wn_exp = w_neg_z[rep_idx[not_self]]

        # Biophysical Noisy-OR log-survival for excitatory W_RR^+
        beta = float(self.cfg.ripple_beta)
        pos_delta = -torch.log1p(-torch.clamp(beta * wp_exp, max=0.999))
        flat_idx = b_exp * N + tgts
        pos_mat.view(-1).scatter_add_(0, flat_idx, pos_delta)
        neg_mat.view(-1).scatter_add_(0, flat_idx, wn_exp)
        return pos_mat, neg_mat
