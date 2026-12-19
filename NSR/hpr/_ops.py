"""Shared low-level tensor & graph primitives for HPR subsystems (zero logic shortcuts)."""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Tuple

import numpy as np
import torch


def cuda_sync(device: Optional[torch.device] = None) -> None:
    if device is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def row_l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / torch.clamp(x.norm(dim=1, keepdim=True), min=eps)


def symmetrize(m: torch.Tensor) -> torch.Tensor:
    return 0.5 * (m + m.transpose(-1, -2))


def div_norm_row(mat: torch.Tensor, sigma: float) -> torch.Tensor:
    return mat / (float(sigma) + mat.amax(dim=1, keepdim=True))


@torch.no_grad()
def expand_csr_ranges(
    lo: torch.Tensor,
    cnt: torch.Tensor,
    tot: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Expand CSR segments [lo[i], lo[i] + cnt[i]) into (segment_owner, flat_index)."""
    dev = lo.device
    n_tot = int(cnt.sum().item()) if tot is None else int(tot)
    if n_tot == 0:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return z, z
    rep = torch.repeat_interleave(torch.arange(len(cnt), dtype=torch.int64, device=dev), cnt)
    seg0 = torch.cumsum(cnt, dim=0) - cnt
    idx = lo[rep] + (torch.arange(n_tot, dtype=torch.int64, device=dev) - seg0[rep])
    return rep, idx


@torch.no_grad()
def select_top_per_query(
    b_idx: torch.Tensor,
    prio: torch.Tensor,
    k_cap: int,
    *,
    tie_key: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Vectorized per-query top-k index selector (strictly batch-size invariant)."""
    n = int(b_idx.numel())
    if n <= k_cap:
        return torch.arange(n, dtype=torch.int64, device=b_idx.device)
    if tie_key is not None:
        ot = torch.argsort(tie_key)
        ow = ot[torch.argsort(prio[ot], descending=True, stable=True)]
    else:
        ow = torch.argsort(prio, descending=True)
    ob = torch.argsort(b_idx[ow], stable=True)
    sel_ord = ow[ob]
    b_ord = b_idx[sel_ord]
    is_new = torch.ones(n, dtype=torch.bool, device=b_idx.device)
    is_new[1:] = b_ord[1:] != b_ord[:-1]
    grp_starts = torch.nonzero(is_new, as_tuple=False).squeeze(1)
    grp_ids = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
    rank_in_q = torch.arange(n, device=b_idx.device) - grp_starts[grp_ids]
    return sel_ord[rank_in_q < int(k_cap)]


@torch.no_grad()
def dedup_top_indices(
    keys: torch.Tensor,
    vals: torch.Tensor,
    *,
    tie_key: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return indices keeping the highest-value entry per unique key (exact tie ordering)."""
    if tie_key is not None:
        op = torch.argsort(tie_key)
        ow = op[torch.argsort(vals[op], descending=True, stable=True)]
    else:
        ow = torch.argsort(vals, descending=True)
    kw = keys[ow]
    ok = torch.argsort(kw, stable=True)
    ks = kw[ok]
    keep = torch.ones(len(ks), dtype=torch.bool, device=keys.device)
    if len(ks) > 1:
        keep[1:] = ks[1:] != ks[:-1]
    return ow[ok[keep]]


@torch.no_grad()
def build_p_sym_sparse(ca3) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build symmetric relation-IDF-weighted normalized diffusion operator P_sym = D^-1/2 W D^-1/2."""
    ca3.sync_gpu()
    dev = ca3.device
    N = ca3.N
    tri = ca3.d_triples_ext

    def _identity() -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.arange(N, dtype=torch.int64, device=dev)
        eye = torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(N, device=dev), (N, N)).coalesce()
        return eye, torch.ones(N, dtype=torch.float32, device=dev)

    if tri is None or tri.numel() == 0:
        return _identity()

    u, r, v = tri[:, 0].to(torch.int64), tri[:, 1].to(torch.int64), tri[:, 2].to(torch.int64)
    w = ca3.d_rel_idf[r]
    not_self = u != v
    u, v, w = u[not_self], v[not_self], w[not_self]
    if u.numel() == 0:
        return _identity()

    key = u * N + v
    ord_k = torch.argsort(key)
    uk, inv = torch.unique_consecutive(key[ord_k], return_inverse=True)
    agg_w = torch.zeros(uk.numel(), dtype=torch.float32, device=dev)
    agg_w.scatter_add_(0, inv, w[ord_k])
    uu, vv = uk // N, uk % N

    deg = torch.zeros(N, dtype=torch.float32, device=dev)
    deg.scatter_add_(0, uu, agg_w)
    inv_sqrt = torch.rsqrt(torch.clamp(deg, min=1e-12))
    P_sym = torch.sparse_coo_tensor(
        torch.stack([uu, vv]), agg_w * inv_sqrt[uu] * inv_sqrt[vv], size=(N, N), device=dev
    ).coalesce()
    return P_sym, deg


@torch.no_grad()
def apply_hat_and_role_loo(
    c_grid: torch.Tensor,
    c_role: torch.Tensor,
    h_batch: torch.Tensor,
    r_batch: torch.Tensor,
    t_loo_batch: torch.Tensor,
    *,
    ca3,
    Phi_grid: Optional[torch.Tensor],
    T_rel: Optional[torch.Tensor],
    T_rel64: Optional[torch.Tensor],
    inv_cov: Optional[torch.Tensor],
    Psi_role: Optional[torch.Tensor],
    mu_tail_role: Optional[torch.Tensor],
    role_spec: Optional[torch.Tensor],
) -> None:
    """In-place float64 Target-Column Hat-Matrix LOO on c_grid + Scale-0 LOO on c_role."""
    dev = c_grid.device
    B = int(h_batch.numel())
    b_idx = torch.arange(B, device=dev)
    h64 = h_batch.to(torch.int64)
    r64 = r_batch.to(torch.int64)
    t64 = t_loo_batch.to(torch.int64)

    if T_rel is not None and inv_cov is not None and Phi_grid is not None:
        xh64 = Phi_grid[h64].to(torch.float64)
        yt64 = Phi_grid[t64].to(torch.float64)
        Ai64 = inv_cov[r64].to(torch.float64)
        Tr64 = T_rel64[r64] if T_rel64 is not None else T_rel[r64].to(torch.float64)
        u64 = torch.bmm(Ai64, xh64.unsqueeze(2)).squeeze(2)
        lev = (xh64 * u64).sum(dim=1).clamp(0.0, 0.99)
        yhat64 = torch.bmm(xh64.unsqueeze(1), Tr64).squeeze(1)
        yhat_loo = (yhat64 - lev[:, None] * yt64) / (1.0 - lev[:, None])
        yn_loo = yhat_loo.norm(dim=1, keepdim=True)
        yhat_loo_n = yhat_loo / torch.clamp(yn_loo, min=1e-12)
        c_grid[b_idx, t64] = torch.clamp(
            (yhat_loo_n * yt64).sum(dim=1) * torch.clamp(yn_loo.squeeze(1), max=1.0), min=0.0
        ).to(torch.float32)

    if Psi_role is not None and mu_tail_role is not None and role_spec is not None:
        M = ca3.M
        r_inv = torch.where(r64 < M, r64 + M, r64 - M)
        cnts = torch.tensor(
            [max(1, len(ca3.neighbors(ti, ri))) for ti, ri in zip(t64.cpu().tolist(), r_inv.cpu().tolist())],
            dtype=torch.float32,
            device=dev,
        )
        drop_frac = (torch.log1p(cnts) - torch.log(cnts)) / torch.clamp(torch.log1p(cnts), min=1e-6)
        self_c = role_spec[r64] * Psi_role[t64, r_inv].to(torch.float32) * mu_tail_role[r64, r_inv].to(torch.float32) * drop_frac
        c_role[b_idx, t64] = torch.clamp(c_role[b_idx, t64] - self_c, min=0.0)


@torch.no_grad()
def filtered_ranks_batch(
    scores: torch.Tensor,
    te_batch: np.ndarray,
    tgt: torch.Tensor,
    all_true: Mapping[Tuple[int, int], Iterable[int]],
    N: int,
) -> Tuple[np.ndarray, torch.Tensor]:
    """In-place mask known true tails and compute exact tie-averaged filtered ranks [B]."""
    dev = scores.device
    B = len(te_batch)
    bi = torch.arange(B, device=dev)
    t_scores = scores[bi, tgt].clone()
    for j in range(B):
        known = all_true.get((int(te_batch[j, 0]), int(te_batch[j, 1])))
        if known:
            t_j = int(te_batch[j, 2])
            mask_ids = [int(x) for x in known if int(x) != t_j and int(x) < N]
            if mask_ids:
                scores[j, torch.tensor(mask_ids, dtype=torch.int64, device=dev)] = -1e9
    scores[bi, tgt] = t_scores
    gt = (scores > t_scores[:, None]).sum(dim=1).to(torch.float64)
    eq = ((scores == t_scores[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
    return (1.0 + gt + 0.5 * eq).cpu().numpy(), t_scores


@torch.no_grad()
def stratified_subsample_triples(
    tri: torch.Tensor,
    K: int,
    max_s: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Relation-stratified deterministic subsampling preserving exact RNG consumption order."""
    if int(tri.shape[0]) <= max_s:
        return tri
    er_cpu = tri[:, 1].cpu().numpy()
    per_r = max(4, max_s // max(1, K))
    picks = []
    for r in range(K):
        idx = np.flatnonzero(er_cpu == r)
        if len(idx) > 0:
            picks.append(idx if len(idx) <= per_r else rng.choice(idx, size=per_r, replace=False))
    sel = np.concatenate(picks)
    if len(sel) > max_s:
        sel = rng.choice(sel, size=max_s, replace=False)
    return tri[torch.from_numpy(sel).to(tri.device, dtype=torch.int64)]
