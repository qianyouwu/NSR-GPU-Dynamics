"""Standalone offline reference solvers, pure-merge controls, and statistical helpers
for HPR-CLS biological-dynamics irreplaceability experiments.

STRICT ENGINE-FREEZE GUARANTEE:
  - `NSR/hpr/cls_dynamics.py` is NEVER modified (stays frozen at `sha256 = b6b52454bf3d3c1a`,
    AST banned ops == []).
  - Exact matrix-solve (`torch.linalg.solve`) and orthogonal Procrustes SVD (`torch.linalg.svd`)
    exist EXCLUSIVELY in this offline reference module for controlled mechanism comparison.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics

Triple = Tuple[int, int, int]


# ==============================================================================
# 1. Statistical Helpers (Finite-Sample Bootstrap, Matched HM, Holm-Bonferroni)
# ==============================================================================
def holm_bonferroni(p_values: Mapping[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    items = sorted(((k, float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, p * float(m - rank))
        running_max = max(running_max, adj)
        out[k] = round(running_max, 5)
    return out


def paired_t_ci95(vals: Sequence[float]) -> Dict[str, Any]:
    """Mean, sample std, and exact 95% Student-t CI half-width (supports n >= 2)."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "ci95_half": 0.0}
    mean = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": round(mean, 5), "std": 0.0, "ci95_lo": round(mean, 5), "ci95_hi": round(mean, 5), "ci95_half": 0.0}
    sd = float(arr.std(ddof=1))
    # Exact two-sided t_{0.975, df} table for small df, normal approx for df > 30
    t_crit_table = {
        1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
        6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
        11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
        16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
        25: 2.0595, 30: 2.0423,
    }
    df = n - 1
    if df in t_crit_table:
        t_crit = t_crit_table[df]
    elif df < 30:
        # Linear interpolation between nearest tabulated dfs
        keys = sorted(t_crit_table.keys())
        lo_k = max(k for k in keys if k <= df)
        hi_k = min(k for k in keys if k >= df)
        t_crit = t_crit_table[lo_k] + (t_crit_table[hi_k] - t_crit_table[lo_k]) * (df - lo_k) / max(1, hi_k - lo_k)
    else:
        t_crit = 1.9600
    half = t_crit * sd / math.sqrt(float(n))
    return {
        "n": n,
        "mean": round(mean, 5),
        "std": round(sd, 5),
        "ci95_lo": round(mean - half, 5),
        "ci95_hi": round(mean + half, 5),
        "ci95_half": round(half, 5),
    }


def clustered_paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Clustered paired bootstrap on mean(a) - mean(b) with finite-sample p >= 1/(B+1)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    cl = np.asarray(clusters, dtype=np.int64)
    if len(diff) == 0:
        return {"mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_value": 1.0, "n_boot": n_boot, "n_clusters": 0}
    uniq_c, inv_c = np.unique(cl, return_inverse=True)
    n_c = len(uniq_c)
    c_cnt = np.bincount(inv_c, minlength=n_c).astype(np.float64)
    c_sum = np.bincount(inv_c, weights=diff, minlength=n_c)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot = c_sum[idx].sum(axis=1) / np.maximum(1.0, c_cnt[idx].sum(axis=1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_le = float((1 + int(np.sum(boot <= 0.0))) / float(n_boot + 1))
    p_ge = float((1 + int(np.sum(boot >= 0.0))) / float(n_boot + 1))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff": round(obs, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "p_value": round(p_two, 5),
        "n_boot": int(n_boot),
        "n_clusters": int(n_c),
    }


def clustered_paired_hmean_bootstrap(
    a1: np.ndarray,
    a2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Clustered paired bootstrap DIRECTLY on HM(mean(x1), mean(x2)) inside every resample."""
    cl = np.asarray(clusters, dtype=np.int64)
    if len(cl) == 0:
        return {"mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_value": 1.0, "n_boot": n_boot, "n_clusters": 0}
    uniq_c, inv_c = np.unique(cl, return_inverse=True)
    n_c = len(uniq_c)
    c_cnt = np.bincount(inv_c, minlength=n_c).astype(np.float64)
    sa1 = np.bincount(inv_c, weights=np.asarray(a1, dtype=np.float64), minlength=n_c)
    sa2 = np.bincount(inv_c, weights=np.asarray(a2, dtype=np.float64), minlength=n_c)
    sb1 = np.bincount(inv_c, weights=np.asarray(b1, dtype=np.float64), minlength=n_c)
    sb2 = np.bincount(inv_c, weights=np.asarray(b2, dtype=np.float64), minlength=n_c)

    def _hm(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (2.0 * x * y) / np.maximum(1e-12, x + y)

    obs_a = float(_hm(np.array([np.mean(a1)]), np.array([np.mean(a2)]))[0])
    obs_b = float(_hm(np.array([np.mean(b1)]), np.array([np.mean(b2)]))[0])
    obs = obs_a - obs_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    denom = np.maximum(1.0, c_cnt[idx].sum(axis=1))
    ma1, ma2 = sa1[idx].sum(axis=1) / denom, sa2[idx].sum(axis=1) / denom
    mb1, mb2 = sb1[idx].sum(axis=1) / denom, sb2[idx].sum(axis=1) / denom
    boot = _hm(ma1, ma2) - _hm(mb1, mb2)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_le = float((1 + int(np.sum(boot <= 0.0))) / float(n_boot + 1))
    p_ge = float((1 + int(np.sum(boot >= 0.0))) / float(n_boot + 1))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff": round(obs, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "p_value": round(p_two, 5),
        "n_boot": int(n_boot),
        "n_clusters": int(n_c),
    }


def classify_verdict(
    ci95_lo: float,
    ci95_hi: float,
    *,
    practical_margin: Optional[float] = None,
    lesion_and_rescue_passed: bool = True,
) -> str:
    """Standard 3-way verdict specified in HPR-CLS-Gemini.md:
      - '有独立功能收益'
      - '可由更简单方案解释'
      - '现有样本无法区分'
    """
    thr = 0.0 if practical_margin is None else float(practical_margin)
    if ci95_lo > thr and lesion_and_rescue_passed:
        return "有独立功能收益"
    if practical_margin is not None and ci95_hi <= thr:
        return "可由更简单方案解释"
    if ci95_hi < 0.0:
        return "可由更简单方案解释"
    return "现有样本无法区分"


# ==============================================================================
# 2. Experiment A Reference Controls (Pure Merge, Exact Merge, Procrustes, Static Solve)
# ==============================================================================
def zero_all_fast_traces(m: HPRCLSDynamics) -> None:
    """Zero all 4 fast hippocampal traces cleanly (no residual fast readout)."""
    if m.T_fast is not None:
        m.T_fast.zero_()
    if m.hom_slow is not None:
        m.hom_fast = m.hom_slow.clone()
    if m.mu_tail_slow is not None:
        m.mu_tail_fast = m.mu_tail_slow.clone()
    if m.role_spec_slow is not None:
        m.role_spec_fast = m.role_spec_slow.clone()


def disable_fast_readout_post_sleep(m: HPRCLSDynamics) -> None:
    """Post-sleep evaluation discipline: ALL arms disable fast readout identically."""
    zero_all_fast_traces(m)


def frequency_stratified_derangement(
    rel_ids: Sequence[int],
    rel_counts: Mapping[int, int],
    rng: np.random.Generator,
    n_strata: int = 3,
) -> Dict[int, int]:
    """Fixed-point-free permutation within relation-frequency strata (`perm[r] != r` ALWAYS)."""
    rlist = sorted({int(r) for r in rel_ids})
    if len(rlist) < 2:
        raise ValueError(f"Cannot build a derangement for fewer than 2 relations: {rlist}")

    # Sort by frequency and partition into strata of size >= 2
    r_sorted = sorted(rlist, key=lambda r: (int(rel_counts.get(r, 0)), r))
    eff_strata = max(1, min(int(n_strata), len(r_sorted) // 2))
    chunks: List[List[int]] = []
    base_sz = len(r_sorted) // eff_strata
    rem = len(r_sorted) % eff_strata
    pos = 0
    for s in range(eff_strata):
        sz = base_sz + (1 if s < rem else 0)
        chunks.append(r_sorted[pos : pos + sz])
        pos += sz

    mapping: Dict[int, int] = {}
    for ch in chunks:
        k = len(ch)
        assert k >= 2
        if k == 2:
            perm = [ch[1], ch[0]]
        else:
            perm = list(ch)
            for _ in range(128):
                rng.shuffle(perm)
                if all(a != b for a, b in zip(ch, perm)):
                    break
            else:
                perm = ch[1:] + ch[:1]
        for a, b in zip(ch, perm):
            assert a != b
            mapping[a] = b
    assert len(mapping) == len(rlist)
    assert all(mapping[r] != r for r in rlist)
    return mapping


@torch.no_grad()
def permute_fast_traces_jointly(m: HPRCLSDynamics, rel_mapping: Mapping[int, int]) -> None:
    """Permute forward r and inverse r+M jointly across all 4 fast traces."""
    M = m.M
    src_ext: List[int] = []
    dst_ext: List[int] = []
    for r_dst, r_src in rel_mapping.items():
        dst_ext.extend([int(r_dst), int(r_dst) + M])
        src_ext.extend([int(r_src), int(r_src) + M])
    dst_t = torch.tensor(dst_ext, dtype=torch.int64, device=m.device)
    src_t = torch.tensor(src_ext, dtype=torch.int64, device=m.device)

    if m.T_fast is not None:
        tf_old = m.T_fast.clone()
        m.T_fast[dst_t] = tf_old[src_t]
    if m.hom_fast is not None:
        hf_old = m.hom_fast.clone()
        m.hom_fast[dst_t] = hf_old[src_t]
    if m.mu_tail_fast is not None:
        mf_old = m.mu_tail_fast.clone()
        m.mu_tail_fast[dst_t] = mf_old[src_t]
    if m.role_spec_fast is not None:
        sf_old = m.role_spec_fast.clone()
        m.role_spec_fast[dst_t] = sf_old[src_t]


@torch.no_grad()
def apply_pure_fast_merge(
    m: HPRCLSDynamics,
    *,
    alpha: float,
    written_rel_ext_mask: Optional[torch.Tensor] = None,
    mode: str = "linear_merge",
) -> Dict[str, Any]:
    """Standalone pure fast-to-slow merge on a FROZEN map (ZERO Oja, ZERO supervised replay!).

    Modes:
      - 'direct_copy': for written relations ONLY, T_s += T_f, mu_s = mu_f, sp_s = sp_f, hom_s = hom_f.
      - 'linear_merge': for written relations (or engine mask), T_s += alpha * T_f,
        mu_s = normalize((1-alpha)*mu_s + alpha*mu_f), sp_s & hom_s interpolated with identical masks.
    """
    t0 = time.perf_counter()
    dev = m.device
    K = m.K

    if written_rel_ext_mask is None:
        if m.T_fast is not None:
            wmask = m.T_fast.flatten(1).norm(dim=1) > 1e-6
        else:
            wmask = torch.zeros(K, dtype=torch.bool, device=dev)
    else:
        wmask = written_rel_ext_mask.to(device=dev, dtype=torch.bool)

    if mode == "direct_copy":
        a = 1.0
    elif mode == "linear_merge":
        a = float(alpha)
    else:
        raise ValueError(f"Unknown pure merge mode: {mode}")

    n_T_changed = 0
    if m.T_slow is not None and m.T_fast is not None and a > 0.0:
        t_act = wmask & (m.T_fast.flatten(1).norm(dim=1) > 1e-6)
        n_T_changed = int(t_act.sum().item())
        if n_T_changed > 0:
            m.T_slow[t_act] = m.T_slow[t_act] + a * m.T_fast[t_act]

    if m.hom_slow is not None and m.hom_fast is not None and a > 0.0:
        if mode == "direct_copy":
            h_act = wmask & (m.hom_fast > 1e-6)
            m.hom_slow = torch.where(h_act, m.hom_fast, m.hom_slow)
        else:
            h_act = wmask & (m.hom_fast > 1e-6) & ((m.hom_fast - m.hom_slow).abs() > 1e-6)
            m.hom_slow = torch.where(h_act, (1.0 - a) * m.hom_slow + a * m.hom_fast, m.hom_slow)

    if m.mu_tail_slow is not None and m.mu_tail_fast is not None and a > 0.0:
        m_act = wmask & (m.mu_tail_fast.norm(dim=1) > 1e-6)
        if bool(m_act.any().item()):
            if mode == "direct_copy":
                mu_new = m.mu_tail_fast / torch.clamp(m.mu_tail_fast.norm(dim=1, keepdim=True), min=1e-12)
                m.mu_tail_slow = torch.where(m_act[:, None], mu_new, m.mu_tail_slow)
            else:
                mu_b = (1.0 - a) * m.mu_tail_slow + a * m.mu_tail_fast
                mu_b = mu_b / torch.clamp(mu_b.norm(dim=1, keepdim=True), min=1e-12)
                m.mu_tail_slow = torch.where(m_act[:, None], mu_b, m.mu_tail_slow)
        if m.role_spec_slow is not None and m.role_spec_fast is not None:
            if mode == "direct_copy":
                m.role_spec_slow = torch.where(m_act, m.role_spec_fast, m.role_spec_slow)
            else:
                m.role_spec_slow = torch.where(
                    m_act, (1.0 - a) * m.role_spec_slow + a * m.role_spec_fast, m.role_spec_slow
                )

    disable_fast_readout_post_sleep(m)
    m._recent_wake_edges = []
    m._recent_wake_surprises = []
    m._consolidated_edges = set(m.ca3._triples_set)
    m.sleep_pressure = 0.0
    m.sleep_count += 1
    m.wake_waves_since_sleep = 0
    return {
        "merge_sec": round(time.perf_counter() - t0, 5),
        "mode": mode,
        "alpha": a,
        "n_ext_rels_merged": n_T_changed,
        "n_supervised_edges": 0,
    }


@torch.no_grad()
def apply_exact_merge_on_shared_post_sleep_map(
    m_zeroed_post_sleep: HPRCLSDynamics,
    *,
    T_slow_pre: torch.Tensor,
    T_fast_pre: torch.Tensor,
    hom_fast_pre: torch.Tensor,
    mu_fast_pre: torch.Tensor,
    sp_fast_pre: torch.Tensor,
    unreplayed_ext_mask: torch.Tensor,
    cap_frac: float = 0.15,
) -> HPRCLSDynamics:
    """Exact merge diagnostic on the SHARED post-sleep map & base-relation updates.

    Starts from `m_zeroed_post_sleep` (identical post-sleep Oja map and base-relation updates),
    and applies `cls_dynamics.py:1812-1833` ONLY to un-replayed novel relations (prohibiting
    novel relations from participating in any supervised replay or Oja updates!).
    """
    m = copy.deepcopy(m_zeroed_post_sleep)
    dev = m.device
    umask = unreplayed_ext_mask.to(device=dev, dtype=torch.bool)
    a = float(cap_frac)

    t_act = umask & (T_fast_pre.flatten(1).norm(dim=1) > 1e-6)
    if bool(t_act.any().item()):
        m.T_slow[t_act] = T_slow_pre[t_act] + a * T_fast_pre[t_act]
    if m.hom_slow is not None and hom_fast_pre is not None:
        h_act = umask & (hom_fast_pre > 1e-6) & ((hom_fast_pre - m.hom_slow).abs() > 1e-6)
        m.hom_slow = torch.where(h_act, (1.0 - a) * m.hom_slow + a * hom_fast_pre, m.hom_slow)
    if m.mu_tail_slow is not None and mu_fast_pre is not None:
        m_act = umask & (mu_fast_pre.norm(dim=1) > 1e-6)
        if bool(m_act.any().item()):
            mu_b = (1.0 - a) * m.mu_tail_slow + a * mu_fast_pre
            mu_b = mu_b / torch.clamp(mu_b.norm(dim=1, keepdim=True), min=1e-12)
            m.mu_tail_slow = torch.where(m_act[:, None], mu_b, m.mu_tail_slow)
        if m.role_spec_slow is not None and sp_fast_pre is not None:
            m.role_spec_slow = torch.where(m_act, (1.0 - a) * m.role_spec_slow + a * sp_fast_pre, m.role_spec_slow)

    disable_fast_readout_post_sleep(m)
    return m


@torch.no_grad()
def orthogonal_procrustes_align_operators(
    Phi_src: torch.Tensor,
    Phi_tgt: torch.Tensor,
    common_entities: Sequence[int],
    T_ops: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """Label-free orthogonal Procrustes alignment on common old entities.

    Finds orthogonal Q minimizing ||Phi_src[C] Q - Phi_tgt[C]||_F via SVD (offline reference ONLY),
    and transforms relation operators via Q^T T_r Q.
    Returns `(T_aligned, rel_coord_residual_after_align)`.
    """
    idx = torch.tensor(list(common_entities), dtype=torch.int64, device=Phi_src.device)
    A = Phi_src[idx].to(torch.float64)
    B = Phi_tgt[idx].to(torch.float64)
    M = A.t() @ B
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    Q = (U @ Vh).to(torch.float32)  # [d, d], Q^T Q = I
    diff_after = (Phi_src[idx] @ Q - Phi_tgt[idx]).norm() / Phi_tgt[idx].norm().clamp(min=1e-12)
    # T_aligned[r] = Q^T T_ops[r] Q
    T_al = torch.einsum("ij,rjk,kl->ril", Q.t(), T_ops, Q)
    return T_al, float(diff_after.item())


@torch.no_grad()
def strict_clean_donor_transplant(
    m_clean_pre_wake: HPRCLSDynamics,
    m_wake_donor: HPRCLSDynamics,
    novel_rels_orig: Sequence[int],
    *,
    alpha: float = 0.15,
    align_procrustes: bool = False,
    common_old_entities: Optional[Sequence[int]] = None,
) -> Tuple[HPRCLSDynamics, Dict[str, float]]:
    """Strict Clean-Donor Transplant: starts from untouched PRE-Wake `m_clean_pre_wake`
    (which NEVER saw a single novel-relation edge!) and transplants ONLY the 4 allowed
    fast variables (T_fast, mu_tail_fast, role_spec_fast, hom_fast) for `novel_rels_orig`.
    """
    m = copy.deepcopy(m_clean_pre_wake)
    M = m.M
    ext_ids = [int(r) for r in novel_rels_orig] + [int(r) + M for r in novel_rels_orig]
    ext_t = torch.tensor(ext_ids, dtype=torch.int64, device=m.device)
    wmask = torch.zeros(m.K, dtype=torch.bool, device=m.device)
    wmask[ext_t] = True

    # Measure coordinate drift between clean pre-wake and post-wake donor
    n_min = min(int(m.Phi_grid.shape[0]), int(m_wake_donor.Phi_grid.shape[0]))
    phi_drift = float(
        (m_wake_donor.Phi_grid[:n_min] - m.Phi_grid[:n_min]).norm().item()
        / max(1e-12, float(m.Phi_grid[:n_min].norm().item()))
    )
    psi_drift = 0.0
    if m.Psi_role is not None and m_wake_donor.Psi_role is not None:
        psi_drift = float(
            (m_wake_donor.Psi_role[:n_min].to(torch.float32) - m.Psi_role[:n_min].to(torch.float32)).norm().item()
            / max(1e-12, float(m.Psi_role[:n_min].to(torch.float32).norm().item()))
        )

    T_f_src = m_wake_donor.T_fast.clone()
    align_res = phi_drift
    if align_procrustes and common_old_entities:
        T_f_src, align_res = orthogonal_procrustes_align_operators(
            m_wake_donor.Phi_grid, m.Phi_grid, common_old_entities, T_f_src
        )

    # Transplant ONLY the 4 fast tensors on novel relations into clean pre-wake model
    m.T_fast = torch.zeros_like(m.T_slow)
    m.T_fast[ext_t] = T_f_src[ext_t]
    m.hom_fast = m.hom_slow.clone()
    m.hom_fast[ext_t] = m_wake_donor.hom_fast[ext_t]
    m.mu_tail_fast = m.mu_tail_slow.clone()
    m.mu_tail_fast[ext_t] = m_wake_donor.mu_tail_fast[ext_t]
    m.role_spec_fast = m.role_spec_slow.clone()
    m.role_spec_fast[ext_t] = m_wake_donor.role_spec_fast[ext_t]

    apply_pure_fast_merge(m, alpha=alpha, written_rel_ext_mask=wmask, mode="linear_merge")
    return m, {
        "phi_grid_rel_drift_wake_vs_pre": round(phi_drift, 6),
        "psi_role_rel_drift_wake_vs_pre": round(psi_drift, 6),
        "phi_grid_rel_residual_after_align": round(align_res, 6),
    }


@torch.no_grad()
def sleep_consolidate_configurable(
    m: HPRCLSDynamics,
    *,
    seed: int = 42,
    do_oja: bool = True,
    do_capture: bool = True,
    do_fast_salience: bool = True,
    replay_mode: str = "balanced_cls",
    solver_mode: str = "engine_ode",  # "engine_ode" | "exact_static_solve" | "gd_no_momentum"
) -> Dict[str, Any]:
    """Configurable Sleep Consolidation supporting:
      1) Independent 2x2x2 mechanism switches (do_oja x do_capture x do_fast_salience)
         WITHOUT mutating `cls_dynamics.py` source code!
      2) Exact same-objective offline reference solver (`exact_static_solve`) solving
         `(C_r + (lambda + c_r) I) T_r = B_r + c_r T_cap,r` via `torch.linalg.solve`!
      3) Matched-matmul momentum-free gradient descent (`gd_no_momentum`, `elig_decay = 0.0`)!

    When `solver_mode == 'engine_ode'` and `do_capture == do_fast_salience == True`, delegates
    DIRECTLY to frozen `HPRCLSDynamics.sleep_consolidate()`!
    """
    cfg = m.cls_cfg
    if solver_mode == "engine_ode":
        orig_cap = cfg.fast_consolidation_transfer
        orig_sal = cfg.fast_salience_gain
        orig_use = cfg.use_fast_trace_consolidation
        try:
            cfg.fast_consolidation_transfer = orig_cap if do_capture else 0.0
            cfg.fast_salience_gain = orig_sal if do_fast_salience else 0.0
            cfg.use_fast_trace_consolidation = bool(do_capture or do_fast_salience)
            info = m.sleep_consolidate(
                seed=seed,
                do_oja=do_oja,
                replay_mode=replay_mode,
                do_slow_update=True,
                use_fast_trace=bool(do_capture or do_fast_salience),
            )
            info["solver_mode"] = "engine_ode"
            info["do_capture"] = bool(do_capture)
            info["do_fast_salience"] = bool(do_fast_salience)
            return info
        finally:
            cfg.fast_consolidation_transfer = orig_cap
            cfg.fast_salience_gain = orig_sal
            cfg.use_fast_trace_consolidation = orig_use

    # Offline reference solver paths ('exact_static_solve' or 'gd_no_momentum'):
    # Uses the EXACT SAME replay selection, salience weights, post-Oja map, ridge, and c_r
    # as `cls_dynamics.py:1643-1865`, replacing ONLY `_local_delta_velocity_ode`!
    t0 = time.perf_counter()
    dev = m.device
    rng = np.random.default_rng(seed + m.sleep_count * 17)
    live_set = m.ca3._triples_set
    old_anchors = [e for e in m._consolidated_edges if e in live_set]
    new_wake = [e for e in m._recent_wake_edges if e in live_set]
    fast_norm_before = float(m.T_fast.norm().item()) if m.T_fast is not None else 0.0
    fast_active = bool(do_capture or do_fast_salience)

    Phi_pre_sleep = m.Phi_grid.clone() if m.Phi_grid is not None else None
    Psi_pre_sleep = m.Psi_role.clone() if m.Psi_role is not None else None
    T_slow_pre = m.T_slow.clone() if m.T_slow is not None else None
    T_fast_pre = m.T_fast.clone() if m.T_fast is not None else None
    mu_fast_pre = m.mu_tail_fast.clone() if m.mu_tail_fast is not None else None
    mu_slow_pre = m.mu_tail_slow.clone() if m.mu_tail_slow is not None else None
    sp_fast_pre = m.role_spec_fast.clone() if m.role_spec_fast is not None else None
    hom_fast_pre = m.hom_fast.clone() if m.hom_fast is not None else None

    P_sym, deg_w = m._build_p_sym_sparse()
    m.ent_deg_w = deg_w
    if do_oja:
        m._evolve_oja_cognitive_map(P_sym, warm_start=True, n_ticks=cfg.sleep_oja_ticks, seed=seed)

    n_old, n_new = len(old_anchors), len(new_wake)
    replay_edges: List[Triple] = []
    replay_w: List[float] = []
    skip_supervised = False
    if replay_mode == "no_replay_new_only":
        if n_new == 0:
            skip_supervised = True
        else:
            replay_edges, replay_w = list(new_wake), [1.0] * n_new
    elif replay_mode == "uniform_all":
        replay_edges = list(live_set)
        replay_w = [1.0] * len(replay_edges)
    elif n_old > 0 and n_new > 0:
        w_old_each = float(cfg.sleep_old_anchor_frac) * (n_old + n_new) / float(n_old)
        w_new_each = (1.0 - float(cfg.sleep_old_anchor_frac)) * (n_old + n_new) / float(n_new)
        replay_edges = old_anchors + new_wake
        replay_w = [w_old_each] * n_old + [w_new_each] * n_new
    else:
        replay_edges = list(live_set)
        replay_w = [1.0] * len(replay_edges)

    # Exact fast-salience replay weighting matching cls_dynamics.py:1741-1775
    if (
        (not skip_supervised)
        and do_fast_salience
        and (T_fast_pre is not None)
        and (fast_norm_before > 1e-6)
        and (Phi_pre_sleep is not None)
        and (len(replay_edges) > 0)
    ):
        ea_f = np.asarray(replay_edges, dtype=np.int64)
        n_phi_pre = int(Phi_pre_sleep.shape[0])
        sal_chunks = []
        for s0 in range(0, len(ea_f), 4096):
            s1 = min(len(ea_f), s0 + 4096)
            eh = torch.from_numpy(ea_f[s0:s1, 0]).to(dev).clamp(0, n_phi_pre - 1)
            er = torch.from_numpy(ea_f[s0:s1, 1]).to(dev)
            et = torch.from_numpy(ea_f[s0:s1, 2]).to(dev).clamp(0, n_phi_pre - 1)
            ph = Phi_pre_sleep[eh]
            fast_proj = torch.bmm(ph.unsqueeze(1), T_fast_pre[er]).squeeze(1).norm(dim=1)
            if Psi_pre_sleep is not None and mu_fast_pre is not None and mu_slow_pre is not None:
                d_mu = mu_fast_pre[er] - mu_slow_pre[er]
                role_sal = (Psi_pre_sleep[et].to(torch.float32) * d_mu).sum(dim=1).abs()
                sal_chunks.append(fast_proj + 0.5 * role_sal)
            else:
                sal_chunks.append(fast_proj)
        sal_vec = torch.cat(sal_chunks, dim=0)
        sal_mean = float(sal_vec.mean().item())
        if sal_mean > 1e-6:
            sal_norm = (sal_vec / sal_mean).cpu().numpy()
            rw_arr = np.asarray(replay_w, dtype=np.float64) * (1.0 + float(cfg.fast_salience_gain) * sal_norm)
            rw_arr = rw_arr * (float(sum(replay_w)) / max(1e-9, float(rw_arr.sum())))
            replay_w = rw_arr.tolist()

    n_replayed_rels = 0
    n_unreplayed_merged = 0
    if not skip_supervised and len(replay_edges) > 0:
        tri_rep = m._gather_ext_edges_tensor(replay_edges)
        w_rep = torch.tensor(replay_w + replay_w, dtype=torch.float32, device=dev)
        cap_frac = float(cfg.fast_consolidation_transfer) if do_capture else 0.0
        T_cap = (T_slow_pre + T_fast_pre) if (do_capture and T_slow_pre is not None and T_fast_pre is not None) else T_slow_pre
        T_start = (T_slow_pre + cap_frac * T_fast_pre) if (do_capture and T_slow_pre is not None and T_fast_pre is not None) else m.T_slow

        K, d = m.K, m.d
        eh, er, et = tri_rep[:, 0], tri_rep[:, 1], tri_rep[:, 2]
        N_g = int(m.Phi_grid.shape[0])
        valid = (eh >= 0) & (eh < N_g) & (et >= 0) & (et < N_g) & (er >= 0) & (er < K)
        eh, er, et, w_e = eh[valid], er[valid], et[valid], w_rep[valid]

        sr_sim = (m.Phi_sr[eh] * m.Phi_sr[et]).sum(dim=1).clamp(min=0.0)
        hom_sum = torch.zeros(K, dtype=torch.float32, device=dev)
        hom_cnt = torch.zeros(K, dtype=torch.float32, device=dev)
        hom_sum.scatter_add_(0, er, sr_sim * w_e)
        hom_cnt.scatter_add_(0, er, w_e)
        m.hom_slow = hom_sum / torch.clamp(hom_cnt, min=1e-6)

        ord_r = torch.argsort(er)
        eh_s, er_s, et_s, w_s = eh[ord_r], er[ord_r], et[ord_r], w_e[ord_r]
        counts = torch.bincount(er_s, minlength=K).cpu().numpy()
        starts = np.zeros(K, dtype=np.int64)
        if K > 1:
            np.cumsum(counts[:-1], out=starts[1:])

        C_mat = torch.zeros((K, d, d), dtype=torch.float32, device=dev)
        B_mat = torch.zeros((K, d, d), dtype=torch.float32, device=dev)
        active_r: List[int] = []
        ridge = float(cfg.velocity_ridge)
        for r_id in range(K):
            cnt = int(counts[r_id])
            if cnt == 0:
                continue
            active_r.append(r_id)
            s0 = int(starts[r_id])
            s1 = s0 + cnt
            X = m.Phi_grid[eh_s[s0:s1]]
            Y = m.Phi_grid[et_s[s0:s1]]
            Xw = X * w_s[s0:s1].unsqueeze(1)
            C_mat[r_id] = Xw.t() @ X
            B_mat[r_id] = Xw.t() @ Y
            if T_cap is not None and cap_frac > 0.0:
                c_scale = cap_frac * (ridge + float(C_mat[r_id].diagonal().mean().item()))
                C_mat[r_id].diagonal().add_(c_scale)
                B_mat[r_id].add_(T_cap[r_id], alpha=c_scale)

        n_replayed_rels = len(active_r)
        T_out = T_start.clone()
        if active_r:
            act_t = torch.tensor(active_r, dtype=torch.int64, device=dev)
            eye_d = torch.eye(d, dtype=torch.float32, device=dev).unsqueeze(0)
            A_a = C_mat[act_t] + ridge * eye_d
            B_a = B_mat[act_t]
            if solver_mode == "exact_static_solve":
                # Offline exact linear solve ONLY in reference solver module!
                # Solve small [K_act, d, d] (d=64) in IEEE-754 FP64 on CPU LAPACK for universal GPU arch compatibility (e.g. T4 sm_75 under CUDA 13).
                T_sol = torch.linalg.solve(
                    A_a.detach().cpu().to(torch.float64), B_a.detach().cpu().to(torch.float64)
                ).to(device=dev, dtype=torch.float32)
                T_out[act_t] = T_sol
            elif solver_mode == "gd_no_momentum":
                # Exact matched-matmul momentum-free gradient descent (elig_decay == 0.0)
                T_a = T_out[act_t]
                diag_a = A_a.diagonal(dim1=1, dim2=2).clamp(min=1e-4)
                row_l1 = A_a.abs().sum(dim=2).clamp(min=1e-4)
                D_loc = (1.0 / torch.maximum(diag_a, 0.55 * row_l1)).unsqueeze(2)
                step_eta = float(cfg.slow_eta)
                for _ in range(int(cfg.sleep_ode_ticks)):
                    grad = B_a - torch.bmm(A_a, T_a)
                    T_a = T_a + step_eta * (D_loc * grad)
                T_out[act_t] = T_a
            else:
                raise ValueError(f"Unknown solver_mode: {solver_mode}")
        m.T_slow = T_out

        # Exact same un-replayed relation merge rule as cls_dynamics.py:1808-1833!
        if cap_frac > 0.0 and T_fast_pre is not None and fast_norm_before > 1e-6:
            rep_r_counts = torch.bincount(tri_rep[:, 1], minlength=K)
            unrep_fast = (rep_r_counts == 0) & (T_fast_pre.flatten(1).norm(dim=1) > 1e-6)
            n_unreplayed_merged = int(unrep_fast.sum().item())
            if n_unreplayed_merged > 0:
                m.T_slow[unrep_fast] = T_slow_pre[unrep_fast] + cap_frac * T_fast_pre[unrep_fast]
            if hom_fast_pre is not None and hom_fast_pre.shape == m.hom_slow.shape:
                has_hf = (hom_fast_pre > 1e-6) & ((hom_fast_pre - m.hom_slow).abs() > 1e-6)
                m.hom_slow = torch.where(has_hf, (1.0 - cap_frac) * m.hom_slow + cap_frac * hom_fast_pre, m.hom_slow)

        m._evolve_ca1_role_fields(P_sym, proto_edges_ext=tri_rep, edge_weights=w_rep, update_slow_protos=True)
        if cap_frac > 0.0 and mu_fast_pre is not None and m.mu_tail_slow is not None:
            active_mu = mu_fast_pre.norm(dim=1) > 1e-6
            if bool(active_mu.any().item()):
                mu_b = (1.0 - cap_frac) * m.mu_tail_slow + cap_frac * mu_fast_pre
                mu_b = mu_b / torch.clamp(mu_b.norm(dim=1, keepdim=True), min=1e-12)
                m.mu_tail_slow = torch.where(active_mu[:, None], mu_b, m.mu_tail_slow)
            if sp_fast_pre is not None and m.role_spec_slow is not None:
                m.role_spec_slow = torch.where(
                    active_mu, (1.0 - cap_frac) * m.role_spec_slow + cap_frac * sp_fast_pre, m.role_spec_slow
                )

    # Refresh comparator snapshot & reset Wake buffers identically
    m._cons_seen_mask = (m.ent_deg_w > 1e-12).clone()
    m._cons_n_edges = max(1, len(live_set))
    m._cons_Psi_role = m.Psi_role.clone() if m.Psi_role is not None else None
    m._cons_Phi_grid = m.Phi_grid.clone() if m.Phi_grid is not None else None
    m._cons_Phi_sr = m.Phi_sr.clone() if m.Phi_sr is not None else None
    sample_cons = list(live_set)[: min(4096, len(live_set))]
    cons_surp = m._compute_ca1_comparator_surprise(sample_cons, use_consolidated_snapshot=True, return_per_edge=True)
    m.baseline_ca1_surprise = float(np.quantile(cons_surp, 0.70)) if len(cons_surp) > 0 else 0.0
    if m.T_fast is not None:
        m.T_fast.mul_(float(cfg.shy_downscale))
    if m.hom_slow is not None:
        m.hom_fast = m.hom_slow.clone()
    if m.mu_tail_slow is not None:
        m.mu_tail_fast = m.mu_tail_slow.clone()
        m.role_spec_fast = m.role_spec_slow.clone()
    m._consolidated_edges = set(live_set)
    m._recent_wake_edges = []
    m._recent_wake_surprises = []
    m.ent_novelty_tag.mul_(float(cfg.sleep_tag_decay))
    m.sleep_pressure = 0.0
    m.sleep_count += 1
    m.wake_waves_since_sleep = 0
    return {
        "sleep_sec": round(time.perf_counter() - t0, 4),
        "solver_mode": solver_mode,
        "do_oja": bool(do_oja),
        "do_capture": bool(do_capture),
        "do_fast_salience": bool(do_fast_salience),
        "n_replayed_ext_rels": n_replayed_rels,
        "n_unreplayed_merged_ext_rels": n_unreplayed_merged,
        "n_total_supervised_edges": 0 if skip_supervised else len(replay_edges),
    }


# ==============================================================================
# 3. Experiment B1 Deterministic Double-Pulse Theory Verification (FP64 & FP32)
# ==============================================================================
def run_b1_deterministic_unit_test() -> Dict[str, Any]:
    """Verify exact Double-Pulse mathematical theorem in BOTH FP64 and FP32:
      Given delta I_1 = u, delta I_2 = -(1 - alpha) u:
        - Scalar EMA: delta z_2 == 0, arbitrary fixed readout g(z_2, W) delta y_2 == 0!
        - Coupled ReLU ODE (same mask D at t1):
            delta v_2 == eta * [(alpha - eta) I + eta W D] u
          When alpha == eta: delta v_2 == eta^2 W D u.
          For active source j (u = eps e_j, D_jj = 1) and i != j:
            delta v_{2, i} == eta^2 eps W_{ij} (independent of alpha!).
        - Sub-threshold source j (v_{1, j} < 0, D_jj = 0):
            ReLU ODE gives delta v_{2, i} == 0 for i != j,
            whereas Linear Graph Recurrence STILL produces eta^2 eps W_{ij} != 0!
    """
    eta = 0.22
    K = 6
    # Deterministic symmetric coupling matrix W: positive semantic edges (0-1, 0-2, 3-4) + global inhibition
    S = np.zeros((K, K), dtype=np.float64)
    S[0, 1] = S[1, 0] = 0.65
    S[0, 2] = S[2, 0] = 0.35
    S[3, 4] = S[4, 3] = 0.80
    S_norm = S / max(1e-12, float(S.sum(axis=1).max()))
    b_exc, b_inh = 0.31, 0.23
    W_exc = b_exc * S_norm
    W_inh = -(b_inh / float(K)) * (1.0 - np.eye(K, dtype=np.float64))
    W_full = 0.5 * ((W_exc + W_inh) + (W_exc + W_inh).T)

    # Shuffled topology (derangement of nodes)
    perm = np.array([2, 3, 4, 5, 0, 1], dtype=np.int64)
    W_shuf = W_full[np.ix_(perm, perm)]

    # Base sequence I_seq [T=10, K=6]: node 0 strictly positive (>0), node 5 strictly negative (<0)
    rng = np.random.default_rng(2026)
    I_base = np.tile(np.array([2.2, 1.4, 1.1, 1.3, 1.2, -2.5], dtype=np.float64), (10, 1))
    I_base += 0.05 * rng.standard_normal(I_base.shape)
    t1, t2 = 4, 5
    eps = 0.15

    res: Dict[str, Any] = {}
    for dtype_name, dt_np in (("fp64", np.float64), ("fp32", np.float32)):
        W_d = W_full.astype(dt_np)
        W_inh_d = W_inh.astype(dt_np)
        W_shuf_d = W_shuf.astype(dt_np)
        Ib = I_base.astype(dt_np)

        sub: Dict[str, Any] = {}
        for case_name, alpha, src_j in (
            ("matched_alpha_eq_eta_active_src0", eta, 0),
            ("mismatched_alpha_035_active_src0", 0.35, 0),
            ("subthreshold_src5_relu_vs_linear", eta, 5),
        ):
            u = np.zeros(K, dtype=dt_np)
            u[src_j] = dt_np(eps)
            Ip = Ib.copy()
            Ip[t1] = Ip[t1] + u
            Ip[t2] = Ip[t2] - dt_np(1.0 - alpha) * u

            def _sim(I_arr: np.ndarray, W_m: np.ndarray, linear: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                z = np.zeros(K, dtype=dt_np)
                v = np.zeros(K, dtype=dt_np)
                v_at_t1 = np.zeros(K, dtype=dt_np)
                for t in range(t2 + 1):
                    z = dt_np(1.0 - alpha) * z + dt_np(alpha) * I_arr[t]
                    act = v if linear else np.maximum(v, dt_np(0.0))
                    v = dt_np(1.0 - eta) * v + dt_np(eta) * (I_arr[t] + W_m @ act)
                    if t == t1:
                        v_at_t1 = v.copy()
                return z, v, v_at_t1

            z0, v0, v0_t1 = _sim(Ib, W_d, linear=False)
            z1, v1, v1_t1 = _sim(Ip, W_d, linear=False)
            # Arbitrary fixed 1-step graph readout g(z, W) = z + W @ relu(z)
            y0 = z0 + W_d @ np.maximum(z0, dt_np(0.0))
            y1 = z1 + W_d @ np.maximum(z1, dt_np(0.0))

            _, v0_lin, _ = _sim(Ib, W_d, linear=True)
            _, v1_lin, _ = _sim(Ip, W_d, linear=True)
            _, v0_unc, _ = _sim(Ib, np.zeros_like(W_d), linear=False)
            _, v1_unc, _ = _sim(Ip, np.zeros_like(W_d), linear=False)
            _, v0_inh, _ = _sim(Ib, W_inh_d, linear=False)
            _, v1_inh, _ = _sim(Ip, W_inh_d, linear=False)
            _, v0_shf, _ = _sim(Ib, W_shuf_d, linear=False)
            _, v1_shf, _ = _sim(Ip, W_shuf_d, linear=False)
            _, v0_res, _ = _sim(Ib, W_d, linear=False)
            _, v1_res, _ = _sim(Ip, W_d, linear=False)

            mask0 = (v0_t1 > 0)
            mask1 = (v1_t1 > 0)
            D_vec = mask0.astype(np.float64)
            dv_obs = (v1 - v0).astype(np.float64)
            dv_th = eta * ((alpha - eta) * u.astype(np.float64) + eta * (W_full @ (D_vec * u.astype(np.float64))))
            dv_lin_obs = (v1_lin - v0_lin).astype(np.float64)
            dv_lin_th = eta * ((alpha - eta) * u.astype(np.float64) + eta * (W_full @ u.astype(np.float64)))

            non_src = np.arange(K) != src_j
            sub[case_name] = {
                "mask_preserved": bool(np.array_equal(mask0, mask1)),
                "src_active_Djj": int(D_vec[src_j]),
                "ema_max_abs_delta_z2": float(np.max(np.abs(z1 - z0))),
                "ema_readout_max_abs_delta_y2": float(np.max(np.abs(y1 - y0))),
                "ode_vs_theory_max_abs_err": float(np.max(np.abs(dv_obs - dv_th))),
                "ode_non_src_max_abs_resp": float(np.max(np.abs(dv_obs[non_src]))),
                "linear_vs_theory_max_abs_err": float(np.max(np.abs(dv_lin_obs - dv_lin_th))),
                "linear_non_src_max_abs_resp": float(np.max(np.abs(dv_lin_obs[non_src]))),
                "uncoupled_non_src_max_abs_resp": float(np.max(np.abs((v1_unc - v0_unc)[non_src]))),
                "inh_only_nbr1_resp": float((v1_inh - v0_inh)[1]),
                "intact_nbr1_resp": float(dv_obs[1]),
                "shuffled_vs_intact_max_diff": float(np.max(np.abs((v1_shf - v0_shf) - (v1 - v0)))),
                "rescued_vs_intact_max_diff": float(np.max(np.abs((v1_res - v0_res) - (v1 - v0)))),
            }
        res[dtype_name] = sub
    return res
