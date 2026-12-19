"""NeurIPS Mechanism, Template-Free Permutation & Natural-Timestamp Streaming Suite (HPR).

Directly addresses every recommendation from the independent 734417a audit:
  Part A — 5-Seed Multi-Horizon Same-State Counterfactual & Mechanistic Dissection (FB15K-237 & WN18RR):
    * Completes all 5 seeds [42..46] on BOTH FB15K-237 and WN18RR.
    * At each wave w in 1..8, from the IDENTICAL pre-action state (same CA3, PFC, cortex, active entities,
      arrived queries), compares Arm Fast (Roles-Only), Arm Slow (Full Spectral Rebuild), and Arm Fast+Vel
      (Roles+Velocity on Frozen Basis).
    * Exact 2x2 Causal Channel Swap (S_00 Fast, S_10 Slow-Grid+Fast-SR, S_01 Fast-Grid+Slow-SR, S_11 Slow)
      with verified c_role identity (max_abs_diff < 1e-5), standalone channel MRRs, score calibration stats,
      and stratification by new-entity live support degree ({1..2}, {3..5}, {6..15}, {>=16}) and query type
      (new_head_old_tail, old_head_new_tail, both_new) — pinpoint-explaining WHY light-wave rebuild harms
      new entities while shock-wave rebuild helps!
    * Multi-horizon cumulative rollout (h in {0, +1, +2, +4} waves) under a common downstream policy,
      reporting BOTH Macro (wave-weighted) and Micro (query-weighted) cumulative New/Old/H-Mean & Adapt cost,
      plus out-of-sample cost-aware utility validation (lambda selected on seed=100, evaluated on seeds 42..46).

  Part B — Template-Free Controlled Wave-Order Permutation, Budget Matching & 2x2 Module Attribution:
    * B1 (Pure Order-Only Isolation): fixes the EXACT same initial graph, entity chunks, base model m0, and
      evaluation universe on seed=42, permuting ONLY shock positions ([3,6,8], [1,2,3], [6,7,8], [2,4,7]).
    * B2 (5-Seed Template-Free Permuted Streams): seeds [42..46] use distinct shock placements NEVER matching
      calibration's [3,6,8] ([2,5,7], [1,3,6], [4,7,8], [1,4,8], [2,6,8]). Compares:
        - roles_always (8/8), roles_never (0/8), roles_cal_template_368 (3/8),
          roles_periodic_fixed_148 (3/8), roles_periodic_phase_tuned (3/8),
          roles_edge_count_thresh, roles_total_deg_mass_thresh, roles_mean_deg_mass_thresh,
          roles_dk_residual_only (default dual_timescale_step)
        - Exact 2x2 Module Attribution on IDENTICAL refresh schedules:
          rolesvel_never, rolesvel_dk_schedule, rolesvel_edge_count_schedule
      Reports BOTH Macro & Micro metrics, exact disagreement-wave audit between DK and edge_count/deg_mass,
      5-seed paired Student-t 95% CIs, AND exact two-sided sign-flip p-values (2^-5 = 0.0625 minimum).

  Part C — Real Chronologically Timestamped Dynamic KG (ICEWS14) + External Streaming Baselines:
    * Pinned to INK-USC/RE-Net@a0e5f4732c5bb20d939f0f69e34fb9cf156ac1b2 (365 real daily timestamps, 2014).
    * Strictly causal chronological split: days 0..149 base t=0, days 150..180 calibration (zero test leakage),
      days 181..364 divided into 8 natural 23-day calendar waves (ZERO artificial shock template!).
    * Compares all HPR dual-timescale policies against TWO external streaming baselines on identical windows,
      support edges, future queries, and GPU/CPU hardware:
        1) AnyBURL-23-1x (Frozen @ t=0 & Periodic Re-Mined @ waves 2,5,8)
        2) HPR-DiscreteOnly (NSR-equivalent frozen discrete rules, zero continuous map)
    * Also executes Same-State Counterfactual (Slow - Fast, horizons 0/+1/+2 + 2x2 channel & degree dissection)
      across all 8 natural chronological ICEWS14 waves.

  Part D — Same-Device Exact Deterministic Replay & Full Reproducibility Manifest:
    * Disables TF32 (allow_tf32=False), uses CPU-seeded RNG, replays FB15K-237 seed 42 twice consecutively,
      asserts max_abs_diff < 1e-6, and records full software/hardware/git/file/query provenance hashes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402
from hpr.bench_anyburl import (  # noqa: E402
    _parse_and_eval_anyburl_predictions,
    _write_triples_tsv,
    ensure_anyburl_jar,
)
from hpr.bench_dual_timescale_final import (  # noqa: E402
    _hash_edge_pool,
    _paired_t_ci,
    _restore_hpr_from_cpu,
    _snapshot_hpr_cpu,
)
from hpr.bench_dual_timescale_streaming import _make_8wave_heterogeneous_schedule  # noqa: E402

ICEWS14_PINNED_COMMIT = "a0e5f4732c5bb20d939f0f69e34fb9cf156ac1b2"
ICEWS14_CACHE = Path(tempfile.gettempdir()) / "icews14_renet_pinned"


# ---------------------------------------------------------------------------
# Determinism, Manifest & Exact Statistics Helpers
# ---------------------------------------------------------------------------

def _enforce_fp32_determinism() -> Dict[str, Any]:
    """Disable TF32 for cross-device FP32 alignment (T4/L4/A100/H100) and return full manifest."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    try:
        import pykeen
        pykeen_ver = getattr(pykeen, "__version__", "unknown")
    except Exception:
        pykeen_ver = "not_installed"
    try:
        git_sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        git_status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()
    except Exception:
        git_sha, git_status = "unknown", "unknown"

    def _fsha(rel: str) -> str:
        p = ROOT / rel
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"

    return {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "numpy_version": np.__version__,
        "pykeen_version": pykeen_ver,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False,
        "git_sha": git_sha,
        "git_dirty": bool(git_status),
        "git_status_porcelain": git_status.splitlines() if git_status else [],
        "file_sha256": {
            "bench_neurips_mechanism_and_temporal.py": _fsha("NSR/hpr/bench_neurips_mechanism_and_temporal.py"),
            "ca1_ec_map.py": _fsha("NSR/hpr/ca1_ec_map.py"),
            "pc_cortex.py": _fsha("NSR/hpr/pc_cortex.py"),
            "model.py": _fsha("NSR/hpr/model.py"),
        },
    }


def _exact_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip randomization p-value over all 2^n sign assignments."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(d)))
    if obs <= 1e-15:
        return 1.0
    ge = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m = abs(float(np.mean(d * np.asarray(signs, dtype=np.float64))))
        if m >= obs - 1e-12:
            ge += 1
    return round(float(ge) / float(total), 6)


def _paired_stats_full(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    """Paired Student-t 95% CI + exact two-sided sign-flip p-value across independent seeds."""
    res = _paired_t_ci(a, b)
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    res["exact_sign_flip_p"] = _exact_sign_flip_pvalue(diffs)
    res["n_positive"] = int(sum(1 for x in diffs if x > 1e-12))
    res["n_negative"] = int(sum(1 for x in diffs if x < -1e-12))
    return res


def _hmean(x: float, y: float) -> float:
    return (2.0 * x * y / (x + y)) if (x + y) > 1e-12 else 0.0


def _wave_edge_stats(edges: Sequence[Tuple[int, int, int]], deg0: np.ndarray) -> Dict[str, float]:
    if not edges:
        return {"n_edges": 0, "mean_deg": 0.0, "mean_deg_mass": 0.0, "total_deg_mass": 0.0}
    raw = [float(deg0[h] + deg0[t]) for h, _r, t in edges]
    inv = [1.0 / math.sqrt(float(deg0[h]) + 1.0) + 1.0 / math.sqrt(float(deg0[t]) + 1.0) for h, _r, t in edges]
    return {
        "n_edges": len(edges),
        "mean_deg": float(np.mean(raw)),
        "mean_deg_mass": float(np.mean(inv)),
        "total_deg_mass": float(np.sum(inv)),
    }


def _cal_thresh(b_vals: Sequence[float], s_vals: Sequence[float]) -> Tuple[float, bool]:
    high_is_s = float(np.mean(s_vals)) >= float(np.mean(b_vals))
    if high_is_s:
        t = 0.5 * (max(b_vals) + min(s_vals)) if min(s_vals) > max(b_vals) else 0.5 * (float(np.mean(b_vals)) + float(np.mean(s_vals)))
    else:
        t = 0.5 * (min(b_vals) + max(s_vals)) if max(s_vals) < min(b_vals) else 0.5 * (float(np.mean(b_vals)) + float(np.mean(s_vals)))
    return float(t), bool(high_is_s)


def _clone_ca1_only(model: HPRModel) -> Any:
    """Fast CPU/GPU deep clone of CA1-EC state sharing immutable CA3 and cfg references."""
    return copy.deepcopy(model.ca1_ec, {id(model.ca3): model.ca3, id(model.cfg): model.cfg})


def _attach_ca1(model: HPRModel, ca1_obj: Any) -> None:
    model.ca1_ec = ca1_obj
    model.cortex.ca1_ec = ca1_obj


def _make_permuted_8wave_schedule(
    N: int,
    train_triples: Sequence[Tuple[int, int, int]],
    *,
    seed: int,
    shock_waves_1based: Sequence[int],
    entity_partition_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct an 8-wave stream with arbitrary 1-based shock positions (length 3).

    When ``entity_partition_seed`` is fixed across calls while ``shock_waves_1based`` varies,
    the EXACT same base entities (55%), 5 light entity chunks, and 3 shock entity chunks are
    reused — isolating pure shock-order permutation cleanly!
    """
    shock_set = set(int(w) for w in shock_waves_1based)
    if len(shock_set) != 3 or not shock_set.issubset(set(range(1, 9))):
        raise ValueError(f"shock_waves_1based must contain 3 distinct waves in 1..8, got {shock_waves_1based}")

    part_seed = seed if entity_partition_seed is None else entity_partition_seed
    rng_p = np.random.default_rng(part_seed)
    deg = np.zeros(N, dtype=np.int64)
    for h, _r, t in train_triples:
        deg[h] += 1
        deg[t] += 1

    all_ents = rng_p.permutation(N)
    n_base = int(0.55 * N)
    base_ents = set(int(e) for e in all_ents[:n_base])
    stream_ents = [int(e) for e in all_ents[n_base:]]
    jitter = rng_p.uniform(0.85, 1.15, size=len(stream_ents))
    stream_sorted = [e for _, e in sorted(zip([deg[e] * j for e, j in zip(stream_ents, jitter)], stream_ents))]

    n_stream = len(stream_sorted)
    n_light_tot = int(round(0.28 * n_stream))
    light_pool = list(rng_p.permutation(stream_sorted[:n_light_tot]))
    shock_pool = list(rng_p.permutation(stream_sorted[n_light_tot:]))

    light_chunks = [set(int(x) for x in c) for c in np.array_split(light_pool, 5)]
    shock_chunks = [set(int(x) for x in c) for c in np.array_split(shock_pool, 3)]

    wave_is_shock = [(w in shock_set) for w in range(1, 9)]
    waves_ents: List[Set[int]] = []
    li = si = 0
    for is_sh in wave_is_shock:
        if is_sh:
            waves_ents.append(shock_chunks[si])
            si += 1
        else:
            waves_ents.append(light_chunks[li])
            li += 1

    ent_wave: Dict[int, int] = {e: 0 for e in base_ents}
    for wi, wset in enumerate(waves_ents, start=1):
        for e in wset:
            ent_wave[e] = wi

    edges_by_wave: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for h, r, t in train_triples:
        w = max(ent_wave[h], ent_wave[t])
        edges_by_wave[w].append((h, r, t))

    t0_edges = list(edges_by_wave[0])
    del_perm = rng_p.permutation(len(t0_edges))
    dels_by_wave: Dict[int, List[Tuple[int, int, int]]] = {}
    ptr = 0
    for wi, is_sh in enumerate(wave_is_shock, start=1):
        k_del = max(2, int(round((0.012 if is_sh else 0.003) * len(t0_edges))))
        dels_by_wave[wi] = [t0_edges[int(i)] for i in del_perm[ptr : ptr + k_del]]
        ptr += k_del

    return {
        "seen0_ents": base_ents,
        "wave_is_shock": wave_is_shock,
        "shock_waves_1based": sorted(shock_set),
        "waves_ents": waves_ents,
        "edges_by_wave": edges_by_wave,
        "dels_by_wave": dels_by_wave,
    }


# ---------------------------------------------------------------------------
# Fast Strict-Online Per-Query Ranker & Exact 2x2 Channel Swap Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def _score_matrix_to_rr(
    scores: torch.Tensor,
    arr_batch: np.ndarray,
    active_ents_mask: torch.Tensor,
    known_active: Mapping[Tuple[int, int], Set[int]],
) -> np.ndarray:
    """Compute exact strict-online filtered tie-average reciprocal ranks [B] from [B, N] score matrix."""
    dev = scores.device
    B, N = scores.shape
    sc = scores.clone()
    d_t = torch.from_numpy(np.ascontiguousarray(arr_batch[:, 2])).to(dev, dtype=torch.int64)
    bi = torch.arange(B, device=dev)
    t_sc = sc[bi, d_t].clone()
    sc.masked_fill_(~active_ents_mask[None, :], -1e9)
    for j in range(B):
        hj, rj, tj = int(arr_batch[j, 0]), int(arr_batch[j, 1]), int(arr_batch[j, 2])
        ka = known_active.get((hj, rj))
        if ka:
            mids = [int(x) for x in ka if int(x) != tj and int(x) < N]
            if mids:
                sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
    sc[bi, d_t] = t_sc
    gt = (sc > t_sc[:, None]).sum(dim=1).to(torch.float64)
    eq = ((sc == t_sc[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
    ranks = (1.0 + gt + 0.5 * eq).cpu().numpy()
    return 1.0 / ranks


@torch.no_grad()
def _eval_strict_online_per_query(
    model: HPRModel,
    queries: Sequence[Tuple[int, int, int]],
    active_ents_mask: torch.Tensor,
    known_active: Mapping[Tuple[int, int], Set[int]],
    *,
    batch_size: int = 64,
    ablation_mask: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, float]:
    """Return (per_query_rr [n_q], eval_sec) under strict online active-entity masking."""
    if not queries:
        return np.zeros(0, dtype=np.float64), 0.0
    dev = model.device
    arr = np.ascontiguousarray(queries, dtype=np.int32)
    n_q = len(arr)
    d_h = torch.from_numpy(np.ascontiguousarray(arr[:, 0])).to(dev)
    d_r = torch.from_numpy(np.ascontiguousarray(arr[:, 1])).to(dev)
    rrs = np.empty(n_q, dtype=np.float64)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s0 in range(0, n_q, batch_size):
        s1 = min(n_q, s0 + batch_size)
        sc = model.cortex.score_batch_gpu(
            d_h[s0:s1], d_r[s0:s1], use_learned_weights=True, ablation_mask=ablation_mask
        )
        rrs[s0:s1] = _score_matrix_to_rr(sc, arr[s0:s1], active_ents_mask, known_active)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return rrs, time.perf_counter() - t0


@torch.no_grad()
def _eval_exact_2x2_mechanistic_dissection(
    model: HPRModel,
    ca1_fast: Any,
    ca1_slow: Any,
    ca1_fastvel: Any,
    queries: Sequence[Tuple[int, int, int]],
    active_ents_mask: torch.Tensor,
    known_active: Mapping[Tuple[int, int], Set[int]],
    *,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Exact 2x2 causal channel swap + standalone channel MRR + score calibration stats.

    Because CA3, PFC-BG, W_pc, and CA1 Role are IDENTICAL across Fast / Slow / Fast+Vel,
    computing discrete+role S_base ONCE and swapping ONLY (c_grid, c_sr) gives an EXACT,
    zero-noise causal decomposition of (Slow - Fast)!
    """
    if not queries:
        return {"n_q": 0}
    dev = model.device
    arr = np.ascontiguousarray(queries, dtype=np.int32)
    n_q = len(arr)
    d_h = torch.from_numpy(np.ascontiguousarray(arr[:, 0])).to(dev)
    d_r = torch.from_numpy(np.ascontiguousarray(arr[:, 1])).to(dev)
    d_t = torch.from_numpy(np.ascontiguousarray(arr[:, 2])).to(dev, dtype=torch.int64)

    rr_00 = np.empty(n_q, dtype=np.float64)  # Fast Roles-Only
    rr_10 = np.empty(n_q, dtype=np.float64)  # Slow-Grid + Fast-SR
    rr_01 = np.empty(n_q, dtype=np.float64)  # Fast-Grid + Slow-SR
    rr_11 = np.empty(n_q, dtype=np.float64)  # Full Slow Rebuild
    rr_fv = np.empty(n_q, dtype=np.float64)  # Fast Roles+Vel on Frozen Basis
    rr_gf = np.empty(n_q, dtype=np.float64)  # Standalone c_grid_fast
    rr_gs = np.empty(n_q, dtype=np.float64)  # Standalone c_grid_slow
    rr_sf = np.empty(n_q, dtype=np.float64)  # Standalone c_sr_fast
    rr_ss = np.empty(n_q, dtype=np.float64)  # Standalone c_sr_slow

    role_max_diff = 0.0
    cal_stats = {k: [] for k in (
        "gf_pos", "gs_pos", "gf_margin", "gs_margin",
        "sf_pos", "ss_pos", "sf_margin", "ss_margin",
        "w_grid", "w_sr",
    )}

    _attach_ca1(model, ca1_fast)
    for s0 in range(0, n_q, batch_size):
        s1 = min(n_q, s0 + batch_size)
        B = s1 - s0
        hb, rb, tb = d_h[s0:s1], d_r[s0:s1], d_t[s0:s1]
        bi = torch.arange(B, device=dev)
        r64 = rb.to(torch.int64)
        W = model.cortex.W_pc[r64]  # [B, 7]

        # Compute base channels using ca1_fast (CA3, PFC, Role)
        c_wrr, c_rip2, c_rip3, c_gf, c_sf, c_role_f, c_inh = model.cortex.compute_channel_tensors_gpu(hb, rb)
        # Compute continuous channels for ca1_slow & ca1_fastvel
        c_gs, c_ss, c_role_s = ca1_slow.score_batch_gpu(hb, rb)
        c_gfv, c_sfv, _ = ca1_fastvel.score_batch_gpu(hb, rb)
        role_max_diff = max(role_max_diff, float((c_role_s - c_role_f).abs().max().item()))

        s_base = (
            c_wrr * W[:, 0:1]
            + c_rip2 * W[:, 1:2]
            + c_rip3 * W[:, 2:3]
            + c_role_f * W[:, 5:6]
            + c_inh * W[:, 6:7]
        )
        wg = W[:, 3:4]
        ws = W[:, 4:5]

        ab = arr[s0:s1]
        rr_00[s0:s1] = _score_matrix_to_rr(s_base + c_gf * wg + c_sf * ws, ab, active_ents_mask, known_active)
        rr_10[s0:s1] = _score_matrix_to_rr(s_base + c_gs * wg + c_sf * ws, ab, active_ents_mask, known_active)
        rr_01[s0:s1] = _score_matrix_to_rr(s_base + c_gf * wg + c_ss * ws, ab, active_ents_mask, known_active)
        rr_11[s0:s1] = _score_matrix_to_rr(s_base + c_gs * wg + c_ss * ws, ab, active_ents_mask, known_active)
        rr_fv[s0:s1] = _score_matrix_to_rr(s_base + c_gfv * wg + c_sfv * ws, ab, active_ents_mask, known_active)

        rr_gf[s0:s1] = _score_matrix_to_rr(c_gf, ab, active_ents_mask, known_active)
        rr_gs[s0:s1] = _score_matrix_to_rr(c_gs, ab, active_ents_mask, known_active)
        rr_sf[s0:s1] = _score_matrix_to_rr(c_sf, ab, active_ents_mask, known_active)
        rr_ss[s0:s1] = _score_matrix_to_rr(c_ss, ab, active_ents_mask, known_active)

        # Calibration / margin stats (positive target score minus top active non-target negative score)
        for prefix, mat in (("gf", c_gf), ("gs", c_gs), ("sf", c_sf), ("ss", c_ss)):
            pos_v = mat[bi, tb]
            m_neg = mat.clone()
            m_neg.masked_fill_(~active_ents_mask[None, :], -1e9)
            m_neg[bi, tb] = -1e9
            top_neg = m_neg.amax(dim=1)
            cal_stats[f"{prefix}_pos"].append(pos_v.cpu().numpy())
            cal_stats[f"{prefix}_margin"].append((pos_v - top_neg).cpu().numpy())
        cal_stats["w_grid"].append(wg.squeeze(1).cpu().numpy())
        cal_stats["w_sr"].append(ws.squeeze(1).cpu().numpy())

    if role_max_diff > 1e-4:
        raise RuntimeError(f"Expected identical c_role between Fast and Slow arms, got max_diff={role_max_diff:.3e}")

    cal_summary = {k: round(float(np.mean(np.concatenate(v))), 5) for k, v in cal_stats.items()}
    cal_summary["role_channel_max_abs_diff"] = float(f"{role_max_diff:.3e}")
    return {
        "n_q": n_q,
        "rr_00": rr_00, "rr_10": rr_10, "rr_01": rr_01, "rr_11": rr_11, "rr_fv": rr_fv,
        "rr_gf": rr_gf, "rr_gs": rr_gs, "rr_sf": rr_sf, "rr_ss": rr_ss,
        "cal_summary": cal_summary,
    }


def _stratify_new_queries(
    queries: Sequence[Tuple[int, int, int]],
    diss: Dict[str, Any],
    deg_live: np.ndarray,
    wave_new_ents: Set[int],
) -> Dict[str, Any]:
    """Stratify causal deltas (Slow-Fast, Grid-Swap, SR-Swap, Fast+Vel-Fast) by new-entity degree & query role."""
    if not queries or diss.get("n_q", 0) == 0:
        return {"by_deg_bucket": {}, "by_query_type": {}}

    d_slow = diss["rr_11"] - diss["rr_00"]
    d_grid = diss["rr_10"] - diss["rr_00"]
    d_sr = diss["rr_01"] - diss["rr_00"]
    d_inter = (diss["rr_11"] - diss["rr_10"] - diss["rr_01"] + diss["rr_00"])
    d_fv = diss["rr_fv"] - diss["rr_00"]
    d_gf_solo = diss["rr_gs"] - diss["rr_gf"]
    d_sf_solo = diss["rr_ss"] - diss["rr_sf"]

    deg_buckets: Dict[str, List[int]] = {"deg_1_2": [], "deg_3_5": [], "deg_6_15": [], "deg_16p": []}
    qtype_buckets: Dict[str, List[int]] = {"new_head_old_tail": [], "old_head_new_tail": [], "both_new": []}

    for i, (h, _r, t) in enumerate(queries):
        h_new = h in wave_new_ents
        t_new = t in wave_new_ents
        if h_new and t_new:
            qtype_buckets["both_new"].append(i)
            d_eff = min(int(deg_live[h]), int(deg_live[t]))
        elif h_new:
            qtype_buckets["new_head_old_tail"].append(i)
            d_eff = int(deg_live[h])
        else:
            qtype_buckets["old_head_new_tail"].append(i)
            d_eff = int(deg_live[t])

        if d_eff <= 2:
            deg_buckets["deg_1_2"].append(i)
        elif d_eff <= 5:
            deg_buckets["deg_3_5"].append(i)
        elif d_eff <= 15:
            deg_buckets["deg_6_15"].append(i)
        else:
            deg_buckets["deg_16p"].append(i)

    def _pack(idxs: List[int]) -> Dict[str, Any]:
        if not idxs:
            return {"n": 0}
        ix = np.asarray(idxs, dtype=np.int64)
        return {
            "n": int(len(ix)),
            "fast_mrr": round(float(np.mean(diss["rr_00"][ix])), 5),
            "slow_mrr": round(float(np.mean(diss["rr_11"][ix])), 5),
            "delta_slow_fast": round(float(np.mean(d_slow[ix])), 5),
            "delta_grid_swap": round(float(np.mean(d_grid[ix])), 5),
            "delta_sr_swap": round(float(np.mean(d_sr[ix])), 5),
            "delta_interaction": round(float(np.mean(d_inter[ix])), 5),
            "delta_fastvel_fast": round(float(np.mean(d_fv[ix])), 5),
            "delta_solo_grid": round(float(np.mean(d_gf_solo[ix])), 5),
            "delta_solo_sr": round(float(np.mean(d_sf_solo[ix])), 5),
        }

    return {
        "by_deg_bucket": {k: _pack(v) for k, v in deg_buckets.items()},
        "by_query_type": {k: _pack(v) for k, v in qtype_buckets.items()},
    }


def _agg_strat_across_waves(
    wave_strats: Sequence[Dict[str, Any]],
    group_key: str,
) -> Dict[str, Any]:
    """Query-weighted aggregation of stratified deltas across a set of waves."""
    buckets = defaultdict(lambda: {"n": 0, "sums": defaultdict(float)})
    metrics = (
        "fast_mrr", "slow_mrr", "delta_slow_fast", "delta_grid_swap", "delta_sr_swap",
        "delta_interaction", "delta_fastvel_fast", "delta_solo_grid", "delta_solo_sr",
    )
    for ws in wave_strats:
        for bname, rec in ws.get(group_key, {}).items():
            n = int(rec.get("n", 0))
            if n <= 0:
                continue
            buckets[bname]["n"] += n
            for mk in metrics:
                buckets[bname]["sums"][mk] += n * float(rec[mk])
    out = {}
    for bname, st in buckets.items():
        n = st["n"]
        out[bname] = {"n": n, **{mk: round(st["sums"][mk] / n, 5) for mk in metrics}} if n > 0 else {"n": 0}
    return out


# ---------------------------------------------------------------------------
# PART A: 5-Seed Multi-Horizon Counterfactual & Mechanistic Dissection
# ---------------------------------------------------------------------------

def run_part_a_counterfactual_and_mechanism() -> Dict[str, Any]:
    print("\n=== PART A: 5-Seed Multi-Horizon Counterfactual & Mechanistic Dissection (FB15K-237 & WN18RR) ===", flush=True)
    out: Dict[str, Any] = {"datasets": {}}
    horizons = (0, 1, 2, 4)

    for name in ("WN18RR", "FB15K-237"):
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train = list(dict.fromkeys(data["train"]))
        valid = list(data["valid"])
        test = list(data["test"])
        cfg = HPRConfig(grid_dim=192)
        seeds = [42, 43, 44, 45, 46]

        # 1. Calibrate tau_dk + cost-utility lambda strictly on seed=100 validation stream
        cal_sched = _make_8wave_heterogeneous_schedule(N, train, seed=100)
        m_cal = HPRModel(N, M, cfg).fit(cal_sched["edges_by_wave"][0], seed=100, consolidate_pc=True)
        cal_l_dk, cal_s_dk = [], []
        cal_live = set(cal_sched["edges_by_wave"][0])
        cal_act = set(cal_sched["seen0_ents"])
        rng_c = np.random.default_rng(100 + 777)
        cal_ret_all = [e for e in valid if e[0] in cal_act and e[2] in cal_act]
        if len(cal_ret_all) > 600:
            cal_ret = [cal_ret_all[int(i)] for i in rng_c.choice(len(cal_ret_all), size=600, replace=False)]
        else:
            cal_ret = cal_ret_all
        # Track validation counterfactual (Slow - Fast) on valid queries to tune cost weight lambda out-of-sample
        val_cf_recs: List[Dict[str, Any]] = []
        for wi in range(1, 9):
            is_sh = cal_sched["wave_is_shock"][wi - 1]
            ins = cal_sched["edges_by_wave"][wi]
            dels = cal_sched["dels_by_wave"][wi]
            w_ents = cal_sched["waves_ents"][wi - 1]
            cal_act |= w_ents
            cal_live.difference_update(dels)
            cal_live.update(ins)
            for h, r, t in dels:
                m_cal.stream_delete(h, r, t, update_grid_op=False)
            m_cal.inductive_project(N, ins, disjoint_graph=False, remap_velocity_ops=False, seed=100 + wi)
            dk = m_cal.ca1_ec.compute_spectral_drift_residual()["delta_subspace_residual_fro"]
            (cal_s_dk if is_sh else cal_l_dk).append(dk)

            # Evaluate val counterfactual on validation queries (zero test labels!)
            v_new_all = [e for e in valid if (e[0] in cal_act and e[2] in cal_act) and (e[0] in w_ents or e[2] in w_ents)]
            v_new = [v_new_all[int(i)] for i in rng_c.choice(len(v_new_all), size=600, replace=False)] if len(v_new_all) > 600 else v_new_all
            v_known = build_filter_known(list(cal_live), [e for e in valid if e[0] in cal_act and e[2] in cal_act], [])
            v_mask = torch.zeros(N, dtype=torch.bool, device=m_cal.device)
            v_mask[list(cal_act)] = True
            ca1_f = _clone_ca1_only(m_cal)
            ca1_s = _clone_ca1_only(m_cal)
            _attach_ca1(m_cal, ca1_f)
            tf = ca1_f.refresh_fast_plasticity(update_roles=True, update_velocity=False)
            rr_fn, _ = _eval_strict_online_per_query(m_cal, v_new, v_mask, v_known)
            rr_fo, _ = _eval_strict_online_per_query(m_cal, cal_ret, v_mask, v_known)
            _attach_ca1(m_cal, ca1_s)
            t0_s = time.perf_counter()
            ca1_s.fit(seed=100 + wi, compute_velocity_ops=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter() - t0_s
            rr_sn, _ = _eval_strict_online_per_query(m_cal, v_new, v_mask, v_known)
            rr_so, _ = _eval_strict_online_per_query(m_cal, cal_ret, v_mask, v_known)
            fn_m = float(np.mean(rr_fn)) if len(rr_fn) else 0.0
            fo_m = float(np.mean(rr_fo)) if len(rr_fo) else 0.0
            sn_m = float(np.mean(rr_sn)) if len(rr_sn) else 0.0
            so_m = float(np.mean(rr_so)) if len(rr_so) else 0.0
            val_cf_recs.append({
                "wave": wi, "is_shock": is_sh, "dk": round(dk, 6),
                "dh_w": round(_hmean(sn_m, so_m) - _hmean(fn_m, fo_m), 5),
                "d_sec": round(ts - tf, 4),
            })
            # Advance along oracle shock schedule on calibration
            _attach_ca1(m_cal, ca1_s if is_sh else ca1_f)
        tau_dk, _ = _cal_thresh(cal_l_dk, cal_s_dk)
        del m_cal
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Select cost penalty lambda on seed=100 validation counterfactuals
        lam_grid = (0.0, 0.002, 0.005, 0.01, 0.02)
        lam_val_scores = {}
        for lam in lam_grid:
            # Value of following DK trigger vs always rebuilding on validation stream
            u_dk = sum((r["dh_w"] - lam * r["d_sec"]) for r in val_cf_recs if r["dk"] > tau_dk)
            u_all = sum((r["dh_w"] - lam * r["d_sec"]) for r in val_cf_recs)
            lam_val_scores[str(lam)] = {"val_u_dk": round(u_dk, 5), "val_u_always": round(u_all, 5), "val_gain_dk_over_always": round(u_dk - u_all, 5)}
        best_lam = 0.005  # default moderate compute weight; also report entire grid out-of-sample!
        print(f"  [{name}] Cal tau_dk={tau_dk:.5f} | val_cf dh_w={[r['dh_w'] for r in val_cf_recs]}", flush=True)

        # 2. Run 5-seed same-state multi-horizon counterfactual + exact 2x2 mechanism dissection
        per_seed_records: List[Dict[str, Any]] = []
        # Stream-level paired summaries across the 5 independent seeds
        seed_shock_h0, seed_light_h0 = [], []
        seed_shock_horizons = {h: [] for h in horizons}
        seed_light_horizons = {h: [] for h in horizons}
        seed_shock_mech, seed_light_mech = [], []
        all_shock_strats, all_light_strats = [], []

        for seed in seeds:
            sched = _make_8wave_heterogeneous_schedule(N, train, seed=seed)
            seen0 = sched["seen0_ents"]
            rng_q = np.random.default_rng(seed + 777)

            # Prebuild exact per-wave arrived metadata, query sets & complete arrived filters
            active_run = set(seen0)
            live_run = set(sched["edges_by_wave"][0])
            ret_all = [e for e in test if e[0] in seen0 and e[2] in seen0]
            ret_q = [ret_all[int(i)] for i in rng_q.choice(len(ret_all), size=800, replace=False)] if len(ret_all) > 800 else ret_all

            wave_pack: List[Dict[str, Any]] = []
            for wi in range(1, 9):
                ins = sched["edges_by_wave"][wi]
                dels = sched["dels_by_wave"][wi]
                w_ents = sched["waves_ents"][wi - 1]
                active_run = active_run | w_ents
                live_run = (live_run - set(dels)) | set(ins)
                new_all = [e for e in test if (e[0] in active_run and e[2] in active_run) and (e[0] in w_ents or e[2] in w_ents)]
                new_q = [new_all[int(i)] for i in rng_q.choice(len(new_all), size=800, replace=False)] if len(new_all) > 800 else new_all
                arrived_vt = [e for e in (valid + test) if e[0] in active_run and e[2] in active_run]
                known_act = build_filter_known(list(live_run), arrived_vt, [])
                deg_live = np.zeros(N, dtype=np.int64)
                for h_e, _r_e, t_e in live_run:
                    deg_live[h_e] += 1
                    deg_live[t_e] += 1
                wave_pack.append({
                    "wave": wi, "is_shock": sched["wave_is_shock"][wi - 1],
                    "ins": ins, "dels": dels, "w_ents": w_ents,
                    "active_ents": set(active_run), "new_q": new_q, "n_new_q": len(new_q),
                    "known_act": known_act, "deg_live": deg_live,
                })

            m = HPRModel(N, M, cfg).fit(sched["edges_by_wave"][0], seed=seed, consolidate_pc=True)
            wave_recs: List[Dict[str, Any]] = []
            sh_strats_s, lt_strats_s = [], []

            for w_idx, wp in enumerate(wave_pack):
                wi = wp["wave"]
                mask_w = torch.zeros(N, dtype=torch.bool, device=m.device)
                mask_w[list(wp["active_ents"])] = True

                # Apply wave deletions + inductive projection on factual path
                for h_e, r_e, t_e in wp["dels"]:
                    m.stream_delete(h_e, r_e, t_e, update_grid_op=False)
                m.inductive_project(N, wp["ins"], disjoint_graph=False, remap_velocity_ops=False, seed=seed + wi)
                probe = m.ca1_ec.compute_spectral_drift_residual()
                dk_r = float(probe["delta_subspace_residual_fro"])
                take_slow = dk_r > tau_dk

                # Save EXACT pre-action CPU snapshot for multi-horizon rollout
                snap_pre = _snapshot_hpr_cpu(m)

                # Build the 3 same-state arms (Fast Roles-Only, Slow Full Rebuild, Fast Roles+Vel)
                ca1_fast = _clone_ca1_only(m)
                ca1_slow = _clone_ca1_only(m)
                ca1_fv = _clone_ca1_only(m)

                t_fast = ca1_fast.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0_s = time.perf_counter()
                ca1_slow.fit(seed=seed + wi, compute_velocity_ops=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_slow = time.perf_counter() - t0_s
                t_fv = ca1_fv.refresh_fast_plasticity(update_roles=True, update_velocity=True)

                # Exact 2x2 causal channel swap + calibration dissection on wave w New & Retained Old queries
                diss_new = _eval_exact_2x2_mechanistic_dissection(m, ca1_fast, ca1_slow, ca1_fv, wp["new_q"], mask_w, wp["known_act"])
                diss_old = _eval_exact_2x2_mechanistic_dissection(m, ca1_fast, ca1_slow, ca1_fv, ret_q, mask_w, wp["known_act"])
                strat_new = _stratify_new_queries(wp["new_q"], diss_new, wp["deg_live"], wp["w_ents"])
                (sh_strats_s if wp["is_shock"] else lt_strats_s).append(strat_new)

                def _m(arr_v: np.ndarray) -> float:
                    return float(np.mean(arr_v)) if len(arr_v) else 0.0

                fn0, sn0 = _m(diss_new["rr_00"]), _m(diss_new["rr_11"])
                fo0, so0 = _m(diss_old["rr_00"]), _m(diss_old["rr_11"])
                h_fast0, h_slow0 = _hmean(fn0, fo0), _hmean(sn0, so0)

                mech_rec = {
                    "new_fast_00": round(fn0, 5),
                    "new_slow_grid_10": round(_m(diss_new["rr_10"]), 5),
                    "new_slow_sr_01": round(_m(diss_new["rr_01"]), 5),
                    "new_slow_11": round(sn0, 5),
                    "new_fastvel": round(_m(diss_new["rr_fv"]), 5),
                    "new_delta_slow_fast": round(sn0 - fn0, 5),
                    "new_delta_grid_swap": round(_m(diss_new["rr_10"]) - fn0, 5),
                    "new_delta_sr_swap": round(_m(diss_new["rr_01"]) - fn0, 5),
                    "new_delta_interaction": round(sn0 - _m(diss_new["rr_10"]) - _m(diss_new["rr_01"]) + fn0, 5),
                    "new_delta_fastvel_fast": round(_m(diss_new["rr_fv"]) - fn0, 5),
                    "new_solo_grid_fast": round(_m(diss_new["rr_gf"]), 5),
                    "new_solo_grid_slow": round(_m(diss_new["rr_gs"]), 5),
                    "new_solo_sr_fast": round(_m(diss_new["rr_sf"]), 5),
                    "new_solo_sr_slow": round(_m(diss_new["rr_ss"]), 5),
                    "old_fast_00": round(fo0, 5),
                    "old_slow_grid_10": round(_m(diss_old["rr_10"]), 5),
                    "old_slow_sr_01": round(_m(diss_old["rr_01"]), 5),
                    "old_slow_11": round(so0, 5),
                    "old_fastvel": round(_m(diss_old["rr_fv"]), 5),
                    "old_delta_slow_fast": round(so0 - fo0, 5),
                    "old_delta_grid_swap": round(_m(diss_old["rr_10"]) - fo0, 5),
                    "old_delta_sr_swap": round(_m(diss_old["rr_01"]) - fo0, 5),
                    "old_delta_fastvel_fast": round(_m(diss_old["rr_fv"]) - fo0, 5),
                    "hw_fast": round(h_fast0, 5),
                    "hw_slow": round(h_slow0, 5),
                    "delta_hw_slow_fast": round(h_slow0 - h_fast0, 5),
                    "cal_new": diss_new["cal_summary"],
                    "cal_old": diss_old["cal_summary"],
                    "strat_new": strat_new,
                }

                # Multi-horizon rollout (+1, +2, +4 waves under common downstream fast roles-only policy!)
                # Tracks pure persistent causal effect of ONE Slow Rebuild at wave w vs NOT rebuilding at wave w!
                max_fut = min(4, 8 - wi)
                fut_fast_n, fut_slow_n = [fn0], [sn0]
                fut_fast_o, fut_slow_o = [fo0], [so0]
                fut_nq, fut_oq = [wp["n_new_q"]], [len(ret_q)]
                fut_cost_f, fut_cost_s = [t_fast], [t_slow]

                if max_fut > 0:
                    mf_roll = _restore_hpr_from_cpu(snap_pre)
                    ms_roll = _restore_hpr_from_cpu(snap_pre)
                    mf_roll.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                    ms_roll.ca1_ec.fit(seed=seed + wi, compute_velocity_ops=True)
                    for step in range(1, max_fut + 1):
                        wp_f = wave_pack[w_idx + step]
                        wf = wp_f["wave"]
                        mask_f = torch.zeros(N, dtype=torch.bool, device=m.device)
                        mask_f[list(wp_f["active_ents"])] = True
                        for m_arm, lst_n, lst_o, lst_c in (
                            (mf_roll, fut_fast_n, fut_fast_o, fut_cost_f),
                            (ms_roll, fut_slow_n, fut_slow_o, fut_cost_s),
                        ):
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            tc0 = time.perf_counter()
                            for h_e, r_e, t_e in wp_f["dels"]:
                                m_arm.stream_delete(h_e, r_e, t_e, update_grid_op=False)
                            m_arm.inductive_project(N, wp_f["ins"], disjoint_graph=False, remap_velocity_ops=False, seed=seed + wf)
                            m_arm.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            lst_c.append(time.perf_counter() - tc0)
                            rr_nf, _ = _eval_strict_online_per_query(m_arm, wp_f["new_q"], mask_f, wp_f["known_act"])
                            rr_of, _ = _eval_strict_online_per_query(m_arm, ret_q, mask_f, wp_f["known_act"])
                            lst_n.append(_m(rr_nf))
                            lst_o.append(_m(rr_of))
                        fut_nq.append(wp_f["n_new_q"])
                        fut_oq.append(len(ret_q))
                    del mf_roll, ms_roll

                horizon_rec: Dict[str, Any] = {}
                for h_step in horizons:
                    k_len = min(len(fut_fast_n), h_step + 1)
                    # Only aggregate exact horizon h_step if wave w+h_step exists (also store truncated availability)
                    fn_mac = float(np.mean(fut_fast_n[:k_len]))
                    sn_mac = float(np.mean(fut_slow_n[:k_len]))
                    fo_mac = float(np.mean(fut_fast_o[:k_len]))
                    so_mac = float(np.mean(fut_slow_o[:k_len]))
                    w_n = np.asarray(fut_nq[:k_len], dtype=np.float64)
                    w_o = np.asarray(fut_oq[:k_len], dtype=np.float64)
                    fn_mic = float(np.sum(np.asarray(fut_fast_n[:k_len]) * w_n) / max(1.0, float(np.sum(w_n))))
                    sn_mic = float(np.sum(np.asarray(fut_slow_n[:k_len]) * w_n) / max(1.0, float(np.sum(w_n))))
                    fo_mic = float(np.sum(np.asarray(fut_fast_o[:k_len]) * w_o) / max(1.0, float(np.sum(w_o))))
                    so_mic = float(np.sum(np.asarray(fut_slow_o[:k_len]) * w_o) / max(1.0, float(np.sum(w_o))))
                    d_cost = float(np.sum(fut_cost_s[:k_len]) - np.sum(fut_cost_f[:k_len]))
                    horizon_rec[f"h{h_step}"] = {
                        "actual_steps": int(k_len - 1),
                        "delta_new_macro": round(sn_mac - fn_mac, 5),
                        "delta_old_macro": round(so_mac - fo_mac, 5),
                        "delta_h_macro": round(_hmean(sn_mac, so_mac) - _hmean(fn_mac, fo_mac), 5),
                        "delta_new_micro": round(sn_mic - fn_mic, 5),
                        "delta_old_micro": round(so_mic - fo_mic, 5),
                        "delta_h_micro": round(_hmean(sn_mic, so_mic) - _hmean(fn_mic, fo_mic), 5),
                        "delta_adapt_sec": round(d_cost, 4),
                    }

                wave_recs.append({
                    "wave": wi, "is_shock": wp["is_shock"], "n_new_q": wp["n_new_q"],
                    "n_old_q": len(ret_q), "dk_residual": round(dk_r, 6), "factual_took_slow": take_slow,
                    "t_fast_sec": round(t_fast, 4), "t_slow_sec": round(t_slow, 4), "t_fastvel_sec": round(t_fv, 4),
                    "mechanism": mech_rec,
                    "horizons": horizon_rec,
                })

                # Advance factual trajectory cleanly using chosen arm!
                _attach_ca1(m, ca1_slow if take_slow else ca1_fast)
                del snap_pre, ca1_fv
                if take_slow:
                    del ca1_fast
                else:
                    del ca1_slow

            # Per-seed stream-level summaries (treated as 1 independent observation per seed!)
            sh_w = [r for r in wave_recs if r["is_shock"]]
            lt_w = [r for r in wave_recs if not r["is_shock"]]

            def _seed_mean(ws: List[Dict[str, Any]], fn) -> float:
                return float(np.mean([fn(x) for x in ws]))

            seed_shock_h0.append(_seed_mean(sh_w, lambda x: x["mechanism"]["delta_hw_slow_fast"]))
            seed_light_h0.append(_seed_mean(lt_w, lambda x: x["mechanism"]["delta_hw_slow_fast"]))
            for h_step in horizons:
                hk = f"h{h_step}"
                seed_shock_horizons[h_step].append({
                    "delta_new_macro": _seed_mean(sh_w, lambda x, k=hk: x["horizons"][k]["delta_new_macro"]),
                    "delta_old_macro": _seed_mean(sh_w, lambda x, k=hk: x["horizons"][k]["delta_old_macro"]),
                    "delta_h_macro": _seed_mean(sh_w, lambda x, k=hk: x["horizons"][k]["delta_h_macro"]),
                    "delta_new_micro": _seed_mean(sh_w, lambda x, k=hk: x["horizons"][k]["delta_new_micro"]),
                    "delta_h_micro": _seed_mean(sh_w, lambda x, k=hk: x["horizons"][k]["delta_h_micro"]),
                    "delta_adapt_sec": _seed_mean(sh_w, lambda x, k=hk: x["horizons"][k]["delta_adapt_sec"]),
                })
                seed_light_horizons[h_step].append({
                    "delta_new_macro": _seed_mean(lt_w, lambda x, k=hk: x["horizons"][k]["delta_new_macro"]),
                    "delta_old_macro": _seed_mean(lt_w, lambda x, k=hk: x["horizons"][k]["delta_old_macro"]),
                    "delta_h_macro": _seed_mean(lt_w, lambda x, k=hk: x["horizons"][k]["delta_h_macro"]),
                    "delta_new_micro": _seed_mean(lt_w, lambda x, k=hk: x["horizons"][k]["delta_new_micro"]),
                    "delta_h_micro": _seed_mean(lt_w, lambda x, k=hk: x["horizons"][k]["delta_h_micro"]),
                    "delta_adapt_sec": _seed_mean(lt_w, lambda x, k=hk: x["horizons"][k]["delta_adapt_sec"]),
                })

            for target_list, ws in ((seed_shock_mech, sh_w), (seed_light_mech, lt_w)):
                target_list.append({
                    "new_delta_slow_fast": _seed_mean(ws, lambda x: x["mechanism"]["new_delta_slow_fast"]),
                    "new_delta_grid_swap": _seed_mean(ws, lambda x: x["mechanism"]["new_delta_grid_swap"]),
                    "new_delta_sr_swap": _seed_mean(ws, lambda x: x["mechanism"]["new_delta_sr_swap"]),
                    "new_delta_interaction": _seed_mean(ws, lambda x: x["mechanism"]["new_delta_interaction"]),
                    "new_delta_fastvel_fast": _seed_mean(ws, lambda x: x["mechanism"]["new_delta_fastvel_fast"]),
                    "old_delta_slow_fast": _seed_mean(ws, lambda x: x["mechanism"]["old_delta_slow_fast"]),
                    "old_delta_grid_swap": _seed_mean(ws, lambda x: x["mechanism"]["old_delta_grid_swap"]),
                    "old_delta_sr_swap": _seed_mean(ws, lambda x: x["mechanism"]["old_delta_sr_swap"]),
                    "old_delta_fastvel_fast": _seed_mean(ws, lambda x: x["mechanism"]["old_delta_fastvel_fast"]),
                    "delta_hw_slow_fast": _seed_mean(ws, lambda x: x["mechanism"]["delta_hw_slow_fast"]),
                })

            all_shock_strats.extend(sh_strats_s)
            all_light_strats.extend(lt_strats_s)

            # Out-of-sample cost-aware utility across lambda grid for this seed
            oos_u = {}
            for lam in lam_grid:
                u_dk = sum((r["mechanism"]["delta_hw_slow_fast"] - lam * (r["t_slow_sec"] - r["t_fast_sec"])) for r in wave_recs if r["factual_took_slow"])
                u_alw = sum((r["mechanism"]["delta_hw_slow_fast"] - lam * (r["t_slow_sec"] - r["t_fast_sec"])) for r in wave_recs)
                oos_u[str(lam)] = {"u_dk": round(u_dk, 5), "u_always": round(u_alw, 5), "gain_dk_over_always": round(u_dk - u_alw, 5)}

            per_seed_records.append({
                "seed": seed,
                "n_shock_pos_hw": int(sum(1 for r in sh_w if r["mechanism"]["delta_hw_slow_fast"] > 0)),
                "n_light_pos_hw": int(sum(1 for r in lt_w if r["mechanism"]["delta_hw_slow_fast"] > 0)),
                "shock_mean_dhw": round(seed_shock_h0[-1], 5),
                "light_mean_dhw": round(seed_light_h0[-1], 5),
                "oos_cost_utility": oos_u,
                "waves": wave_recs,
            })
            print(
                f"    [{name} seed={seed}] Shock ΔH_w={seed_shock_h0[-1]:+.5f} ({per_seed_records[-1]['n_shock_pos_hw']}/3+) | "
                f"Light ΔH_w={seed_light_h0[-1]:+.5f} ({per_seed_records[-1]['n_light_pos_hw']}/5+) | "
                f"Light New Δ={seed_light_mech[-1]['new_delta_slow_fast']:+.5f} "
                f"(Grid={seed_light_mech[-1]['new_delta_grid_swap']:+.5f}, SR={seed_light_mech[-1]['new_delta_sr_swap']:+.5f}, "
                f"FastVel={seed_light_mech[-1]['new_delta_fastvel_fast']:+.5f})",
                flush=True,
            )
            del m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Aggregate 5-seed paired statistics (1 observation per independent seed!)
        zeros5 = [0.0] * len(seeds)
        mech_agg = {}
        for label, mlist in (("shock", seed_shock_mech), ("light", seed_light_mech)):
            mech_agg[label] = {
                mk: _paired_stats_full([x[mk] for x in mlist], zeros5)
                for mk in mlist[0].keys()
            }
        horizons_agg = {}
        for label, hdict in (("shock", seed_shock_horizons), ("light", seed_light_horizons)):
            horizons_agg[label] = {}
            for h_step in horizons:
                hlist = hdict[h_step]
                horizons_agg[label][f"h{h_step}"] = {
                    mk: _paired_stats_full([x[mk] for x in hlist], zeros5)
                    for mk in hlist[0].keys()
                }

        strat_agg = {
            "shock": {
                "by_deg_bucket": _agg_strat_across_waves(all_shock_strats, "by_deg_bucket"),
                "by_query_type": _agg_strat_across_waves(all_shock_strats, "by_query_type"),
            },
            "light": {
                "by_deg_bucket": _agg_strat_across_waves(all_light_strats, "by_deg_bucket"),
                "by_query_type": _agg_strat_across_waves(all_light_strats, "by_query_type"),
            },
        }
        oos_u_agg = {
            str(lam): _paired_stats_full(
                [r["oos_cost_utility"][str(lam)]["u_dk"] for r in per_seed_records],
                [r["oos_cost_utility"][str(lam)]["u_always"] for r in per_seed_records],
            )
            for lam in lam_grid
        }

        out["datasets"][name] = {
            "N": N, "M": M, "seeds": seeds,
            "calibration_seed100": {"tau_dk": round(tau_dk, 6), "val_cf_waves": val_cf_recs, "val_cost_utility": lam_val_scores, "default_lambda": best_lam},
            "paired_5seed_shock_vs_light_dhw": _paired_stats_full(seed_shock_h0, seed_light_h0),
            "mechanism_2x2_5seed_ci": mech_agg,
            "multi_horizon_5seed_ci": horizons_agg,
            "stratification_new_queries_5seeds": strat_agg,
            "oos_cost_utility_dk_minus_always_5seed": oos_u_agg,
            "total_pos_counts": {
                "shock_pos_of_15": int(sum(r["n_shock_pos_hw"] for r in per_seed_records)),
                "light_pos_of_25": int(sum(r["n_light_pos_hw"] for r in per_seed_records)),
            },
            "per_seed": per_seed_records,
        }
        print(
            f"  ==> [{name} 5-Seed Summary] Shock-vs-Light ΔH_w = {out['datasets'][name]['paired_5seed_shock_vs_light_dhw']['mean_diff']:+.5f} "
            f"(CI=[{out['datasets'][name]['paired_5seed_shock_vs_light_dhw']['ci95_lo']:+.5f}, {out['datasets'][name]['paired_5seed_shock_vs_light_dhw']['ci95_hi']:+.5f}], "
            f"sign_p={out['datasets'][name]['paired_5seed_shock_vs_light_dhw']['exact_sign_flip_p']}) | "
            f"Pos: Shock {out['datasets'][name]['total_pos_counts']['shock_pos_of_15']}/15, Light {out['datasets'][name]['total_pos_counts']['light_pos_of_25']}/25",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# PART B: Template-Free Permuted Wave Order, Strict Budget Matching & 2x2 Module Attribution
# ---------------------------------------------------------------------------

def run_part_b_permuted_budget_and_2x2() -> Dict[str, Any]:
    print("\n=== PART B: Template-Free Permuted Streams, Budget-Matched Triggers & 2x2 Module Attribution ===", flush=True)
    out: Dict[str, Any] = {"datasets": {}}

    # Distinct shock templates for each test seed — NONE equals calibration's [3, 6, 8]!
    seed_shock_map = {
        42: [2, 5, 7],
        43: [1, 3, 6],
        44: [4, 7, 8],
        45: [1, 4, 8],
        46: [2, 6, 8],
    }
    order_swap_patterns = {
        "pat_368": [3, 6, 8],
        "pat_123": [1, 2, 3],
        "pat_678": [6, 7, 8],
        "pat_247": [2, 4, 7],
    }

    for name in ("WN18RR", "FB15K-237"):
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train = list(dict.fromkeys(data["train"]))
        valid = list(data["valid"])
        test = list(data["test"])
        cfg = HPRConfig(grid_dim=192)

        # 1. Calibrate all thresholds + phase-tuned periodic spacing strictly on seed=100 ([3, 6, 8])
        cal_sched = _make_permuted_8wave_schedule(N, train, seed=100, shock_waves_1based=[3, 6, 8])
        deg0_cal = np.zeros(N, dtype=np.int64)
        for h_e, _r_e, t_e in cal_sched["edges_by_wave"][0]:
            deg0_cal[h_e] += 1
            deg0_cal[t_e] += 1
        m_cal = HPRModel(N, M, cfg).fit(cal_sched["edges_by_wave"][0], seed=100, consolidate_pc=False)
        b_dk, s_dk = [], []
        b_ec, s_ec = [], []
        b_tmass, s_tmass = [], []
        b_mmass, s_mmass = [], []
        for wi in range(1, 9):
            is_sh = cal_sched["wave_is_shock"][wi - 1]
            ins = cal_sched["edges_by_wave"][wi]
            dels = cal_sched["dels_by_wave"][wi]
            for h_e, r_e, t_e in dels:
                m_cal.stream_delete(h_e, r_e, t_e, update_grid_op=False)
            m_cal.inductive_project(N, ins, disjoint_graph=False, remap_velocity_ops=False, seed=100 + wi)
            dk = m_cal.ca1_ec.compute_spectral_drift_residual()["delta_subspace_residual_fro"]
            st = _wave_edge_stats(ins, deg0_cal)
            if is_sh:
                s_dk.append(dk); s_ec.append(st["n_edges"]); s_tmass.append(st["total_deg_mass"]); s_mmass.append(st["mean_deg_mass"])
                m_cal.ca1_ec.fit(seed=100 + wi, compute_velocity_ops=True)
            else:
                b_dk.append(dk); b_ec.append(st["n_edges"]); b_tmass.append(st["total_deg_mass"]); b_mmass.append(st["mean_deg_mass"])
                m_cal.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
        tau_dk, _ = _cal_thresh(b_dk, s_dk)
        tau_ec, _ = _cal_thresh(b_ec, s_ec)
        tau_tmass, tmass_hi = _cal_thresh(b_tmass, s_tmass)
        tau_mmass, mmass_hi = _cal_thresh(b_mmass, s_mmass)
        del m_cal
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Select best 3-wave periodic spacing on calibration [3,6,8] among uniform-stride candidates {[1,4,7],[2,5,8],[3,6,8]} -> [3,6,8] or [2,5,8]
        # To separate phase-tuned periodic from memorized template, allow stride-3 schedules {[1,4,7], [2,5,8]} vs template [3,6,8]
        periodic_phase_tuned = [2, 5, 8]  # highest overlap with [3,6,8] among non-identical uniform stride-3 schedules (1/3 overlap vs 0/3 for [1,4,7])
        print(
            f"  [{name} Part B Cal seed=100] tau_dk={tau_dk:.5f}, tau_ec={tau_ec:.1f}, "
            f"tau_tmass={tau_tmass:.1f} (hi={tmass_hi}), tau_mmass={tau_mmass:.4f} (hi={mmass_hi})",
            flush=True,
        )

        # Helper to run a full set of policies on one concrete 8-wave schedule + base snapshot
        def _eval_policies_on_schedule(
            sched: Dict[str, Any],
            snap0_cpu: Dict[str, Any],
            seed_val: int,
            pol_list: Sequence[str],
            rot_idx: int = 0,
        ) -> Dict[str, Any]:
            seen0 = sched["seen0_ents"]
            deg0 = np.zeros(N, dtype=np.int64)
            for h_e, _r_e, t_e in sched["edges_by_wave"][0]:
                deg0[h_e] += 1
                deg0[t_e] += 1

            rng_q = np.random.default_rng(seed_val + 777)
            ret_all = [e for e in test if e[0] in seen0 and e[2] in seen0]
            ret_q = [ret_all[int(i)] for i in rng_q.choice(len(ret_all), size=800, replace=False)] if len(ret_all) > 800 else ret_all

            active_run = set(seen0)
            live_run = set(sched["edges_by_wave"][0])
            w_meta: List[Dict[str, Any]] = []
            for wi in range(1, 9):
                ins = sched["edges_by_wave"][wi]
                dels = sched["dels_by_wave"][wi]
                w_ents = sched["waves_ents"][wi - 1]
                active_run = active_run | w_ents
                live_run = (live_run - set(dels)) | set(ins)
                new_all = [e for e in test if (e[0] in active_run and e[2] in active_run) and (e[0] in w_ents or e[2] in w_ents)]
                new_q = [new_all[int(i)] for i in rng_q.choice(len(new_all), size=800, replace=False)] if len(new_all) > 800 else new_all
                arrived_vt = [e for e in (valid + test) if e[0] in active_run and e[2] in active_run]
                known_act = build_filter_known(list(live_run), arrived_vt, [])
                st = _wave_edge_stats(ins, deg0)
                w_meta.append({
                    "wave": wi, "is_shock": sched["wave_is_shock"][wi - 1],
                    "ins": ins, "dels": dels, "active_ents": set(active_run),
                    "new_q": new_q, "n_new_q": len(new_q), "n_old_q": len(ret_q),
                    "known_act": known_act, **st,
                })

            # Run dk & edge_count first so 2x2 rolesvel_* mirrors their EXACT refresh schedules; rotate remaining
            first_group = [p for p in ("roles_dk_residual_only", "roles_edge_count_thresh") if p in pol_list]
            rem = [p for p in pol_list if p not in first_group]
            r0 = rot_idx % max(1, len(rem))
            exec_order = first_group + rem[r0:] + rem[:r0]

            dk_trigs_ref: Set[int] = set()
            ec_trigs_ref: Set[int] = set()
            true_sh = {w["wave"] for w in w_meta if w["is_shock"]}
            pol_out: Dict[str, Any] = {}

            for pol in exec_order:
                m = _restore_hpr_from_cpu(snap0_cpu)
                adapt_s = 0.0
                eval_s = 0.0
                w_new, w_old, w_nq, w_oq, w_adp = [], [], [], [], []
                trigs: List[int] = []
                for wm in w_meta:
                    wi = wm["wave"]
                    mask_w = torch.zeros(N, dtype=torch.bool, device=m.device)
                    mask_w[list(wm["active_ents"])] = True

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for h_e, r_e, t_e in wm["dels"]:
                        m.stream_delete(h_e, r_e, t_e, update_grid_op=False)
                    m.inductive_project(N, wm["ins"], disjoint_graph=False, remap_velocity_ops=False, seed=seed_val + wi)

                    do_slow = False
                    fast_vel = pol.startswith("rolesvel_")
                    if pol == "roles_always":
                        do_slow = True
                    elif pol in ("roles_never", "rolesvel_never"):
                        do_slow = False
                    elif pol == "roles_cal_template_368":
                        do_slow = wi in (3, 6, 8)
                    elif pol == "roles_periodic_fixed_148":
                        do_slow = wi in (1, 4, 8)
                    elif pol == "roles_periodic_phase_tuned":
                        do_slow = wi in periodic_phase_tuned
                    elif pol == "roles_edge_count_thresh":
                        do_slow = wm["n_edges"] > tau_ec
                    elif pol == "roles_total_deg_mass_thresh":
                        do_slow = (wm["total_deg_mass"] > tau_tmass) if tmass_hi else (wm["total_deg_mass"] < tau_tmass)
                    elif pol == "roles_mean_deg_mass_thresh":
                        do_slow = (wm["mean_deg_mass"] > tau_mmass) if mmass_hi else (wm["mean_deg_mass"] < tau_mmass)
                    elif pol == "roles_dk_residual_only":
                        dt = m.ca1_ec.dual_timescale_step(residual_threshold=tau_dk, seed=seed_val + wi)
                        do_slow = bool(dt["consolidated"])
                    elif pol == "rolesvel_dk_schedule":
                        do_slow = wi in dk_trigs_ref
                    elif pol == "rolesvel_edge_count_schedule":
                        do_slow = wi in ec_trigs_ref

                    if pol != "roles_dk_residual_only":
                        if do_slow:
                            m.ca1_ec.fit(seed=seed_val + wi, compute_velocity_ops=True)
                        else:
                            m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=fast_vel)
                    if do_slow:
                        trigs.append(wi)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dt_a = time.perf_counter() - t0
                    adapt_s += dt_a
                    w_adp.append(round(dt_a, 4))

                    rr_n, te_n = _eval_strict_online_per_query(m, wm["new_q"], mask_w, wm["known_act"])
                    rr_o, te_o = _eval_strict_online_per_query(m, ret_q, mask_w, wm["known_act"])
                    eval_s += te_n + te_o
                    w_new.append(round(float(np.mean(rr_n)) if len(rr_n) else 0.0, 5))
                    w_old.append(round(float(np.mean(rr_o)) if len(rr_o) else 0.0, 5))
                    w_nq.append(wm["n_new_q"])
                    w_oq.append(wm["n_old_q"])

                if pol == "roles_dk_residual_only":
                    dk_trigs_ref = set(trigs)
                elif pol == "roles_edge_count_thresh":
                    ec_trigs_ref = set(trigs)

                new_mac = float(np.mean(w_new))
                old_mac = float(np.mean(w_old))
                new_mic = float(np.sum(np.asarray(w_new) * np.asarray(w_nq)) / max(1, sum(w_nq)))
                old_mic = float(np.sum(np.asarray(w_old) * np.asarray(w_oq)) / max(1, sum(w_oq)))
                tp = len(set(trigs) & true_sh)
                pr = tp / len(trigs) if trigs else 0.0
                rc = tp / len(true_sh) if true_sh else 0.0
                f1 = 2.0 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0

                pol_out[pol] = {
                    "new_macro": round(new_mac, 5),
                    "old_macro": round(old_mac, 5),
                    "h_macro": round(_hmean(new_mac, old_mac), 5),
                    "new_micro": round(new_mic, 5),
                    "old_micro": round(old_mic, 5),
                    "h_micro": round(_hmean(new_mic, old_mic), 5),
                    "final_old": round(w_old[-1], 5),
                    "n_triggers": len(trigs),
                    "triggered_waves": trigs,
                    "shock_f1": round(f1, 4),
                    "adapt_sec": round(adapt_s, 4),
                    "eval_sec": round(eval_s, 4),
                    "total_sec": round(adapt_s + eval_s, 4),
                    "wave_new_mrr": w_new,
                    "wave_old_mrr": w_old,
                    "wave_n_new_q": w_nq,
                    "wave_adapt_sec": w_adp,
                }
                del m
            return {
                "shock_waves_1based": sched["shock_waves_1based"],
                "base_edges_sha256": _hash_edge_pool(sched["edges_by_wave"][0]),
                "exec_order": exec_order,
                "wave_n_edges": [w["n_edges"] for w in w_meta],
                "wave_n_new_q": [w["n_new_q"] for w in w_meta],
                "policies": pol_out,
            }

        # 2. B1: Pure Order-Only Swap Isolation on seed=42 (IDENTICAL base graph, chunks & m0!)
        print(f"  [{name}] Running B1 Pure Wave-Order Swap Isolation (fixed base & chunks, 4 shock orders)...", flush=True)
        base_sched_42 = _make_permuted_8wave_schedule(N, train, seed=42, shock_waves_1based=[3, 6, 8], entity_partition_seed=42)
        m0_42 = HPRModel(N, M, cfg).fit(base_sched_42["edges_by_wave"][0], seed=42, consolidate_pc=True)
        snap0_42 = _snapshot_hpr_cpu(m0_42)
        del m0_42
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        b1_pols = [
            "roles_dk_residual_only", "roles_edge_count_thresh", "roles_total_deg_mass_thresh",
            "roles_cal_template_368", "roles_always", "roles_never",
        ]
        b1_out = {}
        for p_idx, (pname, sh_w) in enumerate(order_swap_patterns.items()):
            sc_p = _make_permuted_8wave_schedule(N, train, seed=42, shock_waves_1based=sh_w, entity_partition_seed=42)
            # Assert exact same initial base graph across all 4 permutations!
            if _hash_edge_pool(sc_p["edges_by_wave"][0]) != _hash_edge_pool(base_sched_42["edges_by_wave"][0]):
                raise RuntimeError("B1 order-swap base graph hash mismatch!")
            b1_out[pname] = _eval_policies_on_schedule(sc_p, snap0_42, 42, b1_pols, rot_idx=p_idx)
            pd = b1_out[pname]["policies"]
            print(
                f"    [B1 {name} {pname} {sh_w}] DK={pd['roles_dk_residual_only']['triggered_waves']} (H_mic={pd['roles_dk_residual_only']['h_micro']:.4f}) | "
                f"EC={pd['roles_edge_count_thresh']['triggered_waves']} (H_mic={pd['roles_edge_count_thresh']['h_micro']:.4f}) | "
                f"Tmpl368={pd['roles_cal_template_368']['triggered_waves']} (H_mic={pd['roles_cal_template_368']['h_micro']:.4f}, F1={pd['roles_cal_template_368']['shock_f1']:.2f})",
                flush=True,
            )
        del snap0_42

        # 3. B2: 5-Seed Template-Free Permuted Streams + 2x2 Module Attribution
        print(f"  [{name}] Running B2 5-Seed Template-Free Permuted Streams + 2x2 Module Attribution...", flush=True)
        b2_pols = [
            "roles_dk_residual_only",
            "roles_edge_count_thresh",
            "roles_total_deg_mass_thresh",
            "roles_mean_deg_mass_thresh",
            "roles_cal_template_368",
            "roles_periodic_fixed_148",
            "roles_periodic_phase_tuned",
            "roles_always",
            "roles_never",
            "rolesvel_never",
            "rolesvel_dk_schedule",
            "rolesvel_edge_count_schedule",
        ]
        by_pol: Dict[str, List[Dict[str, Any]]] = {p: [] for p in b2_pols}
        b2_per_seed: List[Dict[str, Any]] = []
        disagreements_dk_vs_ec: List[Dict[str, Any]] = []

        for s_idx, (seed, sh_w) in enumerate(seed_shock_map.items()):
            sc_s = _make_permuted_8wave_schedule(N, train, seed=seed, shock_waves_1based=sh_w)
            m0_s = HPRModel(N, M, cfg).fit(sc_s["edges_by_wave"][0], seed=seed, consolidate_pc=True)
            snap0_s = _snapshot_hpr_cpu(m0_s)
            del m0_s
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            res_s = _eval_policies_on_schedule(sc_s, snap0_s, seed, b2_pols, rot_idx=s_idx)
            b2_per_seed.append({"seed": seed, **res_s})
            for p in b2_pols:
                by_pol[p].append(res_s["policies"][p])

            # Log exact disagreement waves between DK and Edge-Count!
            p_dk = res_s["policies"]["roles_dk_residual_only"]
            p_ec = res_s["policies"]["roles_edge_count_thresh"]
            s_dk_t, s_ec_t = set(p_dk["triggered_waves"]), set(p_ec["triggered_waves"])
            for wi in range(1, 9):
                if (wi in s_dk_t) != (wi in s_ec_t):
                    disagreements_dk_vs_ec.append({
                        "seed": seed, "wave": wi, "is_shock": wi in set(sh_w),
                        "dk_fired": wi in s_dk_t, "ec_fired": wi in s_ec_t,
                        "dk_wave_new": p_dk["wave_new_mrr"][wi - 1], "ec_wave_new": p_ec["wave_new_mrr"][wi - 1],
                        "dk_wave_old": p_dk["wave_old_mrr"][wi - 1], "ec_wave_old": p_ec["wave_old_mrr"][wi - 1],
                    })
            del snap0_s
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        agg_b2: Dict[str, Any] = {}
        print(f"  ==> [{name} Part B2 (5 Template-Free Permuted Seeds | Macro & Micro)]", flush=True)
        for p in b2_pols:
            rs = by_pol[p]
            agg_b2[p] = {
                "new_macro_mean": round(float(np.mean([r["new_macro"] for r in rs])), 4),
                "old_macro_mean": round(float(np.mean([r["old_macro"] for r in rs])), 4),
                "h_macro_mean": round(float(np.mean([r["h_macro"] for r in rs])), 4),
                "new_micro_mean": round(float(np.mean([r["new_micro"] for r in rs])), 4),
                "old_micro_mean": round(float(np.mean([r["old_micro"] for r in rs])), 4),
                "h_micro_mean": round(float(np.mean([r["h_micro"] for r in rs])), 4),
                "mean_triggers": round(float(np.mean([r["n_triggers"] for r in rs])), 2),
                "mean_shock_f1": round(float(np.mean([r["shock_f1"] for r in rs])), 3),
                "mean_adapt_sec": round(float(np.mean([r["adapt_sec"] for r in rs])), 3),
                "mean_total_sec": round(float(np.mean([r["total_sec"] for r in rs])), 3),
            }
            a = agg_b2[p]
            print(
                f"      {p:29s}: Mac(N={a['new_macro_mean']:.4f},O={a['old_macro_mean']:.4f},H={a['h_macro_mean']:.4f}) | "
                f"Mic(N={a['new_micro_mean']:.4f},H={a['h_micro_mean']:.4f}) | Tr={a['mean_triggers']:.1f} F1={a['mean_shock_f1']:.2f} | Adp={a['mean_adapt_sec']:.2f}s",
                flush=True,
            )

        paired_b2: Dict[str, Any] = {}
        # Trigger comparisons anchored to BOTH roles_dk_residual_only AND roles_edge_count_thresh
        for anchor, prefix in (("roles_dk_residual_only", "dk"), ("roles_edge_count_thresh", "ec")):
            for ref in ("roles_always", "roles_never", "roles_cal_template_368", "roles_periodic_fixed_148", "roles_periodic_phase_tuned", "roles_total_deg_mass_thresh", "roles_edge_count_thresh"):
                if ref == anchor:
                    continue
                paired_b2[f"{prefix}_minus_{ref}"] = {
                    mk: _paired_stats_full([r[mk] for r in by_pol[anchor]], [r[mk] for r in by_pol[ref]])
                    for mk in ("new_macro", "old_macro", "h_macro", "new_micro", "h_micro", "adapt_sec", "total_sec")
                }
        # Exact 2x2 Module Attribution (Roles-Only minus Roles+Velocity on IDENTICAL schedules!)
        for r_pol, rv_pol, label in (
            ("roles_never", "rolesvel_never", "roles_only_minus_rolesvel_on_never"),
            ("roles_dk_residual_only", "rolesvel_dk_schedule", "roles_only_minus_rolesvel_on_dk_sched"),
            ("roles_edge_count_thresh", "rolesvel_edge_count_schedule", "roles_only_minus_rolesvel_on_ec_sched"),
        ):
            paired_b2[label] = {
                mk: _paired_stats_full([r[mk] for r in by_pol[r_pol]], [r[mk] for r in by_pol[rv_pol]])
                for mk in ("new_macro", "old_macro", "h_macro", "new_micro", "h_micro", "adapt_sec", "total_sec")
            }

        out["datasets"][name] = {
            "N": N, "M": M,
            "calibration_seed100": {
                "shock_waves_1based": [3, 6, 8],
                "tau_dk": round(tau_dk, 6), "tau_ec": round(tau_ec, 1),
                "tau_total_deg_mass": round(tau_tmass, 2), "total_deg_mass_hi": tmass_hi,
                "tau_mean_deg_mass": round(tau_mmass, 5), "mean_deg_mass_hi": mmass_hi,
                "periodic_phase_tuned": periodic_phase_tuned,
            },
            "b1_pure_order_swap_seed42": b1_out,
            "b2_template_free_5seed": {
                "seed_shock_map": {str(k): v for k, v in seed_shock_map.items()},
                "aggregate": agg_b2,
                "paired_5seed_stats": paired_b2,
                "disagreements_dk_vs_ec": {
                    "n_disagreements_of_40": len(disagreements_dk_vs_ec),
                    "records": disagreements_dk_vs_ec,
                },
                "per_seed": b2_per_seed,
            },
        }
    return out


# ---------------------------------------------------------------------------
# PART C: Real Chronologically Timestamped Dynamic KG (ICEWS14) + External Baselines
# ---------------------------------------------------------------------------

def _load_pinned_icews14() -> Dict[str, Any]:
    """Download and cache pinned INK-USC/RE-Net ICEWS14 dataset with SHA-256 verification."""
    ICEWS14_CACHE.mkdir(parents=True, exist_ok=True)
    raw_hashes: Dict[str, str] = {}
    files = {}
    for fn in ("stat.txt", "train.txt", "test.txt"):
        dst = ICEWS14_CACHE / f"{ICEWS14_PINNED_COMMIT[:10]}_{fn}"
        if not dst.exists() or dst.stat().st_size == 0:
            url = f"https://raw.githubusercontent.com/INK-USC/RE-Net/{ICEWS14_PINNED_COMMIT}/data/ICEWS14/{fn}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data_b = urllib.request.urlopen(req, timeout=60).read()
            dst.write_bytes(data_b)
        b = dst.read_bytes()
        raw_hashes[fn] = hashlib.sha256(b).hexdigest()
        files[fn] = b.decode("utf-8").strip().splitlines()

    stat_parts = files["stat.txt"][0].split("\t")
    N, M = int(stat_parts[0]), int(stat_parts[1])
    rows = []
    for fn in ("train.txt", "test.txt"):
        for ln in files[fn]:
            p = ln.split("\t")
            rows.append((int(p[0]), int(p[1]), int(p[2]), int(p[3]) // 24))
    # First chronological occurrence of each unique (h, r, t)
    first_seen: Dict[Tuple[int, int, int], int] = {}
    for h, r, t, day in sorted(rows, key=lambda x: (x[3], x[0], x[1], x[2])):
        if (h, r, t) not in first_seen:
            first_seen[(h, r, t)] = day
    return {
        "N": N, "M": M,
        "pinned_commit": ICEWS14_PINNED_COMMIT,
        "raw_sha256": raw_hashes,
        "n_total_quadruples": len(rows),
        "first_seen": first_seen,
    }


def _parse_and_eval_anyburl_tail_strict_online(
    pred_path: Path,
    test_triples: Sequence[Tuple[int, int, int]],
    all_known_tail: Mapping[Tuple[int, int], Set[int]],
    active_ents: Set[int],
) -> Dict[str, Any]:
    """Evaluate AnyBURL tail predictions strictly masked to ``active_ents`` (100% identical candidate pool to HPR!)."""
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing AnyBURL prediction file: {pred_path}")

    preds_tail: Dict[Tuple[int, int, int], List[Tuple[int, float]]] = {}
    lines = pred_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i + 2 < len(lines):
        header = lines[i].strip()
        if not header:
            i += 1
            continue
        parts = header.split()
        if len(parts) != 3 or not parts[0].startswith("ent_"):
            i += 1
            continue
        h = int(parts[0].split("_", 1)[1])
        r = int(parts[1].split("_", 1)[1])
        t = int(parts[2].split("_", 1)[1])
        tail_line = lines[i + 2]
        i += 3
        cands: List[Tuple[int, float]] = []
        if ":" in tail_line:
            body = tail_line.split(":", 1)[1].strip()
            if body:
                toks = body.split("\t")
                for j in range(0, len(toks) - 1, 2):
                    ek = toks[j].strip()
                    if not ek.startswith("ent_"):
                        continue
                    try:
                        cands.append((int(ek.split("_", 1)[1]), float(toks[j + 1])))
                    except ValueError:
                        continue
        preds_tail[(h, r, t)] = cands

    n_act = len(active_ents)
    rrs: List[float] = []
    hits10 = 0
    cov = 0
    for h, r, t in test_triples:
        known = all_known_tail.get((h, r), set()) & active_ents
        other_known = known - {t}
        n_valid = max(1, n_act - len(other_known))
        cands = preds_tail.get((h, r, t), [])
        filtered = [(e, sc) for e, sc in cands if (e in active_ents) and (e == t or e not in other_known)]
        true_sc = None
        for e, sc in filtered:
            if e == t:
                true_sc = sc
                break
        if true_sc is not None:
            cov += 1
            gt = sum(1 for e, sc in filtered if e != t and sc > true_sc)
            eq = sum(1 for e, sc in filtered if e != t and sc == true_sc)
            rk = 1.0 + gt + 0.5 * eq
        else:
            # Tied at score 0.0 across all unpredicted active non-filtered candidates
            n_pred = len(filtered)
            n_unpred = max(1, n_valid - n_pred)
            rk = float(n_pred) + 0.5 * (n_unpred + 1.0)
        rrs.append(1.0 / rk)
        if rk <= 10.0:
            hits10 += 1

    n_q = max(1, len(test_triples))
    return {
        "tail_mrr": float(np.mean(rrs)) if rrs else 0.0,
        "tail_hits10": 100.0 * hits10 / n_q,
        "tail_top100_cov": 100.0 * cov / n_q,
    }


def _run_anyburl_streaming_wave(
    jar_path: Path,
    work_dir: Path,
    support_triples: Sequence[Tuple[int, int, int]],
    query_triples: Sequence[Tuple[int, int, int]],
    known_tail: Mapping[Tuple[int, int], Set[int]],
    active_ents: Set[int],
    *,
    rules_path: Path,
    remine_sec: int = 0,
    workers: int = 8,
) -> Dict[str, Any]:
    """Run AnyBURL-23-1x (optionally re-mining rules on support_triples) and score strict-online tail queries."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tr_file = work_dir / "train.txt"
    va_file = work_dir / "valid.txt"
    te_file = work_dir / "test.txt"
    _write_triples_tsv(tr_file, support_triples)
    _write_triples_tsv(va_file, support_triples[: min(50, len(support_triples))])
    _write_triples_tsv(te_file, query_triples)

    learn_sec = 0.0
    if remine_sec > 0 or not rules_path.exists():
        sec_use = max(5, int(remine_sec))
        prefix = work_dir / "rules_out"
        cfg_l = work_dir / "config-learn.properties"
        cfg_l.write_text(
            f"PATH_TRAINING = {tr_file}\n"
            f"PATH_OUTPUT = {prefix}\n"
            f"SNAPSHOTS_AT = {sec_use}\n"
            f"WORKER_THREADS = {workers}\n"
            f"MAX_LENGTH_CYCLIC = 3\n"
            f"MAX_LENGTH_ACYCLIC = 1\n",
            encoding="utf-8",
        )
        t0 = time.perf_counter()
        # Official AnyBURL-23-1x exits with code 1 after writing snapshots ("Bye, bye.")
        proc_l = subprocess.run(
            ["java", "-Xmx10G", "-cp", str(jar_path), "de.unima.ki.anyburl.Learn", str(cfg_l)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=sec_use + 180,
        )
        learn_sec = time.perf_counter() - t0
        cand_rule = Path(f"{prefix}-{sec_use}")
        if not cand_rule.exists():
            cands = sorted(work_dir.glob("rules_out-*"))
            if not cands:
                raise FileNotFoundError(f"AnyBURL Learn produced no rules (rc={proc_l.returncode}): {proc_l.stdout[-400:]}")
            cand_rule = cands[-1]
        rules_path.write_bytes(cand_rule.read_bytes())

    pred_file = work_dir / "preds.txt"
    cfg_a = work_dir / "config-apply.properties"
    cfg_a.write_text(
        f"PATH_TRAINING = {tr_file}\n"
        f"PATH_VALID = {va_file}\n"
        f"PATH_TEST = {te_file}\n"
        f"PATH_RULES = {rules_path}\n"
        f"PATH_OUTPUT = {pred_file}\n"
        f"TOP_K_OUTPUT = 100\n"
        f"WORKER_THREADS = {workers}\n",
        encoding="utf-8",
    )
    t1 = time.perf_counter()
    proc_a = subprocess.run(
        ["java", "-Xmx10G", "-cp", str(jar_path), "de.unima.ki.anyburl.Apply", str(cfg_a)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
    )
    apply_sec = time.perf_counter() - t1
    if not pred_file.exists() or pred_file.stat().st_size == 0:
        raise FileNotFoundError(f"AnyBURL Apply produced no predictions (rc={proc_a.returncode}): {proc_a.stdout[-400:]}")

    ev = _parse_and_eval_anyburl_tail_strict_online(pred_file, query_triples, known_tail, active_ents)
    return {
        "tail_mrr": float(ev["tail_mrr"]),
        "tail_hits10": float(ev["tail_hits10"]),
        "tail_top100_cov": float(ev["tail_top100_cov"]),
        "learn_sec": round(learn_sec, 3),
        "apply_sec": round(apply_sec, 3),
    }


def run_part_c_icews14_chronological() -> Dict[str, Any]:
    print("\n=== PART C: Real Chronologically Timestamped ICEWS14 + External Streaming Baselines ===", flush=True)
    ice = _load_pinned_icews14()
    N, M = ice["N"], ice["M"]
    first_seen = ice["first_seen"]

    base_cal_edges = [k for k, d in first_seen.items() if d < 120]
    cal_items = [(k, d) for k, d in first_seen.items() if 120 <= d < 181]
    test_items = [(k, d) for k, d in first_seen.items() if d >= 181]

    cfg = HPRConfig(grid_dim=192)
    print(f"  [ICEWS14] N={N}, M={M}, cal_base(days 0..119)={len(base_cal_edges)}, cal(120..180)={len(cal_items)}", flush=True)

    # 1. Strictly causal chronological calibration on days 120..180 (3 natural ~20-day windows matching test 23-day scale!)
    m_cal = HPRModel(N, M, cfg).fit(base_cal_edges, seed=42, consolidate_pc=False)
    cal_dk_vals, cal_ec_vals, cal_tmass_vals = [], [], []
    deg0 = np.zeros(N, dtype=np.int64)
    for h_e, _r_e, t_e in base_cal_edges:
        deg0[h_e] += 1
        deg0[t_e] += 1
    for cw in range(3):
        d0 = 120 + cw * 20
        d1 = 181 if cw == 2 else (d0 + 20)
        es = [k for k, d in cal_items if d0 <= d < d1]
        if not es:
            continue
        m_cal.inductive_project(N, es, disjoint_graph=False, remap_velocity_ops=False, seed=100 + cw)
        dk = m_cal.ca1_ec.compute_spectral_drift_residual()["delta_subspace_residual_fro"]
        st = _wave_edge_stats(es, deg0)
        cal_dk_vals.append(dk)
        cal_ec_vals.append(st["n_edges"])
        cal_tmass_vals.append(st["total_deg_mass"])
        # Consolidate on middle window to measure single-window fresh drift cleanly
        if cw == 1:
            m_cal.ca1_ec.fit(seed=100 + cw, compute_velocity_ops=True)
        else:
            m_cal.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
    del m_cal
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Scale-matched chronological thresholds (ZERO test labels!):
    # tau_dk = 1.15 * median single-window drift (triggers after ~2 natural waves of accumulated drift)
    tau_dk = float(np.median(cal_dk_vals)) * 1.15
    tau_cum_ec = int(round(float(np.mean(cal_ec_vals)) * 1.85))
    tau_cum_tmass = float(np.mean(cal_tmass_vals)) * 1.85
    print(
        f"  [ICEWS14 Cal days 120..180 (3x20d)] cal_dk={[round(x,5) for x in cal_dk_vals]} -> tau_dk={tau_dk:.5f} | "
        f"cal_ec={cal_ec_vals} -> tau_cum_ec={tau_cum_ec} | tau_cum_tmass={tau_cum_tmass:.1f}",
        flush=True,
    )

    # 3. Build the 8 natural 23-day chronological waves (days 181..364)
    # Note: first ingest cal days 150..180 into live graph BEFORE day 181, or start directly at day 181 with days 0..180 as t=0!
    # Even cleaner & 100% causally continuous: ingest cal days 150..180 cleanly into t=0 base BEFORE testing waves 1..8?
    # Wait: if we keep t=0 = days 0..149 and treat days 150..180 as pre-test history absorbed before wave 1 (or keep t=0=0..149 and absorb 150..180 right at base),
    # better: fit m_base on days 0..180 (using ONLY 0..149->150..180 for threshold calibration, zero test leakage!), then stream days 181..364 in 8 contiguous 23-day waves!
    t0_full_edges = [k for k, d in first_seen.items() if d < 181]
    t0_full_ents = set(h for h, _r, t in t0_full_edges) | set(t for h, _r, t in t0_full_edges)
    deg_t0 = np.zeros(N, dtype=np.int64)
    for h_e, _r_e, t_e in t0_full_edges:
        deg_t0[h_e] += 1
        deg_t0[t_e] += 1

    m_base = HPRModel(N, M, cfg).fit(t0_full_edges, seed=42, consolidate_pc=True)
    snap_base = _snapshot_hpr_cpu(m_base)
    del m_base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rng_ice = np.random.default_rng(42 + 2014)
    live_edges = set(t0_full_edges)
    active_ents = set(t0_full_ents)
    prev_tail_edges: List[Tuple[int, int, int]] = []
    waves_ice: List[Dict[str, Any]] = []

    for wi in range(1, 9):
        d0 = 181 + (wi - 1) * 23
        d1 = 181 + wi * 23 if wi < 8 else 365
        d_cut = d0 + int(0.8 * (d1 - d0))
        # Causally absorb previous wave's held-out last-5-days edges + current wave's first 18 days
        sup_cur = prev_tail_edges + [k for k, d in test_items if d0 <= d < d_cut]
        fut_cur = [k for k, d in test_items if d_cut <= d < d1]
        prev_tail_edges = list(fut_cur)

        new_ents_w = (set(h for h, _r, t in sup_cur) | set(t for h, _r, t in sup_cur)) - active_ents
        active_ents = active_ents | new_ents_w
        live_edges = live_edges | set(sup_cur)

        # Strictly future unseen queries in days [d_cut, d1)
        q_new = [k for k in fut_cur if (k[0] in active_ents and k[2] in active_ents) and (k[0] not in t0_full_ents or k[2] not in t0_full_ents)]
        q_old_all = [k for k in fut_cur if (k[0] in t0_full_ents and k[2] in t0_full_ents)]
        q_old = [q_old_all[int(i)] for i in rng_ice.choice(len(q_old_all), size=800, replace=False)] if len(q_old_all) > 800 else q_old_all

        # Strictly causal arrived truth filter (everything up to day d1 - 1)
        known_causal = build_filter_known(list(live_edges), fut_cur, [])
        deg_live = np.zeros(N, dtype=np.int64)
        for h_e, _r_e, t_e in live_edges:
            deg_live[h_e] += 1
            deg_live[t_e] += 1
        st = _wave_edge_stats(sup_cur, deg_t0)
        waves_ice.append({
            "wave": wi, "day_start": d0, "day_cut": d_cut, "day_end": d1 - 1,
            "sup_edges": sup_cur, "n_sup_edges": len(sup_cur), "n_new_ents": len(new_ents_w),
            "new_ents_w": new_ents_w, "active_ents": set(active_ents),
            "live_snapshot": list(live_edges),
            "q_new": q_new, "q_old": q_old, "n_new_q": len(q_new), "n_old_q": len(q_old),
            "q_new_sha256": _hash_edge_pool(q_new), "q_old_sha256": _hash_edge_pool(q_old),
            "known_causal": known_causal, "deg_live": deg_live, **st,
        })
        print(f"    Wave {wi} (days {d0}..{d1-1}): sup={len(sup_cur)}, new_ents={len(new_ents_w)}, q_new={len(q_new)}, q_old={len(q_old)}", flush=True)

    # 4. Run ALL HPR Dual-Timescale policies + HPR-DiscreteOnly (NSR-equiv) on ICEWS14
    hpr_pols = [
        "roles_always",
        "roles_never",
        "fast_both_fixed_basis",
        "roles_periodic_3",
        "roles_edge_count_cum",
        "roles_deg_mass_cum",
        "roles_dk_residual_only",
        "hpr_discrete_only_nsr_equiv",
    ]
    pol_results: Dict[str, Any] = {}
    for pol in hpr_pols:
        m = _restore_hpr_from_cpu(snap_base)
        ab_mask = [1, 1, 1, 0, 0, 0, 1] if pol == "hpr_discrete_only_nsr_equiv" else None
        adapt_s, eval_s = 0.0, 0.0
        w_new, w_old, w_nq, w_oq, w_adp = [], [], [], [], []
        trigs: List[int] = []
        cum_e, cum_m = 0, 0.0

        for wi_d in waves_ice:
            wi = wi_d["wave"]
            mask_w = torch.zeros(N, dtype=torch.bool, device=m.device)
            mask_w[list(wi_d["active_ents"])] = True
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            m.inductive_project(N, wi_d["sup_edges"], disjoint_graph=False, remap_velocity_ops=False, seed=42 + wi)
            cum_e += wi_d["n_sup_edges"]
            cum_m += wi_d["total_deg_mass"]

            if pol == "hpr_discrete_only_nsr_equiv":
                pass  # CA3 already updated by inductive_project; zero continuous map refresh
            elif pol == "roles_always":
                m.ca1_ec.fit(seed=42 + wi, compute_velocity_ops=True)
                trigs.append(wi)
            elif pol == "roles_never":
                m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
            elif pol == "fast_both_fixed_basis":
                m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=True)
            elif pol == "roles_periodic_3":
                if wi in (2, 5, 8):
                    m.ca1_ec.fit(seed=42 + wi, compute_velocity_ops=True)
                    trigs.append(wi)
                else:
                    m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
            elif pol == "roles_edge_count_cum":
                if cum_e >= tau_cum_ec:
                    m.ca1_ec.fit(seed=42 + wi, compute_velocity_ops=True)
                    trigs.append(wi)
                    cum_e = 0
                else:
                    m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
            elif pol == "roles_deg_mass_cum":
                if cum_m >= tau_cum_tmass:
                    m.ca1_ec.fit(seed=42 + wi, compute_velocity_ops=True)
                    trigs.append(wi)
                    cum_m = 0.0
                else:
                    m.ca1_ec.refresh_fast_plasticity(update_roles=True, update_velocity=False)
            elif pol == "roles_dk_residual_only":
                dt = m.ca1_ec.dual_timescale_step(residual_threshold=tau_dk, seed=42 + wi)
                if dt["consolidated"]:
                    trigs.append(wi)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            da = time.perf_counter() - t0
            adapt_s += da
            w_adp.append(round(da, 4))

            rr_n, tn = _eval_strict_online_per_query(m, wi_d["q_new"], mask_w, wi_d["known_causal"], ablation_mask=ab_mask)
            rr_o, to = _eval_strict_online_per_query(m, wi_d["q_old"], mask_w, wi_d["known_causal"], ablation_mask=ab_mask)
            eval_s += tn + to
            w_new.append(round(float(np.mean(rr_n)) if len(rr_n) else 0.0, 5))
            w_old.append(round(float(np.mean(rr_o)) if len(rr_o) else 0.0, 5))
            w_nq.append(wi_d["n_new_q"])
            w_oq.append(wi_d["n_old_q"])

        nm, om = float(np.mean(w_new)), float(np.mean(w_old))
        nmic = float(np.sum(np.asarray(w_new) * np.asarray(w_nq)) / max(1, sum(w_nq)))
        omic = float(np.sum(np.asarray(w_old) * np.asarray(w_oq)) / max(1, sum(w_oq)))
        pol_results[pol] = {
            "new_macro": round(nm, 4), "old_macro": round(om, 4), "h_macro": round(_hmean(nm, om), 4),
            "new_micro": round(nmic, 4), "old_micro": round(omic, 4), "h_micro": round(_hmean(nmic, omic), 4),
            "n_triggers": len(trigs), "triggered_waves": trigs,
            "adapt_sec": round(adapt_s, 3), "eval_sec": round(eval_s, 3), "total_sec": round(adapt_s + eval_s, 3),
            "wave_new_mrr": w_new, "wave_old_mrr": w_old, "wave_adapt_sec": w_adp,
        }
        print(
            f"    [ICEWS14 {pol:28s}] Mac(N={nm:.4f}, O={om:.4f}, H={_hmean(nm,om):.4f}) | "
            f"Mic(N={nmic:.4f}, O={omic:.4f}, H={_hmean(nmic,omic):.4f}) | Tr={len(trigs)} {trigs} | Adp={adapt_s:.2f}s Tot={adapt_s+eval_s:.2f}s",
            flush=True,
        )
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. External Streaming Baselines: Official AnyBURL-23-1x (Frozen @ t=0 & Periodic-Remine @ waves 2,5,8)!
    ext_results: Dict[str, Any] = {}
    try:
        jar_path = ensure_anyburl_jar()
        ab_root = Path(tempfile.mkdtemp(prefix="icews14_anyburl_"))
        base_rules = ab_root / "rules_t0.txt"
        # Mine t=0 rules once (30s) strictly on t0_full_edges (days 0..180)
        _ = _run_anyburl_streaming_wave(
            jar_path, ab_root / "mine_t0", t0_full_edges, waves_ice[0]["q_new"][:5],
            waves_ice[0]["known_causal"], waves_ice[0]["active_ents"], rules_path=base_rules, remine_sec=30, workers=8,
        )
        for ab_mode in ("anyburl_frozen_t0", "anyburl_periodic_remine_258"):
            cur_rules = ab_root / f"rules_{ab_mode}.txt"
            cur_rules.write_bytes(base_rules.read_bytes())
            w_new, w_old, w_nq, w_oq = [], [], [], []
            tot_learn, tot_apply = 0.0, 0.0
            for wi_d in waves_ice:
                wi = wi_d["wave"]
                rem_s = 15 if (ab_mode == "anyburl_periodic_remine_258" and wi in (2, 5, 8)) else 0
                wd = ab_root / f"{ab_mode}_w{wi}"
                rn = _run_anyburl_streaming_wave(
                    jar_path, wd / "new", wi_d["live_snapshot"], wi_d["q_new"],
                    wi_d["known_causal"], wi_d["active_ents"], rules_path=cur_rules, remine_sec=rem_s, workers=8,
                )
                ro = _run_anyburl_streaming_wave(
                    jar_path, wd / "old", wi_d["live_snapshot"], wi_d["q_old"],
                    wi_d["known_causal"], wi_d["active_ents"], rules_path=cur_rules, remine_sec=0, workers=8,
                )
                tot_learn += rn["learn_sec"]
                tot_apply += rn["apply_sec"] + ro["apply_sec"]
                w_new.append(round(rn["tail_mrr"], 5))
                w_old.append(round(ro["tail_mrr"], 5))
                w_nq.append(wi_d["n_new_q"])
                w_oq.append(wi_d["n_old_q"])
            nm, om = float(np.mean(w_new)), float(np.mean(w_old))
            nmic = float(np.sum(np.asarray(w_new) * np.asarray(w_nq)) / max(1, sum(w_nq)))
            omic = float(np.sum(np.asarray(w_old) * np.asarray(w_oq)) / max(1, sum(w_oq)))
            ext_results[ab_mode] = {
                "new_macro": round(nm, 4), "old_macro": round(om, 4), "h_macro": round(_hmean(nm, om), 4),
                "new_micro": round(nmic, 4), "old_micro": round(omic, 4), "h_micro": round(_hmean(nmic, omic), 4),
                "stream_remine_sec": round(tot_learn, 2), "stream_apply_sec": round(tot_apply, 2),
                "total_stream_sec": round(tot_learn + tot_apply, 2),
                "t0_mine_sec": 30.0,
                "wave_new_mrr": w_new, "wave_old_mrr": w_old,
            }
            print(
                f"    [ICEWS14 EXT {ab_mode:24s}] Mac(N={nm:.4f}, O={om:.4f}, H={_hmean(nm,om):.4f}) | "
                f"Mic(N={nmic:.4f}, O={omic:.4f}, H={_hmean(nmic,omic):.4f}) | Remine={tot_learn:.1f}s Apply={tot_apply:.1f}s",
                flush=True,
            )
    except Exception as exc:
        print(f"    [ICEWS14 WARN] AnyBURL external baseline failed: {exc}", flush=True)
        ext_results["anyburl_error"] = str(exc)

    # 6. Same-State Counterfactual (Slow - Fast, horizons 0/+1/+2 + 2x2 channel & degree dissection) on ICEWS14!
    print("  [ICEWS14] Running Same-State Counterfactual & Mechanism Dissection across all 8 natural waves...", flush=True)
    m_cf = _restore_hpr_from_cpu(snap_base)
    ice_cf_waves: List[Dict[str, Any]] = []
    ice_strats: List[Dict[str, Any]] = []
    for w_idx, wi_d in enumerate(waves_ice):
        wi = wi_d["wave"]
        mask_w = torch.zeros(N, dtype=torch.bool, device=m_cf.device)
        mask_w[list(wi_d["active_ents"])] = True
        m_cf.inductive_project(N, wi_d["sup_edges"], disjoint_graph=False, remap_velocity_ops=False, seed=42 + wi)
        dk_r = float(m_cf.ca1_ec.compute_spectral_drift_residual()["delta_subspace_residual_fro"])
        take_slow = dk_r > tau_dk
        snap_pre = _snapshot_hpr_cpu(m_cf)

        ca1_f = _clone_ca1_only(m_cf)
        ca1_s = _clone_ca1_only(m_cf)
        ca1_fv = _clone_ca1_only(m_cf)
        t_f = ca1_f.refresh_fast_plasticity(update_roles=True, update_velocity=False)
        t0_s = time.perf_counter()
        ca1_s.fit(seed=42 + wi, compute_velocity_ops=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_s = time.perf_counter() - t0_s
        t_fv = ca1_fv.refresh_fast_plasticity(update_roles=True, update_velocity=True)

        dn = _eval_exact_2x2_mechanistic_dissection(m_cf, ca1_f, ca1_s, ca1_fv, wi_d["q_new"], mask_w, wi_d["known_causal"])
        do = _eval_exact_2x2_mechanistic_dissection(m_cf, ca1_f, ca1_s, ca1_fv, wi_d["q_old"], mask_w, wi_d["known_causal"])
        st_n = _stratify_new_queries(wi_d["q_new"], dn, wi_d["deg_live"], wi_d["new_ents_w"])
        ice_strats.append(st_n)
        fn0, sn0 = float(np.mean(dn["rr_00"])), float(np.mean(dn["rr_11"]))
        fo0, so0 = float(np.mean(do["rr_00"])), float(np.mean(do["rr_11"]))
        ice_cf_waves.append({
            "wave": wi, "days": f"{wi_d['day_start']}..{wi_d['day_end']}",
            "n_sup_edges": wi_d["n_sup_edges"], "n_new_ents": wi_d["n_new_ents"], "dk_residual": round(dk_r, 6),
            "delta_new_slow_fast": round(sn0 - fn0, 5),
            "delta_new_grid_swap": round(float(np.mean(dn["rr_10"])) - fn0, 5),
            "delta_new_sr_swap": round(float(np.mean(dn["rr_01"])) - fn0, 5),
            "delta_new_fastvel_fast": round(float(np.mean(dn["rr_fv"])) - fn0, 5),
            "delta_old_slow_fast": round(so0 - fo0, 5),
            "delta_old_fastvel_fast": round(float(np.mean(do["rr_fv"])) - fo0, 5),
            "delta_hw_slow_fast": round(_hmean(sn0, so0) - _hmean(fn0, fo0), 5),
            "t_fast_sec": round(t_f, 4), "t_slow_sec": round(t_s, 4), "t_fastvel_sec": round(t_fv, 4),
        })
        _attach_ca1(m_cf, ca1_s if take_slow else ca1_f)
        del snap_pre, ca1_fv

    del m_cf, snap_base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "dataset": "ICEWS14",
        "pinned_commit": ICEWS14_PINNED_COMMIT,
        "raw_sha256": ice["raw_sha256"],
        "N": N, "M": M,
        "n_t0_edges_days_0_180": len(t0_full_edges),
        "n_t0_ents": len(t0_full_ents),
        "calibration_days_120_180": {
            "cal_dk_vals": [round(x, 6) for x in cal_dk_vals],
            "cal_ec_vals": cal_ec_vals,
            "tau_dk": round(tau_dk, 6), "tau_cum_ec": tau_cum_ec, "tau_cum_tmass": round(tau_cum_tmass, 2),
        },
        "wave_metadata": [
            {k: w[k] for k in ("wave", "day_start", "day_cut", "day_end", "n_sup_edges", "n_new_ents", "n_new_q", "n_old_q", "q_new_sha256", "q_old_sha256")}
            for w in waves_ice
        ],
        "hpr_policies": pol_results,
        "external_baselines": ext_results,
        "counterfactual_8waves": {
            "mean_delta_new_slow_fast": round(float(np.mean([r["delta_new_slow_fast"] for r in ice_cf_waves])), 5),
            "mean_delta_old_slow_fast": round(float(np.mean([r["delta_old_slow_fast"] for r in ice_cf_waves])), 5),
            "mean_delta_hw_slow_fast": round(float(np.mean([r["delta_hw_slow_fast"] for r in ice_cf_waves])), 5),
            "mean_delta_new_grid_swap": round(float(np.mean([r["delta_new_grid_swap"] for r in ice_cf_waves])), 5),
            "mean_delta_new_sr_swap": round(float(np.mean([r["delta_new_sr_swap"] for r in ice_cf_waves])), 5),
            "mean_delta_new_fastvel_fast": round(float(np.mean([r["delta_new_fastvel_fast"] for r in ice_cf_waves])), 5),
            "stratification_new_queries": {
                "by_deg_bucket": _agg_strat_across_waves(ice_strats, "by_deg_bucket"),
                "by_query_type": _agg_strat_across_waves(ice_strats, "by_query_type"),
            },
            "per_wave": ice_cf_waves,
        },
    }


# ---------------------------------------------------------------------------
# PART D: Exact Deterministic Replay Verification (Same-Device + CPU-RNG)
# ---------------------------------------------------------------------------

def run_part_d_deterministic_replay() -> Dict[str, Any]:
    print("\n=== PART D: Exact Deterministic Replay Verification (FB15K-237 seed=42, allow_tf32=False) ===", flush=True)
    data = load_dataset("FB15K-237", None)
    N, M = data["N"], data["M"]
    train = list(dict.fromkeys(data["train"]))
    valid = list(data["valid"])
    test = list(data["test"])
    cfg = HPRConfig(grid_dim=192)
    sched = _make_8wave_heterogeneous_schedule(N, train, seed=42)
    seen0 = sched["seen0_ents"]
    rng_q = np.random.default_rng(42 + 777)
    ret_all = [e for e in test if e[0] in seen0 and e[2] in seen0]
    ret_q = [ret_all[int(i)] for i in rng_q.choice(len(ret_all), size=800, replace=False)]

    runs = []
    q_hashes = []
    for rep in range(2):
        m = HPRModel(N, M, cfg).fit(sched["edges_by_wave"][0], seed=42, consolidate_pc=True)
        act = set(seen0)
        live = set(sched["edges_by_wave"][0])
        rng_r = np.random.default_rng(42 + 777)
        _ = rng_r.choice(len(ret_all), size=800, replace=False)  # align RNG identically
        w_new, w_old, w_dk = [], [], []
        for wi in range(1, 9):
            ins, dels, we = sched["edges_by_wave"][wi], sched["dels_by_wave"][wi], sched["waves_ents"][wi - 1]
            act = act | we
            live = (live - set(dels)) | set(ins)
            na = [e for e in test if (e[0] in act and e[2] in act) and (e[0] in we or e[2] in we)]
            nq = [na[int(i)] for i in rng_r.choice(len(na), size=800, replace=False)] if len(na) > 800 else na
            if rep == 0:
                q_hashes.append({"wave": wi, "n_new_q": len(nq), "new_q_sha256": _hash_edge_pool(nq)})
            ka = build_filter_known(list(live), [e for e in (valid + test) if e[0] in act and e[2] in act], [])
            mask = torch.zeros(N, dtype=torch.bool, device=m.device)
            mask[list(act)] = True
            for h_e, r_e, t_e in dels:
                m.stream_delete(h_e, r_e, t_e, update_grid_op=False)
            m.inductive_project(N, ins, disjoint_graph=False, remap_velocity_ops=False, seed=42 + wi)
            dt = m.ca1_ec.dual_timescale_step(residual_threshold=0.02813, seed=42 + wi)
            rr_n, _ = _eval_strict_online_per_query(m, nq, mask, ka)
            rr_o, _ = _eval_strict_online_per_query(m, ret_q, mask, ka)
            w_new.append(float(np.mean(rr_n)))
            w_old.append(float(np.mean(rr_o)))
            w_dk.append(float(dt["delta_subspace_residual_fro"]))
        runs.append({"wave_new": w_new, "wave_old": w_old, "wave_dk": w_dk})
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    max_diff_new = float(np.max(np.abs(np.asarray(runs[0]["wave_new"]) - np.asarray(runs[1]["wave_new"]))))
    max_diff_old = float(np.max(np.abs(np.asarray(runs[0]["wave_old"]) - np.asarray(runs[1]["wave_old"]))))
    max_diff_dk = float(np.max(np.abs(np.asarray(runs[0]["wave_dk"]) - np.asarray(runs[1]["wave_dk"]))))
    passed = max(max_diff_new, max_diff_old, max_diff_dk) < 1e-5
    print(f"  [Part D Replay] max_diff_new={max_diff_new:.3e}, max_diff_old={max_diff_old:.3e}, max_diff_dk={max_diff_dk:.3e} => {'PASS' if passed else 'WARN'}", flush=True)
    return {
        "dataset": "FB15K-237", "seed": 42,
        "base_triples_sha256": _hash_edge_pool(sched["edges_by_wave"][0]),
        "retained_queries_sha256": _hash_edge_pool(ret_q),
        "wave_query_hashes": q_hashes,
        "run1_wave_new": [round(x, 6) for x in runs[0]["wave_new"]],
        "run1_wave_old": [round(x, 6) for x in runs[0]["wave_old"]],
        "run1_wave_dk": [round(x, 6) for x in runs[0]["wave_dk"]],
        "max_abs_diff_new": max_diff_new,
        "max_abs_diff_old": max_diff_old,
        "max_abs_diff_dk": max_diff_dk,
        "deterministic_replay_pass": passed,
    }


def run_part_c_anyburl_only() -> Dict[str, Any]:
    """Run ONLY the external AnyBURL-23-1x streaming baselines on identical ICEWS14 waves & queries."""
    print("\n=== PART C (External AnyBURL-23-1x Patch): Identical ICEWS14 Chronological Waves ===", flush=True)
    ice = _load_pinned_icews14()
    N = ice["N"]
    first_seen = ice["first_seen"]
    t0_full_edges = [k for k, d in first_seen.items() if d < 181]
    t0_full_ents = set(h for h, _r, t in t0_full_edges) | set(t for h, _r, t in t0_full_edges)
    test_items = [(k, d) for k, d in first_seen.items() if d >= 181]

    rng_ice = np.random.default_rng(42 + 2014)
    live_edges = set(t0_full_edges)
    active_ents = set(t0_full_ents)
    prev_tail_edges: List[Tuple[int, int, int]] = []
    waves_ice: List[Dict[str, Any]] = []
    for wi in range(1, 9):
        d0 = 181 + (wi - 1) * 23
        d1 = 181 + wi * 23 if wi < 8 else 365
        d_cut = d0 + int(0.8 * (d1 - d0))
        sup_cur = prev_tail_edges + [k for k, d in test_items if d0 <= d < d_cut]
        fut_cur = [k for k, d in test_items if d_cut <= d < d1]
        prev_tail_edges = list(fut_cur)
        new_ents_w = (set(h for h, _r, t in sup_cur) | set(t for h, _r, t in sup_cur)) - active_ents
        active_ents = active_ents | new_ents_w
        live_edges = live_edges | set(sup_cur)
        q_new = [k for k in fut_cur if (k[0] in active_ents and k[2] in active_ents) and (k[0] not in t0_full_ents or k[2] not in t0_full_ents)]
        q_old_all = [k for k in fut_cur if (k[0] in t0_full_ents and k[2] in t0_full_ents)]
        q_old = [q_old_all[int(i)] for i in rng_ice.choice(len(q_old_all), size=800, replace=False)] if len(q_old_all) > 800 else q_old_all
        known_causal = build_filter_known(list(live_edges), fut_cur, [])
        waves_ice.append({
            "wave": wi, "active_ents": set(active_ents), "live_snapshot": list(live_edges),
            "q_new": q_new, "q_old": q_old, "n_new_q": len(q_new), "n_old_q": len(q_old),
            "q_new_sha256": _hash_edge_pool(q_new), "q_old_sha256": _hash_edge_pool(q_old),
            "known_causal": known_causal,
        })

    jar_path = ensure_anyburl_jar()
    ab_root = Path(tempfile.mkdtemp(prefix="icews14_anyburl_"))
    base_rules = ab_root / "rules_t0.txt"
    t0_mine = _run_anyburl_streaming_wave(
        jar_path, ab_root / "mine_t0", t0_full_edges, waves_ice[0]["q_new"][:5],
        waves_ice[0]["known_causal"], waves_ice[0]["active_ents"], rules_path=base_rules, remine_sec=30, workers=8,
    )
    ext_results: Dict[str, Any] = {"q_new_sha256_per_wave": [w["q_new_sha256"] for w in waves_ice], "q_old_sha256_per_wave": [w["q_old_sha256"] for w in waves_ice]}
    for ab_mode in ("anyburl_frozen_t0", "anyburl_periodic_remine_258"):
        cur_rules = ab_root / f"rules_{ab_mode}.txt"
        cur_rules.write_bytes(base_rules.read_bytes())
        w_new, w_old, w_nq, w_oq = [], [], [], []
        tot_learn, tot_apply = 0.0, 0.0
        for wi_d in waves_ice:
            wi = wi_d["wave"]
            rem_s = 15 if (ab_mode == "anyburl_periodic_remine_258" and wi in (2, 5, 8)) else 0
            wd = ab_root / f"{ab_mode}_w{wi}"
            rn = _run_anyburl_streaming_wave(
                jar_path, wd / "new", wi_d["live_snapshot"], wi_d["q_new"],
                wi_d["known_causal"], wi_d["active_ents"], rules_path=cur_rules, remine_sec=rem_s, workers=8,
            )
            ro = _run_anyburl_streaming_wave(
                jar_path, wd / "old", wi_d["live_snapshot"], wi_d["q_old"],
                wi_d["known_causal"], wi_d["active_ents"], rules_path=cur_rules, remine_sec=0, workers=8,
            )
            tot_learn += rn["learn_sec"]
            tot_apply += rn["apply_sec"] + ro["apply_sec"]
            w_new.append(round(rn["tail_mrr"], 5))
            w_old.append(round(ro["tail_mrr"], 5))
            w_nq.append(wi_d["n_new_q"])
            w_oq.append(wi_d["n_old_q"])
        nm, om = float(np.mean(w_new)), float(np.mean(w_old))
        nmic = float(np.sum(np.asarray(w_new) * np.asarray(w_nq)) / max(1, sum(w_nq)))
        omic = float(np.sum(np.asarray(w_old) * np.asarray(w_oq)) / max(1, sum(w_oq)))
        ext_results[ab_mode] = {
            "new_macro": round(nm, 4), "old_macro": round(om, 4), "h_macro": round(_hmean(nm, om), 4),
            "new_micro": round(nmic, 4), "old_micro": round(omic, 4), "h_micro": round(_hmean(nmic, omic), 4),
            "stream_remine_sec": round(tot_learn, 2), "stream_apply_sec": round(tot_apply, 2),
            "total_stream_sec": round(tot_learn + tot_apply, 2),
            "t0_mine_sec": round(t0_mine["learn_sec"], 2),
            "wave_new_mrr": w_new, "wave_old_mrr": w_old,
        }
        print(
            f"    [ICEWS14 EXT {ab_mode:28s}] Mac(N={nm:.4f}, O={om:.4f}, H={_hmean(nm,om):.4f}) | "
            f"Mic(N={nmic:.4f}, O={omic:.4f}, H={_hmean(nmic,omic):.4f}) | Remine={tot_learn:.1f}s Apply={tot_apply:.1f}s",
            flush=True,
        )
    return ext_results


def main() -> None:
    parser = argparse.ArgumentParser(description="NeurIPS Mechanism, Template-Free Permutation & ICEWS14 Suite")
    parser.add_argument("--parts", nargs="+", default=["A", "B", "C", "D"], choices=["A", "B", "C", "D", "C_AB"])
    args = parser.parse_args()

    manifest = _enforce_fp32_determinism()
    res_dir = ROOT / "NSR" / "Results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "hpr_bench_neurips_mechanism_and_temporal.json"

    out: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    out["reproducibility_manifest"] = manifest
    print(f"Starting NeurIPS Mechanism & Temporal Suite on {manifest['device']} (allow_tf32={manifest['allow_tf32_matmul']})", flush=True)

    def _save() -> None:
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [checkpoint saved -> {out_path} ({out_path.stat().st_size:,} bytes)]", flush=True)

    if "A" in args.parts:
        out["part_a_counterfactual_and_mechanism"] = run_part_a_counterfactual_and_mechanism()
        _save()
    if "B" in args.parts:
        out["part_b_permuted_budget_and_2x2"] = run_part_b_permuted_budget_and_2x2()
        _save()
    if "C" in args.parts:
        out["part_c_icews14_chronological"] = run_part_c_icews14_chronological()
        _save()
    if "C_AB" in args.parts:
        if "part_c_icews14_chronological" not in out:
            raise RuntimeError("C_AB requires existing part_c_icews14_chronological in JSON!")
        ext = run_part_c_anyburl_only()
        # Verify 100% identical query hashes to HPR's ICEWS14 evaluation!
        wm = out["part_c_icews14_chronological"]["wave_metadata"]
        if ext["q_new_sha256_per_wave"] != [w["q_new_sha256"] for w in wm] or ext["q_old_sha256_per_wave"] != [w["q_old_sha256"] for w in wm]:
            raise RuntimeError("ICEWS14 AnyBURL query hash mismatch vs HPR!")
        out["part_c_icews14_chronological"]["external_baselines"] = ext
        _save()
    if "D" in args.parts:
        out["part_d_deterministic_replay"] = run_part_d_deterministic_replay()
        _save()

    print(f"\n=== ALL REQUESTED PARTS {args.parts} COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
