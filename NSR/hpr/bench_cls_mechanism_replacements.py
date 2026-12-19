"""HPR-CLS Biological-Dynamics Irreplaceability Benchmark Suite.

Implements the pre-registered falsifiable mechanism-replacement protocol from
`HPR-CLS-Gemini.md` against frozen core engine `NSR/hpr/cls_dynamics.py`
(`sha256 = b6b52454bf3d3c1a`, ZERO modifications to `cls_dynamics.py`!).

Modular CLI entrypoints:
  --section B1      Double-pulse analytic prediction + real-KG subgraph lesion/rescue
  --section A1      Direct copy / val-tuned linear merge / exact shared-map / clean-donor transplant
  --section stage1  Runs B1 + A1 (fast discriminative gate)
  --section A2      0/10/100% nested retention, existing-rel conflict, 2x2x2, static solver, 1/3/5 waves
  --section B2B3    Matched-resource comparators, real fact-expiration, blind regimes & coupling bridge
  --section C       Fixed-budget rolling real-TKG scheduling (L=32, B/L in {12.5%,25%,50%}) + C2 lesions
  --section stage2  Runs A2 + B2B3 + C
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from NSR.hpr.bench_cls_dynamics import build_filter_known, load_kg_dataset  # noqa: E402
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics  # noqa: E402
from NSR.hpr.cls_reference_solver import (  # noqa: E402
    apply_exact_merge_on_shared_post_sleep_map,
    apply_pure_fast_merge,
    classify_verdict,
    clustered_paired_bootstrap,
    clustered_paired_hmean_bootstrap,
    disable_fast_readout_post_sleep,
    frequency_stratified_derangement,
    holm_bonferroni,
    paired_t_ci95,
    permute_fast_traces_jointly,
    run_b1_deterministic_unit_test,
    sleep_consolidate_configurable,
    strict_clean_donor_transplant,
    zero_all_fast_traces,
)

Triple = Tuple[int, int, int]
OUT_DIR = ROOT / "NSR" / "Results" / "mechanism_replacements"

# ==============================================================================
# Pre-Registered Configuration Manifest (Frozen BEFORE Running Experiments!)
# ==============================================================================
PREREG_CONFIG: Dict[str, Any] = {
    "base_commit_reference": "7d8d2be",
    "frozen_engine_file": "NSR/hpr/cls_dynamics.py",
    "expected_engine_sha256_prefix": "b6b52454bf3d3c1a",
    "B1": {
        "datasets": ["KINSHIP", "WN18RR", "FB15K-237"],
        "eta": 0.22,
        "val_alpha_grid": [0.03, 0.06, 0.10, 0.15, 0.22, 0.30, 0.45, 0.65, 0.85],
        "val_eps_halving_grid": [0.25, 0.125, 0.0625, 0.03125],
        "val_target_same_mask_rate": 0.90,
        "k_attractor": 96,
        "n_val_queries": 256,
        "n_test_queries": 512,
        "stream_noise_std": 0.45,
        "pulse_t1": 6,
        "pulse_t2": 7,
        "horizon_after_t2": 6,
        "seed": 2026,
    },
    "A1": {
        "datasets": ["WN18RR", "FB15K-237"],
        "alpha_grid": [0.0, 0.05, 0.15, 0.30, 0.50, 1.0],
        "fb15k_n_seeds": 5,
        "fb15k_hold_frac": 0.20,
        "fb15k_min_train_per_rel": 20,
        "fb15k_min_valid_per_rel": 3,
        "wn18rr_min_train_per_rel": 50,
        "wn18rr_min_valid_per_rel": 5,
        "wn18rr_n_pair_splits": 5,
        "primary_comparison": "full_dynamics_minus_val_best_cheap_linear_merge",
        "primary_metric": "HM(base_old_MRR, novel_MRR)",
        "practical_margin": 0.005,
        "seeds": [42, 43, 44, 45, 46],
    },
}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git_metadata() -> Dict[str, Any]:
    def _run(cmd: List[str]) -> str:
        return subprocess.check_output(cmd, cwd=str(ROOT), text=True).strip()

    commit = _run(["git", "rev-parse", "HEAD"])
    short = _run(["git", "rev-parse", "--short", "HEAD"])
    dirty = bool(_run(["git", "status", "--porcelain", "-uno"]))
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    return {"git_commit": commit, "git_short": short, "git_branch": branch, "git_dirty": dirty}


def _ast_banned_ops_check() -> Dict[str, Any]:
    target = ROOT / "NSR" / "hpr" / "cls_dynamics.py"
    tree = ast.parse(target.read_text(encoding="utf-8"))
    banned = {"qr", "eigh", "eig", "svd", "cholesky", "inv", "pinv", "solve", "lstsq", "backward"}
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")
            if fn in banned:
                hits.append({"line": node.lineno, "name": fn})
    return {"file": "NSR/hpr/cls_dynamics.py", "banned_hits": hits, "passed": len(hits) == 0}


def _base_metadata(section: str) -> Dict[str, Any]:
    git_m = _git_metadata()
    cls_sha = _file_sha256(ROOT / "NSR" / "hpr" / "cls_dynamics.py")
    ref_sha = _file_sha256(ROOT / "NSR" / "hpr" / "cls_reference_solver.py")
    scr_sha = _file_sha256(Path(__file__))
    ast_chk = _ast_banned_ops_check()
    assert cls_sha == PREREG_CONFIG["expected_engine_sha256_prefix"], (
        f"Engine freeze VIOLATED! Expected {PREREG_CONFIG['expected_engine_sha256_prefix']}, got {cls_sha}"
    )
    assert ast_chk["passed"], f"Engine AST check failed: {ast_chk}"
    return {
        "section": section,
        **git_m,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cls_dynamics_sha256": cls_sha,
        "cls_reference_solver_sha256": ref_sha,
        "benchmark_script_sha256": scr_sha,
        "ast_check": ast_chk,
        "prereg_config": PREREG_CONFIG.get(section, PREREG_CONFIG),
    }


def _dataset_sha256(ds: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    for split in ("train", "valid", "test"):
        arr = np.asarray(ds[split], dtype=np.int32)
        h.update(split.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def _hmean(a: float, b: float) -> float:
    return (2.0 * a * b) / max(1e-12, a + b) if (a > 0.0 and b > 0.0) else 0.0


def _active_non_selfloop_entities(edges: Sequence[Triple]) -> Set[int]:
    s: Set[int] = set()
    for h, _, t in edges:
        if h != t:
            s.add(int(h))
            s.add(int(t))
    return s


# ==============================================================================
# SECTION B1: Double-Pulse Analytic Prediction + Real-KG Subgraph Lesion/Rescue
# ==============================================================================
@torch.no_grad()
def _build_query_subgraphs_and_drives(
    m: HPRCLSDynamics,
    queries: Sequence[Triple],
    *,
    k_attractor: int = 96,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    """Extract clean dendritic drives I_clean [Q, N], Top-K_a candidate IDs [Q, K_a],
    and exact `cls_dynamics.py` lateral coupling components (S_norm, W_exc, W_inh, W_full, ach)
    strictly WITHOUT looking at true tail labels!
    """
    dev = m.device
    cfg = m.cls_cfg
    N = m.N
    K_a = min(int(k_attractor), N)
    q_arr = np.ascontiguousarray(queries, dtype=np.int32)
    Q = len(q_arr)
    eye_k = torch.eye(K_a, dtype=torch.float32, device=dev).unsqueeze(0)

    top_ids_l, cue_l, snorm_l, wexc_l, winh_l, wfull_l, ach_l = [], [], [], [], [], [], []
    for s0 in range(0, Q, batch_size):
        s1 = min(Q, s0 + batch_size)
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        hb = torch.from_numpy(q_arr[s0:s1, 0]).to(dev)
        rb = torch.from_numpy(q_arr[s0:s1, 1]).to(dev)
        h64 = hb.to(torch.int64)

        chans = m.compute_dendritic_drives_gpu(hb, rb)
        W = m.W_pc[rb.to(torch.int64)]
        I_tot = torch.zeros_like(chans[0])
        for i in range(7):
            I_tot.addcmul_(chans[i], W[:, i : i + 1])

        valid_mask = torch.ones((B, N), dtype=torch.float32, device=dev)
        valid_mask[bi, h64] = 0.0
        sub_noise = (torch.relu(-I_tot) * valid_mask).sum(dim=1) / float(max(1, N - 1))

        I_in = I_tot.clone()
        I_in[bi, h64] = -1e4
        top_I, top_ids = torch.topk(I_in, k=K_a, dim=1)
        top_I = top_I.clamp(min=-20.0)

        phi_c = m.Phi_sr[top_ids]
        S_sr = torch.bmm(phi_c, phi_c.transpose(1, 2))
        S_sp = torch.relu(S_sr - float(cfg.ode_sr_threshold)) * (1.0 - eye_k)
        gmax = S_sp.sum(dim=2).amax(dim=1, keepdim=True).clamp(min=1e-4)
        S_norm = S_sp / gmax.unsqueeze(2)
        S_norm = 0.5 * (S_norm + S_norm.transpose(1, 2))

        # Fixed high-noise operating gate (matching noisy stream regime, ach=1.0 for fixed-gate main test,
        # while recording baseline dynamic ach for free-gate secondary test!)
        bg_top = top_I[:, min(24, K_a - 1) : min(64, K_a)].clamp(min=0.0).mean(dim=1)
        flatness = torch.clamp(bg_top / torch.clamp(top_I[:, 0].abs(), min=0.25), 0.0, 1.0)
        ach_base = torch.clamp(2.8 * sub_noise + torch.relu(flatness - 0.78) * 1.5, 0.0, 1.0)

        # Standard noisy-regime active gate (a = 1.0 fixed for exact analytic fixed-gate verification)
        b_exc = float(cfg.ode_beta_exc_base) + float(cfg.ode_beta_exc_ach)
        b_inh = float(cfg.ode_beta_inh_base) + float(cfg.ode_beta_inh_ach)
        W_exc = b_exc * S_norm
        W_inh = -(b_inh / float(max(1, K_a))) * (1.0 - eye_k).expand(B, -1, -1)
        W_full = 0.5 * ((W_exc + W_inh) + (W_exc + W_inh).transpose(1, 2))

        top_ids_l.append(top_ids)
        cue_l.append(top_I)
        snorm_l.append(S_norm)
        wexc_l.append(W_exc)
        winh_l.append(W_inh)
        wfull_l.append(W_full)
        ach_l.append(ach_base)

    return {
        "top_ids": torch.cat(top_ids_l, dim=0),
        "cue": torch.cat(cue_l, dim=0),
        "S_norm": torch.cat(snorm_l, dim=0),
        "W_exc": torch.cat(wexc_l, dim=0),
        "W_inh": torch.cat(winh_l, dim=0),
        "W_full": torch.cat(wfull_l, dim=0),
        "ach_base": torch.cat(ach_l, dim=0),
    }


@torch.no_grad()
def _select_b1_val_hyperparams(
    sub_val: Mapping[str, torch.Tensor],
    val_queries: Sequence[Triple],
    known_val: Mapping[Tuple[int, int], Set[int]],
    N: int,
    *,
    eta: float,
    alpha_grid: Sequence[float],
    eps_grid: Sequence[float],
    target_same_mask: float,
    noise_std: float,
    t1: int,
    t2: int,
    seed: int,
) -> Dict[str, Any]:
    """Select best scalar EMA alpha AND pulse amplitude eps STRICTLY on validation queries!"""
    dev = sub_val["cue"].device
    cue = sub_val["cue"]
    W_full = sub_val["W_full"]
    top_ids = sub_val["top_ids"]
    Q, K_a = cue.shape
    q_arr = np.ascontiguousarray(val_queries, dtype=np.int32)
    tgt = torch.from_numpy(q_arr[:, 2]).to(dev, dtype=torch.int64)
    in_pool = (top_ids == tgt[:, None]).any(dim=1)

    # 1. Select best alpha on noisy validation stream (matching B1 EMA + 1-step graph readout)
    gn = torch.Generator(device=dev).manual_seed(seed + 101)
    T_val = t2 + 4
    I_seq = cue.unsqueeze(0) + float(noise_std) * torch.randn((T_val, Q, K_a), generator=gn, device=dev)

    alpha_scores: Dict[str, float] = {}
    best_alpha = float(eta)
    best_mrr = -1.0
    for a in alpha_grid:
        z = torch.zeros((Q, K_a), dtype=torch.float32, device=dev)
        for t in range(T_val):
            z = (1.0 - float(a)) * z + float(a) * I_seq[t]
        y = z + torch.bmm(W_full, torch.relu(z).unsqueeze(2)).squeeze(2)
        # In-pool MRR strictly on validation queries
        rrs = []
        y_cpu = y.cpu().numpy()
        tids_cpu = top_ids.cpu().numpy()
        for q_i in range(Q):
            t_true = int(q_arr[q_i, 2])
            h_q, r_q = int(q_arr[q_i, 0]), int(q_arr[q_i, 1])
            pos = np.where(tids_cpu[q_i] == t_true)[0]
            if len(pos) == 0:
                rrs.append(0.0)
                continue
            sc = y_cpu[q_i].copy()
            ts = sc[pos[0]]
            kn = known_val.get((h_q, r_q), ())
            for k_idx, eid in enumerate(tids_cpu[q_i]):
                if int(eid) in kn and int(eid) != t_true:
                    sc[k_idx] = -1e9
            sc[pos[0]] = ts
            gt = int(np.sum(sc > ts))
            eq = int(np.sum(sc == ts)) - 1
            rrs.append(1.0 / (1.0 + gt + 0.5 * max(0, eq)))
        mrr_a = float(np.mean(rrs))
        alpha_scores[f"{a:.2f}"] = round(mrr_a, 5)
        if mrr_a > best_mrr:
            best_mrr = mrr_a
            best_alpha = float(a)

    # 2. Select pulse amplitude eps strictly on validation queries by pre-registered halving rule
    v0 = torch.zeros((Q, K_a), dtype=torch.float32, device=dev)
    v0_t1 = None
    for t in range(t2 + 1):
        v0 = (1.0 - eta) * v0 + eta * (I_seq[t] + torch.bmm(W_full, torch.relu(v0).unsqueeze(2)).squeeze(2))
        if t == t1:
            v0_t1 = v0.clone()
    assert v0_t1 is not None
    # Label-blind active source selection (positive potential v0_t1 > 0, fixed random seed!)
    rng_s = np.random.default_rng(seed + 202)
    v0_t1_np = v0_t1.cpu().numpy()
    src_idx = np.zeros(Q, dtype=np.int64)
    for q_i in range(Q):
        pos_cands = np.where(v0_t1_np[q_i] > 0.05)[0]
        if len(pos_cands) > 0:
            src_idx[q_i] = int(rng_s.choice(pos_cands))
        else:
            src_idx[q_i] = int(np.argmax(v0_t1_np[q_i]))
    src_t = torch.from_numpy(src_idx).to(dev)
    q_ar = torch.arange(Q, device=dev)

    eps_rates: Dict[str, float] = {}
    chosen_eps = float(eps_grid[-1])
    for eps in eps_grid:
        u = torch.zeros((Q, K_a), dtype=torch.float32, device=dev)
        u[q_ar, src_t] = float(eps)
        v1 = torch.zeros((Q, K_a), dtype=torch.float32, device=dev)
        v1_t1 = None
        for t in range(t1 + 1):
            it = I_seq[t] + (u if t == t1 else 0.0)
            v1 = (1.0 - eta) * v1 + eta * (it + torch.bmm(W_full, torch.relu(v1).unsqueeze(2)).squeeze(2))
            if t == t1:
                v1_t1 = v1.clone()
        assert v1_t1 is not None
        same_mask = ((v0_t1 > 0) == (v1_t1 > 0)).all(dim=1).to(torch.float64).mean().item()
        eps_rates[f"{eps:.5f}"] = round(float(same_mask), 4)
        if same_mask >= float(target_same_mask):
            chosen_eps = float(eps)
            break

    return {
        "val_alpha_scores": alpha_scores,
        "val_best_alpha": best_alpha,
        "val_eps_same_mask_rates": eps_rates,
        "chosen_eps": chosen_eps,
        "val_in_pool_rate": round(float(in_pool.to(torch.float64).mean().item()), 4),
    }


@torch.no_grad()
def _eval_b1_double_pulse_on_subgraphs(
    sub: Mapping[str, torch.Tensor],
    ent_deg_np: np.ndarray,
    *,
    eta: float,
    alpha: float,
    eps: float,
    noise_std: float,
    t1: int,
    t2: int,
    horizon_after_t2: int,
    seed: int,
    dtype_torch: torch.dtype,
    free_ach_gate: bool = False,
    cfg: Optional[CLSDynamicsConfig] = None,
) -> Dict[str, Any]:
    """Run exact Double-Pulse verification + Matched Neighbor/Non-Neighbor + 6 Causal Arms
    on real-KG test candidate subgraphs (ZERO test-label peeking!).
    """
    dev = sub["cue"].device
    cue = sub["cue"].to(dtype_torch)
    S_norm = sub["S_norm"].to(dtype_torch)
    W_exc = sub["W_exc"].to(dtype_torch)
    W_inh = sub["W_inh"].to(dtype_torch)
    W_full = sub["W_full"].to(dtype_torch)
    top_ids_np = sub["top_ids"].cpu().numpy()
    Q, K_a = cue.shape
    T_tot = t2 + int(horizon_after_t2) + 1

    # Generate deterministic base stream I_base [T_tot, Q, K_a] in fp32 then cast so fp64 & fp32 share EXACT stream
    gn = torch.Generator(device=dev).manual_seed(seed + 505)
    I_base_f32 = sub["cue"].unsqueeze(0) + float(noise_std) * torch.randn((T_tot, Q, K_a), generator=gn, device=dev)
    I_base = I_base_f32.to(dtype_torch)

    # Fixed-point-free topology permutation for Shuffled W control (equal norm!)
    rng_p = np.random.default_rng(seed + 606)
    perm_np = np.arange(K_a, dtype=np.int64)
    for _ in range(128):
        rng_p.shuffle(perm_np)
        if np.all(perm_np != np.arange(K_a)):
            break
    else:
        perm_np = np.roll(np.arange(K_a), 1)
    perm_t = torch.from_numpy(perm_np).to(dev)
    W_shuf = W_full[:, perm_t, :][:, :, perm_t].contiguous()
    W_zero = torch.zeros_like(W_full)

    # Helper: simulate trajectory with optional dynamic free ACh gate
    eye_k = torch.eye(K_a, dtype=dtype_torch, device=dev).unsqueeze(0)

    def _run_traj(
        I_arr: torch.Tensor,
        W_mat: torch.Tensor,
        *,
        linear_rec: bool = False,
        dynamic_gate_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(z_hist [T, Q, K_a], v_hist [T, Q, K_a], v_at_t1 [Q, K_a])`."""
        z = torch.zeros((Q, K_a), dtype=dtype_torch, device=dev)
        v = torch.zeros((Q, K_a), dtype=dtype_torch, device=dev)
        z_hist = torch.empty((T_tot, Q, K_a), dtype=dtype_torch, device=dev)
        v_hist = torch.empty((T_tot, Q, K_a), dtype=dtype_torch, device=dev)
        for t in range(T_tot):
            it = I_arr[t]
            z = (1.0 - alpha) * z + alpha * it
            if dynamic_gate_mode is not None and cfg is not None:
                # Recompute mask-free ACh gate dynamically from current frame `it`
                sub_n = torch.relu(-it).mean(dim=1)
                top_s, _ = torch.sort(it, dim=1, descending=True)
                bg_t = top_s[:, min(24, K_a - 1) : min(64, K_a)].clamp(min=0.0).mean(dim=1)
                flat = torch.clamp(bg_t / torch.clamp(top_s[:, 0].abs(), min=0.25), 0.0, 1.0)
                ach = torch.clamp(2.8 * sub_n + torch.relu(flat - 0.78) * 1.5, 0.0, 1.0)
                be = (float(cfg.ode_beta_exc_base) + float(cfg.ode_beta_exc_ach) * ach)[:, None, None]
                bi = (float(cfg.ode_beta_inh_base) + float(cfg.ode_beta_inh_ach) * ach)[:, None, None]
                if dynamic_gate_mode == "full":
                    W_t = be * S_norm - (bi / float(max(1, K_a))) * (1.0 - eye_k)
                    W_t = 0.5 * (W_t + W_t.transpose(1, 2))
                elif dynamic_gate_mode == "inh_only":
                    W_t = -(bi / float(max(1, K_a))) * (1.0 - eye_k).expand(Q, -1, -1)
                else:
                    W_t = W_mat
            else:
                W_t = W_mat
            act = v if linear_rec else torch.relu(v)
            lat = torch.bmm(W_t, act.unsqueeze(2)).squeeze(2)
            v = (1.0 - eta) * v + eta * (it + lat)
            z_hist[t] = z
            v_hist[t] = v
        return z_hist, v_hist, v_hist[t1].clone()

    gate_mode_full = "full" if free_ach_gate else None
    gate_mode_inh = "inh_only" if free_ach_gate else None

    # Baseline run (before pulse) -> select label-blind active source node j AND subthreshold node j_sub!
    z0_h, v0_h, v0_t1 = _run_traj(I_base, W_full, linear_rec=False, dynamic_gate_mode=gate_mode_full)

    v0_t1_np = v0_t1.to(torch.float64).cpu().numpy()
    S_norm_np = S_norm.to(torch.float64).cpu().numpy()
    rng_src = np.random.default_rng(seed + 707)

    src_active = np.zeros(Q, dtype=np.int64)
    src_subthr = np.full(Q, -1, dtype=np.int64)
    has_sem_nbr = np.zeros(Q, dtype=bool)
    matched_nbr = np.full(Q, -1, dtype=np.int64)
    matched_non = np.full(Q, -1, dtype=np.int64)
    query_has_any_sem_edge = (S_norm_np.sum(axis=(1, 2)) > 1e-8)

    for q_i in range(Q):
        # Strictly label-blind selection from positive-potential nodes (no target label access!)
        pos_nodes = np.where(v0_t1_np[q_i] > 0.05)[0]
        if len(pos_nodes) > 0:
            # Prefer uniform random among positive nodes (NEVER peeking at targets)
            j_act = int(rng_src.choice(pos_nodes))
        else:
            j_act = int(np.argmax(v0_t1_np[q_i]))
        src_active[q_i] = j_act

        # Check subthreshold node (v < -0.25) with semantic neighbors for ReLU vs Linear test
        neg_nodes = np.where(v0_t1_np[q_i] < -0.25)[0]
        if len(neg_nodes) > 0:
            src_subthr[q_i] = int(rng_src.choice(neg_nodes))

        # Match semantic neighbor (S_norm[i, j] > 0) vs non-neighbor (S_norm[i, j] == 0) by closest v0_t1 + log-deg!
        nbrs = np.where(S_norm_np[q_i, :, j_act] > 1e-6)[0]
        nbrs = nbrs[nbrs != j_act]
        nons = np.where(S_norm_np[q_i, :, j_act] <= 1e-8)[0]
        nons = nons[nons != j_act]
        if len(nbrs) > 0 and len(nons) > 0:
            has_sem_nbr[q_i] = True
            # Pick strongest semantic neighbor of random source j_act
            i_nbr = int(nbrs[np.argmax(S_norm_np[q_i, nbrs, j_act])])
            v_nbr = v0_t1_np[q_i, i_nbr]
            d_nbr = math.log1p(float(ent_deg_np[top_ids_np[q_i, i_nbr]]))
            # Find non-neighbor with closest baseline potential & degree!
            v_nons = v0_t1_np[q_i, nons]
            d_nons = np.log1p(ent_deg_np[top_ids_np[q_i, nons]])
            cost = np.abs(v_nons - v_nbr) + 0.15 * np.abs(d_nons - d_nbr)
            i_non = int(nons[int(np.argmin(cost))])
            matched_nbr[q_i] = i_nbr
            matched_non[q_i] = i_non

    # Build Double-Pulse perturbed input stream: delta I_{t1} = +eps e_j, delta I_{t2} = -(1 - alpha) eps e_j
    q_ar = torch.arange(Q, device=dev)
    src_t = torch.from_numpy(src_active).to(dev)
    u = torch.zeros((Q, K_a), dtype=dtype_torch, device=dev)
    u[q_ar, src_t] = float(eps)

    I_pert = I_base.clone()
    I_pert[t1] = I_pert[t1] + u
    I_pert[t2] = I_pert[t2] - float(1.0 - alpha) * u

    # Run all 6 causal arms from identical initial state!
    z1_h, v1_h, v1_t1 = _run_traj(I_pert, W_full, linear_rec=False, dynamic_gate_mode=gate_mode_full)
    # 1-step graph readout on EMA state: g(z, W) = z + W @ relu(z)
    y0_t2 = z0_h[t2] + torch.bmm(W_full, torch.relu(z0_h[t2]).unsqueeze(2)).squeeze(2)
    y1_t2 = z1_h[t2] + torch.bmm(W_full, torch.relu(z1_h[t2]).unsqueeze(2)).squeeze(2)

    _, v0_inh, _ = _run_traj(I_base, W_inh, linear_rec=False, dynamic_gate_mode=gate_mode_inh)
    _, v1_inh, _ = _run_traj(I_pert, W_inh, linear_rec=False, dynamic_gate_mode=gate_mode_inh)
    _, v0_unc, _ = _run_traj(I_base, W_zero, linear_rec=False, dynamic_gate_mode=None)
    _, v1_unc, _ = _run_traj(I_pert, W_zero, linear_rec=False, dynamic_gate_mode=None)
    _, v0_shf, _ = _run_traj(I_base, W_shuf, linear_rec=False, dynamic_gate_mode=None)
    _, v1_shf, _ = _run_traj(I_pert, W_shuf, linear_rec=False, dynamic_gate_mode=None)
    # Rescue: re-run from identical pre-pulse state with restored intact W_full!
    _, v0_res, _ = _run_traj(I_base, W_full, linear_rec=False, dynamic_gate_mode=gate_mode_full)
    _, v1_res, _ = _run_traj(I_pert, W_full, linear_rec=False, dynamic_gate_mode=gate_mode_full)
    _, v0_lin, _ = _run_traj(I_base, W_full, linear_rec=True, dynamic_gate_mode=gate_mode_full)
    _, v1_lin, _ = _run_traj(I_pert, W_full, linear_rec=True, dynamic_gate_mode=gate_mode_full)

    # Analytic theoretical prediction at t2: dv_th = eta * [(alpha - eta) I + eta W D] u
    mask0 = (v0_t1 > 0)
    mask1 = (v1_t1 > 0)
    same_mask_q = (mask0 == mask1).all(dim=1).cpu().numpy()
    D_u = mask0.to(dtype_torch) * u
    dv_th = float(eta) * (float(alpha - eta) * u + float(eta) * torch.bmm(W_full, D_u.unsqueeze(2)).squeeze(2))

    dv_obs = (v1_h[t2] - v0_h[t2]).to(torch.float64).cpu().numpy()
    dv_th_np = dv_th.to(torch.float64).cpu().numpy()
    dz_obs = (z1_h[t2] - z0_h[t2]).to(torch.float64).cpu().numpy()
    dy_obs = (y1_t2 - y0_t2).to(torch.float64).cpu().numpy()

    dv_inh_np = (v1_inh[t2] - v0_inh[t2]).to(torch.float64).cpu().numpy()
    dv_unc_np = (v1_unc[t2] - v0_unc[t2]).to(torch.float64).cpu().numpy()
    dv_shf_np = (v1_shf[t2] - v0_shf[t2]).to(torch.float64).cpu().numpy()
    dv_res_np = (v1_res[t2] - v0_res[t2]).to(torch.float64).cpu().numpy()
    dv_lin_np = (v1_lin[t2] - v0_lin[t2]).to(torch.float64).cpu().numpy()

    # Separate mask-preserved vs mask-crossing statistics (NEVER mix or discard!)
    non_src_mask = np.ones((Q, K_a), dtype=bool)
    non_src_mask[np.arange(Q), src_active] = False

    def _summarize_subset(q_mask: np.ndarray) -> Dict[str, Any]:
        cnt = int(q_mask.sum())
        if cnt == 0:
            return {"n_queries": 0}
        obs_s = dv_obs[q_mask]
        th_s = dv_th_np[q_mask]
        err = np.abs(obs_s - th_s)
        denom = np.maximum(1e-12, np.linalg.norm(th_s, axis=1))
        rel = np.linalg.norm(obs_s - th_s, axis=1) / denom
        sig_mask = np.abs(th_s) > 1e-10
        sign_ag = float(np.mean(np.sign(obs_s[sig_mask]) == np.sign(th_s[sig_mask]))) if sig_mask.any() else 1.0
        ns_m = non_src_mask[q_mask]
        return {
            "n_queries": cnt,
            "max_abs_err": float(np.max(err)),
            "mean_rel_err": float(np.mean(rel)),
            "sign_agreement_pct": round(100.0 * sign_ag, 3),
            "non_source_mean_abs_resp": float(np.mean(np.abs(obs_s[ns_m]))),
            "non_source_max_abs_resp": float(np.max(np.abs(obs_s[ns_m]))),
            "uncoupled_non_source_max_abs_resp": float(np.max(np.abs(dv_unc_np[q_mask][ns_m]))),
            "ema_max_abs_delta_z2": float(np.max(np.abs(dz_obs[q_mask]))),
            "ema_readout_max_abs_delta_y2": float(np.max(np.abs(dy_obs[q_mask]))),
        }

    # Matched neighbor vs non-neighbor specificity & causal lesion/rescue table + decay curve + rank shift
    idx_m = np.where(has_sem_nbr & same_mask_q)[0]
    spec_res: Dict[str, Any] = {"n_matched_pairs": int(len(idx_m))}
    if len(idx_m) > 0:
        ni = matched_nbr[idx_m]
        no = matched_non[idx_m]
        arms_t2 = {
            "intact_coupled": dv_obs,
            "inhibition_only": dv_inh_np,
            "uncoupled_leaky": dv_unc_np,
            "topology_shuffled": dv_shf_np,
            "rescued_intact": dv_res_np,
            "linear_recurrence": dv_lin_np,
        }
        arm_tbl: Dict[str, Any] = {}
        for aname, arr in arms_t2.items():
            r_nbr = arr[idx_m, ni]
            r_non = arr[idx_m, no]
            diff = r_nbr - r_non
            arm_tbl[aname] = {
                "mean_nbr_resp": float(np.mean(r_nbr)),
                "mean_non_nbr_resp": float(np.mean(r_non)),
                "mean_nbr_minus_non": float(np.mean(diff)),
                "nbr_positive_pct": round(100.0 * float(np.mean(r_nbr > 0.0)), 2),
                "non_nbr_negative_pct": round(100.0 * float(np.mean(r_non < 0.0)), 2),
            }
        # Baseline potential & log-degree balance check
        v_nb = v0_t1_np[idx_m, ni]
        v_no = v0_t1_np[idx_m, no]
        d_nb = np.log1p(ent_deg_np[top_ids_np[idx_m, ni]])
        d_no = np.log1p(ent_deg_np[top_ids_np[idx_m, no]])

        # Multi-tick decay curve t2 .. t2+horizon for matched semantic neighbor vs non-neighbor
        decay_nbr, decay_non, decay_ema_nbr = [], [], []
        for dt_h in range(int(horizon_after_t2) + 1):
            tk = t2 + dt_h
            dv_tk = (v1_h[tk] - v0_h[tk]).to(torch.float64).cpu().numpy()
            dz_tk = (z1_h[tk] - z0_h[tk]).to(torch.float64).cpu().numpy()
            decay_nbr.append(float(np.mean(dv_tk[idx_m, ni])))
            decay_non.append(float(np.mean(dv_tk[idx_m, no])))
            decay_ema_nbr.append(float(np.max(np.abs(dz_tk[idx_m]))))

        # Rank shift of perturbed semantic neighbor vs matched non-neighbor at t2 (positive = moved UP in rank!)
        v0_t2_np = v0_h[t2].to(torch.float64).cpu().numpy()
        v1_t2_np = v1_h[t2].to(torch.float64).cpu().numpy()
        rk_shift_nbr, rk_shift_non = [], []
        for qi, inb, ino in zip(idx_m, ni, no):
            r0_nb = int(np.sum(v0_t2_np[qi] > v0_t2_np[qi, inb]))
            r1_nb = int(np.sum(v1_t2_np[qi] > v1_t2_np[qi, inb]))
            r0_no = int(np.sum(v0_t2_np[qi] > v0_t2_np[qi, ino]))
            r1_no = int(np.sum(v1_t2_np[qi] > v1_t2_np[qi, ino]))
            rk_shift_nbr.append(r0_nb - r1_nb)
            rk_shift_non.append(r0_no - r1_no)

        # Also track positive response migrating to the WRONG topology-permuted neighbor under W_shuf!
        W_shuf_np = W_shuf.to(torch.float64).cpu().numpy()
        shuf_wrong_nbr_resps = []
        for qi, j_a in zip(idx_m, src_active[idx_m]):
            col_sh = W_shuf_np[qi, :, j_a].copy()
            col_sh[j_a] = -1e9
            k_wrong = int(np.argmax(col_sh))
            if col_sh[k_wrong] > 0.0:
                shuf_wrong_nbr_resps.append(float(dv_shf_np[qi, k_wrong]))

        spec_res.update({
            "baseline_balance_abs_v_diff": round(float(np.mean(np.abs(v_nb - v_no))), 5),
            "baseline_balance_abs_logdeg_diff": round(float(np.mean(np.abs(d_nb - d_no))), 5),
            "by_arm": arm_tbl,
            "shuf_migrated_wrong_nbr_mean_resp": float(np.mean(shuf_wrong_nbr_resps)) if shuf_wrong_nbr_resps else 0.0,
            "shuf_migrated_wrong_nbr_count": len(shuf_wrong_nbr_resps),
            "rescued_vs_intact_max_diff": float(np.max(np.abs(dv_res_np - dv_obs))),
            "decay_curve_t2_plus_k": {
                "intact_nbr_mean": decay_nbr,
                "intact_non_nbr_mean": decay_non,
                "ema_max_abs_delta_z": decay_ema_nbr,
            },
            "rank_shift_up_at_t2": {
                "semantic_nbr_mean_ranks_up": round(float(np.mean(rk_shift_nbr)), 4),
                "matched_non_nbr_mean_ranks_up": round(float(np.mean(rk_shift_non)), 4),
                "semantic_nbr_improved_pct": round(100.0 * float(np.mean(np.asarray(rk_shift_nbr) > 0)), 2),
            },
        })

    # Separate Sub-Threshold Source (v_{t1, j} < -0.25) ReLU vs Linear Nonlinearity Test!
    valid_sub = np.where(src_subthr >= 0)[0]
    subthr_res: Dict[str, Any] = {"n_subthreshold_queries": int(len(valid_sub))}
    if len(valid_sub) > 0:
        u_sub = torch.zeros((Q, K_a), dtype=dtype_torch, device=dev)
        u_sub[torch.from_numpy(valid_sub).to(dev), torch.from_numpy(src_subthr[valid_sub]).to(dev)] = float(eps)
        I_sub = I_base.clone()
        I_sub[t1] = I_sub[t1] + u_sub
        I_sub[t2] = I_sub[t2] - float(1.0 - alpha) * u_sub
        _, v1_sub_relu, v1_sub_t1 = _run_traj(I_sub, W_full, linear_rec=False, dynamic_gate_mode=gate_mode_full)
        _, v1_sub_lin, _ = _run_traj(I_sub, W_full, linear_rec=True, dynamic_gate_mode=gate_mode_full)
        same_m_sub = ((v0_t1 > 0) == (v1_sub_t1 > 0)).all(dim=1).cpu().numpy()
        ok_sub = valid_sub[same_m_sub[valid_sub]]
        if len(ok_sub) > 0:
            dv_sub_relu = (v1_sub_relu[t2] - v0_h[t2]).to(torch.float64).cpu().numpy()
            dv_sub_lin = (v1_sub_lin[t2] - v0_lin[t2]).to(torch.float64).cpu().numpy()
            ns_relu, ns_lin = [], []
            for qi in ok_sub:
                j_s = int(src_subthr[qi])
                ns = np.arange(K_a) != j_s
                ns_relu.append(float(np.max(np.abs(dv_sub_relu[qi, ns]))))
                ns_lin.append(float(np.max(np.abs(dv_sub_lin[qi, ns]))))
            subthr_res.update({
                "n_mask_preserved": int(len(ok_sub)),
                "relu_ode_non_src_max_abs_resp": float(np.max(ns_relu)),
                "linear_rec_non_src_mean_max_resp": float(np.mean(ns_lin)),
                "linear_rec_non_src_max_abs_resp": float(np.max(ns_lin)),
            })

    return {
        "n_total_queries": int(Q),
        "frac_queries_with_nonzero_semantic_W": round(float(query_has_any_sem_edge.mean()), 4),
        "frac_queries_src_has_semantic_nbr": round(float(has_sem_nbr.mean()), 4),
        "mask_preserved_pct": round(100.0 * float(same_mask_q.mean()), 2),
        "all_queries": _summarize_subset(np.ones(Q, dtype=bool)),
        "mask_preserved_subset": _summarize_subset(same_mask_q),
        "mask_crossing_subset": _summarize_subset(~same_mask_q),
        "structure_specificity_and_lesion_rescue": spec_res,
        "subthreshold_relu_vs_linear": subthr_res,
    }


def run_section_B1() -> Dict[str, Any]:
    print("\n================ SECTION B1: DOUBLE-PULSE MECHANISM PREDICTION & LESION/RESCUE ================", flush=True)
    t0 = time.perf_counter()
    cfg_b1 = PREREG_CONFIG["B1"]
    out: Dict[str, Any] = {
        "metadata": _base_metadata("B1"),
        "deterministic_unit_test": run_b1_deterministic_unit_test(),
        "real_kg_subgraphs": {},
    }
    u64 = out["deterministic_unit_test"]["fp64"]
    print(
        f"  [B1 UnitTest FP64] alpha=eta: EMA_dz2={u64['matched_alpha_eq_eta_active_src0']['ema_max_abs_delta_z2']:.2e}, "
        f"ODE_err={u64['matched_alpha_eq_eta_active_src0']['ode_vs_theory_max_abs_err']:.2e}, "
        f"NonSrc={u64['matched_alpha_eq_eta_active_src0']['ode_non_src_max_abs_resp']:.5f} | "
        f"alpha=0.35 ODE_err={u64['mismatched_alpha_035_active_src0']['ode_vs_theory_max_abs_err']:.2e} | "
        f"SubThr(v<0) ReLU={u64['subthreshold_src5_relu_vs_linear']['ode_non_src_max_abs_resp']:.2e} vs Linear={u64['subthreshold_src5_relu_vs_linear']['linear_non_src_max_abs_resp']:.5f}",
        flush=True,
    )

    for name in cfg_b1["datasets"]:
        ds = load_kg_dataset(name)
        N, M = ds["N"], ds["M"]
        train, valid, test = ds["train"], ds["valid"], ds["test"]
        known_val = build_filter_known(train, valid, [])
        bs = 256 if N <= 20000 else 128

        m = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(train, seed=42, consolidate_pc=True)
        ent_deg_np = m.ent_deg_w.cpu().numpy()

        rng_q = np.random.default_rng(cfg_b1["seed"])
        val_sub_q = [valid[int(i)] for i in sorted(rng_q.choice(len(valid), min(cfg_b1["n_val_queries"], len(valid)), replace=False))]
        test_sub_q = [test[int(i)] for i in sorted(rng_q.choice(len(test), min(cfg_b1["n_test_queries"], len(test)), replace=False))]

        sub_val = _build_query_subgraphs_and_drives(m, val_sub_q, k_attractor=cfg_b1["k_attractor"], batch_size=bs)
        val_sel = _select_b1_val_hyperparams(
            sub_val,
            val_sub_q,
            known_val,
            N,
            eta=cfg_b1["eta"],
            alpha_grid=cfg_b1["val_alpha_grid"],
            eps_grid=cfg_b1["val_eps_halving_grid"],
            target_same_mask=cfg_b1["val_target_same_mask_rate"],
            noise_std=cfg_b1["stream_noise_std"],
            t1=cfg_b1["pulse_t1"],
            t2=cfg_b1["pulse_t2"],
            seed=cfg_b1["seed"],
        )
        eps_use = float(val_sel["chosen_eps"])
        alpha_val = float(val_sel["val_best_alpha"])
        sub_test = _build_query_subgraphs_and_drives(m, test_sub_q, k_attractor=cfg_b1["k_attractor"], batch_size=bs)

        ds_res: Dict[str, Any] = {
            "dataset_sha256": _dataset_sha256(ds),
            "N": N,
            "M": M,
            "val_selection": val_sel,
            "conditions": {},
        }
        conds = [
            ("fixed_gate_alpha_eq_eta_fp64", cfg_b1["eta"], torch.float64, False),
            ("fixed_gate_alpha_eq_eta_fp32", cfg_b1["eta"], torch.float32, False),
            ("fixed_gate_alpha_val_fp64", alpha_val, torch.float64, False),
            ("free_ach_gate_alpha_eq_eta_fp32", cfg_b1["eta"], torch.float32, True),
        ]
        for cname, a_use, dt_t, free_g in conds:
            r_c = _eval_b1_double_pulse_on_subgraphs(
                sub_test,
                ent_deg_np,
                eta=cfg_b1["eta"],
                alpha=a_use,
                eps=eps_use,
                noise_std=cfg_b1["stream_noise_std"],
                t1=cfg_b1["pulse_t1"],
                t2=cfg_b1["pulse_t2"],
                horizon_after_t2=cfg_b1["horizon_after_t2"],
                seed=cfg_b1["seed"],
                dtype_torch=dt_t,
                free_ach_gate=free_g,
                cfg=m.cls_cfg,
            )
            ds_res["conditions"][cname] = r_c

        c64 = ds_res["conditions"]["fixed_gate_alpha_eq_eta_fp64"]
        c32 = ds_res["conditions"]["fixed_gate_alpha_eq_eta_fp32"]
        mp = c64["mask_preserved_subset"]
        sp = c64["structure_specificity_and_lesion_rescue"]
        print(
            f"  [B1 {name:9s}] alpha_val={alpha_val:.2f} eps={eps_use:.4f} | SemW_q={100*c64['frac_queries_with_nonzero_semantic_W']:.1f}% "
            f"MaskPres={c64['mask_preserved_pct']:.1f}% | FP64 EMA_dz2={mp.get('ema_max_abs_delta_z2', 0):.2e} "
            f"ODE_err={mp.get('max_abs_err', 0):.2e} (FP32={c32['mask_preserved_subset'].get('max_abs_err', 0):.2e}) "
            f"SignAg={mp.get('sign_agreement_pct', 0):.1f}%",
            flush=True,
        )
        if sp.get("n_matched_pairs", 0) > 0:
            ba = sp["by_arm"]
            print(
                f"     Matched(n={sp['n_matched_pairs']}): Intact(nbr={ba['intact_coupled']['mean_nbr_resp']:+.6f}, non={ba['intact_coupled']['mean_non_nbr_resp']:+.6f}) | "
                f"InhOnly(nbr={ba['inhibition_only']['mean_nbr_resp']:+.6f}) | Unc(nbr={ba['uncoupled_leaky']['mean_nbr_resp']:+.2e}) | "
                f"Shuf(nbr={ba['topology_shuffled']['mean_nbr_resp']:+.6f}) | RescuedErr={sp['rescued_vs_intact_max_diff']:.2e}",
                flush=True,
            )
        out["real_kg_subgraphs"][name] = ds_res
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out["metadata"]["wall_sec"] = round(time.perf_counter() - t0, 2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / "section_B1_double_pulse.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  -> Saved {fp} ({out['metadata']['wall_sec']}s)", flush=True)
    return out


# ==============================================================================
# SECTION A1: Direct Copy / Val-Tuned Linear Merge / Exact Merge / Clean-Donor Transplant
# ==============================================================================
@torch.no_grad()
def _eval_full_and_cont_per_query(
    m: HPRCLSDynamics,
    queries: Sequence[Triple],
    all_true: Mapping[Tuple[int, int], Set[int]],
    *,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Evaluate BOTH Full 7-channel ODE MRR AND Continuous-only (ch 3,4,5) MRR, returning per-query RR arrays."""
    if not queries:
        return {"n": 0, "full_mrr": 0.0, "cont_mrr": 0.0, "full_rr": np.zeros(0, dtype=np.float64), "cont_rr": np.zeros(0, dtype=np.float64), "rel_ids": np.zeros(0, dtype=np.int64), "head_ids": np.zeros(0, dtype=np.int64)}
    dev = m.device
    N = m.N
    q_arr = np.ascontiguousarray(queries, dtype=np.int32)
    Q = len(q_arr)
    rr_full = np.zeros(Q, dtype=np.float64)
    rr_cont = np.zeros(Q, dtype=np.float64)

    def _scores_to_rr(sc: torch.Tensor, s0: int, s1: int) -> np.ndarray:
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        tgt = torch.from_numpy(q_arr[s0:s1, 2]).to(dev, dtype=torch.int64)
        qhd = torch.from_numpy(q_arr[s0:s1, 0]).to(dev, dtype=torch.int64)
        sc = sc.clone()
        sc[bi, qhd] = -1e9
        ts = sc[bi, tgt].clone()
        for j in range(B):
            kn = all_true.get((int(q_arr[s0 + j, 0]), int(q_arr[s0 + j, 1])))
            if kn:
                t_j = int(q_arr[s0 + j, 2])
                mids = [int(x) for x in kn if int(x) != t_j and int(x) < N]
                if mids:
                    sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
        sc[bi, tgt] = ts
        gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
        eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
        return (1.0 / (1.0 + gt + 0.5 * eq)).cpu().numpy()

    for s0 in range(0, Q, batch_size):
        s1 = min(Q, s0 + batch_size)
        hb = torch.from_numpy(q_arr[s0:s1, 0]).to(dev)
        rb = torch.from_numpy(q_arr[s0:s1, 1]).to(dev)
        v_full, _, _ = m.relax_cortical_attractor_gpu(hb, rb, noise_std=0.0)
        rr_full[s0:s1] = _scores_to_rr(v_full, s0, s1)

        chans = m.compute_dendritic_drives_gpu(hb, rb)
        W = m.W_pc[rb.to(torch.int64)]
        sc_c = torch.zeros_like(chans[0])
        for idx_c in (3, 4, 5):
            sc_c.addcmul_(chans[idx_c], W[:, idx_c : idx_c + 1])
        rr_cont[s0:s1] = _scores_to_rr(sc_c, s0, s1)

    return {
        "n": Q,
        "full_mrr": float(rr_full.mean()),
        "cont_mrr": float(rr_cont.mean()),
        "full_rr": rr_full,
        "cont_rr": rr_cont,
        "rel_ids": q_arr[:, 1].astype(np.int64),
        "head_ids": q_arr[:, 0].astype(np.int64),
    }


def _macro_by_rel(rr: np.ndarray, rel_ids: np.ndarray) -> float:
    if len(rr) == 0:
        return 0.0
    vals = [float(rr[rel_ids == r].mean()) for r in np.unique(rel_ids)]
    return float(np.mean(vals)) if vals else 0.0


def _fast_vars_bytes(m: HPRCLSDynamics) -> int:
    tot = 0
    for t in (m.T_fast, m.mu_tail_fast, m.role_spec_fast, m.hom_fast):
        if t is not None:
            tot += int(t.numel() * t.element_size())
    return tot


def _erase_novel_edges_strict(m: HPRCLSDynamics, novel_edges: Sequence[Triple], expected_base_set: Set[Triple]) -> None:
    """Erase ALL novel-relation raw triples (forward + inverse index rebuild + wake caches) & assert exact graph."""
    for h_e, r_e, t_e in novel_edges:
        m.ca3.stream_delete(int(h_e), int(r_e), int(t_e))
    m.ca3.sync_gpu()
    m._recent_wake_edges = []
    m._recent_wake_surprises = []
    assert m.ca3._triples_set == expected_base_set, (
        f"Active graph mismatch after erasure! got={len(m.ca3._triples_set)} expected={len(expected_base_set)}"
    )
    # Also assert zero novel relations remain in GPU extended edge tensor (forward r AND inverse r+M)!
    novel_rels = {int(r) for _, r, _ in novel_edges}
    ext_rels = set(m.ca3.d_triples_ext[:, 1].cpu().tolist()) if m.ca3.d_triples_ext is not None else set()
    M = m.M
    for r in novel_rels:
        assert r not in ext_rels and (r + M) not in ext_rels, f"Residual novel relation {r} found in d_triples_ext!"


def _run_a1_single_split(
    name: str,
    N: int,
    M: int,
    train: Sequence[Triple],
    valid: Sequence[Triple],
    test: Sequence[Triple],
    novel_rels: Sequence[int],
    rel_tr_counts: Mapping[int, int],
    *,
    seed: int,
    alpha_grid: Sequence[float],
    batch_size: int,
    run_derangement: bool = True,
) -> Dict[str, Any]:
    """Execute ALL 8 A1 arms + strict clean-donor transplant on ONE pre-frozen split (zero test peeking!)."""
    novel_set = set(int(r) for r in novel_rels)
    base_train = [e for e in train if e[1] not in novel_set]
    novel_train = [e for e in train if e[1] in novel_set]
    seen_base = _active_non_selfloop_entities(base_train)
    # Keep ONLY novel training edges on seen base entities so Wake does not alter entity vocabulary
    novel_wake = [e for e in novel_train if e[0] in seen_base and e[2] in seen_base]
    base_set = set(base_train)

    val_novel = [e for e in valid if e[1] in novel_set and e[0] in seen_base and e[2] in seen_base]
    val_old = [e for e in valid if e[1] not in novel_set and e[0] in seen_base and e[2] in seen_base]
    test_novel = [e for e in test if e[1] in novel_set and e[0] in seen_base and e[2] in seen_base]
    test_old = [e for e in test if e[1] not in novel_set and e[0] in seen_base and e[2] in seen_base]
    rng_sub = np.random.default_rng(seed + 909)
    if len(val_old) > 1000:
        val_old = [val_old[int(i)] for i in sorted(rng_sub.choice(len(val_old), 1000, replace=False))]
    if len(test_old) > 1500:
        test_old = [test_old[int(i)] for i in sorted(rng_sub.choice(len(test_old), 1500, replace=False))]

    known_val = build_filter_known(train, valid, [])
    known_test = build_filter_known(train, valid, test)

    # 1. Fit clean base model m_t0 (NEVER sees a single novel-relation edge!)
    m_t0 = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(base_train, seed=seed, consolidate_pc=True)
    assert m_t0.ca3._triples_set == base_set
    for r in novel_set:
        assert float(m_t0.T_slow[r].norm().item()) == 0.0
        assert float(m_t0.T_slow[r + M].norm().item()) == 0.0

    # 2. Wake ingest novel edges -> identical Wake checkpoint m_wake for ALL arms!
    m_wake = copy.deepcopy(m_t0)
    m_wake.wake_ingest(N, novel_wake, [], seed=seed)

    # Audit derived-cache drift between clean m_t0 and post-Wake m_wake BEFORE erasure!
    phi_drift_wake = float((m_wake.Phi_grid - m_t0.Phi_grid).norm().item() / max(1e-12, float(m_t0.Phi_grid.norm().item())))
    sr_drift_wake = float((m_wake.Phi_sr - m_t0.Phi_sr).norm().item() / max(1e-12, float(m_t0.Phi_sr.norm().item())))
    psi_drift_wake = (
        float((m_wake.Psi_role.to(torch.float32) - m_t0.Psi_role.to(torch.float32)).norm().item()
              / max(1e-12, float(m_t0.Psi_role.to(torch.float32).norm().item())))
        if (m_wake.Psi_role is not None and m_t0.Psi_role is not None) else 0.0
    )
    tslow_drift_wake = float((m_wake.T_slow - m_t0.T_slow).norm().item() / max(1e-12, float(m_t0.T_slow.norm().item())))

    # Evaluate Wake Upper Bound (before erasure, fast active) on test
    ev_wake_nov = _eval_full_and_cont_per_query(m_wake, test_novel, known_test, batch_size=batch_size)
    ev_wake_old = _eval_full_and_cont_per_query(m_wake, test_old, known_test, batch_size=batch_size)

    # 3. Create strictly erased checkpoint m_erased (ZERO novel edges in CA3 or wake buffers!)
    m_erased = copy.deepcopy(m_wake)
    _erase_novel_edges_strict(m_erased, novel_wake, base_set)

    # Written-relation mask (ONLY relations that actually received Wake fast updates!)
    ext_novel = [int(r) for r in novel_set] + [int(r) + M for r in novel_set]
    wmask_novel = torch.zeros(m_erased.K, dtype=torch.bool, device=m_erased.device)
    wmask_novel[torch.tensor(ext_novel, dtype=torch.int64, device=m_erased.device)] = True

    # Snapshot pre-sleep fast/slow tensors for exact-merge diagnostic
    T_slow_pre = m_erased.T_slow.clone()
    T_fast_pre = m_erased.T_fast.clone()
    hom_fast_pre = m_erased.hom_fast.clone()
    mu_fast_pre = m_erased.mu_tail_fast.clone()
    sp_fast_pre = m_erased.role_spec_fast.clone()

    # 4. Select best linear-merge alpha STRICTLY on VALIDATION queries (zero test peeking!)
    val_alpha_grid_res: Dict[str, Dict[str, float]] = {}
    best_alpha = 0.15
    best_val_hm = -1.0
    for a in alpha_grid:
        ma = copy.deepcopy(m_erased)
        apply_pure_fast_merge(ma, alpha=float(a), written_rel_ext_mask=wmask_novel, mode="linear_merge")
        ev_vn = _eval_full_and_cont_per_query(ma, val_novel, known_val, batch_size=batch_size)
        ev_vo = _eval_full_and_cont_per_query(ma, val_old, known_val, batch_size=batch_size)
        hm_v = _hmean(ev_vo["full_mrr"], ev_vn["full_mrr"]) if len(val_novel) > 0 else ev_vo["full_mrr"]
        val_alpha_grid_res[f"{a:.2f}"] = {
            "val_novel_mrr": round(ev_vn["full_mrr"], 5),
            "val_old_mrr": round(ev_vo["full_mrr"], 5),
            "val_hm": round(hm_v, 5),
        }
        if hm_v > best_val_hm:
            best_val_hm = hm_v
            best_alpha = float(a)
        del ma

    arms_out: Dict[str, Any] = {}
    per_q_rr: Dict[str, Dict[str, np.ndarray]] = {}

    def _record_arm(arm_name: str, model_eval: HPRCLSDynamics, cost_sec: float, category: str, extra: Optional[Dict[str, Any]] = None) -> None:
        # Strictly verify fast readout is disabled post-sleep on EVERY consolidation arm!
        if arm_name != "wake_before_erasure_upper":
            assert float(model_eval.T_fast.norm().item()) == 0.0, f"Fast trace not zeroed on {arm_name}!"
        ev_n = _eval_full_and_cont_per_query(model_eval, test_novel, known_test, batch_size=batch_size)
        ev_o = _eval_full_and_cont_per_query(model_eval, test_old, known_test, batch_size=batch_size)
        hm_f = _hmean(ev_o["full_mrr"], ev_n["full_mrr"])
        entry: Dict[str, Any] = {
            "category": category,
            "novel_full_mrr": round(ev_n["full_mrr"], 5),
            "novel_cont_mrr": round(ev_n["cont_mrr"], 5),
            "novel_rel_macro_mrr": round(_macro_by_rel(ev_n["full_rr"], ev_n["rel_ids"]), 5),
            "base_old_full_mrr": round(ev_o["full_mrr"], 5),
            "hm_old_novel": round(hm_f, 5),
            "adapt_sec": round(float(cost_sec), 5),
            "fast_state_bytes": _fast_vars_bytes(model_eval),
        }
        if extra:
            entry.update(extra)
        arms_out[arm_name] = entry
        per_q_rr[arm_name] = {"novel_rr": ev_n["full_rr"], "old_rr": ev_o["full_rr"], "novel_heads": ev_n["head_ids"], "novel_rels": ev_n["rel_ids"]}

    # Record Wake Upper Bound
    arms_out["wake_before_erasure_upper"] = {
        "category": "reference",
        "novel_full_mrr": round(ev_wake_nov["full_mrr"], 5),
        "novel_cont_mrr": round(ev_wake_nov["cont_mrr"], 5),
        "novel_rel_macro_mrr": round(_macro_by_rel(ev_wake_nov["full_rr"], ev_wake_nov["rel_ids"]), 5),
        "base_old_full_mrr": round(ev_wake_old["full_mrr"], 5),
        "hm_old_novel": round(_hmean(ev_wake_old["full_mrr"], ev_wake_nov["full_mrr"]), 5),
        "adapt_sec": 0.0,
        "fast_state_bytes": _fast_vars_bytes(m_wake),
    }

    # --- CHEAP FROZEN-MAP MERGE ARMS (actual low-cost replacements!) ---
    m_dc = copy.deepcopy(m_erased)
    inf_dc = apply_pure_fast_merge(m_dc, alpha=1.0, written_rel_ext_mask=wmask_novel, mode="direct_copy")
    _record_arm("cheap_direct_copy", m_dc, inf_dc["merge_sec"], "cheap_frozen_map_merge", {"alpha": 1.0})
    del m_dc

    m_lm = copy.deepcopy(m_erased)
    inf_lm = apply_pure_fast_merge(m_lm, alpha=best_alpha, written_rel_ext_mask=wmask_novel, mode="linear_merge")
    _record_arm("cheap_linear_merge_val", m_lm, inf_lm["merge_sec"], "cheap_frozen_map_merge", {"val_chosen_alpha": best_alpha})
    del m_lm

    m_co = copy.deepcopy(m_erased)
    inf_co = apply_pure_fast_merge(m_co, alpha=float(m_erased.cls_cfg.fast_consolidation_transfer), written_rel_ext_mask=wmask_novel, mode="linear_merge")
    assert inf_co["n_supervised_edges"] == 0
    _record_arm("capture_only_frozen_map", m_co, inf_co["merge_sec"], "cheap_frozen_map_merge", {"alpha": float(m_erased.cls_cfg.fast_consolidation_transfer), "n_supervised_edges": 0})
    del m_co

    # --- STRICT CLEAN-DONOR TRANSPLANT ARMS (from untouched PRE-Wake m_t0, ONLY 4 fast vars!) ---
    common_old = sorted(seen_base)
    t_tr0 = time.perf_counter()
    m_cd_raw, drift_raw = strict_clean_donor_transplant(
        m_t0, m_wake, list(novel_set), alpha=best_alpha, align_procrustes=False, common_old_entities=common_old
    )
    _record_arm("clean_donor_transplant_unaligned", m_cd_raw, time.perf_counter() - t_tr0, "strict_clean_donor_transplant", {"alpha": best_alpha, **drift_raw})
    del m_cd_raw

    t_tr1 = time.perf_counter()
    m_cd_al, drift_al = strict_clean_donor_transplant(
        m_t0, m_wake, list(novel_set), alpha=best_alpha, align_procrustes=True, common_old_entities=common_old
    )
    _record_arm("clean_donor_transplant_procrustes", m_cd_al, time.perf_counter() - t_tr1, "strict_clean_donor_transplant", {"alpha": best_alpha, **drift_al})
    del m_cd_al

    # --- FULL DYNAMICS & SHARED POST-SLEEP MAP MECHANISM DIAGNOSTICS ---
    m_zero = copy.deepcopy(m_erased)
    zero_all_fast_traces(m_zero)
    s_zero = m_zero.sleep_consolidate(seed=seed)
    disable_fast_readout_post_sleep(m_zero)
    _record_arm("no_transfer_zeroed", m_zero, s_zero["sleep_sec"], "shared_post_sleep_map")

    m_rep = copy.deepcopy(m_erased)
    s_rep = m_rep.sleep_consolidate(seed=seed, use_fast_trace=False)
    disable_fast_readout_post_sleep(m_rep)
    _record_arm("replay_only", m_rep, s_rep["sleep_sec"], "shared_post_sleep_map", {"fast_trace_used": s_rep["fast_trace_used"]})
    del m_rep

    m_full = copy.deepcopy(m_erased)
    s_full = m_full.sleep_consolidate(seed=seed)
    disable_fast_readout_post_sleep(m_full)
    phi_post_drift = float((m_full.Phi_grid - m_erased.Phi_grid).norm().item() / max(1e-12, float(m_erased.Phi_grid.norm().item())))
    _record_arm(
        "full_dynamics",
        m_full,
        s_full["sleep_sec"],
        "full_dynamics",
        {
            "n_total_supervised_edges": s_full["n_total_supervised_edges"],
            "post_sleep_phi_grid_rel_shift": round(phi_post_drift, 6),
        },
    )

    # Exact Merge Diagnostic on SHARED post-sleep map (from m_zero!) -> verify exact tensor parity on novel relations!
    t_ex0 = time.perf_counter()
    m_exact = apply_exact_merge_on_shared_post_sleep_map(
        m_zero,
        T_slow_pre=T_slow_pre,
        T_fast_pre=T_fast_pre,
        hom_fast_pre=hom_fast_pre,
        mu_fast_pre=mu_fast_pre,
        sp_fast_pre=sp_fast_pre,
        unreplayed_ext_mask=wmask_novel,
        cap_frac=float(m_erased.cls_cfg.fast_consolidation_transfer),
    )
    t_ex_sec = time.perf_counter() - t_ex0
    ext_t = torch.tensor(ext_novel, dtype=torch.int64, device=m_full.device)
    max_T_diff = float((m_exact.T_slow[ext_t] - m_full.T_slow[ext_t]).abs().max().item())
    max_mu_diff = float((m_exact.mu_tail_slow[ext_t] - m_full.mu_tail_slow[ext_t]).abs().max().item())
    max_hom_diff = float((m_exact.hom_slow[ext_t] - m_full.hom_slow[ext_t]).abs().max().item())
    max_sp_diff = float((m_exact.role_spec_slow[ext_t] - m_full.role_spec_slow[ext_t]).abs().max().item())
    _record_arm(
        "exact_merge_shared_map",
        m_exact,
        t_ex_sec,
        "shared_post_sleep_map",
        {
            "max_abs_T_diff_vs_full_novel": max_T_diff,
            "max_abs_mu_diff_vs_full_novel": max_mu_diff,
            "max_abs_hom_diff_vs_full_novel": max_hom_diff,
            "max_abs_sp_diff_vs_full_novel": max_sp_diff,
        },
    )
    del m_exact, m_zero

    # Stratified Derangement (Mismatch) & Rescue from IDENTICAL checkpoint!
    if run_derangement and len(novel_set) >= 2:
        rng_d = np.random.default_rng(seed + 777)
        derang_map = frequency_stratified_derangement(list(novel_set), rel_tr_counts, rng_d)
        m_mis = copy.deepcopy(m_erased)
        permute_fast_traces_jointly(m_mis, derang_map)
        s_mis = m_mis.sleep_consolidate(seed=seed)
        disable_fast_readout_post_sleep(m_mis)
        _record_arm("mismatch_derangement", m_mis, s_mis["sleep_sec"], "causal_lesion_rescue", {"n_deranged_rels": len(derang_map)})
        del m_mis

        # Rescue: restore original unpermuted mapping from exact same m_erased checkpoint!
        m_res = copy.deepcopy(m_erased)
        s_res = m_res.sleep_consolidate(seed=seed)
        disable_fast_readout_post_sleep(m_res)
        rescue_T_err = float((m_res.T_slow - m_full.T_slow).abs().max().item())
        _record_arm("rescued_from_checkpoint", m_res, s_res["sleep_sec"], "causal_lesion_rescue", {"rescue_max_T_diff_vs_full": rescue_T_err})
        del m_res

    del m_full, m_erased, m_wake, m_t0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rels_with_test = sorted({int(r) for _, r, _ in test_novel})
    return {
        "seed": int(seed),
        "novel_rels": sorted(int(r) for r in novel_set),
        "n_novel_rels": len(novel_set),
        "n_novel_rels_with_test_q": len(rels_with_test),
        "test_rel_coverage": round(len(rels_with_test) / float(max(1, len(novel_set))), 4),
        "n_novel_wake_edges": len(novel_wake),
        "n_val_novel_q": len(val_novel),
        "n_test_novel_q": len(test_novel),
        "n_test_old_q": len(test_old),
        "wake_derived_cache_audit": {
            "phi_grid_rel_drift": round(phi_drift_wake, 6),
            "phi_sr_rel_drift": round(sr_drift_wake, 6),
            "psi_role_rel_drift": round(psi_drift_wake, 6),
            "t_slow_rel_drift": round(tslow_drift_wake, 6),
        },
        "val_alpha_sweep": val_alpha_grid_res,
        "val_best_alpha": best_alpha,
        "arms": arms_out,
        "_per_q": per_q_rr,
    }


def _aggregate_a1_splits(splits: List[Dict[str, Any]], practical_margin: float) -> Dict[str, Any]:
    """Aggregate multi-split A1 results (seed-equal paired CIs + primary comparison verdict)."""
    arm_names = list(splits[0]["arms"].keys())
    valid_splits = [sp for sp in splits if sp["n_test_novel_q"] > 0]
    summary_arms: Dict[str, Any] = {}
    for an in arm_names:
        nov_l = [sp["arms"][an]["novel_full_mrr"] for sp in valid_splits if an in sp["arms"]]
        old_l = [sp["arms"][an]["base_old_full_mrr"] for sp in valid_splits if an in sp["arms"]]
        hm_l = [sp["arms"][an]["hm_old_novel"] for sp in valid_splits if an in sp["arms"]]
        mac_l = [sp["arms"][an]["novel_rel_macro_mrr"] for sp in valid_splits if an in sp["arms"]]
        sec_l = [sp["arms"][an]["adapt_sec"] for sp in valid_splits if an in sp["arms"]]
        if not nov_l:
            continue
        summary_arms[an] = {
            "category": valid_splits[0]["arms"][an]["category"],
            "novel_full_mrr": paired_t_ci95(nov_l),
            "novel_rel_macro_mrr": paired_t_ci95(mac_l),
            "base_old_full_mrr": paired_t_ci95(old_l),
            "hm_old_novel": paired_t_ci95(hm_l),
            "mean_adapt_sec": round(float(np.mean(sec_l)), 5),
        }

    # Primary & key paired comparisons across splits
    comps: Dict[str, Any] = {}
    for cmp_name, arm_a, arm_b in (
        ("full_minus_val_cheap_linear_merge", "full_dynamics", "cheap_linear_merge_val"),
        ("full_minus_cheap_direct_copy", "full_dynamics", "cheap_direct_copy"),
        ("full_minus_exact_merge_shared_map", "full_dynamics", "exact_merge_shared_map"),
        ("full_minus_clean_donor_unaligned", "full_dynamics", "clean_donor_transplant_unaligned"),
        ("full_minus_clean_donor_procrustes", "full_dynamics", "clean_donor_transplant_procrustes"),
        ("full_minus_no_transfer_zeroed", "full_dynamics", "no_transfer_zeroed"),
        ("full_minus_mismatch_derangement", "full_dynamics", "mismatch_derangement"),
    ):
        d_hm = [
            sp["arms"][arm_a]["hm_old_novel"] - sp["arms"][arm_b]["hm_old_novel"]
            for sp in valid_splits
            if arm_a in sp["arms"] and arm_b in sp["arms"]
        ]
        d_nov = [
            sp["arms"][arm_a]["novel_full_mrr"] - sp["arms"][arm_b]["novel_full_mrr"]
            for sp in valid_splits
            if arm_a in sp["arms"] and arm_b in sp["arms"]
        ]
        if d_hm:
            ci_hm = paired_t_ci95(d_hm)
            ci_nv = paired_t_ci95(d_nov)
            comps[cmp_name] = {
                "per_split_delta_hm": [round(x, 5) for x in d_hm],
                "delta_hm": ci_hm,
                "delta_novel_mrr": ci_nv,
            }

    prim = comps.get("full_minus_val_cheap_linear_merge", {}).get("delta_hm", {"ci95_lo": 0.0, "ci95_hi": 0.0})
    mis_ok = True
    if "full_minus_mismatch_derangement" in comps:
        mis_ok = comps["full_minus_mismatch_derangement"]["delta_novel_mrr"]["mean"] > 0.0
    verdict = classify_verdict(
        prim["ci95_lo"], prim["ci95_hi"], practical_margin=practical_margin, lesion_and_rescue_passed=mis_ok
    )

    # Strip large per-query numpy arrays before JSON serialization
    clean_splits = [{k: v for k, v in sp.items() if k != "_per_q"} for sp in splits]
    return {
        "n_splits_total": len(splits),
        "n_splits_with_test_q": len(valid_splits),
        "summary_by_arm": summary_arms,
        "paired_comparisons": comps,
        "primary_verdict_vs_val_linear_merge": verdict,
        "per_split": clean_splits,
    }


def run_section_A1() -> Dict[str, Any]:
    print("\n================ SECTION A1: DIRECT COPY / VAL LINEAR MERGE / CLEAN-DONOR TRANSPLANT ================", flush=True)
    t0 = time.perf_counter()
    cfg_a1 = PREREG_CONFIG["A1"]
    out: Dict[str, Any] = {"metadata": _base_metadata("A1"), "datasets": {}}

    # 1. FB15K-237: 5 train/valid-frozen novel-relation splits (ZERO test-set filtering!)
    ds_fb = load_kg_dataset("FB15K-237")
    N_fb, M_fb = ds_fb["N"], ds_fb["M"]
    tr_fb, va_fb, te_fb = ds_fb["train"], ds_fb["valid"], ds_fb["test"]
    cnt_tr_fb: Dict[int, int] = defaultdict(int)
    cnt_va_fb: Dict[int, int] = defaultdict(int)
    for _, r, _ in tr_fb:
        cnt_tr_fb[r] += 1
    for _, r, _ in va_fb:
        cnt_va_fb[r] += 1
    elig_fb = sorted(
        r for r in range(M_fb)
        if cnt_tr_fb[r] >= cfg_a1["fb15k_min_train_per_rel"] and cnt_va_fb[r] >= cfg_a1["fb15k_min_valid_per_rel"]
    )
    k_hold_fb = max(2, int(round(cfg_a1["fb15k_hold_frac"] * len(elig_fb))))
    fb_splits = []
    for sd in cfg_a1["seeds"]:
        rng_s = np.random.default_rng(sd + 1000)
        nov_r = sorted(int(x) for x in rng_s.choice(elig_fb, size=k_hold_fb, replace=False))
        sp = _run_a1_single_split(
            "FB15K-237", N_fb, M_fb, tr_fb, va_fb, te_fb, nov_r, cnt_tr_fb,
            seed=sd, alpha_grid=cfg_a1["alpha_grid"], batch_size=256, run_derangement=True,
        )
        fb_splits.append(sp)
        a = sp["arms"]
        print(
            f"  [A1 FB15K-237 s={sd} alpha*={sp['val_best_alpha']:.2f}] "
            f"Full={a['full_dynamics']['novel_full_mrr']:.4f}(HM={a['full_dynamics']['hm_old_novel']:.4f}) | "
            f"ExactShared={a['exact_merge_shared_map']['novel_full_mrr']:.4f}(dT={a['exact_merge_shared_map']['max_abs_T_diff_vs_full_novel']:.2e}) | "
            f"CheapLin={a['cheap_linear_merge_val']['novel_full_mrr']:.4f}(HM={a['cheap_linear_merge_val']['hm_old_novel']:.4f}) | "
            f"DirCopy={a['cheap_direct_copy']['novel_full_mrr']:.4f} | "
            f"CleanDonor(raw/proc)={a['clean_donor_transplant_unaligned']['novel_full_mrr']:.4f}/{a['clean_donor_transplant_procrustes']['novel_full_mrr']:.4f} | "
            f"Zero={a['no_transfer_zeroed']['novel_full_mrr']:.4f} | Mismatch={a['mismatch_derangement']['novel_full_mrr']:.4f}",
            flush=True,
        )
    fb_agg = _aggregate_a1_splits(fb_splits, cfg_a1["practical_margin"])
    out["datasets"]["FB15K-237"] = {
        "dataset_sha256": _dataset_sha256(ds_fb),
        "N": N_fb,
        "M": M_fb,
        "n_eligible_rels_from_train_val": len(elig_fb),
        "k_held_out_per_seed": k_hold_fb,
        "val_frozen_5seed_splits": fb_agg,
    }
    print(
        f"  ==> [A1 FB15K-237 5-Seed Verdict]: {fb_agg['primary_verdict_vs_val_linear_merge']} | "
        f"Full-CheapLin dHM={fb_agg['paired_comparisons']['full_minus_val_cheap_linear_merge']['delta_hm']} | "
        f"Full-ExactShared dHM={fb_agg['paired_comparisons']['full_minus_exact_merge_shared_map']['delta_hm']}",
        flush=True,
    )

    # 2. WN18RR:
    #    (a) Full individual-relation enumeration across ALL train/valid-eligible relations (ZERO test filtering!)
    #    (b) 5 train/valid-frozen relation-pair splits (enabling frequency-stratified derangement + rescue!)
    ds_wn = load_kg_dataset("WN18RR")
    N_wn, M_wn = ds_wn["N"], ds_wn["M"]
    tr_wn, va_wn, te_wn = ds_wn["train"], ds_wn["valid"], ds_wn["test"]
    cnt_tr_wn: Dict[int, int] = defaultdict(int)
    cnt_va_wn: Dict[int, int] = defaultdict(int)
    for _, r, _ in tr_wn:
        cnt_tr_wn[r] += 1
    for _, r, _ in va_wn:
        cnt_va_wn[r] += 1
    elig_wn = sorted(
        r for r in range(M_wn)
        if cnt_tr_wn[r] >= cfg_a1["wn18rr_min_train_per_rel"] and cnt_va_wn[r] >= cfg_a1["wn18rr_min_valid_per_rel"]
    )

    wn_indiv_splits = []
    for r_id in elig_wn:
        sp = _run_a1_single_split(
            "WN18RR", N_wn, M_wn, tr_wn, va_wn, te_wn, [r_id], cnt_tr_wn,
            seed=42, alpha_grid=cfg_a1["alpha_grid"], batch_size=128, run_derangement=False,
        )
        wn_indiv_splits.append(sp)
        a = sp["arms"]
        print(
            f"  [A1 WN18RR Indiv r={r_id:2d} tr={cnt_tr_wn[r_id]:5d} teQ={sp['n_test_novel_q']:4d} alpha*={sp['val_best_alpha']:.2f}] "
            f"Full={a['full_dynamics']['novel_full_mrr']:.4f} | ExactSh={a['exact_merge_shared_map']['novel_full_mrr']:.4f} | "
            f"CheapLin={a['cheap_linear_merge_val']['novel_full_mrr']:.4f} | DirCopy={a['cheap_direct_copy']['novel_full_mrr']:.4f} | "
            f"CleanDonor={a['clean_donor_transplant_unaligned']['novel_full_mrr']:.4f} | Zero={a['no_transfer_zeroed']['novel_full_mrr']:.4f}",
            flush=True,
        )
    wn_indiv_agg = _aggregate_a1_splits(wn_indiv_splits, cfg_a1["practical_margin"])

    wn_pair_splits = []
    for sd in cfg_a1["seeds"]:
        rng_w = np.random.default_rng(sd + 2000)
        pair_r = sorted(int(x) for x in rng_w.choice(elig_wn, size=min(2, len(elig_wn)), replace=False))
        sp = _run_a1_single_split(
            "WN18RR", N_wn, M_wn, tr_wn, va_wn, te_wn, pair_r, cnt_tr_wn,
            seed=sd, alpha_grid=cfg_a1["alpha_grid"], batch_size=128, run_derangement=True,
        )
        wn_pair_splits.append(sp)
        a = sp["arms"]
        print(
            f"  [A1 WN18RR Pair s={sd} rels={pair_r} alpha*={sp['val_best_alpha']:.2f}] "
            f"Full={a['full_dynamics']['novel_full_mrr']:.4f}(HM={a['full_dynamics']['hm_old_novel']:.4f}) | "
            f"CheapLin={a['cheap_linear_merge_val']['novel_full_mrr']:.4f}(HM={a['cheap_linear_merge_val']['hm_old_novel']:.4f}) | "
            f"Mismatch={a['mismatch_derangement']['novel_full_mrr']:.4f} | Rescued={a['rescued_from_checkpoint']['novel_full_mrr']:.4f}",
            flush=True,
        )
    wn_pair_agg = _aggregate_a1_splits(wn_pair_splits, cfg_a1["practical_margin"])
    out["datasets"]["WN18RR"] = {
        "dataset_sha256": _dataset_sha256(ds_wn),
        "N": N_wn,
        "M": M_wn,
        "eligible_rels_from_train_val": elig_wn,
        "individual_relation_enumeration": wn_indiv_agg,
        "val_frozen_5pair_splits": wn_pair_agg,
    }
    print(
        f"  ==> [A1 WN18RR Indiv ({len(elig_wn)} rels) Verdict]: {wn_indiv_agg['primary_verdict_vs_val_linear_merge']} | "
        f"Full-CheapLin dHM={wn_indiv_agg['paired_comparisons']['full_minus_val_cheap_linear_merge']['delta_hm']}",
        flush=True,
    )

    out["metadata"]["wall_sec"] = round(time.perf_counter() - t0, 2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / "section_A1_merge_replacements.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  -> Saved {fp} ({out['metadata']['wall_sec']}s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="HPR-CLS Biological-Dynamics Irreplaceability Benchmark Suite")
    parser.add_argument(
        "--section",
        choices=["B1", "A1", "stage1", "A2", "B2B3", "C", "stage2", "all"],
        default="stage1",
    )
    args = parser.parse_args()

    if args.section in ("B1", "stage1", "all"):
        run_section_B1()
    if args.section in ("A1", "stage1", "all"):
        run_section_A1()
    if args.section in ("A2", "stage2", "all"):
        from NSR.hpr.mech_section_A2 import run_section_A2

        run_section_A2(_base_metadata)
    if args.section in ("B2B3", "stage2", "all"):
        from NSR.hpr.mech_section_B2B3 import run_section_B2B3

        run_section_B2B3(_base_metadata)
    if args.section in ("C", "stage2", "all"):
        from NSR.hpr.mech_section_C import run_section_C

        run_section_C(_base_metadata)


if __name__ == "__main__":
    main()
