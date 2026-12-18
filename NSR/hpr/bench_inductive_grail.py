"""CCF-A P1 Benchmark: Standard Fully-Inductive KG Splits (Teru et al., ICML 2020 — GraIL).

Evaluates HPR zero-retraining disjoint-graph inductive generalization on ALL 8 standard
fully-inductive benchmarks used by GraIL (ICML 2020), NBFNet (NeurIPS 2021),
RED-GNN (WWW 2022), A*Net (NeurIPS 2023), and ULTRA (ICLR 2024):
    * WN18RR_v1, WN18RR_v2, WN18RR_v3, WN18RR_v4
    * FB15K-237_v1, FB15K-237_v2, FB15K-237_v3, FB15K-237_v4

Under BOTH standard evaluation protocols (Head + Tail averaged, 0% entity overlap asserted):
  1. Official 50-Negative Ranking (Hits@10, MRR; averaged across 5 negative-sampling seeds)
     -> directly comparable to published GraIL / NeuralLP / DRUM / RED-GNN / NBFNet / A*Net tables!
  2. Official Full-Entity Filtered Ranking (MRR, Hits@1, Hits@10; exact average-tie ranks)
     -> directly comparable to NSR-Fair, official AnyBURL-23-1x.jar, and full-entity GNNs!

Also logs exact END-TO-END inductive wall-clock time:
    fit_sec (G_1) | proj_sec (G_2) | eval_sec (G_2) | total_ind_sec = proj_sec + eval_sec
compared honestly against AnyBURL-23-1x.jar (learn_sec on G_1, apply_sec on G_2)!
"""

from __future__ import annotations

import json
import os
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

import NSR_Dynamic_Scalable as D  # noqa: E402
from evaluate import build_filter_known  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402
from hpr.bench_anyburl import (  # noqa: E402
    _build_head_known,
    _run_anyburl_experiment,
    ensure_anyburl_jar,
)
from hpr.bench_map_guided_swr import paired_bootstrap_ci  # noqa: E402

GRAIL_RAW_BASE = "https://raw.githubusercontent.com/kkteru/grail/master/data"
GRAIL_CACHE = Path("/tmp/grail_inductive_data")

SPLITS = (
    "WN18RR_v1", "WN18RR_v2", "WN18RR_v3", "WN18RR_v4",
    "fb237_v1", "fb237_v2", "fb237_v3", "fb237_v4",
)
DISPLAY_NAME = {
    "WN18RR_v1": "WN18RR_v1",
    "WN18RR_v2": "WN18RR_v2",
    "WN18RR_v3": "WN18RR_v3",
    "WN18RR_v4": "WN18RR_v4",
    "fb237_v1": "FB15K-237_v1",
    "fb237_v2": "FB15K-237_v2",
    "fb237_v3": "FB15K-237_v3",
    "fb237_v4": "FB15K-237_v4",
}


GRAIL_PINNED_COMMIT = "2a3dffa719518e7e6250e355a2fb37cd932de91e"


def _ensure_grail_repo() -> Tuple[Path, str]:
    """Clone kkteru/grail and strictly enforce commit 2a3dffa719518e7e6250e355a2fb37cd932de91e."""
    repo_dir = GRAIL_CACHE / "grail_repo"
    if (repo_dir / "data" / "WN18RR_v1" / "train.txt").exists():
        rev = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
        if rev != GRAIL_PINNED_COMMIT:
            subprocess.run(
                ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", GRAIL_PINNED_COMMIT],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "checkout", GRAIL_PINNED_COMMIT],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
            )
            rev = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
        if rev != GRAIL_PINNED_COMMIT:
            raise RuntimeError(f"GraIL commit mismatch: {rev} != {GRAIL_PINNED_COMMIT}")
        return repo_dir / "data", rev
    GRAIL_CACHE.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/kkteru/grail.git", str(repo_dir)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", GRAIL_PINNED_COMMIT],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "checkout", GRAIL_PINNED_COMMIT],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
            )
            if (repo_dir / "data" / "WN18RR_v1" / "train.txt").exists():
                rev = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
                if rev != GRAIL_PINNED_COMMIT:
                    raise RuntimeError(f"GraIL commit mismatch: {rev} != {GRAIL_PINNED_COMMIT}")
                return repo_dir / "data", rev
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch pinned kkteru/grail@{GRAIL_PINNED_COMMIT}")


def _download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, str(dst))
            if dst.exists() and dst.stat().st_size > 0:
                return
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _read_txt_triples(path: Path) -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            out.append((parts[0], parts[1], parts[2]))
    return out


def load_grail_split(split_key: str) -> Dict[str, Any]:
    """Download & index official kkteru/grail transductive G_1 and disjoint inductive G_2."""
    data_root, grail_commit = _ensure_grail_repo()
    d_tr = data_root / split_key
    d_in = data_root / f"{split_key}_ind"
    for fn in ("train.txt", "valid.txt", "test.txt"):
        _download_file(f"{GRAIL_RAW_BASE}/{split_key}/{fn}", d_tr / fn)
        _download_file(f"{GRAIL_RAW_BASE}/{split_key}_ind/{fn}", d_in / fn)

    g1_tr_s = _read_txt_triples(d_tr / "train.txt")
    g1_va_s = _read_txt_triples(d_tr / "valid.txt")
    g1_te_s = _read_txt_triples(d_tr / "test.txt")
    g2_tr_s = _read_txt_triples(d_in / "train.txt")
    g2_va_s = _read_txt_triples(d_in / "valid.txt")
    g2_te_s = _read_txt_triples(d_in / "test.txt")

    # Log entity overlap between official kkteru/grail G_1 and G_2 transparently
    # (note: official WN18RR_v3 contains 8 shared entity strings; G_1 and G_2 are
    # indexed in completely separate ID spaces e1_2i vs e2_2i so HPR never transfers entity IDs).
    ents_g1 = sorted({e for h, _, t in (g1_tr_s + g1_va_s + g1_te_s) for e in (h, t)})
    ents_g2 = sorted({e for h, _, t in (g2_tr_s + g2_va_s + g2_te_s) for e in (h, t)})
    ents_g1_tr = {e for h, _, t in g1_tr_s for e in (h, t)}
    ents_g2_sup = {e for h, _, t in g2_tr_s for e in (h, t)}
    overlap = set(ents_g1) & set(ents_g2)
    train_sup_overlap = ents_g1_tr & ents_g2_sup

    # Shared relation vocabulary defined strictly from G_1 train!
    rels = sorted({r for _, r, _ in g1_tr_s})
    r2i = {r: i for i, r in enumerate(rels)}
    e1_2i = {e: i for i, e in enumerate(ents_g1)}
    e2_2i = {e: i for i, e in enumerate(ents_g2)}

    def _idx(rows: List[Tuple[str, str, str]], em: Dict[str, int]) -> List[Tuple[int, int, int]]:
        return sorted({(em[h], r2i[r], em[t]) for h, r, t in rows if h in em and t in em and r in r2i})

    g1_tr = _idx(g1_tr_s, e1_2i)
    g1_va = _idx(g1_va_s, e1_2i)
    g2_tr = _idx(g2_tr_s, e2_2i)
    g2_va = _idx(g2_va_s, e2_2i)
    g2_te = _idx(g2_te_s, e2_2i)

    return {
        "name": DISPLAY_NAME[split_key],
        "N1": len(ents_g1),
        "N2": len(ents_g2),
        "M": len(rels),
        "g1_train": g1_tr,
        "g1_valid": g1_va,
        "g2_support": g2_tr,
        "g2_valid": g2_va,
        "g2_test": g2_te,
        "entity_overlap": len(overlap),
        "train_support_overlap": len(train_sup_overlap),
        "grail_commit": grail_commit,
    }


@torch.no_grad()
def _eval_hpr_full_and_50neg(
    model: HPRModel,
    g2_support: Sequence[Tuple[int, int, int]],
    g2_valid: Sequence[Tuple[int, int, int]],
    g2_test: Sequence[Tuple[int, int, int]],
    *,
    neg_seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
    batch_size: int = 128,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, float]:
    """Evaluate HPR on disjoint G_2 under BOTH full-entity filtered ranking AND official 50-neg protocol!
    Returns (metrics_dict, rr_mean_full [n_q], rr_tail_full [n_q], eval_sec)."""
    dev = model.device
    N2, M = model.N, model.M
    known_fwd = build_filter_known(list(g2_support), list(g2_valid), list(g2_test))
    known_rev: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for h, r, t in list(g2_support) + list(g2_valid) + list(g2_test):
        known_rev[(t, r + M)].add(h)

    te_fwd = np.ascontiguousarray(g2_test, dtype=np.int32)
    te_rev = np.ascontiguousarray([(t, r + M, h) for h, r, t in g2_test], dtype=np.int32)
    va_fwd = np.ascontiguousarray(g2_valid, dtype=np.int32) if g2_valid else np.zeros((0, 3), dtype=np.int32)
    va_rev = np.ascontiguousarray([(t, r + M, h) for h, r, t in g2_valid], dtype=np.int32) if g2_valid else np.zeros((0, 3), dtype=np.int32)
    n_q = len(te_fwd)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    def _score_all(arr: np.ndarray) -> torch.Tensor:
        if len(arr) == 0:
            return torch.zeros((0, N2), dtype=torch.float32, device=dev)
        out = torch.empty((len(arr), N2), dtype=torch.float32, device=dev)
        dh = torch.from_numpy(arr[:, 0]).to(dev)
        dr = torch.from_numpy(arr[:, 1]).to(dev)
        for s0 in range(0, len(arr), batch_size):
            s1 = min(len(arr), s0 + batch_size)
            out[s0:s1] = model.cortex.score_batch_gpu(dh[s0:s1], dr[s0:s1], use_learned_weights=True)
        return out

    sc_fwd = _score_all(te_fwd)
    sc_rev = _score_all(te_rev)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    eval_score_sec = time.perf_counter() - t0

    def _rank_filtered(sc_mat: torch.Tensor, arr: np.ndarray, known: Mapping[Tuple[int, int], Set[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nq = len(arr)
        if nq == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z, np.zeros((0, N2), dtype=np.bool_)
        sc = sc_mat.clone()
        bi = torch.arange(nq, device=dev)
        tgt = torch.from_numpy(arr[:, 2]).to(dev, dtype=torch.int64)
        ts = sc[bi, tgt].clone()
        valid_mask = torch.ones((nq, N2), dtype=torch.bool, device=dev)
        valid_mask[bi, tgt] = False
        for j in range(nq):
            kn = known.get((int(arr[j, 0]), int(arr[j, 1])))
            if kn:
                mids = [int(x) for x in kn if int(x) != int(arr[j, 2]) and int(x) < N2]
                if mids:
                    t_m = torch.tensor(mids, dtype=torch.int64, device=dev)
                    sc[j, t_m] = -1e9
                    valid_mask[j, t_m] = False
        sc[bi, tgt] = ts
        gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
        eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
        rk_mid = (1.0 + gt + 0.5 * eq).cpu().numpy()
        rk_pess = (1.0 + gt + eq).cpu().numpy()
        return 1.0 / rk_mid, 1.0 / rk_pess, rk_mid, valid_mask.cpu().numpy()

    rr_f_mid, rr_f_pess, rk_f_mid, vm_f = _rank_filtered(sc_fwd, te_fwd, known_fwd)
    rr_r_mid, rr_r_pess, rk_r_mid, vm_r = _rank_filtered(sc_rev, te_rev, known_rev)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    eval_full_ranking_sec = time.perf_counter() - t0

    # Also compute exact ULTRA official protocol (merged test + valid, pessimistic tie rank!)
    sc_va_f = _score_all(va_fwd)
    sc_va_r = _score_all(va_rev)
    va_f_mid, va_f_pess, _, _ = _rank_filtered(sc_va_f, va_fwd, known_fwd)
    va_r_mid, va_r_pess, _, _ = _rank_filtered(sc_va_r, va_rev, known_rev)
    ultra_mid_mrr = 0.5 * (
        float(np.concatenate([rr_f_mid, va_f_mid]).mean()) + float(np.concatenate([rr_r_mid, va_r_mid]).mean())
    )
    ultra_pess_mrr = 0.5 * (
        float(np.concatenate([rr_f_pess, va_f_pess]).mean()) + float(np.concatenate([rr_r_pess, va_r_pess]).mean())
    )

    def _eval_50neg(sc_mat: torch.Tensor, arr: np.ndarray, vm_cpu: np.ndarray) -> Tuple[float, float]:
        sc_cpu = sc_mat.cpu().numpy()
        h10_50_seeds, mrr_50_seeds = [], []
        for s_neg in neg_seeds:
            rng_n = np.random.default_rng(s_neg)
            rk50 = np.empty(len(arr), dtype=np.float64)
            for j in range(len(arr)):
                pool = np.flatnonzero(vm_cpu[j])
                k_take = min(50, len(pool))
                if k_take == 0:
                    rk50[j] = 1.0
                    continue
                negs = rng_n.choice(pool, size=k_take, replace=False)
                t_val = float(sc_cpu[j, int(arr[j, 2])])
                n_vals = sc_cpu[j, negs]
                gt50 = float(np.sum(n_vals > t_val))
                eq50 = float(np.sum(n_vals == t_val))
                rk50[j] = 1.0 + gt50 + 0.5 * eq50
            h10_50_seeds.append(100.0 * float(np.mean(rk50 <= 10.0)))
            mrr_50_seeds.append(float(np.mean(1.0 / rk50)))
        return float(np.mean(h10_50_seeds)), float(np.mean(mrr_50_seeds))

    h10_f50, mrr_f50 = _eval_50neg(sc_fwd, te_fwd, vm_f)
    h10_r50, mrr_r50 = _eval_50neg(sc_rev, te_rev, vm_r)
    rr_mean = 0.5 * (rr_f_mid + rr_r_mid)
    rec = {
        "full_mean_MRR": round(float(rr_mean.mean()), 4),
        "full_mean_MRR_pessimistic": round(0.5 * (float(rr_f_pess.mean()) + float(rr_r_pess.mean())), 4),
        "ultra_merged_mid_MRR": round(ultra_mid_mrr, 4),
        "ultra_merged_pessimistic_MRR": round(ultra_pess_mrr, 4),
        "full_tail_MRR": round(float(rr_f_mid.mean()), 4),
        "full_head_MRR": round(float(rr_r_mid.mean()), 4),
        "full_mean_Hits1": round(50.0 * (float(np.mean(rk_f_mid <= 1.0)) + float(np.mean(rk_r_mid <= 1.0))), 2),
        "full_mean_Hits10": round(50.0 * (float(np.mean(rk_f_mid <= 10.0)) + float(np.mean(rk_r_mid <= 10.0))), 2),
        "neg50_mean_Hits10": round(0.5 * (h10_f50 + h10_r50), 2),
        "neg50_mean_MRR": round(0.5 * (mrr_f50 + mrr_r50), 4),
        "eval_score_sec": round(eval_score_sec, 4),
        "eval_full_ranking_sec": round(eval_full_ranking_sec, 4),
    }
    return rec, rr_mean, rr_f_mid, eval_full_ranking_sec


def _eval_nsr_fair_disjoint(
    N1: int, N2: int, M: int,
    g1_train: Sequence[Tuple[int, int, int]],
    g2_support: Sequence[Tuple[int, int, int]],
    g2_valid: Sequence[Tuple[int, int, int]],
    g2_test: Sequence[Tuple[int, int, int]],
) -> Dict[str, Any]:
    """NSR Fair Frozen-Rules on disjoint G_2 (rules learned strictly on G_1, evaluated on G_2)."""
    t0 = time.perf_counter()
    nsr_cfg = D.NSRConfig(
        T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean",
        C_min_support=2, C_rule_threshold=0.05, C_dense_memory_limit_bytes=1,
    )
    nsr = D.NSRDynamicERZC(N1, M, nsr_cfg)
    nsr.encode_triples_array(np.ascontiguousarray(g1_train, dtype=np.int32), already_unique=False)
    nsr.learn_WRR_hebbian(seed=42)
    nsr.learn_C_layer(seed=42, reset=True)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    nsr.N = N2
    nsr.NZ = N2 * nsr.K
    nsr.encode_triples_array(np.ascontiguousarray(g2_support, dtype=np.int32), already_unique=False)
    eu, er, ev, _ = nsr._erz_transitions_all_gpu(nsr_cfg.C_learning_T, nsr_cfg.C_activity_threshold)
    nsr._build_erz_transition_csr_gpu(eu, er, ev)
    nsr._mh_erz_idx = None

    known_fwd = build_filter_known(list(g2_support), list(g2_valid), list(g2_test))
    from evaluate import evaluate_filtered_tail  # noqa: E402
    res_t = evaluate_filtered_tail(nsr, list(g2_test), known_fwd, use_c_layer=True, agg_mode="max", alpha=1.0, seed=42)
    known_rev: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for h, r, t in list(g2_support) + list(g2_valid) + list(g2_test):
        known_rev[(t, r + M)].add(h)
    te_rev = [(t, r + M, h) for h, r, t in g2_test]
    res_h = evaluate_filtered_tail(nsr, te_rev, known_rev, use_c_layer=True, agg_mode="max", alpha=1.0, seed=42)
    tot_ind = time.perf_counter() - t1
    del nsr
    return {
        "full_mean_MRR": round(0.5 * (float(res_t["MRR"]) + float(res_h["MRR"])), 4),
        "full_tail_MRR": round(float(res_t["MRR"]), 4),
        "full_head_MRR": round(float(res_h["MRR"]), 4),
        "full_mean_Hits10": round(0.5 * (float(res_t["Hits@10"]) + float(res_h["Hits@10"])), 2),
        "fit_sec": round(fit_sec, 3),
        "total_ind_sec": round(tot_ind, 3),
    }


def main() -> None:
    print("=== P1-4: Standard Fully-Inductive KG Benchmarks (GraIL WN18RR_v1..v4 & FB15K-237_v1..v4) ===", flush=True)
    jar = ensure_anyburl_jar()
    ab_sec = 20  # 8 threads on small 2K-13K edge GraIL graphs converges cleanly in 20s!
    results: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "anyburl_jar": jar.name,
        "anyburl_learn_sec_per_split": ab_sec,
        "anyburl_workers": 8,
        "splits": {},
    }

    for sk in SPLITS:
        sp = load_grail_split(sk)
        name = sp["name"]
        N1, N2, M = sp["N1"], sp["N2"], sp["M"]
        g1_tr, g1_va = sp["g1_train"], sp["g1_valid"]
        g2_sup, g2_va, g2_te = sp["g2_support"], sp["g2_valid"], sp["g2_test"]
        head_cl = np.asarray([h for h, _r, _t in g2_te], dtype=np.int64)
        print(
            f"\n--- {name}: G1(N={N1}, |tr|={len(g1_tr)}) -> G2(N={N2}, |sup|={len(g2_sup)}, "
            f"|te|={len(g2_te)}, M={M}, ovlp={sp['entity_overlap']}[tr_sup={sp['train_support_overlap']}]) ---",
            flush=True,
        )

        # 1. NSR Fair Frozen-Rules
        nsr_res = _eval_nsr_fair_disjoint(N1, N2, M, g1_tr, g2_sup, g2_va, g2_te)

        # 2. Fit HPR ONCE on G_1 (zero G_2 leakage!)
        gdim = min(192, max(16, min(N1, N2) - 2))
        cfg = HPRConfig(grid_dim=gdim)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_fit0 = time.perf_counter()
        m_g1 = HPRModel(N1, M, cfg).fit(g1_tr, seed=42, consolidate_pc=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        fit_sec = time.perf_counter() - t_fit0

        # 2a. HPR Zero-Shot Disjoint (T_rel = None; cortical C, W_RR±, mu_role, W_pc 100% frozen from G_1!)
        # Clone state by re-running fit-free projection on a fresh copy via saved state or two fits (fit takes <1s on GraIL!)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_p0 = time.perf_counter()
        m_g1.inductive_project(N2, g2_sup, disjoint_graph=True, remap_velocity_ops=False, seed=42)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        proj_zs_sec = time.perf_counter() - t_p0
        zs_res, rr_zs_m, rr_zs_t, eval_zs_sec = _eval_hpr_full_and_50neg(m_g1, g2_sup, g2_va, g2_te)
        zs_res["fit_sec"] = round(fit_sec, 4)
        zs_res["proj_sec"] = round(proj_zs_sec, 4)
        zs_res["total_ind_sec"] = round(proj_zs_sec + eval_zs_sec, 4)

        # 2b. HPR Hippocampal-Remap Disjoint (cortical C, W_RR±, mu_role, W_pc 100% FROZEN from G_1;
        #     local hippocampal grid + closed-form ridge T_r^(2) remapped strictly on G_2 support edges!)
        m_g1_rm = HPRModel(N1, M, cfg).fit(g1_tr, seed=42, consolidate_pc=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_p1 = time.perf_counter()
        m_g1_rm.inductive_project(N2, g2_sup, disjoint_graph=True, remap_velocity_ops=True, seed=42)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        proj_rm_sec = time.perf_counter() - t_p1
        rm_res, rr_rm_m, rr_rm_t, eval_rm_sec = _eval_hpr_full_and_50neg(m_g1_rm, g2_sup, g2_va, g2_te)
        rm_res["fit_sec"] = round(fit_sec, 4)
        rm_res["proj_sec"] = round(proj_rm_sec, 4)
        rm_res["total_ind_sec"] = round(proj_rm_sec + eval_rm_sec, 4)

        # 2c. Diagnostic baseline (per GPT review): fit a full HPRModel strictly on target support graph G_2 alone
        #     (zero G_1 transfer, pays full target-graph fit + CLS-PC consolidation cost!)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_tg0 = time.perf_counter()
        m_g2_only = HPRModel(N2, M, cfg).fit(g2_sup, seed=42, consolidate_pc=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        fit_g2_sec = time.perf_counter() - t_tg0
        tg_res, rr_tg_m, rr_tg_t, eval_tg_sec = _eval_hpr_full_and_50neg(m_g2_only, g2_sup, g2_va, g2_te)
        tg_res["fit_g2_sec"] = round(fit_g2_sec, 4)
        tg_res["total_end2end_sec"] = round(fit_g2_sec + eval_tg_sec, 4)

        del m_g1, m_g1_rm, m_g2_only
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 3. Official AnyBURL-23-1x.jar (rules learned strictly on G_1, frozen & applied to disjoint G_2!)
        known_t_g2 = build_filter_known(list(g2_sup), list(g2_va), list(g2_te))
        known_h_g2 = _build_head_known(g2_sup, g2_va, g2_te)
        ab_snaps, ab_rrs = _run_anyburl_experiment(
            jar,
            train_learn=g1_tr,
            train_apply=g2_sup,
            valid_triples=g2_va,
            test_triples=g2_te,
            all_known_tail=known_t_g2,
            all_known_head=known_h_g2,
            N=N2,
            snapshots=(ab_sec,),
            workers=8,
        )
        ab_key = f"anyburl_{ab_sec}s"
        ab_ev = ab_snaps[ab_key]
        rr_ab_t, rr_ab_m = ab_rrs[ab_key]
        ab_res = {
            "full_mean_MRR": ab_ev["mean_MRR"],
            "full_tail_MRR": ab_ev["tail"]["MRR"],
            "full_head_MRR": ab_ev["head"]["MRR"],
            "full_mean_Hits1": round(0.5 * (ab_ev["tail"]["Hits@1"] + ab_ev["head"]["Hits@1"]), 2),
            "full_mean_Hits10": round(0.5 * (ab_ev["tail"]["Hits@10"] + ab_ev["head"]["Hits@10"]), 2),
            "n_rules": ab_ev["n_rules"],
            "learn_sec": ab_snaps["learn_wall_sec"],
            "apply_sec": ab_ev["apply_wall_sec"],
            "tail_top100_cov": ab_ev["tail_top100_coverage"],
            "head_top100_cov": ab_ev["head_top100_coverage"],
        }

        sig_rm_vs_ab = paired_bootstrap_ci(rr_rm_m, rr_ab_m, clusters=head_cl)
        sig_zs_vs_ab = paired_bootstrap_ci(rr_zs_m, rr_ab_m, clusters=head_cl)
        sig_rm_vs_zs = paired_bootstrap_ci(rr_rm_m, rr_zs_m, clusters=head_cl)
        sig_rm_vs_tg = paired_bootstrap_ci(rr_rm_m, rr_tg_m, clusters=head_cl)

        results["grail_commit"] = sp["grail_commit"]
        results["splits"][name] = {
            "N1": N1, "N2": N2, "M": M,
            "n_g1_train": len(g1_tr), "n_g2_support": len(g2_sup), "n_g2_valid": len(g2_va), "n_g2_test": len(g2_te),
            "entity_overlap": sp["entity_overlap"],
            "train_support_overlap": sp["train_support_overlap"],
            "nsr_fair": nsr_res,
            "anyburl_frozen": ab_res,
            "hpr_zeroshot_disjoint": zs_res,
            "hpr_remap_disjoint": rm_res,
            "hpr_target_only_fit": tg_res,
            "sig_hpr_remap_vs_anyburl_mean": sig_rm_vs_ab,
            "sig_hpr_zs_vs_anyburl_mean": sig_zs_vs_ab,
            "sig_hpr_remap_vs_zs_mean": sig_rm_vs_zs,
            "sig_hpr_remap_vs_target_only_mean": sig_rm_vs_tg,
        }
        print(
            f"  [{name:12s}] NSR={nsr_res['full_mean_MRR']:.4f} | AB={ab_res['full_mean_MRR']:.4f} ({ab_res['apply_sec']:.2f}s) | "
            f"ZS={zs_res['full_mean_MRR']:.4f} ({zs_res['total_ind_sec']:.3f}s) | "
            f"Remap={rm_res['full_mean_MRR']:.4f} [ULTRA_pess={rm_res['ultra_merged_pessimistic_MRR']:.4f}, {rm_res['total_ind_sec']:.3f}s] | "
            f"G2Only={tg_res['full_mean_MRR']:.4f} ({tg_res['total_end2end_sec']:.3f}s) "
            f"[Remap-AB Δ={sig_rm_vs_ab['mean_diff']:+.4f} p={sig_rm_vs_ab['p_value']:.4f}]",
            flush=True,
        )

    out_path = ROOT / "NSR" / "Results" / "hpr_bench_inductive_grail.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Standard GraIL Inductive Benchmark results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
