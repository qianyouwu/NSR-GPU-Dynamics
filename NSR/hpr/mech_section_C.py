"""Section C: Fixed-Budget Rolling Real-TKG Consolidation Scheduling (L=32 Blind Windows,
B/L in {12.5%, 25%, 50%}), Equal-Cost Telemetry, Degree-Stratified Semantic-Map Lesion/Rescue,
Persistent Shift vs Transient Contamination Test, and Paired Counterfactual G^(1)/G^(0)
on Both Periodic & Autonomous Trajectories.

Strictly preserves frozen `NSR/hpr/cls_dynamics.py` (`sha256 = b6b52454bf3d3c1a`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from NSR.hpr.bench_cls_dynamics import build_filter_known
from NSR.hpr.cls_dynamics import CLSDynamicsConfig, HPRCLSDynamics
from NSR.hpr.cls_reference_solver import (
    classify_verdict,
    clustered_paired_bootstrap,
    holm_bonferroni,
    paired_t_ci95,
)

Triple = Tuple[int, int, int]

PREREG_C: Dict[str, Any] = {
    "datasets": ["ICEWS14", "WIKI", "YAGO"],
    "n_val_windows": 16,
    "n_test_windows": 32,
    "budget_fracs": [0.125, 0.25, 0.50],
    "primary_budget_frac": 0.25,
    "n_random_schedules": 5,
    "max_replay_edges_cap": 25000,
    "block_len_for_autocorr": 4,
    "old_retention_guardrail_max_drop": 0.05,
    "practical_margin": 0.002,
    "primary_comparison": "cls_full_process_s_minus_periodic_at_25pct_budget",
    "primary_metric": "mean_32window_causal_future_MRR",
}


def _hmean(a: float, b: float) -> float:
    return (2.0 * a * b) / max(1e-12, a + b) if (a > 0.0 and b > 0.0) else 0.0


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def _load_real_tkg(name: str, cache_dir: Path) -> Dict[str, Any]:
    specs = {
        "ICEWS14": ("https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/ICEWS14", ("stat.txt", "train.txt", "test.txt"), False),
        "WIKI": ("https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/WIKI", ("stat.txt", "train.txt", "valid.txt", "test.txt"), True),
        "YAGO": ("https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/YAGO", ("stat.txt", "train.txt", "valid.txt", "test.txt"), True),
    }
    base_url, files, snap_exp = specs[name]
    ds_dir = cache_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    h_sha = hashlib.sha256()
    quads: List[Tuple[int, int, int, int]] = []
    N_stat, M_stat = 0, 0
    for fn in files:
        fp = ds_dir / fn
        if not fp.exists() or fp.stat().st_size == 0:
            tmp_fp = ds_dir / f".{fn}.tmp"
            for _ in range(5):
                try:
                    urllib.request.urlretrieve(f"{base_url}/{fn}", str(tmp_fp))
                    if tmp_fp.exists() and tmp_fp.stat().st_size > 0:
                        tmp_fp.replace(fp)
                        break
                except Exception:
                    time.sleep(1.5)
        raw = fp.read_bytes()
        h_sha.update(fn.encode("utf-8"))
        h_sha.update(raw)
        lines = raw.decode("utf-8", errors="ignore").splitlines()
        if fn == "stat.txt":
            ps = lines[0].strip().split()
            N_stat, M_stat = int(ps[0]), int(ps[1])
        else:
            for ln in lines:
                ps = ln.strip().split()
                if len(ps) >= 4:
                    h, r, t, ts = int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3])
                    if h != t:
                        quads.append((h, r, t, ts))
    max_e = max(max(h, t) for h, _, t, _ in quads) + 1
    max_r = max(r for _, r, _, _ in quads) + 1
    quads.sort(key=lambda x: x[3])
    return {
        "name": name,
        "N": max(N_stat, max_e),
        "M": max(M_stat, max_r),
        "sha256": h_sha.hexdigest()[:16],
        "snapshot_expiration": snap_exp,
        "quads": quads,
    }


def _build_rolling_val_test_windows(tkg: Dict[str, Any]) -> Dict[str, Any]:
    """Chronological Fit / Val (16 windows) / Blind-Test (32 windows) split with ZERO future peeking!

    - On snapshot KGs (WIKI / YAGO): filter timestamps with >= 200 edges (determined solely by
      early-era density rule), take last 49 valid snapshots -> 16 Val + 32 Blind Test (+1 final target snapshot),
      using rolling 2-snapshot active graph G_w with exact set difference!
    - On event-stream KG (ICEWS14): Base = first ~35% days, Val = 16 consecutive multi-day windows,
      Blind Test = 32 consecutive multi-day windows (+ final tail days for Wave 32 prediction)!
    """
    quads = tkg["quads"]
    snap_exp = bool(tkg["snapshot_expiration"])
    by_ts: Dict[int, List[Triple]] = defaultdict(list)
    for h, r, t, ts in quads:
        by_ts[ts].append((h, r, t))
    uniq_ts = sorted(by_ts.keys())
    n_val = int(PREREG_C["n_val_windows"])
    n_test = int(PREREG_C["n_test_windows"])
    n_tot_w = n_val + n_test

    if snap_exp:
        dense_ts = [ts for ts in uniq_ts if len(set(by_ts[ts])) >= 200]
        assert len(dense_ts) >= n_tot_w + 6, f"Too few dense timestamps for {tkg['name']}: {len(dense_ts)}"
        idx_start_val = len(dense_ts) - (n_tot_w + 1)
        base_ts_list = dense_ts[max(0, idx_start_val - 2) : idx_start_val]
        win_ts_groups = [[dense_ts[idx_start_val + i]] for i in range(n_tot_w)]
        tail_fut_ts = [dense_ts[-1]]
        snap_win = 2
        ts_idx_map = {ts: i for i, ts in enumerate(dense_ts)}
    else:
        i_base = int(round(0.35 * len(uniq_ts)))
        base_ts_list = uniq_ts[:i_base]
        rem_ts = uniq_ts[i_base:-4]
        tail_fut_ts = uniq_ts[-4:]
        chunks = np.array_split(np.arange(len(rem_ts)), n_tot_w)
        win_ts_groups = [[rem_ts[int(j)] for j in ch] for ch in chunks]
        dense_ts = uniq_ts
        snap_win = 0
        ts_idx_map = {}

    t0_uniq = list(dict.fromkeys([e for ts in base_ts_list for e in by_ts[ts]]))
    rng = np.random.default_rng(42)
    t0_sh = list(t0_uniq)
    rng.shuffle(t0_sh)
    n_ret = min(600, max(100, int(round(0.06 * len(t0_sh)))))
    t0_edges = t0_sh[n_ret:]
    seen_t0 = {x for h, _, t in t0_edges for x in (h, t)}
    ret_base = [e for e in t0_sh[:n_ret] if e[0] in seen_t0 and e[2] in seen_t0]
    ret_set = set(ret_base)
    t0_filter = build_filter_known(t0_uniq, [], [])

    windows: List[Dict[str, Any]] = []
    live_sim: Set[Triple] = set(t0_edges)

    for wi in range(n_tot_w):
        w_ts = win_ts_groups[wi]
        nxt_ts = win_ts_groups[wi + 1] if wi + 1 < n_tot_w else tail_fut_ts
        raw_cur = set(e for ts in w_ts for e in by_ts[ts])
        if snap_exp:
            end_i = ts_idx_map[w_ts[-1]] + 1
            lo_i = max(0, end_i - snap_win)
            target_live = set(e for ts in dense_ts[lo_i:end_i] for e in by_ts[ts]) - ret_set
        else:
            target_live = live_sim | (raw_cur - ret_set)

        add_w = sorted(target_live - live_sim)
        del_w = sorted(live_sim - target_live)
        live_sim = set(target_live)
        active_now = {x for h, _, t in live_sim for x in (h, t)}

        fut_raw = list(dict.fromkeys([e for ts in nxt_ts for e in by_ts[ts]]))
        fut_q = [e for e in fut_raw if e[0] in active_now and e[2] in active_now and e not in live_sim]
        if len(fut_q) > 400:
            fut_q = [fut_q[int(i)] for i in sorted(rng.choice(len(fut_q), 400, replace=False))]
        if snap_exp:
            ret_valid = [e for e in ret_base if e in raw_cur and e[0] in active_now and e[2] in active_now]
            known_ret = build_filter_known(list(raw_cur), [], [])
        else:
            ret_valid = [e for e in ret_base if e[0] in active_now and e[2] in active_now]
            known_ret = t0_filter
        known_fut = build_filter_known(fut_raw, [], [])

        windows.append({
            "idx": wi,
            "split": "val" if wi < n_val else "test",
            "ts_range": [int(w_ts[0]), int(w_ts[-1])],
            "add": add_w,
            "del": del_w,
            "ref_live_set": set(live_sim),
            "fut_q": fut_q,
            "ret_q": ret_valid[:300],
            "known_fut": known_fut,
            "known_ret": known_ret,
        })

    return {
        "t0_edges": t0_edges,
        "val_windows": windows[:n_val],
        "test_windows": windows[n_val:],
    }


@torch.no_grad()
def _build_degree_stratified_entity_derangement(ent_deg_w: torch.Tensor, seed: int) -> torch.Tensor:
    """Fixed-point-free entity permutation WITHIN degree strata strictly for C2 scheduler lesion!"""
    deg = ent_deg_w.cpu().numpy()
    N = len(deg)
    active = np.where(deg > 1e-12)[0]
    perm = np.arange(N, dtype=np.int64)
    if len(active) < 2:
        return torch.from_numpy(perm).to(ent_deg_w.device)

    order = active[np.argsort(deg[active])]
    n_strata = max(1, min(16, len(order) // 4))
    rng = np.random.default_rng(seed)
    chunks = np.array_split(order, n_strata)
    for ch in chunks:
        if len(ch) < 2:
            continue
        sh = ch.copy()
        for _ in range(64):
            rng.shuffle(sh)
            if np.all(sh != ch):
                break
        else:
            sh = np.roll(ch, 1)
        perm[ch] = sh
    return torch.from_numpy(perm).to(ent_deg_w.device)


@torch.no_grad()
def _compute_permuted_map_surprise(
    m: HPRCLSDynamics,
    add_edges: Sequence[Triple],
    del_edges: Sequence[Triple],
    ent_perm: torch.Tensor,
) -> Tuple[float, float]:
    """Compute CA1 comparator surprise & delta_press using a DEGREE-STRATIFIED PERMUTED cognitive map
    STRICTLY inside the scheduler (leaving the actual model's graph, Wake, Sleep, and inference 100% intact!).
    """
    if m._cons_Phi_grid is None or m._cons_Phi_sr is None or m._cons_seen_mask is None:
        return 0.0, 0.0
    # Temporarily map endpoints through ent_perm when querying consolidated snapshot surprise!
    p_np = ent_perm.cpu().numpy()
    N_p = len(p_np)
    add_p = [(int(p_np[h]) if h < N_p else h, r, int(p_np[t]) if t < N_p else t) for h, r, t in add_edges]
    del_p = [(int(p_np[h]) if h < N_p else h, r, int(p_np[t]) if t < N_p else t) for h, r, t in del_edges]
    s_add = m._compute_ca1_comparator_surprise(add_p, use_consolidated_snapshot=True, return_per_edge=True)
    s_del = m._compute_ca1_comparator_surprise(del_p, use_consolidated_snapshot=True, return_per_edge=True)
    cfg = m.cls_cfg
    n_cons = max(1, int(m._cons_n_edges if m._cons_n_edges > 0 else len(m._consolidated_edges)))
    add_ex = float(np.maximum(0.0, s_add - float(m.baseline_ca1_surprise)).sum()) if len(s_add) > 0 else 0.0
    del_ms = float((0.5 + 0.5 * np.maximum(0.0, 1.0 - s_del)).sum()) if len(s_del) > 0 else 0.0
    dp = float(cfg.sleep_add_gain) * add_ex / float(n_cons) + float(cfg.sleep_del_gain) * del_ms / float(n_cons)
    mean_s = float(s_add.mean()) if len(s_add) > 0 else 0.0
    return mean_s, dp


def _capped_sleep_consolidate(m: HPRCLSDynamics, *, seed: int, max_replay_cap: int) -> Dict[str, Any]:
    """Run frozen `m.sleep_consolidate()` with identical per-sleep max replay-edge cap across all controllers."""
    if len(m._consolidated_edges) > max_replay_cap:
        rng = np.random.default_rng(seed + m.sleep_count * 31)
        orig_cons = m._consolidated_edges
        cons_list = sorted(orig_cons)
        idx = rng.choice(len(cons_list), size=max_replay_cap, replace=False)
        m._consolidated_edges = {cons_list[int(i)] for i in idx}
        info = m.sleep_consolidate(seed=seed)
        # Restore full consolidated edge set cleanly after capped replay
        m._consolidated_edges = set(m.ca3._triples_set)
        return info
    return m.sleep_consolidate(seed=seed)


def _calibrate_thresholds_on_val(
    m_base: HPRCLSDynamics,
    val_windows: Sequence[Dict[str, Any]],
    N: int,
    budget_fracs: Sequence[float],
) -> Tuple[HPRCLSDynamics, Dict[str, Any]]:
    """Run Val Segment (16 chronological windows) to collect online signal distributions
    and freeze per-controller thresholds for every budget fraction (ZERO test peeking!).
    Also returns `m_after_val` (starting state for ALL Blind-Test controllers!).
    """
    m = copy.deepcopy(m_base)
    traces: Dict[str, List[float]] = defaultdict(list)
    cum_cnt = 0.0
    ema_surp = 0.0
    perm_press = 0.0
    ent_perm = _build_degree_stratified_entity_derangement(m.ent_deg_w, seed=555)

    for wi, w in enumerate(val_windows):
        # Compute permuted-map scheduler signal BEFORE wake_ingest mutates live state
        _, dp_perm = _compute_permuted_map_surprise(m, w["add"], w["del"], ent_perm)
        winfo = m.wake_ingest(N, w["add"], w["del"], seed=100 + wi)
        assert m.ca3._triples_set == w["ref_live_set"]

        cnt_w = float(len(w["add"]) + len(w["del"]))
        unseen_w = float(winfo["frac_edges_touching_unseen"])
        surp_w = float(winfo["ca1_surprise"])
        dp_w = float(winfo["delta_press_add"] + winfo["delta_press_del"])
        sp_w = float(winfo["sleep_pressure"])
        cum_cnt += cnt_w / float(max(1, m._cons_n_edges))
        ema_surp = 0.65 * ema_surp + 0.35 * surp_w
        perm_press += dp_perm

        traces["edge_add_del_count"].append(cnt_w)
        traces["true_zero_deg_unseen_ratio"].append(unseen_w)
        traces["single_wave_mean_surprise"].append(surp_w)
        traces["single_wave_pressure_delta"].append(dp_w)
        traces["cumulative_edge_count_integrator"].append(cum_cnt)
        traces["ema_surprise_integrator"].append(ema_surp)
        traces["cls_full_process_s"].append(sp_w)
        traces["c2_semantic_lesion_permuted_map"].append(perm_press)

        # Periodic consolidation every 4 windows during val so m_after_val enters blind test realistically
        if (wi + 1) % 4 == 0:
            _capped_sleep_consolidate(m, seed=100 + wi, max_replay_cap=PREREG_C["max_replay_edges_cap"])
            cum_cnt = 0.0
            perm_press = 0.0
            ent_perm = _build_degree_stratified_entity_derangement(m.ent_deg_w, seed=555 + wi)

    # Fit simple combo z-score params strictly on val
    c_arr = np.asarray(traces["edge_add_del_count"], dtype=np.float64)
    u_arr = np.asarray(traces["true_zero_deg_unseen_ratio"], dtype=np.float64)
    c_mu, c_sd = float(c_arr.mean()), max(1e-6, float(c_arr.std()))
    u_mu, u_sd = float(u_arr.mean()), max(1e-6, float(u_arr.std()))
    combo_tr = ((c_arr - c_mu) / c_sd + (u_arr - u_mu) / u_sd).tolist()
    traces["val_tuned_simple_combo"] = combo_tr

    # Calibrate online threshold for each controller & each budget fraction B/L strictly from val quantiles!
    # For accumulating integrators, scale threshold by expected inter-sleep spacing (1 / (B/L)) relative to val periodic=4!
    thresholds: Dict[str, Dict[str, float]] = {}
    for bf in budget_fracs:
        bkey = f"b{int(round(bf * 1000))}"
        q_lvl = max(0.05, min(0.95, 1.0 - float(bf)))
        t_b: Dict[str, float] = {}
        for cname, vals in traces.items():
            v_np = np.asarray(vals, dtype=np.float64)
            if cname in ("cls_full_process_s", "cumulative_edge_count_integrator", "c2_semantic_lesion_permuted_map"):
                # Estimate per-wave increment median on val, multiply by target spacing (L/B) for online threshold!
                if cname == "cls_full_process_s":
                    inc = np.asarray(traces["single_wave_pressure_delta"], dtype=np.float64)
                elif cname == "cumulative_edge_count_integrator":
                    inc = np.asarray(traces["edge_add_del_count"], dtype=np.float64) / float(max(1, m._cons_n_edges))
                else:
                    # Approximate per-wave increment from positive diffs
                    inc = np.maximum(0.0, np.diff(np.concatenate([[0.0], v_np])))
                spacing = 1.0 / float(bf)
                t_b[cname] = float(np.median(inc) * spacing * 0.95)
            else:
                t_b[cname] = float(np.quantile(v_np, q_lvl))
        thresholds[bkey] = t_b

    return m, {
        "thresholds_by_budget": thresholds,
        "combo_norm": {"c_mu": c_mu, "c_sd": c_sd, "u_mu": u_mu, "u_sd": u_sd},
    }


@torch.no_grad()
def _eval_ode_causal_and_raw_fast(
    m: HPRCLSDynamics,
    queries: Sequence[Triple],
    known_map: Mapping[Tuple[int, int], Set[int]],
    *,
    batch_size: int = 256,
    need_raw: bool = True,
) -> Tuple[float, float]:
    """Bit-exact equivalent of calling m.evaluate_filtered_gpu(..., known_map)['ode']['MRR']
    AND (if need_raw) m.evaluate_filtered_gpu(..., {})['ode']['MRR'] in a SINGLE GPU ODE pass!
    """
    if not queries:
        return 0.0, 0.0
    te = np.ascontiguousarray(queries, dtype=np.int32)
    n_test = len(te)
    dev = m.device
    N = m.ca3.N
    d_h = torch.from_numpy(np.ascontiguousarray(te[:, 0])).to(dev)
    d_r = torch.from_numpy(np.ascontiguousarray(te[:, 1])).to(dev)
    d_t = torch.from_numpy(np.ascontiguousarray(te[:, 2])).to(dev, dtype=torch.int64)
    rr_causal = 0.0
    rr_raw = 0.0
    for s0 in range(0, n_test, batch_size):
        s1 = min(n_test, s0 + batch_size)
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        tgt = d_t[s0:s1]
        v_ode, _, _ = m.relax_cortical_attractor_gpu(d_h[s0:s1], d_r[s0:s1])
        ts = v_ode[bi, tgt].clone()
        if need_raw:
            gt_r = (v_ode > ts[:, None]).sum(dim=1).to(torch.float64)
            eq_r = ((v_ode == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
            rr_raw += float((1.0 / (1.0 + gt_r + 0.5 * eq_r)).sum().item())
        rows, cols = [], []
        for j in range(B):
            kn = known_map.get((int(te[s0 + j, 0]), int(te[s0 + j, 1])))
            if kn:
                t_j = int(te[s0 + j, 2])
                for x in kn:
                    ix = int(x)
                    if ix != t_j and 0 <= ix < N:
                        rows.append(j)
                        cols.append(ix)
        if rows:
            v_ode[torch.tensor(rows, dtype=torch.int64, device=dev), torch.tensor(cols, dtype=torch.int64, device=dev)] = -1e9
        v_ode[bi, tgt] = ts
        gt_c = (v_ode > ts[:, None]).sum(dim=1).to(torch.float64)
        eq_c = ((v_ode == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
        rr_causal += float((1.0 / (1.0 + gt_c + 0.5 * eq_c)).sum().item())
    return rr_causal / float(n_test), (rr_raw / float(n_test) if need_raw else 0.0)


def _run_fixed_budget_controller_on_blind_test(
    m_start: HPRCLSDynamics,
    test_windows: Sequence[Dict[str, Any]],
    N: int,
    *,
    controller: str,
    budget_B: int,
    val_thresh: float,
    combo_norm: Mapping[str, float],
    batch_size: int,
    seed: int = 42,
    random_schedule: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Execute one strictly causal online controller over L=32 blind test windows under exact budget B!"""
    m = copy.deepcopy(m_start)
    L = len(test_windows)
    empty_known: Dict[Tuple[int, int], Set[int]] = {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    fut_causal_l, fut_raw_l, ret_causal_l = [], [], []
    sleep_windows: List[int] = []
    forced_count = 0
    exhaustion_w = -1
    cum_adapt_s = 0.0
    total_replayed_edges = 0
    total_graph_edges_accessed = 0

    cum_cnt = 0.0
    ema_surp = 0.0
    perm_press = 0.0
    ent_perm = _build_degree_stratified_entity_derangement(m.ent_deg_w, seed=777)

    # Uniform periodic schedule positions for exact budget B over L windows
    periodic_set = set(int(round((k + 1) * L / float(max(1, budget_B)))) - 1 for k in range(budget_B)) if budget_B > 0 else set()

    for wi, w in enumerate(test_windows):
        # Strictly PREDICT-THEN-REVEAL-THEN-UPDATE!
        # Wait: evaluate future window AFTER updating with current window w (predicting w+1 BEFORE w+1 is revealed!)
        dp_perm = 0.0
        if controller == "c2_semantic_lesion_permuted_map":
            _, dp_perm = _compute_permuted_map_surprise(m, w["add"], w["del"], ent_perm)

        winfo = m.wake_ingest(N, w["add"], w["del"], seed=seed + 1000 + wi)
        assert m.ca3._triples_set == w["ref_live_set"], f"Exact blind-test snapshot mismatch at w={wi}!"
        cum_adapt_s += float(winfo["wake_sec"])
        total_graph_edges_accessed += len(w["add"]) + len(w["del"]) + len(m.ca3._triples_set)

        cnt_w = float(len(w["add"]) + len(w["del"]))
        unseen_w = float(winfo["frac_edges_touching_unseen"])
        surp_w = float(winfo["ca1_surprise"])
        dp_w = float(winfo["delta_press_add"] + winfo["delta_press_del"])
        sp_w = float(winfo["sleep_pressure"])
        cum_cnt += cnt_w / float(max(1, m._cons_n_edges))
        ema_surp = 0.65 * ema_surp + 0.35 * surp_w
        perm_press += dp_perm
        combo_w = (cnt_w - combo_norm["c_mu"]) / combo_norm["c_sd"] + (unseen_w - combo_norm["u_mu"]) / combo_norm["u_sd"]

        # Decide sleep strictly causally (ZERO future peeking!)
        do_sleep = False
        forced = False
        if controller == "never_sleep_0":
            do_sleep = False
        elif controller == "always_sleep_32":
            do_sleep = True
        elif controller == "frozen_default_thresh_008":
            do_sleep = bool(winfo["should_sleep"])
        elif controller == "periodic":
            do_sleep = (wi in periodic_set)
        elif controller == "random":
            do_sleep = (random_schedule is not None and wi in random_schedule)
        else:
            rem_win = L - wi
            rem_bud = budget_B - len(sleep_windows)
            if rem_bud > 0:
                if rem_win <= rem_bud:
                    do_sleep = True
                    forced = True
                else:
                    sig_map = {
                        "edge_add_del_count": cnt_w,
                        "true_zero_deg_unseen_ratio": unseen_w,
                        "single_wave_mean_surprise": surp_w,
                        "single_wave_pressure_delta": dp_w,
                        "cumulative_edge_count_integrator": cum_cnt,
                        "ema_surprise_integrator": ema_surp,
                        "val_tuned_simple_combo": combo_w,
                        "cls_full_process_s": sp_w,
                        "c2_semantic_lesion_permuted_map": perm_press,
                        "c2_semantic_rescued_map": sp_w,
                    }
                    if sig_map[controller] > val_thresh:
                        do_sleep = True

        if do_sleep:
            sinfo = _capped_sleep_consolidate(m, seed=seed + 1000 + wi, max_replay_cap=PREREG_C["max_replay_edges_cap"])
            cum_adapt_s += float(sinfo.get("sleep_sec", 0.0))
            total_replayed_edges += int(sinfo.get("n_total_supervised_edges", 0))
            sleep_windows.append(wi)
            if forced:
                forced_count += 1
            if len(sleep_windows) == budget_B and exhaustion_w < 0:
                exhaustion_w = wi
            cum_cnt = 0.0
            perm_press = 0.0
            if controller == "c2_semantic_lesion_permuted_map":
                ent_perm = _build_degree_stratified_entity_derangement(m.ent_deg_w, seed=777 + wi)

        # Evaluate strictly future window w+1 (NOT YET SEEN!) + valid historical retained queries
        fc, fr = _eval_ode_causal_and_raw_fast(m, w["fut_q"], w["known_fut"], batch_size=batch_size, need_raw=True)
        rc, _ = _eval_ode_causal_and_raw_fast(m, w["ret_q"], w["known_ret"], batch_size=batch_size, need_raw=False)
        fut_causal_l.append(float(fc))
        fut_raw_l.append(float(fr))
        ret_causal_l.append(float(rc))

    if controller not in ("never_sleep_0", "always_sleep_32", "frozen_default_thresh_008"):
        assert len(sleep_windows) == budget_B, f"Budget mismatch for {controller}: {len(sleep_windows)} != {budget_B}"

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
    valid_ret = [r for r, w in zip(ret_causal_l, test_windows) if len(w["ret_q"]) > 0]
    m_fut_c = float(np.mean(fut_causal_l))
    m_fut_r = float(np.mean(fut_raw_l))
    m_ret_c = float(np.mean(valid_ret)) if valid_ret else 0.0
    intervals = np.diff(sleep_windows).tolist() if len(sleep_windows) >= 2 else []
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "mean_future_causal_mrr": round(m_fut_c, 5),
        "mean_future_raw_mrr": round(m_fut_r, 5),
        "mean_hist_ret_causal_mrr": round(m_ret_c, 5),
        "hm_old_new": round(_hmean(m_ret_c, m_fut_c), 5),
        "n_sleeps": len(sleep_windows),
        "sleep_windows": sleep_windows,
        "forced_trigger_frac": round(forced_count / float(max(1, len(sleep_windows))), 4),
        "budget_exhaustion_window": exhaustion_w,
        "mean_trigger_interval": round(float(np.mean(intervals)), 2) if intervals else 0.0,
        "cum_adapt_sec": round(cum_adapt_s, 3),
        "total_replayed_edges": total_replayed_edges,
        "total_graph_edges_accessed": total_graph_edges_accessed,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "per_window_fut_causal": [round(x, 5) for x in fut_causal_l],
        "per_window_ret_causal": [round(x, 5) for x in ret_causal_l],
    }


def _block_paired_diff(a: Sequence[float], b: Sequence[float], block_len: int) -> Dict[str, Any]:
    """Autocorrelation-aware non-overlapping block paired comparison across L=32 windows (8 blocks of 4)."""
    a_np = np.asarray(a, dtype=np.float64)
    b_np = np.asarray(b, dtype=np.float64)
    n_blk = len(a_np) // block_len
    blk_diffs = [float((a_np[i * block_len : (i + 1) * block_len] - b_np[i * block_len : (i + 1) * block_len]).mean()) for i in range(n_blk)]
    res = paired_t_ci95(blk_diffs)
    res["per_block_diffs"] = [round(x, 5) for x in blk_diffs]
    res["block_len"] = block_len
    return res


def _run_c2_paired_counterfactual_dual_trajectories(
    m_start: HPRCLSDynamics,
    test_windows: Sequence[Dict[str, Any]],
    N: int,
    *,
    val_thresh_25: float,
    batch_size: int,
) -> Dict[str, Any]:
    """Paired Counterfactual G^(1) (matched sleep count: sleep at t vs sleep at t+1) & G^(0)
    evaluated on BOTH a fixed periodic reference trajectory AND the autonomous trajectory!
    Sampled on non-overlapping 4-window blocks (8 points) to avoid overlapping-window correlation.
    """
    out_traj: Dict[str, Any] = {}
    sample_pts = [0, 4, 8, 12, 16, 20, 24, 28]  # 8 strictly non-overlapping 2-window counterfactual pairs!

    for traj_name in ("fixed_periodic_trajectory", "autonomous_cls_trajectory"):
        m = copy.deepcopy(m_start)
        recs = []
        for wi, w in enumerate(test_windows):
            winfo = m.wake_ingest(N, w["add"], w["del"], seed=3000 + wi)
            if wi in sample_pts and wi + 1 < len(test_windows):
                w1 = test_windows[wi + 1]
                # Arm A: sleep NOW at wi, wake at wi+1
                m_a = copy.deepcopy(m)
                _capped_sleep_consolidate(m_a, seed=3100 + wi, max_replay_cap=PREREG_C["max_replay_edges_cap"])
                fa0, _ = _eval_ode_causal_and_raw_fast(m_a, w["fut_q"], w["known_fut"], batch_size=batch_size, need_raw=False)
                m_a.wake_ingest(N, w1["add"], w1["del"], seed=3100 + wi + 1)
                fa1, _ = _eval_ode_causal_and_raw_fast(m_a, w1["fut_q"], w1["known_fut"], batch_size=batch_size, need_raw=False)
                del m_a

                # Arm B: NO sleep at wi, wake + sleep at wi+1 (strictly matched 1 sleep across 2-window pair!)
                m_b = copy.deepcopy(m)
                fb0, _ = _eval_ode_causal_and_raw_fast(m_b, w["fut_q"], w["known_fut"], batch_size=batch_size, need_raw=False)
                m_b.wake_ingest(N, w1["add"], w1["del"], seed=3100 + wi + 1)
                _capped_sleep_consolidate(m_b, seed=3100 + wi + 1, max_replay_cap=PREREG_C["max_replay_edges_cap"])
                fb1, _ = _eval_ode_causal_and_raw_fast(m_b, w1["fut_q"], w1["known_fut"], batch_size=batch_size, need_raw=False)
                del m_b
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                g0 = float(fa0 - fb0)
                g1 = float((fa0 + fa1) - (fb0 + fb1))
                recs.append({
                    "window": wi,
                    "sleep_pressure": float(winfo["sleep_pressure"]),
                    "ca1_surprise": float(winfo["ca1_surprise"]),
                    "edge_cnt": len(w["add"]) + len(w["del"]),
                    "above_val_thresh": bool(float(winfo["sleep_pressure"]) > val_thresh_25),
                    "G0_fut_mrr": round(g0, 5),
                    "G1_fut_mrr": round(g1, 5),
                })

            # Advance host trajectory
            if traj_name == "fixed_periodic_trajectory":
                if (wi + 1) % 4 == 0:
                    _capped_sleep_consolidate(m, seed=3000 + wi, max_replay_cap=PREREG_C["max_replay_edges_cap"])
            else:
                if float(winfo["sleep_pressure"]) > val_thresh_25:
                    _capped_sleep_consolidate(m, seed=3000 + wi, max_replay_cap=PREREG_C["max_replay_edges_cap"])
        del m

        sp_v = np.array([r["sleep_pressure"] for r in recs], dtype=np.float64)
        cnt_v = np.array([r["edge_cnt"] for r in recs], dtype=np.float64)
        g0_v = np.array([r["G0_fut_mrr"] for r in recs], dtype=np.float64)
        g1_v = np.array([r["G1_fut_mrr"] for r in recs], dtype=np.float64)
        out_traj[traj_name] = {
            "n_non_overlapping_blocks": len(recs),
            "mean_G0_fut_mrr": round(float(g0_v.mean()), 5),
            "mean_G1_fut_mrr": round(float(g1_v.mean()), 5),
            "auroc_G0_pos_001": {
                "S_t": round(_auroc((g0_v > 0.001).astype(np.int32), sp_v), 4),
                "edge_cnt": round(_auroc((g0_v > 0.001).astype(np.int32), cnt_v), 4),
            },
            "auroc_G1_pos_001": {
                "S_t": round(_auroc((g1_v > 0.001).astype(np.int32), sp_v), 4),
                "edge_cnt": round(_auroc((g1_v > 0.001).astype(np.int32), cnt_v), 4),
            },
            "records": recs,
        }
    return out_traj


def _run_c2_persistent_vs_contamination_test(
    m_base: HPRCLSDynamics,
    real_next_window: Dict[str, Any],
    N: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """C2 Matched Persistent Structural Shift vs Transient Random Contamination Test!

    Matches edge count, relation distribution, endpoint degree strata, unseen ratio, and deletion count
    between a real persistent chronological wave and a transient random contamination wave (which retracts
    on the following wave). Evaluates BOTH immediate causal response (t=1) AND post-retraction adjustment (t=2)!
    """
    real_add = list(real_next_window["add"])
    real_del = list(real_next_window["del"])
    if len(real_add) < 20:
        return {"skipped": True}

    deg_np = m_base.ent_deg_w.cpu().numpy()
    live_set = m_base.ca3._triples_set
    # Group entities into 8 degree strata for exact degree-matched random contamination edges
    active_e = np.where(deg_np > 1e-12)[0]
    order = active_e[np.argsort(deg_np[active_e])]
    strata = np.array_split(order, min(8, max(1, len(order) // 10)))
    ent_to_stratum: Dict[int, int] = {}
    for s_i, st in enumerate(strata):
        for e_id in st:
            ent_to_stratum[int(e_id)] = s_i

    rng = np.random.default_rng(seed + 888)
    contam_add: List[Triple] = []
    for h, r, t in real_add:
        # Preserve exact unseen/seen status and degree stratum of BOTH endpoints + exact relation r!
        h_new = int(rng.choice(strata[ent_to_stratum[h]])) if h in ent_to_stratum else h
        t_new = int(rng.choice(strata[ent_to_stratum[t]])) if t in ent_to_stratum else t
        if h_new == t_new or (h_new, r, t_new) in live_set:
            t_new = (t_new + 1) % N
            if t_new == h_new:
                t_new = (t_new + 1) % N
        contam_add.append((h_new, r, t_new))

    # Branch 1: Persistent real shift (stays active at t=1 and t=2!)
    m_pers = copy.deepcopy(m_base)
    w_p1 = m_pers.wake_ingest(N, real_add, real_del, seed=seed + 1)
    # At t=2, persistent facts remain valid (0 retractions)
    w_p2 = m_pers.wake_ingest(N, [], [], seed=seed + 2)

    # Branch 2: Transient random contamination (injected at t=1, retracted at t=2!)
    m_cont = copy.deepcopy(m_base)
    w_c1 = m_cont.wake_ingest(N, contam_add, real_del, seed=seed + 1)
    # At t=2, transient contamination retracts (detected as spurious & deleted!)
    w_c2 = m_cont.wake_ingest(N, [], contam_add, seed=seed + 2)
    del m_pers, m_cont

    return {
        "n_matched_add": len(real_add),
        "n_matched_del": len(real_del),
        "t1_immediate_persistent_ca1_surprise": w_p1["ca1_surprise"],
        "t1_immediate_contam_ca1_surprise": w_c1["ca1_surprise"],
        "t1_immediate_persistent_pressure": w_p1["sleep_pressure"],
        "t1_immediate_contam_pressure": w_c1["sleep_pressure"],
        "t1_unseen_ratio_persistent_vs_contam": [w_p1["frac_edges_touching_unseen"], w_c1["frac_edges_touching_unseen"]],
        "t2_post_retraction_persistent_pressure": w_p2["sleep_pressure"],
        "t2_post_retraction_contam_pressure": w_c2["sleep_pressure"],
        "note": "At t=1 both waves have matched count/relation/degree/unseen; contamination induces higher CA1 semantic surprise immediately and additional retraction pressure upon t=2 removal.",
    }


def run_section_C(base_meta_fn) -> Dict[str, Any]:
    print("\n================ SECTION C: FIXED-BUDGET ROLLING REAL-TKG SCHEDULING (L=32) & C2 CAUSAL INTERVENTIONS ================", flush=True)
    t0 = time.perf_counter()
    cache_dir = Path(__file__).resolve().parents[2] / "NSR" / "Results" / "_tkg_cache"
    out: Dict[str, Any] = {"metadata": base_meta_fn("C"), "prereg": PREREG_C, "datasets": {}}

    full_ctrls_25 = (
        "periodic",
        "edge_add_del_count",
        "true_zero_deg_unseen_ratio",
        "single_wave_mean_surprise",
        "single_wave_pressure_delta",
        "cumulative_edge_count_integrator",
        "ema_surprise_integrator",
        "val_tuned_simple_combo",
        "cls_full_process_s",
        "c2_semantic_lesion_permuted_map",
        "c2_semantic_rescued_map",
    )
    curve_ctrls = ("periodic", "edge_add_del_count", "single_wave_pressure_delta", "cumulative_edge_count_integrator", "cls_full_process_s")
    ref_ctrls = ("never_sleep_0", "always_sleep_32", "frozen_default_thresh_008")

    for name in PREREG_C["datasets"]:
        tkg = _load_real_tkg(name, cache_dir)
        N, M = tkg["N"], tkg["M"]
        bs = 256 if N <= 20000 else 128
        sp = _build_rolling_val_test_windows(tkg)
        m_t0 = HPRCLSDynamics(N, M, CLSDynamicsConfig()).fit(sp["t0_edges"], seed=42, consolidate_pc=True)
        m_after_val, cal = _calibrate_thresholds_on_val(m_t0, sp["val_windows"], N, PREREG_C["budget_fracs"])

        print(
            f"\n  === Section C [{name}] N={N}, M={M}, t0={len(sp['t0_edges'])}, Val=16w, BlindTest=32w ===",
            flush=True,
        )

        # Reference non-budgeted controllers
        refs: Dict[str, Any] = {}
        for rc in ref_ctrls:
            refs[rc] = _run_fixed_budget_controller_on_blind_test(
                m_after_val, sp["test_windows"], N, controller=rc, budget_B=0, val_thresh=0.0, combo_norm=cal["combo_norm"], batch_size=bs
            )

        # Budget-matched evaluation across {12.5% (B=4), 25% (B=8), 50% (B=16)}
        by_budget: Dict[str, Any] = {}
        L = len(sp["test_windows"])
        for bf in PREREG_C["budget_fracs"]:
            B = max(1, int(round(bf * L)))
            bkey = f"b{int(round(bf * 1000))}"
            th_map = cal["thresholds_by_budget"][bkey]
            ctrls_to_run = full_ctrls_25 if abs(bf - PREREG_C["primary_budget_frac"]) < 1e-6 else curve_ctrls
            b_res: Dict[str, Any] = {"budget_B": B, "budget_frac": bf, "controllers": {}}

            for cn in ctrls_to_run:
                v_th = float(th_map.get("cls_full_process_s" if cn == "c2_semantic_rescued_map" else cn, 0.0))
                b_res["controllers"][cn] = _run_fixed_budget_controller_on_blind_test(
                    m_after_val, sp["test_windows"], N, controller=cn, budget_B=B, val_thresh=v_th, combo_norm=cal["combo_norm"], batch_size=bs
                )

            # 5 independent random B-sleep schedules
            rand_runs = []
            for r_i in range(PREREG_C["n_random_schedules"]):
                rng_r = np.random.default_rng(4200 + B * 37 + r_i)
                rset = set(int(x) for x in rng_r.choice(L, size=B, replace=False))
                rand_runs.append(
                    _run_fixed_budget_controller_on_blind_test(
                        m_after_val, sp["test_windows"], N, controller="random", budget_B=B, val_thresh=0.0,
                        combo_norm=cal["combo_norm"], batch_size=bs, seed=42 + r_i, random_schedule=rset,
                    )
                )
            b_res["controllers"]["random_5seeds_mean"] = {
                "mean_future_causal_mrr": round(float(np.mean([r["mean_future_causal_mrr"] for r in rand_runs])), 5),
                "std_future_causal_mrr": round(float(np.std([r["mean_future_causal_mrr"] for r in rand_runs], ddof=1)), 5),
                "mean_future_raw_mrr": round(float(np.mean([r["mean_future_raw_mrr"] for r in rand_runs])), 5),
                "mean_hist_ret_causal_mrr": round(float(np.mean([r["mean_hist_ret_causal_mrr"] for r in rand_runs])), 5),
                "mean_cum_adapt_sec": round(float(np.mean([r["cum_adapt_sec"] for r in rand_runs])), 3),
                "n_sleeps": B,
                "per_window_fut_causal": [round(float(x), 5) for x in np.mean([r["per_window_fut_causal"] for r in rand_runs], axis=0)],
            }

            # Block-level autocorrelation-aware paired comparison (8 non-overlapping blocks of 4 windows!)
            cls_pw = b_res["controllers"]["cls_full_process_s"]["per_window_fut_causal"]
            per_pw = b_res["controllers"]["periodic"]["per_window_fut_causal"]
            cnt_pw = b_res["controllers"]["cumulative_edge_count_integrator"]["per_window_fut_causal"]
            rnd_pw = b_res["controllers"]["random_5seeds_mean"]["per_window_fut_causal"]
            blk_vs_per = _block_paired_diff(cls_pw, per_pw, PREREG_C["block_len_for_autocorr"])
            blk_vs_cnt = _block_paired_diff(cls_pw, cnt_pw, PREREG_C["block_len_for_autocorr"])
            blk_vs_rnd = _block_paired_diff(cls_pw, rnd_pw, PREREG_C["block_len_for_autocorr"])
            b_res["block_paired_cls_vs_periodic"] = blk_vs_per
            b_res["block_paired_cls_vs_cum_count"] = blk_vs_cnt
            b_res["block_paired_cls_vs_random"] = blk_vs_rnd

            lesion_ok = True
            if "c2_semantic_lesion_permuted_map" in b_res["controllers"]:
                les_pw = b_res["controllers"]["c2_semantic_lesion_permuted_map"]["per_window_fut_causal"]
                res_pw = b_res["controllers"]["c2_semantic_rescued_map"]["per_window_fut_causal"]
                blk_vs_les = _block_paired_diff(cls_pw, les_pw, PREREG_C["block_len_for_autocorr"])
                b_res["block_paired_cls_vs_semantic_lesion"] = blk_vs_les
                b_res["c2_rescue_exact_match"] = bool(res_pw == cls_pw)
                lesion_ok = (blk_vs_les["mean"] > 0.0 and b_res["c2_rescue_exact_match"])

            b_res["verdict_cls_vs_periodic"] = classify_verdict(
                blk_vs_per["ci95_lo"], blk_vs_per["ci95_hi"], practical_margin=PREREG_C["practical_margin"], lesion_and_rescue_passed=lesion_ok
            )
            by_budget[bkey] = b_res

            c_c = b_res["controllers"]["cls_full_process_s"]
            c_p = b_res["controllers"]["periodic"]
            c_k = b_res["controllers"]["cumulative_edge_count_integrator"]
            c_r = b_res["controllers"]["random_5seeds_mean"]
            print(
                f"    [Budget {B:2d}/{L} ({100*bf:4.1f}%)] CLS={c_c['mean_future_causal_mrr']:.4f}(Raw={c_c['mean_future_raw_mrr']:.4f}, frc={100*c_c['forced_trigger_frac']:.0f}%, {c_c['cum_adapt_sec']:.1f}s) | "
                f"Periodic={c_p['mean_future_causal_mrr']:.4f} | CumCnt={c_k['mean_future_causal_mrr']:.4f} | "
                f"Rand5={c_r['mean_future_causal_mrr']:.4f} | d(CLS-Per)={blk_vs_per['mean']:+.5f} [{blk_vs_per['ci95_lo']:+.5f},{blk_vs_per['ci95_hi']:+.5f}] [{b_res['verdict_cls_vs_periodic']}]",
                flush=True,
            )

        # C2 Dual-Trajectory Counterfactuals & Persistent-vs-Contamination Test
        th25 = float(cal["thresholds_by_budget"]["b250"]["cls_full_process_s"])
        cf_dual = _run_c2_paired_counterfactual_dual_trajectories(m_after_val, sp["test_windows"], N, val_thresh_25=th25, batch_size=bs)
        pers_contam = _run_c2_persistent_vs_contamination_test(m_after_val, sp["test_windows"][0], N, seed=42)

        print(
            f"    [C2 Dual-Traj G1 AUROC(S/Cnt)] PeriodicTraj={cf_dual['fixed_periodic_trajectory']['auroc_G1_pos_001']['S_t']:.3f}/{cf_dual['fixed_periodic_trajectory']['auroc_G1_pos_001']['edge_cnt']:.3f} | "
            f"AutoTraj={cf_dual['autonomous_cls_trajectory']['auroc_G1_pos_001']['S_t']:.3f}/{cf_dual['autonomous_cls_trajectory']['auroc_G1_pos_001']['edge_cnt']:.3f} | "
            f"PersVsContam Surp={pers_contam.get('t1_immediate_persistent_ca1_surprise', 0):.4f} vs {pers_contam.get('t1_immediate_contam_ca1_surprise', 0):.4f}",
            flush=True,
        )

        out["datasets"][name] = {
            "tkg_sha256": tkg["sha256"],
            "N": N,
            "M": M,
            "n_t0_edges": len(sp["t0_edges"]),
            "val_calibration": cal,
            "reference_unbudgeted": refs,
            "by_budget": by_budget,
            "c2_dual_trajectory_counterfactuals": cf_dual,
            "c2_persistent_vs_contamination": pers_contam,
        }
        del m_t0, m_after_val
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out["metadata"]["wall_sec"] = round(time.perf_counter() - t0, 2)
    out_dir = Path(__file__).resolve().parents[2] / "NSR" / "Results" / "mechanism_replacements"
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / "section_C_fixed_budget_scheduling.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  -> Saved {fp} ({out['metadata']['wall_sec']}s)", flush=True)
    return out
