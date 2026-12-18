"""Official AnyBURL-23-1 External Baseline Benchmark (Transductive + Zero-Retrain Inductive).

Directly addresses External Checklist #2:
  * Downloads the official University of Mannheim AnyBURL-23-1 JAR.
  * Evaluates AnyBURL (10s and 60s rule mining) on the EXACT SAME deduplicated
    official splits (KINSHIP, WN18RR, FB15K-237) AND the EXACT SAME seed=42
    Partial-Inductive splits (identical support edges, zero rule retraining!)
    as HPR, using the EXACT SAME full-entity filtered tie-average evaluator
    (plus AnyBURL's native Eval MRR for cross-verification).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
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
from hpr.bench_map_guided_swr import paired_bootstrap_ci  # noqa: E402


ANYBURL_CACHE = Path(tempfile.gettempdir()) / "anyburl_official"


def ensure_anyburl_jar() -> Path:
    """Download and extract official AnyBURL-23-1 JAR from University of Mannheim."""
    ANYBURL_CACHE.mkdir(parents=True, exist_ok=True)
    jars = sorted(ANYBURL_CACHE.glob("AnyBURL*.jar"))
    if jars:
        return jars[-1]

    # Discover current download link from official page, with direct fallbacks
    candidate_urls: List[str] = []
    try:
        req = urllib.request.Request(
            "https://web.informatik.uni-mannheim.de/AnyBURL/",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
        for m in re.findall(r'href=["\']([^"\']*(?:AnyBURL[^"\']*\.(?:zip|jar)))["\']', html, flags=re.I):
            u = m if m.startswith("http") else f"https://web.informatik.uni-mannheim.de/AnyBURL/{m.lstrip('/')}"
            if u not in candidate_urls:
                candidate_urls.append(u)
    except Exception as e:
        print(f"  [warn] Could not scrape AnyBURL page ({e}); using fallback URLs.", flush=True)

    candidate_urls.extend([
        "https://web.informatik.uni-mannheim.de/AnyBURL/AnyBURL-23-1.zip",
        "https://web.informatik.uni-mannheim.de/AnyBURL/AnyBURL-23-1x.zip",
        "https://web.informatik.uni-mannheim.de/AnyBURL/AnyBURL-22.zip",
    ])

    last_err = None
    for url in candidate_urls:
        try:
            print(f"  Downloading {url} ...", flush=True)
            dst = ANYBURL_CACHE / Path(url).name
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as f:
                shutil.copyfileobj(resp, f)
            if dst.suffix.lower() == ".zip":
                with zipfile.ZipFile(dst, "r") as zf:
                    zf.extractall(ANYBURL_CACHE)
                jars = sorted(ANYBURL_CACHE.rglob("AnyBURL*.jar"))
                if jars:
                    target = ANYBURL_CACHE / jars[-1].name
                    if jars[-1] != target:
                        shutil.copy2(jars[-1], target)
                    print(f"  Ready: {target}", flush=True)
                    return target
            elif dst.suffix.lower() == ".jar" and dst.stat().st_size > 10_000:
                print(f"  Ready: {dst}", flush=True)
                return dst
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Failed to download official AnyBURL JAR: {last_err}")


def _write_triples_tsv(path: Path, triples: Sequence[Tuple[int, int, int]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for h, r, t in triples:
            f.write(f"ent_{int(h)}\trel_{int(r)}\tent_{int(t)}\n")


def _parse_and_eval_anyburl_predictions(
    pred_path: Path,
    test_triples: Sequence[Tuple[int, int, int]],
    all_known_tail: Mapping[Tuple[int, int], Set[int]],
    all_known_head: Mapping[Tuple[int, int], Set[int]],
    N: int,
) -> Dict[str, Any]:
    """Evaluate AnyBURL prediction file with BOTH exact full-entity filtered avg-tie AND AnyBURL-native 0-fallback."""
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing AnyBURL prediction file: {pred_path}")

    preds_map: Dict[Tuple[int, int, int], Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]] = {}
    with open(pred_path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f]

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
        head_line = lines[i + 1]
        tail_line = lines[i + 2]
        assert head_line.startswith("Heads:"), f"Unexpected AnyBURL head line: {head_line[:40]!r}"
        assert tail_line.startswith("Tails:"), f"Unexpected AnyBURL tail line: {tail_line[:40]!r}"
        i += 3

        def _parse_side(ln: str) -> List[Tuple[int, float]]:
            if ":" not in ln:
                return []
            body = ln.split(":", 1)[1].strip()
            if not body:
                return []
            toks = body.split("\t")
            res: List[Tuple[int, float]] = []
            for j in range(0, len(toks) - 1, 2):
                ek = toks[j].strip()
                if not ek.startswith("ent_"):
                    continue
                try:
                    res.append((int(ek.split("_", 1)[1]), float(toks[j + 1])))
                except ValueError:
                    continue
            return res

        preds_map[(h, r, t)] = (_parse_side(head_line), _parse_side(tail_line))

    def _score_side(
        cands: List[Tuple[int, float]],
        true_ent: int,
        known_set: Set[int],
    ) -> Tuple[float, float, int]:
        # Filter out other known true entities (keep true_ent)
        filtered = [(e, sc) for e, sc in cands if (e == true_ent or e not in known_set)]
        n_other_known = len(known_set - {true_ent})
        n_valid_total = max(1, N - n_other_known)

        true_sc: Optional[float] = None
        for e, sc in filtered:
            if e == true_ent:
                true_sc = sc
                break

        if true_sc is not None:
            strictly_greater = sum(1 for e, sc in filtered if e != true_ent and sc > true_sc)
            equal_others = sum(1 for e, sc in filtered if e != true_ent and sc == true_sc)
            rank_avg = 1.0 + strictly_greater + 0.5 * equal_others
            return rank_avg, 1.0 / rank_avg, 1
        else:
            # Unpredicted by AnyBURL:
            # (a) Full-entity avg-tie rank among all remaining unpredicted entities
            n_pred_other = len(filtered)
            rank_avg = n_pred_other + 0.5 * (1.0 + max(1, n_valid_total - n_pred_other))
            # (b) AnyBURL native Eval assigns 0.0 MRR if not in top-K
            return rank_avg, 0.0, 0

    t_ranks, h_ranks = [], []
    t_native_rr, h_native_rr = [], []
    t_cov, h_cov = 0, 0

    for h, r, t in test_triples:
        h_cands, t_cands = preds_map.get((h, r, t), ([], []))
        rt, rr_t_nat, ct = _score_side(t_cands, t, all_known_tail.get((h, r), set()))
        rh, rr_h_nat, ch = _score_side(h_cands, h, all_known_head.get((t, r), set()))
        t_ranks.append(rt)
        h_ranks.append(rh)
        t_native_rr.append(rr_t_nat)
        h_native_rr.append(rr_h_nat)
        t_cov += ct
        h_cov += ch

    rt_a = np.asarray(t_ranks, dtype=np.float64)
    rh_a = np.asarray(h_ranks, dtype=np.float64)

    def _summ(a: np.ndarray) -> Dict[str, float]:
        return {
            "MRR": round(float(np.mean(1.0 / a)), 4),
            "Hits@1": round(float(np.mean(a <= 1.0) * 100.0), 2),
            "Hits@3": round(float(np.mean(a <= 3.0) * 100.0), 2),
            "Hits@10": round(float(np.mean(a <= 10.0) * 100.0), 2),
        }

    tail_s = _summ(rt_a)
    head_s = _summ(rh_a)
    rr_tail = 1.0 / rt_a
    rr_head = 1.0 / rh_a
    rr_mean = 0.5 * (rr_tail + rr_head)
    mean_mrr = round(float(rr_mean.mean()), 4)
    native_tail_mrr = round(float(np.mean(t_native_rr)), 4)
    native_head_mrr = round(float(np.mean(h_native_rr)), 4)
    metrics = {
        "n_queries": len(test_triples),
        "tail": tail_s,
        "head": head_s,
        "mean_MRR": mean_mrr,
        "native_tail_MRR": native_tail_mrr,
        "native_mean_MRR": round(0.5 * (native_tail_mrr + native_head_mrr), 4),
        "tail_top100_coverage": round(t_cov / max(1, len(test_triples)), 4),
        "head_top100_coverage": round(h_cov / max(1, len(test_triples)), 4),
    }
    return metrics, rr_tail, rr_mean


def _run_anyburl_experiment(
    jar: Path,
    train_learn: Sequence[Tuple[int, int, int]],
    train_apply: Sequence[Tuple[int, int, int]],
    valid_triples: Sequence[Tuple[int, int, int]],
    test_triples: Sequence[Tuple[int, int, int]],
    all_known_tail: Mapping[Tuple[int, int], Set[int]],
    all_known_head: Mapping[Tuple[int, int], Set[int]],
    N: int,
    snapshots: Sequence[int],
    workers: int = 8,
) -> Dict[str, Any]:
    """Run AnyBURL Learn on train_learn, then Apply on train_apply -> test_triples for each snapshot."""
    work = Path(tempfile.mkdtemp(prefix="anyburl_run_"))
    try:
        p_tr_learn = work / "train_learn.txt"
        p_tr_apply = work / "train_apply.txt"
        p_va = work / "valid.txt"
        p_te = work / "test.txt"
        _write_triples_tsv(p_tr_learn, train_learn)
        _write_triples_tsv(p_tr_apply, train_apply)
        _write_triples_tsv(p_va, valid_triples)
        _write_triples_tsv(p_te, test_triples)

        rules_prefix = work / "rules"
        cfg_learn = work / "config-learn.properties"
        cfg_learn.write_text(
            f"PATH_TRAINING = {p_tr_learn}\n"
            f"PATH_OUTPUT = {rules_prefix}\n"
            f"SNAPSHOTS_AT = {','.join(str(s) for s in snapshots)}\n"
            f"WORKER_THREADS = {workers}\n",
            encoding="utf-8",
        )
        t0 = time.perf_counter()
        proc_l = subprocess.run(
            ["java", "-Xmx10G", "-cp", str(jar), "de.unima.ki.anyburl.Learn", str(cfg_learn)],
            capture_output=True,
            text=True,
            timeout=max(snapshots) + 180,
        )
        learn_wall = time.perf_counter() - t0
        # Note: official AnyBURL-23-1x exits with code 1 after writing snapshots ("Bye, bye.")
        if not any((work / f"rules-{s}").exists() for s in snapshots):
            raise RuntimeError(
                f"AnyBURL Learn produced no rules (rc={proc_l.returncode}): "
                f"stdout={proc_l.stdout[-500:]} stderr={proc_l.stderr[-300:]}"
            )

        snap_results: Dict[str, Any] = {"learn_wall_sec": round(learn_wall, 2)}
        snap_rrs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for s in snapshots:
            r_file = work / f"rules-{s}"
            if not r_file.exists():
                continue
            p_pred = work / f"preds-{s}"
            cfg_apply = work / "config-apply.properties"
            cfg_apply.write_text(
                f"PATH_TRAINING = {p_tr_apply}\n"
                f"PATH_VALID = {p_va}\n"
                f"PATH_TEST = {p_te}\n"
                f"PATH_RULES = {r_file}\n"
                f"PATH_OUTPUT = {p_pred}\n"
                f"TOP_K_OUTPUT = 100\n"
                f"WORKER_THREADS = {workers}\n",
                encoding="utf-8",
            )
            ta0 = time.perf_counter()
            proc_a = subprocess.run(
                ["java", "-Xmx10G", "-cp", str(jar), "de.unima.ki.anyburl.Apply", str(cfg_apply)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            apply_wall = time.perf_counter() - ta0
            if not p_pred.exists() or p_pred.stat().st_size == 0:
                raise RuntimeError(
                    f"AnyBURL Apply ({s}s) produced no predictions (rc={proc_a.returncode}): "
                    f"stdout={proc_a.stdout[-500:]} stderr={proc_a.stderr[-300:]}"
                )
            metrics, rr_t, rr_m = _parse_and_eval_anyburl_predictions(
                p_pred, test_triples, all_known_tail, all_known_head, N
            )
            metrics["apply_wall_sec"] = round(apply_wall, 2)
            with open(r_file, "r", encoding="utf-8") as rf:
                metrics["n_rules"] = sum(1 for _ in rf)
            snap_results[f"anyburl_{s}s"] = metrics
            snap_rrs[f"anyburl_{s}s"] = (rr_t, rr_m)
        return snap_results, snap_rrs
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _build_head_known(
    train: Sequence[Tuple[int, int, int]],
    valid: Sequence[Tuple[int, int, int]],
    test: Sequence[Tuple[int, int, int]],
) -> Dict[Tuple[int, int], Set[int]]:
    known: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for split in (train, valid, test):
        for h, r, t in split:
            known[(int(t), int(r))].add(int(h))
    return known


@torch.no_grad()
def _eval_hpr_per_query_rr(
    model: HPRModel,
    triples: Sequence[Tuple[int, int, int]],
    known: Mapping[Tuple[int, int], Set[int]],
    bs: int,
) -> Tuple[Dict[str, float], np.ndarray]:
    dev = model.device
    N = model.N
    arr = np.ascontiguousarray(triples, dtype=np.int32)
    dh = torch.from_numpy(arr[:, 0]).to(dev)
    dr = torch.from_numpy(arr[:, 1]).to(dev)
    dt = torch.from_numpy(arr[:, 2]).to(dev, dtype=torch.int64)
    ranks = np.empty(len(arr), dtype=np.float64)
    for s0 in range(0, len(arr), bs):
        s1 = min(len(arr), s0 + bs)
        B = s1 - s0
        bi = torch.arange(B, device=dev)
        tgt = dt[s0:s1]
        sc = model.cortex.score_batch_gpu(dh[s0:s1], dr[s0:s1], use_learned_weights=True)
        ts = sc[bi, tgt].clone()
        for j in range(B):
            kn = known.get((int(arr[s0 + j, 0]), int(arr[s0 + j, 1])))
            if kn:
                mids = [int(x) for x in kn if int(x) != int(arr[s0 + j, 2]) and int(x) < N]
                if mids:
                    sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
        sc[bi, tgt] = ts
        gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
        eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
        ranks[s0:s1] = (1.0 + gt + 0.5 * eq).cpu().numpy()
    rr = 1.0 / ranks
    summ = {
        "MRR": round(float(rr.mean()), 4),
        "Hits@1": round(float((ranks <= 1.0).mean() * 100.0), 2),
        "Hits@3": round(float((ranks <= 3.0).mean() * 100.0), 2),
        "Hits@10": round(float((ranks <= 10.0).mean() * 100.0), 2),
    }
    return summ, rr


def _eval_hpr_both_directions(
    model: HPRModel,
    test_triples: Sequence[Tuple[int, int, int]],
    all_known_tail: Mapping[Tuple[int, int], Set[int]],
    all_known_head: Mapping[Tuple[int, int], Set[int]],
    M: int,
    bs: int,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    m_t, rr_t = _eval_hpr_per_query_rr(model, test_triples, all_known_tail, bs)
    inv_test = [(t, r + M, h) for h, r, t in test_triples]
    inv_known = {(t, r + M): hs for (t, r), hs in all_known_head.items()}
    m_h, rr_h = _eval_hpr_per_query_rr(model, inv_test, inv_known, bs)
    rr_mean = 0.5 * (rr_t + rr_h)
    return {
        "tail": m_t,
        "head": m_h,
        "mean_MRR": round(float(rr_mean.mean()), 4),
    }, rr_t, rr_mean


def main() -> None:
    jar = ensure_anyburl_jar()
    workers = min(8, max(2, os.cpu_count() or 4))
    results: Dict[str, Any] = {
        "jar": jar.name,
        "workers": workers,
        "transductive": {},
        "partial_inductive_seed42": {},
    }

    for name in ("KINSHIP", "WN18RR", "FB15K-237"):
        print(f"\n=== AnyBURL-23-1 vs HPR on {name} ===", flush=True)
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train_all = list(dict.fromkeys(data["train"]))
        valid_all = list(dict.fromkeys(data["valid"]))
        test_all = list(dict.fromkeys(data["test"]))
        known_t = build_filter_known(train_all, valid_all, test_all)
        known_h = _build_head_known(train_all, valid_all, test_all)
        bs = 64 if N > 30_000 else 128
        gdim = 192 if N > 500 else min(96, max(8, N - 2))
        cfg = HPRConfig(grid_dim=gdim)
        snaps = (10,) if name == "KINSHIP" else (10, 60)

        # 1. Official Transductive
        t0 = time.perf_counter()
        hpr = HPRModel(N, M, cfg).fit(train_all, seed=42, consolidate_pc=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        hpr_fit_s = time.perf_counter() - t0
        te_tr0 = time.perf_counter()
        hpr_tr, rr_hpr_tr_t, rr_hpr_tr_m = _eval_hpr_both_directions(hpr, test_all, known_t, known_h, M, bs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        hpr_tr["fit_sec"] = round(hpr_fit_s, 2)
        hpr_tr["eval_sec"] = round(time.perf_counter() - te_tr0, 2)
        del hpr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ab_tr, ab_tr_rrs = _run_anyburl_experiment(
            jar, train_all, train_all, valid_all, test_all, known_t, known_h, N, snaps, workers
        )
        head_cl_tr = np.asarray([h for h, _r, _t in test_all], dtype=np.int64)
        sig_tr = {}
        for sk, (ab_rt, ab_rm) in ab_tr_rrs.items():
            sig_tr[f"hpr_vs_{sk}_mean"] = paired_bootstrap_ci(rr_hpr_tr_m, ab_rm, clusters=head_cl_tr)
            sig_tr[f"hpr_vs_{sk}_tail"] = paired_bootstrap_ci(rr_hpr_tr_t, ab_rt, clusters=head_cl_tr)
        results["transductive"][name] = {"hpr": hpr_tr, **ab_tr, "paired_sig": sig_tr}
        print(
            f"  [Transductive {name:9s}] HPR({hpr_fit_s:.1f}s): Tail={hpr_tr['tail']['MRR']:.4f} Mean={hpr_tr['mean_MRR']:.4f} | "
            + " | ".join(
                f"AB-{s}s: Tail={ab_tr[f'anyburl_{s}s']['tail']['MRR']:.4f} Mean={ab_tr[f'anyburl_{s}s']['mean_MRR']:.4f} "
                f"(p_mean={sig_tr[f'hpr_vs_anyburl_{s}s_mean']['p_value']:.4f})"
                for s in snaps if f"anyburl_{s}s" in ab_tr
            ),
            flush=True,
        )

        # 2. Exact Seed=42 Partial-Inductive (Frozen Rules + Identical Support Edges!)
        rng = np.random.default_rng(42)
        deg_all = defaultdict(int)
        for h, _, t in train_all:
            deg_all[h] += 1
            deg_all[t] += 1
        elig = [e for e, d in deg_all.items() if d >= 2]
        held = set(int(x) for x in rng.choice(elig, size=max(5, int(0.20 * len(elig))), replace=False))
        train_seen = [(h, r, t) for h, r, t in train_all if (h not in held and t not in held)]
        support = [(h, r, t) for h, r, t in train_all if (h in held or t in held)]
        test_ind = [(h, r, t) for h, r, t in test_all if (h in held or t in held)]

        # HPR zero-retrain projection + exact end-to-end eval timing
        t1 = time.perf_counter()
        hpr_i = HPRModel(N, M, cfg).fit(train_seen, seed=42, consolidate_pc=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tp0 = time.perf_counter()
        hpr_i.inductive_project(N, support, disjoint_graph=False, seed=42)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        proj_s = time.perf_counter() - tp0
        te0 = time.perf_counter()
        hpr_ind, rr_hpr_ind_t, rr_hpr_ind_m = _eval_hpr_both_directions(hpr_i, test_ind, known_t, known_h, M, bs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        eval_s = time.perf_counter() - te0
        hpr_ind["fit_seen_sec"] = round(time.perf_counter() - t1, 2)
        hpr_ind["proj_sec"] = round(proj_s, 4)
        hpr_ind["eval_sec"] = round(eval_s, 4)
        hpr_ind["total_ind_sec"] = round(proj_s + eval_s, 4)
        del hpr_i
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # AnyBURL frozen rules (learned ONLY on train_seen, applied to train_seen + support!)
        ab_ind, ab_ind_rrs = _run_anyburl_experiment(
            jar, train_seen, train_seen + support, valid_all, test_ind, known_t, known_h, N, snaps, workers
        )
        head_cl_ind = np.asarray([h for h, _r, _t in test_ind], dtype=np.int64)
        sig_ind = {}
        for sk, (ab_rt, ab_rm) in ab_ind_rrs.items():
            sig_ind[f"hpr_vs_{sk}_mean"] = paired_bootstrap_ci(rr_hpr_ind_m, ab_rm, clusters=head_cl_ind)
            sig_ind[f"hpr_vs_{sk}_tail"] = paired_bootstrap_ci(rr_hpr_ind_t, ab_rt, clusters=head_cl_ind)
        results["partial_inductive_seed42"][name] = {
            "n_held_entities": len(held),
            "n_eligible_deg2": len(elig),
            "held_of_total_N_pct": round(100.0 * len(held) / max(1, N), 2),
            "n_support_edges": len(support),
            "n_test_ind": len(test_ind),
            "hpr_zero_retrain": hpr_ind,
            **ab_ind,
            "paired_sig": sig_ind,
        }
        print(
            f"  [Inductive    {name:9s}] HPR-ZeroRetrain({proj_s:.3f}s): Tail={hpr_ind['tail']['MRR']:.4f} Mean={hpr_ind['mean_MRR']:.4f} | "
            + " | ".join(
                f"AB-Frozen-{s}s: Tail={ab_ind[f'anyburl_{s}s']['tail']['MRR']:.4f} Mean={ab_ind[f'anyburl_{s}s']['mean_MRR']:.4f} "
                f"(p_mean={sig_ind[f'hpr_vs_anyburl_{s}s_mean']['p_value']:.4f}, p_tail={sig_ind[f'hpr_vs_anyburl_{s}s_tail']['p_value']:.4f})"
                for s in snaps if f"anyburl_{s}s" in ab_ind
            ),
            flush=True,
        )

    out_path = ROOT / "NSR" / "Results" / "hpr_bench_anyburl.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
