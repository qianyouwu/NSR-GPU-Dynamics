"""Benchmark 4 & 5: Standard 8-KG Link Prediction, 4-Subsystem Ablations & PC Contradiction Audit.

Evaluates HPR (zero backpropagation!) under the exact filtered tail-prediction protocol across:
  * Standard 5 KGs: NATIONS, KINSHIP, WN18RR, FB15K-237, YAGO3-10
  * Large 3 KGs:    CoDEx-L, DB100K, Hetionet (exact same 5,000-query protocol as benchmark_large_kgs.py)
  * 4-Subsystem Ablations (CA3-only, Discrete-only, Continuous-Map-only, HPR-Prior, HPR-Full)
  * Native Predictive-Coding Contradiction & Noise Audit (10% & 20% poisoning on KINSHIP, WN18RR, FB15K-237)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRModel  # noqa: E402
from large_kg_loader import LARGE_DATASETS, build_filter_known_complete, load_large_dataset  # noqa: E402


def _roc_auc_and_ap(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float, float]:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0, 0.0
    # AUROC with average tie ranks
    order_asc = np.argsort(y_score)
    ranks = np.empty_like(order_asc, dtype=np.float64)
    s_sorted = y_score[order_asc]
    i, n = 0, len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order_asc[i:j]] = 0.5 * (i + 1 + j)
        i = j
    auroc = (float(ranks[y_true == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Average Precision & Precision@K (K = n_pos)
    order_desc = np.argsort(-y_score, kind="mergesort")
    yt_desc = y_true[order_desc]
    tp = np.cumsum(yt_desc)
    prec = tp / np.arange(1, n + 1, dtype=np.float64)
    ap = float(prec[yt_desc == 1].sum() / n_pos)
    p_at_k = float(yt_desc[:n_pos].mean())
    return auroc, ap, p_at_k


def _load_any_kg(name: str, eval_size: int, seed: int) -> Tuple[int, int, List[Tuple[int, int, int]], List[Tuple[int, int, int]], Dict]:
    if name in LARGE_DATASETS:
        data = load_large_dataset(name, eval_size=eval_size, seed=seed)
        known = build_filter_known_complete(data, "test")
        return data["N"], data["M"], list(data["train"]), list(data["test"]), known
    data = load_dataset(name, None)
    known = build_filter_known(data["train"], data["valid"], data["test"])
    return data["N"], data["M"], list(data["train"]), list(data["test"]), known


def run_kg_benchmark(
    datasets: List[str],
    seeds: List[int],
    eval_size: int,
    run_ablations: bool,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ablation_targets = {"KINSHIP", "WN18RR", "FB15K-237", "YAGO3-10"}

    for name in datasets:
        print(f"\n=== Benchmark 4: {name} (seeds={seeds}) ===", flush=True)
        seed_runs: List[Dict[str, Any]] = []
        abl_summary: Dict[str, Any] = {}

        for si, seed in enumerate(seeds):
            N, M, train, test, known = _load_any_kg(name, eval_size=eval_size, seed=seed)
            bs = 64 if N > 40_000 else 128
            # Auto-size grid_dim cleanly for tiny vs huge KGs
            gdim = min(192, max(8, N - 2)) if N <= 250 else 192
            cfg = HPRConfig(grid_dim=gdim)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            model = HPRModel(N, M, cfg).fit(train, seed=seed, consolidate_pc=True, verbose=(si == 0))
            metrics = model.evaluate_filtered_gpu(test, known, batch_size=bs)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

            run_rec = {
                "seed": seed,
                "N": N,
                "M": M,
                "n_train": len(train),
                "n_test": len(test),
                "grid_dim": model.ca1_ec.d,
                "n_binary_rules": int(model.pfc_bg.n_binary_rules),
                "peak_vram_gb": round(peak_gb, 3),
                "timing": {k: round(float(v), 3) for k, v in model.timing.items()},
                "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
                "W_pc_mean": [round(float(x), 3) for x in model.cortex.W_pc.mean(dim=0).cpu().tolist()],
            }
            seed_runs.append(run_rec)
            print(
                f"  [{name} seed={seed}] MRR={metrics['MRR']:.4f} H@1={metrics['Hits@1']:.2f} "
                f"H@3={metrics['Hits@3']:.2f} H@10={metrics['Hits@10']:.2f} Cov={metrics['TargetCov']:.1f}% | "
                f"train={model.timing['total_train_s']:.2f}s eval={metrics['eval_sec']:.2f}s peak={peak_gb:.2f}GB",
                flush=True,
            )

            # Run 4-Subsystem Ablation on first seed for target KGs
            if run_ablations and si == 0 and name in ablation_targets:
                print(f"  Running 4-subsystem ablation on {name}...", flush=True)
                abl_configs = [
                    ("CA3_only", [1, 0, 0, 0, 0, 0, 1], True),
                    ("Discrete_CA3_plus_Ripple", [1, 1, 1, 0, 0, 0, 1], True),
                    ("Continuous_CA1_EC_Map_only", [0, 0, 0, 1, 1, 1, 0], True),
                    ("HPR_DualStream_Prior", None, False),
                    ("HPR_Full_PC_Consolidated", None, True),
                ]
                for aname, mask, use_w in abl_configs:
                    am = model.evaluate_filtered_gpu(test, known, batch_size=bs, ablation_mask=mask, use_learned_weights=use_w)
                    abl_summary[aname] = {k: round(float(v), 4) for k, v in am.items() if k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")}
                    print(
                        f"    {aname:28s}: MRR={am['MRR']:.4f} H@1={am['Hits@1']:.2f} "
                        f"H@10={am['Hits@10']:.2f} Cov={am['TargetCov']:.1f}%",
                        flush=True,
                    )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Aggregate across seeds
        agg = {}
        for k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov"):
            vals = [r["metrics"][k] for r in seed_runs]
            agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        agg["train_sec_mean"] = round(float(np.mean([r["timing"]["total_train_s"] for r in seed_runs])), 3)
        agg["eval_sec_mean"] = round(float(np.mean([r["metrics"]["eval_sec"] for r in seed_runs])), 3)
        agg["peak_vram_gb_max"] = round(float(np.max([r["peak_vram_gb"] for r in seed_runs])), 3)
        out[name] = {"aggregate": agg, "seeds": seed_runs, "ablations": abl_summary}
    return out


def run_contradiction_audit_bench(datasets: List[str]) -> Dict[str, Any]:
    print("\n=== Benchmark 5: Native Predictive-Coding Contradiction & Noise Audit ===", flush=True)
    results: Dict[str, Any] = {}
    for name in datasets:
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        clean_train = list(dict.fromkeys(data["train"]))
        # Strictly exclude ALL known true triples (train | valid | test) from synthetic poison!
        all_known_set = set(clean_train) | set(data["valid"]) | set(data["test"])
        known = build_filter_known(data["train"], data["valid"], data["test"])
        test = data["test"]
        bs = 64 if N > 30_000 else 128

        ds_res: Dict[str, Any] = {}
        for rate in (0.10, 0.20):
            rng = np.random.default_rng(int(42 + rate * 1000))
            n_bad = max(10, int(len(clean_train) * rate))
            # Half contradictory inversions/swaps (t, r, h) or (h, r', t), half random cross-entity noise!
            bad: List[Tuple[int, int, int]] = []
            bad_set = set()
            order = rng.permutation(len(clean_train))
            for idx in order:
                if len(bad) >= n_bad // 2:
                    break
                h, r, t = clean_train[int(idx)]
                cand = (t, r, h) if rng.random() < 0.6 else (h, int(rng.integers(0, M)), t)
                if cand[0] != cand[2] and cand not in all_known_set and cand not in bad_set:
                    bad.append(cand)
                    bad_set.add(cand)
            while len(bad) < n_bad:
                h = int(rng.integers(0, N))
                t = int(rng.integers(0, N))
                r = int(rng.integers(0, M))
                cand = (h, r, t)
                if h != t and cand not in all_known_set and cand not in bad_set:
                    bad.append(cand)
                    bad_set.add(cand)

            poisoned = clean_train + bad
            y_true = np.array([0] * len(clean_train) + [1] * len(bad), dtype=np.int32)

            cfg = HPRConfig(grid_dim=min(192, max(8, N - 2)))
            model = HPRModel(N, M, cfg).fit(poisoned, seed=42, consolidate_pc=True)
            m_poison = model.evaluate_filtered_gpu(test, known, batch_size=bs)

            # Strictly UNIFORM subsample (preserving exact true poison base rate — ZERO class-ratio skew!)
            if len(poisoned) > 30_000:
                aud_idx = rng.choice(len(poisoned), size=30_000, replace=False)
                aud_triples = [poisoned[int(i)] for i in aud_idx]
                aud_y = y_true[aud_idx]
            else:
                aud_triples = poisoned
                aud_y = y_true
            true_base_rate = float(aud_y.mean())

            t_a0 = time.perf_counter()
            aud = model.audit_contradictions(aud_triples, batch_size=bs)
            aud_s = time.perf_counter() - t_a0
            auroc, ap, p_at_k = _roc_auc_and_ap(aud_y, aud["anomaly_energy"])

            # Honest baselines on the exact same audited sample:
            # 1) Degree-heuristic baseline: anomaly = -(log(1 + deg(h)) + log(1 + deg(t)))
            deg_ent = np.zeros(N, dtype=np.float64)
            for hh, _, tt in poisoned:
                deg_ent[hh] += 1.0
                deg_ent[tt] += 1.0
            deg_anom = np.array([-(np.log1p(deg_ent[hh]) + np.log1p(deg_ent[tt])) for hh, _, tt in aud_triples])
            deg_auroc, deg_ap, deg_pk = _roc_auc_and_ap(aud_y, deg_anom)
            # 2) Anti-Hebbian CA3 W_RR^- only baseline (without continuous CA1-EC LOO!)
            excl_auroc, excl_ap, excl_pk = _roc_auc_and_ap(aud_y, aud["inh_excl"])

            # Prune top n_bad flagged triples (when full audit ran) and measure clean-test MRR recovery!
            pruned_mrr = None
            if len(aud_triples) == len(poisoned):
                top_bad = set(np.argsort(-aud["anomaly_energy"])[:n_bad].tolist())
                pruned_train = [t for i, t in enumerate(poisoned) if i not in top_bad]
                model_clean = HPRModel(N, M, cfg).fit(pruned_train, seed=42, consolidate_pc=True)
                m_pruned = model_clean.evaluate_filtered_gpu(test, known, batch_size=bs)
                pruned_mrr = round(float(m_pruned["MRR"]), 4)
                del model_clean

            ds_res[f"poison_{int(rate*100)}pct"] = {
                "n_clean": len(clean_train),
                "n_bad": len(bad),
                "n_audited": len(aud_triples),
                "true_base_rate_pct": round(true_base_rate * 100.0, 2),
                "audit_sec": round(aud_s, 3),
                "AUROC": round(auroc, 4),
                "AP": round(ap, 4),
                "Precision_at_K": round(p_at_k * 100.0, 2),
                "enrichment_vs_true_base": round(p_at_k / max(1e-9, true_base_rate), 2),
                "baseline_degree": {"AUROC": round(deg_auroc, 4), "AP": round(deg_ap, 4), "P@K": round(deg_pk * 100.0, 2)},
                "baseline_ca3_excl_only": {"AUROC": round(excl_auroc, 4), "AP": round(excl_ap, 4), "P@K": round(excl_pk * 100.0, 2)},
                "poisoned_test_MRR": round(float(m_poison["MRR"]), 4),
                "pruned_test_MRR": pruned_mrr,
            }
            print(
                f"  [{name} poison={int(rate*100)}% (base={true_base_rate*100:.2f}%)] "
                f"HPR AUROC={auroc:.4f} AP={ap:.4f} P@K={p_at_k*100:.1f}% ({p_at_k/max(1e-9,true_base_rate):.2f}x) | "
                f"Deg-Base AUROC={deg_auroc:.4f} | Excl-Only AUROC={excl_auroc:.4f} | "
                f"test MRR poisoned={m_poison['MRR']:.4f}"
                + (f" -> pruned={pruned_mrr:.4f}" if pruned_mrr is not None else ""),
                flush=True,
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        results[name] = ds_res
    return results


def run_bidirectional_std_eval(datasets: List[str], seed: int = 42) -> Dict[str, Any]:
    """Compute BOTH NSR-protocol Tail-Only AND standard KGE Mean(Head + Tail) filtered MRR!"""
    print("\n=== Standard KGE Bidirectional (Head + Tail Mean) vs Tail-Only Evaluation ===", flush=True)
    res: Dict[str, Any] = {}
    for name in datasets:
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train, valid, test = data["train"], data["valid"], data["test"]
        known_tail = build_filter_known(train, valid, test)
        # Build exact inverse filter for head prediction (?, r, t) <=> (t, r + M, ?)
        inv_all = [(t, r + M, h) for (h, r, t) in (train + valid + test)]
        known_head = build_filter_known(inv_all)
        test_inv = [(t, r + M, h) for (h, r, t) in test]

        bs = 64 if N > 40_000 else 128
        gdim = min(192, max(8, N - 2)) if N <= 250 else 192
        model = HPRModel(N, M, HPRConfig(grid_dim=gdim)).fit(train, seed=seed, consolidate_pc=True)
        m_tail = model.evaluate_filtered_gpu(test, known_tail, batch_size=bs)
        m_head = model.evaluate_filtered_gpu(test_inv, known_head, batch_size=bs)

        # Compute discrete-reachable vs discrete-unreachable subset MRR & Macro-Relation MRR on tail test!
        te = np.ascontiguousarray(test, dtype=np.int32)
        dev = model.device
        d_h = torch.from_numpy(np.ascontiguousarray(te[:, 0])).to(dev)
        d_r = torch.from_numpy(np.ascontiguousarray(te[:, 1])).to(dev)
        d_t = torch.from_numpy(np.ascontiguousarray(te[:, 2])).to(dev, dtype=torch.int64)
        n_te = len(te)
        rk_full = np.empty(n_te, dtype=np.float64)
        is_disc_reach = np.zeros(n_te, dtype=bool)
        for s0 in range(0, n_te, bs):
            s1 = min(n_te, s0 + bs)
            B = s1 - s0
            ch = model.cortex.compute_channel_tensors_gpu(d_h[s0:s1], d_r[s0:s1])
            bi = torch.arange(B, device=dev)
            tgt = d_t[s0:s1]
            disc_sc = ch[0][bi, tgt] + ch[1][bi, tgt] + ch[2][bi, tgt]
            is_disc_reach[s0:s1] = (disc_sc > 0.0).cpu().numpy()
            W = model.cortex.W_pc[d_r[s0:s1].to(torch.int64)]
            sc = torch.zeros_like(ch[0])
            for ci in range(7):
                sc.addcmul_(ch[ci], W[:, ci : ci + 1])
            ts = sc[bi, tgt].clone()
            for j in range(B):
                kn = known_tail.get((int(te[s0 + j, 0]), int(te[s0 + j, 1])))
                if kn:
                    tj = int(te[s0 + j, 2])
                    mids = [int(x) for x in kn if int(x) != tj and int(x) < N]
                    if mids:
                        sc[j, torch.tensor(mids, dtype=torch.int64, device=dev)] = -1e9
            sc[bi, tgt] = ts
            gt = (sc > ts[:, None]).sum(dim=1).to(torch.float64)
            eq = ((sc == ts[:, None]).sum(dim=1) - 1).clamp(min=0).to(torch.float64)
            rk_full[s0:s1] = (1.0 + gt + 0.5 * eq).cpu().numpy()

        rr_all = 1.0 / rk_full
        reach_mrr = float(rr_all[is_disc_reach].mean()) if is_disc_reach.any() else 0.0
        unreach_mrr = float(rr_all[~is_disc_reach].mean()) if (~is_disc_reach).any() else 0.0
        unreach_h10 = float((rk_full[~is_disc_reach] <= 10.0).mean() * 100.0) if (~is_disc_reach).any() else 0.0
        rel_mrrs = [float(rr_all[te[:, 1] == r].mean()) for r in range(M) if (te[:, 1] == r).any()]
        macro_rel_mrr = float(np.mean(rel_mrrs)) if rel_mrrs else 0.0

        mean_mrr = 0.5 * (m_tail["MRR"] + m_head["MRR"])
        mean_h1 = 0.5 * (m_tail["Hits@1"] + m_head["Hits@1"])
        mean_h3 = 0.5 * (m_tail["Hits@3"] + m_head["Hits@3"])
        mean_h10 = 0.5 * (m_tail["Hits@10"] + m_head["Hits@10"])
        res[name] = {
            "tail_only": {k: round(float(m_tail[k]), 4) for k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "head_only": {k: round(float(m_head[k]), 4) for k in ("MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov")},
            "mean_head_tail": {
                "MRR": round(mean_mrr, 4),
                "Hits@1": round(mean_h1, 2),
                "Hits@3": round(mean_h3, 2),
                "Hits@10": round(mean_h10, 2),
            },
            "tail_macro_relation_MRR": round(macro_rel_mrr, 4),
            "tail_subset_breakdown": {
                "discrete_reachable_pct": round(float(is_disc_reach.mean() * 100.0), 2),
                "discrete_reachable_MRR": round(reach_mrr, 4),
                "discrete_unreachable_pct": round(float((~is_disc_reach).mean() * 100.0), 2),
                "discrete_unreachable_MRR": round(unreach_mrr, 4),
                "discrete_unreachable_H10": round(unreach_h10, 2),
            },
        }
        print(
            f"  [{name:10s}] Tail={m_tail['MRR']:.4f} | Head={m_head['MRR']:.4f} | "
            f"Mean(H+T)={mean_mrr:.4f} (H@10={mean_h10:.1f}%) | MacroRel={macro_rel_mrr:.4f} | "
            f"Reach({is_disc_reach.mean()*100:.1f}%)={reach_mrr:.4f} vs Unreach({(~is_disc_reach).mean()*100:.1f}%)={unreach_mrr:.4f} (H@10={unreach_h10:.1f}%)",
            flush=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=["NATIONS", "KINSHIP", "WN18RR", "FB15K-237", "YAGO3-10"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--eval-size", type=int, default=5000)
    p.add_argument("--ablations", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--audit-datasets", nargs="+", default=["KINSHIP", "WN18RR", "FB15K-237"])
    p.add_argument("--bidirectional", action="store_true")
    p.add_argument("--out", type=str, default="NSR/Results/hpr_bench_standard_kgs.json")
    args = p.parse_args()

    out: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    if args.datasets:
        out["datasets"] = run_kg_benchmark(args.datasets, args.seeds, args.eval_size, args.ablations)
    if args.bidirectional:
        out["bidirectional_head_tail"] = run_bidirectional_std_eval(
            args.datasets if args.datasets else ["NATIONS", "KINSHIP", "WN18RR", "FB15K-237", "YAGO3-10"]
        )
    if args.audit:
        out["contradiction_audit"] = run_contradiction_audit_bench(args.audit_datasets)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Standard KG results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
