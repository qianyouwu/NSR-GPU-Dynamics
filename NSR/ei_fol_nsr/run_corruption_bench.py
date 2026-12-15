"""Suite 3: Contradiction & Noise Robustness Stress Test (Paper §5 Open Problem).

Evaluates EI-NSR under two corruption regimes across multiple real KGs
(NATIONS, KINSHIP, WN18RR, FB15K-237) at corruption rates 5%, 10%, 20%, 30%:

  * Regime A (Random Noise Triples): random corrupted (h, r, t') triples added to train.
  * Regime B (Adversarial Contradictory Triples): triples violating learned anti-Hebbian
    exclusions / asymmetries (e.g., flipping (h, r, t) -> (t, r, h) on asymmetric relations
    or injecting mutually exclusive relations on observed (h, t) pairs!).

Measures:
  1. Unsupervised Corruption / Contradiction Detection AUROC and Average Precision (AP),
     ablating full E/I Anomaly Energy vs individual channels (inh_excl, type_compat, supp_loo).
  2. Filtered Link-Prediction MRR robustness on the clean test split:
     - Original NSR (baseline_2hop & sum_3hop) on corrupted train
     - EI-NSR (raw on corrupted train)
     - EI-NSR + E/I Predictive-Coding Synaptic Pruning (prune top flagged anomalies & re-consolidate!)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
for p in (_ROOT / "NSR", _ROOT / "NSR" / "NSR_assistant"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from NSR_Dynamic_Scalable import NSRConfig  # noqa: E402
from ei_fol_nsr import EIFOLConfig, EINSRModel  # noqa: E402


def _auroc_ap(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Exact AUROC and Average Precision without external sklearn dependency."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0
    # Sort descending by score; handle ties via average rank for AUROC
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    # Exact AUROC via Mann-Whitney U with tie handling
    # Compute average rank (1-indexed ascending -> reverse for descending)
    asc_order = np.argsort(s, kind="mergesort")
    s_asc = s[asc_order]
    y_asc = y[asc_order]
    n = len(s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_asc[j] == s_asc[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    u_stat = ranks[y_asc == 1].sum() - n_pos * (n_pos + 1) / 2.0
    auroc = float(u_stat / (n_pos * n_neg))

    # Average Precision
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, n + 1, dtype=np.float64)
    ap = float((prec * y_sorted).sum() / n_pos)
    return auroc, ap


def _inject_corruptions(
    clean_train: Sequence[Tuple[int, int, int]],
    N: int,
    M: int,
    rate: float,
    regime: str,
    seed: int,
    w_rr_neg_clean: np.ndarray,
) -> Tuple[List[Tuple[int, int, int]], np.ndarray]:
    """Inject ``rate * len(clean_train)`` corrupted triples; returns (poisoned_triples, is_corrupt_mask)."""
    rng = np.random.default_rng(seed)
    clean_list = [(int(h), int(r), int(t)) for h, r, t in clean_train]
    existing = set(clean_list)
    n_add = max(1, int(round(len(clean_list) * rate)))

    added: List[Tuple[int, int, int]] = []
    if regime == "random":
        # Corrupt either head or tail randomly
        idx_pool = rng.integers(0, len(clean_list), size=n_add * 4)
        for idx in idx_pool.tolist():
            if len(added) >= n_add:
                break
            h, r, t = clean_list[idx]
            if rng.random() < 0.5:
                t2 = int(rng.integers(0, N))
                cand = (h, r, t2)
            else:
                h2 = int(rng.integers(0, N))
                cand = (h2, r, t)
            if cand[0] != cand[2] and cand not in existing:
                existing.add(cand)
                added.append(cand)
    elif regime == "contradiction":
        # Prefer injecting direct anti-Hebbian contradictions on observed (h, t) pairs:
        #   - If W_RR_neg[r_obs, r_bad] > 0 (forward r_bad < M): inject (h, r_bad, t)!
        #   - If W_RR_neg[r_obs, r_obs + M] > 0 (asymmetry): inject reversed (t, r_obs, h)!
        # Fall back to type-plausible relation swap if a graph has few strict exclusions.
        excl_map: Dict[int, List[int]] = {}
        for rp in range(M):
            bad_fwds = [rk for rk in range(M) if rk != rp and w_rr_neg_clean[rp, rk] >= 0.3]
            if w_rr_neg_clean[rp, rp + M] >= 0.3:
                bad_fwds.append(-1)  # sentinel: reverse (t, rp, h)
            if bad_fwds:
                excl_map[rp] = bad_fwds

        perm = rng.permutation(len(clean_list))
        for idx in perm.tolist():
            if len(added) >= n_add:
                break
            h, r, t = clean_list[idx]
            choices = excl_map.get(r)
            if not choices:
                continue
            pick = choices[int(rng.integers(len(choices)))]
            cand = (t, r, h) if pick == -1 else (h, pick, t)
            if cand[0] != cand[2] and cand not in existing:
                existing.add(cand)
                added.append(cand)

        # Fill remainder with plausible-endpoint wrong-relation swaps if needed
        if len(added) < n_add:
            perm2 = rng.permutation(len(clean_list))
            for idx in perm2.tolist():
                if len(added) >= n_add:
                    break
                h, r, t = clean_list[idx]
                r2 = int(rng.integers(0, M))
                cand = (h, r2, t) if r2 != r else (t, r, h)
                if cand[0] != cand[2] and cand not in existing:
                    existing.add(cand)
                    added.append(cand)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    poisoned = clean_list + added
    labels = np.zeros(len(poisoned), dtype=np.int32)
    labels[len(clean_list) :] = 1
    return poisoned, labels


def _default_cfg_for(name: str) -> Tuple[NSRConfig, bool]:
    if name == "NATIONS":
        return NSRConfig(
            T_thresh=0.0226, W_RR_sigmoid_k=0.215, C_activity_threshold=0.75,
            C_rule_threshold=0.3028, C_min_support=7, C_hebbian_mode="ema",
            alpha=0.2919, C_max_hop=3, C_lhop_walks_per_edge=64,
        ), True
    if name == "KINSHIP":
        return NSRConfig(C_max_hop=3, C_min_support=0, C_rule_threshold=0.1, alpha=0.5), False
    return NSRConfig(C_max_hop=3, C_min_support=3, C_rule_threshold=0.05), False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="NATIONS,KINSHIP,WN18RR,FB15K-237")
    parser.add_argument("--rates", type=str, default="0.05,0.10,0.20,0.30")
    parser.add_argument("--regimes", type=str, default="random,contradiction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="NSR/Results/ei_corruption_robustness.json")
    args = parser.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    rates = [float(x.strip()) for x in args.rates.split(",") if x.strip()]
    regimes = [x.strip() for x in args.regimes.split(",") if x.strip()]

    out: Dict[str, Any] = {
        "env": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "seed": args.seed,
            "rates": rates,
            "regimes": regimes,
        },
        "datasets": [],
    }

    for name in ds_list:
        print(f"\n==================== Corruption Stress Test: {name} ====================")
        data = load_dataset(name, None)
        N, M = int(data["N"]), int(data["M"])
        clean_train = data["train"]
        test_tr = data["test"]
        all_true = build_filter_known(clean_train, data["valid"], test_tr)
        nsr_cfg, use_walks = _default_cfg_for(name)
        ei_cfg = EIFOLConfig()

        # Fit clean reference model
        m_clean = EINSRModel(N, M, nsr_cfg=NSRConfig.from_dict(nsr_cfg.to_dict()), ei_cfg=ei_cfg)
        m_clean.fit(clean_train, seed=args.seed, max_hop=3, use_walks_for_3hop=use_walks)
        clean_base_mrr = m_clean.base.evaluate_filtered_gpu(test_tr, all_true, agg_mode="sum", max_hop=3)["MRR"]
        clean_ei_mrr = m_clean.evaluate_filtered_gpu(test_tr, all_true, max_hop=3)["MRR"]
        w_neg_clean = m_clean.W_RR_neg.copy()
        print(f"Clean {name}: sum_3hop MRR={clean_base_mrr:.4f} | EI-Pure MRR={clean_ei_mrr:.4f} | clean excl_pairs={m_clean.n_excl_pairs}")
        del m_clean
        torch.cuda.empty_cache()

        ds_rec: Dict[str, Any] = {
            "dataset": name,
            "N": N,
            "M": M,
            "n_train_clean": len(clean_train),
            "clean_sum3_mrr": clean_base_mrr,
            "clean_ei_mrr": clean_ei_mrr,
            "experiments": [],
        }

        for regime in regimes:
            for rate in rates:
                poisoned, labels = _inject_corruptions(
                    clean_train, N, M, rate=rate, regime=regime, seed=args.seed + int(rate * 1000),
                    w_rr_neg_clean=w_neg_clean,
                )
                n_corrupt = int(labels.sum())
                m_pois = EINSRModel(N, M, nsr_cfg=NSRConfig.from_dict(nsr_cfg.to_dict()), ei_cfg=ei_cfg)
                m_pois.fit(poisoned, seed=args.seed, max_hop=3, use_walks_for_3hop=use_walks)

                # Evaluate BEFORE pruning
                pois_base2_mrr = m_pois.base.evaluate_filtered_gpu(test_tr, all_true, agg_mode="add", max_hop=2)["MRR"]
                pois_sum3_mrr = m_pois.base.evaluate_filtered_gpu(test_tr, all_true, agg_mode="sum", max_hop=3)["MRR"]
                pois_ei_mrr = m_pois.evaluate_filtered_gpu(test_tr, all_true, max_hop=3)["MRR"]

                # Unsupervised Leave-One-Out E/I Predictive-Coding Audit
                t_aud0 = time.perf_counter()
                aud = m_pois.audit_triples_ei(poisoned)
                aud_sec = time.perf_counter() - t_aud0

                auroc_full, ap_full = _auroc_ap(aud["anomaly_energy"], labels)
                auroc_inh, ap_inh = _auroc_ap(aud["inh_excl"], labels)
                auroc_type, ap_type = _auroc_ap(1.0 - aud["type_compat_loo"], labels)
                auroc_supp, ap_supp = _auroc_ap(-aud["supp_loo"], labels)

                # Synaptic Pruning / Belief Revision: prune top `n_corrupt` highest-anomaly triples
                # (also report threshold-free precision@K where K = n_corrupt!)
                top_anom_idx = np.argsort(-aud["anomaly_energy"])[:n_corrupt]
                prec_at_k = float(labels[top_anom_idx].mean()) * 100.0
                keep_mask = np.ones(len(poisoned), dtype=bool)
                keep_mask[top_anom_idx] = False
                cleaned_triples = [poisoned[i] for i in range(len(poisoned)) if keep_mask[i]]

                del m_pois
                torch.cuda.empty_cache()

                # Re-consolidate after E/I synaptic pruning!
                m_rec = EINSRModel(N, M, nsr_cfg=NSRConfig.from_dict(nsr_cfg.to_dict()), ei_cfg=ei_cfg)
                m_rec.fit(cleaned_triples, seed=args.seed, max_hop=3, use_walks_for_3hop=use_walks)
                rec_sum3_mrr = m_rec.base.evaluate_filtered_gpu(test_tr, all_true, agg_mode="sum", max_hop=3)["MRR"]
                rec_ei_mrr = m_rec.evaluate_filtered_gpu(test_tr, all_true, max_hop=3)["MRR"]
                del m_rec
                torch.cuda.empty_cache()

                exp_rec = {
                    "regime": regime,
                    "rate": rate,
                    "n_corrupt": n_corrupt,
                    "audit_sec": aud_sec,
                    "detection": {
                        "full_auroc": auroc_full,
                        "full_ap": ap_full,
                        "prec_at_k_pct": prec_at_k,
                        "inh_only_auroc": auroc_inh,
                        "type_only_auroc": auroc_type,
                        "supp_only_auroc": auroc_supp,
                    },
                    "link_pred_mrr": {
                        "poisoned_base2": pois_base2_mrr,
                        "poisoned_sum3": pois_sum3_mrr,
                        "poisoned_ei": pois_ei_mrr,
                        "pruned_sum3": rec_sum3_mrr,
                        "pruned_ei": rec_ei_mrr,
                    },
                }
                ds_rec["experiments"].append(exp_rec)
                print(
                    f"  [{regime:13s} {int(rate*100):2d}%] AUROC={auroc_full:.4f} (inh={auroc_inh:.3f} type={auroc_type:.3f} supp={auroc_supp:.3f}) "
                    f"P@K={prec_at_k:5.1f}% | MRR: sum3={pois_sum3_mrr:.4f} -> EI={pois_ei_mrr:.4f} -> Pruned-EI={rec_ei_mrr:.4f}"
                )

        out["datasets"].append(ds_rec)

    out_path = _ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved corruption robustness benchmark to {out_path}")


if __name__ == "__main__":
    main()
