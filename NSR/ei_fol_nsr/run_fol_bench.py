"""Suite 2: Zero-Shot First-Order Logical Query Answering (NSR-FOL) on Official BetaE Benchmarks.

Evaluates EI-NSR-FOL zero-shot across ALL 14 official First-Order Logic query structures
(1p, 2p, 3p, 2i, 3i, ip, pi, 2u, up, 2in, 3in, inp, pin, pni) on:
  * ``FB15k-237-betae`` (14,505 entities, 237 relations, 14 FOL query types)
  * ``NELL-betae``      (63,361 entities, 200 relations, 14 FOL query types)

Strict scientific hygiene:
  * Model rules (W_RR+, W_RR-, L_C^AND, L_C^2, L_C^3, L_I^range) are trained STRICTLY
    on ``train.txt`` ONLY (zero synthetic FOL query training, zero backprop!).
  * Any hyperparameter checks run strictly on ``valid-queries.pkl``.
  * Reports BOTH ``train``-only observed W_ZZ and standard transductive ``train+valid``
    observed W_ZZ (matching BetaE/CQD/QTO test protocol where test-easy-answers come from
    train+valid), plus Observed-Only, Pure EI-NSR, +CA3, and +Range-Floor ablations.
  * Saves human-readable Auditable Neural Proof DAGs for hard test queries.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT / "NSR") not in sys.path:
    sys.path.insert(0, str(_ROOT / "NSR"))

from NSR_Dynamic_Scalable import NSRConfig  # noqa: E402
from ei_fol_nsr import EIFOLConfig, EINSRModel, NSRFOLEngine  # noqa: E402
from ei_fol_nsr.betae_loader import ALL_14_TYPES, EPFO_TYPES, NEG_TYPES, load_betae_dataset  # noqa: E402


def _extract_proof_examples(
    engine: NSRFOLEngine,
    ds: Dict[str, Any],
    split: str = "test",
    qtypes: Sequence[str] = ("2p", "3p", "2i", "ip", "pi", "2in", "pin", "pni"),
    max_scan: int = 300,
) -> Dict[str, Any]:
    """Find concrete Rank-1 hard-answer successes with auditable deductive/inhibitory Proof DAGs."""
    examples: Dict[str, Any] = {}
    q_by_t = ds["queries"].get(split, {})
    ea_by_t = ds["easy_answers"].get(split, {})
    ha_by_t = ds["hard_answers"].get(split, {})

    for qt in qtypes:
        qs = q_by_t.get(qt, [])[:max_scan]
        eas = ea_by_t.get(qt, [])[:max_scan]
        has = ha_by_t.get(qt, [])[:max_scan]
        if not qs:
            continue
        waves = engine.execute_batch(qs, batch_size=256)
        best_choice = None
        for idx, (q, w, ea, ha) in enumerate(zip(qs, waves, eas, has)):
            mrr, h1, _, _, _ = engine._rank_hard_answers(w, ea, ha)
            if h1 >= 1.0:
                # Pick first hard answer with rich deductive/negation trace
                target = next(iter(ha))
                expl = engine.explain_fol_query(
                    q,
                    target_entity=target,
                    entity_names=ds["entity_names"],
                    relation_names=ds["relation_names"],
                    top_k=5,
                )
                proof_str = json.dumps(expl["proof_dag"])
                has_ded = "deductive_EI_NSR" in proof_str
                if best_choice is None or (has_ded and not best_choice[0]):
                    best_choice = (has_ded, {
                        "query_type": qt,
                        "query_idx": idx,
                        "n_easy": len(ea),
                        "n_hard": len(ha),
                        "query_mrr": round(mrr * 100.0, 2),
                        "explanation": expl,
                    })
                    if has_ded:
                        break
        if best_choice is not None:
            examples[qt] = best_choice[1]
    return examples


def run_betae_dataset(
    data_dir: Path,
    *,
    max_valid_per_type: int = 500,
    max_test_per_type: Optional[int] = None,
    run_valid_sweep: bool = True,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    print(f"\n==================== BetaE FOL Benchmark: {data_dir.name} ====================")
    t0 = time.perf_counter()
    ds = load_betae_dataset(data_dir, splits=("valid", "test"))
    print(
        f"Loaded {ds['name']}: N={ds['N']:,} M={ds['M']:,} "
        f"train={len(ds['train']):,} valid={len(ds['valid']):,} test={len(ds['test']):,} "
        f"({time.perf_counter() - t0:.2f}s)"
    )

    # Relaxed 2-hop / 3-hop rule coverage (purely from train.txt!) for high deductive recall
    nsr_cfg = NSRConfig(
        C_max_hop=3,
        C_min_support=3,
        C_rule_threshold=0.03,
        C_multihop_min_hits=3,
        C_multihop_min_support=3,
        C_multihop_rule_threshold=0.05,
        C_multihop_max_rules_per_rk=128,
        C_hop_weight_decay=0.80,
    )
    ei_cfg = EIFOLConfig(
        w_1hop=1.0,
        w_conj=0.45,
        w_2hop=0.90,
        w_3hop=0.60,
        w_ca3=0.0,
        fol_frontier_beam=32,
        fol_obs_frontier_cap=512,
        fol_ded_topk=128,
        fol_ded_scale=0.85,
        fol_cal_tau=1.5,
        fol_tonic_eps=1e-3,
        fol_neg_gamma=0.96,
        fol_exist_mode="max",
        fol_union_mode="max",
        ht_cap=8192,
    )

    model = EINSRModel(ds["N"], ds["M"], nsr_cfg=nsr_cfg, ei_cfg=ei_cfg)
    model.fit(ds["train"], seed=42, max_hop=3, verbose=True)

    n_rules_2 = sum(len(v[0]) for v in model.base._rules_by_rk.values())
    n_rules_3 = sum(len(v[0]) for v in model.base._multihop_rules_by_rk.get(3, {}).values())
    print(f"Learned rules (strictly from train.txt): 2-hop={n_rules_2:,} | 3-hop={n_rules_3:,} | conj={model.n_conj_rules:,} | excl={model.n_excl_pairs:,}")

    # Optional quick calibration check on VALID split ONLY (zero test leakage!)
    valid_ablation: Dict[str, Any] = {}
    best_cfg = EIFOLConfig.from_dict(ei_cfg.to_dict())
    if run_valid_sweep and "valid" in ds["queries"]:
        print("\n--- Validation Calibration Sweep (strictly on valid-queries.pkl, train-only W_ZZ) ---")
        candidates = [
            ("max_tau1.0_eps1e-3", dict(fol_exist_mode="max", fol_cal_tau=1.0, fol_tonic_eps=1e-3, fol_neg_gamma=0.96)),
            ("max_tau2.0_eps1e-3", dict(fol_exist_mode="max", fol_cal_tau=2.0, fol_tonic_eps=1e-3, fol_neg_gamma=0.96)),
            ("nor_tau1.5_eps1e-3", dict(fol_exist_mode="noisy_or", fol_cal_tau=1.5, fol_tonic_eps=1e-3, fol_neg_gamma=0.96)),
            ("max_tau1.5_eps1e-4", dict(fol_exist_mode="max", fol_cal_tau=1.5, fol_tonic_eps=1e-4, fol_neg_gamma=0.98)),
        ]
        probe_types = ("1p", "2p", "2i", "ip", "pi", "2in", "pin")
        best_score = -1.0
        for label, overrides in candidates:
            c_try = EIFOLConfig.from_dict(ei_cfg.to_dict())
            for k, v in overrides.items():
                setattr(c_try, k, v)
            eng = NSRFOLEngine(model, cfg=c_try, extra_observed_triples=None, use_deductive=True)
            res = eng.evaluate_fol_queries(
                ds["queries"]["valid"],
                ds["easy_answers"]["valid"],
                ds["hard_answers"]["valid"],
                query_types=probe_types,
                chunk_size=chunk_size,
                max_queries_per_type=max_valid_per_type,
                verbose=False,
            )
            sc = res["summary"]["Avg_all_MRR"]
            valid_ablation[label] = {"summary": res["summary"], "per_type": {k: v["MRR"] for k, v in res["per_type"].items()}}
            print(f"  [valid {label:20s}] Avg_p={res['summary']['Avg_p_MRR']:.2f} Avg_n={res['summary']['Avg_n_MRR']:.2f} Avg_all={sc:.2f}")
            if sc > best_score:
                best_score = sc
                best_cfg = c_try

    # --- Full Test Evaluation across ALL 14 FOL Query Types ---
    test_results: Dict[str, Any] = {}

    # 1. Observed-Only Control (train+valid observed W_ZZ, ZERO deductive bridging!)
    print("\n--- Test Ablation 1: Observed-Only (W_ZZ traversal, NO deductive EI-NSR) ---")
    eng_obs = NSRFOLEngine(model, cfg=best_cfg, extra_observed_triples=ds["valid"], use_deductive=False)
    test_results["observed_only_tv"] = eng_obs.evaluate_fol_queries(
        ds["queries"]["test"], ds["easy_answers"]["test"], ds["hard_answers"]["test"],
        chunk_size=chunk_size, max_queries_per_type=max_test_per_type, verbose=True,
    )

    # 2. Pure EI-NSR-FOL (strictly train-only observed W_ZZ)
    print("\n--- Test Variant 2: EI-NSR-FOL Pure (train-only W_ZZ, zero valid edges) ---")
    eng_pure_tr = NSRFOLEngine(model, cfg=best_cfg, extra_observed_triples=None, use_deductive=True)
    test_results["ei_fol_pure_train_only"] = eng_pure_tr.evaluate_fol_queries(
        ds["queries"]["test"], ds["easy_answers"]["test"], ds["hard_answers"]["test"],
        chunk_size=chunk_size, max_queries_per_type=max_test_per_type, verbose=True,
    )

    # 3. Pure EI-NSR-FOL (standard transductive BetaE test protocol: train+valid observed W_ZZ, train-only rules)
    # Reuse warm deductive cache from eng_pure_tr (deductive model weights are 100% identical!)
    print("\n--- Test Variant 3: EI-NSR-FOL Pure (standard transductive train+valid W_ZZ) ---")
    eng_pure_tv = NSRFOLEngine(model, cfg=best_cfg, extra_observed_triples=ds["valid"], use_deductive=True)
    eng_pure_tv._ded_cache = eng_pure_tr._ded_cache
    test_results["ei_fol_pure_tv"] = eng_pure_tv.evaluate_fol_queries(
        ds["queries"]["test"], ds["easy_answers"]["test"], ds["hard_answers"]["test"],
        chunk_size=chunk_size, max_queries_per_type=max_test_per_type, verbose=True,
    )

    # 4. EI-NSR-FOL + CA3 Structural Resonance (standard transductive train+valid W_ZZ)
    print("\n--- Test Variant 4: EI-NSR-FOL + CA3 Resonance (train+valid W_ZZ) ---")
    cfg_ca3 = EIFOLConfig.from_dict(best_cfg.to_dict())
    cfg_ca3.w_ca3 = 0.35
    eng_ca3_tv = NSRFOLEngine(model, cfg=cfg_ca3, extra_observed_triples=ds["valid"], use_deductive=True)
    test_results["ei_fol_ca3_tv"] = eng_ca3_tv.evaluate_fol_queries(
        ds["queries"]["test"], ds["easy_answers"]["test"], ds["hard_answers"]["test"],
        chunk_size=chunk_size, max_queries_per_type=max_test_per_type, verbose=True,
    )

    # 5. EI-NSR-FOL + CA3 + Weak Somatic Range Floor (1e-4 tie-break on 0-coverage entities)
    print("\n--- Test Variant 5: EI-NSR-FOL + CA3 + Range Floor 1e-4 (train+valid W_ZZ) ---")
    cfg_rf = EIFOLConfig.from_dict(cfg_ca3.to_dict())
    cfg_rf.fol_use_range_prior_floor = 1e-4
    eng_rf_tv = NSRFOLEngine(model, cfg=cfg_rf, extra_observed_triples=ds["valid"], use_deductive=True)
    # Reuse warm deductive cache from eng_ca3_tv!
    eng_rf_tv._ded_cache = eng_ca3_tv._ded_cache
    test_results["ei_fol_ca3_rangefloor_tv"] = eng_rf_tv.evaluate_fol_queries(
        ds["queries"]["test"], ds["easy_answers"]["test"], ds["hard_answers"]["test"],
        chunk_size=chunk_size, max_queries_per_type=max_test_per_type, verbose=True,
    )

    # Extract concrete human-readable Proof DAGs from the Pure EI-NSR-FOL engine!
    print("\n--- Extracting Auditable Neural Proof DAGs ---")
    proof_dags = _extract_proof_examples(eng_pure_tv, ds, split="test")
    print(f"Extracted {len(proof_dags)} Rank-1 auditable Proof DAGs: {list(proof_dags.keys())}")

    return {
        "dataset": ds["name"],
        "N": ds["N"],
        "M": ds["M"],
        "n_train": len(ds["train"]),
        "n_valid": len(ds["valid"]),
        "n_test": len(ds["test"]),
        "train_timing": dict(model.timing),
        "n_rules_2hop": n_rules_2,
        "n_rules_3hop": n_rules_3,
        "n_conj_rules": model.n_conj_rules,
        "n_excl_pairs": model.n_excl_pairs,
        "best_cfg": best_cfg.to_dict(),
        "valid_sweep": valid_ablation,
        "test_results": test_results,
        "proof_dags": proof_dags,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="/content/betae_data")
    parser.add_argument("--datasets", type=str, default="FB15k-237-betae,NELL-betae")
    parser.add_argument("--max-valid-per-type", type=int, default=500)
    parser.add_argument("--max-test-per-type", type=int, default=0, help="0 = full official test split")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--output", type=str, default="NSR/Results/ei_fol_betae_results.json")
    args = parser.parse_args()

    root = Path(args.data_root)
    ds_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    max_te = None if args.max_test_per_type <= 0 else int(args.max_test_per_type)

    all_out: Dict[str, Any] = {
        "env": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "max_test_per_type": max_te,
        },
        "datasets": [],
    }
    for name in ds_names:
        dpath = root / name
        if not dpath.exists():
            print(f"[WARN] Skipping missing BetaE directory: {dpath}")
            continue
        res = run_betae_dataset(
            dpath,
            max_valid_per_type=args.max_valid_per_type,
            max_test_per_type=max_te,
            chunk_size=args.chunk_size,
        )
        all_out["datasets"].append(res)
        torch.cuda.empty_cache()

    out_path = _ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved BetaE FOL benchmark results to {out_path}")


if __name__ == "__main__":
    main()
