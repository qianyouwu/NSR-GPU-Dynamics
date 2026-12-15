"""Suite 1: 5-Seed Standard Link Prediction Benchmark & Component Ablations across 8 KGs.

Compares on the exact same 5 seeds [42..46] and dataset splits as ``colab_dynamic_5seed_benchmark.json``:
  1. ``baseline_2hop``   (original dynamic NSR_Dynamic_Scalable, max inside channels)
  2. ``sum_3hop``        (Paper Eq. 8 full-path sum, 3-hop)
  3. ``ei_shunting``     (Pillar 1 only: Dendritic Noisy-OR + Hub Divisive Norm + Compartmental Norm)
  4. ``ei_plus_conj``    (+ Pillar 2a Parallel Conjunctive Dendritic Rules L_C^AND)
  5. ``ei_plus_excl``    (+ Pillar 2b Anti-Hebbian Mutual-Exclusion Interneurons W_RR^-)
  6. ``ei_full_pure``    (Full Pure EI-NSR: Pillar 1 + 2a + 2b + 2c Top-Down Range Gate; ZERO CA3)
  7. ``ei_full_ca3``     (Full EI-NSR + Pillar 2d CA3 Auto-Associative Structural Resonance)

Also verifies the Paper Appendix C.5 Kinship case ``(person80, term16, ?)`` under EI-NSR.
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
from large_kg_loader import build_filter_known_complete, load_large_dataset  # noqa: E402
from NSR_Dynamic_Scalable import NSRConfig  # noqa: E402
from ei_fol_nsr import EIFOLConfig, EINSRModel  # noqa: E402

STANDARD_DATASETS = ("NATIONS", "KINSHIP", "WN18RR", "FB15K-237", "YAGO3-10")
LARGE_DATASETS = ("CoDEx-L", "DB100K", "Hetionet")


def _dataset_nsr_config(name: str, baseline_json: Dict[str, Any] | None) -> Tuple[NSRConfig, bool, str, float]:
    """Reuse exact dataset hyperparameters from colab_dynamic_5seed_benchmark.json for apples-to-apples parity."""
    if baseline_json is not None:
        for ds in baseline_json.get("datasets", []):
            if ds.get("dataset") == name and ds.get("status") == "ok":
                cfg_d = dict(ds["config"])
                use_walks = (ds.get("c3_miner") == "walks")
                b_agg = str(ds.get("baseline_agg", "add"))
                b_alpha = float(ds.get("baseline_alpha", cfg_d.get("alpha", 1.0)))
                return NSRConfig.from_dict(cfg_d), use_walks, b_agg, b_alpha
    # Fallback defaults if baseline JSON not present
    if name == "NATIONS":
        return NSRConfig(
            T_thresh=0.0226, W_RR_sigmoid_k=0.215, C_activity_threshold=0.75,
            C_rule_threshold=0.3028, C_min_support=7, C_hebbian_mode="ema",
            alpha=0.2919, C_max_hop=3, C_lhop_walks_per_edge=64,
        ), True, "add", 0.2919
    if name == "KINSHIP":
        return NSRConfig(
            T_thresh=0.05, W_RR_sigmoid_k=1.0, C_activity_threshold=0.5,
            C_rule_threshold=0.1, C_min_support=0, C_hebbian_mode="ema",
            alpha=0.5, C_max_hop=3,
        ), False, "add", 0.5
    return NSRConfig(C_max_hop=3), False, "add", 1.0


def _build_ablation_configs() -> Dict[str, EIFOLConfig]:
    """Single shared biophysical parameter set across ALL 8 KGs (zero per-dataset tuning!)."""
    return {
        "ei_shunting": EIFOLConfig(
            enable_conjunctive=False,
            enable_anti_hebbian=False,
            enable_range_gate=False,
            w_conj=0.0,
            w_ca3=0.0,
        ),
        "ei_plus_conj": EIFOLConfig(
            enable_conjunctive=True,
            enable_anti_hebbian=False,
            enable_range_gate=False,
            w_ca3=0.0,
        ),
        "ei_plus_excl": EIFOLConfig(
            enable_conjunctive=True,
            enable_anti_hebbian=True,
            enable_range_gate=False,
            w_ca3=0.0,
        ),
        "ei_full_pure": EIFOLConfig(
            enable_conjunctive=True,
            enable_anti_hebbian=True,
            enable_range_gate=True,
            w_ca3=0.0,
        ),
        "ei_full_ca3": EIFOLConfig(
            enable_conjunctive=True,
            enable_anti_hebbian=True,
            enable_range_gate=True,
            w_ca3=0.35,
        ),
    }


def _agg_stats(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()), "max": float(a.max())}


def _load_any(name: str) -> Tuple[Dict[str, Any], Any]:
    if name in LARGE_DATASETS:
        data = load_large_dataset(name, eval_size=5000, seed=42)
        all_true = build_filter_known_complete(data, split="test")
        return data, all_true
    data = load_dataset(name, None)
    all_true = build_filter_known(data["train"], data["valid"], data["test"])
    return data, all_true


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        type=str,
        default="NATIONS,KINSHIP,WN18RR,FB15K-237,YAGO3-10,CoDEx-L,DB100K,Hetionet",
    )
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--output", type=str, default="NSR/Results/ei_link_pred_5seed.json")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--with-paper-tie", action="store_true", help="Also compute exact paper Uniform(0,1e-6) tie-break on small/mid datasets")
    args = parser.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    base_json_path = _ROOT / "NSR" / "Results" / "colab_dynamic_5seed_benchmark.json"
    baseline_json = json.loads(base_json_path.read_text()) if base_json_path.exists() else None
    ablation_cfgs = _build_ablation_configs()

    out: Dict[str, Any] = {
        "env": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "seeds": seeds,
            "shared_ei_config": ablation_cfgs["ei_full_pure"].to_dict(),
        },
        "datasets": [],
    }

    for name in ds_list:
        print(f"\n==================== {name} ====================")
        t_load0 = time.perf_counter()
        data, all_true = _load_any(name)
        load_s = time.perf_counter() - t_load0
        N, M = int(data["N"]), int(data["M"])
        train_tr = data["train"]
        test_tr = data["test"]
        nsr_cfg, use_walks, b_agg, b_alpha = _dataset_nsr_config(name, baseline_json)
        print(f"Loaded {name}: N={N:,} M={M:,} train={len(train_tr):,} test={len(test_tr):,} ({load_s:.2f}s)")

        per_seed: List[Dict[str, Any]] = []
        kinship_c5_case: Dict[str, Any] | None = None

        for seed in seeds:
            model = EINSRModel(N, M, nsr_cfg=NSRConfig.from_dict(nsr_cfg.to_dict()), ei_cfg=ablation_cfgs["ei_full_pure"])
            model.fit(train_tr, seed=seed, max_hop=3, use_walks_for_3hop=use_walks, verbose=(seed == seeds[0]))

            seed_rec: Dict[str, Any] = {
                "seed": seed,
                "timing": dict(model.timing),
                "n_conj_rules": model.n_conj_rules,
                "n_excl_pairs": model.n_excl_pairs,
                "modes": {},
            }

            # Evaluate baseline_2hop and sum_3hop directly on the SAME fitted base model for 100% controlled comparison
            r_b2 = model.base.evaluate_filtered_gpu(
                test_tr, all_true, batch_size=args.batch_size, agg_mode=b_agg, alpha=b_alpha, max_hop=2
            )
            r_s3 = model.base.evaluate_filtered_gpu(
                test_tr, all_true, batch_size=args.batch_size, agg_mode="sum", alpha=1.0, max_hop=3
            )
            seed_rec["modes"]["baseline_2hop"] = r_b2
            seed_rec["modes"]["sum_3hop"] = r_s3

            # Evaluate all 5 EI-NSR ablation variants (same fitted weights, only gating flags change!)
            do_pt = args.with_paper_tie and (len(test_tr) <= 25000)
            for mname, ecfg in ablation_cfgs.items():
                res_m = model.evaluate_filtered_gpu(
                    test_tr,
                    all_true,
                    cfg=ecfg,
                    batch_size=args.batch_size,
                    max_hop=3,
                    paper_tie_seed=(seed + 1000 if do_pt else None),
                )
                seed_rec["modes"][mname] = res_m

            # Kinship Appendix C.5 case study on seed 42: (person80, term16, ?) -> person25 vs person32
            if name == "KINSHIP" and seed == seeds[0]:
                e2i = {e: i for i, e in enumerate(data["entities"])}
                r2i = {r: i for i, r in enumerate(data["relations"])}
                if "person80" in e2i and "term16" in r2i and "person25" in e2i and "person32" in e2i:
                    h_c5, r_c5 = e2i["person80"], r2i["term16"]
                    p25, p32 = e2i["person25"], e2i["person32"]
                    ip, en, vl = model.query_batch_ei_tensors_gpu([h_c5], [r_c5], cfg=ablation_cfgs["ei_full_pure"])
                    sc_map = dict(zip(en.cpu().tolist(), vl.cpu().tolist()))
                    known_c5 = set(all_true.get((h_c5, r_c5), ())) - {p25}
                    filt_rank = 1 + sum(1 for k, v in sc_map.items() if k not in known_c5 and v > sc_map.get(p25, 0.0))
                    kinship_c5_case = {
                        "query": "(person80, term16, ?)",
                        "person25_score": float(sc_map.get(p25, 0.0)),
                        "person32_score": float(sc_map.get(p32, 0.0)),
                        "person25_filtered_rank": int(filt_rank),
                        "explanation_person25": model.explain_link(
                            h_c5, r_c5, p25, entity_names=data["entities"], relation_names=data["relations"]
                        ),
                    }
                    print(
                        f"  [Appendix C.5 Check] (person80, term16, ?): "
                        f"person25={kinship_c5_case['person25_score']:.4f} vs person32={kinship_c5_case['person32_score']:.4f} "
                        f"(filtered_rank={kinship_c5_case['person25_filtered_rank']})"
                    )

            per_seed.append(seed_rec)
            if seed == seeds[0]:
                print(
                    f"  seed={seed} | base2={r_b2['MRR']:.4f} sum3={r_s3['MRR']:.4f} | "
                    f"shunt={seed_rec['modes']['ei_shunting']['MRR']:.4f} "
                    f"+conj={seed_rec['modes']['ei_plus_conj']['MRR']:.4f} "
                    f"+excl={seed_rec['modes']['ei_plus_excl']['MRR']:.4f} "
                    f"EI-Pure={seed_rec['modes']['ei_full_pure']['MRR']:.4f} (Cov={seed_rec['modes']['ei_full_pure']['TargetCov']:.1f}%) "
                    f"EI+CA3={seed_rec['modes']['ei_full_ca3']['MRR']:.4f} (Cov={seed_rec['modes']['ei_full_ca3']['TargetCov']:.1f}%)"
                )

            del model
            torch.cuda.empty_cache()

        # Aggregate 5-seed mean/std
        mode_names = list(per_seed[0]["modes"].keys())
        summary_modes: Dict[str, Any] = {}
        for mn in mode_names:
            summary_modes[mn] = {
                met: _agg_stats([sr["modes"][mn][met] for sr in per_seed])
                for met in ("MR", "MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov", "eval_sec")
            }
            if "paper_tie" in per_seed[0]["modes"][mn]:
                summary_modes[mn]["paper_tie"] = {
                    met: _agg_stats([sr["modes"][mn]["paper_tie"][met] for sr in per_seed])
                    for met in ("MR", "MRR", "Hits@1", "Hits@3", "Hits@10")
                }

        ds_rec = {
            "dataset": name,
            "N": N,
            "M": M,
            "n_train": len(train_tr),
            "n_test": len(test_tr),
            "n_conj_rules_mean": float(np.mean([sr["n_conj_rules"] for sr in per_seed])),
            "n_excl_pairs_mean": float(np.mean([sr["n_excl_pairs"] for sr in per_seed])),
            "train_s_mean": float(np.mean([sr["timing"]["total_train_s"] for sr in per_seed])),
            "ei_ext_s_mean": float(np.mean([sr["timing"]["ei_ext_s"] for sr in per_seed])),
            "summary": summary_modes,
            "per_seed": per_seed,
        }
        if kinship_c5_case is not None:
            ds_rec["kinship_c5_case"] = kinship_c5_case
        out["datasets"].append(ds_rec)

        print(
            f"  [5-SEED SUMMARY {name}] "
            f"base2={summary_modes['baseline_2hop']['MRR']['mean']:.4f} | "
            f"sum3={summary_modes['sum_3hop']['MRR']['mean']:.4f} | "
            f"EI-Pure={summary_modes['ei_full_pure']['MRR']['mean']:.4f}±{summary_modes['ei_full_pure']['MRR']['std']:.4f} | "
            f"EI+CA3={summary_modes['ei_full_ca3']['MRR']['mean']:.4f}±{summary_modes['ei_full_ca3']['MRR']['std']:.4f}"
        )

    out_path = _ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved link prediction benchmark to {out_path}")


if __name__ == "__main__":
    main()
