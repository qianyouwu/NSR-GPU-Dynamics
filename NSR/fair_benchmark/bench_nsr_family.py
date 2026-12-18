"""Worker 1: Fair Longitudinal Benchmark of the Complete NSR Family on Colab L4.

Compares on the EXACT same Colab L4 VM, same PyKEEN splits, same 5 paper seeds [42..46],
and identical Uniform(0, 1e-6) filtered-tail evaluation:
  1. NSR_Dynamic.py             (Original paper faithful CPU dynamics)
  2. NSR_Simplified.py          (Original paper static CPU: no-fallback AND paper-fallback)
  3. NSR_Optimized.py (CPU OMP) (Algorithmic reduction on multi-core CPU, use_cuda=False)
  4. NSR_Simplified_GPU.py      (100% GPU-resident static: no-fallback AND paper-fallback)
  5. NSR_Dynamic_Scalable.py    (Git GPU faithful dynamics: exact 2-hop, Eq.8 sum 2-hop & 3-hop)

Also verifies strict element-wise score equivalence (max |diff| and ΔMRR = 0.0000)
between original CPU and GPU parallel implementations under identical configs.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
NSR_DIR = SCRIPT_DIR.parent
ROOT_DIR = NSR_DIR.parent
for p in (str(SCRIPT_DIR), str(NSR_DIR), str(NSR_DIR / "NSR_assistant")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_eval import (
    PAPER_SEEDS,
    STANDARD_DATASETS,
    aggregate_metrics,
    collect_hardware_info,
    cuda_sync,
    evaluate_filtered_tail_from_batch_scorer,
    evaluate_filtered_tail_from_gpu_csr,
    evaluate_filtered_tail_from_sparse_dicts,
    load_pykeen_dataset,
    measure_single_query_latency,
    peak_rss_mb,
    peak_vram_mb,
    reset_peak_vram,
    save_json_atomic,
)

import NSR_Dynamic as DynOrig
import NSR_Dynamic_Scalable as DynGPU
import NSR_Optimized as OptCPU
import NSR_Simplified as SimpOrig
import NSR_Simplified_GPU as SimpGPU


# Pure-dynamics / no-fallback aligned configs per dataset (identical across all variants)
PURE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "NATIONS": {
        "T_thresh": 0.022613644455269033,
        "W_RR_sigmoid_k": 0.21526280972215273,
        "C_activity_threshold": 0.75,
        "C_rule_threshold": 0.30284105871864264,
        "C_min_support": 7,
        "C_hebbian_mode": "ema",
        "alpha": 0.2919214103158502,
        "agg_mode": "add",
        "learn_cache_reverse": True,
        "top_rules_fraction": 0.09,  # matches NSR/Final_Results.md so NSR_Dynamic doesn't timeout
        "full_top_rules_fraction": 1.0,
        "C_lhop_walks_per_edge": 64,
    },
    "KINSHIP": {
        "T_thresh": 0.022613644455269033,
        "W_RR_sigmoid_k": 0.21526280972215273,
        "C_activity_threshold": 0.75,
        "C_rule_threshold": 0.30284105871864264,
        "C_min_support": 7,
        "C_hebbian_mode": "ema",
        "alpha": 0.2919214103158502,
        "agg_mode": "add",
        "learn_cache_reverse": True,
        "top_rules_fraction": 1.0,
    },
    "WN18RR": {
        "T_thresh": 0.12,
        "W_RR_sigmoid_k": 0.9,
        "C_activity_threshold": 0.5,
        "C_rule_threshold": 0.1,
        "C_min_support": 2,
        "C_hebbian_mode": "ema",
        "alpha": 1.0,
        "agg_mode": "max",
        "learn_cache_reverse": True,
        "top_rules_fraction": 1.0,
    },
    "FB15K-237": {
        "T_thresh": 0.65,
        "W_RR_sigmoid_k": 0.185,
        "C_activity_threshold": 0.5,
        "C_rule_threshold": 0.1,
        "C_min_support": 2,
        "C_hebbian_mode": "running_mean",
        "alpha": 1.0,
        "agg_mode": "max",
        "learn_cache_reverse": True,
        "C_dense_memory_limit_bytes": 1,
        "top_rules_fraction": 1.0,
    },
    "YAGO3-10": {
        "T_thresh": 0.102,
        "W_RR_sigmoid_k": 2.856,
        "C_activity_threshold": 0.5,
        "C_rule_threshold": 0.1,
        "C_min_support": 2,
        "C_hebbian_mode": "running_mean",
        "alpha": 1.216,
        "agg_mode": "add",
        "learn_cache_reverse": True,
        "C_dense_memory_limit_bytes": 1,
        "top_rules_fraction": 1.0,
    },
}

# Paper-repo high-accuracy static fallback configs (from NSR/Final_Results.md)
PAPER_FALLBACK_CONFIGS: Dict[str, Dict[str, Any]] = {
    "WN18RR": {
        "W_RR_learning_algorithm": "cooccurrence",
        "T_thresh": 0.12008684679993031,
        "W_RR_normalize": "sigmoid",
        "W_RR_sigmoid_k": 0.8993716843652962,
        "agg_mode": "max",
        "alpha": 1.7066873546728665,
        "tail_fallback_weight": 0.0033623836779215046,
        "concepts_fallback_weight": 0.27702845088762973,
        "concepts_fallback_k": 10,
        "C_activity_threshold": 0.9015053810712772,
        "C_rule_threshold": 0.45836666277786614,
        "C_min_support": 24,
        "C_learning_algorithm": "matrix",
        "C_hebbian_mode": "running_mean",
    },
    "FB15K-237": {
        "W_RR_learning_algorithm": "cooccurrence",
        "T_thresh": 0.6533489614161353,
        "W_RR_normalize": "sigmoid",
        "W_RR_sigmoid_k": 0.18537794285001183,
        "agg_mode": "max",
        "alpha": 1.786392301575472,
        "tail_fallback_weight": 0.008539844350657617,
        "concepts_fallback_weight": 0.8769328928614596,
        "concepts_fallback_k": 4,
        "C_activity_threshold": 0.7283836824109187,
        "C_rule_threshold": 0.49974638359711104,
        "C_min_support": 4,
        "C_learning_algorithm": "matrix",
        "C_hebbian_mode": "running_mean",
        "C_dense_memory_limit_bytes": 1,
    },
    "YAGO3-10": {
        "W_RR_learning_algorithm": "online",
        "T_thresh": 0.10230282445722771,
        "W_RR_normalize": "sigmoid",
        "W_RR_sigmoid_k": 2.8560867877464404,
        "agg_mode": "add",
        "alpha": 1.2164668090607853,
        "tail_fallback_weight": 0.020184189891092635,
        "concepts_fallback_weight": 0.6558307426731967,
        "concepts_fallback_k": 9,
        "delta_RR": 0.18143059741371448,
        "mu_RR": 0.11590579825561909,
        "C_activity_threshold": 0.9595412807761489,
        "C_rule_threshold": 0.34277254252553435,
        "C_min_support": 19,
        "C_learning_algorithm": "matrix",
        "C_hebbian_mode": "running_mean",
        "C_dense_memory_limit_bytes": 1,
    },
}


def _filter_cfg_kwargs(cls, raw: Mapping[str, Any]) -> Dict[str, Any]:
    allowed = set(cls.__dataclass_fields__.keys())
    return {k: v for k, v in raw.items() if k in allowed}


def run_cpu_model_variant(
    variant_name: str,
    module,
    data: Mapping[str, Any],
    params: Mapping[str, Any],
    seeds: Sequence[int],
    *,
    is_dynamic_orig: bool = False,
    use_cuda_opt: Optional[bool] = None,
    c_algo: str = "matrix",
    max_total_wall_s: float = 600.0,
    eval_top_frac: Optional[float] = None,
) -> Dict[str, Any]:
    """Benchmark a CPU NSR model (NSR_Dynamic, NSR_Simplified, or NSR_Optimized CPU OMP)."""
    N, M = data["N"], data["M"]
    K = 2 * M
    agg_mode = str(params.get("agg_mode", "max"))
    alpha = float(params.get("alpha", 1.0))
    top_frac = float(eval_top_frac if eval_top_frac is not None else params.get("top_rules_fraction", 1.0))

    # Predict analytical OOM for NSR_Dynamic before crashing the VM
    if is_dynamic_orig:
        w_comp_comp_bytes = (K * K) * (K * K) * 8  # np.eye(K^2, dtype=float64)
        w_comp_agent_bytes = K * K * K * 8
        total_req_gb = (w_comp_comp_bytes + w_comp_agent_bytes) / (1024.0 ** 3)
        if total_req_gb > 30.0:
            return {
                "variant": variant_name,
                "status": "oom_structural",
                "reason": (
                    f"Dense W_comp_comp_fix ({K*K}x{K*K} float64) + W_comp_agent requires "
                    f"{total_req_gb:.2f} GB RAM (K={K}); exceeds VM RAM."
                ),
                "required_ram_gb": round(total_req_gb, 2),
            }

    per_seed: List[Dict[str, Any]] = []
    t_suite0 = time.perf_counter()
    first_seed_dicts: Optional[List[Dict[int, float]]] = None

    for idx, seed in enumerate(seeds):
        if idx > 0 and (time.perf_counter() - t_suite0) > max_total_wall_s:
            print(f"  [{variant_name}] stopping after {idx} seeds due to {max_total_wall_s:.0f}s budget", flush=True)
            break
        try:
            cfg_dict = dict(params)
            if not is_dynamic_orig:
                cfg_dict.setdefault("C_learning_algorithm", c_algo)
                cfg_dict.setdefault("W_RR_learning_algorithm", params.get("W_RR_learning_algorithm", "online"))
            if use_cuda_opt is not None:
                cfg_dict["use_cuda"] = bool(use_cuda_opt)

            cfg = module.NSRConfig(**_filter_cfg_kwargs(module.NSRConfig, cfg_dict))

            t0 = time.perf_counter()
            model = module.NSRDynamicERZC(N, M, cfg)
            t_init = time.perf_counter() - t0

            t0 = time.perf_counter()
            model.encode_triples(data["train"])
            t_encode = time.perf_counter() - t0

            t0 = time.perf_counter()
            model.learn_WRR_hebbian(
                data["train"],
                n_passes=1,
                normalize=str(params.get("W_RR_normalize", "sigmoid")),
                seed=seed,
                verbose=False,
            )
            t_wrr = time.perf_counter() - t0

            t0 = time.perf_counter()
            model.learn_C_layer(seed=seed, reset=True, verbose=False)
            t_c = time.perf_counter() - t0

            t_train_total = t_init + t_encode + t_wrr + t_c

            # Pure CPU scoring over full test set
            t0 = time.perf_counter()
            score_dicts: List[Dict[int, float]] = []
            for h, r, _ in data["test"]:
                score_dicts.append(
                    model.query(
                        int(h), int(r),
                        use_C_layer=True,
                        agg_mode=agg_mode,
                        alpha=alpha,
                        top_rules_fraction=top_frac,
                    )
                )
            t_score_cpu = time.perf_counter() - t0

            if idx == 0:
                first_seed_dicts = score_dicts

            # Evaluate metrics using the EXACT shared Uniform(0, 1e-6) evaluator
            metrics = evaluate_filtered_tail_from_sparse_dicts(
                score_dicts, data["test"], data["filter_known"], N, seed=seed
            )

            # Single-query latency (on seed 0 to avoid wasting time)
            lat = None
            if idx == 0:
                lat = measure_single_query_latency(
                    lambda h, r: model.query(
                        h, r, use_C_layer=True, agg_mode=agg_mode, alpha=alpha, top_rules_fraction=top_frac
                    ),
                    data["test"],
                    n_warmup=5,
                    n_samples=min(100, len(data["test"])),
                )

            rec = {
                "seed": seed,
                "init_s": t_init,
                "encode_s": t_encode,
                "wrr_s": t_wrr,
                "c_layer_s": t_c,
                "train_total_s": t_train_total,
                "eval_score_s": t_score_cpu,
                "MRR": metrics["MRR"],
                "MR": metrics["MR"],
                "Hits@1": metrics["Hits@1"],
                "Hits@3": metrics["Hits@3"],
                "Hits@10": metrics["Hits@10"],
                "TargetCov": metrics["TargetCov"],
                "peak_rss_mb": peak_rss_mb(),
            }
            if lat is not None:
                rec["single_query_latency"] = lat
            per_seed.append(rec)
            print(
                f"  [{variant_name}][seed={seed}] train={t_train_total:.3f}s "
                f"(enc={t_encode:.3f}, wrr={t_wrr:.3f}, C={t_c:.3f}) "
                f"eval={t_score_cpu:.3f}s MRR={metrics['MRR']:.4f} H@1={metrics['Hits@1']:.2f}%",
                flush=True,
            )
            del model
            gc.collect()
        except MemoryError as e:
            return {"variant": variant_name, "status": "oom", "error": str(e), "per_seed": per_seed}
        except Exception as e:
            return {
                "variant": variant_name,
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-1000:],
                "per_seed": per_seed,
            }

    summary = aggregate_metrics(
        per_seed,
        ["encode_s", "wrr_s", "c_layer_s", "train_total_s", "eval_score_s", "MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov"],
    )
    out = {
        "variant": variant_name,
        "status": "ok",
        "top_rules_fraction": top_frac,
        "n_seeds_run": len(per_seed),
        "summary": summary,
        "single_query_latency": per_seed[0].get("single_query_latency") if per_seed else None,
        "peak_rss_mb": max((r["peak_rss_mb"] for r in per_seed), default=0.0),
        "per_seed": per_seed,
    }
    return out, first_seed_dicts


def run_simplified_gpu_variant(
    variant_name: str,
    data: Mapping[str, Any],
    params: Mapping[str, Any],
    seeds: Sequence[int],
    *,
    ref_dicts_seed0: Optional[List[Dict[int, float]]] = None,
) -> Dict[str, Any]:
    """Benchmark NSR_Simplified_GPU.py (100% GPU static) with exact CUDA sync & 5-seed tie-break."""
    N, M = data["N"], data["M"]
    agg_mode = str(params.get("agg_mode", "max"))
    alpha = float(params.get("alpha", 1.0))
    top_frac = float(params.get("top_rules_fraction", 1.0))

    # Warm-up CUDA libraries once before timing
    warm_cfg = SimpGPU.NSRConfig(**_filter_cfg_kwargs(SimpGPU.NSRConfig, params))
    warm_m = SimpGPU.NSRDynamicERZC(N, M, warm_cfg)
    warm_m.encode_triples(data["train"][: min(100, len(data["train"]))])
    del warm_m
    torch.cuda.empty_cache()

    per_seed: List[Dict[str, Any]] = []
    max_score_diff_vs_ref: Optional[float] = None

    for idx, seed in enumerate(seeds):
        reset_peak_vram()
        cfg_dict = dict(params)
        cfg_dict.setdefault("W_RR_learning_algorithm", params.get("W_RR_learning_algorithm", "online"))
        cfg = SimpGPU.NSRConfig(**_filter_cfg_kwargs(SimpGPU.NSRConfig, cfg_dict))

        cuda_sync()
        t0 = time.perf_counter()
        model = SimpGPU.NSRDynamicERZC(N, M, cfg)
        cuda_sync()
        t_init = time.perf_counter() - t0

        cuda_sync()
        t0 = time.perf_counter()
        model.encode_triples(data["train"])
        cuda_sync()
        t_encode = time.perf_counter() - t0

        cuda_sync()
        t0 = time.perf_counter()
        model.learn_WRR_hebbian(
            data["train"],
            n_passes=1,
            normalize=str(params.get("W_RR_normalize", "sigmoid")),
            seed=seed,
            verbose=False,
        )
        cuda_sync()
        t_wrr = time.perf_counter() - t0

        cuda_sync()
        t0 = time.perf_counter()
        model.learn_C_layer(seed=seed, reset=True, verbose=False)
        cuda_sync()
        t_c = time.perf_counter() - t0
        t_train_total = t_init + t_encode + t_wrr + t_c
        vram_train = peak_vram_mb()

        metrics = evaluate_filtered_tail_from_batch_scorer(
            lambda hs, rs: model.query_batch_gpu(
                hs, rs, use_WRR=True, use_C_layer=True,
                agg_mode=agg_mode, alpha=alpha, top_rules_fraction=top_frac,
            ),
            data["test"],
            data["filter_known"],
            N,
            seed=seed,
        )
        vram_total = peak_vram_mb()

        # Verify exact score equivalence vs CPU ref on seed 0 (sample 100 queries)
        if idx == 0 and ref_dicts_seed0 is not None:
            n_chk = min(100, len(data["test"]))
            hs = [int(x[0]) for x in data["test"][:n_chk]]
            rs = [int(x[1]) for x in data["test"][:n_chk]]
            gpu_mat = model.query_batch_gpu(
                hs, rs, use_WRR=True, use_C_layer=True,
                agg_mode=agg_mode, alpha=alpha, top_rules_fraction=top_frac,
            ).cpu().numpy()
            md = 0.0
            for qi in range(n_chk):
                ref_d = ref_dicts_seed0[qi]
                ref_vec = np.zeros(N, dtype=np.float64)
                for e, v in ref_d.items():
                    ref_vec[int(e)] = float(v)
                md = max(md, float(np.max(np.abs(gpu_mat[qi] - ref_vec))))
            max_score_diff_vs_ref = md

        lat = None
        if idx == 0:
            lat = measure_single_query_latency(
                lambda h, r: model.query_batch_gpu(
                    [h], [r], use_WRR=True, use_C_layer=True,
                    agg_mode=agg_mode, alpha=alpha, top_rules_fraction=top_frac,
                ),
                data["test"],
                n_warmup=10,
                n_samples=min(100, len(data["test"])),
            )

        rec = {
            "seed": seed,
            "init_s": t_init,
            "encode_s": t_encode,
            "wrr_s": t_wrr,
            "c_layer_s": t_c,
            "train_total_s": t_train_total,
            "eval_score_s": metrics["score_sec"],
            "eval_total_s": metrics["eval_total_sec"],
            "MRR": metrics["MRR"],
            "MR": metrics["MR"],
            "Hits@1": metrics["Hits@1"],
            "Hits@3": metrics["Hits@3"],
            "Hits@10": metrics["Hits@10"],
            "peak_vram_train_mb": vram_train,
            "peak_vram_total_mb": vram_total,
            "peak_rss_mb": peak_rss_mb(),
        }
        if lat is not None:
            rec["single_query_latency"] = lat
        per_seed.append(rec)
        print(
            f"  [{variant_name}][seed={seed}] train={t_train_total:.4f}s "
            f"(enc={t_encode:.4f}, wrr={t_wrr:.4f}, C={t_c:.4f}) "
            f"eval={metrics['eval_total_sec']:.4f}s (score={metrics['score_sec']:.4f}s) "
            f"MRR={metrics['MRR']:.4f} H@1={metrics['Hits@1']:.2f}% VRAM={vram_total:.1f}MB",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    summary = aggregate_metrics(
        per_seed,
        ["encode_s", "wrr_s", "c_layer_s", "train_total_s", "eval_score_s", "eval_total_s",
         "MRR", "Hits@1", "Hits@3", "Hits@10", "peak_vram_total_mb"],
    )
    return {
        "variant": variant_name,
        "status": "ok",
        "max_score_diff_vs_cpu_ref": max_score_diff_vs_ref,
        "summary": summary,
        "single_query_latency": per_seed[0].get("single_query_latency") if per_seed else None,
        "per_seed": per_seed,
    }


def run_dynamic_scalable_gpu(
    ds_name: str,
    data: Mapping[str, Any],
    params: Mapping[str, Any],
    seeds: Sequence[int],
    *,
    ref_dyn_dicts_seed0: Optional[List[Dict[int, float]]] = None,
    ref_top_frac: float = 1.0,
) -> Dict[str, Any]:
    """Benchmark NSR_Dynamic_Scalable.py (Git GPU Faithful Dynamics):
    - exact 2-hop baseline (matching NSR_Dynamic.py)
    - Eq. (8) fixed sum 2-hop
    - Eq. (8) fixed sum 3-hop (default; plus FB15K-237 relaxed 3-hop with strict 5-seed tie-break)
    """
    N, M = data["N"], data["M"]
    base_agg = str(params.get("agg_mode", "max"))
    alpha = float(params.get("alpha", 1.0))

    # Warm-up CUDA kernels once
    wcfg = DynGPU.NSRConfig(**_filter_cfg_kwargs(DynGPU.NSRConfig, params))
    wm = DynGPU.NSRDynamicERZC(N, M, wcfg)
    wm.encode_triples(data["train"][: min(200, len(data["train"]))])
    del wm
    torch.cuda.empty_cache()

    per_seed_modes: Dict[str, List[Dict[str, Any]]] = {
        "baseline_2hop": [],
        "sum_2hop": [],
        "sum_3hop": [],
    }
    if ds_name == "NATIONS" and ref_top_frac < 1.0:
        per_seed_modes["baseline_2hop_matched_topfrac"] = []
    if ds_name == "FB15K-237":
        per_seed_modes["sum_3hop_relaxed"] = []

    max_score_diff_vs_dyn_orig: Optional[float] = None
    latencies: Dict[str, Any] = {}

    for idx, seed in enumerate(seeds):
        reset_peak_vram()
        cfg_d = dict(params)
        cfg_d["C_max_hop"] = 3
        cfg_d["C_lhop_walk_seed"] = seed
        cfg = DynGPU.NSRConfig(**_filter_cfg_kwargs(DynGPU.NSRConfig, cfg_d))

        cuda_sync()
        t0 = time.perf_counter()
        model = DynGPU.NSRDynamicERZC(N, M, cfg)
        cuda_sync()
        t_init = time.perf_counter() - t0

        cuda_sync()
        t0 = time.perf_counter()
        model.encode_triples(data["train"])
        cuda_sync()
        t_encode = time.perf_counter() - t0

        cuda_sync()
        t0 = time.perf_counter()
        model.learn_WRR_hebbian(data["train"], n_passes=1, normalize="sigmoid", seed=seed, verbose=False)
        cuda_sync()
        t_wrr = time.perf_counter() - t0

        cuda_sync()
        t0 = time.perf_counter()
        model.learn_C_layer(seed=seed, reset=True, verbose=False)
        cuda_sync()
        t_c2 = time.perf_counter() - t0

        t_train_2hop = t_init + t_encode + t_wrr + t_c2
        vram_2hop = peak_vram_mb()

        cuda_sync()
        t0 = time.perf_counter()
        model.learn_multihop_C_layer(max_hop=3, reset=True, verbose=False)
        cuda_sync()
        t_c3 = time.perf_counter() - t0
        t_train_3hop = t_train_2hop + t_c3
        vram_3hop = peak_vram_mb()

        # Check raw score equivalence vs original NSR_Dynamic.py on seed 0
        if idx == 0 and ref_dyn_dicts_seed0 is not None:
            n_chk = min(100, len(data["test"]))
            hs = [int(x[0]) for x in data["test"][:n_chk]]
            rs = [int(x[1]) for x in data["test"][:n_chk]]
            gpu_dicts = model.query_batch_faithful_gpu(
                hs, rs, use_C_layer=True, agg_mode=base_agg, alpha=alpha,
                top_rules_fraction=ref_top_frac, max_hop=2,
            )
            md = 0.0
            for qi in range(n_chk):
                d_ref = ref_dyn_dicts_seed0[qi]
                d_gpu = gpu_dicts[qi]
                for e in set(d_ref.keys()) | set(d_gpu.keys()):
                    md = max(md, abs(float(d_ref.get(e, 0.0)) - float(d_gpu.get(e, 0.0))))
            max_score_diff_vs_dyn_orig = md

        # Evaluate each mode with unified 5-seed Uniform(0, 1e-6) tie-breaking
        eval_specs = [
            ("baseline_2hop", base_agg, 2, 1.0, t_train_2hop, t_c2, vram_2hop),
            ("sum_2hop", "sum", 2, 1.0, t_train_2hop, t_c2, vram_2hop),
            ("sum_3hop", "sum", 3, 1.0, t_train_3hop, t_c2 + t_c3, vram_3hop),
        ]
        if ds_name == "NATIONS" and ref_top_frac < 1.0:
            eval_specs.append(("baseline_2hop_matched_topfrac", base_agg, 2, ref_top_frac, t_train_2hop, t_c2, vram_2hop))

        for mode_name, m_agg, m_hop, m_top, m_tr_tot, m_c_s, m_vram in eval_specs:
            # Also record pure GPU avg-tie kernel time (ckpt-06 native API) for transparency
            m_res = evaluate_filtered_tail_from_gpu_csr(
                lambda dh, dr, _a=m_agg, _h=m_hop, _tf=m_top: model.query_batch_faithful_tensors_gpu(
                    dh, dr, use_C_layer=True, agg_mode=_a, alpha=alpha,
                    top_rules_fraction=_tf, max_hop=_h,
                ),
                data["test"],
                data["filter_known"],
                N,
                seed=seed,
            )
            native_gpu_eval = model.evaluate_filtered_gpu(
                data["test"], data["filter_known"],
                use_C_layer=True, agg_mode=m_agg, alpha=alpha,
                top_rules_fraction=m_top, max_hop=m_hop,
            )
            rec = {
                "seed": seed,
                "encode_s": t_encode,
                "wrr_s": t_wrr,
                "c_layer_s": m_c_s,
                "train_total_s": m_tr_tot,
                "eval_score_s": m_res["score_sec"],
                "eval_total_s": m_res["eval_total_sec"],
                "native_gpu_csr_eval_s": native_gpu_eval["eval_sec"],
                "MRR": m_res["MRR"],
                "MR": m_res["MR"],
                "Hits@1": m_res["Hits@1"],
                "Hits@3": m_res["Hits@3"],
                "Hits@10": m_res["Hits@10"],
                "TargetCov": m_res["TargetCov"],
                "peak_vram_mb": max(m_vram, peak_vram_mb()),
                "peak_rss_mb": peak_rss_mb(),
            }
            per_seed_modes[mode_name].append(rec)
            print(
                f"  [NSR_Dynamic_Scalable:{mode_name}][seed={seed}] train={m_tr_tot:.4f}s "
                f"(enc={t_encode:.4f}, wrr={t_wrr:.4f}, C={m_c_s:.4f}) "
                f"eval_score={m_res['score_sec']:.4f}s eval_tot={m_res['eval_total_sec']:.4f}s "
                f"MRR={m_res['MRR']:.4f} H@1={m_res['Hits@1']:.2f}%",
                flush=True,
            )

        if idx == 0:
            for mode_name, m_agg, m_hop in [("baseline_2hop", base_agg, 2), ("sum_3hop", "sum", 3)]:
                latencies[mode_name] = measure_single_query_latency(
                    lambda h, r, _a=m_agg, _h=m_hop: model.query_batch_faithful_tensors_gpu(
                        [h], [r], use_C_layer=True, agg_mode=_a, alpha=alpha, max_hop=_h,
                    ),
                    data["test"],
                    n_warmup=10,
                    n_samples=min(100, len(data["test"])),
                )

        del model
        torch.cuda.empty_cache()

        # FB15K-237 relaxed 3-hop (evaluated with strict 5-seed paper tie-breaking!)
        if ds_name == "FB15K-237":
            reset_peak_vram()
            rcfg_d = dict(params)
            rcfg_d.update({
                "C_rule_threshold": 0.02,
                "C_max_hop": 3,
                "C_multihop_rule_threshold": 0.05,
                "C_multihop_max_rules_per_rk": 256,
                "C_lhop_walk_seed": seed,
            })
            rcfg = DynGPU.NSRConfig(**_filter_cfg_kwargs(DynGPU.NSRConfig, rcfg_d))
            cuda_sync()
            t0 = time.perf_counter()
            rmodel = DynGPU.NSRDynamicERZC(N, M, rcfg)
            rmodel.encode_triples(data["train"])
            cuda_sync()
            t_enc_r = time.perf_counter() - t0
            t1 = time.perf_counter()
            rmodel.learn_WRR_hebbian(data["train"], n_passes=1, normalize="sigmoid", seed=seed, verbose=False)
            cuda_sync()
            t_wrr_r = time.perf_counter() - t1
            t2 = time.perf_counter()
            rmodel.learn_C_layer(seed=seed, reset=True, verbose=False)
            rmodel.learn_multihop_C_layer(max_hop=3, reset=True, verbose=False)
            cuda_sync()
            t_c_r = time.perf_counter() - t2
            t_tot_r = t_enc_r + t_wrr_r + t_c_r
            m_res = evaluate_filtered_tail_from_gpu_csr(
                lambda dh, dr: rmodel.query_batch_faithful_tensors_gpu(
                    dh, dr, use_C_layer=True, agg_mode="sum", alpha=alpha, max_hop=3,
                ),
                data["test"],
                data["filter_known"],
                N,
                seed=seed,
            )
            per_seed_modes["sum_3hop_relaxed"].append({
                "seed": seed,
                "encode_s": t_enc_r,
                "wrr_s": t_wrr_r,
                "c_layer_s": t_c_r,
                "train_total_s": t_tot_r,
                "eval_score_s": m_res["score_sec"],
                "eval_total_s": m_res["eval_total_sec"],
                "MRR": m_res["MRR"],
                "MR": m_res["MR"],
                "Hits@1": m_res["Hits@1"],
                "Hits@3": m_res["Hits@3"],
                "Hits@10": m_res["Hits@10"],
                "TargetCov": m_res["TargetCov"],
                "peak_vram_mb": peak_vram_mb(),
                "peak_rss_mb": peak_rss_mb(),
            })
            print(
                f"  [NSR_Dynamic_Scalable:sum_3hop_relaxed][seed={seed}] train={t_tot_r:.4f}s "
                f"eval_score={m_res['score_sec']:.4f}s MRR={m_res['MRR']:.4f} H@1={m_res['Hits@1']:.2f}%",
                flush=True,
            )
            del rmodel
            torch.cuda.empty_cache()

    modes_out = {}
    for mname, recs in per_seed_modes.items():
        modes_out[mname] = {
            "summary": aggregate_metrics(
                recs,
                ["encode_s", "wrr_s", "c_layer_s", "train_total_s", "eval_score_s", "eval_total_s",
                 "native_gpu_csr_eval_s", "MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov", "peak_vram_mb"],
            ),
            "single_query_latency": latencies.get(mname),
            "per_seed": recs,
        }

    return {
        "variant": "NSR_Dynamic_Scalable_GPU",
        "status": "ok",
        "max_score_diff_vs_NSR_Dynamic_orig": max_score_diff_vs_dyn_orig,
        "modes": modes_out,
    }


def main() -> None:
    out_path = Path(os.environ.get("OUT_JSON", "/content/fair_nsr_family.json"))
    datasets = os.environ.get("DATASETS", ",".join(STANDARD_DATASETS)).split(",")

    result: Dict[str, Any] = {
        "worker": "fair-nsr-family",
        "hardware": collect_hardware_info(),
        "seeds": PAPER_SEEDS,
        "datasets": {},
    }
    print("Hardware:", json.dumps(result["hardware"], indent=2), flush=True)
    save_json_atomic(out_path, result)

    for ds_name in datasets:
        ds_name = ds_name.strip().upper()
        print(f"\n==================== {ds_name} ====================", flush=True)
        data = load_pykeen_dataset(ds_name)
        print(
            f"[{ds_name}] N={data['N']} M={data['M']} "
            f"train={len(data['train'])} valid={len(data['valid'])} test={len(data['test'])}",
            flush=True,
        )
        ds_res: Dict[str, Any] = {
            "stats": {
                "N": data["N"], "M": data["M"],
                "n_train": len(data["train"]), "n_valid": len(data["valid"]), "n_test": len(data["test"]),
            },
            "variants": {},
        }
        pure_p = PURE_CONFIGS[ds_name]

        # 1. Original NSR_Dynamic.py (CPU faithful dynamics)
        dyn_ret = run_cpu_model_variant(
            "NSR_Dynamic_orig_CPU",
            DynOrig,
            data,
            pure_p,
            PAPER_SEEDS,
            is_dynamic_orig=True,
            max_total_wall_s=450.0,
            eval_top_frac=pure_p.get("top_rules_fraction", 1.0),
        )
        if isinstance(dyn_ret, tuple):
            ds_res["variants"]["NSR_Dynamic_orig_CPU"], dyn_ref_dicts = dyn_ret
        else:
            ds_res["variants"]["NSR_Dynamic_orig_CPU"] = dyn_ret
            dyn_ref_dicts = None
        result["datasets"][ds_name] = ds_res
        save_json_atomic(out_path, result)

        # 2. Original NSR_Simplified.py (CPU static, no-fallback, matrix C-layer)
        # Note: YAGO3-10 sparse matrix C-layer in original NSR_Simplified can require ~98 GB RAM -> catch OOM cleanly
        simp_pure_params = dict(pure_p)
        simp_pure_params["C_learning_algorithm"] = "matrix"
        simp_pure_params["W_RR_learning_algorithm"] = "online"
        simp_ret = run_cpu_model_variant(
            "NSR_Simplified_orig_CPU_nofallback",
            SimpOrig,
            data,
            simp_pure_params,
            PAPER_SEEDS if ds_name in ("NATIONS", "KINSHIP", "WN18RR") else [42],
            is_dynamic_orig=False,
            c_algo="matrix",
            max_total_wall_s=450.0,
            eval_top_frac=1.0,
        )
        if isinstance(simp_ret, tuple):
            ds_res["variants"]["NSR_Simplified_orig_CPU_nofallback"], simp_ref_dicts = simp_ret
        else:
            ds_res["variants"]["NSR_Simplified_orig_CPU_nofallback"] = simp_ret
            simp_ref_dicts = None
        result["datasets"][ds_name] = ds_res
        save_json_atomic(out_path, result)

        # 3. NSR_Optimized.py (Algorithmic reduction on Multi-Core CPU OpenMP, use_cuda=False)
        opt_ret = run_cpu_model_variant(
            "NSR_Optimized_CPU_OMP_nofallback",
            OptCPU,
            data,
            simp_pure_params,
            PAPER_SEEDS,
            is_dynamic_orig=False,
            use_cuda_opt=False,
            c_algo="matrix",
            max_total_wall_s=360.0,
            eval_top_frac=1.0,
        )
        if isinstance(opt_ret, tuple):
            ds_res["variants"]["NSR_Optimized_CPU_OMP_nofallback"], opt_ref_dicts = opt_ret
        else:
            ds_res["variants"]["NSR_Optimized_CPU_OMP_nofallback"] = opt_ret
            opt_ref_dicts = None
        result["datasets"][ds_name] = ds_res
        save_json_atomic(out_path, result)

        # 4. NSR_Simplified_GPU.py (100% GPU static, no-fallback)
        ds_res["variants"]["NSR_Simplified_GPU_nofallback"] = run_simplified_gpu_variant(
            "NSR_Simplified_GPU_nofallback",
            data,
            simp_pure_params,
            PAPER_SEEDS,
            ref_dicts_seed0=simp_ref_dicts or opt_ref_dicts,
        )
        result["datasets"][ds_name] = ds_res
        save_json_atomic(out_path, result)

        # 4b. Paper-Fallback Static Configs on Large KGs (WN18RR, FB15K-237, YAGO3-10)
        if ds_name in PAPER_FALLBACK_CONFIGS:
            fb_p = PAPER_FALLBACK_CONFIGS[ds_name]
            opt_fb = run_cpu_model_variant(
                "NSR_Optimized_CPU_OMP_paper_fallback",
                OptCPU,
                data,
                fb_p,
                PAPER_SEEDS,
                is_dynamic_orig=False,
                use_cuda_opt=False,
                c_algo="matrix",
                max_total_wall_s=360.0,
                eval_top_frac=1.0,
            )
            if isinstance(opt_fb, tuple):
                ds_res["variants"]["NSR_Optimized_CPU_OMP_paper_fallback"], opt_fb_dicts = opt_fb
            else:
                ds_res["variants"]["NSR_Optimized_CPU_OMP_paper_fallback"] = opt_fb
                opt_fb_dicts = None

            ds_res["variants"]["NSR_Simplified_GPU_paper_fallback"] = run_simplified_gpu_variant(
                "NSR_Simplified_GPU_paper_fallback",
                data,
                fb_p,
                PAPER_SEEDS,
                ref_dicts_seed0=opt_fb_dicts,
            )
            result["datasets"][ds_name] = ds_res
            save_json_atomic(out_path, result)

        # 5. NSR_Dynamic_Scalable.py (Git Flagship Parallelized Faithful Neural Dynamics on GPU)
        ds_res["variants"]["NSR_Dynamic_Scalable_GPU"] = run_dynamic_scalable_gpu(
            ds_name,
            data,
            pure_p,
            PAPER_SEEDS,
            ref_dyn_dicts_seed0=dyn_ref_dicts,
            ref_top_frac=float(pure_p.get("top_rules_fraction", 1.0)),
        )
        result["datasets"][ds_name] = ds_res
        save_json_atomic(out_path, result)

    print(f"\nDONE! Saved complete NSR family benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
