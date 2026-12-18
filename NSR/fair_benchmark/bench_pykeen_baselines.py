"""Worker 2: Fair PyKEEN Embedding Baselines on Colab L4 (Original Paper Tables 1, 2, 5, 7, 8, 9).

Runs ConvE, RotatE, DistMult, ComplEx via PyKEEN on the EXACT same Colab L4 hardware,
identical PyKEEN dataset splits, and unified 5-seed [42..46] Uniform(0, 1e-6) filtered-tail evaluator.

Fairness design (Dual-Regime + Per-Epoch Time-MRR Pareto Curve):
  1. Paper-exact regime (Appendix C.3 Table 5: dim=100 small / 200 large, batch_size=32, 150 epochs)
     on small datasets (NATIONS, KINSHIP) and timed comparison on larger datasets.
  2. GPU-fair tuned-batch regime (batch_size=512 on small/med, 1024 on YAGO3-10, full L4 utilization)
     across all 5 paper seeds [42..46], recording cumulative wall-clock training time vs Test MRR at
     checkpoint epochs [1, 2, 5, 10, 20, 40, 80, 150] (excluding eval time from training time)
     so we get exact Time-MRR Pareto curves and Time-to-Accuracy without handicapping baselines.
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_eval import (
    PAPER_SEEDS,
    STANDARD_DATASETS,
    aggregate_metrics,
    collect_hardware_info,
    cuda_sync,
    evaluate_filtered_tail_from_batch_scorer,
    load_pykeen_dataset,
    measure_single_query_latency,
    peak_rss_mb,
    peak_vram_mb,
    reset_peak_vram,
    save_json_atomic,
)


def _set_all_seeds(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_pykeen_model_and_loop(
    model_name: str,
    ds_name: str,
    pykeen_ds,
    *,
    seed: int,
    batch_size: int,
    device: torch.device,
):
    """Build exact PyKEEN model & training loop matching Paper Appendix C.3 Table 5."""
    from pykeen.models import ComplEx, ConvE, DistMult, RotatE
    from pykeen.training import LCWATrainingLoop, SLCWATrainingLoop
    from pykeen.triples import TriplesFactory

    is_large = ds_name in ("WN18RR", "FB15K-237", "YAGO3-10")
    dim = 200 if is_large else 100

    base_tf = pykeen_ds.training
    if model_name == "ConvE":
        # Paper Table 5: ConvE requires create_inverse=True
        tf = TriplesFactory(
            mapped_triples=base_tf.mapped_triples,
            entity_to_id=base_tf.entity_to_id,
            relation_to_id=base_tf.relation_to_id,
            create_inverse_triples=True,
        )
        model = ConvE(
            triples_factory=tf,
            embedding_dim=dim,
            output_channels=32,
            input_dropout=0.2,
            feature_map_dropout=0.2,
            output_dropout=0.3,
            random_seed=seed,
        ).to(device)
        lr = 1e-3
        loop_cls = LCWATrainingLoop
    elif model_name == "RotatE":
        tf = base_tf
        model = RotatE(
            triples_factory=tf,
            embedding_dim=dim,
            random_seed=seed,
        ).to(device)
        lr = 5e-4
        loop_cls = SLCWATrainingLoop
    elif model_name == "DistMult":
        tf = base_tf
        model = DistMult(
            triples_factory=tf,
            embedding_dim=dim,
            random_seed=seed,
        ).to(device)
        lr = 1e-3
        loop_cls = LCWATrainingLoop
    elif model_name == "ComplEx":
        tf = base_tf
        model = ComplEx(
            triples_factory=tf,
            embedding_dim=dim,
            random_seed=seed,
        ).to(device)
        lr = 1e-3
        loop_cls = LCWATrainingLoop
    else:
        raise ValueError(f"Unknown model: {model_name}")

    optimizer = torch.optim.Adam(params=model.get_grad_params(), lr=lr)
    loop = loop_cls(model=model, triples_factory=tf, optimizer=optimizer)
    return model, tf, loop


def run_pykeen_model_regime(
    model_name: str,
    regime_name: str,
    ds_name: str,
    data: Mapping[str, Any],
    *,
    seeds: Sequence[int],
    batch_size: int,
    max_epochs: int,
    ckpt_epochs: Sequence[int],
    max_seed_train_sec: float,
) -> Dict[str, Any]:
    """Train a PyKEEN baseline across seeds, logging exact cumulative train time vs Test MRR."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N = data["N"]
    pykeen_ds = data["pykeen_dataset"]
    per_seed: List[Dict[str, Any]] = []

    for idx, seed in enumerate(seeds):
        try:
            _set_all_seeds(seed)
            reset_peak_vram()
            model, tf, loop = build_pykeen_model_and_loop(
                model_name, ds_name, pykeen_ds, seed=seed, batch_size=batch_size, device=device
            )

            def score_batch(hs: List[int], rs: List[int]) -> torch.Tensor:
                hr = torch.tensor(list(zip(hs, rs)), dtype=torch.long, device=device)
                return model.score_t(hr)

            cum_train_s = 0.0
            cur_epoch = 0
            pareto_points: List[Dict[str, Any]] = []
            stopped_by_budget = False

            sorted_ckpts = sorted(set(e for e in ckpt_epochs if e <= max_epochs))
            if max_epochs not in sorted_ckpts:
                sorted_ckpts.append(max_epochs)

            for target_ep in sorted_ckpts:
                delta_ep = target_ep - cur_epoch
                if delta_ep <= 0:
                    continue
                if cum_train_s >= max_seed_train_sec:
                    stopped_by_budget = True
                    break

                # Train epoch-by-epoch if budget could be exceeded, else in chunk
                model.train()
                cuda_sync()
                t0 = time.perf_counter()
                loop.train(
                    triples_factory=tf,
                    num_epochs=delta_ep,
                    batch_size=batch_size,
                    use_tqdm=False,
                    use_tqdm_batch=False,
                )
                cuda_sync()
                dt = time.perf_counter() - t0
                cum_train_s += dt
                cur_epoch = target_ep

                # Evaluate checkpoint (eval time NOT added to cum_train_s!)
                model.eval()
                ev = evaluate_filtered_tail_from_batch_scorer(
                    score_batch, data["test"], data["filter_known"], N, seed=seed, device=str(device)
                )
                pareto_points.append({
                    "epoch": cur_epoch,
                    "cum_train_s": cum_train_s,
                    "MRR": ev["MRR"],
                    "Hits@1": ev["Hits@1"],
                    "Hits@3": ev["Hits@3"],
                    "Hits@10": ev["Hits@10"],
                    "eval_score_s": ev["score_sec"],
                    "eval_total_s": ev["eval_total_sec"],
                })
                if cum_train_s >= max_seed_train_sec:
                    stopped_by_budget = True
                    break

            final_pt = pareto_points[-1]
            vram_peak = peak_vram_mb()

            lat = None
            if idx == 0:
                model.eval()
                lat = measure_single_query_latency(
                    lambda h, r: model.score_t(torch.tensor([[h, r]], dtype=torch.long, device=device)),
                    data["test"],
                    n_warmup=10,
                    n_samples=min(100, len(data["test"])),
                )

            rec = {
                "seed": seed,
                "epochs_completed": cur_epoch,
                "stopped_by_budget": stopped_by_budget,
                "train_total_s": cum_train_s,
                "eval_score_s": final_pt["eval_score_s"],
                "eval_total_s": final_pt["eval_total_s"],
                "MRR": final_pt["MRR"],
                "Hits@1": final_pt["Hits@1"],
                "Hits@3": final_pt["Hits@3"],
                "Hits@10": final_pt["Hits@10"],
                "peak_vram_mb": vram_peak,
                "peak_rss_mb": peak_rss_mb(),
                "pareto_curve": pareto_points,
            }
            if lat is not None:
                rec["single_query_latency"] = lat
            per_seed.append(rec)
            print(
                f"  [{ds_name}][{model_name}/{regime_name}][seed={seed}] ep={cur_epoch} "
                f"train={cum_train_s:.2f}s eval={final_pt['eval_total_s']:.3f}s "
                f"MRR={final_pt['MRR']:.4f} H@1={final_pt['Hits@1']:.2f}% VRAM={vram_peak:.0f}MB",
                flush=True,
            )
            del model, loop, tf
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [{ds_name}][{model_name}/{regime_name}][seed={seed}] ERROR: {e}", flush=True)
            return {
                "model": model_name,
                "regime": regime_name,
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-1000:],
                "per_seed": per_seed,
            }

    # Aggregate Pareto curve across seeds by epoch
    epoch_buckets: Dict[int, List[Dict[str, Any]]] = {}
    for rec in per_seed:
        for pt in rec["pareto_curve"]:
            epoch_buckets.setdefault(pt["epoch"], []).append(pt)
    pareto_summary = []
    for ep in sorted(epoch_buckets.keys()):
        pts = epoch_buckets[ep]
        agg = aggregate_metrics(pts, ["cum_train_s", "MRR", "Hits@1", "Hits@3", "Hits@10"])
        pareto_summary.append({"epoch": ep, **agg})

    return {
        "model": model_name,
        "regime": regime_name,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "status": "ok",
        "n_seeds": len(per_seed),
        "summary": aggregate_metrics(
            per_seed,
            ["train_total_s", "eval_score_s", "eval_total_s", "MRR", "Hits@1", "Hits@3", "Hits@10", "peak_vram_mb"],
        ),
        "pareto_summary": pareto_summary,
        "single_query_latency": per_seed[0].get("single_query_latency") if per_seed else None,
        "per_seed": per_seed,
    }


def main() -> None:
    out_path = Path(os.environ.get("OUT_JSON", "/content/fair_pykeen_baselines.json"))
    datasets = os.environ.get("DATASETS", ",".join(STANDARD_DATASETS)).split(",")

    result: Dict[str, Any] = {
        "worker": "fair-pykeen-embed",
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
        ds_res: Dict[str, Any] = {
            "stats": {
                "N": data["N"], "M": data["M"],
                "n_train": len(data["train"]), "n_valid": len(data["valid"]), "n_test": len(data["test"]),
            },
            "models": {},
        }

        if ds_name in ("NATIONS", "KINSHIP"):
            # Small datasets: run BOTH Paper-Exact (bs=32, 150ep) AND GPU-Fair (bs=256, 150ep) across all 5 seeds
            for m in ("ConvE", "RotatE", "DistMult", "ComplEx"):
                ds_res["models"][f"{m}_paper_bs32"] = run_pykeen_model_regime(
                    m, "paper_bs32", ds_name, data,
                    seeds=PAPER_SEEDS, batch_size=32, max_epochs=150,
                    ckpt_epochs=[1, 5, 15, 30, 60, 100, 150],
                    max_seed_train_sec=180.0,
                )
                result["datasets"][ds_name] = ds_res
                save_json_atomic(out_path, result)

                if m in ("ConvE", "RotatE"):
                    ds_res["models"][f"{m}_gpu_bs256"] = run_pykeen_model_regime(
                        m, "gpu_bs256", ds_name, data,
                        seeds=PAPER_SEEDS, batch_size=256, max_epochs=150,
                        ckpt_epochs=[1, 5, 15, 30, 60, 100, 150],
                        max_seed_train_sec=120.0,
                    )
                    result["datasets"][ds_name] = ds_res
                    save_json_atomic(out_path, result)

        elif ds_name == "WN18RR":
            # GPU-fair full 5-seed ConvE, RotatE, DistMult, ComplEx with Pareto checkpoints
            for m, bs, eps in [
                ("ConvE", 512, 100),
                ("RotatE", 512, 150),
                ("DistMult", 512, 100),
                ("ComplEx", 512, 100),
            ]:
                ds_res["models"][f"{m}_gpu_bs{bs}"] = run_pykeen_model_regime(
                    m, f"gpu_bs{bs}", ds_name, data,
                    seeds=PAPER_SEEDS, batch_size=bs, max_epochs=eps,
                    ckpt_epochs=[1, 3, 10, 25, 50, 100, 150],
                    max_seed_train_sec=180.0,
                )
                result["datasets"][ds_name] = ds_res
                save_json_atomic(out_path, result)

        elif ds_name == "FB15K-237":
            for m, bs, eps in [
                ("ConvE", 512, 100),
                ("RotatE", 1024, 150),
                ("DistMult", 1024, 100),
                ("ComplEx", 1024, 100),
            ]:
                ds_res["models"][f"{m}_gpu_bs{bs}"] = run_pykeen_model_regime(
                    m, f"gpu_bs{bs}", ds_name, data,
                    seeds=PAPER_SEEDS, batch_size=bs, max_epochs=eps,
                    ckpt_epochs=[1, 3, 10, 25, 50, 100, 150],
                    max_seed_train_sec=240.0,
                )
                result["datasets"][ds_name] = ds_res
                save_json_atomic(out_path, result)

        elif ds_name == "YAGO3-10":
            # Large 1.08M triples: GPU-fair high-utilization batch size (1024) + Pareto curve
            for m, bs, eps, budget_s in [
                ("ConvE", 1024, 40, 240.0),
                ("RotatE", 2048, 80, 240.0),
                ("DistMult", 1024, 40, 180.0),
            ]:
                ds_res["models"][f"{m}_gpu_bs{bs}"] = run_pykeen_model_regime(
                    m, f"gpu_bs{bs}", ds_name, data,
                    seeds=PAPER_SEEDS, batch_size=bs, max_epochs=eps,
                    ckpt_epochs=[1, 2, 5, 10, 20, 40, 80],
                    max_seed_train_sec=budget_s,
                )
                result["datasets"][ds_name] = ds_res
                save_json_atomic(out_path, result)

    print(f"\nDONE! Saved complete PyKEEN baseline benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
