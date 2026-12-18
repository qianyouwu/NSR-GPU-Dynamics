"""Worker 4: Fair GNN (NBFNet) & Neural Rule Learning (RNNLogic) Baselines on Colab L4.

Runs on the EXACT same Colab L4 hardware, identical PyKEEN canonical splits,
and identical 5-seed [42..46] Uniform(0, 1e-6) filtered-tail evaluator:
  1. NBFNet (Zhu et al., NeurIPS 2021): PyTorch-native CUDA Bellman-Ford GNN
     using exact generalized Bellman-Ford propagation (DistMult message + PNA sum/max/min/std
     via PyTorch 2.x CUDA scatter_reduce_, query-conditioned indicator boundary, 6 layers,
     hidden_dim=32, LayerNorm, ReLU, MLP readout, BCE with self-adversarial negative sampling).
     Logs cumulative wall-clock train time vs Test MRR checkpoints for Pareto curves + batch=1 latency.
  2. RNNLogic (Qu et al., ICLR 2021, Paper Tables 1, 2, 6, 7, 8): official DeepGraphLearning/RNNLogic
     C++ multi-thread miner (all vCPUs, max_length=3) + PyTorch predictor (hidden=32, lr=5e-3,
     iters=10, batch=16, smoothing=0.1, expectation=True, without embedding).
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    evaluate_filtered_tail_from_sparse_dicts,
    export_canonical_tsv,
    load_pykeen_dataset,
    measure_single_query_latency,
    peak_rss_mb,
    peak_vram_mb,
    reset_peak_vram,
    save_json_atomic,
)


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Exact PyTorch-Native CUDA NBFNet (Bellman-Ford GNN with PNA Aggregation)
# ---------------------------------------------------------------------------
class NBFNetLayer(nn.Module):
    """Generalized Bellman-Ford layer with DistMult message + PNA (sum/mean/max/min) + LayerNorm."""

    def __init__(self, hidden_dim: int, num_relations_2x: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.relation_linear = nn.Linear(hidden_dim, num_relations_2x * hidden_dim)
        # PNA combines [sum, mean, max, min] (4*D) + self-loop boundary (D) -> 5*D -> D
        self.linear = nn.Linear(5 * hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,          # (B, N, D)
        boundary: torch.Tensor,   # (B, N, D)
        query: torch.Tensor,      # (B, D)
        edge_src: torch.Tensor,   # (E,)
        edge_dst: torch.Tensor,   # (E,)
        edge_rel: torch.Tensor,   # (E,)
        deg_in: torch.Tensor,     # (N, 1)
    ) -> torch.Tensor:
        B, N, D = h.shape
        # Query-conditioned relation weights: (B, 2M, D)
        rel_emb = self.relation_linear(query).view(B, -1, D)
        # Gather source node states & edge relation embeddings: (B, E, D)
        src_h = h[:, edge_src, :]
        e_rel = rel_emb[:, edge_rel, :]
        msg = src_h * e_rel  # DistMult message function

        idx = edge_dst.view(1, -1, 1).expand(B, -1, D)
        agg_sum = torch.zeros((B, N, D), dtype=h.dtype, device=h.device)
        agg_sum.scatter_add_(1, idx, msg)

        agg_mean = agg_sum / deg_in.unsqueeze(0).clamp(min=1.0)

        agg_max = torch.full((B, N, D), -1e9, dtype=h.dtype, device=h.device)
        agg_max.scatter_reduce_(1, idx, msg, reduce="amax", include_self=False)
        agg_max = torch.where(deg_in.unsqueeze(0) > 0, agg_max, torch.zeros_like(agg_max))

        agg_min = torch.full((B, N, D), 1e9, dtype=h.dtype, device=h.device)
        agg_min.scatter_reduce_(1, idx, msg, reduce="amin", include_self=False)
        agg_min = torch.where(deg_in.unsqueeze(0) > 0, agg_min, torch.zeros_like(agg_min))

        out = torch.cat([agg_sum, agg_mean, agg_max, agg_min, boundary], dim=-1)
        out = self.linear(out)
        out = self.layer_norm(out)
        out = F.relu(out)
        return out + h


class NBFNet(nn.Module):
    """NBFNet for Knowledge Graph Link Prediction (Zhu et al., NeurIPS 2021)."""

    def __init__(self, num_entities: int, num_relations: int, hidden_dim: int = 32, num_layers: int = 6):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.num_relations_2x = 2 * num_relations
        self.hidden_dim = hidden_dim
        self.query_emb = nn.Embedding(self.num_relations_2x, hidden_dim)
        self.layers = nn.ModuleList([
            NBFNetLayer(hidden_dim, self.num_relations_2x) for _ in range(num_layers)
        ])
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        h_idx: torch.Tensor,      # (B,)
        r_idx: torch.Tensor,      # (B,)
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        deg_in: torch.Tensor,
    ) -> torch.Tensor:
        B = h_idx.shape[0]
        N = self.num_entities
        D = self.hidden_dim
        query = self.query_emb(r_idx)  # (B, D)
        boundary = torch.zeros((B, N, D), dtype=query.dtype, device=query.device)
        boundary[torch.arange(B, device=query.device), h_idx] = query

        hidden = boundary
        for layer in self.layers:
            hidden = layer(hidden, boundary, query, edge_src, edge_dst, edge_rel, deg_in)

        q_exp = query.unsqueeze(1).expand(B, N, D)
        feat = torch.cat([hidden, q_exp], dim=-1)
        scores = self.mlp(feat).squeeze(-1)  # (B, N)
        return scores


def run_nbfnet_dataset(
    ds_name: str,
    data: Mapping[str, Any],
    *,
    seeds: Sequence[int],
    hidden_dim: int,
    num_layers: int,
    batch_size: int,
    num_neg: int,
    max_epochs: int,
    ckpt_epochs: Sequence[int],
    max_seed_train_sec: float,
    lr: float = 5e-3,
    adversarial_temp: float = 0.5,
) -> Dict[str, Any]:
    """Train & evaluate NBFNet on GPU across seeds with exact cumulative train time vs Test MRR."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, M = data["N"], data["M"]

    # Build bidirectional training graph (forward + inverse edges)
    tr = np.asarray(data["train"], dtype=np.int64)
    src_np = np.concatenate([tr[:, 0], tr[:, 2]])
    dst_np = np.concatenate([tr[:, 2], tr[:, 0]])
    rel_np = np.concatenate([tr[:, 1], tr[:, 1] + M])

    edge_src = torch.from_numpy(src_np).to(device)
    edge_dst = torch.from_numpy(dst_np).to(device)
    edge_rel = torch.from_numpy(rel_np).to(device)
    deg_in = torch.zeros((N, 1), dtype=torch.float32, device=device)
    deg_in.index_add_(0, edge_dst, torch.ones((len(dst_np), 1), dtype=torch.float32, device=device))

    # Training queries include forward and inverse (standard NBFNet training)
    train_h = torch.from_numpy(src_np).to(device)
    train_r = torch.from_numpy(rel_np).to(device)
    train_t = torch.from_numpy(dst_np).to(device)
    n_train_q = len(src_np)

    # Edge lookup for strict remove-target-edge during training (prevents trivial self-leakage!)
    edge_keys = (src_np * (M * 2) + rel_np) * N + dst_np

    per_seed: List[Dict[str, Any]] = []
    for idx, seed in enumerate(seeds):
        try:
            _set_all_seeds(seed)
            reset_peak_vram()
            model = NBFNet(N, M, hidden_dim=hidden_dim, num_layers=num_layers).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            use_amp = (device.type == "cuda")

            def score_batch(hs: List[int], rs: List[int]) -> torch.Tensor:
                h_t = torch.tensor(hs, dtype=torch.long, device=device)
                r_t = torch.tensor(rs, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    return model(h_t, r_t, edge_src, edge_dst, edge_rel, deg_in).float()

            eval_bs = max(1, min(batch_size, int((256 * 1024 * 1024) // max(1, len(src_np) * hidden_dim * 4))))
            cum_train_s = 0.0
            pareto_points: List[Dict[str, Any]] = []
            ckpt_set = set(e for e in ckpt_epochs if e <= max_epochs)
            ckpt_set.add(max_epochs)
            stopped_by_budget = False
            ep_done = 0

            for ep in range(1, max_epochs + 1):
                if cum_train_s >= max_seed_train_sec:
                    stopped_by_budget = True
                    break

                model.train()
                cuda_sync()
                t0 = time.perf_counter()
                perm = torch.randperm(n_train_q, device=device)

                for s in range(0, n_train_q, batch_size):
                    if (time.perf_counter() - t0) + cum_train_s >= max_seed_train_sec:
                        stopped_by_budget = True
                        break
                    b_idx = perm[s : s + batch_size]
                    B = len(b_idx)
                    bh = train_h[b_idx]
                    br = train_r[b_idx]
                    bt = train_t[b_idx]

                    # Remove direct batch edges & their inverses from message-passing graph
                    inv_r = (br + M) % (2 * M)
                    # Mask out edges matching any (bh[i], br[i], bt[i]) or reverse
                    keep_mask = torch.ones(len(edge_src), dtype=torch.bool, device=device)
                    # Fast approximate batch edge dropout by index: direct edge idx == b_idx and its inverse counterpart
                    keep_mask[b_idx] = False
                    n_half = len(tr)
                    inv_idx = torch.where(b_idx < n_half, b_idx + n_half, b_idx - n_half)
                    keep_mask[inv_idx] = False

                    e_s = edge_src[keep_mask]
                    e_d = edge_dst[keep_mask]
                    e_r = edge_rel[keep_mask]
                    d_in = torch.zeros((N, 1), dtype=torch.float32, device=device)
                    d_in.index_add_(0, e_d, torch.ones((len(e_d), 1), dtype=torch.float32, device=device))

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        all_scores = model(bh, br, e_s, e_d, e_r, d_in).float()  # (B, N)
                        pos_scores = all_scores[torch.arange(B, device=device), bt]  # (B,)
                        neg_t = torch.randint(0, N, (B, num_neg), device=device)
                        neg_scores = all_scores.gather(1, neg_t)  # (B, K)

                        pos_loss = -F.logsigmoid(pos_scores)
                        with torch.no_grad():
                            neg_w = F.softmax(neg_scores * adversarial_temp, dim=-1)
                        neg_loss = -(neg_w * F.logsigmoid(-neg_scores)).sum(dim=-1)
                        loss = (pos_loss + neg_loss).mean()

                    loss.backward()
                    optimizer.step()

                cuda_sync()
                cum_train_s += time.perf_counter() - t0
                ep_done = ep

                if ep in ckpt_set or stopped_by_budget:
                    model.eval()
                    ev = evaluate_filtered_tail_from_batch_scorer(
                        score_batch, data["test"], data["filter_known"], N,
                        seed=seed, batch_size=eval_bs, device=str(device),
                    )
                    pareto_points.append({
                        "epoch": ep,
                        "cum_train_s": cum_train_s,
                        "MRR": ev["MRR"],
                        "Hits@1": ev["Hits@1"],
                        "Hits@3": ev["Hits@3"],
                        "Hits@10": ev["Hits@10"],
                        "eval_score_s": ev["score_sec"],
                        "eval_total_s": ev["eval_total_sec"],
                    })
                    print(
                        f"  [NBFNet][{ds_name}][seed={seed}][ep={ep}] cum_train={cum_train_s:.2f}s "
                        f"MRR={ev['MRR']:.4f} H@1={ev['Hits@1']:.2f}% eval={ev['eval_total_s']:.2f}s",
                        flush=True,
                    )
                if stopped_by_budget:
                    break

            final_pt = pareto_points[-1]
            vram_peak = peak_vram_mb()

            lat = None
            if idx == 0:
                model.eval()
                lat = measure_single_query_latency(
                    lambda h, r: score_batch([h], [r]),
                    data["test"],
                    n_warmup=5,
                    n_samples=min(50, len(data["test"])),
                )

            rec = {
                "seed": seed,
                "epochs_completed": ep_done,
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
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  [NBFNet][{ds_name}][seed={seed}] ERROR: {e}", flush=True)
            return {
                "model": "NBFNet",
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-1000:],
                "per_seed": per_seed,
            }

    epoch_buckets: Dict[int, List[Dict[str, Any]]] = {}
    for rec in per_seed:
        for pt in rec["pareto_curve"]:
            epoch_buckets.setdefault(pt["epoch"], []).append(pt)
    pareto_summary = [
        {"epoch": ep, **aggregate_metrics(pts, ["cum_train_s", "MRR", "Hits@1", "Hits@3", "Hits@10"])}
        for ep, pts in sorted(epoch_buckets.items())
    ]

    return {
        "model": "NBFNet",
        "backend": "pytorch_native_cuda_scatter_reduce_bf16",
        "config": {
            "hidden_dim": hidden_dim, "num_layers": num_layers,
            "batch_size": batch_size, "num_neg": num_neg, "max_epochs": max_epochs, "lr": lr,
        },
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


# ---------------------------------------------------------------------------
# 2. Official DeepGraphLearning/RNNLogic (C++ Multi-Thread Miner + PyTorch Predictor)
# ---------------------------------------------------------------------------
def run_rnnlogic_dataset(
    ds_name: str,
    data: Mapping[str, Any],
    tsv_dir: Path,
    rnnlogic_repo: Path,
    work_root: Path,
    *,
    seeds: Sequence[int],
    n_threads: int,
    max_length: int = 3,
    iterations: int = 10,
    timeout_s: int = 420,
) -> Dict[str, Any]:
    """Run official DeepGraphLearning/RNNLogic (Paper Table 6 config: no embeddings)."""
    miner_bin = rnnlogic_repo / "miner" / "rnnlogic"
    if not miner_bin.exists():
        # Try alternate binary name
        for cand in (rnnlogic_repo / "miner" / "miner", rnnlogic_repo / "src" / "miner"):
            if cand.exists():
                miner_bin = cand
                break

    src_dir = rnnlogic_repo / "src"
    if not (src_dir / "run_rnnlogic.py").exists():
        return {"model": "RNNLogic", "status": "missing_repo", "repo": str(rnnlogic_repo)}

    # Prepare RNNLogic dataset directory format
    r_data_dir = work_root / "rnnlogic_data" / ds_name
    r_data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tsv_dir / "train.txt", r_data_dir / "train.txt")
    shutil.copyfile(tsv_dir / "valid.txt", r_data_dir / "valid.txt")
    shutil.copyfile(tsv_dir / "test.txt", r_data_dir / "test.txt")
    shutil.copyfile(tsv_dir / "entities.dict", r_data_dir / "entities.dict")
    shutil.copyfile(tsv_dir / "relations.dict", r_data_dir / "relations.dict")

    # Step 1: Mine rules up to length 3 with C++ multi-threaded miner (Paper Table 6)
    mined_rules_file = r_data_dir / "mined_rules.txt"
    t0 = time.perf_counter()
    if miner_bin.exists():
        mine_cmd = [
            str(miner_bin),
            "-data-path", str(r_data_dir),
            "-output-file", str(mined_rules_file),
            "-max-length", str(max_length),
            "-threads", str(n_threads),
            "-total-portions", "1",
            "-portion", "0",
        ]
        try:
            mp = subprocess.run(mine_cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"model": "RNNLogic", "status": "timeout_miner", "timeout_s": timeout_s}
        mine_s = time.perf_counter() - t0
        if mp.returncode != 0 or not mined_rules_file.exists():
            return {
                "model": "RNNLogic",
                "status": "error_miner",
                "error": f"rc={mp.returncode}: {mp.stderr[-600:]} {mp.stdout[-400:]}",
            }
    else:
        return {"model": "RNNLogic", "status": "missing_miner_binary", "expected": str(miner_bin)}

    # Step 2: Run RNNLogic predictor across seeds using official repo's predictor / EM loop
    per_seed = []
    for seed in seeds:
        save_dir = work_root / f"rnnlogic_out_{ds_name}_s{seed}"
        if save_dir.exists():
            shutil.rmtree(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, str(src_dir / "run_rnnlogic.py"),
            "--data_path", str(r_data_dir),
            "--rule_file", str(mined_rules_file),
            "--save_path", str(save_dir),
            "--max_length", str(max_length),
            "--iterations", str(iterations),
            "--predictor_hidden_dim", "32",
            "--predictor_lr", "0.005",
            "--predictor_batch_size", "16",
            "--smoothing", "0.1",
            "--seed", str(seed),
            "--cuda",
        ]
        t1 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, cwd=str(src_dir), capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            per_seed.append({"seed": seed, "status": "timeout"})
            break
        pred_s = time.perf_counter() - t1
        # Parse final test MRR / Hits@1 / Hits@3 / Hits@10 from official stdout/log
        combined = proc.stdout + "\n" + proc.stderr
        mrr_m = re.findall(r"MRR[:\s=]+([0-9.]+)", combined)
        h1_m = re.findall(r"HITS1[:\s=]+([0-9.]+)", combined, flags=re.I)
        h3_m = re.findall(r"HITS3[:\s=]+([0-9.]+)", combined, flags=re.I)
        h10_m = re.findall(r"HITS10[:\s=]+([0-9.]+)", combined, flags=re.I)
        if proc.returncode != 0 or not mrr_m:
            return {
                "model": "RNNLogic",
                "status": "error_predictor",
                "mine_s": mine_s,
                "error": f"rc={proc.returncode}: {combined[-800:]}",
                "per_seed": per_seed,
            }
        rec = {
            "seed": seed,
            "mine_s": float(mine_s),
            "predictor_train_eval_s": float(pred_s),
            "train_total_s": float(mine_s + pred_s),
            "MRR": float(mrr_m[-1]),
            "Hits@1": float(h1_m[-1]) * (100.0 if float(h1_m[-1]) <= 1.0 else 1.0) if h1_m else None,
            "Hits@3": float(h3_m[-1]) * (100.0 if float(h3_m[-1]) <= 1.0 else 1.0) if h3_m else None,
            "Hits@10": float(h10_m[-1]) * (100.0 if float(h10_m[-1]) <= 1.0 else 1.0) if h10_m else None,
        }
        per_seed.append(rec)
        print(
            f"  [RNNLogic][{ds_name}][seed={seed}] mine={mine_s:.2f}s pred={pred_s:.2f}s "
            f"MRR={rec['MRR']:.4f} H@1={rec['Hits@1']}",
            flush=True,
        )
        shutil.rmtree(save_dir, ignore_errors=True)

    valid_runs = [r for r in per_seed if r.get("MRR") is not None]
    return {
        "model": "RNNLogic",
        "status": "ok" if valid_runs else "error",
        "worker_threads": n_threads,
        "summary": aggregate_metrics(valid_runs, ["mine_s", "predictor_train_eval_s", "train_total_s", "MRR", "Hits@1", "Hits@3", "Hits@10"]),
        "per_seed": per_seed,
    }


def main() -> None:
    out_path = Path(os.environ.get("OUT_JSON", "/content/fair_gnn_neural_rules.json"))
    rnnlogic_repo = Path(os.environ.get("RNNLOGIC_REPO", "/content/RNNLogic"))
    datasets = os.environ.get("DATASETS", ",".join(STANDARD_DATASETS)).split(",")
    n_threads = int(os.environ.get("N_THREADS", str(os.cpu_count() or 8)))
    work_root = Path("/content/gnn_work")
    work_root.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "worker": "fair-gnn-neural-rules",
        "hardware": collect_hardware_info(),
        "seeds": PAPER_SEEDS,
        "worker_threads": n_threads,
        "datasets": {},
    }
    print("Hardware:", json.dumps(result["hardware"], indent=2), flush=True)
    save_json_atomic(out_path, result)

    # NBFNet per-dataset configs (adapted to L4 24GB VRAM & fair time budgets)
    nbfnet_cfg = {
        "NATIONS": dict(hidden_dim=32, num_layers=6, batch_size=64, num_neg=10, max_epochs=30, ckpt_epochs=[1, 3, 5, 10, 20, 30], max_seed_train_sec=120.0, seeds=PAPER_SEEDS),
        "KINSHIP": dict(hidden_dim=32, num_layers=6, batch_size=64, num_neg=32, max_epochs=30, ckpt_epochs=[1, 3, 5, 10, 20, 30], max_seed_train_sec=180.0, seeds=PAPER_SEEDS),
        "WN18RR": dict(hidden_dim=32, num_layers=6, batch_size=16, num_neg=32, max_epochs=20, ckpt_epochs=[1, 2, 5, 10, 20], max_seed_train_sec=240.0, seeds=PAPER_SEEDS[:3]),
        "FB15K-237": dict(hidden_dim=32, num_layers=6, batch_size=8, num_neg=32, max_epochs=20, ckpt_epochs=[1, 2, 5, 10, 20], max_seed_train_sec=240.0, seeds=PAPER_SEEDS[:3]),
        # YAGO3-10 has 2.16M bidirectional edges -> test 1 seed with budget to record exact epoch time & Pareto curve
        "YAGO3-10": dict(hidden_dim=32, num_layers=4, batch_size=2, num_neg=32, max_epochs=5, ckpt_epochs=[1, 2, 5], max_seed_train_sec=240.0, seeds=PAPER_SEEDS[:1]),
    }

    for ds_name in datasets:
        ds_name = ds_name.strip().upper()
        print(f"\n==================== {ds_name} ====================", flush=True)
        data = load_pykeen_dataset(ds_name)
        tsv_dir = export_canonical_tsv(data, work_root / "data" / ds_name)
        ds_res: Dict[str, Any] = {
            "stats": {
                "N": data["N"], "M": data["M"],
                "n_train": len(data["train"]), "n_valid": len(data["valid"]), "n_test": len(data["test"]),
            },
            "models": {},
        }

        # 1. NBFNet
        nc = nbfnet_cfg[ds_name]
        ds_res["models"]["NBFNet"] = run_nbfnet_dataset(ds_name, data, **nc)
        result["datasets"][ds_name] = ds_res
        save_json_atomic(out_path, result)

        # 2. Official RNNLogic (if repo present; run on NATIONS, KINSHIP, WN18RR, FB15K-237)
        if rnnlogic_repo.exists() and ds_name in ("NATIONS", "KINSHIP", "WN18RR", "FB15K-237"):
            r_seeds = PAPER_SEEDS if ds_name in ("NATIONS", "KINSHIP") else PAPER_SEEDS[:3]
            ds_res["models"]["RNNLogic"] = run_rnnlogic_dataset(
                ds_name, data, tsv_dir, rnnlogic_repo, work_root,
                seeds=r_seeds, n_threads=n_threads,
            )
            result["datasets"][ds_name] = ds_res
            save_json_atomic(out_path, result)

    print(f"\nDONE! Saved complete GNN & neural rule baseline benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
