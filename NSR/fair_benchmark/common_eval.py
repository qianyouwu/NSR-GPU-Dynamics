"""Unified fair benchmark harness for NSR and original-paper baselines.

Guarantees identical hardware telemetry, identical PyKEEN dataset splits,
identical filtered-tail evaluation with paper 5-seed [42..46] Uniform(0, 1e-6)
tie-breaking, CUDA-synchronized wall-clock timings, and Peak RAM/VRAM metrics.
"""

from __future__ import annotations

import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

PAPER_SEEDS: List[int] = [42, 43, 44, 45, 46]
STANDARD_DATASETS: List[str] = ["NATIONS", "KINSHIP", "WN18RR", "FB15K-237", "YAGO3-10"]
Triple = Tuple[int, int, int]


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))


def current_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(int(line.split()[1]) / 1024.0)
    except Exception:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def collect_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        import pykeen
        info["pykeen_version"] = getattr(pykeen, "__version__", "unknown")
    except Exception:
        info["pykeen_version"] = None

    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        info["cpu_model"] = platform.processor()

    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    info["ram_total_gb"] = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
                    break
    except Exception:
        info["ram_total_gb"] = None

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024.0 ** 3), 2)
        info["gpu_cc"] = f"sm_{props.major}{props.minor}"
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).strip()
            info["nvidia_driver"] = out
        except Exception:
            info["nvidia_driver"] = None

    return info


def _mapped_to_list(mapped) -> List[Triple]:
    arr = mapped.detach().cpu().numpy().astype(np.int64)
    return [tuple(map(int, row)) for row in arr.tolist()]


def load_pykeen_dataset(name: str) -> Dict[str, Any]:
    """Load exact same PyKEEN dataset splits used by NSR/NSR_assistant/evaluate.py."""
    from pykeen.datasets import FB15k237, Kinships, Nations, WN18RR, YAGO310

    key = name.upper()
    cls_map = {
        "NATIONS": Nations,
        "KINSHIP": Kinships,
        "WN18RR": WN18RR,
        "FB15K-237": FB15k237,
        "YAGO3-10": YAGO310,
    }
    if key not in cls_map:
        raise ValueError(f"Unsupported dataset: {name}")

    ds = cls_map[key]()
    tr = ds.training
    entities = [""] * len(tr.entity_to_id)
    relations = [""] * len(tr.relation_to_id)
    for label, idx in tr.entity_to_id.items():
        entities[int(idx)] = str(label)
    for label, idx in tr.relation_to_id.items():
        relations[int(idx)] = str(label)

    train = _mapped_to_list(ds.training.mapped_triples)
    valid = _mapped_to_list(ds.validation.mapped_triples)
    test = _mapped_to_list(ds.testing.mapped_triples)

    filter_known: Dict[Tuple[int, int], set] = defaultdict(set)
    for split in (train, valid, test):
        for h, r, t in split:
            filter_known[(h, r)].add(t)

    return {
        "name": key,
        "entities": entities,
        "relations": relations,
        "N": len(entities),
        "M": len(relations),
        "train": train,
        "valid": valid,
        "test": test,
        "filter_known": filter_known,
        "pykeen_dataset": ds,
    }


def export_canonical_tsv(data: Mapping[str, Any], out_dir: Path) -> Path:
    """Export canonical integer-ID TSV files (e{h}\\tr{r}\\te{t}) for external baselines.

    Using e{id}/r{id} tokens guarantees 100% identical train/valid/test triple sets
    and entity/relation IDs across AnyBURL, AMIE3, RNNLogic, NBFNet, PyKEEN, and NSR.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "valid", "test"):
        p = out_dir / f"{split_name}.txt"
        with open(p, "w", encoding="utf-8") as f:
            for h, r, t in data[split_name]:
                f.write(f"e{h}\tr{r}\te{t}\n")
    with open(out_dir / "entities.dict", "w", encoding="utf-8") as f:
        for i in range(data["N"]):
            f.write(f"{i}\te{i}\n")
    with open(out_dir / "relations.dict", "w", encoding="utf-8") as f:
        for i in range(data["M"]):
            f.write(f"{i}\tr{i}\n")
    return out_dir


def _build_mask_pairs(
    chunk: Sequence[Triple],
    filter_known: Mapping[Tuple[int, int], Iterable[int]],
) -> Tuple[List[int], List[int]]:
    rows: List[int] = []
    cols: List[int] = []
    for bi, (h, r, t) in enumerate(chunk):
        for ent in filter_known.get((int(h), int(r)), ()):
            if int(ent) != int(t):
                rows.append(bi)
                cols.append(int(ent))
    return rows, cols


@torch.no_grad()
def evaluate_filtered_tail_from_batch_scorer(
    score_batch_fn: Callable[[List[int], List[int]], torch.Tensor],
    test_triples: Sequence[Triple],
    filter_known: Mapping[Tuple[int, int], Iterable[int]],
    num_entities: int,
    *,
    seed: int,
    batch_size: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, float]:
    """Unified filtered-tail evaluator for dense GPU/CPU batch scorers.

    Uses paper Appendix C.5 Uniform(0, 1e-6) seed-dependent tie-breaking on float64.
    Separately times pure scoring (`score_sec`) and full filtered eval (`eval_total_sec`).
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n_test = len(test_triples)
    if n_test == 0:
        return {"MR": 0.0, "MRR": 0.0, "Hits@1": 0.0, "Hits@3": 0.0, "Hits@10": 0.0, "n_eval": 0}

    if batch_size is None:
        batch_size = max(1, min(256, int((64 * 1024 * 1024) // max(1, num_entities * 8))))

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    ent_ids = torch.arange(num_entities, dtype=torch.long, device=dev)[None, :]

    ranks_all: List[np.ndarray] = []
    score_sec = 0.0
    cuda_sync()
    t_total0 = time.perf_counter()

    for s in range(0, n_test, batch_size):
        chunk = test_triples[s : s + batch_size]
        B = len(chunk)
        hs = [int(x[0]) for x in chunk]
        rs = [int(x[1]) for x in chunk]
        ts = [int(x[2]) for x in chunk]

        cuda_sync()
        ts0 = time.perf_counter()
        raw_scores = score_batch_fn(hs, rs)
        cuda_sync()
        score_sec += time.perf_counter() - ts0

        scores = raw_scores.to(device=dev, dtype=torch.float64, copy=True)

        mask_rows, mask_cols = _build_mask_pairs(chunk, filter_known)
        if mask_rows:
            scores[
                torch.tensor(mask_rows, dtype=torch.long, device=dev),
                torch.tensor(mask_cols, dtype=torch.long, device=dev),
            ] = float("-inf")

        noise = torch.rand((B, num_entities), generator=gen, dtype=torch.float64, device=dev) * 1e-6
        scores.add_(noise)

        t_idx = torch.tensor(ts, dtype=torch.long, device=dev)
        b_idx = torch.arange(B, dtype=torch.long, device=dev)
        target_scores = scores[b_idx, t_idx][:, None]

        higher = (scores > target_scores + 1e-12).sum(dim=1)
        ties_before = (
            (torch.abs(scores - target_scores) <= 1e-12)
            & (ent_ids < t_idx[:, None])
        ).sum(dim=1)
        ranks = (1 + higher + ties_before).cpu().numpy()
        ranks_all.append(ranks)

    cuda_sync()
    eval_total_sec = time.perf_counter() - t_total0
    rank_array = np.concatenate(ranks_all).astype(np.float64)
    return {
        "MR": float(rank_array.mean()),
        "MRR": float((1.0 / rank_array).mean()),
        "Hits@1": float(100.0 * np.mean(rank_array <= 1)),
        "Hits@3": float(100.0 * np.mean(rank_array <= 3)),
        "Hits@10": float(100.0 * np.mean(rank_array <= 10)),
        "n_eval": int(n_test),
        "score_sec": float(score_sec),
        "eval_total_sec": float(eval_total_sec),
    }


@torch.no_grad()
def evaluate_filtered_tail_from_sparse_dicts(
    score_dicts: Sequence[Mapping[int, float]],
    test_triples: Sequence[Triple],
    filter_known: Mapping[Tuple[int, int], Iterable[int]],
    num_entities: int,
    *,
    seed: int,
    batch_size: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, float]:
    """Evaluate sparse Dict[entity_id, score] predictions with exact unified Uniform(0, 1e-6) tie-breaking."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n_test = len(test_triples)
    if batch_size is None:
        batch_size = max(1, min(256, int((64 * 1024 * 1024) // max(1, num_entities * 8))))

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    ent_ids = torch.arange(num_entities, dtype=torch.long, device=dev)[None, :]

    ranks_all: List[np.ndarray] = []
    cov_hits = 0

    for s in range(0, n_test, batch_size):
        chunk = test_triples[s : s + batch_size]
        dicts = score_dicts[s : s + batch_size]
        B = len(chunk)
        scores = torch.zeros((B, num_entities), dtype=torch.float64, device=dev)

        r_idx: List[int] = []
        c_idx: List[int] = []
        v_list: List[float] = []
        for bi, (d, (_, _, t)) in enumerate(zip(dicts, chunk)):
            if int(t) in d and float(d[int(t)]) > 0.0:
                cov_hits += 1
            for ent, val in d.items():
                r_idx.append(bi)
                c_idx.append(int(ent))
                v_list.append(float(val))
        if r_idx:
            scores[
                torch.tensor(r_idx, dtype=torch.long, device=dev),
                torch.tensor(c_idx, dtype=torch.long, device=dev),
            ] = torch.tensor(v_list, dtype=torch.float64, device=dev)

        mask_rows, mask_cols = _build_mask_pairs(chunk, filter_known)
        if mask_rows:
            scores[
                torch.tensor(mask_rows, dtype=torch.long, device=dev),
                torch.tensor(mask_cols, dtype=torch.long, device=dev),
            ] = float("-inf")

        noise = torch.rand((B, num_entities), generator=gen, dtype=torch.float64, device=dev) * 1e-6
        scores.add_(noise)

        ts = [int(x[2]) for x in chunk]
        t_idx = torch.tensor(ts, dtype=torch.long, device=dev)
        b_idx = torch.arange(B, dtype=torch.long, device=dev)
        target_scores = scores[b_idx, t_idx][:, None]

        higher = (scores > target_scores + 1e-12).sum(dim=1)
        ties_before = (
            (torch.abs(scores - target_scores) <= 1e-12)
            & (ent_ids < t_idx[:, None])
        ).sum(dim=1)
        ranks_all.append((1 + higher + ties_before).cpu().numpy())

    rank_array = np.concatenate(ranks_all).astype(np.float64)
    return {
        "MR": float(rank_array.mean()),
        "MRR": float((1.0 / rank_array).mean()),
        "Hits@1": float(100.0 * np.mean(rank_array <= 1)),
        "Hits@3": float(100.0 * np.mean(rank_array <= 3)),
        "Hits@10": float(100.0 * np.mean(rank_array <= 10)),
        "TargetCov": float(100.0 * cov_hits / max(1, n_test)),
        "n_eval": int(n_test),
    }


@torch.no_grad()
def evaluate_filtered_tail_from_gpu_csr(
    query_csr_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    test_triples: Sequence[Triple],
    filter_known: Mapping[Tuple[int, int], Iterable[int]],
    num_entities: int,
    *,
    seed: int,
    batch_size: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, float]:
    """Evaluate NSR_Dynamic_Scalable GPU CSR outputs using exact unified Uniform(0, 1e-6) tie-breaking.

    Measures both pure CSR scoring time (`score_sec`) and total GPU filtered eval time (`eval_total_sec`).
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n_test = len(test_triples)
    if batch_size is None:
        batch_size = max(1, min(256, int((64 * 1024 * 1024) // max(1, num_entities * 8))))

    te = np.asarray(test_triples, dtype=np.int32)
    d_h = torch.from_numpy(np.ascontiguousarray(te[:, 0])).to(dev)
    d_r = torch.from_numpy(np.ascontiguousarray(te[:, 1])).to(dev)
    d_t = torch.from_numpy(np.ascontiguousarray(te[:, 2])).to(dev, dtype=torch.long)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    ent_ids = torch.arange(num_entities, dtype=torch.long, device=dev)[None, :]

    ranks_all: List[np.ndarray] = []
    cov_hits = 0
    score_sec = 0.0

    cuda_sync()
    t_total0 = time.perf_counter()
    for s in range(0, n_test, batch_size):
        e = min(n_test, s + batch_size)
        B = e - s
        chunk = test_triples[s:e]

        cuda_sync()
        ts0 = time.perf_counter()
        indptr, ents, vals = query_csr_fn(d_h[s:e], d_r[s:e])
        cuda_sync()
        score_sec += time.perf_counter() - ts0

        scores = torch.zeros((B, num_entities), dtype=torch.float64, device=dev)
        if ents.numel() > 0:
            lengths = (indptr[1:] - indptr[:-1]).to(torch.long)
            row_ids = torch.repeat_interleave(torch.arange(B, dtype=torch.long, device=dev), lengths)
            scores[row_ids, ents.to(torch.long)] = vals.to(torch.float64)

        b_idx = torch.arange(B, dtype=torch.long, device=dev)
        t_idx = d_t[s:e]
        cov_hits += int((scores[b_idx, t_idx] > 0.0).sum().item())

        mask_rows, mask_cols = _build_mask_pairs(chunk, filter_known)
        if mask_rows:
            scores[
                torch.tensor(mask_rows, dtype=torch.long, device=dev),
                torch.tensor(mask_cols, dtype=torch.long, device=dev),
            ] = float("-inf")

        noise = torch.rand((B, num_entities), generator=gen, dtype=torch.float64, device=dev) * 1e-6
        scores.add_(noise)

        target_scores = scores[b_idx, t_idx][:, None]
        higher = (scores > target_scores + 1e-12).sum(dim=1)
        ties_before = (
            (torch.abs(scores - target_scores) <= 1e-12)
            & (ent_ids < t_idx[:, None])
        ).sum(dim=1)
        ranks_all.append((1 + higher + ties_before).cpu().numpy())

    cuda_sync()
    eval_total_sec = time.perf_counter() - t_total0
    rank_array = np.concatenate(ranks_all).astype(np.float64)
    return {
        "MR": float(rank_array.mean()),
        "MRR": float((1.0 / rank_array).mean()),
        "Hits@1": float(100.0 * np.mean(rank_array <= 1)),
        "Hits@3": float(100.0 * np.mean(rank_array <= 3)),
        "Hits@10": float(100.0 * np.mean(rank_array <= 10)),
        "TargetCov": float(100.0 * cov_hits / max(1, n_test)),
        "n_eval": int(n_test),
        "score_sec": float(score_sec),
        "eval_total_sec": float(eval_total_sec),
    }


def measure_single_query_latency(
    single_query_fn: Callable[[int, int], Any],
    test_triples: Sequence[Triple],
    *,
    n_warmup: int = 10,
    n_samples: int = 100,
) -> Dict[str, float]:
    """Measure batch=1 online query latency (ms) after warm-up."""
    sample = list(test_triples[: max(1, min(len(test_triples), n_samples))])
    for h, r, _ in sample[: min(len(sample), n_warmup)]:
        single_query_fn(int(h), int(r))
    cuda_sync()

    times_ms: List[float] = []
    for h, r, _ in sample:
        cuda_sync()
        t0 = time.perf_counter()
        single_query_fn(int(h), int(r))
        cuda_sync()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n_queries": int(len(arr)),
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def aggregate_metrics(records: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Compute mean and population std (ddof=0, matching paper Appendix C.5) over seeds."""
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in records if k in r and r[k] is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=0)),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "n": int(len(vals)),
            }
    return out


def save_json_atomic(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp.replace(path)
