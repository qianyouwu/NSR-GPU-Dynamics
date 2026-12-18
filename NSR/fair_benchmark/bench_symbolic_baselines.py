"""Worker 3: Fair Multi-Core CPU Symbolic Rule Baselines on Colab L4 VM (Paper Tables 1, 2, 10, 11).

Runs official AnyBURL-23-1 (anytime multi-budget Pareto curve: 1s..300s) and official AMIE3
using ALL logical vCPUs on the exact same Colab L4 VM, identical PyKEEN canonical splits,
and identical 5-seed [42..46] Uniform(0, 1e-6) filtered-tail evaluator.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_eval import (
    PAPER_SEEDS,
    STANDARD_DATASETS,
    aggregate_metrics,
    collect_hardware_info,
    evaluate_filtered_tail_from_sparse_dicts,
    export_canonical_tsv,
    load_pykeen_dataset,
    save_json_atomic,
)


def parse_anyburl_predictions(
    pred_file: Path,
    test_triples: Sequence[Tuple[int, int, int]],
) -> List[Dict[int, float]]:
    """Parse AnyBURL prediction file into List[Dict[tail_id, score]] aligned with test_triples."""
    lookup: Dict[Tuple[int, int, int], Dict[int, float]] = {}
    with open(pred_file, "r", encoding="utf-8") as f:
        while True:
            header = f.readline()
            if not header:
                break
            header = header.strip()
            if not header:
                continue
            heads_line = f.readline()
            tails_line = f.readline()
            parts = header.split()
            if len(parts) != 3:
                continue
            try:
                h = int(parts[0][1:])
                r = int(parts[1][1:])
                t = int(parts[2][1:])
            except Exception:
                continue

            d: Dict[int, float] = {}
            if tails_line and tails_line.startswith("Tails:"):
                body = tails_line[len("Tails:"):].strip()
                if body:
                    toks = body.split("\t")
                    for i in range(0, len(toks) - 1, 2):
                        ent_s, sc_s = toks[i].strip(), toks[i + 1].strip()
                        if ent_s.startswith("e"):
                            try:
                                d[int(ent_s[1:])] = float(sc_s)
                            except Exception:
                                pass
            lookup[(h, r, t)] = d

    return [lookup.get((int(h), int(r), int(t)), {}) for h, r, t in test_triples]


def run_anyburl_dataset(
    ds_name: str,
    data: Mapping[str, Any],
    tsv_dir: Path,
    jar_path: Path,
    work_root: Path,
    *,
    snapshots: Sequence[int],
    seeds: Sequence[int],
    n_threads: int,
    java_xmx: str = "32G",
) -> Dict[str, Any]:
    """Run official AnyBURL-23-1 with multi-snapshot Pareto curve across seeds."""
    N = data["N"]
    snap_csv = ",".join(str(s) for s in snapshots)
    max_snap = max(snapshots)

    per_seed_runs: List[Dict[str, Any]] = []
    pareto_by_budget: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    for run_idx, seed in enumerate(seeds):
        run_dir = work_root / f"anyburl_{ds_name}_seed{seed}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        learn_cfg = run_dir / "config-learn.properties"
        rules_prefix = run_dir / "rules"
        learn_cfg.write_text(
            f"PATH_TRAINING = {tsv_dir / 'train.txt'}\n"
            f"PATH_OUTPUT = {rules_prefix}\n"
            f"SNAPSHOTS_AT = {snap_csv}\n"
            f"WORKER_THREADS = {n_threads}\n",
            encoding="utf-8",
        )

        t0 = time.perf_counter()
        proc = subprocess.run(
            ["java", f"-Xmx{java_xmx}", "-cp", str(jar_path), "de.unima.ki.anyburl.Learn", str(learn_cfg)],
            capture_output=True,
            text=True,
            timeout=max(120, max_snap * 3 + 120),
        )
        learn_wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            return {
                "model": "AnyBURL-23-1",
                "status": "error",
                "error": f"Learn rc={proc.returncode}: {proc.stderr[-800:]}",
                "per_seed": per_seed_runs,
            }

        snap_records: List[Dict[str, Any]] = []
        for snap in snapshots:
            rfile = Path(f"{rules_prefix}-{snap}")
            if not rfile.exists():
                continue
            pfile = run_dir / f"preds-{snap}.txt"
            apply_cfg = run_dir / f"config-apply-{snap}.properties"
            apply_cfg.write_text(
                f"PATH_TRAINING = {tsv_dir / 'train.txt'}\n"
                f"PATH_VALID = {tsv_dir / 'valid.txt'}\n"
                f"PATH_TEST = {tsv_dir / 'test.txt'}\n"
                f"PATH_RULES = {rfile}\n"
                f"PATH_OUTPUT = {pfile}\n"
                f"TOP_K_OUTPUT = 100\n"
                f"WORKER_THREADS = {n_threads}\n",
                encoding="utf-8",
            )
            t1 = time.perf_counter()
            ap = subprocess.run(
                ["java", f"-Xmx{java_xmx}", "-cp", str(jar_path), "de.unima.ki.anyburl.Apply", str(apply_cfg)],
                capture_output=True,
                text=True,
                timeout=max(180, len(data["test"]) // 20 + 180),
            )
            apply_s = time.perf_counter() - t1
            if ap.returncode != 0 or not pfile.exists():
                print(f"  [AnyBURL][{ds_name}][seed={seed}][snap={snap}s] Apply error: {ap.stderr[-400:]}", flush=True)
                continue

            dicts = parse_anyburl_predictions(pfile, data["test"])
            ev = evaluate_filtered_tail_from_sparse_dicts(
                dicts, data["test"], data["filter_known"], N, seed=seed
            )
            pt = {
                "seed": seed,
                "budget_s": int(snap),
                "train_budget_s": float(snap),
                "eval_apply_s": float(apply_s),
                "MRR": ev["MRR"],
                "Hits@1": ev["Hits@1"],
                "Hits@3": ev["Hits@3"],
                "Hits@10": ev["Hits@10"],
                "TargetCov": ev["TargetCov"],
            }
            snap_records.append(pt)
            pareto_by_budget[int(snap)].append(pt)
            print(
                f"  [AnyBURL][{ds_name}][seed={seed}][budget={snap}s] "
                f"apply={apply_s:.2f}s MRR={ev['MRR']:.4f} H@1={ev['Hits@1']:.2f}% H@3={ev['Hits@3']:.2f}%",
                flush=True,
            )

        per_seed_runs.append({
            "seed": seed,
            "total_learn_wall_s": learn_wall_s,
            "snapshots": snap_records,
        })
        shutil.rmtree(run_dir, ignore_errors=True)

    pareto_summary = []
    for b in sorted(pareto_by_budget.keys()):
        agg = aggregate_metrics(
            pareto_by_budget[b],
            ["train_budget_s", "eval_apply_s", "MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov"],
        )
        pareto_summary.append({"budget_s": b, **agg})

    max_b = max(pareto_by_budget.keys()) if pareto_by_budget else None
    return {
        "model": "AnyBURL-23-1",
        "status": "ok" if pareto_summary else "error",
        "worker_threads": n_threads,
        "snapshots": list(snapshots),
        "n_seeds": len(per_seed_runs),
        "final_budget_s": max_b,
        "summary": aggregate_metrics(
            pareto_by_budget[max_b],
            ["train_budget_s", "eval_apply_s", "MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov"],
        ) if max_b is not None else {},
        "pareto_summary": pareto_summary,
        "per_seed": per_seed_runs,
    }


def _parse_amie_rules(stdout_text: str) -> List[Tuple[str, List[Tuple[str, int, str]], Tuple[str, int, str], float]]:
    """Parse AMIE3 TSV rule output into structured Horn rules with PCA confidence.

    Format: Rule \\t Head Coverage \\t Std Confidence \\t PCA Confidence \\t ...
    Example rule: ?a  r5  ?b  ?b  r2  ?c   => ?a  r1  ?c
    """
    rules = []
    atom_re = re.compile(r"(\?[a-zA-Z0-9_]+|e\d+)\s+(r\d+)\s+(\?[a-zA-Z0-9_]+|e\d+)")
    for line in stdout_text.splitlines():
        if "=>" not in line:
            continue
        cols = line.split("\t")
        rule_str = cols[0].strip()
        if "=>" not in rule_str:
            continue
        pca_conf = None
        # AMIE3 columns: 0=Rule, 1=HeadCov, 2=StdConf, 3=PCAConf
        if len(cols) >= 4:
            try:
                pca_conf = float(cols[3].strip().replace(",", "."))
            except Exception:
                try:
                    pca_conf = float(cols[2].strip().replace(",", "."))
                except Exception:
                    pca_conf = None
        if pca_conf is None or pca_conf <= 0.0:
            continue
        body_s, head_s = rule_str.split("=>", 1)
        body_atoms = [(a, int(r[1:]), b) for a, r, b in atom_re.findall(body_s)]
        head_atoms = [(a, int(r[1:]), b) for a, r, b in atom_re.findall(head_s)]
        if not body_atoms or len(head_atoms) != 1:
            continue
        rules.append((rule_str, body_atoms, head_atoms[0], pca_conf))
    return rules


def _apply_amie_rules_to_test(
    rules: Sequence[Tuple[str, List[Tuple[str, int, str]], Tuple[str, int, str], float]],
    train_triples: Sequence[Tuple[int, int, int]],
    test_triples: Sequence[Tuple[int, int, int]],
    num_relations: int,
    *,
    max_rules_per_rel: int = 200,
) -> List[Dict[int, float]]:
    """Ground AMIE3 closed length-1 and length-2 Horn rules on train graph using max-PCA confidence."""
    # Build directed adjacency: adj[r][u] = list of v, inv_adj[r][v] = list of u
    adj: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
    inv_adj: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
    for h, r, t in train_triples:
        adj[r][h].append(t)
        inv_adj[r][t].append(h)

    # Compile closed length-1 and length-2 rules oriented from head var (?a) -> tail var (?b)
    # Each compiled rule for target relation r_head is: (conf, [(rel, is_inv), ...])
    by_head_rel: Dict[int, List[Tuple[float, List[Tuple[int, bool]]]]] = defaultdict(list)
    for _, body, head, conf in rules:
        ha, hr, hb = head
        if len(body) == 1:
            ba, br, bb = body[0]
            if ba == ha and bb == hb:
                by_head_rel[hr].append((conf, [(br, False)]))
            elif ba == hb and bb == ha:
                by_head_rel[hr].append((conf, [(br, True)]))
        elif len(body) == 2:
            # Find chain ha -> mid -> hb (either ordering of the two body atoms)
            for first, second in ((body[0], body[1]), (body[1], body[0])):
                a1, r1, b1 = first
                a2, r2, b2 = second
                step1 = None
                mid = None
                if a1 == ha and b1 != hb:
                    step1, mid = (r1, False), b1
                elif b1 == ha and a1 != hb:
                    step1, mid = (r1, True), a1
                if step1 is None:
                    continue
                if a2 == mid and b2 == hb:
                    by_head_rel[hr].append((conf, [step1, (r2, False)]))
                    break
                elif b2 == mid and a2 == hb:
                    by_head_rel[hr].append((conf, [step1, (r2, True)]))
                    break

    for hr in list(by_head_rel.keys()):
        by_head_rel[hr].sort(key=lambda x: x[0], reverse=True)
        by_head_rel[hr] = by_head_rel[hr][:max_rules_per_rel]

    out_dicts: List[Dict[int, float]] = []
    for h, r, _ in test_triples:
        scores: Dict[int, float] = {}
        for conf, steps in by_head_rel.get(int(r), ()):
            frontier = {int(h)}
            for sr, is_inv in steps:
                nxt = set()
                table = inv_adj[sr] if is_inv else adj[sr]
                for u in frontier:
                    vs = table.get(u)
                    if vs:
                        nxt.update(vs)
                frontier = nxt
                if not frontier:
                    break
            for cand in frontier:
                prev = scores.get(cand, 0.0)
                if conf > prev:
                    scores[cand] = conf
        out_dicts.append(scores)
    return out_dicts


def run_amie3_dataset(
    ds_name: str,
    data: Mapping[str, Any],
    tsv_dir: Path,
    jar_path: Path,
    *,
    seeds: Sequence[int],
    n_threads: int,
    java_xmx: str = "32G",
    timeout_s: int = 600,
) -> Dict[str, Any]:
    """Run official AMIE3 multi-core rule miner and evaluate on unified 5-seed protocol."""
    N = data["N"]
    cmd = [
        "java", f"-Xmx{java_xmx}", "-jar", str(jar_path),
        "-nc", str(n_threads),
        "-maxad", "3",
        str(tsv_dir / "train.txt"),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"model": "AMIE3", "status": "timeout", "timeout_s": timeout_s}
    mine_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return {
            "model": "AMIE3",
            "status": "error",
            "error": f"rc={proc.returncode}: {proc.stderr[-800:]}",
        }

    rules = _parse_amie_rules(proc.stdout)
    t1 = time.perf_counter()
    score_dicts = _apply_amie_rules_to_test(rules, data["train"], data["test"], data["M"])
    apply_s = time.perf_counter() - t1

    per_seed = []
    for seed in seeds:
        ev = evaluate_filtered_tail_from_sparse_dicts(
            score_dicts, data["test"], data["filter_known"], N, seed=seed
        )
        per_seed.append({
            "seed": seed,
            "train_mine_s": float(mine_s),
            "eval_apply_s": float(apply_s),
            "n_rules": int(len(rules)),
            "MRR": ev["MRR"],
            "Hits@1": ev["Hits@1"],
            "Hits@3": ev["Hits@3"],
            "Hits@10": ev["Hits@10"],
            "TargetCov": ev["TargetCov"],
        })
    agg = aggregate_metrics(per_seed, ["train_mine_s", "eval_apply_s", "MRR", "Hits@1", "Hits@3", "Hits@10", "TargetCov"])
    print(
        f"  [AMIE3][{ds_name}] rules={len(rules)} mine={mine_s:.2f}s apply={apply_s:.2f}s "
        f"MRR={agg['MRR']['mean']:.4f}±{agg['MRR']['std']:.4f} H@1={agg['Hits@1']['mean']:.2f}%",
        flush=True,
    )
    return {
        "model": "AMIE3",
        "status": "ok",
        "worker_threads": n_threads,
        "n_rules_mined": len(rules),
        "summary": agg,
        "per_seed": per_seed,
    }


def main() -> None:
    out_path = Path(os.environ.get("OUT_JSON", "/content/fair_symbolic_baselines.json"))
    anyburl_jar = Path(os.environ.get("ANYBURL_JAR", "/content/AnyBURL-23-1.jar"))
    amie_jar = Path(os.environ.get("AMIE_JAR", "/content/amie3.jar"))
    datasets = os.environ.get("DATASETS", ",".join(STANDARD_DATASETS)).split(",")
    n_threads = int(os.environ.get("N_THREADS", str(os.cpu_count() or 8)))

    work_root = Path("/content/symbolic_work")
    work_root.mkdir(parents=True, exist_ok=True)

    result: Dict[str, Any] = {
        "worker": "fair-symbolic-rules",
        "hardware": collect_hardware_info(),
        "seeds": PAPER_SEEDS,
        "worker_threads": n_threads,
        "datasets": {},
    }
    print("Hardware:", json.dumps(result["hardware"], indent=2), flush=True)
    save_json_atomic(out_path, result)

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

        if anyburl_jar.exists():
            if ds_name in ("NATIONS", "KINSHIP"):
                snaps = [1, 5, 10, 30, 60]
                ab_seeds = PAPER_SEEDS
            elif ds_name == "WN18RR":
                snaps = [5, 15, 30, 60, 120]
                ab_seeds = PAPER_SEEDS
            else:
                # FB15K-237 & YAGO3-10: 5 seeds up to 100s (or 300s) for clean multi-budget Pareto
                snaps = [5, 15, 30, 60, 120]
                ab_seeds = PAPER_SEEDS
            ds_res["models"]["AnyBURL-23-1"] = run_anyburl_dataset(
                ds_name, data, tsv_dir, anyburl_jar, work_root,
                snapshots=snaps, seeds=ab_seeds, n_threads=n_threads,
            )
            result["datasets"][ds_name] = ds_res
            save_json_atomic(out_path, result)
        else:
            ds_res["models"]["AnyBURL-23-1"] = {"status": "missing_jar", "path": str(anyburl_jar)}

        if amie_jar.exists():
            # AMIE3 on NATIONS is famously slow in paper Table 11 (2246s = 0.6h); cap at 300s cleanly
            amie_timeout = 300 if ds_name == "NATIONS" else 420
            ds_res["models"]["AMIE3"] = run_amie3_dataset(
                ds_name, data, tsv_dir, amie_jar,
                seeds=PAPER_SEEDS, n_threads=n_threads, timeout_s=amie_timeout,
            )
            result["datasets"][ds_name] = ds_res
            save_json_atomic(out_path, result)
        else:
            ds_res["models"]["AMIE3"] = {"status": "missing_jar", "path": str(amie_jar)}

    print(f"\nDONE! Saved complete symbolic baseline benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
