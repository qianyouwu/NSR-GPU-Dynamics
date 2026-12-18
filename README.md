<div align="center">

<img src="docs/assets/nsr-logo.png" width="120" alt="NSR logo">

# NSR-GPU-Dynamics

### Faithful GPU Neural Dynamics, True Base+Delta Streaming, Eq. (8) Aggregation Fix & Bio-Inspired Successors for Neural Structural Reasoner

**Extended Research & Systems Fork by [Qianyou Wu (巫谦佑)](https://github.com/qianyouwu)**  
Built upon the NeurIPS 2026 paper **Neural Structural Reasoner** ([`navbrainlab/Neural-Structural-Reasoner-NSR`](https://github.com/navbrainlab/Neural-Structural-Reasoner-NSR) by Zixing Jia, Yuhang Pan, and Ni Ji)

[![Original Paper](https://img.shields.io/badge/Original_Paper-arXiv:2609.36620-b31b1b.svg)](https://arxiv.org/abs/2609.36620)
[![Upstream Snapshot](https://img.shields.io/badge/Upstream_Baseline-branch:upstream--nsr-2ea44f.svg)](../../tree/upstream-nsr)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

> [!NOTE]
> **Upstream Attribution & Integrity Guarantee**  
> This repository is an independent research and GPU systems extension built on top of the official NeurIPS 2026 release of **Neural Structural Reasoner (NSR)** by Zixing Jia, Yuhang Pan, and Ni Ji ([`navbrainlab/Neural-Structural-Reasoner-NSR`](https://github.com/navbrainlab/Neural-Structural-Reasoner-NSR)).
> - The **100% untouched original upstream repository** is permanently preserved on branch [`upstream-nsr`](../../tree/upstream-nsr) and tag `upstream/nsr-neurips2026` (`git diff upstream-nsr..main` shows every change).
> - All original reference implementations (`NSR/NSR_Dynamic.py`, `NSR/NSR_Simplified.py`, `NSR/NSR_assistant/evaluate.py`) remain **completely unmodified** on `main` as bit-exact verification oracles.

---

## Repository Branch Guide

To keep engineering acceleration cleanly separated from distinct next-generation neuro-symbolic architectures, active work is organized into **5 clean branches** (with retired exploratory prototypes preserved losslessly via `archive/*` Git tags):

| Branch | Role | Description |
| :--- | :--- | :--- |
| **`main`** *(default)* | **Faithful NSR GPU + Streaming** | Zero-loss CUDA faithful ERZ/WTA engine (`NSR_Dynamic_Scalable.py`), Paper Eq. (8) full-path `sum` fix & 3–8 hop dynamics, GPU-resident `Base+Delta` streaming engine (`NSR_Dynamic_Streaming.py`), and same-machine Colab L4 5-seed fair benchmarks. |
| [`upstream-nsr`](../../tree/upstream-nsr) | **Original Paper Baseline** | Read-only snapshot of upstream `navbrainlab/Neural-Structural-Reasoner-NSR` (NeurIPS 2026 camera-ready). |
| [`feat/hpr-predictive-map`](../../tree/feat/hpr-predictive-map) | **Next-Gen Architecture (HPR)** | *Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner*: dual-stream zero-backprop architecture (CA3–PFC recursive $O(K^2)$ SWR + CA1–EC multi-scale SR/grid/role cognitive map) targeting arbitrary-depth $L=2\dots 10$ chaining, zero-retraining inductive generalization, dynamic Tolman detours, and LOO contradiction auditing. |
| [`feat/episodic-time-cells`](../../tree/feat/episodic-time-cells) | **Temporal & CLS Replay** | Extends 4-layer `E–R–Z–C` to 6-layer `E–R–Z–B–T–C` with Hippocampal Time Cells (`T`), Episodic Binding (`B`), and Complementary Learning Systems (CLS) sleep replay consolidation. |
| [`feat/spiking-episodic-nsr`](../../tree/feat/spiking-episodic-nsr) | **Biophysical SNN** | Converts the 6-layer episodic circuit into binary-spike LIF neurons (50 Hz gamma windows), two-compartment NMDA plateau gating, Bi & Poo asymmetric STDP, biological refractory echo cancellation, and TTFS spiking WTA. |

<details>
<summary>Archived exploratory tags (preserved losslessly without cluttering active branches)</summary>

- `upstream/nsr-neurips2026` — exact original camera-ready snapshot (`e640271`)
- `archive/gpu-iteration-baseline` — pre-streaming GPU faithful-dynamics milestone (`3ae855f`, merged into `main`)
- `archive/true-gpu-incremental-streaming` — GPU Base+Delta streaming milestone (`c09d9a2`, merged into `main`)
- `archive/tem-latent-nsr` — Tolman–Eichenbaum shared structural latent basis prototype (evolved into HPR's CA1–EC stream)
- `archive/ei-fol-nsr` — Excitatory-Inhibitory dendritic shunting, BetaE FOL engine, and E/I contradiction audit (core E/I mechanisms absorbed into HPR)
- `archive/backup-dec12-wip` — Dec 12 multi-arch fatbin snapshot

</details>

---

## Headline Contributions on `main`

All accelerations on `main` preserve **100% faithful neural dynamics** (`W_ZZ` / `W_ZR` / `W_EZ` synapses, 5-step synchronous ERZ evolution, inverse-relation `Z→Z` return hop, and WTA competition) with **zero static adjacency shortcuts** and **bit-exact numerical equivalence** against `NSR/NSR_Dynamic.py`.

### 1. Zero-Loss GPU Acceleration & Complexity Reduction (`NSR_Dynamic_Scalable.py` + `nsr_dynamic_scalable.cu`)
- **Compacted Z-Subspace** $O(N\cdot K) \to O(|T|)$ (unencoded Z cells provably stay identically `0` under $\eta_Z \ge 1.0$, zero generalization loss).
- **Implicit $O(K^4)/O(K^3)$ C-Layer Operators**: eliminates the `403.8 GB` dense `W_comp_comp_fix = np.eye(K²)` allocation on FB15K-237 with zero-VRAM implicit operators + adaptive sparse CSR rules.
- **3-Step Decoupled C-Layer Learning & Nsight-Guided 3-Tier CUDA Kernels**: tiny 1-thread/query (`tiny_thread`), shared-memory sub-block (`small_batch`), block-cooperative global arena + exact dense fallback (`sparse_batch`), edge-parallel return hop (`26×` kernel speedup, occupancy `11.8% → 89.3%`), dead-final-step elimination, and pure-GPU CSR Top-K / filtered evaluation.

| Scale / Dataset | Stage | Original CPU `NSR_Dynamic` | GPU `NSR_Dynamic_Scalable` | Speedup | Exactness |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **KINSHIP** | C-layer / 1,074q eval | `146.30 s` / `17.85 s` | **`0.013 s`** / **`0.011 s`** | **11,254× / 1,623×** | `ΔMRR = 0.0000` |
| **FB15K-237** | C-layer / 20,438q eval | OOM (`403.8 GB`) | **`0.026 s`** / **`0.185 s`** | — | Verified |
| **YAGO3-10** | C-layer / 4,982q eval | OOM | **`0.044 s`** / **`0.046 s`** | — | Verified |
| **20M Edges (2M Entities)** | C-layer / 500q eval | OOM | **`0.318 s`** (`4.12 GB`) / **`2.84 ms`** | — | Hits@1 `98.2%` |

*(RTX 3060 Laptop 6 GB, 5 paper seeds `[42–46]`; see [docs/dynamic-nsr-progress-report.md](docs/dynamic-nsr-progress-report.md) and [docs/ncu_profiles/ncu_summary.csv](docs/ncu_profiles/ncu_summary.csv).)*

### 2. Paper Eq. (8) Full-Path `sum` Aggregation Fix & $L=3\dots 8$ Multi-Hop Dynamics
- Located a structural mismatch in the public release (`NSR_Dynamic.py` L321/620/1058, `NSR_Simplified.py` L1499): `agg_mode="add"` hard-coded `max` inside both 1-hop and 2-hop channels, causing it to degenerate to `max` on leak-free **FB15K-237** (`no-C MRR ≈ 0.0001`).
- Implementing full-path `agg_mode="sum"` and extending faithful dynamics to $L=3\dots 8$ hops (3-hop MITM + return-guided closed walks + $(L+1)$-step GPU WTA):
  - Reproduces Appendix C.5 Kinship `(person80, term16, ?)`: target `person25` jumps from `0.6406` (losing to `0.6625`) to **`32.91 >> 1.55`**.
  - Boosts **pure neural-dynamics FB15K-237 MRR (zero fallbacks)** from **`0.2257` → `0.2716` (2-hop `sum`) → `0.3020` (default 3-hop) → `0.3423` (relaxed 3-hop)**, surpassing the public static simplified version with dual fallbacks (`0.2636`).
- Diagnosed the WN18RR / YAGO3-10 gap vs. paper Table 2 as physical 1–3 hop coverage ceilings (`40.7%` / `60.9%`), the 3-step WTA intrinsic activation floor ($c > 0.0334$), and the absence of non-dynamical `tail_fallback` / `Concepts_Fallback` priors. See [docs/aggregation-mismatch-report.md](docs/aggregation-mismatch-report.md).

### 3. True GPU-Resident Base+Delta Incremental Streaming (`NSR_Dynamic_Streaming.py` + `nsr_streaming_kernels.cu`)
- Replaces full-graph CSR re-sorting, full-graph return hops, and single-threaded Python triangle loops with **~3,310 lines of dedicated CUDA**: GPU `Base CSR + Delta Overlay` (`O(log d)` tombstone/delta edit), provable **2-cell ERZ locality**, local inverse-R return hop, 3-stage telescoping GPU triangle intersection into lock-free sparse hash tables, and zero-rebuild live queries.
- **Bit-exact (`max|diff| = 0.0e+00`)** against from-scratch retraining in `running_mean` mode across WN18RR, FB15K-237, CoDEx-L, Hetionet (1.8M edges), and 20M-edge graphs:

| Dataset / Scale | Old Prototype Init / Update | **New GPU Streaming Init / p50 Update** | Speedup vs. Full GPU Retrain | Peak VRAM |
| :--- | :--- | :--- | ---: | ---: |
| **FB15K-237** (272K edges) | `159 s` / `453 ms` | **`0.21 s`** / **`6.58 ms`** | **14.9×** (`23.3×` w/ `W_RR`) | `0.50 GB` |
| **CoDEx-L** (551K edges) | `253 s` / `1,197 ms` | **`0.21 s`** / **`6.62 ms`** | **19.8×** (`37.6×` w/ `W_RR`) | `0.43 GB` |
| **Hetionet** (1.80M edges) | `> 20 min` timeout | **`0.65 s`** / **`6.73 ms`** | **45.3×** (`116.9×` w/ `W_RR`) | `1.04 GB` |
| **20M Edges** (+10K Hub) | infeasible | **`3.98 s`** / **`1.79 ms`** (`3.54 ms` Hub) | **1,915×** | `5.32 GB` |

*(Colab Tesla T4 `sm_75`; full scale / hub-degree / batch-size crossover analysis in [docs/streaming-gpu-incremental-report.md](docs/streaming-gpu-incremental-report.md).)*

### 4. Same-Machine Fair Colab L4 5-Seed Benchmark (`NSR/fair_benchmark/`)
- Apples-to-apples 5-seed benchmark on a single NVIDIA L4 (`22 GiB`) + 12-vCPU Xeon node comparing the full NSR family (original CPU, OpenMP CPU, Simplified GPU, Faithful Dynamic GPU) against GPU-accelerated PyKEEN embeddings (`ConvE` accelerated 33×–45×, `RotatE`, `DistMult`, `ComplEx`), 12-thread symbolic miners (`AnyBURL-23-1x`, `AMIE3`), and GNN/neural-rule baselines (`NBFNet-PyG` fused RSPMM, `RNNLogic`). See [docs/fair-colab-l4-benchmark-report.md](docs/fair-colab-l4-benchmark-report.md).

---

## Quick Start

### 1. Build CUDA Kernels (for GPU engines on your local/Colab GPU arch)
```bash
python NSR/build_cuda.py
```

### 2. Run Faithful GPU Dynamics (`NSR_Dynamic_Scalable.py`)
```python
from NSR.NSR_Dynamic_Scalable import NSRConfig, NSRDynamicERZC

triples = [(0, 0, 1), (1, 1, 2)]  # (Paris, capital_of, France), (France, located_in, Europe)
model = NSRDynamicERZC(num_entities=3, num_relations=2, cfg=NSRConfig())
model.encode_triples(triples)
model.learn_WRR_hebbian()
model.learn_C_layer()
scores = model.query(0, 0, use_C_layer=True, agg_mode="sum")
```

### 3. Run True GPU Streaming Engine (`NSR_Dynamic_Streaming.py`)
```python
from NSR.NSR_Dynamic_Scalable import NSRConfig
from NSR.NSR_Dynamic_Streaming import NSRDynamicStreaming

stream = NSRDynamicStreaming(num_entities=3, num_relations=2, cfg=NSRConfig(C_hebbian_mode="running_mean"), triples=[(0, 0, 1)])
stream.insert_fact(1, 1, 2)
scores = stream.query(0, 0)
```

### 4. Verification & Regression Suites
```bash
python NSR/verify_erz_kernels_exact.py
python NSR/verify_dynamic_scalable.py
python NSR/verify_dynamic_streaming.py --with-fb15k237
python NSR/verify_dynamic_multihop.py
```

*(For the original CPU-only reference usage, see `NSR/NSR_Dynamic.py`, `NSR/NSR_Simplified.py`, [NSR/Introduction.md](NSR/Introduction.md), or the untouched [`upstream-nsr`](../../tree/upstream-nsr) branch.)*

---

## Technical Reports & Artifacts (`docs/`)

| Document | Topic |
| :--- | :--- |
| [docs/dynamic-nsr-progress-report.md](docs/dynamic-nsr-progress-report.md) · [PDF](docs/巫谦佑_NSR神经动力学GPU加速与实验分析报告.pdf) | Concise overview of faithful GPU acceleration, Eq. (8) fix, 3-hop dynamics, and 5-seed benchmarks |
| [docs/streaming-gpu-incremental-report.md](docs/streaming-gpu-incremental-report.md) | True GPU-resident `Base+Delta` streaming engine, 2-cell ERZ locality, and crossover analysis up to 20M edges |
| [docs/aggregation-mismatch-report.md](docs/aggregation-mismatch-report.md) | Detailed audit of public `agg_mode="add"` vs. Paper Eq. (8) full-path `sum` aggregation |
| [docs/fair-colab-l4-benchmark-report.md](docs/fair-colab-l4-benchmark-report.md) | Same-machine Colab L4 5-seed fair comparison against PyKEEN, AnyBURL, AMIE3, NBFNet, and RNNLogic |
| [docs/gpu-iteration-report.md](docs/gpu-iteration-report.md) | Initial GPU iteration log (Task Packages 1–4, gated multi-channel ablations, 15M/20M stress tests) |
| [docs/ncu_profiles/ncu_summary.csv](docs/ncu_profiles/ncu_summary.csv) | Nsight Compute (`ncu`) hardware kernel telemetry (`v0_baseline` vs. `ckpt06_optimized`) |

---

## Citation

If you use the original **Neural Structural Reasoner** model or paper, please cite the original authors:

```bibtex
@misc{jia2026neuralstructuralreasoner,
  title={Neural Structural Reasoner: A Brain-inspired Architecture for Reasoning over Structured Knowledge},
  author={Zixing Jia and Yuhang Pan and Ni Ji},
  year={2026},
  eprint={2609.36620},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2609.36620}
}
```

## License

This repository inherits the [MIT License](LICENSE) of the upstream NSR codebase.
