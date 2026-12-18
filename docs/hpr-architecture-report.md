# HPR: Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner

> **Branch**: `feat/hpr-predictive-map` (pre-audit v1 snapshot preserved at tag `archive/hpr-v1-1d1fc24`)  
> **Codebase**: [`NSR/hpr/`](../NSR/hpr/) (100% pure PyTorch GPU + NumPy, zero arch-locked `.so` binaries, **zero backpropagation**)  
> **Verified Hardware**: Google Colab **NVIDIA L4** (`24 GB VRAM`, commit `c4fc379` — Closed-Loop Map-Guided SWR, Strict OOF & CLS-PC, 5-Split Inductive CI, Official `AnyBURL-23-1x`, GPU-Incremental 7-KG Streaming, 6/6 Invariants) & **Tesla T4** (`15 GB VRAM`, commit `557c6dd` — Permuted Long-Horizon $D_6$/Kinship, Exact-Base-Rate Audit, `HPRFaithfulDynamics`)  
> **Verified JSON Artifacts**: [`NSR/Results/hpr_*.json`](../NSR/Results/)  
> **Interactive Coupled-Dynamics Diagram**: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)

---

## 1. Executive Summary: From Dual-Stream Parallelism to Closed-Loop Cognitive-Map-Guided Symbolic Search

The original **Neural Structural Reasoner (NSR)** showed that purely local, backpropagation-free neural circuits (`E–R–Z` associative memory + Hebbian `W_RR` + compositional `C`-layer) can perform interpretable symbolic reasoning on knowledge graphs. Deploying NSR on real-world, evolving, incomplete KGs exposed **five structural bottlenecks**:

1. **The $O(K^L)$ Compositional Depth Wall**: Mining explicit $L$-hop rule tables scales exponentially in relation count $K = 2M$. Even with frozen rules evaluated fairly on unseen support graphs, NSR hits `1.0000` at $L=2$ and collapses to random chance ($\text{MRR} \approx 0.0001\text{--}0.0026$) at $L \ge 3$.
2. **The 34%–78% Discrete Coverage Wall**: On incomplete real KGs (`WN18RR`, `FB15K-237`, `YAGO3-10`, `CoDEx-L`, `DB100K`, `Hetionet`), 34%–78% of test queries have *zero* connecting 1–3 hop discrete paths.
3. **Rule-Table Maintenance & Cold-Query Serving Latency**: Original Python-indexed `NSR_Dynamic_Streaming` took `453–1,197 ms/update` (`>20 min` timeout on `Hetionet`); the repository's latest CUDA incremental NSR (`nsr_streaming_kernels.cu`) achieves `6.58–6.73 ms/update` (`0.21–0.65 s` init) for bit-exact 2-hop rule counts, while our earlier HPR v1/v2 still suffered a `0.62–3.56 s` cold-query cliff due to full Python-sort GPU CSR rebuilding.
4. **Weak Inductive Unseen-Entity Generalization**: Static KGE models cannot score unseen entities without retraining, and `NSR Fair Frozen-Rules` collapses on sparse inductive graphs (`0.0504 ± 0.0082` on 5-split `WN18RR`, `0.0357 ± 0.0340` on 5-split `WN18RR-Disjoint`).
5. **No Native Contradiction / Hallucination Auditing**: Purely excitatory path counting lacks an inhibitory prediction-error signal to flag corrupted facts.

To solve all five bottlenecks under a **single backpropagation-free architecture**—and specifically to transcend a mere "post-hoc ensemble of two independent streams"—we developed **HPR (Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner)** with **four core algorithmic contributions**:

1. **Closed-Loop Cognitive-Map-Guided Discrete Search (§4.2)**: Instead of running discrete search and continuous scoring separately and fusing at the end, HPR feeds **continuous CA1 Successor-Representation potentials and Entorhinal 1- & 2-step Velocity Path-Integration Consistency** *directly inside* the discrete Sharp-Wave Ripple (SWR) beam expansion loop, paired with a **strictly blind observable semigroup-boundary cut scheduler** (zero peeking at true tail, relation, or hop count). On a `31,450`-node branching/cyclic permuted $D_6$ graph at `beam=2`, Blind SWR and Post-Hoc Static Ensembling both collapse to **`4.5%`**, whereas Closed-Loop Map-Guided SWR reaches **`100.0%` (`+95.5%`, `p = 0.0000`)**. Even on **real large-scale KGs evaluating pure discrete output only** (zero continuous score added at readout), closed-loop map guidance beats *both* Blind and Degree-Guided SWR across `FB15K-237` (all 4 beams `4..32`, up to `+0.0097 MRR`, `+3.32%` target coverage, `p = 0.0000`), `WN18RR` (`beam=4`, `p = 0.0000`), and `YAGO3-10` (`beam=4`, `p = 0.040`).
2. **CLS Episodic-Replay Divisive-Normalized Hierarchical 3-Factor Local PC (§4.3)**: Replacing naive in-sample pairwise-sigmoid weights (which previously barely beat fixed priors due to in-sample `Phi_sr`/`Phi_grid` inflation and hard-negative saturation) with **Complementary Learning Systems (CLS) 85/15 out-of-fold episodic replay + PV-interneuron lateral softmax divisive normalization + Empirical-Bayes shrinkage** (zero backprop, strict Dale's Law) delivers a **12-for-12 (`p = 0.0000`) sweep** across `KINSHIP`, `WN18RR`, `FB15K-237`, and `YAGO3-10`, simultaneously outperforming `RelFreq`, unbiased ListNet OOF `Discrete-Only`, OOF `Continuous-Only`, `Fixed Prior` (`+0.0134` to `+0.0464`), **and** `Global Linear Ranker OOF` (`+0.0026` to `+0.0124`).
3. **Zero-Retraining Inductive Generalization Verified Across 5 Splits & Official `AnyBURL-23-1x` (§4.4–4.5)**: Across 5 independent entity-holdout splits (`seeds 42..46`), HPR retains **`93.3%–97.0%`** of full-retrain Oracle MRR in `0.016–0.699 s` (`KINSHIP 0.8658 ± 0.0073`, `WN18RR 0.4940 ± 0.0082`, `FB15K-237 0.3513 ± 0.0232`; `KINSHIP-Disjoint 0.7407 ± 0.0263`, `WN18RR-Disjoint 0.1050 ± 0.0261`). Against official **`AnyBURL-23-1x.jar` (8 threads)** on identical splits, HPR crushes `AnyBURL-10s` on `KINSHIP` (`+0.2016` transductive, `+0.2104` inductive), beats `AnyBURL-10s` on `FB15K-237` transductive (`0.2896` vs `0.2668` at equal `~10 s`), and **beats even `AnyBURL-Frozen-60s` (`777,729` rules, `35.0 s` apply)** on `FB15K-237` zero-retrain inductive (`Mean 0.2796` vs `0.2779`; `Tail 0.3751` vs `0.3552` in `0.44 s`), while honestly trailing `AnyBURL-60s` on static `WN18RR` (`0.4523` vs `0.5164`).
4. **GPU-Incremental Bit-Exact CA3 Sync (`175×` Cold-Query Speedup on 1.8M Edges) & Pure Coupled Dynamics (§4.6, §5)**: Applying pending inserts/deletes directly on GPU (`diff_1hop = 0.00e+00`) eliminates the Python-sort CSR rebuild cliff: on **`Hetionet` (`1.80M` edges)**, cold first-query latency after a live `0.69 ms` write drops from `3,562 ms` down to **`20.3 ms`** (`175×` faster), with `6.31 ms` warm `B=1` and `0.28 ms/query` warm `B=64`. We also retain **`HPRFaithfulDynamics`** (zero `qr`/`eigh`/`cholesky`/`dict`) as a pure-locality proof-of-concept with transparent reporting of its near-neutral ODE delta (`-0.0003` to `-0.0013`).

### Headline Verified Results Summary

| Capability / Benchmark | Strongest Fair Baseline | **HPR (This Work)** | Significance / Takeaway |
|---|---|---|---|
| **Closed-Loop Map-Guided SWR (`31.4K`-node Branching $D_6$, `beam=2/4/8`)** | Blind SWR & Post-Hoc Ensemble: **`4.5% / 16.5% / 45.0%`** · Degree: `0.0% / 0.0% / 25.0%` | **`100.0% / 100.0% / 100.0%`** (`L=4,6,8,10` all `100%`) | **`+95.5% / +83.5% / +55.0%` (`p=0.0000`)**; impossible for any post-hoc ensemble |
| **Strictly Blind Cut Selection (`Kinship 1,600q` / `D_6 400q`)** | `balanced`: `59.88%` (`11.5n`) · `multi_cut`: `82.69%` (`28.6n`) / `100%` (`51.9n`) | **`blind_adaptive`**: **`81.12%` (`8.8n`)** / **`100.0%` (`6.5n`)** | **`+21.25%` vs `balanced` (`p=0.0000`)**; matches `multi_cut` at **`3.25×`–`8.0×` fewer nodes** |
| **Real-KG Budgeted Pure Discrete SWR (Zero Continuous Readout)** | `FB15K-237` `beam=4/8/16/32` Blind: `0.2518 / 0.2671 / 0.2795 / 0.2887` | **`0.2615 / 0.2742 / 0.2870 / 0.2926`** (`Cov +3.32% @ b=4`) | Beats **both Blind & Degree** on `FB15K-237` (all 4 beams, `p≤0.021`), `WN18RR` (`p=0.0000`), `YAGO3-10` (`p=0.040`) |
| **Strict OOF Baselines (Bidir Mean H+T: `KIN / WN / FB / YAGO`)** | Fixed: `0.8233 / 0.4369 / 0.2762 / 0.4602` · **Global Linear OOF**: `0.8573 / 0.4423 / 0.2870 / 0.4907` | **HPR CLS-PC**: **`0.8697 / 0.4523 / 0.2896 / 0.4960`** | **12-for-12 (`p=0.0000`) sweep** over Best Single, Fixed Prior, **and** Global Linear OOF! |
| **Official `AnyBURL-23-1x` (8 Threads, Same Splits)** | Trans: `KIN 0.6687`, `FB-10s 0.2668` (`FB-60s 0.3201`), `WN-60s 0.5164` · Ind: `KIN 0.6332`, `FB-60s 0.2779` (`T=0.3552`) | Trans: **`KIN 0.8703`**, **`FB(10s) 0.2896`**, `WN(3.5s) 0.4523` · Ind: **`KIN 0.8436`**, **`FB(0.44s) 0.2796` (`T=0.3751`)** | Crushes AnyBURL on `KINSHIP`; beats `AnyBURL-10s` transductive & **`AnyBURL-Frozen-60s` inductive** on `FB15K-237`; trails `AnyBURL-60s` on `WN18RR` |
| **5-Split Partial & Disjoint Inductive (`Seeds 42..46`)** | `NSR-Fair`: `KIN 0.4577`, `WN 0.0504`, `FB 0.2066`; Disjoint `0.5540 / 0.0357` | **`0.8658±0.0073`**, **`0.4940±0.0082`**, **`0.3513±0.0232`**; Disjoint **`0.7407±0.0263 / 0.1050±0.0261`** | **`93.3%–97.0%` Oracle retention** in `0.016–0.699 s`, zero retraining |
| **GPU-Incremental Streaming (`FB / CoDEx-L / YAGO / Hetionet 1.8M`)** | Latest CUDA NSR: **`6.58 / 6.62 / — / 6.73 ms`** · Old HPR Cold: `620 / 848 / 1,839 / 3,562 ms` | Write: **`0.69 ms`** · **Cold `B=1` GPU Query: `17.2 / 44.4 / 20.1 / 20.3 ms`** · Warm `B=64`: **`0.26–0.33 ms/q`** | Bit-exact GPU sync (`diff=0.0`); **`175×` cold-query speedup** on 1.8M-edge `Hetionet`! |
| **Exact-Base-Rate Contradiction Audit (10% Poison, 2 Baselines)** | Degree / CA3-Excl AUROC: `KIN 0.446/0.736`, `WN 0.582/0.622`, `FB 0.685/0.639` | **`KIN 0.9045`** (`6.00×` enrich), **`WN 0.6927`**, **`FB 0.7812`** | Wins AUROC across all 6/6 settings; pruning boosts poisoned `KINSHIP` `+0.0504` |

---

## 2. Biological Grounding & Closed-Loop Four-Region Architecture

HPR unifies two tightly coupled neural streams across four hippocampal–cortical circuits—with **bidirectional closed-loop interaction** between the continuous cognitive map and discrete symbolic replay:

- **CA3 Dynamic Sparse Associative Memory (`ca3_memory.py`)**: $O(1)$ episodic writes, Relation-IDF salience, excitatory $W_{RR}^+$ & 3-law anti-Hebbian $W_{RR}^-$, and **GPU-incremental CSR synchronization** (applying disjoint pending inserts/deletes directly on GPU without full Python sorting).
- **CA1–EC Multi-Scale Predictive Cognitive Map (`ca1_ec_map.py`)**: Dorsal→Ventral multi-scale **Successor Representation** $\Phi_{\text{sr}}$ ($\gamma \in \{0.35, 0.72, 0.92\}$; Stachenfeld et al., *Nat. Neurosci.* 2017), Entorhinal **Grid Modes** $\Phi_{\text{grid}}$ with `float64` **Velocity Operators** $T_r$ + exact $O(d^2)$ Sherman–Morrison updates, and **Entity-ID-Invariant CA1 Role Fields** $\Psi_{\text{role}}$ with 2-sweep vectorized GPU Nyström inductive projection.
- **PFC–Basal Ganglia Closed-Loop Map-Guided SWR Planner (`pfc_bg_ripple.py`)**: Compact $O(K^2)$ dual-symmetrized binary relational algebra $\mathcal{C}(r_1, r_2 \to r_3)$ + Striatal Go/NoGo backward goal gate + **Closed-Loop CA1–EC Map-Guided Beam Expansion** (ranking intermediate waypoints using CA1 SR goal proximity + 1- & 2-step Entorhinal Velocity Path-Integration Consistency $\cos(\Phi_{\text{grid}}[x] T_{r_2} [T_{r_3}],\, \Phi_{\text{grid}}[h] T_{r_q})$) + **Strictly Blind Observable Semigroup-Boundary Cut Scheduler**.
- **Predictive-Coding Neocortex (`pc_cortex.py`)**: Combines all 7 channels (`c_wrr, c_rip2, c_rip3+, c_grid, c_sr, c_role, c_inh`) via Carandini–Heeger divisive normalization and **CLS 85/15 Out-of-Fold Episodic-Replay Divisive-Normalized Hierarchical 3-Factor Local Plasticity** (PV-interneuron lateral softmax competition + Empirical-Bayes per-relation shrinkage + strict Dale's Law, zero backpropagation).

```mermaid
flowchart TB
    subgraph S1["1. CA3 Episodic Memory (ca3_memory.py)"]
        CA3_MEM["O(1) Episodic Store + GPU-Incremental Sync<br/>Write 0.68 ms | Cold B=1: 16.8–44.4 ms (diff=0.0)"]
        WRR_POS["Excitatory W_RR+ (Noisy-OR)"]
        WRR_NEG["Anti-Hebbian Interneurons W_RR-"]
        CA3_MEM --> WRR_POS
        CA3_MEM --> WRR_NEG
    end

    subgraph S2["2. CA1-EC Cognitive Map (ca1_ec_map.py)"]
        GRID["Entorhinal Spectral Grid Basis Phi_grid"]
        VEL["f64 Velocity Operators T_r<br/>+ Exact f64 O(d^2) Sherman-Morrison"]
        SR["Multi-Scale CA1 SR Phi_sr (gamma 0.35, 0.72, 0.92)"]
        ROLE["Entity-ID-Invariant CA1 Role Field Psi_role<br/>+ 2-Sweep GPU Nyström (Zero-Retrain Inductive)"]
        GRID --> VEL
    end

    subgraph S3["3. PFC-BG Closed-Loop Map-Guided SWR (pfc_bg_ripple.py)"]
        ALG["Compact O(K^2) Binary Algebra C(r1, r2 -> r3)"]
        BG["Striatal Go/NoGo Backward Gate + Blind Cut Scheduler<br/>(Observable Semigroup-Boundary Corridor Retraction)"]
        SWR["Closed-Loop Map-Guided SWR Search<br/>Frontier Priority = w_path * (1 + a_ec * EC_align + a_sr * SR_prox)"]
        ALG --> BG --> SWR
    end

    subgraph S4["4. Predictive-Coding Neocortex (pc_cortex.py)"]
        CH["7 Biophysical Channels + Divisive Norm"]
        CLS["CLS 85/15 Out-of-Fold Episodic Replay Buffer<br/>(Eliminates In-Sample Phi_sr/Phi_grid Inflation)"]
        PLAST["Divisive-Normalized Hierarchical 3-Factor Local PC<br/>PV Softmax + Empirical-Bayes Shrinkage + Dale's Law"]
        AUDIT["Native Superficial Error Contradiction Audit"]
        CH --> CLS --> PLAST
        CH --> AUDIT
    end

    CA3_MEM --> GRID
    CA3_MEM --> SR
    CA3_MEM --> ROLE
    CA3_MEM --> ALG
    CA3_MEM --> SWR
    VEL -. "Closed-Loop EC Path-Integration Foresight" .-> SWR
    SR -. "Closed-Loop CA1 SR Goal-Region Guidance" .-> SWR
    WRR_POS --> CH
    WRR_NEG --> CH
    SWR --> CH
    VEL --> CH
    SR --> CH
    ROLE --> CH
```

---

## 3. Core Algorithmic Mechanisms

### 3.1 Closed-Loop Cognitive-Map-Guided Discrete Search (`NSR/hpr/pfc_bg_ripple.py`)
A standard post-hoc ensemble runs discrete search blindly and adds continuous scores at the end—meaning once a tight beam budget drops the correct intermediate waypoint, **no post-hoc fusion can ever recover the missed symbolic path**. HPR closes the loop *inside* discrete SWR expansion:

1. **Multi-Hop Relation Inference (`query_relation_ripple_guided`)**:
   - At each step from entity $x$, candidate frontier nodes are prioritized strictly by observed discrete path weight multiplied by **unsupervised CA1 Multi-Scale SR potential** toward the opposite endpoint: $\text{prio}(x) = s_{\text{path}}(x)\cdot (1 + \beta_{\text{SR}}\,\text{SR}(x, \text{goal}))$ — using *only* unlabeled graph topology (zero relation labels, zero ground-truth peeking).
   - **Strictly Blind Adaptive Cut Scheduler (`cut_mode="blind_adaptive"`)**: Runs bidirectional waves and tracks *only* observable proof quality: (a) direct arrival at $t$ or $h$, or (b) midpoint collision whose learned binary rule confidence $\ge 0.80$ with sharp top-1/top-2 ratio $> 1.35$. When the two frontiers physically intersect ($x \in F_{\text{fwd}} \cap F_{\text{rev}}$) *without* a confident midpoint composition rule—an observable **semigroup boundary**—HPR triggers **corridor-focused unidirectional retraction** along the discovered physical bridge (with an observable survival-rate fallback if the corridor hits a dead end), strictly within the same expansion budget.
2. **Real-KG Budgeted Tail Prediction (`score_tail_ripple_batch_gpu`)**:
   - Given query $(h, r_q, ?)$ under a strict intermediate expansion cap `beam_step1`, *all* compared policies (`blind`, `degree`, `map_guided`) filter strictly to live expandable `(x, r_next)` transitions before capping.
   - `map_guided` multiplies the exact `blind` path priority $w_{\text{path}}$ by **Entorhinal 1- & 2-step Velocity Path-Integration Consistency** plus **CA1 SR goal-region proximity** (computed purely from the top-16 continuous prior targets $\bar{\mathbf{s}}_q$ — zero test leakage!):
     $$\text{EC\_align}(x, r_2 [, r_3]) = \max\!\Big(0,\; \cos\!\big(\widehat{\Phi_{\text{grid}}[x]\,T_{r_2}\,[T_{r_3}]},\; \widehat{\Phi_{\text{grid}}[h]\,T_{r_q}}\big)\Big)$$
     $$\text{prio}_{\text{map}}(x, r_2 [, r_3]) = w_{\text{path}}\cdot\Big(1 + \alpha_{\text{ec}}\,\text{EC\_align} + \alpha_{\text{sr}}\,\max(0, \Phi_{\text{sr}}[x]\cdot \bar{\mathbf{s}}_q)\Big)$$

### 3.2 CLS Episodic-Replay Divisive-Normalized Hierarchical 3-Factor PC (`pc_cortex.py`, `model.py`)
Our earlier pairwise-sigmoid consolidation (`consolidate_local_pc`) suffered two bottlenecks revealed by strict OOF auditing: (i) sampling only top-16 hard negatives saturated gradients, and (ii) on sparse KGs (`WN18RR`, `YAGO3-10`), in-sample training edges sit inside the graph that built $\Phi_{\text{sr}}$ and $\Phi_{\text{grid}}$, inflating continuous scores in-sample even with `float64` Hat-LOO on $T_r$. We resolve both cleanly with **Complementary Learning Systems (CLS) Episodic Replay** inside `HPRModel.fit()` (for graphs with $\ge 500$ facts, strictly within `train`, zero valid/test leakage):

1. **85/15 Episodic Replay Split**: An 85% `train_core` builds the core cortical map (`CA3`, $\Phi_{\text{grid}}$, $\Phi_{\text{sr}}$, $\Psi_{\text{role}}$, $T_r$, $W_{RR}^\pm$, $\mathcal{C}$); the held-out 15% `episodic_replay` triples are evaluated strictly **out-of-fold** (`t_loo_batch=None`) against `train_core` using an unbiased negative pool (`8` active hard competitors + `48` uniform background cortical attractors, masking all known sibling truths).
2. **PV-Interneuron Lateral Divisive-Normalized Softmax + Empirical-Bayes Hierarchy (ZERO Backprop)**:
   - **Phase 1 (Global Cortical Baseline $\bar{\mathbf{w}}$)**: Local somatic competition $p_k = \frac{\exp(V_k)}{\exp(V^+) + \sum_j m_j \exp(V_j^-)}$ drives strictly local 3-factor updates:
     $$\Delta \bar{w}_i \propto \frac{1}{n_{\text{valid}}}\sum_{s}\Big((1 - p_s^+) f_i(t_s^+) - \sum_k p_{s,k}^- f_i(t_{s,k}^-)\Big) - \lambda_g (\bar{w}_i - w_i^{\text{prior}})$$
   - **Phase 2 (Per-Relation Specialization $W_r$)**: Initialized at $\bar{\mathbf{w}}$, each relation $r$ adapts via local 3-factor updates stabilized by Empirical-Bayes pseudo-count $\tau_{\text{EB}} = 25$:
     $$\Delta W_{r,i} \propto \frac{\sum_{s: r_s = r} \text{drive}_{s,i}}{n_r + \tau_{\text{EB}}} - \lambda_r (W_{r,i} - \bar{w}_i)$$
     strictly enforcing **Dale's Law** ($W_{r,0:6} \in [0, 8]$, $W_{r,6} \in [-8, 0]$). Sparse relations inherit $\bar{\mathbf{w}}$ without overfitting; frequent relations specialize discrete-vs-continuous routing.
3. The full-train model is then built on 100% of `train` keeping the OOF-calibrated $W_{\text{pc}}$.

### 3.3 GPU-Incremental Zero-Python-Sort CA3 Sync (`ca3_memory.py`)
Previously, any `stream_insert` / `stream_delete` marked `_dirty_gpu = True` and triggered a full Python `sorted(self._triples_set)` over up to `1.8M` tuples on the next GPU query (`3.56 s` on `Hetionet`). Now `CA3AssociativeMemory` tracks disjoint `_pending_ins` and `_pending_dels` sets; `sync_gpu(need_pair_index=False)` applies deltas directly onto the GPU forward triple tensor `_d_fwd_base` via vectorized GPU sort/diff, lazily skips the `pair_keys` sort unless `learn_local_wrr`/`learn_binary_algebra` requests it, and executes `score_1hop_batch_gpu` purely on GPU with zero CPU round-trips. Verified bit-exact (`diff_1hop = 0.00e+00`) against full from-scratch rebuilds after mixed inserts, deletes, and re-inserts.

---

## 4. Experimental Results

### 4.1 Mathematical & Functional Verification Suite (`Colab L4`, [`hpr_verify.json`](../NSR/Results/hpr_verify.json))

| Invariant | Verified Metric (L4 CUDA, `c4fc379`) | Threshold | Status |
|---|---|---:|:---:|
| 1. Exact $O(d^2)$ `float64` Sherman–Morrison Streaming (25 inserts + 12 deletes, fixed $\Phi_{\text{grid}}$) | `max_diff_T = 3.58e-7`, `max_diff_Ainv = 2.98e-7` | `< 1e-4` | **PASS** |
| 2. Exact `float64` Target-Column Hat-Matrix LOO `c_grid` (30 edges vs brute-force ridge LOO) | `max_diff_loo = 1.34e-7` | `< 1e-4` | **PASS** |
| 3. Zero-Shot 10-Hop Recursive Bidirectional SWR (2-hop training only) | Exact `ancestor`, `hops = 10`, `bidirectional_swr_collision` | exact | **PASS** |
| 4. Live Tolman Dynamic Detour (`stream_delete` bridge, 0 ms retrain) | `2 hops -> 5 hops`, `edit_ms = 0.81 ms` | exact | **PASS** |
| 5. Zero-Retraining Inductive Generalization (Partial & Fully-Disjoint) | `Partial MRR = 1.0000`, `Disjoint MRR = 1.0000` | `> 0.95` | **PASS** |
| 6. Native Predictive-Coding Contradiction & Cross-Type Audit (15% poison) | **`AUROC = 0.9943`** | `> 0.90` | **PASS** |
| 7. GPU-Incremental CA3 Sync Bit-Exact Parity (`hpr_bench_ccf_a_rigor.json` Part C) | **`diff_1hop_vs_full_rebuild = 0.00e+00`** | `== 0.0` | **PASS** |

---

### 4.2 Core Algorithmic Breakthrough: Closed-Loop Map-Guided SWR & Strictly Blind Cut Selection (`Colab L4`)

Result file: [`hpr_bench_map_guided_swr.json`](../NSR/Results/hpr_bench_map_guided_swr.json) (paired 2,000-resample bootstrap 95% CIs and two-sided $p$-values).

#### Exp 1A: Hard Branching/Cyclic Permuted $D_6$ (`N = 31,450`, `200` Queries at $L \in \{4,6,8,10\}$, Branching Factor `4` + Distractor Cycles)
Binary algebra trained strictly on 2-hop triangles; CA1 SR potential computed via **100% unsupervised** local `P_lazy` Bellman diffusion (`1.97 ms/query`, pure unlabeled topology, zero answers). All methods share the **exact same per-step entity beam budget**.

| Beam Budget | Blind SWR | Degree-Guided | **Post-Hoc Static Ensemble** *(Blind + Map)* | **Closed-Loop Map-Guided SWR (Ours)** | Map-Guided by Length (`L=4/6/8/10`) | Paired Bootstrap vs Blind (95% CI, $p$) |
|---:|---:|---:|---:|---:|---|---:|
| `beam = 2` | `4.5%` (`12.2n`) | `0.0%` (`11.1n`) | `4.5%` | **`100.0%`** (`16.0n`) | `100 / 100 / 100 / 100%` | **`+95.5%`** `[+92.5, +98.0]` (`p = 0.0000`) |
| `beam = 4` | `16.5%` (`24.2n`) | `0.0%` (`20.5n`) | `16.5%` | **`100.0%`** (`31.1n`) | `100 / 100 / 100 / 100%` | **`+83.5%`** `[+78.5, +88.5]` (`p = 0.0000`) |
| `beam = 8` | `45.0%` (`50.3n`) | `25.0%` (`39.3n`) | `45.0%` | **`100.0%`** (`59.2n`) | `100 / 100 / 100 / 100%` | **`+55.0%`** `[+48.0, +62.0]` (`p = 0.0000`) |
| `beam = 16` | `98.0%` (`96.3n`) | `37.5%` (`81.3n`) | `98.0%` | **`100.0%`** (`97.2n`) | `100 / 100 / 100 / 100%` | **`+2.0%`** `[+0.5, +4.0]` (`p = 0.0410`) |

> **Why Post-Hoc Static Ensembling Cannot Replicate This**: At `beam=2`, Blind SWR fails to reach the target on `95.5%` of queries; adding continuous scores *after* search ends still yields `4.5%`. Putting the unsupervised CA1 SR cognitive map *inside* the discrete SWR search loop achieves **`100.0%` at `8×` tighter beam width (`beam=2` vs `beam=16`)**.

#### Exp 1B: Strictly Blind Cut Selection (Zero Peeking at True Tail, Relation, or Hop Count)
Evaluated on **`1,600` Kinship semigroup queries** (`200/length` for $L=3..10$) and **`400` Permuted Exact-2-Decoy $D_6$ queries** (`50/length` for $L=3..10$) under fixed `total_expansion_budget = 64`:

| Cut Policy (Strictly Blind) | Kinship Overall (`1,600q`) | Kinship `L=7..10` | Kinship Mean Nodes | $D_6$ Overall (`400q`) | $D_6$ Mean Nodes | Notes |
|---|---:|---:|---:|---:|---:|---|
| `balanced` (`L/2 + L/2`) | `59.88%` | `26.00%` | `11.5` | `100.00%` | `17.0` | Fails at Kinship semigroup boundary ($L\ge7$) |
| `9+1` (fixed asymmetric) | `74.62%` | `64.62%` | `9.0` | `100.00%` | `19.6` | Fixed asymmetry hurts $L=3$ (`72.5%`) & $D_6$ cost |
| `forward` (pure left-fold) | `74.62%` | `64.62%` | `8.2` | `100.00%` | `19.2` | Same asymmetry weakness |
| `reverse` (pure right-fold) | `96.31%` | `100.00%` | `8.2` | `100.00%` | `6.5` | Domain-lucky direction (unknown blindly a priori) |
| `multi_cut` (all cuts) | `82.69%` | `71.62%` | **`28.6`** | `100.00%` | **`51.9`** | High accuracy, **3.25×–8.0×** expansion overhead |
| **`blind_adaptive` (Ours)** | **`81.12%`** | **`69.12%`** | **`8.8`** | **`100.00%`** | **`6.5`** | **`+21.25%` vs `balanced` (`p=0.0000`)**; ties `multi_cut` (`p=0.164`) at **`3.25×`–`8.0×` fewer nodes** (`906` observable gap triggers) |

#### Exp 1C: Real Large-Scale KGs — Budgeted Map-Guided SWR (**Pure Discrete Output Only!**)
Evaluates **strictly the pure discrete ripple score (`[1, 1, 1, 0, 0, 0, 1]`)** on `2,500` official test queries per KG with **ZERO continuous score added at readout** — isolating 100% pure closed-loop search guidance under equal intermediate expansion budget `beam_step1`:

| Dataset (`n_eval`) | `beam_step1` | Blind SWR MRR (Cov) | Degree SWR MRR | **Map-Guided SWR MRR (Cov)** | $\Delta$ vs Blind ($p$-value) | $\Delta$ vs Degree ($p$-value) |
|---|---:|---:|---:|---:|---:|---:|
| **`FB15K-237`** (`2,500`) | `4` | `0.2518` (`37.96%`) | `0.2358` | **`0.2615`** (**`41.28%`**) | **`+0.00970` (`p=0.0000`)** | **`+0.02572` (`p=0.0000`)** |
| **`FB15K-237`** (`2,500`) | `8` | `0.2671` (`43.76%`) | `0.2522` | **`0.2742`** (**`46.08%`**) | **`+0.00706` (`p=0.0020`)** | **`+0.02196` (`p=0.0000`)** |
| **`FB15K-237`** (`2,500`) | `16` | `0.2795` (`48.92%`) | `0.2667` | **`0.2870`** (**`50.80%`**) | **`+0.00753` (`p=0.0020`)** | **`+0.02028` (`p=0.0000`)** |
| **`FB15K-237`** (`2,500`) | `32` | `0.2887` (`53.20%`) | `0.2789` | **`0.2926`** (**`54.16%`**) | **`+0.00396` (`p=0.0210`)** | **`+0.01374` (`p=0.0000`)** |
| **`WN18RR`** (`2,500`) | `4` | `0.0618` (`10.60%`) | `0.0626` | **`0.0651`** (`10.68%`) | **`+0.00332` (`p=0.0000`)** | **`+0.00247` (`p=0.0480`)** |
| **`WN18RR`** (`2,500`) | `8` | `0.0643` (`11.68%`) | `0.0630` | **`0.0654`** (`11.60%`) | `+0.00109` (`p=0.1450`) | **`+0.00246` (`p=0.0000`)** |
| **`WN18RR`** (`2,500`) | `32` | `0.0645` (`12.16%`) | `0.0649` | **`0.0650`** (`12.12%`) | **`+0.00049` (`p=0.0110`)** | `+0.00015` (`p=0.6660`) |
| **`YAGO3-10`** (`2,500`) | `4` | `0.0695` (`11.72%`) | `0.0651` | **`0.0720`** (`12.08%`) | **`+0.00251` (`p=0.0400`)** | **`+0.00689` (`p=0.0000`)** |
| **`YAGO3-10`** (`2,500`) | `16` | `0.0738` (`12.96%`) | `0.0716` | **`0.0740`** (`12.92%`) | `+0.00012` (`p=0.8050`) | **`+0.00232` (`p=0.0020`)** |

*(At tight beams `beam=4`, Entorhinal 1- & 2-step Velocity Path-Integration + CA1 SR guidance beats BOTH Blind and Degree significantly on all 3 real KGs—including `+3.32%` higher target discovery on `FB15K-237`—before converging cleanly as beam expands on low-branching graphs `WN18RR` and `YAGO3-10`.)*

---

### 4.3 Strict Out-of-Fold Baselines & CLS Hierarchical 3-Factor Local PC (`Colab L4`)

Result file: [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json) (Part A). Every baseline is fit strictly inside `train` via an **80/20 Out-of-Fold split** using an unbiased own-stream hard (`8`) + uniform random (`48`) convex ListNet ranker (zero test/valid leakage, zero strawman hard-negative bias), and evaluated on the identical official test set across **Tail, Head, Bidirectional Mean(H+T), Macro-Rel, Discrete-Reachable, and Discrete-Unreachable**.

| Dataset | RelFreq Prior | Disc-OOF Refit | Cont-OOF Refit | Fixed Prior | Global Linear OOF | **HPR CLS-PC (Ours)** | HPR Gate | **$\Delta$ vs Best Single** | **$\Delta$ vs Fixed Prior** | **$\Delta$ vs Global Lin OOF** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`KINSHIP`** Mean(H+T) | `0.1095` | `0.8580` | `0.0517` | `0.8233` | `0.8573` | **`0.8697`** (`T=0.8817`, `H@10=99.1%`) | `0.8593` | **`+0.0117`** (`p=0.0000`) | **`+0.0464`** (`p=0.0000`) | **`+0.0124`** (`p=0.0000`) |
| **`WN18RR`** Mean(H+T) | `0.0256` | `0.3988` | `0.2677` | `0.4369` | `0.4423` | **`0.4523`** (`T=0.4656`, `H@10=51.3%`) | **`0.4524`** | **`+0.0536`** (`p=0.0000`) | **`+0.0155`** (`p=0.0000`) | **`+0.0100`** (`p=0.0000`) |
| **`FB15K-237`** Mean(H+T) | `0.2334` | `0.2028` | `0.2813` | `0.2762` | `0.2870` | **`0.2896`** (`T=0.3855`, `H@10=44.4%`) | `0.2878` | **`+0.0083`** (`p=0.0000`) | **`+0.0134`** (`p=0.0000`) | **`+0.0026`** (`p=0.0000`) |
| **`YAGO3-10`** Mean(H+T) | `0.0474` | `0.3556` | `0.2177` | `0.4602` | `0.4907` | **`0.4960`** (`T=0.6393`, `H@10=64.0%`) | `0.4955` | **`+0.1404`** (`p=0.0000`) | **`+0.0357`** (`p=0.0000`) | **`+0.0053`** (`p=0.0000`) |

**Detailed Head / Tail / Macro-Relation / Discrete-Reachable vs Unreachable Breakdown (`HPR CLS-PC`, `hpr_bench_ccf_a_rigor.json`)**:

| Dataset | Tail MRR | Head MRR | Mean(H+T) MRR | Tail Macro-Rel MRR | Bidir H@10 | Discrete-Reachable Tail MRR | **Discrete-Unreachable Tail MRR** *(vs Disc-OOF `0.0000`)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` | `0.8817` | `0.8577` | **`0.8697`** | `0.8455` | `99.07%` | `0.8832` | `0.0509` *(0.2% unreach)* |
| `WN18RR` | `0.4656` | `0.4391` | **`0.4523`** | `0.4525` | `51.32%` | `0.9159` | **`0.1085`** *(vs Fixed `0.0711`, `+52.6%` rel!)* |
| `FB15K-237` | `0.3855` | `0.1937` | **`0.2896`** | `0.4264` | `44.39%` | `0.4648` | **`0.2440`** *(vs Disc-OOF `0.0001`)* |
| `YAGO3-10` | `0.6393` | `0.3526` | **`0.4960`** | `0.4470` | `64.03%` | `0.8452` | **`0.2404`** *(vs Disc-OOF `0.0000`)* |

> **Key Scientific Findings**:
> 1. **12-for-12 (`p = 0.0000`) Sweep**: Eliminating in-sample `Phi_sr`/`Phi_grid` inflation via CLS 85/15 episodic replay plus divisive-normalized hierarchical 3-factor local PC lets HPR decisively beat **Fixed Prior** (`+0.0134` to `+0.0464`), **Best Independently Refitted Single Stream** (`+0.0083` to `+0.1404`), **and Global Linear Stacking OOF** (`+0.0026` to `+0.0124`) on all 4 real KGs simultaneously!
> 2. **Honest Finding on Friston-Style Uncertainty Gating (`HPR Gate`)**: Precision-weighted gating ties `HPR CLS-PC` on `WN18RR` (`0.4524` vs `0.4523`) and `YAGO3-10` (`0.4955` vs `0.4960`), and slightly trails on `KINSHIP` (`-0.0104`) and `FB15K-237` (`-0.0018`); accordingly, standard `HPR CLS-PC` (without heuristic post-hoc gating) is the cleaner, stronger default.

---

### 4.4 Official `AnyBURL-23-1x.jar` External Symbolic Baseline Comparison (`Colab L4`, 8 Threads)

Result file: [`hpr_bench_anyburl.json`](../NSR/Results/hpr_bench_anyburl.json). Official University of Mannheim `AnyBURL-23-1x.jar` (`WORKER_THREADS = 8`, `TOP_K_OUTPUT = 100`) run on the **exact same deduplicated official splits** AND the **exact same `seed=42` Partial-Inductive splits** (identical `support_edges`, zero rule retraining!), evaluated with the exact same full-entity filtered tie-average evaluator (matching AnyBURL's native `Eval` MRR to `≤ 0.0002`).

| Setting & Dataset | **HPR Fit / Proj Time** | **HPR Mean(H+T) (Tail / H@10)** | `AnyBURL-10s` Mean (Tail / Rules / Apply) | `AnyBURL-60s` Mean (Tail / Rules / Apply) | Honest Comparison |
|---|---:|---:|---:|---:|---|
| **Transductive `KINSHIP`** | **`2.00 s`** | **`0.8703`** (`0.8820` / `99.4%`) | `0.6687` (`0.6892` / `611K` / `25.8 s`) | — | **HPR `+0.2016` MRR** (`5×` faster fit!) |
| **Transductive `FB15K-237`** | **`10.11 s`** | **`0.2896`** (`0.3855` / `55.8%`) | `0.2668` (`0.3619` / `85K` / `62.5 s`) | **`0.3201`** (`0.4149` / `542K` / `59.3 s`) | **HPR beats `AB-10s` (`+0.0228`) at equal `10 s`**; `AB-60s` leads at `6×` train + `60 s` apply |
| **Transductive `WN18RR`** | **`3.51 s`** | `0.4523` (`0.4656` / `52.8%`) | `0.5054` (`0.5315` / `18K` / `4.2 s`) | **`0.5164`** (`0.5439` / `52K` / `8.5 s`) | `AnyBURL` leads static WordNet KGC (lexical 1–3 hop rules) |
| **Inductive `KINSHIP`** (`379q`) | **`0.068 s`** proj | **`0.8436`** (`0.8682` / `98.9%`) | `0.6332` (`0.6763` / `397K` / `10.1 s`) | — | **HPR `+0.2104` MRR** (`148×` faster apply!) |
| **Inductive `FB15K-237`** (`7,669q`) | **`0.439 s`** proj | **`0.2796`** (**`0.3751` / `57.1%`**) | `0.2347` (`0.2987` / `106K` / `23.1 s`) | `0.2779` (`0.3552` / `778K` / `35.0 s`) | **HPR Zero-Retrain (`0.44 s`) beats EVEN `AB-Frozen-60s` (`+0.0017` Mean, `+0.0199` Tail, `80×` faster apply!)** |
| **Inductive `WN18RR`** (`951q`) | **`0.310 s`** proj | `0.4726` (`0.4891` / `54.2%`) | `0.5136` (`0.5399` / `12K` / `2.6 s`) | **`0.5193`** (`0.5450` / `32K` / `3.8 s`) | `AnyBURL-Frozen` leads lexical `WN18RR` |

> **Why HPR Beats `AnyBURL-Frozen-60s` on Inductive `FB15K-237`**: When `2,828` unseen entities arrive with support edges, `AnyBURL`'s `777,729` rules contain heavily grounded constant rules (`c-rules`) tied to old entity IDs, so its Tail MRR drops sharply (`0.4149 → 0.3552`, `-0.0597`). HPR's continuous Nyström cognitive map + entity-ID-invariant CA1 roles transfer seamlessly (`0.3855 → 0.3751`, `-0.0104`), beating `AnyBURL-Frozen-60s` in **`0.44 s`** vs `35.0 s` apply—while also supporting `0.69 ms` streaming edits, 10-hop composition, and contradiction auditing that AnyBURL lacks entirely.

---

### 4.5 5-Split Inductive Generalization Confidence Intervals (`Colab L4`, `Seeds 42..46`)

Result file: [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json) (Part B). Five independent 20%-entity holdout splits (strictly official `test` queries) and five independent 100%-entity-disjoint, 0%-canonical-pair-overlap graph splits:

| Inductive Benchmark (`5 Splits`) | Proj Time (`s`) | **NSR Fair Frozen** | HPR Ripple | HPR Map / Role+SR | HPR Fixed | **HPR Full (Mean ± Std, 95% CI)** | Full-Retrain Oracle | **Oracle Retention** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Partial `KINSHIP`** | `0.016 ± 0.001` | `0.4577 ± 0.0157` | `0.8683 ± 0.0120` | `0.1883 ± 0.0095` | `0.8180 ± 0.0168` | **`0.8658 ± 0.0073`** (`±0.0064`) | `0.8927 ± 0.0138` | **`97.0 ± 1.1%`** |
| **Partial `WN18RR`** | `0.125 ± 0.005` | `0.0504 ± 0.0082` | `0.4501 ± 0.0118` | `0.2115 ± 0.0085` | `0.4871 ± 0.0059` | **`0.4940 ± 0.0082`** (`±0.0072`) | `0.5095 ± 0.0074` | **`97.0 ± 0.8%`** |
| **Partial `FB15K-237`** | `0.699 ± 0.016` | `0.2066 ± 0.0220` | `0.2506 ± 0.0283` | `0.3131 ± 0.0159` | `0.3500 ± 0.0269` | **`0.3513 ± 0.0232`** (`±0.0203`) | `0.3772 ± 0.0290` | **`93.3 ± 6.1%`** |
| **Disjoint `KINSHIP`** (`0%` ovlp) | `0.015 ± 0.000` | `0.5540 ± 0.0391` | `0.7406 ± 0.0263` | `0.0633 ± 0.0028` | — | **`0.7407 ± 0.0263`** (`H@10 98.9%`) | — | Zero-shot transfer |
| **Disjoint `WN18RR`** (`0%` ovlp) | `0.029 ± 0.001` | `0.0357 ± 0.0340` | `0.0303 ± 0.0220` | `0.0925 ± 0.0285` | — | **`0.1050 ± 0.0261`** (`H@10 20.3%`) | — | **`2.94×` NSR-Fair** |

---

### 4.6 GPU-Incremental 7-KG Streaming, Tolman Detours & Factorized `+20%` Drift (`Colab L4`)

Result file: [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json) (`c4fc379`, cold `B=1` measured strictly after a **real uncancelled `stream_insert`**!).

#### Part A: Full End-to-End Serving Latency Across All 7 Real KGs (`NATIONS` → `Hetionet 1.80M`)

| Dataset ($N$ / Train Edges) | Old Py NSR Write | **Latest CUDA NSR Init / Write** | **HPR Init (CLS-PC)** | **HPR Write Med (p95)** | **Old HPR Cold `B=1`** | **New GPU-Inc Cold `B=1`** | **Warm `B=1` GPU Query** | **Warm `B=64` (ms/q)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NATIONS` (`14` / `1.6K`) | — | — | `3.05 s` | **`0.68 ms`** (`0.72`) | `62.0 ms` | **`35.8 ms`** | `14.27 ms` | `16.19 ms` (`0.25`) |
| `KINSHIP` (`104` / `8.5K`) | — | — | `1.08 s` | **`0.68 ms`** (`0.71`) | `22.0 ms` | **`16.8 ms`** | `14.30 ms` | `16.02 ms` (`0.25`) |
| `WN18RR` (`40.6K` / `86.8K`) | `16.6 ms` | — | `3.74 s` | **`0.69 ms`** (`0.73`) | `171.0 ms` | **`16.8 ms`** (`10×`) | `13.12 ms` | `15.34 ms` (`0.24`) |
| `FB15K-237` (`14.5K` / `272K`) | `453 ms` | **`0.21 s` / `6.58 ms`** | `10.11 s` | **`0.69 ms`** (`0.73`) | `620.0 ms` | **`17.2 ms`** (`36×`) | `13.78 ms` | `16.69 ms` (`0.26`) |
| `CoDEx-L` (`78.0K` / `551K`) | `1,197 ms` | **`0.21 s` / `6.62 ms`** | `13.87 s` | **`0.69 ms`** (`0.91`) | `848.0 ms` | **`44.4 ms`** (`19×`) | `5.63 ms` | `17.54 ms` (`0.27`) |
| `YAGO3-10` (`123K` / `1.08M`) | — | — | `26.72 s` | **`0.69 ms`** (`0.92`) | `1,839 ms` | **`20.1 ms`** (`91×`) | `12.18 ms` | `21.38 ms` (`0.33`) |
| **`Hetionet`** (`45.2K` / `1.80M`) | `>20m timeout` | **`0.65 s` / `6.73 ms`** | `31.40 s` | **`0.69 ms`** (`0.72`) | `3,562 ms` | **`20.3 ms`** (**`175×`!**) | `6.31 ms` | `18.13 ms` (`0.28`) |

*(Note on update semantics: CUDA NSR updates exact 2-hop rule tables in `6.58–6.73 ms`; HPR updates live CA3 edges + exact `float64` Sherman–Morrison $T_r$ in `0.69 ms` and syncs the GPU CSR in `16.8–44.4 ms` upon the first GPU query, keeping 2-hop `C` rules and $\Phi_{\text{grid}}$ fixed until periodic background sleep refresh.)*

#### Part B, C & D: Tolman Detours, Multi-Hop Editing & Factorized `+20%` Streaming Drift (`Colab L4`)
- **Tolman Detours (`50` worlds)**: **`100.0%`** initial 2-hop shortcut, **`100.0%`** post-block 4–6-hop rerouting (`edit = 0.72 ms`, `live CA3 query = 0.17 ms`), **`100.0%`** new-shortcut discovery.
- **Multi-Hop Live Fact Editing (`100` cases, `1.39 ms` median)**: **`100.0%`** stale 3-hop consequence retraction and **`100.0%`** new 3-hop propagation.
- **Factorized `+20%` Streaming Drift (`80% → +20%`)**:

| Dataset | Base (`80%`) | `+1%` | `+5%` | `+10%` | Stream `+20%` | **Grid-Only Refresh (`sec`)** | **Pure Grid Drift** | **Full Sleep Refresh (`sec`)** | **Total Gap** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` | `0.8227` | `0.8209` | `0.8289` | `0.8357` | `0.8568` | `0.8574` (`0.051 s`) | **`+0.0006`** | `0.8817` (`1.07 s`) | `+0.0249` |
| `WN18RR` | `0.3645` | `0.3692` | `0.3817` | `0.3987` | `0.4346` | **`0.4520`** (`0.238 s`) | **`+0.0174`** | `0.4656` (`3.76 s`) | `+0.0310` |

---

### 4.7 Anti-Shortcut Long-Horizon Composition ($L=2..10$), 8-KG Breadth & Exact-Base-Rate Audit (`Colab T4`)

1. **Permuted Exact-2-Decoy $D_6$ (`8,100` test edges, [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json))**: Global entity-ID permutation crushed the `min-ID` shortcut to **`30.89%`** (random `33.33%`), while HPR achieves **`100.0%` Rel-Top1 and `1.0000` Tail-MRR across ALL $L=2..10$** vs Fair Frozen-Rule NSR (`1.0000 @ L=2` → `0.0001–0.0013 @ L=3..10`). *(Binary left-fold table lookup also achieves `100.0%` on clean unbranched chains—which is precisely why Exp 1A introduced `31,450`-node branching/cyclic $D_6$ where Blind SWR & Post-Hoc collapse to `4.5%`!)* On permuted `Kinship` ($L=2..10$), HPR forward tail chaining achieves **`1.0000` Tail-MRR (`H@1 100%`) across all $L=2..10$** vs Fair NSR (`0.0006–0.0026 @ L=3..10`).
2. **8-KG Link Prediction Breadth ([`hpr_bench_std5.json`](../NSR/Results/hpr_bench_std5.json), [`hpr_bench_{codexl,db100k,hetionet}.json`](../NSR/Results/))**: In Tail-only filtered MRR across 8 KGs, HPR beats Pure Dynamic NSR on **7/8 KGs** (`KINSHIP 0.8817` [CLS-PC] vs `0.6528`; `WN18RR 0.4656` vs `0.3962`; `FB15K-237 0.3855` vs `0.3020`; `YAGO3-10 0.6393` vs `0.5204`; `CoDEx-L 0.4758` vs `0.1684`; `DB100K 0.4933` vs `0.2747`; `Hetionet 0.1667` vs `0.0782`), while honestly trailing Pure Dynamic NSR-2hop on ultra-small dense **`NATIONS`** ($N=14$: `0.7776` vs `0.8188`).
3. **Exact-Base-Rate Contradiction Audit ([`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json))**: Synthetic poison excludes all known edges in `train | valid | test`. HPR wins **AUROC across all 6/6 settings** (`KINSHIP 10%/20%`: **`0.9045 / 0.8822`** vs Degree `0.446 / 0.463` & CA3-Excl `0.736 / 0.619`, `6.00×` P@K enrichment, pruning boosts poisoned MRR `0.7312 → 0.7816`; `WN18RR 10%/20%`: **`0.6927 / 0.6647`** vs `0.582 / 0.622`; `FB15K-237 10%/20%`: **`0.7812 / 0.7426`** vs `0.685 / 0.639`).

---

## 5. Pure Coupled Local Neural Dynamics (`HPRFaithfulDynamics`, `Colab T4`)

Implemented in [`NSR/hpr/faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py) and verified on T4 ([`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json)): replaces `qr`/`eigh`/`svd`, `cholesky`/`inv`/`solve`, Python `dict` beam search, and static linear readout with:
1. **Oversampled Local Oja Grid + Local Recurrent Mode Selection**: `‖VᵀV − I‖ = 1.20e-7`, adversarial orthogonal-to-all-ones scaling `ortho_err = 1.20e-7`, `KINSHIP(d=102)` Grid Gram `r = 0.9967` / SR `r = 0.9966`, gapped strict-truncation `N=120, d=12` vs `eigh`: `r = 1.000000`, `n_steps = 128` SR series (`<0.003%` truncation).
2. **Offline = Online Single-Pass Local `float64` FORCE-RLS**: offline `max_diff_T = 0.00e+00`, online `max_diff_T = 2.27e-13` vs `float64` Cholesky.
3. **GPU Sparse-Tensor SWR Waves**: `100.0%` on `D_6 L=2..10`, strict non-backtracking, and `B=1 vs B=16` batch-size invariance (`1.31e-6` `NATIONS`, `2.20e-7` `KINSHIP`, **`0.00e+00`** `WN18RR`).
4. **Nonlinear Coupled Cortical–CA1 Cohen–Grossberg Attractor ODE**: $W_{\text{lat}} = \frac{1}{2}(M + M^\top)$, $M = 0.14\,S_{\text{norm}} - \frac{0.08}{K}(\mathbf{1}\mathbf{1}^\top - I)$, monotonic energy descent (`E_CG: 0.00 → -48.16 / -85.58 / -53.44`), non-collinear `CA1-S_norm-only` deviation `2.9%–6.8%` (`WN18RR` post-ODE `0.4637`, `H@10 52.5%`).

> **Honest Interpretation**: `HPRFaithfulDynamics` proves that every linear-algebraic accelerator in `HPRModel` admits a strictly local dynamical counterpart without breaking functional equivalence on small-to-medium KGs. However, (i) the nonlinear attractor ODE is near-neutral on MRR (`-0.0003` to `-0.0013`) rather than an accuracy booster, (ii) serial single-pass FORCE-RLS is `6.8–8.9×` slower to train (`13.6–43.9 s`), and (iii) finite-step `H_sub^4`+Oja can exhibit residual subspace error on tightly clustered spectra without explicit convergence stopping. Thus `HPRModel` (with Closed-Loop Map-Guided SWR + CLS Hierarchical 3-Factor Local PC) is the flagship engine, while `HPRFaithfulDynamics` serves as the pure-locality biological realizability proof.

---

## 6. Remaining Honest Limitations & Scope Boundaries

1. **Ultra-Small Dense Graphs (`NATIONS`, $N=14$)**: HPR (`0.7776` tail) still trails pure 2-hop NSR (`0.8188`).
2. **Static Transductive WordNet (`WN18RR`) vs `AnyBURL-60s`**: On static `WN18RR` (dominated by exact 1–3 hop lexical symmetry/hypernym patterns), `AnyBURL-60s` (`0.5164` Mean, `52,020` rules) leads HPR (`0.4523` Mean in `3.5 s`); similarly, `AnyBURL-60s` leads static transductive `FB15K-237` (`0.3201` vs `0.2896`), whereas HPR beats `AnyBURL-10s` transductive and **`AnyBURL-Frozen-60s` inductive** on `FB15K-237`, crushes `AnyBURL` on `KINSHIP`, and supports sub-millisecond streaming + arbitrary-depth composition + contradiction auditing.
3. **High-Throughput Continuous-Drift Refresh**: Under heavy `+20%` graph growth, online $O(1)$ writes preserve exact $T_r$ for fixed $\Phi_{\text{grid}}$, but a periodic `0.05–0.24 s` grid-only background refresh (or `1.1–3.8 s` full sleep consolidation) is still required to eliminate `+0.0174` spectral basis drift on sparse KGs like `WN18RR`.
4. **Friston Uncertainty Gating & Nonlinear ODE**: Neither heuristic post-hoc uncertainty gating nor the nonlinear Cohen–Grossberg attractor ODE adds statistically significant MRR over `HPR CLS-PC`; HPR's verified algorithmic gains come specifically from **Closed-Loop Map-Guided SWR**, **CLS Episodic-Replay Hierarchical 3-Factor PC**, **Dual-Stream Complementary Representations**, and **Zero-Retraining Inductive Nyström + Role Transfer**.

---

## 7. Reproducibility & File Index

All code and JSON artifacts live inside [`NSR/hpr/`](../NSR/hpr/) and [`NSR/Results/`](../NSR/Results/):
- **Core Modules**: [`config.py`](../NSR/hpr/config.py), [`ca3_memory.py`](../NSR/hpr/ca3_memory.py), [`ca1_ec_map.py`](../NSR/hpr/ca1_ec_map.py), [`pfc_bg_ripple.py`](../NSR/hpr/pfc_bg_ripple.py), [`pc_cortex.py`](../NSR/hpr/pc_cortex.py), [`model.py`](../NSR/hpr/model.py), [`faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py)
- **CCF-A Benchmark Suites**: [`verify_hpr.py`](../NSR/hpr/verify_hpr.py), [`bench_map_guided_swr.py`](../NSR/hpr/bench_map_guided_swr.py), [`bench_ccf_a_rigor.py`](../NSR/hpr/bench_ccf_a_rigor.py), [`bench_anyburl.py`](../NSR/hpr/bench_anyburl.py), [`bench_streaming_detour.py`](../NSR/hpr/bench_streaming_detour.py), [`bench_long_horizon.py`](../NSR/hpr/bench_long_horizon.py), [`bench_inductive.py`](../NSR/hpr/bench_inductive.py), [`bench_standard_kgs.py`](../NSR/hpr/bench_standard_kgs.py), [`verify_faithful_dynamics.py`](../NSR/hpr/verify_faithful_dynamics.py)
- **Interactive Web/SVG Architecture Diagram**: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)
- **Verified Result JSONs**: [`hpr_verify.json`](../NSR/Results/hpr_verify.json), [`hpr_bench_map_guided_swr.json`](../NSR/Results/hpr_bench_map_guided_swr.json), [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json), [`hpr_bench_anyburl.json`](../NSR/Results/hpr_bench_anyburl.json), [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json), [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json), [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json), [`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json)
- **Preserved Pre-Audit v1 Snapshot**: Git tag `archive/hpr-v1-1d1fc24` (`1d1fc24`)
