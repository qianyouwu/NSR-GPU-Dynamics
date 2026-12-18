# HPR: Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner

> **Branch**: `feat/hpr-predictive-map` (pre-audit v1 snapshot preserved at tag `archive/hpr-v1-1d1fc24`)  
> **Codebase**: [`NSR/hpr/`](../NSR/hpr/) (100% pure PyTorch GPU + NumPy, zero arch-locked `.so` binaries, **zero backpropagation**)  
> **Artifact Provenance**:
> - **Colab NVIDIA L4 (`24 GB VRAM`, code commits `56d7514` / `222dcc1`, identical library code)**: [`hpr_verify.json`](../NSR/Results/hpr_verify.json), [`hpr_bench_map_guided_swr.json`](../NSR/Results/hpr_bench_map_guided_swr.json), [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json), [`hpr_bench_anyburl.json`](../NSR/Results/hpr_bench_anyburl.json), [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json)
> - **Colab Tesla T4 (`15 GB VRAM`, commit `557c6dd`)**: [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json), [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json), [`hpr_bench_std5.json`](../NSR/Results/hpr_bench_std5.json), [`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json)
> - **Prior Repo Baselines (Explicitly Footnoted)**: Large-KG HPR snapshots (`6647f6a`: [`hpr_bench_{codexl,db100k,hetionet}.json`](../NSR/Results/)); Pure Dynamic NSR baselines ([`NSR/Results/large_kgs_dynamic.json`](../NSR/Results/large_kgs_dynamic.json), [`docs/dynamic-nsr-progress-report.md`](dynamic-nsr-progress-report.md)); latest CUDA incremental NSR (`6.58–6.73 ms` on RTX 3060, `docs/streaming-gpu-incremental-report.md` on `main`); prior pre-GPU-incremental HPR cold latencies (`557c6dd`).  
> **Interactive Coupled-Dynamics Diagram**: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)

---

## 1. Executive Summary: From Dual-Stream Parallelism to Closed-Loop Cognitive-Map-Guided Symbolic Search

The original **Neural Structural Reasoner (NSR)** showed that purely local, backpropagation-free neural circuits (`E–R–Z` associative memory + Hebbian `W_RR` + compositional `C`-layer) can perform interpretable symbolic reasoning on knowledge graphs. Deploying NSR on real-world, evolving, incomplete KGs exposed **five structural bottlenecks**:

1. **The $O(K^L)$ Compositional Depth Wall**: Mining explicit $L$-hop rule tables scales exponentially in relation count $K = 2M$. Even with frozen rules evaluated fairly on unseen support graphs, NSR hits `1.0000` at $L=2$ and collapses to random chance ($\text{MRR} \approx 0.0001\text{--}0.0026$) at $L \ge 3$.
2. **The Discrete Coverage Wall on Incomplete Real KGs**: In our Part A evaluation (`hpr_bench_ccf_a_rigor.json`), `34.04%` (`YAGO3-10`), `35.91%` (`FB15K-237`), and `55.78%` (`WN18RR`) of official test queries have *zero* connecting 1–3 hop discrete paths (and prior large-KG evaluations on `CoDEx-L`/`DB100K`/`Hetionet` show `61%–78%` unreachable fractions for pure discrete NSR).
3. **Rule-Table Maintenance & Cold-Query Serving Latency**: Earlier Python-indexed `NSR_Dynamic_Streaming` required hundreds of milliseconds per update, while the repository's latest CUDA incremental NSR (`nsr_streaming_kernels.cu`, RTX 3060, `docs/streaming-gpu-incremental-report.md` on `main`) maintains bit-exact 2-hop rule counts in `6.58–6.73 ms/update` (`0.21–0.65 s` init). Our earlier HPR (`557c6dd`) achieved `0.62–0.84 ms` writes but suffered a `22.0–3,561.6 ms` cold-query cliff due to full Python-sort GPU CSR rebuilding.
4. **Weak Inductive Unseen-Entity Generalization**: Static KGE models cannot score unseen entities without retraining, and `NSR Fair Frozen-Rules` collapses on sparse inductive graphs (`0.0504 ± 0.0082` across 5 splits on `WN18RR`, `0.0357 ± 0.0340` on 5-split `WN18RR-Disjoint`).
5. **No Native Contradiction / Hallucination Auditing**: Purely excitatory path counting lacks an inhibitory prediction-error signal to flag corrupted facts.

To address all five bottlenecks under a **single backpropagation-free architecture**—and specifically to move beyond "two independent experts fused post-hoc at readout"—we developed **HPR (Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner)** with **four empirically validated contributions**:

1. **Closed-Loop Cognitive-Map-Guided Discrete Search (§4.2)**: HPR feeds **unsupervised local SR potentials** (for multi-hop relation inference) and **1- & 2-step Entorhinal Velocity Path-Integration Consistency + CA1 SR goal proximity** (for real-KG tail prediction) *directly inside* the discrete Sharp-Wave Ripple (SWR) frontier expansion loop, paired with a **strictly blind observable semigroup-boundary cut scheduler** (zero peeking at true tail, relation, or hop count). On a `31,450`-node branching/cyclic permuted $D_6$ graph under identical per-step beams and equal hard total-node caps (`22/42/82/162`), **empirically measured** `Continuous-Map-Only` gets `7.5%`, `Blind SWR` gets `4.5% / 16.5% / 45.0%`, and **empirically measured `Post-Hoc Static Ensemble (Blind + Continuous Map)`** gets `12.0% / 23.0% / 50.0%`—whereas **Closed-Loop Map-Guided SWR reaches `100.0%` (`+88.0% / +77.0% / +50.0%` vs measured Post-Hoc, `p = 0.0000`)**, expanding *fewer* total nodes at `beam=2` (`17.5n`, `100.0%`) than Blind expands at `beam=4` (`24.2n`, `16.5%`). On **real large-scale KGs evaluating pure discrete output only** (zero continuous score added at readout), map guidance significantly beats *both* Blind and Degree-Guided SWR on `FB15K-237` across all 4 beams (`4..32`, up to `+0.01012` MRR and `+3.32%` target discovery, `p = 0.0000`), on `WN18RR` at `beam=4` (`p = 0.0000` vs Blind, `p = 0.048` vs Degree), and on `YAGO3-10` at `beam=4` (`p = 0.027` vs Blind, `p = 0.0000` vs Degree).
2. **CLS Episodic-Replay Divisive-Normalized Hierarchical 3-Factor Local PC (§4.3)**: Replacing naive in-sample pairwise-sigmoid weights with **Complementary Learning Systems (CLS) 85/15 out-of-fold episodic replay + PV-interneuron lateral softmax divisive normalization + Empirical-Bayes shrinkage** (zero backprop, strict Dale's Law) delivers a **12-for-12 (`p = 0.0000`) sweep** across `KINSHIP`, `WN18RR`, `FB15K-237`, and `YAGO3-10` against **100% symmetric sibling-masked 80/20 OOF ListNet baselines**, simultaneously beating `RelFreq`, OOF `Discrete-Only`, OOF `Continuous-Only`, `Fixed Prior` (`+0.0134` to `+0.0464`), **and** `Global Linear Ranker OOF` (`+0.0037` to `+0.0108`).
3. **5-Split Inductive Confidence Intervals & Official `AnyBURL-23-1x` Comparison (§4.4–4.5)**: Across 5 independent holdout splits (`seeds 42..46`, holding out `20%` of degree $\ge 2$ eligible entities; exact Student-$t_{0.975, 4} = 2.7764$ 95% CIs), HPR retains **`93.35%–97.00%`** of full-retrain Oracle MRR in `0.015–0.685 s` (`KINSHIP 0.8658 ± 0.0073`, `WN18RR 0.4940 ± 0.0082`, `FB15K-237 0.3513 ± 0.0232`), and achieves `0.7407 ± 0.0263` (`KINSHIP-Disjoint`) and `0.1049 ± 0.0261` (`WN18RR-Disjoint`, `2.94×` NSR-Fair, strictly resized with zero phantom entities). Against official **`AnyBURL-23-1x.jar` (8 threads)** with exact 2,000-resample paired bootstrap tests: HPR beats `AnyBURL-10s` on `KINSHIP` (`+0.1969` transductive, `+0.2052` inductive, `p = 0.0000`) and `FB15K-237` (`+0.0338` transductive, `+0.0560` inductive, `p = 0.0000`); on `FB15K-237` zero-retrain inductive (`7,669` queries), HPR (`0.74 s` projection) **statistically ties `AnyBURL-Frozen-60s` (`820K` rules, `39.17 s` apply) on Mean (`0.2796` vs `0.2791`, `p = 0.802`) while significantly beating it on Tail (`0.3751` vs `0.3570`, `+0.0181`, `p = 0.0000`)**; while honestly trailing `AnyBURL-60s` on transductive `FB15K-237` (`0.2896` vs `0.3211`) and `WN18RR` (`0.4523` vs `0.5154`).
4. **GPU-Incremental Bit-Exact CA3 Sync (`177×` Cold-Query Speedup on 1.8M Edges) & Pure Coupled Dynamics (§4.6, §5)**: Applying pending inserts/deletes directly on GPU passes **full 8-tensor bit-exact parity** (`d_triples_ext`, 4 CSR tensors, 3 pair-index tensors all `torch.equal == True`, `diff_1hop = 0.00e+00` over all `1,074` test queries, `diff_ripple = 5.72e-6` float32 ULP over the first `256` test queries with an independent `m_ref.pfc_bg`). After a real uncancelled `stream_insert` (`0.68 ms`), cold first-query `B=1` GPU latency on **`Hetionet` (`1.80M` edges)** drops from `3,561.6 ms` (`557c6dd`) down to **`20.1 ms`** (`177×` faster), with `6.16 ms` warm `B=1` and `0.25 ms/query` warm `B=64`.

### Headline Verified Results Summary

| Capability / Benchmark | Strongest Fair Baseline | **HPR (This Work)** | Statistical Proof / Scope |
|---|---|---|---|
| **Closed-Loop Map-Guided SWR (`31.4K`-node Branching $D_6$, `beam=2/4/8`)** | Blind: `4.5% / 16.5% / 45.0%` · **Measured Post-Hoc Ensemble**: **`12.0% / 23.0% / 50.0%`** · Cont-Only: `7.5%` | **`100.0% / 100.0% / 100.0%`** (`17.5n / 33.5n / 62.8n`, caps `22/42/82`) | **`+88.0% / +77.0% / +50.0%` vs measured Post-Hoc (`p=0.0000`)**; `beam=2` uses fewer nodes (`17.5n`) than Blind `beam=4` (`24.2n`, `16.5%`) |
| **Strictly Blind Cut Selection (`Kinship 1,600q` / `D_6 400q`, cap `64`)** | `balanced`: `59.88%` (`11.5n`) · `multi_cut` (all 3 cuts): `82.69%` (`28.6n`) / `100%` (`51.9n`) | **`blind_adaptive`** *(early-stop enabled)*: **`81.12%` (`8.8n`)** / **`100.0%` (`6.5n`)** | **`+21.25%` vs `balanced` (`p=0.0000`)**; ties `multi_cut` (`p=0.164`) at **`3.25×`–`8.0×` fewer nodes** (`906` gap triggers) |
| **Real-KG Budgeted Pure Discrete SWR (`2,500` Subsampled Test Q)** | `FB15K-237` `b=4/8/16/32` Blind: `0.2511 / 0.2673 / 0.2791 / 0.2885` | **`0.2612 / 0.2740 / 0.2864 / 0.2923`** (`Cov +3.32% @ b=4`) | Pure discrete output only: beats **Blind & Degree** on `FB` (all 4 beams, `p≤0.026`), `WN` (`b=4`, `p≤0.048`), `YAGO` (`b=4`, `p≤0.027`) |
| **Symmetric 80/20 OOF Baselines (Bidir Mean H+T: `KIN / WN / FB / YAGO`)** | Fixed: `0.8233 / 0.4369 / 0.2762 / 0.4602` · **Global Linear OOF**: `0.8594 / 0.4415 / 0.2860 / 0.4878` | **HPR CLS-PC**: **`0.8697 / 0.4523 / 0.2896 / 0.4960`** | **12-for-12 (`p=0.0000`) sweep** over Best Single OOF, Fixed Prior, **and** Global Linear OOF! |
| **Official `AnyBURL-23-1x` (`8` Threads, Exact Paired Bootstrap)** | Trans: `KIN 0.6734`, `FB-10s 0.2558` (`FB-60s 0.3211`), `WN-60s 0.5154` · Ind `FB-60s`: `Mean 0.2791 / Tail 0.3570` | Trans: **`KIN 0.8703`**, `FB(9.8s) 0.2896`, `WN(3.5s) 0.4523` · Ind `FB(0.74s)`: **`Mean 0.2796 / Tail 0.3751`** | Beats `AB-10s` on `KIN` & `FB` (`p=0.0000`); on Ind `FB`, **ties `AB-60s` Mean (`p=0.802`) & beats Tail (`+0.0181`, `p=0.0000`)**; trails `AB-60s` on `WN` & trans `FB` |
| **5-Split Partial & Disjoint Inductive (`Seeds 42..46`, Exact `t_4` CIs)** | `NSR-Fair`: `KIN 0.4577`, `WN 0.0504`, `FB 0.2066`; Disjoint `0.5540 / 0.0357` | **`0.8658±0.0073`**, **`0.4940±0.0082`**, **`0.3513±0.0232`**; Disjoint **`0.7407±0.0263 / 0.1049±0.0261`** | **`93.35%–97.00%` Oracle retention** in `0.015–0.685 s`, zero retraining, zero phantom entities |
| **GPU-Incremental 7-KG Streaming (`FB / CoDEx-L / YAGO / Hetionet 1.8M`)** | Prior HPR Cold (`557c6dd`): `620.3 / 848.3 / 1,838.8 / 3,561.6 ms` · CUDA NSR*: `6.58 / 6.62 / — / 6.73 ms` | Write: **`0.68 ms`** · **New Cold `B=1`: `16.7 / 37.9 / 19.7 / 20.1 ms`** · Warm `B=64`: **`0.25–0.33 ms/q`** | Full 8-tensor CA3 parity (`ext=csr=pair=True`, `diff_1hop=0.0`); **`177×` cold speedup** on 1.8M-edge `Hetionet` |
| **Exact-Base-Rate Contradiction Audit (+10% / +20% Added to Clean)** | 10% Deg/Excl: `KIN 0.446/0.736`, `WN 0.582/0.622`, `FB 0.685/0.639` · 20% Deg/Excl: `KIN 0.463/0.619`, `WN 0.585/0.621`, `FB 0.680/0.626` | 10%/20%: **`KIN 0.9045/0.8822`**, **`WN 0.6927/0.6647`**, **`FB 0.7812/0.7426`** | Wins AUROC across all 6/6 settings; pruning boosts poisoned `KINSHIP` `+0.0504` |

---

## 2. Biological Grounding & Closed-Loop Four-Region Architecture

HPR unifies two tightly coupled neural streams across four hippocampal–cortical circuits—with **closed-loop guidance** from the continuous cognitive map directly inside discrete symbolic replay:

- **CA3 Dynamic Sparse Associative Memory (`ca3_memory.py`)**: $O(1)$ episodic writes, Relation-IDF salience, excitatory $W_{RR}^+$ & 3-law anti-Hebbian $W_{RR}^-$, and **GPU-incremental CSR synchronization** applying disjoint `_pending_ins` / `_pending_dels` deltas directly on GPU.
- **CA1–EC Multi-Scale Predictive Cognitive Map (`ca1_ec_map.py`)**: Dorsal→Ventral multi-scale **Successor Representation** $\Phi_{\text{sr}}$ ($\gamma \in \{0.35, 0.72, 0.92\}$; Stachenfeld et al., *Nat. Neurosci.* 2017), Entorhinal **Grid Modes** $\Phi_{\text{grid}}$ with `float64` **Velocity Operators** $T_r$ + exact $O(d^2)$ Sherman–Morrison updates, and **Entity-ID-Invariant CA1 Role Fields** $\Psi_{\text{role}}$ with 2-sweep vectorized GPU Nyström projection (strictly resizing `N_new = new_num_entities` on disjoint graphs).
- **PFC–Basal Ganglia Closed-Loop Map-Guided SWR Planner (`pfc_bg_ripple.py`)**: Compact $O(K^2)$ dual-symmetrized binary relational algebra $\mathcal{C}(r_1, r_2 \to r_3)$ + Striatal Go/NoGo backward goal gate + **Closed-Loop CA1–EC Map-Guided Beam Expansion** (`alpha_ec = 4.0`, `alpha_sr = 2.0`) + **Strictly Blind Observable Semigroup-Boundary Cut Scheduler**.
- **Predictive-Coding Neocortex (`pc_cortex.py`)**: Combines all 7 channels (`c_wrr, c_rip2, c_rip3+, c_grid, c_sr, c_role, c_inh`) via Carandini–Heeger divisive normalization and **CLS 85/15 Out-of-Fold Episodic-Replay Divisive-Normalized Hierarchical 3-Factor Local Plasticity** (PV-interneuron lateral softmax + Empirical-Bayes shrinkage $\tau_{\text{EB}} = 25$ + strict Dale's Law, zero backpropagation).

```mermaid
flowchart TB
    subgraph S1["1. CA3 Episodic Memory (ca3_memory.py)"]
        CA3_MEM["O(1) Episodic Store + GPU-Incremental Sync<br/>Write 0.68 ms | Cold B=1: 16.4–37.9 ms (8-tensor exact)"]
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
        SWR["Closed-Loop Map-Guided SWR Search<br/>Real KG: w_path*(1 + a_ec*EC_align + a_sr*SR_prox)<br/>Multi-Hop: s_path * exp(beta * SR_local)"]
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
    VEL -. "Closed-Loop EC 1-/2-Step Foresight" .-> SWR
    SR -. "Closed-Loop CA1 SR Goal Guidance" .-> SWR
    WRR_POS --> CH
    WRR_NEG --> CH
    SWR --> CH
    VEL --> CH
    SR --> CH
    ROLE --> CH
```

---

## 3. Core Algorithmic Mechanisms (Aligned Verbatim with Code)

### 3.1 Closed-Loop Cognitive-Map-Guided Discrete Search (`NSR/hpr/pfc_bg_ripple.py`)
1. **Multi-Hop Relation Inference (`query_relation_ripple_guided`, Exp 1A)**:
   - Candidate frontier nodes $x$ are ranked by observed discrete path weight modulated exponentially by unsupervised SR proximity to the opposite endpoint:
     $$\text{prio}_{\text{rel}}(x) = s_{\text{path}}(x)\cdot \exp\!\big(\beta_{\text{SR}}\cdot \text{sim}_{\text{SR}}(x, \text{goal})\big)$$
     (where in Exp 1A on disconnected test worlds, $\text{sim}_{\text{SR}}$ is computed by 12-step unweighted lazy random-walk diffusion on unlabeled CA3 topology—distinct from global top-$d$ relation-IDF $\Phi_{\text{sr}}$, and using zero relation labels or answers).
   - **Strictly Blind Adaptive Cut Scheduler (`cut_mode="blind_adaptive"`, Exp 1B)**: Uses fixed `max_hops = 10` (no hop-count peeking) and monitors only observable proof quality: direct arrival at $t$ or $h$, or midpoint collision with learned binary rule confidence $\ge 0.80$ and top-1/top-2 ratio $> 1.35$ (with early stopping upon confident proof). When forward and reverse waves physically intersect without a confident midpoint rule (an observable **semigroup boundary**), HPR triggers corridor-focused unidirectional retraction within the same `total_expansion_budget = 64`.
2. **Real-KG Budgeted Tail Prediction (`score_tail_ripple_batch_gpu`, Exp 1C)**:
   - Under a strict intermediate expansion cap `beam_step1`, *all* modes (`blind`, `degree`, `map_guided`) filter strictly to live expandable `(x, r_next)` transitions before capping.
   - `map_guided` starts from the exact `blind` base weight $w_{\text{path}}$ and multiplies by 1-step (Depth-2) or 2-step (Depth-3) **Entorhinal Velocity Path-Integration Consistency** plus **CA1 SR goal-region proximity** ($\bar{\mathbf{s}}_q$ computed strictly from the model's own continuous prior top-16 entities, with `alpha_ec = 4.0`, `alpha_sr = 2.0`):
     $$\text{EC\_align}(x, r_2 [, r_3]) = \max\!\Big(0,\; \cos\!\big(\widehat{\Phi_{\text{grid}}[x]\,T_{r_2}\,[T_{r_3}]},\; \widehat{\Phi_{\text{grid}}[h]\,T_{r_q}}\big)\Big)$$
     $$\text{prio}_{\text{map}}(x, r_2 [, r_3]) = w_{\text{path}}\cdot\Big(1 + \alpha_{\text{ec}}\,\text{EC\_align} + \alpha_{\text{sr}}\,\max(0, \Phi_{\text{sr}}[x]\cdot \bar{\mathbf{s}}_q)\Big)$$

### 3.2 CLS Episodic-Replay Divisive-Normalized Hierarchical 3-Factor PC (`pc_cortex.py`, `model.py`)
For all graphs with $\ge 500$ training triples (i.e., every real KG benchmark; tiny unit graphs $<500$ fall back to Hat-LOO on `c_grid`/`c_role` + Depth-2/3 `exclude_direct_t`, where `c_wrr` is not LOO-corrected), `HPRModel.fit()` runs **Complementary Learning Systems (CLS) 85/15 Out-of-Fold Episodic Replay** strictly inside `train`:

1. **85/15 Episodic Replay Split**: An 85% `train_core` builds the core cortical map (`CA3`, $\Phi_{\text{grid}}$, $\Phi_{\text{sr}}$, $\Psi_{\text{role}}$, $T_r$, $W_{RR}^\pm$, $\mathcal{C}$); the 15% `episodic_replay` buffer is scored strictly **out-of-fold** (`t_loo_batch=None`) using an unbiased negative pool (`8` active hard competitors + `48` uniform random attractors, masking all known `train_core` and sibling `episodic_replay` truths). *(Note: in Part A §4.3, baselines use an 80/20 OOF split with identical symmetric `train_base + train_meta` sibling masking; HPR uses its built-in 85/15 CLS split.)*
2. **PV-Interneuron Lateral Softmax + Empirical-Bayes Hierarchy (ZERO Backprop, Strict Dale's Law)**:
   - **Phase 1 (Global Cortical Baseline $\bar{\mathbf{w}}$)**: Somatic competition $p_k = \frac{\exp(V_k)}{\exp(V^+) + \sum_j m_j \exp(V_j^-)}$ drives strictly local 3-factor updates $\Delta \bar{w}_i \propto \frac{1}{n_{\text{valid}}}\sum_s ((1-p_s^+) f_i(t_s^+) - \sum_k p_{s,k}^- f_i(t_{s,k}^-)) - \lambda_g (\bar{w}_i - w_i^{\text{prior}})$.
   - **Phase 2 (Per-Relation Specialization $W_r$)**: Initialized at $\bar{\mathbf{w}}$, each relation updates via $\Delta W_{r,i} \propto \frac{\sum_{s: r_s = r} \text{drive}_{s,i}}{n_r + 25} - \lambda_r (W_{r,i} - \bar{w}_i)$ under Dale's Law ($W_{r,0:6} \in [0, 8]$, $W_{r,6} \in [-8, 0]$).
3. Full-train `CA3`, `CA1–EC`, and `PFC–BG` are built on 100% of `train` keeping the OOF-calibrated $W_{\text{pc}}$.

### 3.3 GPU-Incremental Zero-Python-Sort CA3 Sync (`ca3_memory.py`)
`CA3AssociativeMemory` tracks disjoint `_pending_ins` / `_pending_dels` sets and applies deltas directly to the GPU base tensor `_d_fwd_base`, invalidating `_d_z_keys_cache` and lazily deferring pair-index sorting (`need_pair_index=False`) unless `learn_local_wrr`/`learn_binary_algebra` requests it.

---

## 4. Experimental Results

### 4.1 Mathematical & Functional Verification Suite (`Colab L4`, [`hpr_verify.json`](../NSR/Results/hpr_verify.json) & [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json) Part C)

| Invariant | Verified Metric (L4 CUDA, `56d7514` / `222dcc1`) | Threshold | Status |
|---|---|---:|:---:|
| 1. Exact $O(d^2)$ `float64` Sherman–Morrison Streaming (25 inserts + 12 deletes, fixed $\Phi_{\text{grid}}$) | `max_diff_T = 3.58e-7`, `max_diff_Ainv = 2.98e-7` | `< 1e-4` | **PASS** |
| 2. Exact `float64` Target-Column Hat-Matrix LOO `c_grid` (30 edges vs brute-force ridge LOO) | `max_diff_loo = 1.79e-7` | `< 1e-4` | **PASS** |
| 3. Zero-Shot 10-Hop Recursive Bidirectional SWR (2-hop training only) | Exact `ancestor` (`top_rel=2`), `hops = 10`, `bidirectional_swr_collision` | exact | **PASS** |
| 4. Live Tolman Dynamic Detour (`stream_delete` bridge, 0 ms retrain) | `2 hops -> 5 hops`, `edit_ms = 0.8161 ms` | exact | **PASS** |
| 5. Zero-Retraining Inductive Generalization (Partial & Fully-Disjoint) | `Partial MRR = 1.0000`, `Disjoint MRR = 1.0000` | `> 0.95` | **PASS** |
| 6. Native Predictive-Coding Contradiction Audit (`43` bad added to `288` clean = `14.93%` rel., `12.99%` base rate) | **`AUROC = 0.9943`** | `> 0.90` | **PASS** |
| 7. Full 8-Tensor GPU-Incremental CA3 Sync Parity (`1,074` Q 1-hop; first `256` Q ripple on independent `m_ref.pfc_bg`) | `d_triples_ext = csr = pair_index = True`, **`diff_1hop = 0.00e+00`** (`1,074` Q), `diff_ripple = 5.72e-6` *(first `256` Q, f32 ULP)* | exact / `<1e-5` | **PASS** |

---

### 4.2 Core Algorithmic Breakthrough: Closed-Loop Map-Guided SWR & Strictly Blind Cut Selection (`Colab L4`)

Result file: [`hpr_bench_map_guided_swr.json`](../NSR/Results/hpr_bench_map_guided_swr.json) (2,000-resample paired bootstrap 95% CIs and two-sided sign-tail bootstrap $p$-values: $2\min(\Pr(\text{boot}\le 0), \Pr(\text{boot}\ge 0))$).

#### Exp 1A: Hard Branching/Cyclic Permuted $D_6$ (`N = 31,450`, `200` Queries at $L \in \{4,6,8,10\}$, Branching Factor `4` + Cycles)
Binary algebra trained strictly on 2-hop triangles; unsupervised 12-step unweighted undirected SR diffusion computed purely on unlabeled CA3 topology (`2.284 ms/query`, zero relation labels/answers). All search policies share **identical per-step `beam_entities` AND identical hard `total_expansion_budget` caps (`22/42/82/162`)**. Both `Continuous-Map-Only (CA1-EC Grid+Role)` (**`7.50%`**) and `Post-Hoc Static Ensemble (sc_blind + 0.25 * sc_cont)` are **genuinely measured on every query**.

| Beam (`Cap`) | Blind SWR (`Mean Nodes`) | Degree (`Nodes`) | **Measured Post-Hoc Ensemble** *(Blind + 0.25·Map)* | **Closed-Loop Map-Guided SWR (`Nodes`)** | Map-Guided by Len (`4/6/8/10`) | Paired Bootstrap vs **Measured Post-Hoc** (95% CI, $p$) | Paired Bootstrap vs **Blind** (95% CI, $p$) |
|---:|---:|---:|---:|---:|---|---:|---:|
| `2` (`22`) | `4.5%` (`12.2n`) | `0.0%` (`11.1n`) | **`12.0%`** | **`100.0%`** (`17.5n`) | `100/100/100/100%` | **`+88.0%`** `[+83.5, +92.0]` (`p=0.0000`) | **`+95.5%`** `[+92.5, +98.0]` (`p=0.0000`) |
| `4` (`42`) | `16.5%` (`24.2n`) | `0.0%` (`20.5n`) | **`23.0%`** | **`100.0%`** (`33.5n`) | `100/100/100/100%` | **`+77.0%`** `[+71.0, +83.0]` (`p=0.0000`) | **`+83.5%`** `[+78.0, +88.5]` (`p=0.0000`) |
| `8` (`82`) | `45.0%` (`50.3n`) | `25.0%` (`39.3n`) | **`50.0%`** | **`100.0%`** (`62.8n`) | `100/100/100/100%` | **`+50.0%`** `[+43.0, +56.5]` (`p=0.0000`) | **`+55.0%`** `[+48.0, +61.5]` (`p=0.0000`) |
| `16` (`162`) | `98.0%` (`96.3n`) | `37.5%` (`81.3n`) | **`98.0%`** | **`100.0%`** (`97.1n`) | `100/100/100/100%` | **`+2.0%`** `[+0.5, +4.0]` (`p=0.0410`) | **`+2.0%`** `[+0.5, +4.0]` (`p=0.0410`) |

> **Total-Compute Dominance**: Even though `Map-Guided` expands slightly more nodes than `Blind` *within* the same beam (because it stays on the longer true chain instead of hitting dead-end distractor leaves), **comparing at matched/lower total expansions is even more stark**: `Map-Guided (beam=2)` expands only **`17.5` nodes** to achieve **`100.0%`**, whereas `Blind (beam=4)` expands **`24.2` nodes** (`1.38×` more) for only `16.5%` (`Post-Hoc 23.0%`) and `Blind (beam=8)` expands **`50.3` nodes** (`2.87×` more) for only `45.0%` (`Post-Hoc 50.0%`)!

#### Exp 1B: Strictly Blind Cut Selection (Zero Peeking at True Tail, Relation, or Hop Count)
Evaluated on **`1,600` Kinship queries** (`200/length`, $L=3..10$) and **`400` Permuted Exact-2-Decoy $D_6$ queries** (`50/length`, $L=3..10$) with fixed `max_hops = 10` and `total_expansion_budget = 64`:

| Cut Policy (Strictly Blind) | Kinship Overall (`1,600q`) | Kinship `L=7..10` | Kinship Mean Nodes | $D_6$ Overall (`400q`) | $D_6$ Mean Nodes | Notes |
|---|---:|---:|---:|---:|---:|---|
| `balanced` (`L/2 + L/2`) | `59.88%` | `26.00%` | `11.5` | `100.00%` | `17.0` | Fails at Kinship semigroup boundary ($L\ge7$) |
| `9+1` (fixed asymmetric) | `74.62%` | `64.62%` | `9.0` | `100.00%` | `19.6` | Fixed asymmetry hurts $L=3$ (`72.5%`) & $D_6$ cost |
| `forward` (pure left-fold) | `74.62%` | `64.62%` | `8.2` | `100.00%` | `19.2` | Same asymmetry weakness |
| `reverse` (pure right-fold) | `96.31%` | `100.00%` | `8.2` | `100.00%` | `6.5` | Domain-lucky direction (unknown blindly a priori) |
| `multi_cut` (all 3 cuts, max-merge) | `82.69%` | `71.62%` | **`28.6`** | `100.00%` | **`51.9`** | Runs all 3 sub-searches without early stop |
| **`blind_adaptive` (Ours)** | **`81.12%`** | **`69.12%`** | **`8.8`** | **`100.00%`** | **`6.5`** | **`+21.25%` vs `balanced` (`p=0.0000`)**; ties `multi_cut` (`p=0.164`) using **`3.25×`–`8.0×` fewer nodes** *(with early-stopping enabled; `906` observable gap triggers)* |

#### Exp 1C: Real Large-Scale KGs — Budgeted Map-Guided SWR (**Pure Discrete Output Only!**)
Evaluates **strictly the pure discrete ripple score (`[1, 1, 1, 0, 0, 0, 1]`)** on `2,500` randomly subsampled official test queries per KG with **ZERO continuous score added at readout** (`alpha_ec = 4.0`, `alpha_sr = 2.0`):

| Dataset (`n_eval` subsampled) | `beam_step1` | Blind SWR MRR (Cov) | Degree SWR MRR | **Map-Guided SWR MRR (Cov)** | $\Delta$ vs Blind ($p$-value) | $\Delta$ vs Degree ($p$-value) |
|---|---:|---:|---:|---:|---:|---:|
| **`FB15K-237`** (`2,500`) | `4` | `0.2511` (`37.96%`) | `0.2354` | **`0.2612`** (**`41.28%`**) | **`+0.01012` (`p=0.0000`)** | **`+0.02584` (`p=0.0000`)** |
| **`FB15K-237`** (`2,500`) | `8` | `0.2673` (`43.76%`) | `0.2520` | **`0.2740`** (**`46.08%`**) | **`+0.00665` (`p=0.0020`)** | **`+0.02192` (`p=0.0000`)** |
| **`FB15K-237`** (`2,500`) | `16` | `0.2791` (`48.92%`) | `0.2665` | **`0.2864`** (**`50.80%`**) | **`+0.00727` (`p=0.0040`)** | **`+0.01995` (`p=0.0000`)** |
| **`FB15K-237`** (`2,500`) | `32` | `0.2885` (`53.20%`) | `0.2797` | **`0.2923`** (**`54.16%`**) | **`+0.00378` (`p=0.0260`)** | **`+0.01260` (`p=0.0000`)** |
| **`WN18RR`** (`2,500`) | `4` | `0.0618` (`10.60%`) | `0.0626` | **`0.0651`** (`10.68%`) | **`+0.00332` (`p=0.0000`)** | **`+0.00247` (`p=0.0480`)** |
| **`WN18RR`** (`2,500`) | `8` | `0.0643` (`11.68%`) | `0.0631` | **`0.0655`** (`11.60%`) | `+0.00117` (`p=0.1070`) | **`+0.00235` (`p=0.0000`)** |
| **`WN18RR`** (`2,500`) | `32` | `0.0643` (`12.16%`) | `0.0646` | **`0.0648`** (`12.12%`) | **`+0.00049` (`p=0.0110`)** | `+0.00015` (`p=0.6660`) |
| **`YAGO3-10`** (`2,500`) | `4` | `0.0695` (`11.72%`) | `0.0653` | **`0.0722`** (`12.08%`) | **`+0.00271` (`p=0.0270`)** | **`+0.00686` (`p=0.0000`)** |
| **`YAGO3-10`** (`2,500`) | `8` | **`0.0740`** (`12.56%`) | `0.0710` | `0.0736` (`12.60%`) | `-0.00046` (`p=0.6970`) | **`+0.00259` (`p=0.0150`)** |
| **`YAGO3-10`** (`2,500`) | `16` | `0.0740` (`12.96%`) | `0.0719` | **`0.0741`** (`12.92%`) | `+0.00002` (`p=0.9060`) | **`+0.00217` (`p=0.0040`)** |

*(Honest scope: At tight `beam_step1 = 4`, closed-loop EC+SR guidance significantly beats BOTH Blind and Degree across all 3 real KGs; on high-branching `FB15K-237` the win persists across all 4 beams `4..32`, whereas on low-branching `WN18RR` and `YAGO3-10` wider beams naturally converge to Blind—with a non-significant `-0.00046` tie at `YAGO b=8, p=0.697`.)*

---

### 4.3 Symmetric 80/20 Out-of-Fold Baselines & CLS Hierarchical 3-Factor Local PC (`Colab L4`)

Result file: [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json) (Part A). Every baseline is fit strictly inside `train` via an **80/20 Out-of-Fold split** using an unbiased own-stream hard (`8`) + uniform random (`48`) convex ListNet ranker masking **both `train_base` and `train_meta` sibling truths** (100% symmetric with CLS-PC's 85/15 split; zero valid/test leakage).

| Dataset | RelFreq Prior | Disc-OOF Refit | Cont-OOF Refit | Fixed Prior | Global Linear OOF | **HPR CLS-PC (Ours)** | HPR Gate | **$\Delta$ vs Best Single** | **$\Delta$ vs Fixed Prior** | **$\Delta$ vs Global Lin OOF** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`KINSHIP`** Mean(H+T) | `0.1095` | `0.8595` | `0.0517` | `0.8233` | `0.8594` | **`0.8697`** (`T=0.8817`, `H@10=99.07%`) | `0.8593` | **`+0.0102`** (`p=0.0000`) | **`+0.0464`** (`p=0.0000`) | **`+0.0103`** (`p=0.0000`) |
| **`WN18RR`** Mean(H+T) | `0.0256` | `0.3988` | `0.2673` | `0.4369` | `0.4415` | **`0.4523`** (`T=0.4656`, `H@10=51.32%`) | **`0.4524`** | **`+0.0536`** (`p=0.0000`) | **`+0.0155`** (`p=0.0000`) | **`+0.0108`** (`p=0.0000`) |
| **`FB15K-237`** Mean(H+T) | `0.2334` | `0.2024` | `0.2813` | `0.2762` | `0.2860` | **`0.2896`** (`T=0.3855`, `H@10=44.39%`) | `0.2878` | **`+0.0083`** (`p=0.0000`) | **`+0.0134`** (`p=0.0000`) | **`+0.0037`** (`p=0.0000`) |
| **`YAGO3-10`** Mean(H+T) | `0.0474` | `0.3556` | `0.2180` | `0.4602` | `0.4878` | **`0.4960`** (`T=0.6393`, `H@10=64.03%`) | `0.4955` | **`+0.1404`** (`p=0.0000`) | **`+0.0357`** (`p=0.0000`) | **`+0.0082`** (`p=0.0000`) |

**Detailed Head / Tail / Macro-Rel / Reachable vs Unreachable Breakdown (`HPR CLS-PC`, `hpr_bench_ccf_a_rigor.json`)**:

| Dataset | Tail MRR | Head MRR | Mean(H+T) MRR | Tail Macro-Rel MRR | Bidir H@10 | Discrete-Unreachable % | Reachable Tail MRR | **Unreachable Tail MRR** *(vs Disc-OOF)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` | `0.8817` | `0.8577` | **`0.8697`** | `0.8455` | `99.07%` | `0.19%` | `0.8832` | `0.0509` *(vs `0.0586`)* |
| `WN18RR` | `0.4656` | `0.4391` | **`0.4523`** | `0.4525` | `51.32%` | `55.78%` | `0.9159` | **`0.1085`** *(vs Fixed `0.0711`, Disc `0.0000`)* |
| `FB15K-237` | `0.3855` | `0.1937` | **`0.2896`** | `0.4264` | `44.39%` | `35.91%` | `0.4648` | **`0.2440`** *(vs Disc `0.0001`)* |
| `YAGO3-10` | `0.6393` | `0.3526` | **`0.4960`** | `0.4470` | `64.03%` | `34.04%` | `0.8452` | **`0.2404`** *(vs Disc `0.0000`)* |

*(Note: Friston-style precision gating `HPR Gate` does not improve over `HPR CLS-PC` overall—tying on `WN18RR` `0.4524` and trailing slightly on `KINSHIP`/`FB15K-237`—so standard `HPR CLS-PC` is our default.)*

---

### 4.4 Official `AnyBURL-23-1x.jar` External Symbolic Baseline (`Colab L4`, `8` Threads, Paired Bootstrap)

Result file: [`hpr_bench_anyburl.json`](../NSR/Results/hpr_bench_anyburl.json). Official University of Mannheim `AnyBURL-23-1x.jar` (`WORKER_THREADS = 8`, `TOP_K_OUTPUT = 100`; `Heads:`/`Tails:` line ordering runtime-asserted; `PATH_VALID` supplied for standard AnyBURL Apply filtering; full-entity average-tie ranks agree with AnyBURL's native `0.0`-fallback MRR within `≤ 0.0001`, with `top-100` coverage `69.3%–100%` on tail / `52.2%–100%` on head).

| Setting & Dataset (`n_q`) | **HPR Time** | **HPR Mean (Tail / H@10)** | `AnyBURL-10s` Mean (Tail / Apply / Rules) | `AnyBURL-60s` Mean (Tail / Learn / Apply / Rules) | Exact Paired Bootstrap (HPR − AnyBURL) |
|---|---:|---:|---:|---:|---|
| **Trans `KINSHIP`** (`1,074`) | `1.98 s` fit | **`0.8703`** (`0.8820` / `99.35%`) | `0.6734` (`0.6927` / `24.34 s` / `687K`) | — *(learn wall `13.24 s`)* | vs `AB-10s`: **`+0.1969` Mean (`p=0.0000`)**, **`+0.1893` Tail (`p=0.0000`)** |
| **Trans `FB15K-237`** (`20,438`) | `9.82 s` fit | `0.2896` (`0.3855` / `55.80%`) | `0.2558` (`0.3501` / `61.47 s` / `67K`) | **`0.3211`** (`0.4162` / `64.61 s` / `55.55 s` / `602K`) | vs `AB-10s`: **`+0.0338` (`p=0.0000`)**; vs `AB-60s`: **`-0.0315` (`p=0.0000`)** |
| **Trans `WN18RR`** (`2,924`) | `3.47 s` fit | `0.4523` (`0.4656` / `52.84%`) | `0.5006` (`0.5277` / `4.15 s` / `17K`) | **`0.5154`** (`0.5439` / `63.07 s` / `8.94 s` / `51K`) | vs `AB-10s/60s`: **`-0.0483 / -0.0631` (`p=0.0000`)** *(AB leads WordNet)* |
| **Ind `KINSHIP`** (`379`, `seed=42`) | `0.062 s` proj | **`0.8436`** (`0.8682` / `98.94%`) | `0.6384` (`0.6674` / `10.99 s` / `374K`) | — *(learn wall `12.92 s`)* | vs `AB-10s`: **`+0.2052` Mean (`p=0.0000`)**, **`+0.2008` Tail (`p=0.0000`)** |
| **Ind `FB15K-237`** (`7,669`, `seed=42`) | `0.740 s` proj | **`0.2796`** (**`0.3751`** / `57.10%`) | `0.2236` (`0.2954` / `33.81 s` / `61K`) | `0.2791` (`0.3570` / `64.43 s` / `39.17 s` / `820K`) | vs `AB-10s`: **`+0.0560` (`p=0.0000`)**; vs `AB-60s`: **Mean tie (`+0.0005`, `p=0.802`)**, **Tail win (`+0.0181`, `p=0.0000`)** |
| **Ind `WN18RR`** (`951`, `seed=42`) | `0.320 s` proj | `0.4726` (`0.4891` / `54.15%`) | `0.5148` (`0.5375` / `2.65 s` / `13K`) | **`0.5184`** (`0.5442` / `62.97 s` / `3.81 s` / `33K`) | vs `AB-10s/60s`: **`-0.0422 / -0.0458` (`p=0.0000`)** *(AB leads WordNet)* |

---

### 4.5 5-Split Inductive Generalization Confidence Intervals (`Colab L4`, `Seeds 42..46`, Exact Student-$t_4$ CIs)

Result file: [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json) (Part B). Partial inductive holds out **`20%` of degree $\ge 2$ eligible entities** (`KINSHIP: 20/104 = 19.23%`, `WN18RR: 6,771/40,559 = 16.69%`, `FB15K-237: 2,828/14,505 = 19.50%` of $N$, evaluating strictly on official `test` queries); Disjoint inductive enforces runtime-asserted `0%` entity & `0%` canonical-pair overlap with exact `N_new = n2` resizing (zero phantom entities). All 95% CIs use the exact Student-$t$ critical value **`t_{0.975, 4} = 2.7764`** across the 5 splits.

| Inductive Benchmark (`5 Splits`) | Proj Time (`s`) | **NSR Fair Frozen** (`±std`) | HPR Ripple | HPR Map / Role+SR | HPR Fixed | **HPR Full (`Mean ± Std`, 95% $t_4$ CI)** | Full-Retrain Oracle | **Oracle Retention (`t_4` CI)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Partial `KINSHIP`** (`19.2%` of $N$) | `0.015 ± 0.000` | `0.4577 ± 0.0157` | `0.8683` | `0.1883` | `0.8180` | **`0.8658 ± 0.0073`** (`±0.0090`) | `0.8927 ± 0.0138` | **`97.00 ± 1.07%`** (`±1.32%`) |
| **Partial `WN18RR`** (`16.7%` of $N$) | `0.119 ± 0.002` | `0.0504 ± 0.0082` | `0.4501` | `0.2115` | `0.4871` | **`0.4940 ± 0.0082`** (`±0.0102`) | `0.5095 ± 0.0074` | **`96.96 ± 0.83%`** (`±1.03%`) |
| **Partial `FB15K-237`** (`19.5%` of $N$) | `0.685 ± 0.020` | `0.2066 ± 0.0220` | `0.2506` | `0.3131` | `0.3500` | **`0.3513 ± 0.0232`** (`±0.0288`) | `0.3772 ± 0.0290` | **`93.35 ± 6.07%`** (`±7.53%`) |
| **Disjoint `KINSHIP`** (`0%` ovlp) | `0.015 ± 0.001` | `0.5540 ± 0.0391` | `0.7406` | `0.0633` | — | **`0.7407 ± 0.0263`** (`±0.0326`, `H@10 98.9%`) | — | Zero-shot transfer |
| **Disjoint `WN18RR`** (`0%` ovlp) | `0.028 ± 0.001` | `0.0357 ± 0.0340` | `0.0306` | `0.0924` | — | **`0.1049 ± 0.0261`** (`±0.0324`, `H@10 20.4%`) | — | **`2.94×` NSR-Fair** |

---

### 4.6 GPU-Incremental 7-KG Streaming, Tolman Detours & Factorized `+20%` Drift (`Colab L4`)

Result file: [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json) (`222dcc1`, cold `B=1` measured strictly after a **real uncancelled `stream_insert`**!).

#### Part A: Full End-to-End Serving Latency Across All 7 Real KGs (`NATIONS` → `Hetionet 1.80M`)

| Dataset ($N$ / Train Edges) | Prior HPR Cold `B=1`† | **HPR Init (CLS-PC)** | **HPR Write Med (p95)** | **New GPU-Inc Cold `B=1`** | **Warm `B=1` GPU Query** | **Warm `B=64` Batch (`ms/q`)** |
|---|---:|---:|---:|---:|---:|---:|
| `NATIONS` (`14` / `1.6K`) | `62.3 ms` | `2.97 s` | **`0.680 ms`** (`0.697`) | **`36.3 ms`** | `14.07 ms` | `15.71 ms` (`0.25 ms/q`) |
| `KINSHIP` (`104` / `8.5K`) | `22.0 ms` | `1.08 s` | **`0.675 ms`** (`0.701`) | **`16.9 ms`** | `14.31 ms` | `16.19 ms` (`0.25 ms/q`) |
| `WN18RR` (`40.6K` / `86.8K`) | `170.9 ms` | `3.73 s` | **`0.686 ms`** (`0.701`) | **`16.4 ms`** (`10.4×`) | `12.73 ms` | `15.19 ms` (`0.24 ms/q`) |
| `FB15K-237` (`14.5K` / `272K`) | `620.3 ms` | `9.94 s` | **`0.684 ms`** (`0.701`) | **`16.7 ms`** (`37.1×`) | `13.72 ms` | `16.25 ms` (`0.25 ms/q`) |
| `CoDEx-L` (`78.0K` / `551K`) | `848.3 ms` | `13.68 s` | **`0.685 ms`** (`0.765`) | **`37.9 ms`** (`22.4×`) | `5.60 ms` | `17.61 ms` (`0.28 ms/q`) |
| `YAGO3-10` (`123K` / `1.08M`) | `1,838.8 ms` | `26.15 s` | **`0.680 ms`** (`0.693`) | **`19.7 ms`** (`93.3×`) | `11.91 ms` | `20.99 ms` (`0.33 ms/q`) |
| **`Hetionet`** (`45.2K` / `1.80M`) | `3,561.6 ms` | `30.65 s` | **`0.680 ms`** (`0.709`) | **`20.1 ms`** (**`177×`!**) | `6.16 ms` | `16.26 ms` (`0.25 ms/q`) |

*Provenance & Update-Semantics Note*: `†` Prior HPR Cold `B=1` values come from pre-GPU-incremental commit `557c6dd` on Colab T4 (`hpr_bench_streaming_detour.json` at `557c6dd`). For external context, the main branch's CUDA incremental NSR (`docs/streaming-gpu-incremental-report.md` on RTX 3060) updates bit-exact 2-hop rule counts in `6.58 / 6.62 / 6.73 ms` (`FB15K-237 / CoDEx-L / Hetionet`, `0.21–0.65 s` init); HPR maintains different live state (CA3 edges + exact `float64` Sherman–Morrison $T_r$ in `0.68 ms` + `16.4–37.9 ms` GPU-incremental CSR sync on first GPU query, keeping 2-hop `C` rules and $\Phi_{\text{grid}}$ fixed until periodic background sleep refresh).

#### Part B, C & D: Tolman Detours, Multi-Hop Editing & Factorized `+20%` Streaming Drift (`Colab L4`)
- **Tolman Detours (`50` worlds)**: **`100.0%`** initial 2-hop shortcut, **`100.0%`** post-block 4–6-hop rerouting (`edit = 0.720 ms`, `live CA3 query = 0.171 ms`), **`100.0%`** new-shortcut discovery.
- **Multi-Hop Live Fact Editing (`100` cases, `1.369 ms` median)**: **`100.0%`** stale 3-hop consequence retraction and **`100.0%`** new 3-hop propagation.
- **Factorized `+20%` Streaming Drift (`80% → +20%`)**:

| Dataset | Base (`80%`) | `+1%` | `+5%` | `+10%` | Stream `+20%` | **Grid-Only Refresh (`sec`)** | **Pure Grid Drift** | **Full Sleep Refresh (`sec`)** | **Total Gap** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` | `0.8227` | `0.8209` | `0.8289` | `0.8357` | `0.8568` | `0.8574` (`0.054 s`) | **`+0.0006`** | `0.8817` (`1.048 s`) | `+0.0249` |
| `WN18RR` | `0.3645` | `0.3692` | `0.3817` | `0.3987` | `0.4346` | **`0.4520`** (`0.238 s`) | **`+0.0174`** | `0.4656` (`3.707 s`) | `+0.0310` |

---

### 4.7 Anti-Shortcut Long-Horizon Composition ($L=2..10$), 8-KG Breadth & Exact-Base-Rate Audit (`Colab T4`)

1. **Permuted Exact-2-Decoy $D_6$ (`8,100` test edges, [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json))**: Global entity-ID permutation crushed the `min-ID` shortcut to **`30.89%`** (random `33.33%`), while HPR achieves **`100.0%` Rel-Top1 and `1.0000` Tail-MRR across ALL $L=2..10$** vs Fair Frozen-Rule NSR (`1.0000 @ L=2` → `0.0001–0.0013 @ L=3..10`). *(Binary left-fold table lookup also achieves `100.0%` on clean unbranched chains—which motivated Exp 1A's `31,450`-node branching/cyclic $D_6$!)* On permuted `Kinship` ($L=2..10$), HPR forward tail chaining achieves **`1.0000` Tail-MRR (`H@1 100%`) across all $L=2..10$** vs Fair NSR (`0.0006–0.0026 @ L=3..10`).
2. **8-KG Link Prediction Breadth ([`hpr_bench_std5.json`](../NSR/Results/hpr_bench_std5.json), [`hpr_bench_{codexl,db100k,hetionet}.json`](../NSR/Results/), and exact repo Pure Dynamic NSR baselines in [`docs/dynamic-nsr-progress-report.md`](dynamic-nsr-progress-report.md) & [`large_kgs_dynamic.json`](../NSR/Results/large_kgs_dynamic.json))**: HPR beats Pure Dynamic NSR in filtered Tail MRR on **7/8 KGs** (`KINSHIP 0.8817` [L4 CLS-PC] / `0.8452` [T4 3-seed] vs `0.6557`; `WN18RR 0.4656` / `0.4469` vs `0.3963`; `FB15K-237 0.3855` / `0.3770` vs `0.3020` default [relaxed 3-hop `0.3423`]; `YAGO3-10 0.6393` / `0.6303` vs `0.5204`; `CoDEx-L 0.4758` [`2,996`q] vs `0.1526` [`1,984`q]; `DB100K 0.4933` [`2,606`q] vs `0.1663` [`1,730`q]; `Hetionet 0.1667` [`4,390`q] vs `0.0450` [`2,730`q]), while trailing Pure Dynamic NSR-2hop on ultra-small dense **`NATIONS`** ($N=14$: `0.7776` vs `0.8177`). *(Note: `CoDEx-L`/`DB100K`/`Hetionet` dynamic NSR numbers come from the repository's pre-existing `large_kgs_dynamic.json` subsamples, so query-set sizes differ slightly from HPR's `hpr_bench_*.json` subsamples.)*
3. **Exact-Base-Rate Contradiction Audit ([`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json))**: Synthetic poison adds `+10%` or `+20%` corrupted edges *relative to clean train* (excluding all known edges in `train | valid | test`, yielding true base rates `9.09%–9.21%` and `16.66%–17.00%`). HPR wins **AUROC across all 6/6 settings**:
   - `KINSHIP`: `+10%` **`0.9045`** vs Degree `0.4464` / CA3-Excl `0.7360` (`6.00×` P@K enrichment; pruning boosts poisoned MRR `0.7312 → 0.7816`); `+20%` **`0.8822`** vs Degree `0.4625` / CA3-Excl `0.6189`.
   - `WN18RR`: `+10%` **`0.6927`** vs Degree `0.5820` / CA3-Excl `0.6224`; `+20%` **`0.6647`** vs Degree `0.5850` / CA3-Excl `0.6213`.
   - `FB15K-237`: `+10%` **`0.7812`** vs Degree `0.6852` / CA3-Excl `0.6386`; `+20%` **`0.7426`** vs Degree `0.6803` / CA3-Excl `0.6257`.

---

## 5. Pure Coupled Local Neural Dynamics (`HPRFaithfulDynamics`, `Colab T4`)

Implemented in [`NSR/hpr/faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py) and verified on T4 ([`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json)): replaces `qr`/`eigh`/`svd`, `cholesky`/`inv`/`solve`, Python `dict` beam search, and static linear readout with:
1. **Oversampled Local Oja Grid + Local Recurrent Mode Selection**: `‖VᵀV − I‖ = 1.20e-7`, adversarial orthogonal-to-all-ones scaling `ortho_err = 1.20e-7`, `KINSHIP(d=102)` Grid Gram `r = 0.9967` / SR `r = 0.9966`, gapped strict-truncation `N=120, d=12` (`k_sub=32`) vs `eigh`: `r = 1.000000`, using `n_steps = 128` Bellman SR expansion.
2. **Offline = Online Single-Pass Local `float64` FORCE-RLS**: offline `max_diff_T = 0.00e+00`, online `max_diff_T = 2.27e-13` vs `float64` Cholesky.
3. **GPU Sparse-Tensor SWR Waves**: `100.0%` on `D_6 L=2..10`, strict non-backtracking, and `B=1 vs B=16` batch-size invariance (`1.31e-6` `NATIONS`, `2.20e-7` `KINSHIP`, **`0.00e+00`** `WN18RR`).
4. **Nonlinear Coupled Cortical–CA1 Cohen–Grossberg Attractor ODE**: $W_{\text{lat}} = \frac{1}{2}(M + M^\top)$, $M = 0.14\,S_{\text{norm}} - \frac{0.08}{K}(\mathbf{1}\mathbf{1}^\top - I)$, monotonic energy descent (`E_CG: 0.00 → -48.16 / -85.58 / -53.44`), non-collinear `CA1-S_norm-only` deviation `2.9%–6.8%` (`WN18RR` post-ODE `0.4637`, `H@10 52.5%`).

> **Honest Interpretation**: `HPRFaithfulDynamics` demonstrates local biological realizability without `qr`/`eigh`/`cholesky`/`dict`, but (i) the nonlinear attractor ODE is near-neutral on MRR (`-0.0003` to `-0.0013`), (ii) serial single-pass FORCE-RLS is substantially slower to train (`13.61 s` `NATIONS`, `43.90 s` `KINSHIP`, `33.65 s` `WN18RR` vs `1.08–3.73 s` for `HPRModel`), and (iii) finite-step `H_sub^4`+Oja can show residual subspace error on tightly clustered spectra without explicit convergence stopping. Thus `HPRModel` (with Closed-Loop Map-Guided SWR + CLS Hierarchical 3-Factor Local PC) is the flagship engine.

---

## 6. Remaining Honest Limitations & Scope Boundaries

1. **Ultra-Small Dense Graphs (`NATIONS`, $N=14$)**: HPR (`0.7776` tail) still trails pure 2-hop NSR (`0.8177 ± 0.0277`).
2. **Static Transductive WordNet (`WN18RR`) & 60 s Transductive `FB15K-237` vs `AnyBURL-60s`**: `AnyBURL-60s` leads static `WN18RR` (`0.5154` vs `0.4523`) and static transductive `FB15K-237` (`0.3211` vs `0.2896`). HPR's comparative advantages over AnyBURL are: crushing AnyBURL on `KINSHIP` (`+0.197–0.205`, `p=0.0000`), beating `AnyBURL-10s` on `FB15K-237` (`+0.034–0.056`, `p=0.0000`), tying `AnyBURL-Frozen-60s` Mean (`p=0.802`) while beating Tail (`+0.0181`, `p=0.0000`) at `53×` faster inductive projection on `FB15K-237`, plus `0.68 ms` streaming writes / `20.1 ms` cold GPU queries, 10-hop compositional search, and native contradiction auditing.
3. **Heavy `+20%` Streaming Drift Refresh**: Under heavy `+20%` graph growth, $O(1)$ writes preserve exact $T_r$ for fixed $\Phi_{\text{grid}}$, while a periodic `0.054–0.238 s` grid-only background refresh (or `1.05–3.71 s` full sleep refresh) removes `+0.0174` spectral basis drift on sparse KGs like `WN18RR`.
4. **Friston Uncertainty Gating & Nonlinear ODE**: Neither heuristic post-hoc uncertainty gating nor the nonlinear Cohen–Grossberg attractor ODE adds statistically significant MRR over `HPR CLS-PC`; HPR's verified gains come specifically from **Closed-Loop Map-Guided SWR**, **CLS Episodic-Replay Hierarchical 3-Factor PC**, **Dual-Stream Complementary Representations**, and **Zero-Retraining Inductive Nyström + Role Transfer**.
5. **Experimental Scope Notes**: Unlike Part B's 5-split Student-$t_4$ CIs (`seeds 42..46`), Exp 1A (`31.4K` $D_6$) and Exp 1C (`2,500`-query subsampled real KGs) report query-level 2,000-resample paired bootstrap significance on a single run rather than multi-seed variance; similarly, full 8-tensor CA3 parity verifies 1-hop across all `1,074` KINSHIP test queries and ripple across the first `256` test queries. Two minor non-affecting implementation details remain (`disjoint_graph=True` sets `T_rel = None` while leaving old `A_inv`/`_T_rel64` unused; `bench_inductive.py` is superseded by `bench_ccf_a_rigor.py` Part B).

---

## 7. Reproducibility & File Index

All code and untouched JSON artifacts live inside [`NSR/hpr/`](../NSR/hpr/) and [`NSR/Results/`](../NSR/Results/):
- **Core Modules**: [`config.py`](../NSR/hpr/config.py), [`ca3_memory.py`](../NSR/hpr/ca3_memory.py), [`ca1_ec_map.py`](../NSR/hpr/ca1_ec_map.py), [`pfc_bg_ripple.py`](../NSR/hpr/pfc_bg_ripple.py), [`pc_cortex.py`](../NSR/hpr/pc_cortex.py), [`model.py`](../NSR/hpr/model.py), [`faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py)
- **CCF-A Benchmark Suites**: [`verify_hpr.py`](../NSR/hpr/verify_hpr.py), [`bench_map_guided_swr.py`](../NSR/hpr/bench_map_guided_swr.py), [`bench_ccf_a_rigor.py`](../NSR/hpr/bench_ccf_a_rigor.py), [`bench_anyburl.py`](../NSR/hpr/bench_anyburl.py), [`bench_streaming_detour.py`](../NSR/hpr/bench_streaming_detour.py), [`bench_long_horizon.py`](../NSR/hpr/bench_long_horizon.py), [`bench_inductive.py`](../NSR/hpr/bench_inductive.py), [`bench_standard_kgs.py`](../NSR/hpr/bench_standard_kgs.py), [`verify_faithful_dynamics.py`](../NSR/hpr/verify_faithful_dynamics.py)
- **Interactive Web/SVG Architecture Diagram**: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)
- **Verified Result JSONs**: [`hpr_verify.json`](../NSR/Results/hpr_verify.json), [`hpr_bench_map_guided_swr.json`](../NSR/Results/hpr_bench_map_guided_swr.json), [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json), [`hpr_bench_anyburl.json`](../NSR/Results/hpr_bench_anyburl.json), [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json), [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json), [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json), [`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json)
- **Preserved Pre-Audit v1 Snapshot**: Git tag `archive/hpr-v1-1d1fc24` (`1d1fc24`)
