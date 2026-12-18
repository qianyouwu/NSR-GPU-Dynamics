# HPR: Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner

> **Branch**: `feat/hpr-predictive-map` (pre-audit v1 snapshot preserved at tag `archive/hpr-v1-1d1fc24`)  
> **Codebase**: [`NSR/hpr/`](../NSR/hpr/) (100% pure PyTorch GPU + NumPy, zero arch-locked `.so` binaries, **zero backpropagation**)  
> **Hardware**: Google Colab Tesla T4 (`15 GB VRAM`, single GPU)  
> **Verified Results**: [`NSR/Results/hpr_*.json`](../NSR/Results/)  
> **Interactive Coupled-Dynamics Diagram**: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)

---

## 1. Executive Summary: Bio-Inspired Dual-Stream Cognitive Map on the Zero-Backprop Pareto Frontier

The original **Neural Structural Reasoner (NSR)** demonstrated that purely local, backpropagation-free neural circuits (`E–R–Z` associative memory + Hebbian `W_RR` + compositional `C`-layer) can perform interpretable symbolic reasoning on knowledge graphs. However, deploying NSR on real-world, evolving, incomplete knowledge graphs exposes **five structural bottlenecks** rooted in its single-stream, fixed-depth discrete path architecture:

1. **The $O(K^L)$ Compositional Depth Wall**: Mining explicit $L$-hop rule tables scales exponentially in relation count $K = 2M$. Even with frozen rules evaluated fairly on unseen support graphs, NSR hits `1.0000` at $L=2$ and collapses to random chance ($\text{MRR} \approx 0.0001\text{--}0.0026$) at $L \ge 3$.
2. **The 34%–78% Discrete Coverage Wall**: On incomplete real-world KGs (`WN18RR`, `FB15K-237`, `YAGO3-10`, `CoDEx-L`, `DB100K`, `Hetionet`), 34% to 78% of true test triples have *zero* connecting 1–3 hop discrete paths; pure path-counting models assign score `0.0` to every unreachable query.
3. **Rule-Table Maintenance Cost vs Online Cognitive-Map Updates**: While the original Python-indexed `NSR_Dynamic_Streaming` took `453–1,197 ms/update` (`>20 min` timeout on `Hetionet`), even the **latest CUDA-accelerated incremental NSR (`nsr_streaming_kernels.cu`)** takes `6.58–6.73 ms/update` (`0.21–0.65 s` init) to maintain bit-exact 2-hop rule counts—and remains bounded to discrete 2–3 hop rules.
4. **Weak Inductive Unseen-Entity Generalization**: Static KGE models cannot score unseen entities without retraining; even when NSR freezes its learned rules and re-encodes new support edges (`NSR Fair Frozen-Rules`), sparse unseen graphs collapse its discrete path coverage (`0.0434` on `WN18RR` partial-inductive, `0.0076` on `WN18RR` disjoint).
5. **No Native Contradiction / Hallucination Auditing**: Purely excitatory path counting provides no built-in inhibitory prediction-error signal to flag corrupted or contradictory edges.

To address all five pain points under a **single backpropagation-free architecture**, we built **HPR (Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner)** in two realizations:

- **`HPRModel` (Steady-State GPU Engine)**: Uses linear-algebraic accelerators (`QR`/`eigh`, chunked `float64` Cholesky, sparse-GPU batched scoring) to sit on the **Zero-Backprop Time-to-Accuracy + Multi-Capability Pareto frontier** (`2–25 s` training on a single Tesla T4).
- **`HPRFaithfulDynamics` (Pure Coupled Local Neural Dynamics)**: Removes `qr`/`eigh`/`svd`, `cholesky`/`inv`/`solve`, Python `dict` beam search, and static linear readout in favor of oversampled local Oja lateral-inhibition grids, single-pass `float64` FORCE-RLS velocity operators, GPU sparse-tensor SWR waves, and a nonlinear coupled Cortical–CA1 Cohen–Grossberg attractor ODE.

> **Honest Scope & Maturity Framing**: HPR is *not* claimed to beat 60 s symbolic miners (`AnyBURL`) or backprop GNNs (`NBFNet`) in absolute transductive MRR, nor is every solver inside `HPRModel` claimed to be a literal biological synapse. Furthermore, per independent cross-validation, (i) learned 3-factor cortical fusion weights currently outperform fixed prior weights by only a narrow margin (`+0.001` to `+0.020`, and fixed weights match on inductive `FB15K-237`), and (ii) the nonlinear attractor ODE is near-neutral (`ΔMRR = -0.0003` to `-0.0013`) rather than an accuracy booster. HPR's strongest, empirically solid contributions today are its **zero-retraining inductive unseen-entity generalization (`96%–100%` of Oracle)**, **dual-stream discrete + continuous complementarity on unreachable queries**, **arbitrary-depth recursive chaining from 2-hop rules**, **sub-millisecond online writes**, and **native LOO contradiction auditing**.

### Headline Verified Results (Tesla T4, Zero Backpropagation, Post-Bugfix Clean Splits)

| Reasoning / Engineering Capability | Fair Baseline (Original / CUDA NSR) | **HPR (This Work)** | Key Takeaway |
|---|---:|---:|---|
| **Arbitrary-Depth Composition ($D_6$, globally permuted IDs + exact 2 decoys/chain = `8,100` edges)** | Fair NSR: `1.0000 @ L=2` → **`0.0001–0.0013 @ L=3..10`** · `min-ID` shortcut: **`30.89%`** (random `33.33%`) | **`100.0%` Rel-Top1 & `1.0000` Tail-MRR @ ALL $L=2..10$** *(binary left-fold lookup also `100.0%`)* | Breaks $O(K^L)$ depth wall with $O(K^2)$ binary algebra; entity-ID shortcuts fully eliminated |
| **Kinship Semigroup ($L=2 \to 10$ permuted chains)** | Fair NSR: `1.0000 @ L=2` → **`0.0006–0.0026 @ L=3..10`** | **`1.0000` Tail-MRR (`H@1 100%`) @ ALL $L=2..10$** | Forward tail chaining `100%`; balanced midpoint Rel-Top1 drops at $L\ge7$ (`28–60%`, §6) |
| **Streaming Write + Full Serving Latency (`FB15K-237` / `CoDEx-L` / `Hetionet 1.8M`)** | Old Py NSR: `453 / 1,197 ms / timeout`; **Latest CUDA NSR**: **`6.58 / 6.62 / 6.73 ms`** (`0.21–0.65 s` init) | Write: **`0.64 / 0.62 / 0.64 ms`** · Live CA3 detour: `0.24 ms` · Cold `B=1` CSR sync: `0.62 / 0.85 / 3.56 s` · Warm `B=64`: **`0.33 / 0.32 / 0.30 ms/q`** | ~10× faster online writes than CUDA NSR, but cold GPU-CSR repack & distinct updated state must be accounted for (§4.3) |
| **Tolman 4–6-Hop Dynamic Detour & Multi-Hop Belief Revision** | Requires full rebuild / no multi-hop detour | **`100.0%` reroute (`1.01 ms` edit, `0.24 ms` query) & `100.0%` retraction/propagation (`1.62 ms`)** | Zero retraining; immediate cognitive-map rerouting |
| **Leak-Free Partial-Inductive (Official Test Only, 20% Held-Out Entities)** | Fair Frozen-Rule NSR: `KINSHIP 0.4105`, `WN18RR 0.0434`, `FB15K-237 0.2029` | **`KINSHIP 0.8236`** (`96.5%` Oracle, `0.11 s`), **`WN18RR 0.4852`** (`100.3%`, `0.31 s`), **`FB15K-237 0.3498`** (`96.1%`, `1.06 s`) | Strongest zero-backprop capability: 2-sweep GPU Nyström + CA1 roles |
| **Leak-Free Disjoint-Graph Inductive (Runtime-Verified 0% Entity & 0% Pair Overlap)** | Fair Frozen-Rule NSR: `KINSHIP 0.5562`, `WN18RR 0.0076` | **`KINSHIP 0.6736`** (`H@10 98.9%`), **`WN18RR 0.1998`** (`H@10 30.5%`, **26× Fair NSR**) | Zero-shot relational + CA1 role transfer across disjoint worlds (`0.02–0.05 s`) |
| **Standard 8-KG Link Prediction (Tail-Only + Bidirectional Head+Tail)** | Pure Dyn NSR beats HPR on `NATIONS` (`0.8188` vs `0.7776`) | **Beats Pure Dyn NSR on 7/8 KGs** (`99.5–100%` Cov); Bidir Mean(H+T): `WN18RR 0.4375`, `FB15K-237 0.2786`, `YAGO3-10 0.4652` | Continuous CA1-EC recovers `0.074–0.253` MRR on 34–56% discrete-unreachable queries! |
| **Exact-Base-Rate Contradiction Audit (10% Poison, `train\|valid\|test` Excluded)** | Degree / CA3-Excl baselines: `KINSHIP 0.446 / 0.736`, `FB15K-237 0.685 / 0.639` | **`KINSHIP 0.9045`** (`6.00×` enrich; pruned MRR `0.731→0.782`), **`FB15K-237 0.7812`** (`3.44×`), **`WN18RR 0.6927`** (`3.25×`) | Beats both Degree and CA3-Exclusion-Only baselines in AUROC across all 6 settings |
| **Pure Coupled Local Dynamics (`HPRFaithfulDynamics`)** | Numerical shortcuts (`QR/eigh/Cholesky/dict`) | **Zero `QR/eigh/Cholesky/dict`**: Oja `r=0.9967/1.0000` (adv `1.2e-7`), FORCE `ΔT=0.00`, batch-inv SWR (`≤1.3e-6`), **Nonlinear Cohen–Grossberg ODE** (`WN18RR 0.4637`) | Genuine CA1 `S_norm` lateral settling (`CA1-only dev 2.9–6.8%`, monotonic $E_{\text{CG}}$ descent) |

---

## 2. Biological Grounding & Four-Region Architecture

HPR unifies two complementary neural streams operating in parallel across four circuits:

- **Discrete Episodic & Symbolic Stream (`CA3` + `PFC–Basal Ganglia`)**: Stores episodic facts with $O(1)$ edits, learns compact $O(K^2)$ binary relational algebra, and executes goal-directed **Bidirectional Sharp-Wave Ripples (SWR)** for exact arbitrary-depth reasoning and live Tolman detours.
- **Continuous Predictive Cognitive-Map Stream (`CA1` + `Entorhinal Cortex`)**: Computes a Dorsal→Ventral multi-scale **Successor Representation** (Stachenfeld et al., *Nature Neuroscience* 2017; Kjelstrup et al., *Science* 2008), spectral **Entorhinal Grid Modes** with **Velocity Operators** $T_r$, and **Entity-ID-Invariant CA1 Relational Role Fields** for near-100% coverage and zero-retraining inductive generalization.
- **Cortical Predictive-Coding Integration (`Neocortex`)**: Combines all 7 excitatory/inhibitory cortical channels via **Carandini–Heeger divisive normalization**, strictly local **3-factor error plasticity** obeying **Dale's Law** (Rao & Ballard 1999; Whittington & Bogacz 2019), and (in `HPRFaithfulDynamics`) **nonlinear lateral CA1–Cortical Cohen–Grossberg attractor competition**.

```mermaid
flowchart TB
    subgraph S1["1. CA3 Dynamic Sparse Associative Memory (ca3_memory.py)"]
        CA3_MEM["Dynamic O(1) Episodic Store<br/>stream_insert / delete / edit (<0.05 ms)<br/>Lazy GPU CSR + Relation-IDF Salience"]
        WRR_POS["Excitatory Equivalence W_RR+<br/>P(r_k | r_p) Noisy-OR"]
        WRR_NEG["Anti-Hebbian Interneurons W_RR-<br/>Negative Corr + Antisymmetry + Partitions"]
        CA3_MEM --> WRR_POS
        CA3_MEM --> WRR_NEG
    end

    subgraph S2["2. CA1-EC Multi-Scale Predictive Cognitive Map (ca1_ec_map.py)"]
        GRID["Entorhinal Spectral Grid Basis Phi_grid<br/>Oversampled Local Oja / Subspace on P_lazy"]
        VEL["Entorhinal Velocity Operators T_r<br/>f64 Cholesky or Single-Pass FORCE-RLS<br/>+ EXACT f64 O(d^2) Sherman-Morrison"]
        SR["Dorsal->Ventral Multi-Scale SR Phi_sr<br/>gamma in {0.35, 0.72, 0.92}"]
        ROLE["Entity-ID-Invariant CA1 Role Field Psi_role<br/>gamma in {0.0, 0.50, 0.85} + 2-Sweep Nyström"]
        GRID --> VEL
    end

    subgraph S3["3. PFC-Basal Ganglia Recursive Ripple Planner (pfc_bg_ripple.py)"]
        ALG["Compact O(K^2) Binary Algebra C(r1, r2 -> r3)<br/>Exact Dual Symmetrization (Zero O(K^L) Tables!)"]
        BG["Striatal Go/NoGo Backward Goal Gate<br/>O(L*K) Relevant State Pruning"]
        SWR["Bidirectional Forward <-> Reverse SWR<br/>Non-Backtracking Arbitrary Depth L=1..10+<br/>+ Live Tolman Detours & Midpoint Traces"]
        ALG --> BG --> SWR
    end

    subgraph S4["4. Predictive-Coding Neocortex & Attractor ODE (pc_cortex.py / faithful_dynamics.py)"]
        CH["7 Biophysical Channels:<br/>c_wrr, c_rip2, c_rip3+, c_grid, c_sr, c_role, c_inh<br/>+ Carandini-Heeger Divisive Normalization"]
        LOO["f64 Target-Column Hat-LOO (c_grid)<br/>+ Direct-Edge Scale-0 LOO (c_role)<br/>+ Depth-2 & Depth-3 Self-Edge LOO"]
        PLAST["Local 3-Factor Error Plasticity (Zero Backprop)<br/>Dale's Law + Valid-Negative Masking"]
        ODE["Nonlinear Cortical-CA1 Attractor ODE<br/>dv/dt = -v + I_tot + W_lat ReLU(v)<br/>W_lat = sym(0.14 S_norm - (0.08/K)(11^T-I))"]
        AUDIT["Native Superficial Error Contradiction Audit<br/>(Restores Both W_RR+ and W_RR-)"]
        CH --> LOO --> PLAST --> ODE
        LOO --> AUDIT
    end

    CA3_MEM --> GRID
    CA3_MEM --> SR
    CA3_MEM --> ROLE
    CA3_MEM --> ALG
    CA3_MEM --> SWR
    WRR_POS --> CH
    WRR_NEG --> CH
    SWR --> CH
    VEL --> CH
    SR --> CH
    SR -. "Normalized Lateral Coupling S_norm" .-> ODE
    ROLE --> CH
```

---

## 3. Mathematical Design of the Four Subsystems

### 3.1 Subsystem 1: CA3 Dynamic Sparse Associative Memory (`NSR/hpr/ca3_memory.py`)
- **True $O(1)$ Episodic Edits**: Maintains forward/inverse edges `(h, r, t)` and `(t, r+M, h)` in sparse adjacency hash sets with lazy GPU CSR packing (`sync_gpu()` rebuilds CSR only when a GPU batched query executes).
- **Relation-IDF Salience**: Weights edges by $w_r = 1 / \log(2 + |E_r|)$ so ultra-high-frequency hub relations do not overwhelm sparse informative relations during spectral diffusion.
- **Excitatory $W_{RR}^+$ & 3-Law Anti-Hebbian $W_{RR}^-$**: Combines directional implication $W_{RR}^+[r_p, r_k] = O_{pk} / (|E_{r_p}| + \lambda_{\text{lap}})$ with 3-law inhibitory exclusion (eligible-pair negative correlation, structural antisymmetry $r \perp r^{-1}$, and shared-super-relation partitions). During `audit_triples_pc()`, both `W_RR_pos` and `W_RR_neg` (and GPU copies) are snapshotted and restored cleanly.

### 3.2 Subsystem 2: CA1–EC Multi-Scale Predictive Cognitive Map (`NSR/hpr/ca1_ec_map.py`)
1. **Spectral Entorhinal Grid Basis & Multi-Scale Successor Representation**: Forms the relation-IDF-weighted symmetric lazy random walk $P_{\text{lazy}} = \frac{1}{2}(I + D^{-1/2} W D^{-1/2})$ (spectrum in $[0, 1]$), extracts top-$d$ orthonormal grid modes $V \in \mathbb{R}^{N \times d}$ (`d=192`), and constructs discounted grid coordinates $\Phi_{\text{grid}}[u, j] \propto V_{u, j} / \sqrt{1 - \gamma \lambda_j}$ and Dorsal→Ventral multi-scale SR coordinates $\Phi_{\text{sr}}$ over $\gamma \in \{0.35, 0.72, 0.92\}$.
2. **Entorhinal Velocity Operators $T_r$ (`float64` Storage, Streaming & LOO)**:
   $$A_r = H_r^\top H_r + \lambda I_d, \qquad T_r = A_r^{-1} (H_r^\top Y_r) \in \mathbb{R}^{d \times d}$$
   Both $A_r^{-1}$ and `_T_rel64` are stored and updated strictly in **`float64`** on GPU (and Hat-Matrix LOO is computed strictly in **`float64`** before casting the scalar score to `float32`; bulk inference reads `T_rel` in `float32`).
3. **Exact $O(d^2)$ Rank-1 Sherman–Morrison Streaming Plasticity (Given Fixed $\Phi_{\text{grid}}$)**:
   $$\mathbf{u} = A_r^{-1} \mathbf{x}, \qquad \boldsymbol{\varepsilon} = \mathbf{y} - \mathbf{x}^\top T_r, \qquad \Delta = 1 + \sigma\, \mathbf{x}^\top \mathbf{u}$$
   $$A_r^{-1} \leftarrow A_r^{-1} - \sigma \frac{\mathbf{u}\mathbf{u}^\top}{\Delta}, \qquad T_r \leftarrow T_r + \sigma \frac{\mathbf{u}\boldsymbol{\varepsilon}^\top}{\Delta}$$
   Verified to match from-scratch `float64` ridge recomputation (holding $\Phi_{\text{grid}}$ fixed) to **`6.56e-7`** (`float32` view). Factorized drift when the graph grows by `+20%` (separating pure $\Phi_{\text{grid}}$ spectral refresh vs full model refresh) is quantified in §4.3 Part D.
4. **Entity-ID-Invariant CA1 Role Fields & 2-Sweep Vectorized GPU Nyström Projection**:
   Local sensory incidence codes $S_0[e, r] = \log(1 + \deg(e, r))$ propagate across $\gamma \in \{0.0, 0.50, 0.85\}$ via $\psi^{(\gamma)} = (1 - \gamma) S_0 + \gamma P_{\text{sym}} \psi^{(\gamma)}$ to form relation prototypes $\mu_{\text{tail}}[r], \mu_{\text{head}}[r]$. Unseen entities project into the existing grid manifold via 2 vectorized GPU SpMM sweeps (`0.11–1.06 s`) with zero retraining; on 100%-entity-disjoint graphs, prototypes, `role_spec`, `rel_homophily`, $W_{RR}^\pm$, and $\mathcal{C}$ transfer zero-shot (`0.02–0.05 s`).

### 3.3 Subsystem 3: PFC–Basal Ganglia Recursive Algebra & Bidirectional SWR (`NSR/hpr/pfc_bg_ripple.py`)
- **Compact $O(K^2)$ Binary Algebra $\mathcal{C}(r_1, r_2 \to r_3)$**: Mined once on GPU from 2-hop closed loops (preserving $r \circ r^{-1}$ sibling paths while excluding self-loops $t = h$) with exact dual symmetrization $(r_1, r_2 \to r_3) \iff (r_2^{-1}, r_1^{-1} \to r_3^{-1})$.
- **Striatal Go/NoGo Backward Goal-Gating**: Computes reachable backward state sets $G_L \supseteq \dots \supseteq G_1$ in $O(L \cdot K)$ linear time.
- **Single-Query Arbitrary-Depth vs Batched GPU Inference**:
  - `query_relation_ripple` & `query_tail_ripple_live` run directly on live CA3 adjacency (zero CSR rebuild after streaming edits!) to arbitrary depth $L = 1..10+$.
  - In accelerated `HPRModel`, `score_tail_ripple_batch_gpu` executes memory-bounded Depth-2 and Depth-3 batched inference with **strict `exclude_direct_t` LOO masking and self-loop (`x != h`) exclusion on BOTH Depth-2 and Depth-3 Step 1**, plus `y2 != h`, `y2 != x1`, and **`t3 != x1`** non-backtracking (carrying `x1_y2` through deduplication!).
  - In `HPRFaithfulDynamics` (§5), single-query `run_bidirectional_swr_wave` runs forward/reverse GPU sparse-tensor half-waves, while batched `_swr_tail_wave_batch_gpu` runs an arbitrary-depth `for tau in range(2, L+1)` GPU sparse-tensor wave with constant per-query `k_wta = 512`, deterministic tie-breaking, and strict `B=1 vs B=16` batch-size invariance (`≤1.3e-6`).

### 3.4 Subsystem 4: Predictive-Coding Neocortex & Local 3-Factor Plasticity (`NSR/hpr/pc_cortex.py`)
- **7 Biophysical Channels**: `[c_wrr, c_rip2, c_rip3+, c_grid, c_sr, c_role, c_inh]`, with Carandini–Heeger divisive normalization on sparse discrete channels.
- **Zero-Leakage LOO Safeguards (Exact Scope Stated Explicitly)**:
  - **Target-Column `float64` Hat-Matrix LOO (`c_grid`)**: Computes leverage $h_{ii} = \mathbf{x}_h^\top A_r^{-1} \mathbf{x}_h$ and exact leave-one-out velocity prediction $\hat{\mathbf{y}}_{\text{LOO}} = (\hat{\mathbf{y}} - h_{ii} \mathbf{y}_t) / (1 - h_{ii})$ strictly in `float64` holding $\Phi_{\text{grid}}$ fixed (verified to **`1.04e-7`** against brute-force ridge LOO refitting; *not* full-graph Laplacian LOO).
  - **Direct-Edge Scale-0 LOO (`c_role`)**: Subtracts the direct edge's un-renormalized Scale-0 role self-contribution on `(t, r^-1)`.
  - **Strict Depth-2 & Depth-3 LOO**: Masks `exclude_direct_t` on both Depth-2 and Depth-3 Step-1 expansions during consolidation and auditing.
- **Strictly Local 3-Factor Consolidation (`consolidate_local_pc`)**: Masks all sibling true tails AND **masks invalid `-1e9` padded negative slots** (`valid_neg = (top_vals > -1e8)`), normalizing each query strictly by its valid negative count AND excluding 0-valid-negative rows from `rel_counts` so relation gradients are never diluted. Enforces **Dale's Law** ($W_{\text{pc}}[:, 0{:}6] \ge 0$, $W_{\text{pc}}[:, 6] \le 0$) with zero `autograd`.

---

## 4. Experimental Results (Verified on Colab Tesla T4)

### 4.1 Mathematical & Functional Verification Suite ([`hpr_verify.json`](../NSR/Results/hpr_verify.json))

| Invariant | Verified Metric (T4 CUDA) | Threshold | Status |
|---|---|---:|:---:|
| 1. Exact $O(d^2)$ `float64` Sherman–Morrison Streaming (25 inserts + 12 deletes, fixed $\Phi_{\text{grid}}$) | `max_diff_T = 6.56e-7`, `max_diff_Ainv = 2.99e-7` | `< 1e-4` | **PASS** |
| 2. Exact `float64` Target-Column Hat-Matrix LOO `c_grid` (30 edges vs brute-force ridge LOO refit) | `max_diff_loo = 1.04e-7` | `< 1e-4` | **PASS** |
| 3. Zero-Shot 10-Hop Recursive Bidirectional SWR (2-hop training only) | Exact `ancestor`, `hops = 10`, `bidirectional_swr_collision` | exact | **PASS** |
| 4. Live Tolman Dynamic Detour (`stream_delete` bridge, 0 ms retrain) | `2 hops -> 5 hops`, `edit_ms = 0.99 ms` | exact | **PASS** |
| 5. Zero-Retraining Inductive Generalization (Partial & Fully-Disjoint) | `Partial MRR = 1.0000`, `Disjoint MRR = 1.0000` | `> 0.95` | **PASS** |
| 6. Native Predictive-Coding Contradiction & Cross-Type Audit (15% poison) | `AUROC = 0.9683` | `> 0.90` | **PASS** |

---

### 4.2 Benchmark 1: Arbitrary-Depth Systematic Compositional Generalization ($L = 2 \to 10$ Hops)

Result file: [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json)

> **Anti-Shortcut & Fair-Baseline Protocol**:
> - **Global Random Entity-ID Permutation**: ALL entity IDs in both `Kinship` and `$D_6$` are randomly permuted across the entire graph so numbering carries zero positional information.
> - **Strict Exact 2 Same-Distance Decoys on `$D_6$`**: Every single one of the `450` test chains has **exact 2 distinct same-distance length-$L$ decoy branches** (`50 × 3 × (2+…+10) = 8,100` exact test support edges; `assert len(endpoints_at_L) == 3`).
> - **Fair Frozen-Rule Original NSR**: Learns `W_RR`/`C` strictly on `train_only`, freezes rules, then encodes `train_only | test_support` + rebuilds ERZ readout CSR (`1.0000` at $L=2$!).

#### Suite 1B: Non-Abelian Dihedral Group $D_6$ (Globally Permuted + Exact 2 Decoys/Chain, 2-Hop Training Only)
- Training set: `8,250` edges from 2-hop triangles only (`hpr_train_sec = 0.144 s`, `660` binary rules); test support: exact **`8,100`** edges (`N = 16,800`).
- **Shortcut & Symbolic Controls across all 450 queries**:
  - **`min-entity-ID` endpoint heuristic**: **`30.89%`** (crushed from `100%`, matching chance!)
  - **Random same-distance endpoint baseline**: **`33.33%`** exact
  - **Empirical binary-table left-fold lookup**: **`100.00%`** Rel / **`100.00%`** Tail *(honest strong symbolic baseline on clean algebraic chains!)*

| Chain Length $L$ | HPR Rel-Top1 (%) | **HPR Tail-MRR (H@1)** | Fair NSR-2hop MRR | Fair NSR-3hop MRR |
|---:|---:|---:|---:|---:|
| $L = 2$ | **100.00%** | **1.0000 (100.0%)** | `1.0000` | `1.0000` |
| $L = 3$ | **100.00%** | **1.0000 (100.0%)** | `0.0002` | `0.0002` |
| $L = 4$ | **100.00%** | **1.0000 (100.0%)** | `0.0003` | `0.0003` |
| $L = 5$ | **100.00%** | **1.0000 (100.0%)** | `0.0013` | `0.0013` |
| $L = 6$ | **100.00%** | **1.0000 (100.0%)** | `0.0002` | `0.0002` |
| $L = 7$ | **100.00%** | **1.0000 (100.0%)** | `0.0003` | `0.0003` |
| $L = 8$ | **100.00%** | **1.0000 (100.0%)** | `0.0001` | `0.0001` |
| $L = 9$ | **100.00%** | **1.0000 (100.0%)** | `0.0007` | `0.0007` |
| $L = 10$ | **100.00%** | **1.0000 (100.0%)** | `0.0002` | `0.0002` |

**Concrete Auditable 10-Hop Bidirectional SWR Trace (Permuted Graph, `hpr_bench_long_horizon.json`)**:
Query `(12270, ?, 14984)` → Ground Truth & Prediction: **`ref3`** (`id=8`, `score = 0.1627`, `hops = 10`, midpoint `m = 8145`):
- **Forward SWR Wave (`12270 → 8145`, 5 hops)**: `12270 --ref0(5)--> 11752 --rot1(0)--> 5436 --ref0(5)--> 14424 --ref1(6)--> 12763 --ref1(6)--> 8145` ⇒ **`rot5`** (`id=4`, score `0.4462`).
- **Reverse SWR Wave (`8145 ← 14984`, 5 hops)**: `8145 --rot2(1)--> 13792 --ref1(6)--> 3563 --rot1(0)--> 12060 --rot2(1)--> 5152 --rot2(1)--> 14984` ⇒ **`ref4`** (`id=9`, score `0.4462`).
- **Midpoint Collision at `m = 8145`**: binary rule `(rot5 [4], ref4 [9] -> ref3 [8])` (`conf = 0.9615`).

#### Suite 1A: CLUTRR-Style Kinship Semigroup (Permuted IDs, Complete Side-Branch Valid-Tail Filter)
Trained on 25 compact 31-node trees (`0.627 s`, `508` binary rules); `3,600` test edges streamed in **`21.82 ms`**:

| Chain Length $L$ | HPR Tail-MRR (Forward Recursive) | HPR Tail H@1 (%) | HPR Bi-SWR Rel-Top1 (%) | Fair NSR-2hop / 3hop MRR |
|---:|---:|---:|---:|---:|
| $L = 2$ | **1.0000** | 100.0% | 100.0% | `1.0000` / `1.0000` |
| $L = 3$ | **1.0000** | 100.0% | 100.0% | `0.0006` / `0.0006` |
| $L = 4$ | **1.0000** | 100.0% | 100.0% | `0.0007` / `0.0007` |
| $L = 5$ | **1.0000** | 100.0% | 100.0% | `0.0014` / `0.0014` |
| $L = 6$ | **1.0000** | 100.0% | 100.0% | `0.0007` / `0.0007` |
| $L = 7$ | **1.0000** | 100.0% | 60.0%* | `0.0016` / `0.0016` |
| $L = 8$ | **1.0000** | 100.0% | 28.0%* | `0.0009` / `0.0009` |
| $L = 9$ | **1.0000** | 100.0% | 44.0%* | `0.0026` / `0.0026` |
| $L = 10$ | **1.0000** | 100.0% | 36.0%* | `0.0009` / `0.0009` |

*\*Note*: Fixing the missing `anchor_i < up` side-branch filter brings forward recursive tail prediction to **`1.0000` across ALL $L=2..10$**, whereas symmetric midpoint cuts (`Bi-SWR Rel-Top1`) still drop at $L\ge7$ on non-group semigroups when the midpoint crosses unseen leaf-to-leaf states (§6).

---

### 4.3 Benchmark 2: Real-Time $O(1)$ Streaming, Full Serving Budget & Factorized Drift

Result file: [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json) (all 7 KGs run under unified `consolidate_pc=True` config!)

#### Part A: Streaming Write Latency vs Old & Latest CUDA Incremental NSR + Cold/Warm Query Latency

> **Fair Comparison Against BOTH Old & Latest NSR Streaming Engines**: Earlier drafts only compared against the Dec 4 Python-indexed `NSR_Dynamic_Streaming` (`453 ms` / `1,197 ms` / `>20 min timeout`). Below we also include the repository's **latest CUDA-accelerated incremental NSR (`nsr_streaming_kernels.cu`, `docs/streaming-gpu-incremental-report.md` on RTX 3060)** which achieves `6.58–6.73 ms` single-fact updates with `0.21–0.65 s` init and bit-exact rule-table updates! Note that the two systems maintain different online state (CUDA NSR maintains exact 2-hop rule counts; HPR maintains live CA3 edges + exact `float64` Sherman–Morrison $T_r$, deferring batched GPU CSR repacking until the first GPU query).

| Dataset ($N$ / Train Edges) | Old Py NSR Write | **Latest CUDA NSR Init / Write** | **HPR Init** | **HPR Write Med (p95)** | **Cold `B=1` GPU Query (CSR Sync)** | **Warm `B=1` GPU Query** | **Warm `B=64` Batch (ms / q)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NATIONS` (`14` / `1.6K`) | — | — | `2.99 s` | **`0.79 ms`** (`1.10 ms`) | `0.062 s` | `17.73 ms` | `27.20 ms` (`0.42 ms/q`) |
| `KINSHIP` (`104` / `8.5K`) | — | — | `4.69 s` | **`0.63 ms`** (`0.74 ms`) | `0.022 s` | `13.48 ms` | `16.46 ms` (`0.26 ms/q`) |
| `WN18RR` (`40.6K` / `86.8K`) | `16.6 ms` | — | `4.96 s` | **`0.84 ms`** (`1.33 ms`) | `0.171 s` | `15.63 ms` | `22.19 ms` (`0.35 ms/q`) |
| `FB15K-237` (`14.5K` / `272K`) | `453 ms` | **`0.21 s` / `6.58 ms`** | `9.10 s` | **`0.64 ms`** (`0.76 ms`) | `0.620 s` | `16.80 ms` | `21.42 ms` (`0.33 ms/q`) |
| `CoDEx-L` (`78.0K` / `551K`) | `1,197 ms` | **`0.21 s` / `6.62 ms`** | `11.60 s` | **`0.62 ms`** (`0.82 ms`) | `0.848 s` | `5.86 ms` | `20.41 ms` (`0.32 ms/q`) |
| `YAGO3-10` (`123K` / `1.08M`) | — | — | `21.70 s` | **`0.63 ms`** (`0.75 ms`) | `1.839 s` | `10.21 ms` | `25.55 ms` (`0.40 ms/q`) |
| `Hetionet` (`45.2K` / `1.80M`) | `>20 min timeout` | **`0.65 s` / `6.73 ms`** | `24.00 s` | **`0.64 ms`** (`0.75 ms`) | `3.562 s` | `6.15 ms` | `19.20 ms` (`0.30 ms/q`) |

#### Part B & C: Tolman Dynamic Detours (50 Worlds) & Multi-Hop Belief Revision (100 Cases)
- **Tolman Detours**: `100.0%` initial 2-hop shortcut, **`100.0%`** post-bridge-deletion 4–6-hop rerouting (`edit median = 1.01 ms`, `live CA3 detour query = 0.24 ms` with zero CSR rebuild), **`100.0%`** new-shortcut discovery.
- **Live Fact Editing (`stream_edit`, `1.62 ms` median)**: **`100.0%`** stale 3-hop consequence retraction and **`100.0%`** new 3-hop propagation.

#### Part D: Factorized `+20%` Streaming Drift (Isolating Pure $\Phi_{\text{grid}}$ Spectral Refresh vs Full Model Refresh!)
Starting from 80% of training edges and streaming the remaining `+20%` via online CA3 + Sherman–Morrison $T_r$, we separately measure:
1. **`refresh_grid_only_100pct`**: refreshes **ONLY** $\Phi_{\text{grid}} / \Phi_{\text{sr}} / T_r$ on 100% edges while keeping `W_RR`, `C`, `Psi_role/mu`, and `W_pc` **frozen at 80%** — isolating pure spectral basis drift;
2. **`full_sleep_refresh_100pct`**: full refit on 100% edges (refreshing all modules).

| Dataset | Base (`80%`) | `+1%` | `+5%` | `+10%` | Stream `+20%` | **Grid-Only Refresh (`sec`)** | **Pure Grid Drift Gap** | **Full Refresh (`sec`)** | **Total Full-Refresh Gap** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` | `0.7768` | `0.7784` | `0.7899` | `0.7974` | `0.8269` | `0.8258` (`0.08 s`) | **`-0.0011`** *(~0 grid drift!)* | `0.8452` (`4.52 s`) | **`+0.0183`** *(from `W_RR/C/W_pc`)* |
| `WN18RR` | `0.3602` | `0.3656` | `0.3779` | `0.3947` | `0.4320` | **`0.4468`** (`0.51 s`) | **`+0.0148`** *(100% pure grid drift!)* | `0.4454` (`5.36 s`) | **`+0.0134`** |

This factorization reveals a clean mechanistic contrast: on discrete-dominated `KINSHIP`, refreshing $\Phi_{\text{grid}}$ alone changes MRR by `-0.0011` (the `+0.0183` full-refresh gain comes from updating `W_RR/C/W_pc`), whereas on sparse `WN18RR`, a **`0.51 s` grid-only refresh (`0.4320 → 0.4468`) recovers 100% of the drift gap** without touching `W_RR`, `C`, roles, or `W_pc`!

---

### 4.4 Benchmark 3: Leak-Free Zero-Retraining Inductive Unseen-Entity Reasoning

Result file: [`hpr_bench_inductive.json`](../NSR/Results/hpr_bench_inductive.json)

> **Strict Anti-Leakage & Fair-Baseline Protocol**: Part A evaluates **strictly on official `test` edges** touching held-out entities; Part B splits test-graph edges by **unordered canonical pairs `(min(h, t), max(h, t))`** with **runtime-computed & asserted `0.0%` entity overlap and `0.0%` canonical-pair leakage**. Both compare against `NSR Fair Frozen-Rules` receiving identical `support_edges`.

#### Part A: Partial-Inductive on Real KGs (20% Held-Out Entities, Official `test` Only)

| Dataset | Held-Out (`test` Q) | Proj Time (vs Oracle) | NSR (No Sup) | **NSR Fair Frozen** | HPR Ripple (Cov) | HPR Map (Cov) | **HPR Full (H@10)** | Oracle Retrain | **Retention** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` | 20 (`370`) | `0.109 s` (`5.04 s`) | `0.0372` | `0.4105` (`86.0%`) | `0.8394` (`100.0%`) | `0.1794` (`100.0%`) | **`0.8236`** (`98.9%`) | `0.8535` | **96.5%** |
| `WN18RR` | 6,771 (`926`) | **`0.307 s`** (`4.83 s`) | `0.0002` | `0.0434` (`5.1%`) | `0.4501` (`49.2%`) | `0.1885` (`100.0%`) | **`0.4852`** (`54.1%`) | `0.4838` | **100.3%** |
| `FB15K-237` | 2,828 (`7,116`) | **`1.058 s`** (`9.90 s`) | `0.0009` | `0.2029` (`29.9%`) | `0.2530` (`63.5%`) | `0.3149` (`99.6%`) | **`0.3498`** (`54.8%`) | `0.3642` | **96.1%** |

#### Part B: Fully-Inductive Disjoint Graphs (Runtime-Verified `0.0%` Entity & `0.0%` Pair Leakage)

| Disjoint Benchmark | Train → Disjoint Test (`Q`) | Proj Time | **NSR Fair Frozen** | HPR Ripple (Cov) | HPR Role+SR (Cov) | **HPR Full Zero-Shot MRR (H@1 / H@10 / Cov)** |
|---|---|---:|---:|---:|---:|---:|
| `KINSHIP-Disjoint` | `52` → `52` unseen (`661`) | `0.016 s` | `0.5562` (`97.1%`) | `0.6742` (`99.2%`) | `0.0612` (`99.8%`) | **`0.6736`** (`50.1%` / `98.9%` / `99.8%`) |
| `WN18RR-Disjoint` | `3,000` → `2,000` (`272`) | `0.052 s` | `0.0076` (`1.1%`) | `0.0583` (`7.0%`) | **`0.1637`** (`94.1%`) | **`0.1998`** (`13.2%` / `30.5%` / `94.1%`) |

---

### 4.5 Benchmark 4: Standard 8-KG Link Prediction, Bidirectional Breakdown & External Context

Result files: [`hpr_bench_std5.json`](../NSR/Results/hpr_bench_std5.json), [`hpr_bench_codexl.json`](../NSR/Results/hpr_bench_codexl.json), [`hpr_bench_db100k.json`](../NSR/Results/hpr_bench_db100k.json), [`hpr_bench_hetionet.json`](../NSR/Results/hpr_bench_hetionet.json), [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json)

#### Table 4.5A: 8-KG Filtered Tail-Only Link Prediction (3-Seed Means `± std`, Exact Test Query Counts)

| Dataset (`n_test_eval`) | Pure Dyn NSR 2-Hop / 3-Hop | NSR Paper / Simp+FB* | **HPR 3-Seed MRR (±std)** | **HPR H@1 / H@3 / H@10** | **HPR Cov** | **Train / Eval (T4)** | **Peak VRAM** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NATIONS` (`201`) | **0.8188** / 0.6660 | `0.8142` / — | `0.7776 ± 0.0000` | `65.2 / 91.0 / 100.0` | **100.0%** | `2.0 s / 0.06 s` | `0.09 GB` |
| `KINSHIP` (`1,074`) | 0.6528 / 0.6330 | `0.6515` / — | **`0.8452 ± 0.0000`** | **`76.6 / 90.6 / 98.4`** | **99.8%** | `4.9 s / 0.25 s` | `0.12 GB` |
| `WN18RR` (`2,924`) | 0.3941 / 0.3962 | `0.4720` / `0.4795` | **`0.4469 ± 0.0011`** | **`41.6 / 45.0 / 51.8`** | **100.0%** | `5.0 s / 0.88 s` | `0.58 GB` |
| `FB15K-237` (`20,438`) | 0.2257 / 0.3020 (`0.3423` relx) | `0.3649` / `0.2636` | **`0.3770 ± 0.0009`** | **`28.6 / 41.4 / 55.7`** | **99.6%** | `10.0 s / 4.79 s` | `1.67 GB` |
| `YAGO3-10` (`4,982`) | 0.5084 / 0.5204 | `0.5893` / `0.5881` | **`0.6303 ± 0.0008`** | **`55.6 / 68.3 / 75.9`** | **100.0%** | `21.9 s / 2.42 s` | `1.70 GB` |
| `CoDEx-L` (`2,996`)† | 0.1489 / 0.1684 (`22.1%` Cov) | — | **`0.4758 ± 0.0015`** | **`41.0 / 50.5 / 60.5`** | **99.8%** | `11.7 s / 1.12 s` | `1.18 GB` |
| `DB100K` (`2,606`)† | 0.2381 / 0.2747 (`38.9%` Cov) | — | **`0.4933 ± 0.0068`** | **`40.3 / 54.6 / 65.8`** | **99.5%** | `16.3 s / 1.11 s` | `5.62 GB` |
| `Hetionet` (`4,390`)† | 0.0406 / 0.0782 (`32.2%` Cov) | — | **`0.1667 ± 0.0027`** | **`11.8 / 18.1 / 26.0`** | **99.9%** | `25.3 s / 3.44 s` | `0.94 GB` |

*Notes*: The 5 standard KGs (`NATIONS`–`YAGO3-10`) are freshly re-run 3-seed means after the Depth-2 LOO & Depth-3 non-backtracking fixes (`hpr_bench_std5.json`). `†` The 3 large KGs (`CoDEx-L`, `DB100K`, `Hetionet`) are from commit `6647f6a` (`hpr_bench_{codexl,db100k,hetionet}.json`) prior to the Depth-2 LOO patch. `*` `NSR_Simplified + Fallback` uses non-dynamical `Concepts_Fallback + tail_fallback` ([`docs/dynamic-nsr-progress-report.md`](dynamic-nsr-progress-report.md)).

#### Table 4.5B: Bidirectional Head + Tail, Macro-Relation & Reachable/Unreachable Breakdown (Seed 42, `hpr_bench_bidir_and_audit.json`)

| Dataset | Tail-Only MRR | Head-Only MRR | **Mean(H+T) MRR (H@10)** | Tail Macro-Rel MRR | Discrete-Reachable (% / MRR) | **Discrete-Unreachable (% / MRR / H@10)** |
|---|---:|---:|---:|---:|---:|---:|
| `NATIONS` | `0.7776` | `0.7184` | **`0.7480`** (`99.8%`) | `0.7597` | `100.0%` / `0.7776` | `0.0%` / — |
| `KINSHIP` | `0.8452` | `0.8270` | **`0.8361`** (`98.5%`) | `0.8211` | `100.0%` / `0.8452` | `0.0%` / — |
| `WN18RR` | `0.4454` | `0.4296` | **`0.4375`** (`50.3%`) | `0.4261` | `44.2%` / `0.9140` | **`55.8%` / `0.0738` (`H@10 17.8%`)** |
| `FB15K-237` | `0.3769` | `0.1802` | **`0.2786`** (`43.4%`) | `0.4178` | `64.4%` / `0.4542` | **`35.6%` / `0.2371` (`H@10 37.6%`)** |
| `YAGO3-10` | `0.6298` | `0.3006` | **`0.4652`** (`63.5%`) | `0.4299` | `66.2%` / `0.8222` | **`33.8%` / `0.2534` (`H@10 37.7%`)** |

#### Table 4.5C: 4-Subsystem Ablation Study (Seed 42 Snapshot from `6647f6a`, Shared Channel Weights)

| Ablation Variant | `KINSHIP` MRR (Cov) | `WN18RR` MRR (Cov) | `FB15K-237` MRR (Cov) | `YAGO3-10` MRR (Cov) |
|---|---:|---:|---:|---:|
| 1. `CA3_only` ($W_{RR}^+ + W_{RR}^-$) | `0.6058` (`74.0%`) | `0.3713` (`37.1%`) | `0.0001` (`0.0%`) | `0.4656` (`55.7%`) |
| 2. `Discrete (CA3 + PFC-BG Ripple)` | `0.8445` (`99.8%`) | `0.4048` (`44.3%`) | `0.2704` (`64.4%`) | `0.5231` (`66.2%`) |
| 3. `Continuous (CA1-EC Grid + SR + Role)` | `0.0591` (`100.0%`) | `0.2662` (`100.0%`) | `0.3731` (`99.6%`) | `0.2988` (`100.0%`) |
| 4. `HPR Dual-Stream (Fixed Prior)` | `0.8237` (`99.8%`) | `0.4440` (`100.0%`) | `0.3760` (`99.6%`) | `0.6257` (`100.0%`) |
| 5. **`HPR Full (+ Local 3-Factor PC)`** | **`0.8440`** (`99.8%`) | **`0.4454`** (`100.0%`) | **`0.3766`** (`99.6%`) | **`0.6297`** (`100.0%`) |

*(Caveat: Single-stream rows 2–3 reuse shared prior channel weights rather than independent out-of-fold per-stream refits; notice also that fixed-prior fusion row 4 already captures >99% of Full HPR on `WN18RR`/`FB15K-237`/`YAGO3-10`.)*

---

### 4.6 Benchmark 5: Exact-Base-Rate Native Contradiction Audit (with 2 Baselines)

Result files: [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json) & [`hpr_bench_audit.json`](../NSR/Results/hpr_bench_audit.json)

Synthetic poison excludes **all known edges in `train | valid | test`**; large graphs use uniform 30,000-edge subsampling preserving true `~9.1% / ~16.9%` base rate.

| Dataset (Poison) | True Base Rate | **HPR AUROC** | Deg / Excl AUROC | **HPR AP** | Deg / Excl AP | **HPR P@K (Enrich)** | Deg / Excl P@K | Poisoned → Pruned MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` (10%) | `9.09%` | **`0.9045`** | `0.4464` / `0.7360` | **`0.6075`** | `0.0796` / `0.3363` | **`54.6%` (`6.00×`)** | `7.3%` / `41.3%` | `0.7312` → **`0.7816`** (`+0.0504`) |
| `KINSHIP` (20%) | `16.66%` | **`0.8822`** | `0.4625` / `0.6189` | **`0.6271`** | `0.1510` / `0.2517` | **`59.5%` (`3.57×`)** | `13.6%` / `30.8%` | `0.6903` → **`0.7101`** (`+0.0198`) |
| `WN18RR` (10%) | `9.11%` | **`0.6927`** | `0.5820` / `0.6224` | **`0.2332`** | `0.1118` / `0.2286` | `29.6%` (`3.25×`) | `10.4%` / `30.7%` | `0.4214` |
| `WN18RR` (20%) | `17.00%` | **`0.6647`** | `0.5850` / `0.6213` | **`0.3218`** | `0.2067` / `0.3112` | `33.2%` (`1.95×`) | `23.3%` / `35.2%` | `0.4132` |
| `FB15K-237` (10%) | `9.21%` | **`0.7812`** | `0.6852` / `0.6386` | **`0.2781`** | `0.2243` / `0.2465` | `31.7%` (`3.44×`) | `28.7%` / `33.2%` | `0.3649` |
| `FB15K-237` (20%) | `16.93%` | **`0.7426`** | `0.6803` / `0.6257` | `0.3536` | **`0.3538`** / `0.3216` | `32.3%` (`1.91×`) | **`38.6%`** / `36.1%` | `0.3575` |

HPR wins **AUROC across all 6 settings** (`+0.0434` on `WN18RR 20% vs Excl` up to `+0.4581` on `KINSHIP 10% vs Degree`), and beats both baselines in AP on 5/6 settings (matching Degree within `-0.0002` on `FB15K-237 20%`).

---

## 5. Pure Coupled Local Neural Dynamics (`HPRFaithfulDynamics`)

Implemented in [`NSR/hpr/faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py) and verified on Tesla T4 ([`NSR/hpr/verify_faithful_dynamics.py`](../NSR/hpr/verify_faithful_dynamics.py), result file [`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json), interactive schematic [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)):

1. **Oversampled Local Oja Grid + Local Recurrent Mode Selection (ZERO `qr`/`eigh`/`svd`)**:
   - Uses $k_{\text{sub}} = N$ when $N \le d + 32$, else $k_{\text{sub}} = \min(N, d + \text{grid\_oversample})$ under $P_{\text{lazy}}^2$ diffusion + local Oja lateral inhibition (with max-diagonal-column initialization + Gershgorin upper bound safeguarding against orthogonal-to-all-ones scaling counterexamples), followed by local $H_{\text{sub}}^4$ mode selection and `n_steps=128` Bellman SR series (`<0.003%` truncation error at $\gamma=0.92$).
   - **Verified on T4**: `‖VᵀV − I‖ = 1.20e-7`, adversarial orthogonal-to-all-ones scaling `ortho_err = 1.20e-7`, `KINSHIP(d=102)` Grid Gram `r = 0.996661` / SR Gram `r = 0.996625`, and gapped strict-truncation graph **`N=120, d=12, grid_oversample=20 (k_sub=32)` vs `eigh`: `r = 1.000000`**. *(Caveat: finite-step `H_sub^4`+Oja can still show residual subspace error on tightly clustered or near-zero spectra without explicit convergence stopping.)*
2. **Offline = Online Single-Pass Local `float64` FORCE-RLS (ZERO `cholesky`/`inv`/`solve`)**:
   - **Verified parity vs `float64` Cholesky**: offline `max_diff_T = 0.00e+00`, `max_diff_P = 2.44e-15` (`0.751 s`); online `stream_update_local_force` `max_diff_T = 2.27e-13`, `max_diff_P = 2.44e-15`!
3. **GPU Sparse-Tensor SWR Waves (ZERO `dict` Beam Search, ZERO Delegation to `pfc_bg`)**:
   - Single-query `run_bidirectional_swr_wave` (forward/reverse half-waves): **`100.00%`** across `D_6 L=2..10` with strict non-backtracking **`[3, 3, 3, 3, 3]`** (1 true + 2 exact decoys) / `[1, 1, 1, 1, 1]` / `n_midpoint_collisions = 1`.
   - Batched `_swr_tail_wave_batch_gpu` (`for tau in range(2, L+1)` with constant `per_q_cap = 512` + deterministic tie-breaking): verified **`B=1 vs B=16` batch-size invariance** (`rel_diff = 1.31e-6` on `NATIONS`, `2.2e-7` on `KINSHIP`, **`0.00e+00`** on `WN18RR`).
4. **Nonlinear Coupled Cortical–CA1 Competitive Attractor ODE**:
   - Over the Top-$K_{\text{cand}} = 64$ competing entities per query, builds an explicitly symmetrized cross-entity lateral coupling matrix from the **symmetrically degree-normalized** CA1 multi-scale SR similarity $S_{\text{norm}} = D_S^{-1/2} S_{\text{raw}}^{\text{zero-diag}} D_S^{-1/2}$:
     $$W_{\text{lat}} = \frac{1}{2}(M + M^\top), \qquad M = 0.14\, S_{\text{norm}} - \frac{0.08}{K_{\text{cand}}}(\mathbf{1}\mathbf{1}^\top - I_{K_{\text{cand}}})$$
   - Integrates $\frac{d\mathbf{v}}{dt} = -\mathbf{v} + I_{\text{tot}} + W_{\text{lat}}\,\mathrm{ReLU}(\mathbf{v})$ for 20 ticks ($\Delta t = 0.25$), monotonically descending Cohen–Grossberg Energy $E_{\text{CG}}(\mathbf{r}) = \frac{1}{2}\|\mathbf{r}\|^2 - \frac{1}{2}\mathbf{r}^\top W_{\text{lat}}\mathbf{r} - I_{\text{tot}}^\top \mathbf{r}$.

| Dataset | Fast `HPRModel` MRR (H@10) | Faithful Pre-ODE MRR | **Faithful Post-ODE MRR (H@10)** | ODE $\Delta$ MRR | Non-Collinear Dev (`CA1-S_norm-Only`) / Top-1 Flips | Batch-Inv Diff (`B=1 vs 16`) | $E_{\text{CG}}(0 \to 20)$ | Train / Eval (T4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NATIONS` | `0.7776` (`100.0%`) | `0.7720` | `0.7707` (`100.0%`) | `-0.0012` | `0.0305` (`0.0684`) / `0.0%` | `1.31e-6` | `0.00 → -48.16` | `13.6 s / 0.84 s` |
| `KINSHIP` | `0.8452` (`98.4%`) | `0.8253` | `0.8240` (`98.0%`) | `-0.0013` | `0.0301` (`0.0643`) / `3.1%` | `2.20e-7` | `0.00 → -85.58` | `43.9 s / 3.07 s` |
| `WN18RR` (`d=128`) | `0.4434` (`50.9%`) | `0.4639` | **`0.4637` (`52.5%`)** | `-0.0003` | `0.0158` (`0.0290`) / `4.7%` | **`0.00e+00`** | `0.00 → -53.44` | `33.6 s / 1.10 s` |

> **Honest Interpretation**: Ablating `beta_inh = 0` confirms that the data-dependent CA1 $S_{\text{norm}}$ coupling *alone* produces `2.9%–6.8%` non-collinear deviation (proving cross-entity attractor dynamics are not merely uniform inhibition). However, its net effect on MRR is near-neutral (`-0.0003` to `-0.0013`), and serial single-pass FORCE-RLS makes `HPRFaithfulDynamics` `6.8–8.9×` slower to train than `HPRModel` (`13.6–43.9 s` vs `2.0–5.0 s`).

---

## 6. Honest Limitations & Next-Phase Research Roadmap (CCF-A Path)

1. **Ultra-Small Dense Graphs (`NATIONS`, $N=14$)**: HPR (`0.7776` tail, `0.7480` bidir) trails Original NSR-2hop (`0.8188`).
2. **Blind Cut-Schedule Selection on Non-Group Semigroups**: On `Kinship` ($L \ge 7$), balanced midpoint cuts degrade (`28–60%`) while forward tail chaining stays `100.0%`. Selecting the cut/direction blindly using only observed graph/rule signals remains open work.
3. **True Cognitive-Map-Guided Discrete Search (Highest-Value Next Innovation)**: Currently HPR's discrete SWR and continuous CA1–EC streams run in parallel and fuse at the cortical readout (where fixed weights come within `~0.001–0.005` of learned weights). Making the continuous CA1–EC map **actively guide discrete SWR search** (heuristic A*/value-guided frontier expansion, depth stopping, and bidirectional pruning) and feeding verified symbolic paths back to refine map predictions will turn HPR into a genuinely coupled solver that simple static ensembles cannot replicate.
4. **Paper-Grade Multi-Seed & Out-of-Fold Ablations**: Re-fitting each single stream independently out-of-fold, adding linear rankers / relation-frequency / `AnyBURL` on identical splits, and reporting 5-seed confidence intervals across multiple inductive splits.
5. **Cold Batched CSR Sync & Convergence Safeguards**: Cold GPU queries after streaming writes still pay `0.02–3.56 s` for lazy CSR repacking (requiring async double-buffering in production), and `H_sub^4`+Oja needs residual convergence checks on clustered spectra.

---

## 7. Reproducibility & File Index

All modules and benchmarks are self-contained inside [`NSR/hpr/`](../NSR/hpr/):
- Core architecture: [`config.py`](../NSR/hpr/config.py), [`ca3_memory.py`](../NSR/hpr/ca3_memory.py), [`ca1_ec_map.py`](../NSR/hpr/ca1_ec_map.py), [`pfc_bg_ripple.py`](../NSR/hpr/pfc_bg_ripple.py), [`pc_cortex.py`](../NSR/hpr/pc_cortex.py), [`model.py`](../NSR/hpr/model.py), [`faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py)
- Verification & benchmarks: [`verify_hpr.py`](../NSR/hpr/verify_hpr.py), [`verify_faithful_dynamics.py`](../NSR/hpr/verify_faithful_dynamics.py), [`bench_long_horizon.py`](../NSR/hpr/bench_long_horizon.py), [`bench_streaming_detour.py`](../NSR/hpr/bench_streaming_detour.py), [`bench_inductive.py`](../NSR/hpr/bench_inductive.py), [`bench_standard_kgs.py`](../NSR/hpr/bench_standard_kgs.py)
- Interactive coupled-dynamics diagram: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)
- Saved GPU benchmark artifacts: [`NSR/Results/hpr_*.json`](../NSR/Results/)
- Preserved pre-audit v1 snapshot: Git tag `archive/hpr-v1-1d1fc24` (`1d1fc24`)
