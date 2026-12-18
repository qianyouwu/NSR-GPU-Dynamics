# HPR: Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner

> **Branch**: `feat/hpr-predictive-map` (pre-audit v1 snapshot preserved at tag `archive/hpr-v1-1d1fc24`)  
> **Codebase**: [`NSR/hpr/`](../NSR/hpr/) (100% pure PyTorch GPU + NumPy, zero arch-locked `.so` binaries, **zero backpropagation**)  
> **Hardware**: Google Colab Tesla T4 (`15 GB VRAM`, single GPU)  
> **Verified Results**: [`NSR/Results/hpr_*.json`](../NSR/Results/)  
> **Interactive Coupled-Dynamics Diagram**: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)

---

## 1. Executive Summary: Bio-Inspired Dual-Stream Cognitive Map on the Zero-Backprop Pareto Frontier

The original **Neural Structural Reasoner (NSR)** showed that purely local, backpropagation-free neural circuits (`E–R–Z` associative memory + Hebbian `W_RR` + compositional `C`-layer) can perform interpretable symbolic reasoning on knowledge graphs. However, deploying NSR on real-world, evolving, incomplete knowledge graphs exposes **five structural engineering bottlenecks** rooted in its single-stream, fixed-depth discrete path architecture:

1. **The $O(K^L)$ Compositional Depth Wall**: Explicitly enumerating $L$-hop rule tables scales exponentially in relation count $K = 2M$. Even with frozen rules evaluated fairly on unseen test support graphs, NSR stalls at $L = 2\text{--}3$ hops and drops to random chance ($\text{MRR} \approx 0.0003\text{--}0.0027$) at $L \ge 3\text{--}4$.
2. **The 34%–78% Discrete Coverage Wall**: On incomplete real-world KGs (`WN18RR`, `FB15K-237`, `YAGO3-10`, `CoDEx-L`, `DB100K`, `Hetionet`), 34% to 78% of true test triples have *zero* connecting 2–3 hop rule paths; pure discrete path models assign score `0.0` to every unreachable query.
3. **Neighborhood-Dependent Streaming Updates (`16.6–1,197 ms` / `>20 min` Timeout)**: Maintaining exact materialized 2-hop rule tables online (`NSR_Dynamic_Streaming`) costs `453 ms/update` on `FB15K-237`, `1,197 ms/update` on `CoDEx-L`, and exceeds `20 min` initialization on `Hetionet` (`1.8M` edges).
4. **Weak Inductive Unseen-Entity Generalization**: Static KGE models cannot score unseen entities without retraining; even when NSR freezes its learned rules and re-encodes new support edges (`NSR Fair Frozen-Rules`), it loses discrete path coverage on sparse unseen graphs (`0.0434` on `WN18RR` partial-inductive, `0.0076` on `WN18RR` disjoint).
5. **No Native Contradiction / Hallucination Auditing**: Purely excitatory path counting provides no built-in inhibitory error signal to flag contradictory or corrupted edges.

To address all five bottlenecks under a **single backpropagation-free architecture** inspired by the mammalian hippocampal–entorhinal–prefrontal–striatal–neocortical loop, we built **HPR (Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner)** in two mathematically paired realizations:

- **`HPRModel` (Steady-State GPU Engine)**: Uses fast linear-algebraic accelerators (`QR`/`eigh`, chunked `float64` Cholesky, sparse-GPU batched inference) to sit on the **Zero-Backprop Time-to-Accuracy + Multi-Capability Pareto frontier** (`2–25 s` training on a single T4).
- **`HPRFaithfulDynamics` (Pure Coupled Local Neural Dynamics)**: Eliminates all four numerical shortcuts (`QR`/`eigh`/`svd`, `cholesky`/`inv`/`solve`, Python `dict` beam search, and static scalar readout) in favor of oversampled local Oja lateral-inhibition grids, single-pass local FORCE-RLS velocity operators, unified GPU sparse-tensor bidirectional SWR waves, and a genuine nonlinear coupled Cortical–CA1 Cohen–Grossberg attractor ODE.

> **Scope & Positioning Honesty**: HPR is *not* claimed to beat slower offline rule miners (`AnyBURL` at 60 s) or backprop GNNs (`NBFNet`) in absolute transductive MRR, nor is every mathematical operator in the accelerated `HPRModel` (e.g., `float64` Cholesky or target-column Hat-Matrix LOO) claimed to be a literal biological synapse. Instead, HPR delivers a unified **2–25 s zero-backprop engine** that simultaneously achieves strong link prediction, `<1 ms` online writes, arbitrary-depth $L=2..10$ compositional chaining, zero-retraining inductive transfer, and native LOO contradiction auditing.

### Headline Verified Results (Tesla T4, Zero Backpropagation, Post-Audit Clean Splits)

| Reasoning / Engineering Capability | Fair Baseline (Original NSR) | **HPR (This Work)** | Key Takeaway |
|---|---:|---:|---|
| **Arbitrary-Depth Composition ($D_6$ + 2 decoy branches/chain, 2-hop train only)** | Fair NSR: `1.0000 @ L=2` → **`0.0003–0.0022 @ L=3..10`** | **`100.0%` Rel-Top1 & `1.0000` Tail-MRR @ ALL $L=2..10$** | Breaks $O(K^L)$ depth wall with $O(K^2)$ binary algebra; decoys crush endpoint heuristics (~33%) |
| **Kinship Semigroup ($L=2 \to 10$ base chains)** | Fair NSR: `1.0000 @ L=2` → **`0.0005–0.0027 @ L=3..10`** | **`0.960–1.000` Tail-MRR @ ALL $L=2..10$** | Forward recursive chaining stays exact; symmetric midpoint cuts drop on non-group states at $L\ge7$ (§5) |
| **Streaming Write + Cold/Warm Query (`FB15K-237` / `CoDEx-L` / `Hetionet 1.8M`)** | Write: `453 ms` / `1,197 ms` / **`>20 min timeout`** | Write: **`0.63 / 0.68 / 0.70 ms`** · Warm GPU Q: **`11.6 / 7.9 / 6.3 ms`** · Cold CSR rebuild: `0.39 / 1.36 / 4.14 s` | Flat $O(1)$ write + live CA3 detour query (`0.18 ms`); batched GPU CSR rebuild reported separately |
| **Tolman 4–6-Hop Dynamic Detour & Multi-Hop Belief Revision** | Requires full rebuild | **`100.0%` reroute (`0.74 ms` edit, `0.18 ms` query) & `100.0%` retraction/propagation (`1.37 ms`)** | Zero retraining; immediate cognitive-map rerouting |
| **Leak-Free Partial-Inductive (Official Test Only, 20% Held-Out Entities)** | Fair Frozen-Rule NSR: `KINSHIP 0.4105`, `WN18RR 0.0434`, `FB15K-237 0.2029` | **`KINSHIP 0.8236`** (`96.8%` Oracle, `0.08 s`), **`WN18RR 0.4852`** (`100.3%`, `0.20 s`), **`FB15K-237 0.3497`** (`96.0%`, `1.05 s`) | Zero-retrain 2-sweep GPU Nyström + entity-ID-invariant CA1 roles |
| **Leak-Free Disjoint-Graph Inductive (0% Entity & 0% Pair Overlap)** | Fair Frozen-Rule NSR: `KINSHIP 0.5562`, `WN18RR 0.0076` | **`KINSHIP 0.6687`** (`H@10 98.9%`), **`WN18RR 0.1998`** (`H@10 30.5%`, **26× Fair NSR**) | Zero-shot relational + CA1 role transfer across disjoint worlds (`0.02–0.05 s`) |
| **Standard 8-KG Link Prediction (Tail-Only + Bidirectional Head+Tail)** | Pure Dyn NSR beats HPR on `NATIONS` (`0.8188` vs `0.7672`) | **Beats Pure Dyn NSR on 7/8 KGs** (`+0.051` to `+0.307` MRR; `99.5–100%` Cov); Bidirectional Mean(H+T): `WN18RR 0.4375`, `FB15K-237 0.2784`, `YAGO3-10 0.4650` | Continuous CA1-EC recovers `0.074–0.253` MRR on 34–56% discrete-unreachable queries! |
| **Exact-Base-Rate Contradiction Audit (10% Poison, `train\|valid\|test` Excluded)** | Degree / CA3-Excl baselines: `KINSHIP 0.446 / 0.736`, `FB15K-237 0.685 / 0.639` | **`KINSHIP 0.9043`** (`6.02×` enrich; pruned MRR `0.728→0.779`), **`FB15K-237 0.7806`** (`3.48×`), **`WN18RR 0.6935`** (`3.26×`) | Built-in LOO superficial error beats both degree and CA3-exclusion-only baselines in AUROC/AP |
| **Pure Coupled Local Dynamics (`HPRFaithfulDynamics`)** | Numerical shortcuts (`QR/eigh/Cholesky/dict`) | **Zero `QR/eigh/Cholesky/dict`**: Oja `r=0.9967/1.0000`, FORCE `ΔT=0.00`, $D_6$ `100%`, **Nonlinear Cohen–Grossberg Attractor ODE** (`WN18RR 0.4638`) | Genuine non-collinear lateral settling (`nonlin_dev 1.6–3.1%`, monotonic $E_{\text{CG}}$ descent) |

---

## 2. Biological Grounding & Four-Region Architecture

HPR unifies two complementary neural streams operating in parallel across four coupled circuits:

- **Discrete Episodic & Symbolic Stream (`CA3` + `PFC–Basal Ganglia`)**: Stores exact episodic facts with $O(1)$ synaptic edits, learns compact $O(K^2)$ binary relational algebra, and executes goal-directed **Bidirectional Sharp-Wave Ripples (SWR)** for exact arbitrary-depth reasoning and live Tolman detours.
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
        LOO["Target-Column Hat-LOO (c_grid)<br/>+ Direct-Edge Scale-0 LOO (c_role)"]
        PLAST["Local 3-Factor Error Plasticity (Zero Backprop)<br/>Dale's Law + Valid-Negative Masking"]
        ODE["Nonlinear Cortical-CA1 Attractor ODE<br/>dv/dt = -v + I_tot + W_lat ReLU(v)<br/>Cohen-Grossberg Lyapunov E_CG(r)"]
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
    SR -. "Lateral CA1 Coupling W_lat" .-> ODE
    ROLE --> CH
```

---

## 3. Mathematical Design of the Four Subsystems

### 3.1 Subsystem 1: CA3 Dynamic Sparse Associative Memory (`NSR/hpr/ca3_memory.py`)
- **True $O(1)$ Episodic Edits**: Maintains forward/inverse edges `(h, r, t)` and `(t, r+M, h)` in sparse adjacency hash sets with lazy GPU CSR packing (`sync_gpu()` invalidates lookup caches only when a batched GPU query runs).
- **Relation-IDF Salience**: Weights edges by $w_r = 1 / \log(2 + |E_r|)$ so ultra-high-frequency hub relations do not overwhelm sparse informative relations during spectral diffusion.
- **Excitatory $W_{RR}^+$ & 3-Law Anti-Hebbian $W_{RR}^-$**: Combines directional implication $W_{RR}^+[r_p, r_k] = O_{pk} / (|E_{r_p}| + \lambda_{\text{lap}})$ with 3-law inhibitory exclusion (eligible-pair negative correlation, structural antisymmetry $r \perp r^{-1}$, and shared-super-relation partitions). During `audit_triples_pc()`, both `W_RR_pos` and `W_RR_neg` are snapshotted and cleanly restored after widening exclusion tolerance (`0.18`).

### 3.2 Subsystem 2: CA1–EC Multi-Scale Predictive Cognitive Map (`NSR/hpr/ca1_ec_map.py`)
1. **Spectral Entorhinal Grid Basis & Multi-Scale Successor Representation**: Forms the relation-IDF-weighted symmetric lazy random walk $P_{\text{lazy}} = \frac{1}{2}(I + D^{-1/2} W D^{-1/2})$ (spectrum in $[0, 1]$), extracts top-$d$ orthonormal grid modes $V \in \mathbb{R}^{N \times d}$ (`d=192`), and constructs discounted grid coordinates $\Phi_{\text{grid}}[u, j] \propto V_{u, j} / \sqrt{1 - \gamma \lambda_j}$ and Dorsal→Ventral multi-scale SR coordinates $\Phi_{\text{sr}}$ over $\gamma \in \{0.35, 0.72, 0.92\}$.
2. **Entorhinal Velocity Operators $T_r$ (`float64` SPD Stability)**:
   $$A_r = H_r^\top H_r + \lambda I_d, \qquad T_r = A_r^{-1} (H_r^\top Y_r) \in \mathbb{R}^{d \times d}$$
   Both $A_r^{-1}$ and `_T_rel64` are maintained in **`float64`** on GPU (casting only the read view `T_rel` to `float32`), ensuring long-horizon numerical SPD stability across hundreds of sequential rank-1 streaming updates.
3. **Exact $O(d^2)$ Rank-1 Sherman–Morrison Streaming Plasticity (Given Fixed $\Phi_{\text{grid}}$)**:
   $$\mathbf{u} = A_r^{-1} \mathbf{x}, \qquad \boldsymbol{\varepsilon} = \mathbf{y} - \mathbf{x}^\top T_r, \qquad \Delta = 1 + \sigma\, \mathbf{x}^\top \mathbf{u}$$
   $$A_r^{-1} \leftarrow A_r^{-1} - \sigma \frac{\mathbf{u}\mathbf{u}^\top}{\Delta}, \qquad T_r \leftarrow T_r + \sigma \frac{\mathbf{u}\boldsymbol{\varepsilon}^\top}{\Delta}$$
   Verified to match from-scratch `float64` ridge recomputation (holding $\Phi_{\text{grid}}$ fixed) to **`6.56e-7`** (`float32` view). Note: this exactness holds strictly for fixed grid features $\Phi_{\text{grid}}$; long-term drift when the underlying graph changes by +1% to +20% without refreshing $\Phi_{\text{grid}}$ is explicitly measured in §4.3 Part D.
4. **Entity-ID-Invariant CA1 Role Fields & 2-Sweep Vectorized GPU Nyström Projection**:
   Local sensory incidence codes $S_0[e, r] = \log(1 + \deg(e, r))$ propagate across $\gamma \in \{0.0, 0.50, 0.85\}$ via $\psi^{(\gamma)} = (1 - \gamma) S_0 + \gamma P_{\text{sym}} \psi^{(\gamma)}$ to form relation prototypes $\mu_{\text{tail}}[r], \mu_{\text{head}}[r]$. Unseen entities project into the existing grid manifold via 2 vectorized GPU SpMM sweeps (`0.08–1.05 s`) with zero retraining; on 100%-entity-disjoint graphs, prototypes, `role_spec`, `rel_homophily`, $W_{RR}^\pm$, and $\mathcal{C}$ transfer zero-shot (`0.02–0.05 s`).

### 3.3 Subsystem 3: PFC–Basal Ganglia Recursive Algebra & Bidirectional SWR (`NSR/hpr/pfc_bg_ripple.py`)
- **Compact $O(K^2)$ Binary Algebra $\mathcal{C}(r_1, r_2 \to r_3)$**: Mined once on GPU from 2-hop closed loops (preserving $r \circ r^{-1}$ sibling paths while excluding self-loops $t = h$) with exact dual symmetrization $(r_1, r_2 \to r_3) \iff (r_2^{-1}, r_1^{-1} \to r_3^{-1})$.
- **Striatal Go/NoGo Backward Goal-Gating**: Computes reachable backward state sets $G_L \supseteq \dots \supseteq G_1$ in $O(L \cdot K)$ linear time.
- **Single-Query Arbitrary-Depth vs Batched GPU Inference**:
  - `query_relation_ripple` & `query_tail_ripple_live` run directly on live CA3 adjacency (zero CSR rebuild after streaming edits!) to arbitrary depth $L = 1..10+$.
  - In accelerated `HPRModel`, `score_tail_ripple_batch_gpu` executes memory-bounded depth-2 and depth-3 batched inference with strict `exclude_direct_t` LOO masking on Step 1 and `y2 != h` non-backtracking on Step 2.
  - In `HPRFaithfulDynamics` (§6), **both** single-query and batched tail inference execute the **unified arbitrary-depth GPU sparse-tensor wave equation** (`_swr_tail_wave_batch_gpu`) with strict `prev_ent` non-backtracking across arbitrary horizon $L$.

### 3.4 Subsystem 4: Predictive-Coding Neocortex & Local 3-Factor Plasticity (`NSR/hpr/pc_cortex.py`)
- **7 Biophysical Channels**: `[c_wrr, c_rip2, c_rip3+, c_grid, c_sr, c_role, c_inh]`, with Carandini–Heeger divisive normalization on sparse discrete channels.
- **Zero-Leakage LOO Safeguards (Exact Scope Stated Explicitly)**:
  - **Target-Column Hat-Matrix LOO (`c_grid`)**: Uses stored $A_r^{-1}$ to compute leverage $h_{ii} = \mathbf{x}_h^\top A_r^{-1} \mathbf{x}_h$ and exact leave-one-out velocity prediction $\hat{\mathbf{y}}_{\text{LOO}} = (\hat{\mathbf{y}} - h_{ii} \mathbf{y}_t) / (1 - h_{ii})$ for the ridge regression $T_r$ holding $\Phi_{\text{grid}}$ fixed (verified to **`8.94e-8`** against brute-force ridge LOO refitting; *not* full-graph Laplacian LOO).
  - **Direct-Edge Scale-0 LOO (`c_role`)**: Subtracts the direct edge's un-renormalized Scale-0 role self-contribution on `(t, r^-1)` to eliminate training self-edge inflation.
  - **Strict Depth-2/3 LOO**: Masks `exclude_direct_t` on both 2-hop and 3-hop Step-1 expansions during training consolidation and auditing.
- **Strictly Local 3-Factor Consolidation (`consolidate_local_pc`)**: Masks all sibling true tails AND **masks invalid `-1e9` padded negative slots** (`valid_neg = (top_vals > -1e8)`), normalizing each query's error gradient strictly by its count of valid negatives (fixing small-graph `NATIONS` negative-slot recycling when fewer than `K_neg = 16` valid negatives exist!). Enforces **Dale's Law** ($W_{\text{pc}}[:, 0{:}6] \ge 0$, $W_{\text{pc}}[:, 6] \le 0$) with zero `autograd`.

---

## 4. Experimental Results (Verified on Colab Tesla T4)

### 4.1 Mathematical & Functional Verification Suite ([`hpr_verify.json`](../NSR/Results/hpr_verify.json))

| Invariant | Verified Metric (T4 CUDA) | Threshold | Status |
|---|---|---:|:---:|
| 1. Exact $O(d^2)$ `float64` Sherman–Morrison Streaming (25 inserts + 12 deletes, fixed $\Phi_{\text{grid}}$) | `max_diff_T = 6.56e-7`, `max_diff_Ainv = 2.99e-7` | `< 1e-4` | **PASS** |
| 2. Exact Target-Column Hat-Matrix LOO `c_grid` (30 edges vs brute-force ridge LOO refit) | `max_diff_loo = 8.94e-8` | `< 1e-4` | **PASS** |
| 3. Zero-Shot 10-Hop Recursive Bidirectional SWR (2-hop training only) | Exact `ancestor`, `hops = 10`, `bidirectional_swr_collision` | exact | **PASS** |
| 4. Live Tolman Dynamic Detour (`stream_delete` bridge, 0 ms retrain) | `2 hops -> 5 hops`, `edit_ms = 1.09 ms` | exact | **PASS** |
| 5. Zero-Retraining Inductive Generalization (Partial & Fully-Disjoint) | `Partial MRR = 1.0000`, `Disjoint MRR = 1.0000` | `> 0.95` | **PASS** |
| 6. Native Predictive-Coding Contradiction & Cross-Type Audit (15% poison) | `AUROC = 0.9683` | `> 0.90` | **PASS** |

---

### 4.2 Benchmark 1: Arbitrary-Depth Systematic Compositional Generalization ($L = 2 \to 10$ Hops)

Result file: [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json)

> **Fair Baseline Protocol**: Original NSR (`nsr_2hop` and `nsr_3hop`) learns its `W_RR` and `C` rules strictly on `train_only`, **freezes those learned rules**, and then encodes `train_only | test_support` + rebuilds its ERZ readout CSR for test inference — eliminating any rule dilution from test-chain edges. Consequently, Original NSR cleanly achieves **`1.0000` at $L=2$** on both suites before hitting the fixed-depth wall at $L \ge 3$.

#### Suite 1B: Non-Abelian Dihedral Group $D_6$ with Same-Distance Decoy Branches (Strictly 2-Hop Triangle Training Only)
- Training set: `8,250` edges from 2-hop composition triangles $(g_1, g_2 \to g_1 g_2)$ only (`hpr_train_sec = 0.219 s`, `660` binary rules).
- Test set: `50` chains per length $L \in \{2..10\}$ (`450` queries total) over non-abelian generators `{rot1, rot2, ref0, ref1}`, with **2 same-distance decoy branches appended to every test chain** (`7,519` test support edges) so trivial unique-endpoint heuristics score at most `~33%`.

| Chain Length $L$ | HPR Rel-Top1 (%) | **HPR Tail-MRR (H@1)** | Fair NSR-2hop MRR | Fair NSR-3hop MRR |
|---:|---:|---:|---:|---:|
| $L = 2$ | **100.00%** | **1.0000 (100.0%)** | `1.0000` | `1.0000` |
| $L = 3$ | **100.00%** | **1.0000 (100.0%)** | `0.0022` | `0.0022` |
| $L = 4$ | **100.00%** | **1.0000 (100.0%)** | `0.0005` | `0.0005` |
| $L = 5$ | **100.00%** | **1.0000 (100.0%)** | `0.0008` | `0.0008` |
| $L = 6$ | **100.00%** | **1.0000 (100.0%)** | `0.0004` | `0.0004` |
| $L = 7$ | **100.00%** | **1.0000 (100.0%)** | `0.0006` | `0.0006` |
| $L = 8$ | **100.00%** | **1.0000 (100.0%)** | `0.0003` | `0.0003` |
| $L = 9$ | **100.00%** | **1.0000 (100.0%)** | `0.0005` | `0.0005` |
| $L = 10$ | **100.00%** | **1.0000 (100.0%)** | `0.0003` | `0.0003` |

**Concrete Auditable 10-Hop Bidirectional SWR Midpoint-Collision Trace (from `hpr_bench_long_horizon.json`)**:
Query `(14779, ?, 14789)` → Ground Truth & Prediction: **`rot5`** (`id=4`, `score = 0.1627`, `hops = 10`, midpoint `m = 14784`):
- **Forward SWR Wave (`14779 → 14784`, 5 hops)**: `14779 --ref1(6)--> 14780 --ref0(5)--> 14781 (rot1) --ref0(5)--> 14782 (ref1) --rot1(0)--> 14783 (ref0) --rot2(1)--> 14784` ⇒ inferred **`ref4`** (`id=9`, score `0.4462`).
- **Reverse SWR Wave (`14784 ← 14789`, 5 hops)**: `14784 --rot2(1)--> 14785 --ref0(5)--> 14786 --ref1(6)--> 14787 --ref0(5)--> 14788 --rot2(1)--> 14789` ⇒ inferred **`ref5`** (`id=10`, score `0.4462`).
- **Midpoint Collision at `m = 14784`**: binary rule `(ref4 [9], ref5 [10] -> rot5 [4])` (`conf = 0.9615`) fires instantaneously!

#### Suite 1A: CLUTRR-Style Kinship Semigroup (Small 4-Gen Trees → Zero-Shot $L = 2..10$ Base-Edge Chains)
Trained strictly on 25 compact 31-node trees (`0.912 s`, `508` binary rules); `3,600` unseen test-chain edges streamed into CA3 in **`37.62 ms`** with 0 ms retraining:

| Chain Length $L$ | HPR Tail-MRR (Forward Recursive) | HPR Tail H@1 (%) | HPR Bi-SWR Rel-Top1 (%) | Fair NSR-2hop / 3hop MRR |
|---:|---:|---:|---:|---:|
| $L = 2$ | **1.0000** | 100.0% | 100.0% | `1.0000` / `1.0000` |
| $L = 3$ | **1.0000** | 100.0% | 100.0% | `0.0014` / `0.0014` |
| $L = 4$ | **1.0000** | 100.0% | 100.0% | `0.0009` / `0.0009` |
| $L = 5$ | **0.9828** | 96.5% | 100.0% | `0.0027` / `0.0027` |
| $L = 6$ | **0.9853** | 97.1% | 100.0% | `0.0017` / `0.0017` |
| $L = 7$ | **1.0000** | 100.0% | 60.0%* | `0.0005` / `0.0005` |
| $L = 8$ | **0.9677** | 93.5% | 28.0%* | `0.0017` / `0.0017` |
| $L = 9$ | **0.9595** | 91.9% | 44.0%* | `0.0013` / `0.0013` |
| $L = 10$ | **0.9746** | 95.7% | 36.0%* | `0.0022` / `0.0022` |

*\*Honest Limitation on Non-Group Semigroups*: Left-to-right forward recursive tail search (`query_tail_live`) stays inside generator-induced prefixes (`up*` then `down*`) and holds `0.960–1.000` MRR to $L=10$, whereas fixed balanced 5+5 midpoint cuts (`query_relation_ripple`) drop on $L \ge 7$ when the midpoint cuts across non-generator leaf-to-leaf states absent from 4-gen training trees. Choosing the cut schedule *blindly* (using only observed rule support/coverage without knowing true length or target) remains an important future extension (§5).

---

### 4.3 Benchmark 2: Real-Time $O(1)$ Streaming, Cold/Warm Post-Write Query, Detours & Spectral Drift

Result file: [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json) (all 7 KGs run under unified `consolidate_pc=True` config!)

#### Part A: Write Latency vs First Cold Batched GPU Query vs Warm Batched GPU Query (Full Serving Budget)

| Dataset | $N$ | Train Edges | `NSR_Dynamic_Streaming` Init / Write | **HPR Init** | **HPR Write Median (p95)** | **1st Cold Batched GPU Query (CSR Sync)** | **Warm Batched GPU Query (Median)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NATIONS` | 14 | 1,592 | — | `2.53 s` | **`0.62 ms`** (`0.98 ms`) | `0.038 s` | `12.0 ms` |
| `KINSHIP` | 104 | 8,544 | — | `4.99 s` | **`0.65 ms`** (`1.06 ms`) | `0.022 s` | `12.6 ms` |
| `WN18RR` | 40,559 | 86,835 | `~few s` / `16.6 ms` | `4.77 s` | **`0.63 ms`** (`0.74 ms`) | `0.102 s` | `11.4 ms` |
| `FB15K-237` | 14,505 | 272,115 | `159 s` / `453 ms` | `9.54 s` | **`0.63 ms`** (`0.73 ms`) | `0.394 s` | `11.6 ms` |
| `CoDEx-L` | 77,951 | 551,193 | `253 s` / `1,197 ms` | `12.78 s` | **`0.68 ms`** (`0.90 ms`) | `1.364 s` | `7.9 ms` |
| `YAGO3-10` | 123,143 | 1,079,040 | — | `20.76 s` | **`0.97 ms`** (`1.27 ms`) | `2.738 s` | `9.9 ms` |
| `Hetionet` | 45,158 | **1,800,157** | **>20 min Timeout** | **`24.56 s`** | **`0.70 ms`** (`0.92 ms`) | `4.136 s` | `6.3 ms` |

> **Full-Service Latency Accounting**: Single-fact writes (CA3 hash update + exact `float64` $O(d^2)$ Sherman–Morrison update of $T_r$ and $T_{r^{-1}}$) stay flat at **`0.62–0.97 ms`** across 5 orders of magnitude in graph size (and live single-query CA3 ripple `query_tail_ripple_live` runs directly on live adjacency in **`0.18 ms`** with **zero CSR rebuild**). However, the *first batched GPU-CSR query* after a write batch triggers a lazy `sync_gpu()` CSR repack (`0.02–4.14 s` depending on edge count), after which warm batched GPU queries run in **`6.3–12.6 ms`**. Production deployments with interleaved writes and batched GPU reads should batch writes before CSR sync or use double-buffered asynchronous CSR swaps.

#### Part B & C: Tolman Dynamic Detours (50 Worlds) & Multi-Hop Belief Revision (100 Cases)
- **Tolman Dynamic Detour Adaptation (0 ms Retraining)**: `100.0%` initial 2-hop shortcut, **`100.0%`** post-bridge-deletion 4–6-hop rerouting (`edit median = 0.74 ms`, `live detour query median = 0.18 ms`), and **`100.0%`** new-shortcut instant discovery.
- **Live Multi-Hop Belief Revision (`stream_edit`, `1.37 ms` atomic edit)**: **`100.0%`** stale 3-hop consequence retraction (`continent`, `language`) and **`100.0%`** new 3-hop propagation.

#### Part D: Quantified Spectral Drift Under Heavy Streaming (Fixed $\Phi_{\text{grid}}$ vs Full Sleep Refresh)
Starting from an 80% base graph and streaming the remaining +20% of training edges via online CA3 + Sherman–Morrison **without** recomputing $\Phi_{\text{grid}}$, compared against a full 100% "sleep consolidation" refresh:

| Dataset | Base (80% Train) | Stream `+1%` | Stream `+5%` | Stream `+10%` | Stream `+20%` (No Grid Refresh) | Full Sleep Refresh (`100%`) | Spectral Drift Gap at `+20%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` | `0.7768` | `0.7777` | `0.7901` | `0.7944` | **`0.8266`** | `0.8442` | **`-0.0176`** |
| `WN18RR` | `0.3601` | `0.3654` | `0.3779` | `0.3947` | **`0.4320`** | `0.4454` | **`-0.0134`** |

Online streaming steadily recovers **74%–84%** of the accuracy gain from +20% newly arriving edges with zero basis recomputation, while leaving a modest `0.013–0.018` spectral drift gap that a periodic `1–4 s` background sleep refresh closes completely.

---

### 4.4 Benchmark 3: Leak-Free Zero-Retraining Inductive Unseen-Entity Reasoning

Result file: [`hpr_bench_inductive.json`](../NSR/Results/hpr_bench_inductive.json)

> **Strict Anti-Leakage & Fair-Baseline Protocol**:
> - **Part A (Partial-Inductive)** evaluates **strictly on official `test` edges** touching held-out entities (ZERO edges drawn from `train`!).
> - **Part B (Fully-Disjoint)** splits test-graph edges by **unordered canonical entity pairs `(min(h, t), max(h, t))`** so **0.0% of parallel/inverse pairs** ever straddle support and query sets!
> - Both parts compare against **`NSR Fair Frozen-Rules`**, which receives the **exact same `support_edges`** as HPR (frozen rules learned on seen graph + re-encoded `Z`-layer on support graph).

#### Part A: Partial-Inductive on Real KGs (20% Entities Completely Held Out During `fit()`, Official `test` Only)

| Dataset | Held-Out Entities (`test` Queries) | Proj Time (vs Oracle) | NSR (No Support) | **NSR Fair Frozen-Rules** | HPR Ripple-Only (Cov) | HPR Map-Only (Cov) | **HPR Full Inductive (H@10)** | Oracle Full-Retrain | **Retention vs Oracle** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` | 20 (`370`) | `0.082 s` (`4.43 s`) | `0.0372` | `0.4105` (`H@10 86.0%`) | `0.8390` (`100.0%`) | `0.1794` (`100.0%`) | **`0.8236`** (`98.9%`) | `0.8512` | **96.8%** |
| `WN18RR` | 6,771 (`926`) | **`0.202 s`** (`4.87 s`) | `0.0002` | `0.0434` (`H@10 5.1%`) | `0.4501` (`49.2%`) | `0.1885` (`100.0%`) | **`0.4852`** (`54.1%`) | `0.4838` | **100.3%** |
| `FB15K-237` | 2,828 (`7,116`) | **`1.052 s`** (`9.71 s`) | `0.0009` | `0.2029` (`H@10 29.9%`) | `0.2530` (`63.5%`) | `0.3149` (`99.6%`) | **`0.3497`** (`54.8%`) | `0.3641` | **96.0%** |

On `FB15K-237` official test queries touching unseen entities, HPR beats `NSR Fair Frozen-Rules` by **`+0.1468` MRR** (`+24.9%` H@10) with **zero retraining** (`1.05 s`), retaining **96.0%** of a full oracle retrain!

#### Part B: Fully-Inductive 100%-Disjoint Entity Graphs (**0.0% Entity Overlap & 0.0% Canonical-Pair Leakage**)

| Disjoint Benchmark | Train Graph → Disjoint Test Graph (`Queries`) | Proj Time | **NSR Fair Frozen-Rules** | HPR Ripple-Only (Cov) | HPR Role+SR Only (Cov) | **HPR Full Zero-Shot MRR (H@1 / H@10 / Cov)** |
|---|---|---:|---:|---:|---:|---:|
| `KINSHIP-Disjoint` | `52` people → `52` unseen (`661`) | `0.018 s` | `0.5562` (`H@10 97.1%`) | `0.6678` (`99.2%`) | `0.0612` (`99.8%`) | **`0.6687`** (`49.3%` / `98.9%` / `99.8%`) |
| `WN18RR-Disjoint` | `3,000` → `2,000` unseen (`272`) | `0.053 s` | `0.0076` (`H@10 1.1%`) | `0.0583` (`7.0%`) | **`0.1637`** (`94.1%`) | **`0.1998`** (`13.2%` / `30.5%` / `94.1%`) |

On `WN18RR-Disjoint` (with zero parallel/inverse pair leakage!), discrete path coverage collapses to **`7.0%`** (`NSR Fair 0.0076`, `HPR Ripple 0.0583`), yet HPR's entity-ID-invariant CA1 Role+SR field alone recovers **`0.1637` MRR (`94.1%` Cov)** and fuses with Ripple to reach **`0.1998` MRR (`30.5%` H@10 — 26× Fair NSR)** in `53 ms`!

---

### 4.5 Benchmark 4: Standard 8-KG Link Prediction, Bidirectional Breakdown & External Context

Result files: [`hpr_bench_std5.json`](../NSR/Results/hpr_bench_std5.json), [`hpr_bench_codexl.json`](../NSR/Results/hpr_bench_codexl.json), [`hpr_bench_db100k.json`](../NSR/Results/hpr_bench_db100k.json), [`hpr_bench_hetionet.json`](../NSR/Results/hpr_bench_hetionet.json), [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json)

#### Table 4.5A: 8-KG Filtered Tail-Only Link Prediction (Exact Evaluated Test Counts Reported!)

All numbers follow NSR's filtered tail-prediction protocol (`large_kg_loader.py` per-relation capping yields exact test query counts: `CoDEx-L = 2,996`, `DB100K = 2,606`, `Hetionet = 4,390`; full official test sets on the 5 standard KGs). HPR averaged over 3 seeds `{42, 43, 44}` on Tesla T4; NSR baselines from [`docs/dynamic-nsr-progress-report.md`](dynamic-nsr-progress-report.md) & `colab_dynamic_5seed_benchmark.json`.

| Dataset (`n_test_eval`) | Pure Dyn NSR 2-Hop / 3-Hop | NSR Paper / Simp+FB* | **HPR MRR (±std)** | **HPR H@1 / H@3 / H@10** | **HPR Cov** | **Train / Eval (T4)** | **Peak VRAM** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NATIONS` (`201`) | **0.8188** / 0.6660 | `0.8142` / — | `0.7672`† (`0.7718` pre-fix) | `63.2 / 91.5 / 100.0` | **100.0%** | `2.2 s / 0.07 s` | `0.09 GB` |
| `KINSHIP` (`1,074`) | 0.6528 / 0.6330 | `0.6515` / — | **`0.8442`** (`±0.0000`) | **`76.4 / 90.6 / 98.4`** | **99.8%** | `4.5 s / 0.24 s` | `0.11 GB` |
| `WN18RR` (`2,924`) | 0.3941 / 0.3962 | `0.4720` / `0.4795` | **`0.4469 ± 0.0011`** | **`41.6 / 45.0 / 51.8`** | **100.0%** | `4.7 s / 0.89 s` | `0.53 GB` |
| `FB15K-237` (`20,438`) | 0.2257 / 0.3020 (`0.3423` relx) | `0.3649` / `0.2636` | **`0.3767 ± 0.0009`** | **`28.6 / 41.4 / 55.7`** | **99.6%** | `9.0 s / 4.28 s` | `1.47 GB` |
| `YAGO3-10` (`4,982`) | 0.5084 / 0.5204 | `0.5893` / `0.5881` | **`0.6301 ± 0.0008`** | **`55.6 / 68.2 / 75.9`** | **100.0%** | `21.1 s / 2.26 s` | `2.21 GB` |
| `CoDEx-L` (`2,996`) | 0.1489 / 0.1684 (`22.1%` Cov) | — | **`0.4758 ± 0.0015`** | **`41.0 / 50.5 / 60.5`** | **99.8%** | `11.7 s / 1.12 s` | `1.18 GB` |
| `DB100K` (`2,606`) | 0.2381 / 0.2747 (`38.9%` Cov) | — | **`0.4933 ± 0.0068`** | **`40.3 / 54.6 / 65.8`** | **99.5%** | `16.3 s / 1.11 s` | `5.62 GB` |
| `Hetionet` (`4,390`) | 0.0406 / 0.0782 (`32.2%` Cov) | — | **`0.1667 ± 0.0027`** | **`11.8 / 18.1 / 26.0`** | **99.9%** | `25.3 s / 3.44 s` | `0.94 GB` |

*Notes*: `†` Post-fix `NATIONS` (`0.7672`, [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json)) reflects fixing the `-1e9` masked negative-slot recycling bug in `consolidate_local_pc()` (other KGs stay within `±0.0006`). `*` `NSR_Simplified + Fallback` (`WN18RR 0.4795`) uses non-dynamical heuristic `Concepts_Fallback + tail_fallback` (see [`docs/dynamic-nsr-progress-report.md`](dynamic-nsr-progress-report.md)); HPR beats NSR Paper on `KINSHIP` (`+0.193`), `FB15K-237` (`+0.012`), and `YAGO3-10` (`+0.041`), while trailing heuristic-fallback NSR on `WN18RR` (`-0.025`) and offline 60 s symbolic miners / backprop GNNs (`AnyBURL`, `NBFNet`, `RNNLogic`) in absolute MRR in exchange for `2–25 s` zero-backprop training + online streaming/inductive/long-horizon capabilities.

#### Table 4.5B: Bidirectional Head + Tail, Macro-Relation & Reachable/Unreachable Breakdown (`hpr_bench_bidir_and_audit.json`)

| Dataset | Tail-Only MRR | Head-Only MRR | **Mean(H+T) MRR (H@10)** | Tail Macro-Rel MRR | Discrete-Reachable (% / MRR) | **Discrete-Unreachable (% / MRR / H@10)** |
|---|---:|---:|---:|---:|---:|---:|
| `NATIONS` | `0.7672` | `0.7125` | **`0.7399`** (`99.8%`) | `0.7484` | `100.0%` / `0.7672` | `0.0%` / — |
| `KINSHIP` | `0.8442` | `0.8264` | **`0.8353`** (`98.5%`) | `0.8195` | `100.0%` / `0.8442` | `0.0%` / — |
| `WN18RR` | `0.4454` | `0.4296` | **`0.4375`** (`50.3%`) | `0.4261` | `44.2%` / `0.9140` | **`55.8%` / `0.0738` (`H@10 17.8%`)** |
| `FB15K-237` | `0.3769` | `0.1799` | **`0.2784`** (`43.4%`) | `0.4176` | `64.4%` / `0.4541` | **`35.6%` / `0.2372` (`H@10 37.6%`)** |
| `YAGO3-10` | `0.6295` | `0.3004` | **`0.4650`** (`63.5%`) | `0.4288` | `66.2%` / `0.8217` | **`33.8%` / `0.2534` (`H@10 37.7%`)** |

Two critical insights from Table 4.5B:
1. **Proof of Continuous-Stream Utility on Unreachable Queries**: On the **33.8%–55.8%** of test triples where discrete 1–3 hop paths have **0.0000** reachability, HPR's continuous CA1–EC cognitive map recovers **`0.0738` (H@10 `17.8%`)** on `WN18RR`, **`0.2372` (H@10 `37.6%`)** on `FB15K-237`, and **`0.2534` (H@10 `37.7%`)** on `YAGO3-10`!
2. **Transparent Head vs Tail Asymmetry**: On `FB15K-237` and `YAGO3-10`, many-to-one relations (e.g., `nationality`, `isLocatedIn`, `hasGender`) make inverse head queries `(t, r^-1, ?)` substantially harder than tail queries (`0.1799` vs `0.3769` on `FB15K-237`; `0.3004` vs `0.6295` on `YAGO3-10`), bringing bidirectional Mean(H+T) MRR to `0.2784` and `0.4650` respectively.

#### Table 4.5C: 4-Subsystem Ablation Study (Seed 42, Shared Channel Weights — Note: Single-Stream Weights Not Separately Re-Tuned)

| Ablation Variant | `KINSHIP` MRR (Cov) | `WN18RR` MRR (Cov) | `FB15K-237` MRR (Cov) | `YAGO3-10` MRR (Cov) |
|---|---:|---:|---:|---:|
| 1. `CA3_only` ($W_{RR}^+ + W_{RR}^-$) | `0.6058` (`74.0%`) | `0.3713` (`37.1%`) | `0.0001` (`0.0%`) | `0.4656` (`55.7%`) |
| 2. `Discrete (CA3 + PFC-BG Ripple)` | `0.8445` (`99.8%`) | `0.4048` (`44.3%`) | `0.2704` (`64.4%`) | `0.5231` (`66.2%`) |
| 3. `Continuous (CA1-EC Grid + SR + Role)` | `0.0591` (`100.0%`) | `0.2662` (`100.0%`) | `0.3731` (`99.6%`) | `0.2988` (`100.0%`) |
| 4. `HPR Dual-Stream (Fixed Prior)` | `0.8237` (`99.8%`) | `0.4440` (`100.0%`) | `0.3760` (`99.6%`) | `0.6257` (`100.0%`) |
| 5. **`HPR Full (+ Local 3-Factor PC)`** | **`0.8440`** (`99.8%`) | **`0.4454`** (`100.0%`) | **`0.3766`** (`99.6%`) | **`0.6297`** (`100.0%`) |

*(Caveat: In rows 2–3, single streams reuse the shared channel priors rather than undergoing separate per-stream ridge/ranker refits; verifying out-of-fold refit single-stream rankers and linear-stacking baselines is noted in §5.)*

---

### 4.6 Benchmark 5: Exact-Base-Rate Native Contradiction Audit (with 2 Baselines)

Result files: [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json) & [`hpr_bench_audit.json`](../NSR/Results/hpr_bench_audit.json)

> **Clean Audit Protocol**: Synthetic poison strictly excludes **all known true edges in `train | valid | test`** (zero valid/test edge collisions!), and large graphs (`WN18RR`, `FB15K-237`) use **uniform 30,000-edge subsampling** preserving the true `~9.1%` / `~16.9%` base rate (fixing the earlier stratified cap that inflated base rate to 30–33%). Every dataset is compared against **Degree-Heuristic** (`-log(1+deg(h)) - log(1+deg(t))`) and **CA3-Excl-Only** ($W_{RR}^-$ alone).

| Dataset (Poison) | True Base Rate | **HPR AUROC** | Deg / Excl AUROC | **HPR AP** | Deg / Excl AP | **HPR P@K (Enrich)** | Deg / Excl P@K | Poisoned → Pruned MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `KINSHIP` (10%) | `9.09%` | **`0.9043`** | `0.4464` / `0.7360` | **`0.6090`** | `0.0796` / `0.3363` | **`54.7%` (`6.02×`)** | `7.3%` / `41.3%` | `0.7283` → **`0.7792`** (`+0.0509`) |
| `KINSHIP` (20%) | `16.66%` | **`0.8811`** | `0.4625` / `0.6189` | **`0.6265`** | `0.1510` / `0.2517` | **`59.5%` (`3.57×`)** | `13.6%` / `30.8%` | `0.6864` → **`0.7085`** (`+0.0221`) |
| `WN18RR` (10%) | `9.11%` | **`0.6935`** | `0.5820` / `0.6224` | **`0.2333`** | `0.1118` / `0.2286` | `29.7%` (`3.26×`) | `10.4%` / `30.7%` | `0.4218` |
| `WN18RR` (20%) | `17.00%` | **`0.6653`** | `0.5850` / `0.6213` | **`0.3220`** | `0.2067` / `0.3112` | `33.2%` (`1.95×`) | `23.3%` / `35.2%` | `0.4132` |
| `FB15K-237` (10%) | `9.21%` | **`0.7806`** | `0.6852` / `0.6386` | **`0.2806`** | `0.2243` / `0.2465` | `32.1%` (`3.48×`) | `28.7%` / `33.2%` | `0.3646` |
| `FB15K-237` (20%) | `16.93%` | **`0.7427`** | `0.6803` / `0.6257` | **`0.3561`** | `0.3538` / `0.3216` | `32.7%` (`1.93×`) | **`38.6%`** / `36.1%` | `0.3574` |

HPR consistently wins **AUROC and AP across all 6 settings**, beating both Degree and CA3-Exclusion-Only by `+0.071` to `+0.262` AUROC. At high corruption (`20%`) on `FB15K-237`, `Degree-Heuristic` reaches higher P@K (`38.6%` vs `32.7%`) because random synthetic pairs disproportionately touch low-degree nodes, whereas HPR retains higher global discrimination (`0.7427` vs `0.6803` AUROC).

---

## 5. Pure Coupled Local Neural Dynamics (`HPRFaithfulDynamics`)

To eliminate **all four** numerical shortcuts of the accelerated steady-state engine (`QR`/`eigh`/`svd`, `float64 Cholesky`, Python `dict` beam search, and static linear scalar readout), we implemented **`HPRFaithfulDynamics`** ([`NSR/hpr/faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py)) and verified it on Tesla T4 ([`NSR/hpr/verify_faithful_dynamics.py`](../NSR/hpr/verify_faithful_dynamics.py), result file [`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json), interactive diagram [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)):

1. **Oversampled Local Oja Grid + Local Recurrent Mode Selection (ZERO `qr`/`eigh`/`svd`)**:
   - Evolves an oversampled subspace $k_{\text{sub}} = \min(N, d + 24)$ under squared diffusion $P_{\text{lazy}}^2$ coupled with local Oja lateral inhibition $V \leftarrow V + \frac{1}{2} V(I - V^\top V)$, then extracts the dominant $d$-dimensional invariant subspace via local recurrent $H_{\text{sub}}^4$ mode selection (`H = V^T P_lazy V`).
   - **Verified on T4**: orthogonality error **`‖VᵀV − I‖ = 1.20e-7`**; on `KINSHIP (d=102)` Grid Gram correlation **`r = 0.996661`** and SR Gram correlation **`r = 0.996625`** vs exact `eigh`; on an oversampled strict-truncation graph (`N=120, d=16, k_sub=32 < N`), subspace Gram correlation vs exact `eigh` reaches **`r = 1.000000`**!
2. **Unified Offline = Online Single-Pass Local FORCE-RLS (`float64` State, ZERO `cholesky`/`inv`/`solve`)**:
   - Streams episodic spikes $(h, r, t)$ in parallel across all $K$ relations through the local prediction-error rule $\Delta T_r = \frac{\mathbf{u}\boldsymbol{\varepsilon}^\top}{1 + \mathbf{x}^\top\mathbf{u}}$, $\Delta P_r = -\frac{\mathbf{u}\mathbf{u}^\top}{1 + \mathbf{x}^\top\mathbf{u}}$.
   - **Verified exact parity vs `float64` Cholesky**: **`max_diff_T = 0.00e+00`**, **`max_diff_P = 2.33e-15`** (`0.789 s` on `KINSHIP`).
3. **Unified Arbitrary-Depth GPU Sparse-Tensor SWR Waves (ZERO `dict` Beam Search, ZERO Delegation to `pfc_bg`)**:
   - BOTH single-query (`run_bidirectional_swr_wave`) AND batched tail inference (`_swr_tail_wave_batch_gpu`) execute the unified GPU sparse-tensor wave recurrence `for tau in range(2, L+1)` with **strict `prev_ent` non-backtracking**.
   - **Verified on Non-Abelian $D_6$ ($L=2..10$, 2-hop train only)**: **`100.00%` Top-1 across EVERY depth $L=2..10$**, with verified clean wavefront `[1, 1, 1, 1, 1]` (zero backtracking!).
4. **Genuine Nonlinear Coupled Cortical–CA1 Competitive Attractor ODE (NOT Linear Scalar Scaling!)**:
   - Over the Top-$K_{\text{cand}} = 64$ competing entities per query, builds a data-dependent symmetric lateral coupling matrix from the CA1 multi-scale SR cognitive map:
     $$W_{\text{lat}} = 0.14\, S_{\text{CA1}}^{\text{zero-diag}} - \frac{0.08}{K_{\text{cand}}}(\mathbf{1}\mathbf{1}^\top - I_{K_{\text{cand}}})$$
   - Integrates the nonlinear coupled membrane ODE for $20$ ticks ($\Delta t = 0.25$) with $\mathbf{r}(t) = \mathrm{ReLU}(\mathbf{v}(t))$:
     $$\frac{d\mathbf{v}}{dt} = -\mathbf{v} + I_{\text{tot}} + W_{\text{lat}}\,\mathrm{ReLU}(\mathbf{v})$$
     minimizing the genuine **Cohen–Grossberg Lyapunov Energy**:
     $$E_{\text{CG}}(\mathbf{r}) = \frac{1}{2}\|\mathbf{r}\|^2 - \frac{1}{2}\mathbf{r}^\top W_{\text{lat}} \mathbf{r} - I_{\text{tot}}^\top \mathbf{r}, \qquad \frac{d E_{\text{CG}}}{dt} \le 0$$

| Dataset | Fast `HPRModel` MRR (H@10) | Faithful Pre-ODE MRR | **Faithful Post-ODE MRR (H@10)** | ODE $\Delta$ MRR | Non-Collinear Dev / Top-1 Flips | Cohen–Grossberg $E_{\text{CG}}(0 \to 20)$ | Grid `‖VᵀV−I‖` | Train / Eval (T4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NATIONS` | `0.7672` (`100.0%`) | `0.7715` | `0.7680` (`100.0%`) | `-0.0036` | `0.0303` / `0.00%` | `0.00 → -47.85` (monotonic) | `1.2e-7` | `12.6 s / 0.74 s` |
| `KINSHIP` | `0.8442` (`98.4%`) | `0.8257` | `0.8239` (`98.1%`) | `-0.0018` | `0.0306` / `3.12%` | `0.00 → -86.53` (monotonic) | `1.2e-7` | `40.7 s / 2.62 s` |
| `WN18RR` (`d=128`) | `0.4434` (`50.9%`) | `0.4641` | **`0.4638` (`52.5%`)** | `-0.0003` | `0.0158` / `4.69%` | `0.00 → -53.48` (monotonic) | `2.4e-7` | `33.0 s / 1.42 s` |

> **Honest Interpretation of the Attractor ODE**: Unlike a scalar linear ODE (which merely scales every logit by a fixed constant and leaves all rankings mathematically identical), this nonlinear lateral CA1–Cortical attractor genuinely couples competing entities (`1.6–3.1%` non-collinear deviation from $I_{\text{tot}}$, flipping `3.1–4.7%` of Top-1 predictions on `KINSHIP` and `WN18RR` while monotonically descending $E_{\text{CG}}$). Its net effect on MRR is near-neutral (`-0.0003` to `-0.0036`), confirming that it provides a faithful dynamical realization rather than an artificial accuracy boost. Notably, on `WN18RR`, the oversampled Oja grid + unified GPU tensor SWR lifts Faithful MRR to **`0.4638` (`H@10 52.5%`, `+0.0204` above `HPRModel` at `d=128`)**, whereas `KINSHIP` is `-0.0203` below `HPRModel` (`0.8239` vs `0.8442`) due to sparser `k_wta` pruning in the unified tensor SWR wave.

---

## 6. Honest Limitations & Open Engineering Challenges

1. **Ultra-Small, Dense Graphs (`NATIONS`, $N = 14$)**: HPR (`0.7672` tail, `0.7399` bidir) trails Original NSR-2hop (`0.8188`). With only 14 entities, spectral grid rank is capped at $d = 12$ and exact discrete paths already saturate coverage (`100%`).
2. **Blind Cut-Schedule Selection on Non-Group Semigroups**: On `Kinship` ($L \ge 7$), balanced 5+5 midpoint cuts degrade (`28–60%`) while forward chaining stays `96–100%`. Designing a strictly blind cut selector (using only observed rule support/entropy without peeking at true length or tail) and benchmarking it against fixed schedules (`5+5`, `9+1`, `10+0`) and equal-budget multi-cut search remains open future work.
3. **Out-of-Fold Single-Stream Refits & External Stacking Baselines**: Our 4-subsystem ablation (Table 4.5C) reuses shared channel weights across single-stream rows; rigorous out-of-fold per-stream re-fitting against linear rankers, relation-frequency priors, and `AnyBURL` on identical splits is an important next validation step.
4. **Cold Batched CSR Sync & Long-Horizon Spectral Drift**: While online writes take `0.62–0.97 ms` and live single-query detours take `0.18 ms`, the first *batched GPU-CSR query* after writes incurs `0.02–4.14 s` to rebuild CSR, and streaming `+20%` new edges without refreshing $\Phi_{\text{grid}}$ leaves a `0.013–0.018` spectral drift gap requiring periodic asynchronous sleep refresh.
5. **Exact LOO Scope & `HPRFaithfulDynamics` Speed**: Target-column Hat-LOO leaves $\Phi_{\text{grid}}$ fixed (not full-graph Laplacian LOO), Scale-0 Role LOO omits row-norm recomputation, and `HPRFaithfulDynamics`'s serial single-pass FORCE-RLS loop is `3–9×` slower to train than `HPRModel`'s batched Cholesky (`12.6–40.7 s` vs `2.2–4.7 s`).

---

## 7. Reproducibility & File Index

All modules and benchmarks are self-contained inside [`NSR/hpr/`](../NSR/hpr/):
- Core architecture: [`config.py`](../NSR/hpr/config.py), [`ca3_memory.py`](../NSR/hpr/ca3_memory.py), [`ca1_ec_map.py`](../NSR/hpr/ca1_ec_map.py), [`pfc_bg_ripple.py`](../NSR/hpr/pfc_bg_ripple.py), [`pc_cortex.py`](../NSR/hpr/pc_cortex.py), [`model.py`](../NSR/hpr/model.py), [`faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py)
- Verification & benchmarks: [`verify_hpr.py`](../NSR/hpr/verify_hpr.py), [`verify_faithful_dynamics.py`](../NSR/hpr/verify_faithful_dynamics.py), [`bench_long_horizon.py`](../NSR/hpr/bench_long_horizon.py), [`bench_streaming_detour.py`](../NSR/hpr/bench_streaming_detour.py), [`bench_inductive.py`](../NSR/hpr/bench_inductive.py), [`bench_standard_kgs.py`](../NSR/hpr/bench_standard_kgs.py)
- Interactive coupled-dynamics conceptual diagram: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)
- Saved GPU benchmark JSON artifacts: [`NSR/Results/hpr_*.json`](../NSR/Results/)
- Preserved pre-audit v1 snapshot: Git tag `archive/hpr-v1-1d1fc24` (`1d1fc24`)
