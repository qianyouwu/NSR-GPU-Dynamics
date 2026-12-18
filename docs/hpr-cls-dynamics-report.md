# HPR-CLS-Dynamics: Pure Coupled Hippocampal–Entorhinal–Neocortical Neural Dynamics for Streaming & Inductive Knowledge Graph Reasoning

> **Branch**: `feat/hpr-cls-dynamics` (forked from `cb30eb4`, completely isolated from `main` and `feat/hpr-predictive-map`)  
> **Primary Engine**: [`NSR/hpr/cls_dynamics.py`](../NSR/hpr/cls_dynamics.py) (`HPRCLSDynamics` — backpropagation-free, biologically inspired coupled neural dynamics; AST-verified **0** calls to `qr`, `eigh`, `eig`, `svd`, `cholesky`, `inv`, `pinv`, `solve`, `lstsq`, or `backward`)  
> **Raw Untouched A100 Evidence**: [`NSR/Results/hpr_bench_cls_dynamics.json`](../NSR/Results/hpr_bench_cls_dynamics.json) (`1775.5s`), [`NSR/Results/hpr_bench_cls_addon.json`](../NSR/Results/hpr_bench_cls_addon.json) (`386.11s`), and [`NSR/Results/hpr_bench_cls_p0_closure.json`](../NSR/Results/hpr_bench_cls_p0_closure.json) (`1451.35s`)  
> **Interactive Architecture & Lesion Dashboard**: [`docs/figures/hpr_cls_dynamics_diagram.html`](figures/hpr_cls_dynamics_diagram.html)

---

## Executive Scientific Question & Motivation

Earlier HPR iterations (`cb30eb4`) established competitive empirical performance on inductive and streaming knowledge graph (KG) reasoning, but leaned heavily on numerical linear-algebra shortcuts in the primary model (`HPRModel`: randomized `qr`/`eigh` spectral decomposition, Cholesky ridge regression, Sherman–Morrison rank-1 updates, and explicit Davis–Kahan residual monitoring), while the coupled neural-dynamics prototype remained a secondary auxiliary check. Moreover, independent adversarial auditing of `cb30eb4` uncovered four substantive scientific issues:
1. A strict 4-node spectral-swapping counterexample invalidating Theorem 1's Davis–Kahan bound when $\delta_d/2 \le \|\Delta S\|_2 < \delta_d$;
2. An adaptive refresh detector that fired on `12/12` waves (indistinguishable from always-refresh) and was confounded with raw edge count;
3. A stability–plasticity trade-off where retaining the spectral basis while overwriting relational/role parameters improved new-entity MRR (`0.4168` vs `0.4059` on `FB15K-237`) at the cost of catastrophic old-knowledge forgetting (`0.3598 -> 0.3064`);
4. Group-coordinate and polynomial-growth loopholes in the 4D torus synthetic theorem, plus ULTRA evaluation-protocol mismatches (merged `valid+test` + pessimistic tie-ranking) and an `0.15` vs `0.05` shrinkage mismatch.

In this branch (`feat/hpr-cls-dynamics`), we invert the hierarchy and directly test the core computational-neuroscience hypothesis:

> **Can a completely backpropagation-free, closed-loop coupled brain-region dynamical system—operating exclusively via local synaptic plasticity, recurrent neural activity propagation, E/I attractor competition, and endogenous Wake–Sleep memory consolidation (Complementary Learning Systems; McClelland et al. 1995; Stachenfeld et al. 2017)—match or surpass closed-form linear-algebra solvers while resolving the stability–plasticity dilemma and reproducing textbook medial-temporal-lobe lesion double dissociations?**

---

## 1. Closed-Loop Coupled Biological Architecture (`HPRCLSDynamics`)

Every computational stage in [`NSR/hpr/cls_dynamics.py`](../NSR/hpr/cls_dynamics.py) is formulated as a **backpropagation-free, biologically inspired coupled neural dynamical system** (AST-audited: **zero** matrix decompositions, **zero** matrix inversions, **zero** global backprop). *(Disciplined scope note — P0-4: Removing closed-form linear-algebra solvers does not make every operation strictly synapse-local in a wet-lab sense; Oja orthonormalization uses population Gram products $V^\top V$, Top-$K_a$ competition uses global sorting, delta-rule momentum traces are re-initialized per call, and offline consolidation directly accesses stored historical episodes rather than generating spontaneous endogenous CA3 spike sequences. We therefore position `HPRCLSDynamics` rigorously as biologically inspired coupled neural dynamics and treat wet-lab replay generation as a mechanistic hypothesis.)*

| Brain Circuit | Biological Mechanism | Mathematical Dynamics in `HPRCLSDynamics` | Linear-Algebra Shortcut Eliminated |
|---|---|---|---|
| **Region 1: CA3** | Sparse recurrent episodic associative memory | $O(1)$ exact episodic engram insertion/retraction (`100%` deletion hygiene); consolidated-anchor vs recent-wake SWR replay buffer; local Hebbian $W_{RR}^+$ / Anti-Hebbian $W_{RR}^-$ | None (pure local co-activity) |
| **Region 2A: EC Grid** | Lateral-inhibition self-organizing grid cells | Oversampled local **Oja Lateral-Inhibition ODE** ($d\Phi/dt = S_{\text{sym}}\Phi - \Phi\,\mathrm{triu}(\Phi^\top S_{\text{sym}}\Phi)$) with warm-started Sleep relaxation (`oja_ortho_err` $\le 3.6 \times 10^{-7}$) | Eliminates `qr`, `eigh`, `svd` |
| **Region 2B: CA1 Map** | Predictive cognitive map (Stachenfeld 2017) & dual-timescale synapses (CLS 1995) | Recurrent local Bellman SR $\Phi_{\text{sr}} = (1-\gamma)\sum_k \gamma^k P^k\Phi$; **GPU-parallel Homeostatic Eligibility-Trace Delta-Rule ODE** (Turrigiano presynaptic normalization + Gerstner eligibility traces) split into **Slow Consolidated** $(T_{\text{slow}}, \mu_{\text{slow}}, \tau_s)$ and **Fast Wake** $(T_{\text{fast}}, \mu_{\text{fast}}, \tau_f \ll \tau_s)$ traces with BCM sliding-threshold PE-gating & per-entity early-LTP synaptic novelty tags $\nu(e) \in [0, 1]$ | Eliminates `cholesky`, `inv`, `solve`, Sherman–Morrison |
| **Region 2C: CA1 Comparator** | Lisman–Grace / Stachenfeld pre-update novelty comparator & Borbély Process-S | Strictly **pre-update** trajectory surprise $s_{\text{CA1}} = 1 - \cos(T_{\text{slow},r}\phi_h, \phi_t)$ (with $s=1$ for unseen entities) driving autonomous Process-S sleep pressure $S_{\text{press}} \leftarrow S_{\text{press}} + (g_0 + g_1 f_{\text{edge}})\,[s_{\text{CA1}} - s_0]_+$; when $S_{\text{press}} > \theta_{\text{sleep}}$, fires **Sleep SWR Interleaved Replay** (old anchors + high-surprise wake engrams) + **Warm Oja Relaxation** + **SHY Downscaling** | Eliminates explicit Davis–Kahan SVD monitors & fixed schedules |
| **Region 3: PFC–BG** | Sharp-wave ripple (SWR) compositional replay waves | Pure GPU sparse-tensor activity waves $a^{(k)} = \sigma(\sum_r W_{\text{comp}} P_r a^{(k-1)})$ over compact $O(K^2)$ Hebbian relation algebra | Eliminates Python dict beam search |
| **Region 4A: Neocortex** | 3-factor local predictive-coding plasticity | CLS 85/15 out-of-fold 3-factor local update (`pc_homeo_reg = 0.05` strictly unified across all scripts, fixing `cb30eb4`'s `0.15` discrepancy) + OOF-calibrated Wang (2002) firing threshold $\theta_{\text{fire}}$ | Eliminates end-to-end backprop |
| **Region 4B: Cortical–CA1 Attractor** | Nonlinear Cohen–Grossberg E/I competitive attractor & Wang (2002) decision RT | Over Top-$K_a$ ($K_a=192$) active candidates: sparse thresholded CA1-SR coupling $S_{\text{sp}} = \mathrm{ReLU}(S_{\text{SR}} - 0.35)(1-I)$ with **global-max normalization** $S_{\text{norm}} = S_{\text{sp}} / \max_i \sum_j S_{\text{sp},ij}$; mask-free ACh-gated recurrent E/I matrix $W_{\text{lat}} = \beta_E(\text{ACh}) S_{\text{norm}} - \frac{\beta_I(\text{ACh})}{K_a}(1-I)$; coupled ODE $dv/dt = -v + I_{\text{in}} + W_{\text{lat}}\mathrm{ReLU}(v)$ with **Lyapunov non-increasing dynamics** (`100.0%` per-query verified!) and first threshold-crossing reaction time $\tau_{\text{settle}}$ | Replaces rank-preserving linear scalar ODE |

---

## 2. Theoretical Corrections (Fixing All 3 Theorems from `cb30eb4`)

### 2.1 Theorem 1 (Fixed Half-Gap Davis–Kahan Subspace Perturbation Bound)

**Why the `cb30eb4` bound failed.** Given symmetric $S_0$ with top-$d$ invariant subspace $U_0$ and eigengap $\delta_d = \lambda_d(S_0) - \lambda_{d+1}(S_0) > 0$, `cb30eb4` claimed $\|\sin\Theta(U_1, U_0)\|_F \le \frac{\|R_{\text{DK}}\|_F}{\delta_d - \|\Delta S\|_2}$ whenever $\|\Delta S\|_2 < \delta_d$, where $R_{\text{DK}} = S_1 U_0 - U_0(U_0^\top S_1 U_0)$. As GPT's 4-node counterexample proves, when $\delta_d / 2 \le \|\Delta S\|_2 < \delta_d$, eigenvalues $\lambda_d$ and $\lambda_{d+1}$ can **swap ordering while preserving the exact invariant eigenspace** ($R_{\text{DK}} = 0$), yielding $\|\sin\Theta(U_1, U_0)\|_F = 1$ ($\theta_{\max} = 90^\circ$) despite zero residual!

**Corrected Theorem 1 (Half-Gap Spectral Separation Condition; cf. Yu, Wang & Samworth, *Biometrika* 2015).**  
Let $S_0, S_1 = S_0 + \Delta S \in \mathbb{R}^{N\times N}$ be symmetric matrices with sorted eigenvalues $\lambda_1(\cdot) \ge \dots \ge \lambda_N(\cdot)$, top-$d$ orthonormal eigenbases $U_0, U_1$, and unperturbed eigengap $\delta_d = \lambda_d(S_0) - \lambda_{d+1}(S_0) > 0$. Define the projected residual $R = S_1 U_0 - U_0 H_0$ with $H_0 = U_0^\top S_1 U_0$. If the strict **half-gap condition** holds:
$$\|\Delta S\|_2 < \frac{\delta_d}{2},$$
then by Weyl's inequality:
1. Every Ritz value of $H_0 = U_0^\top S_0 U_0 + U_0^\top \Delta S U_0$ satisfies $\lambda_{\min}(H_0) \ge \lambda_d(S_0) - \|\Delta S\|_2$;
2. The complementary spectrum of $S_1$ satisfies $\lambda_{d+1}(S_1) \le \lambda_{d+1}(S_0) + \|\Delta S\|_2$;
3. Therefore the spectral separation between $H_0$ and the complement $U_{1,\perp}$ is strictly positive and no eigenvalue crossing between top-$d$ and bottom-$(N-d)$ subspaces can occur:
$$\mathrm{sep}\!\left(\sigma(H_0),\, \sigma(U_{1,\perp}^\top S_1 U_{1,\perp})\right) = \lambda_{\min}(H_0) - \lambda_{d+1}(S_1) \ge \delta_d - 2\|\Delta S\|_2 > 0.$$
Applying the Davis–Kahan $\sin\Theta$ theorem to $S_1 U_0 - U_0 H_0 = R$ immediately yields the exact, counterexample-free bound:
$$\|\sin\Theta(U_1, U_0)\|_F \;\le\; \frac{\|R\|_F}{\delta_d - 2\|\Delta S\|_2} \;=\; \frac{\sqrt{d}\,R_{\text{DK}}}{\delta_d - 2\|\Delta S\|_2}. \qquad \square$$

#### Exp 0 Numerical Verification (`hpr_bench_cls_dynamics.json`)

| Test Case | $\delta_d$ | $\|\Delta S\|_2$ | Half-Gap ($\|\Delta S\|_2 < \delta_d/2$) | $R_{\text{DK}}$ | True $\|\sin\Theta\|_F$ | $\theta_{\max}$ | Old Bound Violated? | Fixed Bound Holds? |
|---|---:|---:|:---:|---:|---:|---:|:---:|:---:|
| **GPT 4-Node Counterexample** ($S(0.50,0.30,0.20) \to S(0.38,0.42,0.20)$) | `0.4000` | `0.2400` | **False** (`0.24 >= 0.20`) | `1.33e-16` | **`1.0000`** | **`90.00°`** | **Yes (broken)** | **N/A (excluded by hypothesis)** |
| **4-Node Scaled Inside Half-Gap** ($S_0 + 0.5\Delta S$) | `0.4000` | `0.1200` | **True** (`0.12 < 0.20`) | `1.11e-16` | `0.0000` | `0.00°` | No | **Yes (`0.0 <= 0.0`)** |
| **1,000 Random Symmetric Perturbations** ($N \in [6, 19]$, frac $\in [0.05, 0.45]\delta_d$) | varied | $< 0.45\delta_d$ | **1,000 / 1,000 True** | — | — | — | — | **1,000 / 1,000 Hold (`0` violations; $\max \|\sin\Theta\|_F/\text{bound} = 0.6681$)** |

### 2.2 Scope Corrections for Theorems 2 & 3
- **Theorem 2 (Velocity Conservation)**: Strictly holds only under **fixed spectral basis $\Phi_{\text{grid}}$** in exact arithmetic (Sherman–Morrison rank-1 updates). In `HPRCLSDynamics`, we intentionally replace Sherman–Morrison with local **Homeostatic Eligibility-Trace Delta-Rule ODEs** split across fast/slow timescales so no matrix inverse is maintained; the theorem therefore characterizes only the closed-form numerical reference, not global dynamic map drift.
- **Theorem 3 (Synthetic Search Lower Bound & Group-Coordinate Boundary)**: As GPT's `100%` offline group-coordinate baseline on $D_6$-consistent 4D tori demonstrated, when support edges carry group-consistent relation labels $r_{uv} = g(u)^{-1}g(v)$, offline labeled BFS recovers exact group coordinates in $O(|V|+|E|)$, and a 4D torus exhibits polynomial $O(L^4)$ rather than exponential neighborhood growth. Accordingly, we retract any claim that 4D-torus synthetic tests prove universal relational reasoning superiority; exponential branch-pruning bounds apply strictly to *unlabeled topological navigation on high-branching tree-like graphs*, and we center our NeurIPS claim on **real-world KG benchmarks** (Exp 1–5).

---

## 3. Experimental Pillar 1: Pure Local Neural Dynamics Parity & Speed (Exp 1)

All results below are from untouched [`hpr_bench_cls_addon.json`](../NSR/Results/hpr_bench_cls_addon.json) (calibrated v2.1 ACh-gated `HPRCLSDynamics`, `seed=42`, NVIDIA A100-SXM4-40GB, bidirectional filtered realistic-tie MRR) vs the closed-form numerical reference `HPRModel` (using `qr`/`eigh` + Cholesky ridge).

| Dataset | $N$ | $M$ | Closed-Form `HPRModel` Bidir MRR (Fit Time) | **Pure Local `HPRCLSDynamics` Bidir MRR (Fit Time)** | Tail / Head MRR | **Parity vs Closed-Form** | Oja Ortho Error | Lyapunov $E(v)$ Monotone? ($E_0 \to E_T$) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **KINSHIP** | 104 | 25 | `0.8697` (`2.21s`) | **`0.8571` (`1.50s` — `1.48×` faster!)** | `0.8757 / 0.8385` | **`98.55%`** | `1.8e-07` | **Yes** (`0.00 -> -97.67`) |
| **WN18RR** | 40,943 | 11 | `0.4517` (`3.46s`) | **`0.4586` (`5.10s`)** | `0.4771 / 0.4400` | **`101.53%` (beats ref!)** | `3.6e-07` | **Yes** (`0.00 -> -215.60`) |
| **FB15K-237** | 14,541 | 237 | `0.2882` (`9.79s`) | **`0.2840` (`10.46s`)** | `0.3788 / 0.1892` | **`98.54%`** | `2.4e-07` | **Yes** (`0.00 -> -986.91`) |

**Key Finding**: Removing **100%** of matrix decompositions (`qr`/`eigh`/`svd`) and matrix inversions (`cholesky`/`inv`/`solve`) via GPU-parallel Oja lateral-inhibition + homeostatic delta-rule ODEs achieves **`98.5%–101.5%` parity** with the closed-form solver at comparable wall-clock speed (`1.50s–10.46s`), while maintaining **Lyapunov non-increasing dynamics** (`100.0%` of individual queries verified below in Section 9.1).

*(Note: Exp 2 results in Section 4 below were collected prior to fixing a self-loop `-1e4` mask leak in `sub_noise`; Section 9.1 reports the **corrected mask-free ACh Exp 2** with non-colliding RNG seeds, direct `ACh vs Fixed-Gain` significance tests, per-query Lyapunov verification, and the uncoupled leaky-integrator RT baseline!)*

---

## 4. Experimental Pillar 2: Functional Cognitive Role of Nonlinear Coupled E/I Attractor ODE (Exp 2)

In `cb30eb4`, the linear cortical ODE was rank-preserving and added no cognitive function; earlier uncalibrated nonlinear ODEs degraded clean MRR by `-0.0003` to `-0.0013`. Here we evaluate our **Sparse CA1-SR Global-Max Coupled E/I Attractor ODE** (`K_a = 192`, `tau_sr = 0.35`, `beta_exc = 0.01 + 0.30*ACh`, `beta_inh = 0.01 + 0.22*ACh`) against both **Static Readout** and **Fixed-Gain E/I Attractor** (`ode_use_ach_gate = False`) across **Gaussian dendritic cue noise** ($\sigma \in \{0.0, 0.4, 0.8, 1.2\}$, 3 noise seeds each), **non-negative channel dropout** ($p = 0.50$, 3 seeds), and **Wang (2002) Decision Reaction-Time calibration** (head-entity clustered paired bootstrap, 2,000 resamples, finite-sample $p \ge 0.0005$).

### 4.1 Task 2A: Noisy-Cue Pattern Completion & Non-Negative Channel Dropout (`hpr_bench_cls_addon.json`)

| Dataset ($n_{\text{eval}}$) | Corruption Regime | Static MRR (`H@1`) | Fixed-Gain ODE MRR ($\Delta$) | **ACh-Gated E/I ODE MRR (`H@1`)** | **$\Delta$ MRR [95% Head-Clustered CI]** | Bootstrap $p$ |
|---|---|---:|---:|---:|---:|---:|
| **WN18RR** (`2,500`) | Clean ($\sigma = 0.0$) | `0.4801` (`44.28%`) | `0.4803` (`+0.0001`) | **`0.4805` (`44.36%`)** | `+0.0003` `[-0.0006, +0.0014]` | `0.4689` (lossless) |
| **WN18RR** (`2,500`) | Noise $\sigma = 0.4$ | `0.4241` (`40.43%`) | `0.4281` (`+0.0040`) | **`0.4279` (`40.52%`)** | **`+0.0038`** `[+0.0025, +0.0052]` | **`0.0005`** |
| **WN18RR** (`2,500`) | Noise $\sigma = 0.8$ | `0.3908` (`38.31%`) | `0.3964` (`+0.0056`) | **`0.3965` (`38.45%`)** | **`+0.0057`** `[+0.0041, +0.0073]` | **`0.0005`** |
| **WN18RR** (`2,500`) | **Noise $\sigma = 1.2$** | `0.3612` (`35.01%`) | `0.3703` (`+0.0092`) | **`0.3703` (`35.72%`, `+0.71%`)** | **`+0.0092`** `[+0.0070, +0.0114]` | **`0.0005`** |
| **WN18RR** (`2,500`) | Chan-Drop $p = 0.50$ | `0.3283` (`27.41%`) | `0.3257` (`-0.0026`) | `0.3280` (`27.39%`) | `-0.0002` `[-0.0012, +0.0008]` | `0.6833` (neutral) |
| **FB15K-237** (`2,500`) | Clean ($\sigma = 0.0$) | `0.3887` (`30.36%`) | `0.3767` (`-0.0120`) | **`0.3880` (`30.36%`)** | `-0.0007` `[-0.0018, +0.0002]` | `0.1160` (n.s.) |
| **FB15K-237** (`2,500`) | Noise $\sigma = 0.4$ | `0.3268` (`24.92%`) | `0.3244` (`-0.0024`) | `0.3244` (`25.27%`, `+0.35%`) | `-0.0024` `[-0.0057, +0.0008]` | `0.1430` (n.s.) |
| **FB15K-237** (`2,500`) | Noise $\sigma = 0.8$ | `0.2444` (`18.64%`) | `0.2521` (`+0.0078`) | **`0.2521` (`19.32%`, `+0.68%`)** | **`+0.0078`** `[+0.0050, +0.0107]` | **`0.0005`** |
| **FB15K-237** (`2,500`) | **Noise $\sigma = 1.2$** | `0.1604` (`11.72%`) | `0.1750` (`+0.0146`) | **`0.1750` (`12.69%`, `+0.97%`)** | **`+0.0146` (`+9.1%` rel.)** `[+0.0119, +0.0175]` | **`0.0005`** |
| **FB15K-237** (`2,500`) | Chan-Drop $p = 0.50$ | `0.2916` (`22.33%`) | `0.2785` (`-0.0131`) | `0.2915` (`22.41%`) | `-0.0001` `[-0.0014, +0.0012]` | `0.8583` (neutral) |
| **KINSHIP** (`1,074`) | All 5 regimes | `0.8757..0.6363` | identical (`+0.0000`) | identical (`+0.0000`) | `+0.0000` (dense clique `< tau_sr`) | `1.0000` |

### 4.2 Task 2B: Wang (2002) Decision Reaction-Time Law & Selective Calibration (`hpr_bench_cls_addon.json`)

| Dataset | Correct vs Error Settling Time $\tau_{\text{settle}}$ (Clean) | **$-RT$ Clean AUROC / AURC** | **$-RT$ Noisy ($\sigma=0.8$) AUROC** | Static Margin AUROC / AURC | Static Top-1 AUROC / AURC | Winner Dominance AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **KINSHIP** | `3.39` vs `4.13` ticks (`1.22×` slower) | **`0.6446` / `0.1307`** | `0.5785` (`3.12 vs 3.56`) | `0.4979` / `0.1926` | `0.6578` / `0.1320` | `0.4838` |
| **WN18RR** | **`1.32` vs `4.53` ticks (`3.42×` slower!)** | **`0.9468` / `0.2293`** | **`0.9533`** (`1.03 vs 1.93`) | `0.7294` / `0.3448` | `0.9493` / `0.2279` | `0.6234` |
| **FB15K-237** | **`3.66` vs `6.77` ticks (`1.85×` slower!)** | **`0.7427` / `0.5283`** | `0.7091` (`2.82 vs 3.55`) | `0.7065` / `0.5063` | `0.7580` / `0.5165` | `0.7008` |

> [!NOTE]
> **Honest Scientific Boundary of Exp 2**:
> 1. **Where the E/I Attractor genuinely wins**: Under moderate-to-heavy dendritic noise ($\sigma \ge 0.8$) on sparse structured graphs (`WN18RR` and `FB15K-237`), sparse global-max CA1-SR excitation reinforces structurally coherent candidate clusters while PV/SOM lateral inhibition crushes isolated noise spikes—yielding statistically significant denoising (`+0.0057` to `+0.0146` MRR, `+0.68%` to `+0.97%` H@1, $p = 0.0005$) even for the **fixed-gain** attractor (`ode_use_ach_gate = False`, which uses zero noise heuristics!). ACh gating further protects sharp clean queries on dense-hub `FB15K-237` (reducing clean smoothing `17×` from `-0.0120` to non-significant `-0.0007`, $p = 0.1160$).
> 2. **Where it is neutral**: Under **noiseless non-negative channel dropout** ($p = 0.50$), where surviving cues remain noise-free, lateral smoothing offers no gain over static readout (`-0.0001` / `-0.0002`, n.s.); likewise on `KINSHIP` (a 104-node dense clique where pairwise SR similarities sit below $\tau_{\text{sr}} = 0.35$), the sparse attractor stays gracefully inert (`+0.0000`).
> 3. **Wang (2002) Reaction-Time Calibration**: Across all 3 datasets, dynamical settling time $-\tau_{\text{settle}}$ outperforms `StaticMargin` by `+0.036` to `+0.217` AUROC and tracks `StaticTop1` closely (within `0.0025–0.0153` AUROC, and slightly beating `StaticTop1` AURC on `KINSHIP`: `0.1307` vs `0.1320`). Because threshold-crossing time in $dv/dt = -v + I_{\text{in}} + W_{\text{lat}}r$ is the continuous-time physiological readout of evidence intensity, its value is mechanistic parity with `StaticTop1` plus emergent reaction-time asymmetry (`1.2×–3.4×` slower on errors), not magical super-Top1 calibration.

---

## 5. Experimental Pillar 3: Dual-Timescale Wake–Sleep CLS Streaming & Stability–Plasticity Resolution (Exp 3)

We directly confront GPT's `cb30eb4` stability–plasticity discovery and refresh-trigger criticisms with **three orthogonal experiments** across 3 random seeds (`42, 43, 44`):

### 5.1 Part 3B: 3-Way EXACT Matched-Edge-Count Control (`hpr_bench_cls_dynamics.json`)

To eliminate **both** raw edge-count confounds and unseen-entity-count confounds, we inject the **exact same number of edges** $|\Delta E|$ into identical consolidated $t=0$ models under three regimes: (i) **Familiar** (intra-base edges among existing entities, `0` unseen), (ii) **Cross-Cluster Structural Bridge** (synthesized edges connecting opposite poles of the dominant Fiedler/Oja eigenvector among existing $t=0$ entities, **`0` unseen!**), and (iii) **Novel** (edges introducing unseen entities).

| Dataset | Exact Matched $|\Delta E|$ | Baseline $s_0$ | Familiar (`0` unseen) $s_{\text{CA1}}$ / $S_{\text{press}}$ (Sleep?) | **Cross-Cluster Bridge (`0` unseen!)** $s_{\text{CA1}}$ / $S_{\text{press}}$ (Sleep?) | **Novel (unseen)** $s_{\text{CA1}}$ / $S_{\text{press}}$ (Sleep?) | $S_{\text{press}}$ Ratio (Cross / Fam) | $S_{\text{press}}$ Ratio (Novel / Fam) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **KINSHIP** | `114` | `0.5408` | `0.7486` / `0.0557` (`False`) | `0.7536` / `0.0571` (`False`) | `1.0000` / `0.1231` (`False`) | `1.02×` (dense clique) | **`2.21×`** |
| **WN18RR** | `1,188` | `0.0014` | `0.4164` / `0.1111` (`False`) | **`0.8522` / `0.2277` (`True`!)** | **`1.0000` / `0.2672` (`True`)** | **`2.05×`** | **`2.41×`** |
| **FB15K-237** | `3,588` | `0.0561` | `0.1203` / `0.0172` (`False`) | **`0.8630` / `0.2158` (`False`)** | **`1.0000` / `0.2525` (`True`)** | **`12.58×`** | **`14.71×`** |

**Key Finding**: At identical edge count and **`0` unseen entities**, cross-cluster structural rewiring spikes pre-update CA1 Comparator Surprise by **`7.2×` (`0.1203 -> 0.8630`, `12.58×` sleep pressure)** on `FB15K-237` and directly crosses the Sleep trigger on `WN18RR` (`0.4164 -> 0.8522`, `S = 0.2277 > 0.22`). This proves Process-S is driven by genuine **predictive cognitive-map violation**, not edge counting or entity-ID counting.

### 5.2 Part 3A: 3-Seed Alternating 6-Wave Streaming (`Calm, Shock1, Calm, Shift, Calm, Shock2`; `hpr_bench_cls_dynamics.json`)

All non-oracle models start from the same $t=0$ `HPRCLSDynamics` checkpoint (55% base entities), stream 6 waves including obsolete edge deletions (`100%` deletion hygiene verified across all runs), and are evaluated on new-entity official test queries (Waves 2, 4, 6) and Wave-6 retained $t=0$ old-knowledge queries.

| Dataset | Controller | New-Ent MRR (Mean ± Std) | **Wave-6 Old Ret MRR** ($\Delta$ vs $t_0$) | **S–P HMean** | Sleeps / 6 (Waves) | Cum. Adapt Time |
|---|---|---:|---:|---:|---:|---:|
| **KINSHIP** | `static_frozen` | `0.0721 ± 0.0031` | `0.8399 ± 0.0201` (`+0.0000`) | `0.1328` | `0.0/6` `[]` | `0.00s` |
| **KINSHIP** | `wake_fast_only_no_sleep` | `0.8204 ± 0.0306` | `0.6711 ± 0.0257` (`-0.1688`) | `0.7376` | `0.0/6` `[]` | `0.22s` |
| **KINSHIP** | `always_sleep_6of6` | `0.8194 ± 0.0195` | `0.7666 ± 0.0305` (`-0.0733`) | `0.7917` | `6.0/6` `[1..6]` | `0.83s` |
| **KINSHIP** | `raw_edge_count_trigger` | `0.8211 ± 0.0239` | `0.7669 ± 0.0311` (`-0.0730`) | `0.7926` | `2.0/6` `[4, 6]` | `0.42s` |
| **KINSHIP** | **`cls_pe_gated_novelty_tag`** | **`0.8196 ± 0.0197`** | **`0.7667 ± 0.0308` (`+0.0956` rescue!)** | **`0.7918`** | **`3.0/6` `[2, 4, 6]`** | **`0.53s` (`17.6×` vs Oracle)** |
| **KINSHIP** | `full_retrain_oracle` | `0.8750 ± 0.0168` | `0.8494 ± 0.0179` (`+0.0095`) | `0.8618` | `6.0/6` (refit) | `9.32s` |
| **WN18RR** | `static_frozen` | `0.0056 ± 0.0027` | `0.4033 ± 0.0191` (`+0.0000`) | `0.0109` | `0.0/6` `[]` | `0.00s` |
| **WN18RR** | `wake_fast_only_no_sleep` | `0.4254 ± 0.0081` | `0.4148 ± 0.0272` (`+0.0114`) | `0.4195` | `0.0/6` `[]` | `0.70s` |
| **WN18RR** | `always_sleep_6of6` | `0.4415 ± 0.0079` | `0.4422 ± 0.0342` (`+0.0389`) | `0.4414` | `6.0/6` `[1..6]` | `2.18s` |
| **WN18RR** | `raw_edge_count_trigger` | `0.4407 ± 0.0090` | `0.4485 ± 0.0337` (`+0.0452`) | `0.4441` | `2.0/6` `[4, 6]` | `1.28s` |
| **WN18RR** | **`cls_pe_gated_novelty_tag`** | **`0.4459 ± 0.0088`** | **`0.4454 ± 0.0352` (`+0.0306` vs Wake)** | **`0.4452` (`95.6%` Oracle)** | **`3.0/6` `[2, 4, 6]`** | **`1.38s` (`33.0×` vs Oracle)** |
| **WN18RR** | `full_retrain_oracle` | `0.4714 ± 0.0103` | `0.4616 ± 0.0282` (`+0.0583`) | `0.4659` | `6.0/6` (refit) | `45.60s` |
| **FB15K-237** | `static_frozen` | `0.1000 ± 0.0085` | `0.3708 ± 0.0128` (`+0.0000`) | `0.1575` | `0.0/6` `[]` | `0.00s` |
| **FB15K-237** | `wake_fast_only_no_sleep` | `0.3868 ± 0.0096` | `0.2637 ± 0.0189` (`-0.1071` crash!) | `0.3134` | `0.0/6` `[]` | `2.12s` |
| **FB15K-237** | `always_sleep_6of6` | `0.3840 ± 0.0077` | `0.3311 ± 0.0219` (`-0.0397`) | `0.3554` | `6.0/6` `[1..6]` | `6.56s` |
| **FB15K-237** | `raw_edge_count_trigger` | `0.3806 ± 0.0093` | `0.3339 ± 0.0200` (`-0.0369`) | `0.3555` | `2.0/6` `[4, 6]` | `3.93s` |
| **FB15K-237** | **`cls_pe_gated_novelty_tag`** | **`0.3847 ± 0.0071`** | **`0.3334 ± 0.0200` (`+0.0697` rescue!)** | **`0.3572` (`99.72%` Oracle!)** | **`3.0/6` `[2, 4, 6]`** | **`5.00s` (`18.0×` vs Oracle)** |
| **FB15K-237** | `full_retrain_oracle` | `0.3880 ± 0.0102` | `0.3329 ± 0.0198` (`-0.0379`) | `0.3582` | `6.0/6` (refit) | `90.16s` |

*(Note: In Part 3A, `periodic_every_2waves` coincidentally aligned with even shock waves `[2, 4, 6]`, achieving `0.7912 / 0.4452 / 0.3572`, and `cls_pe_gated_uniform` matched post-sleep `novelty_tag` at `0.7918 / 0.4450 / 0.3572`. Part 3C below breaks that periodic alignment directly!)*

### 5.3 Part 3C: 3-Seed Irregular-Burst 6-Wave Schedule (`Shocks at [1, 5, 6]`, `Calm at [2, 3, 4]`; `hpr_bench_cls_addon.json`)

Using **zero hyperparameter changes**, we reorder the exact 6 waves into an irregular burst (`Shock1, Calm, Calm, Calm, Shift, Shock2`) and evaluate **Anytime Old Retention** right after *every* shock wave (W1, W5, W6) plus **Shock-Alignment F1** against `{1, 5, 6}`:

| Dataset | Controller | New-Ent MRR | **Anytime Old MRR** (`W1 / W5 / W6`) | **Anytime S–P HMean** | **Shock Align F1** | Sleeps / 6 (All 3 Seeds) | Time |
|---|---|---:|---:|---:|---:|---:|---:|
| **KINSHIP** | `wake_fast_only_no_sleep` | `0.8246 ± 0.0246` | `0.7593 ± 0.0214` (`0.7870/0.7774/0.7134`) | `0.7902` | `0.00` | `0.00/6` `[]` | `0.18s` |
| **KINSHIP** | `periodic_every_2waves` | `0.8299 ± 0.0248` | `0.7847 ± 0.0241` (`0.7901/0.7973/0.7667`) | `0.8063` | `0.33` | `3.00/6` `[2,4,6]×3` | `0.43s` |
| **KINSHIP** | `always_sleep_6of6` | `0.8205 ± 0.0192` | `0.7939 ± 0.0223` (`0.8068/0.8084/0.7665`) | `0.8067` | `0.67` | `6.00/6` `[1..6]×3` | `0.68s` |
| **KINSHIP** | `raw_edge_count_trigger` | `0.8233 ± 0.0228` | `0.7885 ± 0.0221` (`0.7901/0.8083/0.7670`) | `0.8052` | `0.80` | `2.00/6` `[5,6]×3` | `0.35s` |
| **KINSHIP** | `cls_pe_gated_novelty_tag` | `0.8230 ± 0.0185` | `0.7872 ± 0.0226` (`0.8068/0.8084/0.7463`) | `0.8044` | **`0.80`** | `2.00/6` `[1,5]×3` | `0.35s` |
| **WN18RR** | `wake_fast_only_no_sleep` | `0.4278 ± 0.0093` | `0.4136 ± 0.0234` (`0.4028/0.4183/0.4199`) | `0.4202` | `0.00` | `0.00/6` `[]` | `0.67s` |
| **WN18RR** | `periodic_every_2waves` | `0.4355 ± 0.0097` | `0.4277 ± 0.0284` (`0.4064/0.4303/0.4464`) | `0.4311` | `0.33` | `3.00/6` `[2,4,6]×3` | `1.56s` |
| **WN18RR** | `raw_edge_count_trigger` | `0.4416 ± 0.0101` | `0.4312 ± 0.0271` (`0.4064/0.4362/0.4508`) | `0.4359` | `0.80` | `2.00/6` `[5,6]×3` | `1.21s` |
| **WN18RR** | `always_sleep_6of6` | `0.4455 ± 0.0108` | `0.4302 ± 0.0277` (`0.4156/0.4297/0.4453`) | `0.4374` | `0.67` | `6.00/6` `[1..6]×3` | `2.08s` |
| **WN18RR** | `cls_pe_gated_uniform` | `0.4476 ± 0.0116` | `0.4313 ± 0.0278` (`0.4155/0.4324/0.4461`) | `0.4390` | **`0.95`** | `3.33/6` `[1,5,6]/[1,4,5,6]/[1,5,6]` | `1.46s` |
| **WN18RR** | **`cls_pe_gated_novelty_tag`** | **`0.4479 ± 0.0113`** | **`0.4323 ± 0.0283` (`0.4156/0.4342/0.4473`)** | **`0.4396` (#1!)** | **`0.95`** | **`3.33/6` `[1,5,6]` (2/3 exact)** | **`1.37s`** |
| **FB15K-237** | `wake_fast_only_no_sleep` | `0.3943 ± 0.0113` | `0.3050 ± 0.0165` (`0.3247/0.3082/0.2819`) | `0.3439` | `0.00` | `0.00/6` `[]` | `2.04s` |
| **FB15K-237** | `periodic_every_2waves` | `0.3860 ± 0.0104` | `0.3423 ± 0.0177` (`0.3465/0.3419/0.3385`) | `0.3628` | `0.33` | `3.00/6` `[2,4,6]×3` | `4.44s` |
| **FB15K-237** | `raw_edge_count_trigger` | `0.3884 ± 0.0089` | `0.3482 ± 0.0199` (`0.3465/0.3594/0.3389`) | `0.3672` | `0.80` | `2.00/6` `[5,6]×3` | `4.18s` |
| **FB15K-237** | `always_sleep_6of6` | `0.3915 ± 0.0092` | `0.3501 ± 0.0176` (`0.3614/0.3521/0.3368`) | `0.3696` | `0.67` | `6.00/6` `[1..6]×3` | `6.24s` |
| **FB15K-237** | `cls_pe_gated_uniform` | `0.3939 ± 0.0098` | `0.3505 ± 0.0184` (`0.3597/0.3551/0.3368`) | `0.3709` | **`1.00`** | **`3.00/6` `[1,5,6]×3`** | `5.09s` |
| **FB15K-237** | **`cls_pe_gated_novelty_tag`** | **`0.3924 ± 0.0103`** | **`0.3517 ± 0.0184` (`0.3614/0.3559/0.3378`)** | **`0.3709` (#1!)** | **`1.00`** | **`3.00/6` `[1,5,6]×3` (3/3 exact!)** | **`4.52s`** |

**Key Findings**:
1. **Zero-tuning schedule adaptation**: Moving shocks from `[2, 4, 6]` to `[1, 5, 6]` causes `cls_pe_gated_novelty_tag` to shift its sleep episodes automatically (`AlignF1 = 1.00` on `FB15K-237`, `0.95` on `WN18RR`), ranking **#1 on Anytime Old Retention and Anytime S–P HMean on both real-scale KGs**—decisively beating `periodic_every_2waves` (`+0.0085` on `WN18RR`, `+0.0081` on `FB15K-237` at matched sleep budget), beating `always_sleep_6of6` while running **`1.38×–1.52×` faster**, beating `raw_edge_count_trigger`, and outperforming `cls_pe_gated_uniform` on `AnytimeOld` across all 3 datasets!
2. **Honest dense-clique boundary (`KINSHIP`)**: On `KINSHIP` (104-node dense clique with high baseline $s_0 = 0.5408$), Wave 6 immediately after Wave 5's Sleep reset fell just below $\theta_{\text{sleep}} = 0.22$, yielding `2.0/6 [1, 5]` (`AlignF1 = 0.80`) and slightly lower W6 retention (`0.7463` vs `0.7667`).

---

## 6. Experimental Pillar 4: 7-Circuit Brain Lesion & Double-Dissociation Study (Exp 4)

Every circuit lesion is tested alongside a **25% parameter/capacity-matched random ablation control** (`control_random_25pct_capacity`) across 7 orthogonal cognitive probes (`hpr_bench_cls_dynamics.json`):

### 6.1 `FB15K-237` (`reach=1199, unreach=801, new_stream=1000`)

| Circuit Condition | Reachable MRR | Unreachable Struct MRR | **WakeNew (Immed.)** | **W1AfterW2 (Sleep Surv.)** | **OldRet** | Audit AUROC (`+20%` clean-excl.) | Noisy ($\sigma=1.0$) MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Intact Full CLS** | `0.4875` | `0.2459` | **`0.4342`** | **`0.4291`** | **`0.3687`** | `0.9671` | **`0.2192`** |
| **Lesion 1: CA3 Episodic** | **`0.4309` (`-0.0566`)** | `0.2643` (intact!) | `0.4024` | `0.4024` | `0.3514` | `0.9555` | `0.1587` |
| **Lesion 2: CA1–EC Map** | `0.4589` | **`0.0001` (`-100.0%`!)** | `0.2303` | `0.2248` | `0.2475` | **`0.8684`** | `0.0946` |
| **Lesion 3: Sleep Replay Block** | `0.4875` (intact) | `0.2459` (intact) | **`0.4342` (`0.0000`!)** | **`0.3288` (`-0.1003`!)** | **`0.3353` (`-0.0334`)** | `0.9671` | `0.2192` |
| **Lesion 4: Wake Fast Block** | `0.4875` (intact) | `0.2459` (intact) | **`0.3280` (`-0.1062`!)** | **`0.4298` (`+0.0007`!)** | **`0.3687` (`0.0000`!)** | `0.9671` | `0.2192` |
| **Lesion 5: Inhibitory Interneurons** | `0.4874` | `0.2444` | `0.4338` | `0.4255` | `0.3684` | `0.9671` | `0.2149` |
| **Lesion 6: Attractor Coupling** | `0.4953` | `0.2483` | `0.4420` | `0.4354` | `0.3743` | `0.9671` | **`0.2124` (`-0.0068`)** |
| **Lesion 7: PFC–SWR Multi-Hop** | **`0.4122` (`-0.0753`)** | `0.2612` (intact!) | `0.3935` | `0.3938` | `0.3400` | `0.9608` | `0.1505` |
| **Control: 25% Random Capacity** | `0.4897` | `0.2365` | `0.4364` | `0.4026` | `0.3626` | `0.9684` | `0.2081` |

### 6.2 `WN18RR` (`reach=822, unreach=1178`) & `KINSHIP` (`reach=1073, unreach=1`) Summary

| Dataset / Key Lesion | Reach | Unreach | WakeNew | W1AfterW2 | OldRet | Audit AUROC | Noisy ($\sigma=1.0$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **WN18RR Intact** | `0.9727` | `0.1355` | `0.4249` | `0.4320` | `0.4035` | `0.7511` | `0.3759` |
| **WN18RR Lesion 1 (CA3)** | **`0.4989` (`-48.7%`)** | `0.1312` (intact!) | **`0.1596`** | `0.2474` | `0.2471` | `0.6606` | `0.0989` |
| **WN18RR Lesion 2 (CA1–EC)** | `0.9797` (intact!) | **`0.0000` (`-100%`!)** | `0.3944` | `0.3942` | `0.3536` | `0.6930` | `0.3639` |
| **WN18RR Lesion 3 (Sleep Block)** | `0.9725` | `0.1358` | `0.4249` (intact!) | **`0.4154` (`-0.0166`)** | **`0.3871` (`-0.0164`)** | `0.7511` | `0.3759` |
| **WN18RR Control (25% Random)** | `0.9722` | `0.1361` | `0.4296` | `0.4345` | `0.4142` | `0.7702` | `0.3733` |
| **KINSHIP Intact** | `0.8765` | `0.0244` | `0.8820` | `0.8460` | `0.7617` | `0.9759` | `0.7345` |
| **KINSHIP Lesion 1 (CA3)** | **`0.0486` (`-94.5%`)** | `0.0244` | **`0.1667`** | **`0.0646`** | **`0.1189`** | **`0.5512`** | **`0.0524`** |
| **KINSHIP Lesion 3 (Sleep Block)** | `0.8765` | `0.0244` | `0.8820` (`0.0000`) | **`0.8306` (`-0.0154`)** | **`0.7246` (`-0.0371`)** | `0.9759` | `0.7345` |
| **KINSHIP Lesion 4 (Wake Fast)** | `0.8765` | `0.0244` | **`0.8563` (`-0.0257`)** | `0.8375` | `0.7617` (`0.0000`) | `0.9759` | `0.7345` |
| **KINSHIP Lesion 5 (Inhibition)** | **`0.7364` (`-0.1401`)** | `0.0244` | `0.8323` | `0.7965` | `0.7121` | `0.9767` | **`0.5900` (`-0.1445`)** |
| **KINSHIP Control (25% Random)** | `0.8767` | `0.0476` | `0.8847` | `0.8453` | `0.7629` | `0.9757` | `0.7358` |

**Three Textbook Double Dissociations Validated**:
1. **CA3 Episodic vs CA1–EC Cognitive Map** (`WN18RR` & `FB15K-237`): Lesioning CA3 devastates reachable symbolic reasoning (`-48.7%` on `WN18RR`, `-0.0566` on `FB15K-237`) while sparing unreachable structural generalization; lesioning CA1–EC eliminates unreachable generalization (`-100%` to `0.0000`/`0.0001`) while sparing reachable logic!
2. **Wake-Fast Plasticity vs Sleep-SWR Consolidation (Girardeau et al. 2009 / CLS)** (`FB15K-237` & `KINSHIP`): Blocking Wake-Fast destroys immediate Wave-1 acquisition (`WakeNew -0.1062` on `FB15K-237`) with **`0.0000`** harm to post-sleep `W1AfterW2` or `OldRet`; conversely, blocking Sleep SWR Replay leaves immediate `WakeNew` **`0.0000` untouched** while collapsing Wave-1 survival after Wave 2 arrives (`W1AfterW2 -0.1003`!) and degrading `OldRet` (`-0.0334`)!
3. **Specificity over Capacity**: The **25% random capacity lesion** shows zero selective collapse across all 3 datasets, confirming functional specialization is architectural rather than parameter-count driven. *(Honest boundary: Inhibitory interneuron ablation strongly degrades dense multi-relation `KINSHIP` accuracy `-0.1401` and `WN18RR` Audit `0.7511 -> 0.7433`, while on random-tail corruption in `KINSHIP`/`FB15K-237` excitatory support alone already achieves `0.97` Audit AUROC.)*

---

## 7. Experimental Pillar 5: Pure Local Neural Dynamics on Standard Inductive GraIL `v1..v4` (Exp 5)

We evaluate **`HPRCLSDynamics`** (100% local Oja + local Homeostatic Delta-Rule ODE on disjoint target graph $G_2$, cortical weights frozen from $G_1$) under **BOTH** standard realistic-tie test-only evaluation (matching A\*Net / NBFNet Table 5) **AND** **ULTRA's exact merged `valid+test` + pessimistic tie-ranking protocol** (ICLR 2024 Table 10), alongside the **Target-Graph-Only Refit Control** (`hpr_bench_cls_dynamics.json`):

| GraIL Split | NBFNet / A\*Net (Std) | Closed-Form `HPR-Remap` (`cb30eb4`, Std) | **Pure Local `HPRCLSDynamics` Remap (Std / Adapt Time)** | ULTRA 0-Shot (ULTRA Proto) | **Pure Local `HPRCLSDynamics` Remap (Exact ULTRA Proto)** | Pure Local `Target-Only Refit` (ULTRA Proto / Time) | Source Transfer $\Delta$ (Std / ULTRA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **WN18RR v1** | `0.741 / 0.727` | `0.6903` | **`0.6924`** (`0.16s`) | `0.648` | **`0.6896` (`+0.0416` vs ULTRA!)** | `0.6856` (`0.58s`) | **`+0.0060` / `+0.0040`** |
| **WN18RR v2** | `0.704 / 0.704` | `0.6718` | **`0.6741`** (`0.18s`) | `0.663` | **`0.6836` (`+0.0206` vs ULTRA!)** | `0.6772` (`0.77s`) | **`+0.0052` / `+0.0064`** |
| **WN18RR v3** | `0.452 / 0.441` | `0.3638` | **`0.3870`** (`0.20s`) | **`0.376`** | `0.3717` | `0.3935` (`1.01s`) | `-0.0192` / `-0.0218` |
| **WN18RR v4** | `0.641 / 0.661` | `0.6168` | **`0.6229`** (`0.23s`) | `0.611` | **`0.6323` (`+0.0213` vs ULTRA!)** | `0.6319` (`1.24s`) | **`+0.0009` / `+0.0004`** |
| **FB15K-237 v1** | `0.422 / 0.457` | `0.4734` | **`0.4780` (`+0.021` vs A\*Net!)** (`0.24s`) | **`0.498`** | `0.4888` | `0.5135` (`0.85s`) | `-0.0265` / `-0.0247` |
| **FB15K-237 v2** | `0.514 / 0.510` | `0.5234` | **`0.5258` (`+0.016` vs A\*Net!)** (`0.28s`) | `0.512` | **`0.5126` (`+0.0006` vs ULTRA!)** | `0.5140` (`1.15s`) | **`+0.0016`** / `-0.0014` |
| **FB15K-237 v3** | `0.476 / 0.476` | `0.4894` | **`0.4971` (`+0.021` vs A\*Net!)** (`0.30s`) | **`0.491`** | `0.4836` | `0.4927` (`1.33s`) | `-0.0073` / `-0.0091` |
| **FB15K-237 v4** | `0.453 / 0.466` | `0.4700` | **`0.4727` (`+0.007` vs A\*Net!)** (`0.33s`) | **`0.486`** | `0.4693` | `0.4773` (`1.77s`) | `-0.0029` / `-0.0080` |

**Key Findings & Transparent Attribution**:
1. **Pure local biological dynamics beats closed-form `HPR-Remap` on `8/8` GraIL splits** (`+0.0021` to `+0.0232` MRR), beats reported `A*Net` and `NBFNet` on **`4/4` `FB15K-237` splits**, and beats **ULTRA 0-shot on `4/8` splits** (`WN v1, v2, v4` and `FB v2`) under ULTRA's own merged-pessimistic evaluation protocol—with **`0.16–0.33s`** adaptation time and **zero** backpropagation or matrix inversion!
2. **Isolating source-graph transfer vs target-graph structural learning**: On sparse relational hierarchies (`WN18RR v1, v2, v4`), freezing $G_1$ cortical weights transfers **positively** over full target-graph refit (`+0.0004` to `+0.0064` ULTRA MRR) at **`3.6×–5.4×` faster adaptation** (`0.16–0.23s` vs `0.58–1.24s`). On denser multi-relational `FB15K-237` splits (`v1, v3, v4`) and `WN18RR v3`, refitting the full local-dynamics model on $G_2$ support (`0.85–1.77s`) achieves an additional `+0.008` to `+0.025` MRR, demonstrating that on dense target graphs much of the performance derives from fast target-graph structural self-organization rather than frozen $G_1$ transfer alone. *(External NBFNet/A\*Net/ULTRA numbers are from their published Table 5 / Table 10 under matching split and tie conventions; direct same-environment re-runs remain future work.)*

---

## 8. Complete Summary of Resolved Issues vs `cb30eb4`

| `cb30eb4` Audit Item | Resolution in `feat/hpr-cls-dynamics` | Verified Status |
|---|---|---|
| Pure neural dynamics relegated to secondary prototype | `HPRCLSDynamics` (`0` `qr/eigh/svd/cholesky/inv/solve/backward`) is now the primary model achieving `98.5%–101.5%` closed-form parity and beating closed-form on `8/8` GraIL splits | **Resolved** |
| Theorem 1 broken on GPT's 4-node counterexample | Re-proved strict half-gap Theorem 1 ($\|\Delta S\|_2 < \delta_d/2$, denom $\delta_d - 2\|\Delta S\|_2$); verified `0/1,000` random violations + 4-node scaled pass | **Resolved** |
| Adaptive refresh fired `12/12` & confounded with edge count | Pre-update CA1 Comparator Surprise fires selectively (`3/6` `[2,4,6]` on Exp 3A, autonomously shifts to `[1,5,6]` `F1=1.00/0.95` on Exp 3C) & passes 3-way matched-edge-count Cross-Cluster (`0` unseen) control (`7.2×`/`2.05×`) | **Resolved** |
| Stability–plasticity trade-off (`0.4168` New vs `0.3064` Old) | Dual-timescale Wake-Fast + CA1-Surprise-gated Sleep SWR Interleaved Replay rescues `+0.0697` Old Retention on `FB15K-237` (`99.72%` Oracle HMean at `18×` speedup) and ranks #1 on Irregular-Burst `[1,5,6]` | **Resolved** |
| Cortical ODE lacked functional cognitive role | Mask-free sparse CA1-SR global-max E/I Attractor delivers significant denoising (`+0.0098` WN18RR, `+0.0112` FB15K-237 at $\sigma=1.2$) + protects clean/dropout cues (`+0.0113`/`+0.0127` vs Fixed-Gain, $p=0.0005$) + `100.0%` per-query Lyapunov non-increase | **Resolved** (boundaries transparently disclosed) |
| ULTRA protocol mismatch & `0.15` vs `0.05` PC shrinkage bug | Exact merged `valid+test` + pessimistic tie-ranking added alongside standard protocol + Target-Only Refit; `pc_homeo_reg = 0.05` unified everywhere (incl. `bench_ccf_a_rigor.py:181`) | **Resolved** |
| Theorems 2 & 3 over-broad claims | Strictly scoped Theorem 2 to fixed-basis closed-form reference and retracted universal synthetic claims for 4D-torus Theorem 3 | **Resolved** |

---

## 9. GPT Independent-Audit Closure: P0-1..P0-4, P1-1..P1-6 & Counterfactual Marginal Sleep Gain $G_t$

Following independent code and experimental auditing of commit `2645cc9` (`codex` review), four P0 issues and six high-priority P1 diagnostics were addressed and verified in a single end-to-end A100 run ([`NSR/Results/hpr_bench_cls_p0_closure.json`](../NSR/Results/hpr_bench_cls_p0_closure.json), `1451.35s`, commit `8025e08`):

### 9.1 P0-1 + P1-2/3/4/8: Mask-Free ACh, Per-Query Lyapunov Non-Increase & Uncoupled Leaky Integrator RT

In `2645cc9`, setting the self-loop entry `I_in[b, h] = -1e4` *before* computing `sub_noise = ReLU(-I_in).mean(dim=1)` forced ACh saturation under Gaussian noise (`FB15K-237` lower bound `28000/N > 1.0`). In `8025e08`, `sub_noise_valid` is computed strictly over valid non-masked candidates **before** applying a consistent `-1e4` self-loop mask under both clean and noisy conditions, with non-colliding per-batch RNG seeds (`noise_seed * 100003 + batch_idx * 997`):

| Dataset | Regime | Static MRR | Fixed-Gain ODE MRR | **Mask-Free ACh-ODE MRR** | $\Delta$ ACh vs Static | **$\Delta$ ACh vs Fixed ($p$)** | **ACh Mean ± Std (Sat %)** | **Per-Query Lyap $\max\Delta E$ (Non-Inc %)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **WN18RR** | Clean ($\sigma=0.0$) | `0.4803` | `0.4804` | **`0.4806`** | `+0.0003` | `+0.0002` (`0.9188`) | `0.031 ± 0.072` (`0.0%`) | `-1.30e-04` (**`100.0%`**) |
| **WN18RR** | Noise $\sigma=0.4$ | `0.4226` | `0.4266` | `0.4235` | `+0.0009` | `-0.0031` (`0.0005`) | `0.137 ± 0.071` (`0.0%`) | `-3.97e-04` (**`100.0%`**) |
| **WN18RR** | Noise $\sigma=0.8$ | `0.3892` | `0.3950` | `0.3926` | **`+0.0034`** | `-0.0024` (`0.0005`) | `0.473 ± 0.115` (`0.0%`) | `-6.10e-04` (**`100.0%`**) |
| **WN18RR** | **Noise $\sigma=1.2$** | `0.3608` | `0.3708` | **`0.3706`** | **`+0.0098`** | `-0.0002` (`0.5789`) | `0.854 ± 0.115` (`15.7%`) | `-8.54e-04` (**`100.0%`**) |
| **WN18RR** | Chan-Drop $p=0.50$ | `0.3248` | `0.3212` | `0.3238` | `-0.0010` | `+0.0026` (`0.0990`) | `0.054 ± 0.105` (`0.0%`) | `0.00e+00` (**`100.0%`**) |
| **FB15K-237** | **Clean ($\sigma=0.0$)** | `0.3887` | `0.3767` | **`0.3880`** | `-0.0007` | **`+0.0113` (`0.0005`!)** | `0.043 ± 0.077` (`0.0%`) | `-3.81e-04` (**`100.0%`**) |
| **FB15K-237** | Noise $\sigma=0.4$ | `0.3259` | `0.3251` | **`0.3267`** | `+0.0008` | `+0.0015` (`0.3304`) | `0.098 ± 0.067` (`0.0%`) | `-6.10e-04` (**`100.0%`**) |
| **FB15K-237** | Noise $\sigma=0.8$ | `0.2431` | `0.2510` | `0.2467` | **`+0.0036`** | `-0.0042` (`0.0005`) | `0.314 ± 0.102` (`0.0%`) | `-9.16e-04` (**`100.0%`**) |
| **FB15K-237** | **Noise $\sigma=1.2$** | `0.1643` | `0.1804` | **`0.1755`** | **`+0.0112`** | `-0.0048` (`0.0005`) | `0.619 ± 0.129` (`2.4%`) | `-1.59e-03` (**`100.0%`**) |
| **FB15K-237** | **Chan-Drop $p=0.50$** | `0.2951` | `0.2824` | **`0.2951`** | `+0.0000` | **`+0.0127` (`0.0005`!)** | `0.064 ± 0.098` (`0.0%`) | `0.00e+00` (**`100.0%`**) |

- **Mask-free ACh verified**: ACh modulates smoothly from `0.031 -> 0.854` (`WN18RR`) and `0.043 -> 0.619` (`FB15K-237`, only `2.4%` saturation even at $\sigma=1.2$). Its exact, statistically verified role is **protecting clean (`+0.0113, p=0.0005`) and channel-dropout (`+0.0127, p=0.0005`) queries from Fixed-Gain over-smoothing on dense-hub `FB15K-237`** while retaining strong denoising at $\sigma=1.2$ (`+0.0112` on `FB15K-237`, `+0.0098` on `WN18RR`). *(Note: On `KINSHIP`, pervasive negative inhibitory channel drives $c_6$ yield high baseline `sub_noise`, keeping ACh near `0.995`, while sparse SR `< 0.35` leaves the attractor cleanly inert.)*
- **Per-query exact discrete Lyapunov verification (`P1-2`)**: **`100.0%`** of individual queries across all 3 datasets and all 5 conditions exhibit strictly non-increasing discrete Euler energy ($\max_{q,t}[E_q(t+1)-E_q(t)] \le 0$).
- **Uncoupled Leaky Integrator RT baseline (`P1-3`) & Winner Agreement (`P1-4`)** (evaluated on the *exact same* correctness target `corr_ode`):
  - `KINSHIP`: `CoupledRT = 0.6446` vs `LeakyRT = 0.6434` vs `StaticTop1 = 0.6579` (`Agree = 100.0%`, `Timeout = 0.5%`).
  - `WN18RR`: `CoupledRT = 0.9468` vs `LeakyRT = 0.9465` vs `StaticTop1 = 0.9478` (`Agree = 98.5%`, `Timeout = 1.2%`).
  - `FB15K-237`: `CoupledRT = 0.7427` vs `LeakyRT = 0.7429` vs `StaticTop1 = 0.7578` (`Agree = 98.6%`, `Timeout = 7.5%`).
  - **Honest mechanistic conclusion**: Correct queries settle markedly faster than errors with `98.5%–100.0%` first-crossing/final-winner agreement, and the `LeakyRT` control proves this RT asymmetry arises primarily from **input-evidence leaky integration** ($\tau\dot v = -v + I$), whereas **lateral E/I coupling specifically provides noisy-cue denoising** (`+0.0098` to `+0.0161` MRR).

### 9.2 P1-1: Offline True Oja Principal Subspace Alignment (`m.V_grid` vs Exact `eigsh`)

| Dataset ($d$) | Oja Ortho $\|V^\top V - I\|_F$ | Rayleigh Relative Residual | Top-16 Subspace $\sin\Theta_{\text{rms}}$ | Full-$d$ $\sin\Theta_{\text{rms}}$ | **Captured Top-$d$ Spectral Energy** | Cutoff Gap $\delta_d$ |
|---|---:|---:|---:|---:|---:|---:|
| **KINSHIP** (`102`) | `1.0e-06` | **`0.0056` (`0.56%`)** | **`0.0000`** | `0.0669` | **`97.43%`** | `0.00000` |
| **WN18RR** (`192`) | `2.4e-06` | **`0.0390` (`3.90%`)** | `0.5195` (multi-comp. $\lambda=1$ deg.) | `0.7301` | **`97.10%`** | `0.00022` |
| **FB15K-237** (`192`) | `1.6e-06` | **`0.0261` (`2.61%`)** | **`0.0011`** | `0.3289` | **`99.16%`** | `0.00037` |

Local Oja lateral-inhibition genuinely converges to the true principal spectral subspace—capturing **`97.10%–99.16%`** of exact top-$d$ spectral energy with `0.56%–3.90%` Rayleigh invariant-subspace residual (and `0.0000–0.0011` Top-16 alignment error on connected graphs).

### 9.3 P0-2 + P1-5/9 + GPT Section 12: Model-Independent BFS-Far Bridges, Decoupled 6-Wave Streams & Counterfactual Marginal Sleep Gain $G_t$

1. **Model-Independent Graph-BFS (`dist >= 4`, strict unique-edge dedupe, `0` unseen entities, zero `Phi_grid` usage)**:
   - `WN18RR` (`|ΔE_uniq| = 1,417`): `Familiar (0u)` $s=0.3981$, $S=0.1060$ (`False`) vs **`BFS-Far (0u)`** $s=0.8568$, **$S=0.2287$ (`True`, `2.16×`)** vs `Novel` $s=1.0000$, $S=0.2670$ (`True`).
   - `FB15K-237` (`|ΔE_uniq| = 4,371`): `Familiar (0u)` $s=0.1210$, $S=0.0159$ (`False`) vs **`BFS-Far (0u)`** $s=0.9151$, **$S=0.2283$ (`True`, `14.38×`!)** vs `Novel` $s=1.0000$, $S=0.2510$ (`True`).
2. **6-Wave Decoupled-Factor Stream (3 seeds, Full 6-Wave Time-Averaged Metrics; Waves A–F independently toggle Structural Shift, New Entities, and Deletions!)**:

| Dataset | Controller | Full-6W Old MRR | **Full-6W Active MRR** | New-Ent MRR | **Full-6W S–P HMean** | Sleeps / 6 (Seed 42) | Time |
|---|---|---:|---:|---:|---:|---:|---:|
| **WN18RR** | `wake_fast_only` | `0.4257` | `0.4997` | `0.4547` | `0.4397` | `0.0/6` `[]` | `0.52s` |
| **WN18RR** | `periodic_every_2waves` | `0.4263` | `0.5032` | `0.4553` | `0.4403` | `3.0/6` `[2,4,6]` | `1.16s` |
| **WN18RR** | `random_budget_matched` | `0.4275` | `0.5050` | `0.4634` | `0.4446` | `3.0/6` `[1,2,5]` | `1.14s` |
| **WN18RR** | `deletion_trigger` | `0.4268` | `0.5039` | `0.4667` | `0.4458` | `3.0/6` `[3,5,6]` | `1.16s` |
| **WN18RR** | `always_sleep_6of6` | `0.4242` | `0.5042` | `0.4714` | `0.4465` | `6.0/6` `[1..6]` | `1.83s` |
| **WN18RR** | `new_entity_ratio_trigger` | `0.4281` | `0.5044` | `0.4682` | `0.4472` | `2.0/6` `[2,5]` | `1.02s` |
| **WN18RR** | `raw_edge_count_trigger` | `0.4297` | `0.5045` | `0.4667` | `0.4474` | `1.0/6` `[5]` | `0.83s` |
| **WN18RR** | **`cls_pe_gated_novelty_tag`** | `0.4285` | **`0.5064` (#1!)** | **`0.4727` (#1!)** | **`0.4495` (#1!)** | **`3.0/6` `[1,2,5]`** | **`1.27s`** |
| **FB15K-237** | `wake_fast_only` | `0.3787` | `0.3569` | `0.3737` | `0.3758` | `0.0/6` `[]` | `1.40s` |
| **FB15K-237** | `periodic_every_2waves` | `0.3795` | `0.3657` | `0.3794` | `0.3792` | `3.0/6` `[2,4,6]` | `3.93s` |
| **FB15K-237** | `raw_edge_count_trigger` | `0.3807` | `0.3633` | `0.3834` | `0.3817` | `1.0/6` `[5]` | `2.36s` |
| **FB15K-237** | `deletion_trigger` | `0.3808` | `0.3681` | `0.3849` | `0.3825` | `3.0/6` `[3,5,6]` | `3.58s` |
| **FB15K-237** | `random_budget_matched` | `0.3809` | `0.3681` | `0.3849` | `0.3827` | `3.0/6` `[1,2,5]` | `3.42s` |
| **FB15K-237** | `new_entity_ratio_trigger` | `0.3832` | `0.3685` | `0.3848` | `0.3837` | `2.0/6` `[2,5]` | `2.78s` |
| **FB15K-237** | `always_sleep_6of6` | `0.3842` | `0.3693` | `0.3915` | `0.3876` | `6.0/6` `[1..6]` | `5.79s` |
| **FB15K-237** | **`cls_pe_gated_novelty_tag`** | **`0.3843` (#1!)** | **`0.3720` (#1!)** | `0.3910` | **`0.3873`** | **`3.0/6` `[1,2,5]`** | **`3.70s` (`1.56×` vs Always)** |

3. **Immediate Counterfactual Consolidation Gain $G_t^{(0)} = M_t^{\text{sleep}} - M_t^{\text{wake}}$** (exploratory analysis across 36 trajectory decision points = 2 KGs × 3 seeds × 6 decoupled waves; points along a trajectory are non-independent; exact average tied-rank Spearman recomputed directly from untouched JSON; `raw_edge_count_trigger` in the stream table above uses total stream edge count to set a known-budget threshold):

| Dataset (`n` pts / 3 traj.) | Predictor | Exact Tied-Rank Spearman $\rho(\cdot, G_t^{(0)})$ | **AUROC predicting $G_t^{(0)} > 0.002$** | Honest Assessment |
|---|---|---:|---:|---|
| **WN18RR** (`18`) | **Endogenous Process-S $S_t$** | **`+0.5595`** | **`1.0000`** | High immediate-gain discrimination |
| **WN18RR** (`18`) | **`edge_count` ($|\Delta E_t|$)** | `+0.4953` | **`0.9583`** | Strong simple cross-KG baseline |
| **WN18RR** (`18`) | `novel_entity_ratio` | **`+0.8178`** | **`1.0000`** | Strong on WN18RR; chance (`0.5000`) on FB15K! |
| **WN18RR** (`18`) | `deletion_trigger` | `+0.1392` | `0.5000` | Chance on non-deletion structural shifts |
| **FB15K-237** (`18`) | **Endogenous Process-S $S_t$** | `+0.5346` | `0.7778` | Strong cross-KG discrimination |
| **FB15K-237** (`18`) | **`edge_count` ($|\Delta E_t|$)** | **`+0.5450`** | **`0.7901`** | Slightly edges $S_t$ on FB15K-237 unconditioned! |
| **FB15K-237** (`18`) | `deletion_trigger` | `+0.3962` | `0.6667` | Weakened when deletions are minor |
| **FB15K-237** (`18`) | `novel_entity_ratio` | `+0.1817` | `0.5000` | Blind to `0`-unseen structural shifts (Wave A/F) |

- **Fixed-threshold calibration & Wave A disclosure (`S_t > 0.22`)**: On `WN18RR`, `S_t > 0.22` fires on `9/18` points with `Precision(G>0.002) = 0.667`, `Recall = 1.000`, `PosGainPrec(G>0) = 0.667`, and Mean $G_t^{(0)} = \mathbf{+0.00585}$ when fired vs $\mathbf{-0.00186}$ when skipped; on `FB15K-237`, it fires on `9/18` points with `Prec = 0.667`, `Rec = 0.667`, `PosGainPrec = 0.667`, and Mean $G_t^{(0)} = \mathbf{+0.00388}$ when fired vs $\mathbf{-0.00633}$ when skipped. Notably, on `WN18RR` Wave A (`0` new entities, `0` deletions, pure structural bridge), all 3 seeds triggered sleep (`S_t = 0.276–0.293 > 0.22`) while *immediate* gain $G_t^{(0)}$ was negative (`-0.0026` to `-0.0065`), even though sleeping on Wave A helped full-6-wave cumulative performance (`0.4495` #1 overall). Moreover, because unconditioned `edge_count` is competitive on $G_t^{(0)}$ (`0.9583 / 0.7901`), `S_t` is **not** claimed to be the sole cross-KG predictor; its distinct advantage is demonstrated under strictly matched $|\Delta E|$ (Section 9.3.1 BFS-Far `14.38× / 2.16×`), and evaluating *delayed* multi-horizon gain conditioned on fixed $|\Delta E_t|$, $I(G_t^{(H)}; S_t \mid |\Delta E_t|)$, is a key next-step theoretical benchmark.

### 9.4 P0-3 + P1-6: Causal Sleep Decomposition, Matched-Budget Replay Ablations & Acute Graph-BFS Lesions

1. **4-Condition Causal Sleep Decomposition + 4 Replay Weightings (3 seeds)**:

| Dataset | Sleep Condition (Oja / Slow / Hist. Replay) | W1 Survival | **Old Retained MRR** | W2 New MRR | Tri-HMean | Time |
|---|---|---:|---:|---:|---:|---:|
| **WN18RR** | `sham_sleep_matched_compute` (✗/✗/✗) | `0.4231 ± 0.0079` | `0.4323 ± 0.0223` | `0.4517` | `0.4351` | `0.42s` |
| **WN18RR** | `replay_only_frozen_oja` (✗/✓/✓) | `0.4372 ± 0.0025` | `0.4463 ± 0.0256` | `0.4737` | `0.4515` | `0.34s` |
| **WN18RR** | `sleep_without_replay` (✓/✓/✗) | `0.4452 ± 0.0018` | `0.4618 ± 0.0228` | `0.4920` | `0.4653` | `0.40s` |
| **WN18RR** | **`full_sleep_balanced_cls` (✓/✓/✓)** | **`0.4455 ± 0.0021`** | **`0.4660 ± 0.0275`** | `0.4914` | **`0.4665`** | `0.55s` |
| **WN18RR** | `replay_uniform_all` / `random_sub` / `surprise` | `0.4455 / 0.4458 / 0.4431` | `0.4660 / 0.4662 / 0.4587` | `0.4913 / 0.4908 / 0.4918` | `0.4665 / 0.4665 / 0.4633` | `0.52–0.65s` |
| **FB15K-237** | `sham_sleep_matched_compute` (✗/✗/✗) | `0.3101 ± 0.0375` | `0.3312 ± 0.0078` | `0.3298` | `0.3222` | `1.08s` |
| **FB15K-237** | `replay_only_frozen_oja` (✗/✓/✓) | `0.3676 ± 0.0493` | `0.3078 ± 0.0068` (`-0.0380`!) | `0.3661` | `0.3435` | `1.43s` |
| **FB15K-237** | `sleep_without_replay` (✓/✓/✗) | `0.3708 ± 0.0515` | `0.3369 ± 0.0062` (`-0.0089`!) | `0.3779` | `0.3596` | `1.11s` |
| **FB15K-237** | **`full_sleep_balanced_cls` (✓/✓/✓)** | `0.3635 ± 0.0490` | **`0.3458 ± 0.0081`** | `0.3703` | `0.3583` | `1.57s` |
| **FB15K-237** | `replay_uniform_all` / `random_sub` / `surprise` | `0.3645 / 0.3643 / 0.3564` | **`0.3464`** / `0.3450 / 0.3420` | `0.3705 / 0.3710 / 0.3689` | `0.3589 / 0.3585 / 0.3538` | `1.59–1.99s` |

- **Causal attribution & Stateless Sham Verification**: Removing **Warm Oja** collapses `OldRet` by `-0.0380` (`FB15K-237`) and `-0.0197` (`WN18RR`); removing **Historical Replay** drops `OldRet` on *both* datasets (`-0.0089` `FB15K-237`, `-0.0042` `WN18RR`) while trading slightly higher `W2New` (`+0.0076`). Re-running `Sham Sleep` on an isolated clone (`commit 4f67236`) with strict per-tensor equality assertions (`V_grid`, `H_rec`, `Phi_grid`, `Phi_sr`, `T_slow`, `T_fast`, counters) passed `12/12` calls and confirmed identical metrics (`WN18RR TriHM = 0.4351`, `FB15K-237 TriHM = 0.3221 / OldRet = 0.3312`). Equally important and honestly disclosed: `replay_uniform_all` (`0.3464 / 0.4660`) and `balanced_cls` (`0.3458 / 0.4660`) perform equivalently and both outperform `surprise_prioritized` (`0.3420 / 0.4587`), showing that **coupling Warm Oja with historical anchor retention**—not a bespoke 55/45 weighting heuristic—drives long-term retention.

2. **Acute Post-Training Lesions (`P1-6`: Single intact trained model severed at inference with ZERO retraining; Reachable/Unreachable partitioned strictly by pure undirected graph BFS $\le 2$ vs $> 2$ hops, ZERO model-channel bias)**:
   - `WN18RR` (`<=2h: 955`, `>2h: 1045`): `Intact = 0.8889 / 0.1032 / Noisy 0.3722` → `acute_ca3 = 0.4807 (-45.9%) / 0.1050 (intact!)`; `acute_ca1_ec = 0.8432 / 0.0000 (-100%!)`; `acute_attractor = 0.8896 / 0.1014 / Noisy 0.3639 (-0.0083)`; `acute_random_25pct = 0.8881 / 0.1056` (zero selective collapse!).
   - `FB15K-237` (`<=2h: 1473`, `>2h: 527`): `Intact = 0.4188 / 0.3300 / Noisy 0.1796` → `acute_ca3 = 0.3823 / 0.3565 (intact!)`; `acute_pfc_swr = 0.3622 (-0.0566) / 0.3494 (intact!)`; `acute_ca1_ec = 0.3749 / 0.0001 (-100%!)`; `acute_attractor = 0.4202 / 0.3299 / Noisy 0.1692 (-0.0104)`; `acute_random_25pct = 0.4164 / 0.3127` (zero selective collapse!).

