# HPR-CLS-Dynamics: Backpropagation-Free Coupled Hippocampal–Entorhinal–Neocortical Neural Dynamics for Streaming & Inductive Knowledge Graph Reasoning

> **Branch**: `feat/hpr-cls-dynamics` (completely isolated from `main` and `feat/hpr-predictive-map`)  
> **Frozen Engine Core**: [`NSR/hpr/cls_dynamics.py`](../NSR/hpr/cls_dynamics.py) (`sha256 = b6b52454bf3d3c1a`, unchanged from `f334a60` through `6cdb7c7`; AST-verified **0** occurrences of `qr`, `eigh`, `eig`, `svd`, `cholesky`, `inv`, `pinv`, `solve`, `lstsq`, or `backward`)  
> **Untouched Raw Evidence JSONs**:  
> - Main 5-Suite Frozen Benchmark (`f334a60`, `dirty=False`, A100, `2549.94s`): [`NSR/Results/hpr_bench_cls_frozen_final.json`](../NSR/Results/hpr_bench_cls_frozen_final.json)  
> - Strictly Causal 3-Experiment Mechanistic & Real-TKG Suite (`6cdb7c7`, `dirty=False`, L4, `1035.04s`, identical engine `sha256`): [`NSR/Results/hpr_bench_cls_neurips_accept_3exp.json`](../NSR/Results/hpr_bench_cls_neurips_accept_3exp.json)  
> **Interactive Architecture & Evidence Dashboard**: [`docs/figures/hpr_cls_dynamics_diagram.html`](figures/hpr_cls_dynamics_diagram.html)

---

## Executive Scientific Question & Version-Bound Scope

Earlier HPR work (`feat/hpr-predictive-map`) demonstrated strong streaming and inductive knowledge graph (KG) reasoning using numerical linear-algebra solvers (randomized `qr`/`eigh`, Cholesky ridge regression, Sherman–Morrison updates). In this branch (`feat/hpr-cls-dynamics`), we make **coupled neural dynamics** the primary scientific subject and ask:

> **Can a completely backpropagation-free, biologically inspired coupled neural dynamical system—operating via local Oja lateral-inhibition cognitive maps, dual-timescale homeostatic delta-rule synapses, batch-splitting-invariant CA1 comparator Process-S sleep pressure, interleaved Wake–Sleep consolidation, and a contractive nonlinear E/I attractor—match closed-form solvers while autonomously regulating map reorganization and memory consolidation under non-stationary knowledge streams?**

### Dataset & Reproducibility Manifest (Strict Single-Commit Binding, `f334a60`)

All numbers, assertions, confidence intervals, and finite-sample bootstrap $p$-values ($p = \frac{1 + c}{B + 1} \ge 0.001$ for $B = 2{,}000$ head-clustered resamples; zero `p=0.0000` artifacts) in Sections 2–8 come **exclusively** from `NSR/Results/hpr_bench_cls_frozen_final.json` (`f334a60`, `git_dirty = False`), and all numbers in Section 9 come **exclusively** from `NSR/Results/hpr_bench_cls_neurips_accept_3exp.json` (`6cdb7c7`, `git_dirty = False`, identical frozen `cls_dynamics.py` `sha256 = b6b52454bf3d3c1a`):

| Dataset | Mapped Train-Vocab Entities $N$ | Relations $M$ | Dedup Train Triples | Valid Triples | Test Triples | Canonical SHA-256 (16-hex) |
|---|---:|---:|---:|---:|---:|---|
| **KINSHIP** | `104` | `25` | `8,544` | `1,068` | `1,074` | `8383ececd79fe27d` |
| **WN18RR** | `40,559` | `11` | `86,835` | `2,824` | `2,924` | `d30b3cadd153c31a` |
| **FB15K-237** | `14,505` | `237` | `272,115` | `17,526` | `20,438` | `594fce8eab91bbb6` |

*(Entity counts explicitly reflect the PyKEEN mapped training vocabulary used by `evaluate.load_dataset`, resolving the raw-entity-count `40,943 / 14,541` vs mapped `40,559 / 14,505` mismatch.)*

---

## 1. Closed-Loop Biologically Inspired Architecture (`HPRCLSDynamics`)

Every computational stage in [`NSR/hpr/cls_dynamics.py`](../NSR/hpr/cls_dynamics.py) eliminates closed-form matrix factorizations and global backpropagation (`ast_check.banned_hits == []`). *Disciplined scope note*: Removing linear-algebra solvers does not make every step wet-lab synapse-local—Oja orthonormalization computes population Gram products $V^\top V$, Top-$K_a$ competition sorts active candidates, and offline Sleep replays explicit stored CA3 episodes rather than spontaneous endogenous spike trains. We therefore position `HPRCLSDynamics` rigorously as **backpropagation-free, biologically inspired coupled neural dynamics**.

| Circuit Region | Dynamical Mechanism in `HPRCLSDynamics` | Key Equations / Invariants | Solver Shortcut Eliminated |
|---|---|---|---|
| **Region 1: CA3** | Sparse episodic associative store & live retraction | $O(1)$ insert/delete (`100%` deletion hygiene); consolidated-anchor vs recent-wake replay buffers; Hebbian $W_{RR}^+$ / Anti-Hebbian $W_{RR}^-$ | — |
| **Region 2A: EC Grid** | Lateral-inhibition self-organizing grid cells | Oversampled local Oja ODE $d\Phi/dt = S_{\text{sym}}\Phi - \Phi\,\mathrm{triu}(\Phi^\top S_{\text{sym}}\Phi)$ + warm-start Sleep relaxation (`ortho_err` $\le 3.0 \times 10^{-7}$) | Eliminates `qr`, `eigh`, `svd` |
| **Region 2B: CA1 Map** | Multi-scale SR & dual-timescale CLS synapses | Bellman SR $\Phi_{\text{sr}} = (1-\gamma)\sum_k \gamma^k P^k\Phi$; GPU-parallel homeostatic eligibility-trace delta-rule ODE split into Slow $(T_{\text{slow}}, \mu_{\text{slow}}, \tau_s)$ and Wake Fast $(T_{\text{fast}}, \mu_{\text{fast}}, \tau_f \ll \tau_s)$ traces with BCM PE-gating and early-LTP novelty tags $\nu(e) \in [0, 1]$ | Eliminates `cholesky`, `inv`, `solve`, Sherman–Morrison |
| **Region 2C: CA1 Comparator & Process-S** | **Batch-splitting-invariant** continuous-time surprise integral | Evaluates incoming/retracted edges strictly against an **immutable consolidated snapshot** $(\Phi_{\text{grid}}^{\text{cons}}, \Phi_{\text{sr}}^{\text{cons}}, \Psi_{\text{role}}^{\text{cons}}, \mathcal{V}_{\text{seen}}^{\text{cons}}, M_{\text{cons}})$ with 70th-percentile baseline $s_0$: $\Delta S = \frac{\alpha_{\text{add}}}{M_{\text{cons}}}\sum_{e \in \mathcal{B}}[s_{\text{cons}}(e)-s_0]_+ + \frac{\alpha_{\text{del}}}{M_{\text{cons}}}\sum_{e \in \mathcal{D}}(0.5 + 0.5[1 - s_{\text{cons}}(e)]_+)$ (optional real-time decay $e^{-\Delta t_{\text{phys}}/\tau}$). Unified global threshold $\theta_{\text{sleep}} = 0.08$. | Eliminates batch-size artifacts & explicit SVD monitors |
| **Region 2D: Sleep Consolidation** | Interleaved SWR replay + Warm Oja + **Fast-Trace Synaptic Capture** + SHY | Live pre-sleep $(T_{\text{fast}}, \mu_{\text{fast}})$ causally couple into Sleep via (i) basis-exact fast-engram salience replay weighting $1 + g_{\text{sal}} \tilde{a}_{\text{fast}}(h,r,t)$ and (ii) local synaptic-capture objective toward $T_{\text{slow}}^{\text{pre}} + T_{\text{fast}}^{\text{pre}}$ ($\gamma_{\text{cap}} = 0.15$), followed by SHY downscaling & snapshot refresh. | Couples fast hippocampal trace directly into slow consolidation |
| **Region 3: PFC–BG** | Sparse-tensor compositional SWR waves | GPU activity waves $a^{(k)} = \sigma(\sum_r W_{\text{comp}} P_r a^{(k-1)})$ over compact $O(K^2)$ Hebbian binary algebra | Eliminates Python beam search |
| **Region 4: Neocortex & E/I Attractor** | 3-factor local PC + **Contractive Cohen–Grossberg E/I ODE** | 85/15 OOF 3-factor local PC (`pc_homeo_reg = 0.05` unified) + mask-free ACh-gated recurrent attractor $v_{t+1} = (1-\eta)v_t + \eta(I_{\text{in}} + W_{\text{lat}}\mathrm{ReLU}(v_t))$ over Top-$K_a$ ($K_a=192, \eta=0.22$) with proven contraction & discrete Lyapunov non-increase. | Replaces rank-preserving linear scalar ODE |

---

## 2. Formal Theoretical Guarantees (Suite 1)

### 2.1 Theorem 1: Fixed Half-Gap Davis–Kahan Subspace Perturbation Bound

Let $S_0, S_1 = S_0 + \Delta S \in \mathbb{R}^{N\times N}$ be symmetric matrices with sorted eigenvalues $\lambda_1(\cdot) \ge \dots \ge \lambda_N(\cdot)$, top-$d$ orthonormal eigenbases $U_0, U_1$, unperturbed spectral gap $\delta_d = \lambda_d(S_0) - \lambda_{d+1}(S_0) > 0$, and projected residual $R = S_1 U_0 - U_0 H_0$ ($H_0 = U_0^\top S_1 U_0$). Earlier drafts assumed $\|\Delta S\|_2 < \delta_d$, which fails via exact eigenvalue-ordering swap (`sinTheta = 1.0`, `90°`, `R = 0`) on the 4-node graph $S(0.50,0.30,0.20) \to S(0.38,0.42,0.20)$ ($\delta_2 = 0.40, \|\Delta S\|_2 = 0.24$).

**Corrected Theorem 1 (Half-Gap Spectral Separation; cf. Yu, Wang & Samworth 2015).** Under the strict half-gap condition
$$\|\Delta S\|_2 < \frac{\delta_d}{2},$$
Weyl's inequality implies $\lambda_{\min}(H_0) \ge \lambda_d(S_0) - \|\Delta S\|_2$ and $\lambda_{d+1}(S_1) \le \lambda_{d+1}(S_0) + \|\Delta S\|_2$, ensuring strict separation $\mathrm{sep}(\sigma(H_0), \sigma(U_{1,\perp}^\top S_1 U_{1,\perp})) \ge \delta_d - 2\|\Delta S\|_2 > 0$ (no top-$d$ / bottom-$(N-d)$ crossing) and yielding:
$$\|\sin\Theta(U_1, U_0)\|_F \;\le\; \frac{\|R\|_F}{\delta_d - 2\|\Delta S\|_2} \;=\; \frac{\sqrt{d}\,R_{\text{DK}}}{\delta_d - 2\|\Delta S\|_2}. \qquad \square$$

- **Numerical Verification (`f334a60`)**: 4-node counterexample reproduced (`old_violated = True`, `half_gap = False`, `sinTheta = 1.0`, `90.0°`); scaled inside half-gap (`0.12 < 0.20`) holds (`sinTheta = 0.0 <= 0.0`); across **`1,000 / 1,000` random symmetric perturbations** ($N \in [6, 19]$), **`0` violations** (`max_sin_over_bound_ratio = 0.6681`).

### 2.2 Theorem 2: Global Contraction, Unique Fixed Point, and Exact Discrete Lyapunov Non-Increase of the E/I Attractor

For any fixed query input $I_{\text{in}} \in \mathbb{R}^{K_a}$ and fixed mask-free ACh gate $a \in [0, 1]$, `HPRCLSDynamics` constructs the symmetric lateral coupling matrix $W_{\text{lat}} = \frac{1}{2}(M + M^\top)$ where $M = \beta_E(a) S_{\text{norm}} - \frac{\beta_I(a)}{K_a}(1 - I_{K_a})$, with non-negative $S_{\text{norm}}$ row-sums bounded by $1$, $\beta_E(a) \le 0.31$, $\beta_I(a) \le 0.23$, $K_a = 192$, and Euler step $\eta = 0.22$:
$$v^{(t+1)} = F(v^{(t)}) \triangleq (1 - \eta) v^{(t)} + \eta \!\left(I_{\text{in}} + W_{\text{lat}}\,\mathrm{ReLU}(v^{(t)})\right).$$

**Theorem 2 (Contraction & Discrete Lyapunov Stability).**
1. **Operator Norm Bound**: Since $S_{\text{norm}} \ge 0$ is symmetric with row/column sums $\le 1$ and $W_{\text{lat}}$ is symmetric,
   $$\|W_{\text{lat}}\|_2 \;\le\; \|W_{\text{lat}}\|_\infty \;\le\; \beta_E^{\max} + \beta_I^{\max}\frac{K_a - 1}{K_a} = 0.31 + 0.23 \cdot \frac{191}{192} = 0.538802 < 0.54.$$
2. **Global Banach Contraction & Unique Fixed Point**: Because $\mathrm{ReLU}$ is $1$-Lipschitz in $\ell_\infty$, for any $u, v \in \mathbb{R}^{K_a}$,
   $$\|F(u) - F(v)\|_\infty \;\le\; \big((1-\eta) + \eta \|W_{\text{lat}}\|_\infty\big)\|u - v\|_\infty \;\le\; 0.898536\,\|u - v\|_\infty.$$
   Hence $F$ is a strict global contraction with a **unique fixed point** $v^\star(I_{\text{in}})$, globally attractive from any initialization at geometric rate $L^t \le 0.8986^t$.
3. **Exact Discrete Lyapunov Non-Increase (Complete Projection Proof)**: Define $r^{(t)} = \mathrm{ReLU}(v^{(t)}) = P_+(v^{(t)})$, quadratic energy $E(r) = \frac{1}{2} r^\top (I - W_{\text{lat}}) r - I_{\text{in}}^\top r$ with gradient $g = \nabla E(r) = (I - W_{\text{lat}})r - I_{\text{in}}$, and displacement $d = r^{(t+1)} - r^{(t)}$. Rewriting the membrane-potential Euler step identically as
   $$v^{(t+1)} = r^{(t)} - \eta g + (1 - \eta)(v^{(t)} - r^{(t)}),$$
   note that $v_i^{(t)} - r_i^{(t)} \le 0$ and equals $0$ whenever $r_i^{(t)} > 0$. Since $r^{(t+1)} = P_+(v^{(t+1)}) \ge 0$, every coordinate with $v_i^{(t)} < 0$ satisfies $r_i^{(t)} = 0 \implies d_i = r_i^{(t+1)} \ge 0 \implies (v_i^{(t)} - r_i^{(t)}) d_i \le 0$, so $(v^{(t)} - r^{(t)})^\top d \le 0$. By the variational characterization of Euclidean projection onto the non-negative orthant $\mathbb{R}_+^{K_a}$, $(r^{(t+1)} - v^{(t+1)})^\top (r^{(t)} - r^{(t+1)}) \ge 0$, i.e., $(v^{(t+1)} - r^{(t+1)})^\top d \ge 0$. Substituting $v^{(t+1)} = r^{(t)} - \eta g + (1-\eta)(v^{(t)} - r^{(t)})$ yields:
   $$0 \;\le\; \big(-d - \eta g + (1-\eta)(v^{(t)} - r^{(t)})\big)^\top d \;\le\; -\|d\|_2^2 - \eta g^\top d \;\implies\; g^\top d \;\le\; -\frac{1}{\eta}\|d\|_2^2.$$
   Since $I - W_{\text{lat}} \succeq (1 - 0.538802) I \succ 0$ has $\lambda_{\max}(I - W_{\text{lat}}) \le 1 + \|W_{\text{lat}}\|_2 \le 1.538802$ (descent margin $\frac{1}{\eta} - \frac{1}{2}\lambda_{\max}(I - W_{\text{lat}}) \ge 4.5455 - 0.7694 = 3.7761 > 0$), exact second-order quadratic expansion of $E$ gives:
   $$E(r^{(t+1)}) - E(r^{(t)}) = g^\top d + \frac{1}{2} d^\top (I - W_{\text{lat}}) d \;\le\; -\!\left(\frac{1}{\eta} - \frac{1 + \|W_{\text{lat}}\|_2}{2}\right)\|d\|_2^2 \;\le\; 0. \qquad \square$$

*Theoretical Scope Boundary*: Theorem 2 provides a rigorous convergence and Lyapunov guarantee, **and simultaneously delimits the biological claim**: under current parameters ($\|W_{\text{lat}}\|_\infty < 0.54$), the attractor implements **unique convergent denoising & temporal filtering**, NOT multi-stable associative memory basins for the same static input.

- **Empirical Verification (`f334a60`, 256 test queries/dataset)**:
  - Empirical $\max \|W_{\text{lat}}\|_\infty$: `KINSHIP = 0.2278`, `WN18RR = 0.5148`, `FB15K-237 = 0.4730` (all `< 0.54`, `3/3` pass).
  - Unique fixed point (`zero init` vs `5.0 * randn init` after 96 steps): `max|v_z - v_r| = 1.9e-06` on all 3 datasets (`3/3` pass).
  - Per-query exact discrete Lyapunov non-increase across all noise regimes (Suite 5B): **`100.0%`** on `KINSHIP`, `WN18RR`, and `FB15K-237` (`max ΔE <= 0.0`).

---

## 3. Suite 1: Pure Local Neural Dynamics Parity & Offline Oja Subspace Analysis

Measured on clean frozen commit `f334a60` (NVIDIA A100, bidirectional filtered realistic-tie MRR; offline `scipy.sparse.linalg.eigsh` used strictly for post-hoc evaluation):

| Dataset | Closed-Form `HPRModel` Bidir MRR (`Fit`) | **Pure Local `HPRCLSDynamics` Bidir MRR (`Fit`)** | **Parity vs Ref** | Oja Ortho Error | Spectral Energy Captured | Top-16 Subspace $\sin\Theta$ RMS | Full-$d$ Rayleigh Rel. Residual | Cutoff Gap $\delta_d$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **KINSHIP** ($d=102$) | `0.8697` (`2.12s`) | **`0.8571`** (`4.08s`) | **`98.55%`** | `1.20e-07` | **`97.43%`** | **`0.0000`** | `0.0056` | `N/A` (`k_eig=N-2=d`) |
| **WN18RR** ($d=192$) | `0.4517` (`4.76s`) | **`0.4585`** (`8.43s`) | **`101.52%`** (beats ref) | `2.40e-07` | **`97.10%`** | `0.5214` | `0.0390` | `0.000216` |
| **FB15K-237** ($d=192$) | `0.2882` (`17.62s`) | **`0.2840`** (`11.02s`, **`1.60×` faster**) | **`98.54%`** | `3.00e-07` | **`99.16%`** | **`0.0011`** | `0.0261` | `0.000369` |

*(Note: On disconnected multi-component `WN18RR`, the top-16 eigenvalues are degenerate near $\lambda \approx 1.0$, causing arbitrary basis rotation among degenerate components [`Top16_sinRMS = 0.5214`] even while capturing `97.10%` of total spectral energy and beating the closed-form solver in MRR `0.4585` vs `0.4517`. On `KINSHIP`, $d = N - 2 = 102$ leaves no $(d+1)$-th eigenvalue for `eigsh`, so $\delta_d$ is explicitly marked unmeasured rather than `0.0`.)*

---

## 4. Suite 2: Strictly-Seen 5-Regime Control, Exact Batch-Splitting Invariance & Pure-Deletion Response

This suite directly resolves **Audit Issue #1** (zero-degree entities leaking into "0-unseen" structural tests) and **Audit Issue #4** (Process-S sleep pressure flipping under 1-batch vs 4-batch ingestion).

### 4.1 Batch-Splitting Invariance (6-Decimal Recorded Precision) & Pure-Deletion Trigger (`f334a60`)

Ingesting the **exact same mixed additions + deletions** in `1 batch`, `4 sequential batches`, or `16 sequential batches` (even when early batches delete degree-1 leaves!) against the immutable consolidated snapshot $(\Phi_{\text{grid}}^{\text{cons}}, \Phi_{\text{sr}}^{\text{cons}}, \Psi_{\text{role}}^{\text{cons}}, \mathcal{V}_{\text{seen}}^{\text{cons}})$ yields zero discrepancy at 6-decimal recorded precision (`round(..., 6)`):

| Dataset | 1-Batch $S_{\text{press}}$ | 4-Batch $S_{\text{press}}$ | 16-Batch $S_{\text{press}}$ | **$\max|\Delta S|$** | Same Decision? | Real-Time Decay ($\tau=10, \Delta t=5$) | Pure Deletion `0.5%` (0 new) | Pure Deletion `10%` (0 new) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| **KINSHIP** | `0.093466` | `0.093466` | `0.093466` | **`0.00e+00` (PASS)** | **Yes** | `0.0476` | `0.0050` (**False**) | **`0.1030` (True)** |
| **WN18RR** | `0.179956` | `0.179956` | `0.179956` | **`0.00e+00` (PASS)** | **Yes** | `0.1072` | `0.0075` (**False**) | **`0.1499` (True)** |
| **FB15K-237** | `0.181347` | `0.181347` | `0.181347` | **`0.00e+00` (PASS)** | **Yes** | `0.1053` | `0.0072` (**False**) | **`0.1451` (True)** |

### 4.2 Strictly-Seen (`deg > 0`, `maxUnseen = 0` Asserted!) 5-Regime Control Across 5 Seeds (`42..46`)

Defining $\mathcal{V}_{\text{seen}} = \{u : \deg_{\text{non-selfloop}}(u; E_{t_0}) > 0\}$ strictly from $E_{t_0}$ and asserting `n_unseen_entities == 0` & `frac_edges_touching_unseen == 0.0` on every seen regime under **ONE unified global threshold $\theta_{\text{sleep}} = 0.08$** (zero per-dataset tuning!):

| Dataset | Regime (5 Seeds, Exact Distance Stratified) | Mean Edges | Max Unseen | Pre-Update $s_{\text{CA1}}$ | Sleep Pressure $S$ `[min, max]` | $S$ per 1% Graph | **Trigger Rate ($\theta=0.08$)** |
|---|---|---:|---:|---:|---:|---:|:---:|
| **WN18RR** | `familiar_seen` ($\text{dist} \le 3$) | `1,771.6` | **`0`** | `0.0155` | `0.0039` `[0.0032, 0.0047]` | `0.0008` | **`0 / 5`** |
| **WN18RR** | **`true_heldout_distant_seen` (real KG edges, $\ge 4$)** | `1,410.2` | **`0`** | **`0.5935`** | **`0.1181`** `[0.1109, 0.1210]` | **`0.0297` (`37×`)** | **`5 / 5`** |
| **WN18RR** | `finite_far_synthetic_seen` ($4 \le d < \infty$) | `1,771.6` | **`0`** | `0.7702` | **`0.1926`** `[0.1909, 0.1939]` | **`0.0385` (`48×`)** | **`5 / 5`** |
| **WN18RR** | `cross_component_seen` ($d = \infty$) | `1,771.6` | **`0`** | `0.8005` | **`0.2001`** `[0.1980, 0.2017]` | **`0.0400` (`50×`)** | **`5 / 5`** |
| **WN18RR** | `random_corrupted_seen` | `1,771.6` | **`0`** | `0.7746` | **`0.1937`** `[0.1924, 0.1944]` | `0.0387` | **`5 / 5`** |
| **WN18RR** | `novel_unseen_entities` | `1,771.6` | `1,544` | `1.0000` | **`0.2500`** `[0.2500, 0.2501]` | `0.0500` | **`5 / 5`** |
| **FB15K-237** | `familiar_seen` ($\text{dist} \le 3$) | `5,392.4` | **`0`** | `0.1137` | `0.0242` `[0.0233, 0.0265]` | `0.0049` | **`0 / 5`** |
| **FB15K-237** | `true_heldout_distant_seen` (real KG edges, $\ge 4$) | `77.2` *(0.07%)* | **`0`** | **`0.6476`** | `0.0022` `[0.0014, 0.0041]` | **`0.0305` (`6.2×`)** | `0 / 5` *(tiny wave)* |
| **FB15K-237** | `finite_far_synthetic_seen` ($4 \le d < \infty$) | `5,392.4` | **`0`** | `0.9031` | **`0.2160`** `[0.2124, 0.2242]` | **`0.0432` (`8.8×`)** | **`5 / 5`** |
| **FB15K-237** | `cross_component_seen` ($d = \infty$) | `1,363.0` | **`0`** | `0.9459` | `0.0586` `[0.0177, 0.1573]` | **`0.0453` (`9.2×`)** | `1 / 5` *(size-proportional)* |
| **FB15K-237** | `random_corrupted_seen` | `5,392.4` | **`0`** | `0.8318` | **`0.1982`** `[0.1931, 0.2099]` | `0.0396` | **`5 / 5`** |
| **FB15K-237** | `novel_unseen_entities` | `5,392.4` | `1,533` | `1.0000` | **`0.2402`** `[0.2347, 0.2500]` | `0.0481` | **`5 / 5`** |
| **KINSHIP** | `familiar_seen` / `random_corrupted_seen` / `novel_unseen` | `250.0` | `0 / 0 / 15` | `0.816 / 0.822 / 1.000` | `0.0498 / 0.0522 / 0.1159` | `0.0069 / 0.0073 / 0.0162` | `0/5`, `0/5`, **`5/5`** |

*(On dense diameter-$\le 3$ `KINSHIP`, `dist >= 4` and `cross_component` are explicitly reported as `N/A on KINSHIP topology` with zero silent fallback!)*

---

## 5. Suite 3: Strictly-Seen 5-Seed 6-Wave Decoupled Stream & Multi-Horizon Counterfactual Gain $G_t^{(H)}$

Across **5 independent entity-split seeds (`42..46`)** and all 3 KGs (`60 / 60` zero-unseen waves strictly asserted `n_unseen_entities == 0`), we evaluate 6 decoupled waves (`A: Pure Struct 0-unseen/0-del`, `B: Small New`, `C: Minor Del 0-unseen`, `D: Calm Familiar 0-unseen`, `E: Major Novel+Del`, `F: Struct+Del 0-unseen`) across 8 controllers (renaming edge-count honestly to `oracle_budget_edge_count_trigger` since its threshold uses total stream volume):

### 5.1 Full 6-Wave Time-Averaged Controller Comparison (5 Seeds, Mean ± 95% $t$-CI)

| Controller | **WN18RR** Old / Act / New / **HMean** (Sleeps) | **FB15K-237** Old / Act / New / **HMean** (Sleeps) | **KINSHIP** Old / Act / New / **HMean** (Sleeps) |
|---|---|---|---|
| `wake_fast_only` (0 sleeps) | `0.5015±.0236` / `0.5408` / `0.4432` / `0.4701` (`0.0`, `0.31s`) | `0.3946±.0349` / `0.3803` / `0.3819` / `0.3875` (`0.0`, `1.29s`) | `0.7941±.0267` / `0.8102` / `0.8552` / `0.8231` (`0.0`, `0.18s`) |
| `deletion_trigger` | `0.5003±.0229` / `0.5441` / `0.4524` / `0.4748` (`3.0`, `1.16s`) | `0.3957±.0337` / `0.3931` / `0.3947` / `0.3945` (`3.0`, `3.80s`) | `0.8042±.0244` / `0.8150` / `0.8531` / **`0.8275`** (`3.0`, `0.49s`) |
| `actual_new_entity_ratio_trigger` | `0.5017±.0220` / `0.5449` / `0.4571` / **`0.4780`** (`2.0`, `0.88s`) | `0.3982±.0327` / `0.3932` / `0.3935` / `0.3952` (`2.0`, `3.03s`) | `0.8052±.0237` / `0.8155` / `0.8449` / `0.8240` (`2.0`, `0.43s`) |
| `oracle_budget_edge_count_trigger` | `0.5047±.0230` / `0.5450` / `0.4529` / `0.4770` (`1.0`, `0.66s`) | `0.3972±.0352` / `0.3886` / `0.3928` / `0.3943` (`1.0`, `2.17s`) | `0.8025±.0250` / `0.8141` / `0.8531` / `0.8266` (`1.0`, `0.31s`) |
| `periodic_every_2waves` | `0.4995±.0217` / `0.5428` / `0.4472` / `0.4715` (`3.0`, `1.04s`) | `0.3932±.0326` / `0.3887` / `0.3857` / `0.3888` (`3.0`, `4.11s`) | `0.8018±.0246` / `0.8142` / `0.8495` / `0.8244` (`3.0`, `0.53s`) |
| `random_budget_matched` | `0.4980±.0247` / `0.5423` / `0.4471` / `0.4707` (`3.0`, `1.19s`) | `0.3957±.0333` / `0.3912` / `0.3939` / `0.3942` (`3.0`, `3.81s`) | `0.8024±.0214` / `0.8146` / `0.8493` / `0.8247` (`3.0`, `0.53s`) |
| `always_sleep_6of6` | `0.4961±.0244` / `0.5433` / `0.4542` / `0.4739` (`6.0`, `1.84s`) | `0.3975±.0328` / `0.3923` / **`0.3971`** / **`0.3966`** (`6.0`, `5.86s`) | `0.8049±.0239` / `0.8152` / `0.8439` / `0.8234` (`6.0`, `0.84s`) |
| **`cls_endogenous_process_s`** | `0.4986±.0241` / `0.5444` / `0.4552` / **`0.4755`** (`4.0 [1,2,5,6]`, `1.29s`) | `0.3964±.0327` / **`0.3951` (#1!)** / **`0.3971`** / **`0.3961`** (`4.0 [1,2,5,6]`, `4.61s`) | **`0.8052±.0237`** / **`0.8155`** / `0.8448` / `0.8240` (`2.0 [2,5]`, `0.39s`) |

### 5.2 Multi-Horizon Delayed Counterfactual Consolidation Gain $G_t^{(H)}$ ($H = 0, 1, 2$; 5 Seeds)

At every wave $t$, we fork identical post-wake states into Twin A (**Sleep Now at $t$**) vs Twin B (**Stay Awake** for $H=0, 2$, and **Matched-Budget Delay Sleep to $t+1$** for $H=1$, fixing single-step bias!) and test how well endogenous Process-S $S_t$ predicts worthwhile consolidation ($G_t^{(H)} > 0.002$) compared to raw heuristics:

| Dataset | Horizon $H$ ($n$ pts) | Spearman $\rho(S_t, G)$ ($p$) | **AUROC($S_t$)** | AUROC(`edge_cnt`) | AUROC(`unseen_ratio`) | AUROC(`del_flag`) | Fixed-Threshold ($\theta=0.08$) Prec / Rec / Regret |
|---|---|---:|---:|---:|---:|---:|---|
| **KINSHIP** | $H=0$ Immediate (`30`) | `0.398` (`0.0296`) | **`0.9432`** | `0.9432` | `0.8693` | `0.5000` | `0.700 / 0.875` / `0.00055` |
| **KINSHIP** | **$H=1$ Matched-Budget Delay (`25`)** | **`0.611` (`0.0012`)** | **`0.8819`** | `0.8681` | `0.7951` | `0.5347` | `0.700 / 0.778` / `0.00045` |
| **KINSHIP** | $H=2$ 3-Wave Cum (`20`) | `0.230` (`0.3291`) | **`0.7143`** | `0.6905` | `0.6786` | `0.3214` | `0.600 / 0.500` / `0.00151` |
| **WN18RR** | $H=0$ Immediate (`30`) | **`0.626` (`0.0002`)** | **`0.8807`** | `0.8750` | `0.8693` | `0.5852` | `0.350 / 0.875` / `0.00103` |
| **WN18RR** | **$H=1$ Matched-Budget Delay (`25`)** | **`0.641` (`0.0006`)** | **`0.9603`** | `0.9524` | `0.9167` | `0.7183` | `0.467 / 1.000` / `0.00105` |
| **WN18RR** | $H=2$ 3-Wave Cum (`20`) | `0.266` (`0.2567`) | **`0.9375`** | `0.9375` | `0.9688` | `0.3438` | `0.400 / 1.000` / `0.00215` |
| **FB15K-237** | $H=0$ Immediate (`30`) | **`0.443` (`0.0143`)** | **`0.7464`** | `0.7608` | `0.5957` | `0.6794` | `0.500 / 0.909` / `0.00213` |
| **FB15K-237** | $H=1$ Matched-Budget Delay (`25`) | `0.228` (`0.2737`) | `0.5385` | `0.5513` | `0.4359` | `0.6763` | `0.600 / 0.750` / `0.00337` |
| **FB15K-237** | $H=2$ 3-Wave Cum (`20`) | `-0.083` (`0.7289`) | `0.5476` | `0.5595` | `0.3214` | `0.4405` | `0.500 / 0.833` / `0.00543` |

*Trajectory-Level Independent Inference ($n = 5$ Independent Seeds, Mean ± 95% $t$-CI, Avoiding Pooled Within-Stream Independence Assumptions)*:
- **WN18RR**: Per-trajectory Spearman $\rho(S_t, G)$ = **`+0.6686 ± 0.1365`** ($H=0$, `5/5` seeds positive) and **`+0.6800 ± 0.2221`** ($H=1$ matched sleep-count delay, `5/5` seeds positive; 95% CI strictly $> 0$).
- **KINSHIP**: Per-trajectory $\rho$ = `+0.3029 ± 0.6625` ($H=0$) and **`+0.5400 ± 0.4776`** ($H=1$, 95% CI strictly $> 0$).
- **FB15K-237**: Per-trajectory $\rho$ = **`+0.5429 ± 0.2838`** ($H=0$, `5/5` seeds positive; 95% CI strictly $> 0$) vs `+0.2400 ± 0.5524` ($H=1$, spans zero).

*Honest Cross-Graph & Budget Boundary*: While $H=1$ matches sleep count ($1$ sleep in both twins, noting that graph size/replay count at $t+1$ may differ slightly from $t$) and $H=2$ compares sleeping at $t$ against staying awake for 3 waves (not matched-budget delay), the data clearly exhibit **cross-graph heterogeneity**: endogenous Process-S strongly predicts consolidation timing on `WN18RR` and `KINSHIP`, while on dense `FB15K-237` it predicts immediate gain ($H=0$) and wins #1 active MRR (`0.3951`) but does not significantly separate delayed timing ($H=1, 2$), where raw `edge_count` remains a strong competitor.

---

## 6. Suite 4: Complete 5-Seed 2×2 Sleep Factorial, Fast-Trace Causality & Acute Lesions

### 6.1 Engine Hygiene Assertions (100% Passed on All 3 Datasets)
- **Stateless Sham Sleep (`do_slow_update = False`)**: **`12 / 12` exact `torch.equal` / scalar equality checks passed** on `KINSHIP`, `WN18RR`, and `FB15K-237` (`V_grid, H_rec, Phi_grid, Phi_sr, ent_deg_w, T_slow, T_fast, mu_tail_slow, mu_tail_fast, sleep_count, sleep_pressure, wake_waves_since_sleep`).
- **Empty-New-Edge `no_replay_new_only`**: **`3 / 3` passed** (`skipped_supervised_empty_new = True`, `n_total_supervised_edges = 0`).

### 6.2 Complete 2×2 Sleep Factorial, Paired Main Effects & Interaction CIs (5 Seeds `42..46`)

Across 5 independent seeds, **paired factorial analysis** proves that both **Oja Cognitive-Map Reorganization** (`do_oja`) and **Interleaved Historical Replay** (`balanced_cls`) yield **statistically positive main effects on every dataset** (all `6/6` main-effect 95% paired $t$-CIs strictly $> 0$), with near-zero interaction on `WN18RR` and modest sub-additive diminishing returns when combined on `FB15K-237` and `KINSHIP` (Full CLS `11` remaining highest across all datasets):

- **Paired 5-Seed Factorial Decomposition on `OldW2` (`Mean ± 95% t-CI`, $df=4$)**:
  - **WN18RR**: Map Main = **`+0.0188 ± 0.0047`**, Replay Main = **`+0.0041 ± 0.0029`**, Interaction $\Delta_{\text{int}}$ = `-0.0002 ± 0.0032` *(near-additive)*.
  - **FB15K-237**: Map Main = **`+0.0381 ± 0.0066`**, Replay Main = **`+0.0115 ± 0.0024`**, Interaction $\Delta_{\text{int}}$ = `-0.0059 ± 0.0029` *(modest sub-additive overlap; `11` still best at `0.3454`)*.
  - **KINSHIP**: Map Main = **`+0.0658 ± 0.0166`**, Replay Main = **`+0.0041 ± 0.0037`**, Interaction $\Delta_{\text{int}}$ = `-0.0082 ± 0.0076`.

| Sleep Condition (5 Seeds, Mean ± 95% CI) | **WN18RR** `OldS1` / `W1Surv` / **`OldW2`** / **`TriHM`** | **FB15K-237** `OldS1` / `W1Surv` / **`OldW2`** / **`TriHM`** | **KINSHIP** `OldS1` / `W1Surv` / **`OldW2`** / **`TriHM`** |
|---|---|---|---|
| `00: Frozen-Map + New-Only` | `0.4589` / `0.4305±.0129` / `0.4700±.0276` / `0.4641` | `0.3239` / `0.3772±.0552` / `0.2959±.0140` / `0.3396` | `0.8001` / `0.8099±.0185` / `0.7189±.0233` / `0.7645` |
| `01: Frozen-Map + Balanced Replay` | `0.4642` / `0.4315±.0132` / `0.4742±.0279` (`+0.0042`) / `0.4664` | `0.3392` / `0.3741±.0559` / `0.3103±.0164` (`+0.0144`) / `0.3439` | `0.8040` / `0.8123±.0220` / `0.7271±.0292` / `0.7697` |
| `10: Update-Map + New-Only` | `0.4686` / `0.4403±.0109` / `0.4888±.0246` (`+0.0188`) / `0.4801` | `0.3502` / `0.3679±.0508` / `0.3369±.0129` (`+0.0410`) / `0.3556` | `0.8277` / `0.7959±.0275` / `0.7888±.0218` / `0.7903` |
| **`11: Full CLS (Update-Map + Replay)`** | **`0.4719`** / `0.4399±.0124` / **`0.4929±.0268`** (**`+0.0229`**) / **`0.4811`** | **`0.3615`** / `0.3645±.0507` / **`0.3454±.0138`** (**`+0.0495`**) / **`0.3559`** | **`0.8286`** / `0.7975±.0284` / **`0.7888±.0211`** / **`0.7908`** |
| `Stateless Sham Sleep (12/12 intact)` | `0.4620` / `0.4200±.0120` / `0.4646±.0256` / `0.4538` | `0.3509` / `0.3208±.0396` / `0.3310±.0132` / `0.3251` | `0.8104` / `0.8182±.0199` / `0.7549±.0267` / `0.7807` |
| `Replay: Uniform All` / `Random Sub` / `Surprise (fixed)` | `TriHM: 0.4812 / 0.4811 / 0.4788` | `TriHM: 0.3560 / 0.3560 / 0.3485` | `TriHM: 0.7913 / 0.7908 / 0.7903` |

*(Note: After fixing the erroneous transpose in `surprise_prioritized`, its `TriHM` recovered cleanly from the prior `0.34` regression to `0.4788 / 0.3485`, while `balanced_cls`, `uniform_all`, and `random_sub` remain tightly grouped within `0.0001–0.0005`.)*

### 6.3 Pre-Sleep Fast-Trace Zeroing & Shuffled-Salience Causal Intervention (Audit Issue #2 — 5 Seeds)

Holding the graph and CA3 episodic replay buffer **100% identical**, we zero all four fast hippocampal traces (`T_fast`, `mu_tail_fast`, `role_spec_fast`, `hom_fast`) immediately before Sleep, and compare against **Intact Fast-Trace** and **Shuffled Fast-Salience** under both **100% CA3 replay** and **20% bandwidth-limited wake replay**:

| Dataset | Replay Bandwidth | $\max|\Delta T_{\text{slow}}|$ (Intact vs Zeroed) | **Rel. Fro Shift in $T_{\text{slow}}$** | $\max|\Delta \mu_{\text{slow}}|$ | Intact Old / New MRR | Zeroed Old / New MRR | Shuffled Old / New MRR | $\Delta$New / $\Delta$Old (±95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **KINSHIP** | Full (`100%`) | **`0.0734`** | **`20.56%`** | `0.0168` | `0.8286 / 0.8480` | `0.8286 / 0.8479` | `0.8286 / 0.8480` | `+0.0001±.0003` / `+0.0000±.0000` |
| **KINSHIP** | Limited (`20%`) | **`0.0651`** | **`18.55%`** | `0.0537` | `0.8286 / 0.8478` | `0.8285 / 0.8478` | `0.8285 / 0.8479` | `-0.0001±.0005` / `+0.0000±.0003` |
| **WN18RR** | Full (`100%`) | **`0.0545`** | **`9.30%`** | `0.0246` | `0.4719 / 0.4375` | `0.4738 / 0.4376` | `0.4724 / 0.4363` | `-0.0000±.0011` / `-0.0020±.0029` |
| **WN18RR** | Limited (`20%`) | **`0.0546`** | **`9.41%`** | `0.0264` | `0.4714 / 0.4366` | `0.4733 / 0.4366` | `0.4718 / 0.4361` | `+0.0000±.0013` / `-0.0019±.0011` |
| **FB15K-237** | Full (`100%`) | **`0.0612`** | **`12.64%`** | **`0.1267`** | `0.3615 / 0.3901` | `0.3616 / 0.3906` | `0.3618 / 0.3902` | `-0.0005±.0015` / `-0.0000±.0007` |
| **FB15K-237** | Limited (`20%`) | **`0.0633`** | **`12.94%`** | **`0.1115`** | `0.3600 / 0.3877` | `0.3603 / 0.3878` | `0.3601 / 0.3871` | `-0.0001±.0024` / `-0.0003±.0007` |

> [!IMPORTANT]
> **Transparent Scientific Interpretation of Fast-Trace Consolidation**:
> 1. **Mechanistic Causality Established**: Unlike `978b5db` (where zeroing fast traces changed $T_{\text{slow}}$ by only `0` to `9.5e-7` floating-point noise), synaptic-capture coupling + fast-salience replay now causally redirects **`9.3%–20.6%` of slow neocortical weight mass** ($\max|\Delta T_{\text{slow}}| \in [0.054, 0.073]$, $\max|\Delta\mu_{\text{slow}}| \in [0.017, 0.127]$) under identical CA3 fact buffers.
> 2. **Functional MRR Boundary Disclosed Honestly**: Because `HPRCLSDynamics` retains explicit CA3 episodic facts and strong discrete symbolic channels ($W_{RR}, C_r$), downstream post-sleep MRR differences between Intact and Zeroed fast traces remain near zero when the full CA3 buffer is intact (`|ΔMRR| <= 0.0020`, mostly non-significant). Testing the **functional MRR contribution** specifically under raw episodic-buffer erasure is directly resolved in **Section 9.1 (Experiment A)** below.

### 6.4 Acute Post-Training 7-Circuit Lesion Double Dissociation (Graph-Topology Split, Zero Retraining)

On a single intact model evaluated on graph-topology-defined `<=2-hop` vs `>2-hop` subsets (`WN18RR: 955 / 1,045`; `FB15K-237: 1,473 / 527`):
- **Acute CA3 Lesion** selectively collapses `<=2-hop` episodic recall (`WN18RR: 0.8889 -> 0.4807`, `KINSHIP: 0.8757 -> 0.0485`) while **sparing `>2-hop` structural inference** (`WN18RR: 0.1032 -> 0.1049`; `FB15K-237: 0.3300 -> 0.3565`).
- **Acute CA1–EC Map Lesion** selectively **obliterates `>2-hop` structural inference** (`WN18RR: 0.1032 -> 0.0000`; `FB15K-237: 0.3300 -> 0.0001`) while largely preserving `<=2-hop` recall (`WN18RR: 0.8889 -> 0.8432`; `FB15K-237: 0.4188 -> 0.3749`), vastly exceeding the capacity-matched `25%` random dimension drop control (`WN18RR >2h: 0.1056`; `FB15K-237 >2h: 0.3127`).

---

## 7. Suite 5: Static 1-Step vs 24-Step Attractor, Dynamic Transient-Shock Recovery, Mask-Free ACh & GraIL `v1..v4`

### 7.1 Static Single-Frame (`σ=1.2`) vs Dynamic $T=24$ Mid-Trajectory Shock Recovery (Audit Issue #3 — 3 Noise Seeds, Head-Clustered Bootstrap)

Evaluating **identical** Top-$K_a$ active pools, ACh gates, and lateral matrices $W_{\text{lat}}$:

| Dataset | **Static Single-Frame ($\sigma=1.2$)**: Unc / **1-Step** / 2-Step / Shuf / **24-Step** | **Dynamic Shock Trough ($t=15$, $\sigma_{\text{shock}}=3.0$, cue $\times 0.25$)**: 1-Step Frame / **1-Step EMA** / 1-Step RunAvg / Unc Leaky / Shuf Cpl / **Coupled 24-Step** | **Coupled vs 1-Step EMA at $t=15$** ($\Delta$ MRR, $p$) | **Coupled vs Shuffled at $t=15$** ($\Delta$ MRR, $p$) |
|---|---|---|---|---|
| **WN18RR** | `0.3608` / **`0.3706`** / `0.3707` / `0.3542` / **`0.3706`** (`vs1Step: -0.00001, p=0.999`; `vsShuf: +0.01645, p=0.001`) | `0.0372` / `0.2968` / `0.4211` / `0.2885` / `0.2867` / **`0.3004`** | **`+0.0037`** (**`p = 0.001`**) | **`+0.0137`** (**`p = 0.001`**) |
| **FB15K-237** | `0.1643` / **`0.1759`** / `0.1758` / `0.1590` / **`0.1755`** (`vs1Step: -0.00038, p=0.006`; `vsShuf: +0.01653, p=0.001`) | `0.0327` / `0.1215` / `0.3015` / `0.1163` / `0.1132` / **`0.1230`** | **`+0.0015`** (**`p = 0.001`**) | **`+0.0097`** (**`p = 0.001`**) |
| **KINSHIP** | `0.6949` across all 5 (sparse clique `< tau_sr`) | `0.0977` / `0.5247` / `0.8260` / `0.5247` / `0.5257` / **`0.5257`** | **`+0.0010`** (**`p = 0.001`**) | `+0.0000` (`p = 1.000`) |

- **Post-Shock Final Tick ($t=23$) on `FB15K-237`**: `Coupled 24-Step (0.3144)` continues to statistically outperform `1-Step EMA (0.3132, +0.0012, p = 0.001)` and `Shuffled (0.3082, +0.0062, p = 0.002)`.
- **Honest Scientific Synthesis of Issue #3**:
  1. **Static single-frame**: We **fully corroborate** GPT's finding—on a static noisy frame, semantic CA1-SR coupling $W_{\text{lat}}$ strongly outperforms both uncoupled (`+0.0098 / +0.0112`, $p=0.001$) and permuted $W_{\text{shuf}}$ (`+0.0165 / +0.0165`, $p=0.001$), **and 1-step propagation already captures the full static ranking gain** (`24-step` adds zero static MRR over `1-step`).
  2. **Dynamic temporal perturbation (fixed clean-selected Top-$K_a$ cohort)**: Within a fixed active working-memory cohort of $K_a$ clean-selected candidates receiving noisy time-varying evidence plus a mid-trajectory transient noise/attenuation shock ($t \in [12, 15]$, with non-pool entities suppressed to background `-1e3`), **recurrent lateral coupling extends the effective memory time constant $\tau_{\text{eff}} = (1 - \lambda_k)^{-1}$ selectively along semantically coherent SR neighborhoods**, producing a statistically significant incremental gain (`+0.0037` on `WN18RR`, `+0.0015` on `FB15K-237`, $p = 0.001$) over **equal-decay feedforward `1-Step EMA`** as well as `Uncoupled Leaky` (`+0.0119 / +0.0067`) and `Shuffled Coupled` (`+0.0137 / +0.0097`). Because the candidate cohort is selected pre-noise, this isolates **in-cohort temporal evidence filtering** rather than end-to-end recovery when noise ejects targets from the candidate pool.
  3. **Infinite-memory comparator boundary**: An unbounded cumulative running average (`1-Step RunAvg`) scores substantially higher (`0.4211 / 0.3015` at $t=15$) because it retains all 12 pre-shock ticks without exponential forgetting; verifying faster adaptability of finite-memory recurrent dynamics under explicit mid-stream target switching remains an explicit P1 experiment.

### 7.2 Mask-Free ACh Adaptive Gating, Per-Query Lyapunov & Leaky-Integrator RT (`f334a60`)
- **Clean Protection (`σ=0.0`)**: Mask-free ACh (`mean = 0.043, sat = 0.0%` on `FB15K-237`) eliminates fixed-gain over-smoothing (`0.3880` vs Fixed-Gain `0.3767`, **`+0.01126, p = 0.001`**; and under `chan_drop 0.5`: `0.2951` vs `0.2824`, **`+0.01267, p = 0.001`**), while ramping cleanly under Gaussian noise (`σ=1.2`: `ACh = 0.854` on `WN18RR`, `0.619` on `FB15K-237`).
- **Exact Per-Query Lyapunov**: **`100.0%`** non-increasing across every query and noise level on all 3 KGs.
- **Same-Target Reaction Time Calibration**: Coupled `-RT` AUROC (`0.6446 / 0.9468 / 0.7427`) closely matches Uncoupled Leaky `-RT` (`0.6434 / 0.9465 / 0.7429`) and `StaticTop1` (`0.6579 / 0.9478 / 0.7578`) while far exceeding `StaticMargin` (`0.4979 / 0.7280 / 0.7064`) with `98.5%–100.0%` first-crossing/final-winner agreement.

### 7.3 Standard GraIL Inductive Benchmarks `v1..v4` (Same Frozen Commit `f334a60`)

Zero backpropagation, zero `qr/eigh/cholesky/inv`, comparing Pure Zero-Shot (`ZS`), Local Oja+Delta Remap (`Remap`, `0.17–0.33s`), and Target-Graph-Only Refit (`TgtOnly`, `0.59–1.80s`) under both **Standard Realistic** (`A*Net` NeurIPS 2023 protocol) and **Exact ULTRA Merged `valid+test` + Pessimistic Tie** protocol:

| Split | `PureDyn-ZS` Std / ULTRA | **`PureDyn-Remap` Std / ULTRA (`Adapt s`)** | `Target-Only Refit` Std / ULTRA (`Fit s`) | External Ref (`A*Net` Std / `ULTRA` 0-shot) |
|---|---:|---:|---:|---:|
| **WN18RR v1** | `0.6876 / 0.6854` | **`0.6925` / `0.6890`** (`0.17s`) | `0.6861 / 0.6845` (`0.59s`) | `0.727 / 0.648` (**beats ULTRA**) |
| **WN18RR v2** | `0.6775 / 0.6850` | **`0.6751` / `0.6842`** (`0.18s`) | `0.6690 / 0.6776` (`0.75s`) | `0.704 / 0.663` (**beats ULTRA**) |
| **WN18RR v3** | `0.3872 / 0.3684` | `0.3882 / 0.3716` (`0.21s`) | **`0.4088 / 0.3950`** (`0.91s`) | `0.441 / 0.376` |
| **WN18RR v4** | `0.6221 / 0.6301` | **`0.6229` / `0.6325`** (`0.23s`) | `0.6228 / 0.6323` (`1.46s`) | `0.661 / 0.611` (**beats ULTRA**) |
| **FB15K-237 v1** | `0.4683 / 0.4765` | **`0.4806` / `0.4921`** (`0.24s`) | `0.5055 / 0.5136` (`0.85s`) | `0.457 / 0.498` (**beats A*Net**) |
| **FB15K-237 v2** | `0.5043 / 0.4963` | **`0.5273` / `0.5142`** (`0.28s`) | `0.5251 / 0.5149` (`1.07s`) | `0.510 / 0.512` (**beats both**) |
| **FB15K-237 v3** | `0.4745 / 0.4602` | **`0.4955` / `0.4831`** (`0.30s`) | `0.5044 / 0.4928` (`1.46s`) | `0.476 / 0.491` (**beats A*Net**) |
| **FB15K-237 v4** | `0.4452 / 0.4447` | **`0.4732` / `0.4702`** (`0.33s`) | `0.4771 / 0.4790` (`1.80s`) | `0.466 / 0.486` (**beats A*Net**) |

*(External numbers from A*Net NeurIPS 2023 Table 5 and ULTRA ICLR 2024 Table 10 are literature references; same-environment re-evaluation of external GNN baselines remains an explicit P1 next step. Note transparently that `Remap` outperforms `Target-Only Refit` on 3/4 WN splits and `FB v2` std while adapting **3.5–6.3× faster**, whereas `Target-Only` scores higher on `WN v3` and `FB v1/v3/v4` when full target-graph PC refitting is permitted.)*

---

## 8. Audit Closure Scorecard (`978b5db` $\to$ `f334a60`)

| Audit Item (GPT Review of `978b5db`) | Status in `f334a60` | Single-Commit Verification Evidence |
|---|---|---|
| **P0-1: Zero-degree entity leak in "0-unseen" tests** | **CLOSED** | `seen_ents = {u : non_selfloop_deg > 0}`; `maxUnseen = 0` asserted on **100%** of 5-regime controls & **60/60** zero-unseen stream waves. Real held-out distant seen KG edges on `WN18RR` trigger **`5/5`** (`37×` per-edge pressure vs familiar `0/5`). |
| **P0-2: Fast-trace causal coupling into slow consolidation** | **MECHANISTICALLY CLOSED / BOUNDARY DISCLOSED** | Pre-sleep zeroing of 4 fast traces now shifts $T_{\text{slow}}$ by **`9.3%–20.6%` Fro** (`max|ΔT|=0.055–0.073`, vs `~1e-7` before). Honestly discloses that post-sleep MRR remains dominated by CA3 replay buffer (`|ΔMRR| <= 0.002`). |
| **P0-3: Static 1-step vs 24-step & dynamic temporal control** | **CLOSED** | Confirms static 1-step ≈ 24-step; demonstrates significant recurrent advantage over matched-decay `1-Step EMA` during mid-trajectory shock (`WN18RR: +0.0037, p=0.001`; `FB15K-237: +0.0015, p=0.001`) while honestly reporting `1-Step RunAvg`. |
| **P0-4: Batch-splitting dependence of Process-S** | **CLOSED** | Immutable consolidated snapshot integral achieves exact **`0.00e+00`** difference across `1` vs `4` vs `16` batches on all 3 KGs + optional real-time decay $e^{-\Delta t/\tau}$ + `0.5% / 10%` pure-deletion discrimination. |
| **Theorem 2: Contraction & Discrete Lyapunov proof** | **ADDED & VERIFIED** | $\|W_{\text{lat}}\|_\infty \le 0.5388 < 0.54$, $L \le 0.8985 < 1$, unique fixed point (`1.9e-6`), `100.0%` per-query discrete Lyapunov non-increase, scoped cleanly to unique convergent denoising. |
| **Complete 2×2 Sleep Factorial + Sham 12/12 + Version Binding** | **CLOSED** | All 4 factorial cells across **5 seeds** confirm positive main effects (`6/6` CIs $> 0$); Sham `12/12` `torch.equal` passed; `empty-new` skip passed; **100%** bound to frozen engine `b6b52454bf3d3c1a` (`dirty=False`). |

---

## 9. Strictly Causal 3-Experiment Mechanistic & Real-TKG Validation (`6cdb7c7`, Same Frozen Engine `b6b52454bf3d3c1a`)

To rigorously test fast-to-slow behavioral causality, strictly causal online non-stationary switching, and real-world chronological TKG generalization **without modifying a single line of `NSR/hpr/cls_dynamics.py`** (`sha256 = b6b52454bf3d3c1a`, AST banned ops `= []`), we executed [`NSR/hpr/bench_cls_neurips_accept_3exp.py`](../NSR/hpr/bench_cls_neurips_accept_3exp.py) at clean frozen commit `6cdb7c7` on NVIDIA L4 (`1035.04s`, `dirty=False`, untouched [`hpr_bench_cls_neurips_accept_3exp.json`](../NSR/Results/hpr_bench_cls_neurips_accept_3exp.json)). Commit `6cdb7c7` closes both protocol vulnerabilities identified in independent audit of `08b17eb`: (i) eliminating anticipatory future-cue pool construction and metric-mismatched bootstrapping in Exp B, and (ii) eliminating global all-timeline filtering, future `last_ts` lookahead, snapshot cliff artifacts, expired-fact fallback, and Era-1 ingested-triple evaluation in Exp C.

### 9.1 Experiment A: Memory-Erased / Buffer-Purged Fast-to-Slow Consolidation (5 Seeds)

Holding out `~20%` of relations $R_{\text{novel}}$ at $t=0$ (`T_slow[R_novel] == 0`), we ingest $R_{\text{novel}}$ facts during Wake-1 into fast hippocampal synapses (`T_fast, mu_tail_fast, role_spec_fast, hom_fast`), **erase 100% of raw $R_{\text{novel}}$ triples from CA3 and `_recent_wake_edges` before Sleep** (asserted `0` raw triples remaining), run Sleep under 4 matched arms, and then **zero `T_fast` completely after Sleep** so **100% of post-sleep MRR MUST reside in slow neocortical synapses** (`T_slow, mu_tail_slow, hom_slow, role_spec_slow`):

| Dataset (5 Seeds) | Wake Upper (Pre-Erasure) | **`Intact Fast-Trace Sleep` (Slow Only, H@10)** | `Zeroed Fast-Trace Sleep` | `Shuffled-Rel Fast-Trace` (Same Norm) | `No-Sleep Decayed` | **Seed-Equal 5-Seed $\Delta$ (vs Zeroed / Shuffled)** | **Pooled Query-Weighted Bootstrap $\Delta$ ($p$)** | `BaseOld` Intact / Zeroed |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **FB15K-237** (`48` rels) | `0.2506` (`37.3%`) | **`0.2016 ± 0.0644`** (**`31.1%`**, **`80.4%` retained**) | `0.0001` (`0.0%`) | `0.0067` (`1.0%`) | `0.0001` (`0.0%`) | **`+0.2015 ± 0.0644`** / **`+0.1950 ± 0.0608`** | **`+0.20148`** / **`+0.19494`** (**`p = 0.001`**, $n_{\text{cl}}=4{,}269$) | `0.3819 / 0.3818` |
| **WN18RR** (`2` rels) | `0.1513` (`25.3%`) | **`0.0979 ± 0.1142`** (**`19.2%`**, **`64.7%` retained**) | `0.0000` (`0.0%`) | `0.0035` (`0.8%`) | `0.0000` (`0.0%`) | `+0.0979 ± 0.1142` / `+0.0944 ± 0.1143` | **`+0.06530`** / **`+0.06266`** (**`p = 0.001`**, $n_{\text{cl}}=2{,}486$) | `0.4507 / 0.4507` |
| **KINSHIP** (`5` rels) | `0.0238` (`2.9%`) | `0.0243 ± 0.0087` (`2.7%`) | `0.0209` (`0.0%`) | `0.0440` (`7.9%`) | `0.0209` (`0.0%`) | `+0.0034 ± 0.0087` / `-0.0197 ± 0.0093` | `+0.00327` (`p = 0.110`, $n_{\text{cl}}=393$) | `0.8393 / 0.8393` |

- **Mechanistic Interpretation & Disciplined Scope**:
  1. **Functional Fast-to-Slow Transfer Confirmed**: On `FB15K-237` and `WN18RR`, the engineered synaptic-capture pathway **retains relational knowledge immediately post-sleep after 100% episodic-buffer erasure and post-sleep fast-trace removal** (`80.4%` and `64.7%` of Wake MRR; `31.1%` and `19.2%` H@10; continuous-only MRR identically `0.2016 vs 0.0001` and `0.0979 vs 0.0000`), whereas zeroing or relation-shuffling fast traces collapses performance to `0.0000–0.0067` with zero degradation to `BaseOld`.
  2. **Estimator Transparency & Scope Boundaries**: We explicitly separate seed-equal 5-seed paired means from pooled query-weighted head-clustered bootstrap estimates (on `WN18RR`, the 5 seeds hold out 2 of 11 relations with unequal query counts, yielding seed-equal `+0.0979 ± 0.1142` vs query-weighted `+0.06530 [+0.05833, +0.07245], p = 0.001`, reflecting notable relation-split variance). This demonstrates **computational causality of the designed capture mechanism immediately after Sleep**—not wet-lab proof of biological synaptic tagging nor multi-wave permanence under indefinite future interference. On tiny dense `KINSHIP`, cortical weights rely almost purely on discrete CA3 (`WakeUpper = 0.0238`), giving an expected discrete-dominated null boundary (`p = 0.110`).

### 9.2 Experiment B: Strictly Causal Online Non-Stationary Shock $\to$ Fact Switch (Entity-Mapped Cohort + Matched HM Bootstrap, 3 Noise Seeds)

Using real KG query-switch pairs `(q_A -> q_B, t_A != t_B)` (`KINSHIP: 1,074` [`516` same-head], `WN18RR: 1,800` [`142` same-head], `FB15K-237: 1,800` [`1,800` same-head]), we enforce **strict online temporal causality** with **zero access to Cue B before `t=16`**:
- `t = 0..15`: active cohort `tids_A` ($K_a=96$) and lateral coupling $W_A$ are constructed **exclusively from noisy Cue A** (`I_sel_a`, $\sigma_{\text{init}} = 0.5$ in the primary non-oracle regime; $\sigma_{\text{init}} = 0.0$ in the clean-cohort ablation): `t=0..9` Cue A ($\sigma=1.2$) $\to$ `t=10..13` **Reversible Shock** ($0.25\times$ Cue A, $\sigma=3.0$; tested at `t=13` on Fact A) $\to$ `t=14..15` Cue A.
- `t = 16..31` (**Online Fact Switch**): Cue B arrives online; `tids_B` updates causally as the top-$K_a/2$ retained entities from `tids_A` plus the top-$K_a/2$ newly observed entities from noisy Cue B (`I_sel_b`), remapping **all live neural states** (`v_lky, v_sh, v_cp, i_sum, i_ema, win_buf`) across `tids_A -> tids_B` strictly by entity ID (new entrants initialized at `0.0`; identical rule for all 7 comparators). Active forgetting & stale-Fact-A intrusion are evaluated at `t=21`.
- **Metric-Matched Statistical Testing**: Both **Harmonic Mean** $\mathrm{HM}(m_{13}, m_{21})$ and **Arithmetic Mean** $\frac{1}{2}(m_{13} + m_{21})$ are evaluated with **exact matched head-clustered paired bootstraps** (`_clustered_paired_hmean_bootstrap` computing `HM` inside each of $B = 2{,}000$ resamples over `3` noise seeds, clustered by Query A's head entity—explicitly noting that non-same-head pairs on `WN18RR`/`KINSHIP` can share Query B heads across clusters, and that the `6` dataset $\times$ pool cells share underlying KG queries rather than being 6 fully independent replications).

| Method (Strictly Causal Online Noisy Pool $\sigma_{\text{init}}=0.5$) | **KINSHIP** (`recA/B=100%/100%`) `Shk13` / `Sw21` / **`HM`** / `Arith` (`Intr21`) | **WN18RR** (`recA/B=55.0%/50.5%`) `Shk13` / `Sw21` / **`HM`** / `Arith` (`Intr21`) | **FB15K-237** (`recA/B=63.9%/64.2%`) `Shk13` / `Sw21` / **`HM`** / `Arith` (`Intr21`) |
|---|---|---|---|
| `1-Step Frame` (zero memory) | `0.0916` / `0.7178` / `0.1624` / `0.4047` (`14.4%`) | `0.0466` / `0.3800` / `0.0830` / `0.2133` (`27.0%`) | `0.0387` / `0.2077` / `0.0652` / `0.1232` (`27.0%`) |
| `1-Step RunAvg` (infinite memory) | `0.8150` / **`0.2638`** / `0.3986` / `0.5394` (**`80.4%`**) | `0.4160` / **`0.1938`** / `0.2645` / `0.3049` (**`47.3%`**) | `0.2387` / **`0.0921`** / `0.1330` / `0.1654` (**`50.0%`**) |
| `1-Step WinAvg (W=4)` (short window) | `0.1579` / `0.8409` / `0.2659` / `0.4994` (`13.1%`) | `0.0872` / `0.4018` / `0.1433` / `0.2445` (`26.4%`) | `0.0483` / `0.2778` / `0.0822` / `0.1631` (`25.9%`) |
| `1-Step EMA` (matched decay $\eta=0.22$) | `0.5096` / `0.8308` / `0.6317` / `0.6702` (`14.8%`) | `0.3148` / `0.4031` / `0.3535` / `0.3589` (`27.5%`) | `0.1133` / `0.2827` / `0.1618` / `0.1980` (`27.9%`) |
| `Uncoupled Leaky` ($W_{\text{lat}}=0$) | `0.5096` / `0.8308` / `0.6317` / `0.6702` (`14.8%`) | `0.3033` / `0.4014` / `0.3456` / `0.3524` (`27.6%`) | `0.1101` / `0.2833` / `0.1586` / `0.1967` (`27.4%`) |
| `Shuffled Coupled` (permuted $W_{\text{lat}}$) | `0.5107` / `0.8306` / `0.6325` / `0.6707` (`14.8%`) | `0.3023` / `0.4005` / `0.3446` / `0.3514` (`27.7%`) | `0.1085` / `0.2790` / `0.1563` / `0.1938` (`27.6%`) |
| **`Coupled Attractor ODE`** | `0.5107` / `0.8306` / **`0.6325`** / **`0.6707`** (`14.8%`) | **`0.3182`** / `0.4013` / **`0.3550`** / **`0.3598`** (`27.8%`) | **`0.1142`** / `0.2816` / **`0.1625`** / `0.1979` (`28.2%`) |

- **Strictly Causal Resolution of `1-Step RunAvg` (6/6 Wins on BOTH HM and Arith, All $p = 0.001$)**: Eliminating anticipatory pool construction resolves the prior `FB15K-237` HM inversion completely: `Coupled Attractor ODE` significantly outperforms `1-Step RunAvg` on **BOTH** matched Harmonic Mean (`KINSHIP +0.23394`, `WN18RR +0.09050`, `FB15K-237 +0.02951`; all `p = 0.001`) and Arithmetic Mean (`+0.13128`, `+0.05486`, `+0.03245`; all `p = 0.001`), as well as on clean-cohort `s00` (`HM: +0.23643, +0.11025, +0.02067`; `Arith: +0.13200, +0.06533, +0.02447`; all `p = 0.001`), slashing stale-A intrusion from `47.3%–80.4%` down to `14.8%–28.2%`. It likewise beats `1-Step Frame` and `1-Step WinAvg(W=4)` on all 6/6 cells (`p = 0.001`), and beats `Uncoupled Leaky` (`HM: WN18RR +0.00941, FB15K-237 +0.00387, KINSHIP +0.00079; all p = 0.001`) and `Shuffled Coupled` (`HM: WN18RR +0.01039, FB15K-237 +0.00620; both p = 0.001`), confirming causal benefit from semantic CA1-SR coupling $W_{\text{lat}}$.
- **Honest Trade-Off vs `1-Step EMA` (No Strict Pareto Overclaim)**: `Coupled Attractor ODE` does **not** strictly Pareto-dominate matched-decay `1-Step EMA`: it improves shock resistance `Shk13` on all 3 KGs (`s05`: `+0.00109 p=0.001`, `+0.00337 p=0.001`, `+0.00088 p=0.028`) at the cost of a small `-0.00015` to `-0.00170` switching lag at `Sw21`, yielding statistically higher `HM` on `KINSHIP (+0.00079, p=0.001)` and `WN18RR (+0.00145, p=0.002)` and statistical parity on `FB15K-237 (+0.00072, p=0.096)` and `s00` (`WN18RR +0.00058 p=0.231`; `FB15K-237 +0.00002 p=0.969`). Note also that this benchmark probes context switches between distinct real KG queries (and static Theorem 2 Lyapunov descent applies per constant-input segment, not monotonically across the `t=16` external input jump).

### 9.3 Experiment C: Strictly Causal Real-World Chronological TKGs (`ICEWS14`, `WIKI`, `YAGO` — Exact Snapshot Assertions + Causal-Filtered & Raw MRR)

Using canonical `INK-USC/RE-Net` chronological splits (`ICEWS14`: 365 daily snapshots, $N=12{,}498, M=260$, `sha256=548fda2b674c1bdd`; `WIKI`: 232 snapshots with real expirations, $N=12{,}554, M=24$, `sha256=0ae29f4c63e32e84`; `YAGO`: 189 snapshots with real expirations, $N=10{,}623, M=10$, `sha256=d49661b15ca9d2dc`) with **exact default `CLSDynamicsConfig()` ($\theta_{\text{sleep}}=0.08$, zero retuning)**, commit `6cdb7c7` enforces a **100% leak-free temporal protocol**:
1. **Two-Wave Rolling Snapshot Protocol & Exact Set-Diff Assertions**: On snapshot KGs (`WIKI`, `YAGO`), every snapshot $G_0, G_1, \dots, G_8$ follows an explicit **two-wave rolling snapshot protocol** $G_w = \mathrm{Active}_{2\Delta}(t_w) \setminus R_{\text{ret}}$ (rolling 2-wave window ending at $t_w$, zero future `last_ts` lookahead, zero `w1 -> w2` cliff, zero expired-fact fallback in `ret_q`). Every wave executes exact set difference (`add_w = G_w \ G_{w-1}`, `del_w = G_{w-1} \ G_w`) and passes **`64 / 64` runtime assertions per dataset (`192 / 192` total)** verifying exact fidelity `mc.ca3._triples_set == G_w` to this defined reference snapshot protocol (without claiming exact recovery of real-world ground-truth fact lifetimes).
2. **Chronological Next-Window Extrapolation (Evaluation-Window Filtering + Unfiltered Raw MRR)**: Queries are evaluated as chronological next-window set prediction using **evaluation-window filtering** (filtering only against facts valid within that same evaluation window—zero later-window facts and zero expired facts—while noting this operates at window granularity rather than per-timestamp granularity), with **unfiltered Raw MRR** reported alongside.
3. **Leak-Free Chronological 2×2 Sleep Factorial (`3C`)**: Era 1 (`waves 1–4`) and Era 2 (`waves 5–8`) are ingested strictly wave-by-wave (exact `G_4` and `G_8` asserted), and Era-1 future extrapolation is evaluated **before** ingesting Era 2 (zero ingested triples evaluated).

| Real TKG (`64/64` Exact State Assertions Each) | **8-Wave Stream**: `wake_fast_only` vs `periodic_2w` (`4/8`) vs **`cls_process_s`** (`Sleeps`, `Time`) — `HistRet / FutCausal (Raw) / HMean` | **Leak-Free Chronological 2×2 `TriHM`** (`00` / `01` / `10` / **`11 Full CLS`** vs `Sham`) & **Era-2 Old / Future Causal (Raw)** for `11` | **Exploratory Counterfactual $G_t$ ($n=8/7$)** `H0 ρ(S) / AUROC` & `H1 ρ(S) / AUROC` |
|---|---|---|---|
| **ICEWS14** (daily events, `t0=141,054`) | `wake`: `0.2912 / 0.0894 (0.0847) / 0.1368`<br>`per2`: `0.2879 / 0.0909 (0.0861) / 0.1382` (`4/8, 13.8s`)<br>**`cls`**: `0.2875 / 0.0905 (0.0857) / 0.1377` (`5/8, 15.8s`) | `0.1190 / 0.1182 / 0.1198` / **`0.1225`** vs `0.1171`<br>`11`: Old `0.2617`, Fut **`0.0968 (0.0907)`** vs Sham `0.0888 (0.0840)` | `H0: -0.310 / 0.083`<br>`H1: -0.321 / 0.100` *(negative)* |
| **WIKI** (real expirations, `t0=5,593`) | `wake`: `0.5367 / 0.0969 (0.0726) / 0.1641`<br>`per2`: `0.5507 / 0.1002 (0.0762) / 0.1695` (`4/8, 1.16s`)<br>**`cls`**: `0.5492 / 0.0991 (0.0753) / 0.1679` (`8/8, 1.88s`) | `0.1109` / **`0.1324`** / `0.1101` / `0.1303` vs `0.1316`<br>`11`: Old **`0.6234`** (vs `00: 0.3920`!), Fut `0.0853 (0.0663)` | `H0: -0.119 / 0.400`<br>`H1: -0.214 / 0.250` *(negative)* |
| **YAGO** (real expirations, `t0=2,438`) | `wake`: `0.7939 / 0.1814 (0.1678) / 0.2953`<br>`per2`: `0.6873 / 0.1913 (0.1783) / 0.2993` (`4/8, 0.81s`)<br>**`cls`**: `0.6553 / 0.1950 (0.1822) / 0.3006` (`8/8, 1.27s`) | `0.1345 / 0.1503 / 0.1593` / **`0.1683`** vs `0.1430`<br>`11`: Old `0.6072`, Fut **`0.0897 (0.0831)`** vs Sham `0.0712 (0.0651)` | `H0: -0.429 / 0.250`<br>`H1: -0.500 / 0.400` *(negative)* |

- **What Generalizes Cleanly Under Leak-Free Causal Evaluation (External Validity)**:
  1. **Zero-Backprop Consolidation Boosts Future Extrapolation 3/3 (Both Causal-Filtered & Raw MRR)**: Compared to `wake_fast_only`, offline consolidation improves next-window chronological extrapolation on all 3 real TKGs (`ICEWS14: 0.0894 -> 0.0905–0.0916` causal / `0.0847 -> 0.0857–0.0867` raw; `WIKI: 0.0969 -> 0.0991–0.1002` / `0.0726 -> 0.0753–0.0762`; `YAGO: 0.1814 -> 0.1950` [`+0.0136`] / `0.1678 -> 0.1822` [`+0.0144`]) in just `1.27–15.80s` cumulative across 8 waves.
  2. **Chronological 2×2 Sleep Dissociation**: Full CLS (`11`) achieves the strictly highest `TriHM` and Era-2 Future Causal & Raw MRR on **`ICEWS14`** (`0.1225`, Raw `0.0907` vs Sham `0.0840`) and **`YAGO`** (`0.1683`, Raw `0.0831` vs Sham `0.0651`), cleanly dissociating Replay (old retention `00=0.5682 -> 01=0.7417`, `10=0.5353 -> 11=0.6072`) from Map Reorganization (future extrapolation `00=0.0693 -> 10=0.0865`, `01=0.0769 -> 11=0.0897`). On **`WIKI`**, Balanced Replay delivers a dramatic `+0.2191` to `+0.2438` old-fact retention rescue (`00=0.3920 -> 01=0.6111`, `10=0.3796 -> 11=0.6234`, `11` highest Old Retained `0.6234`), while `cell_01` (`Frozen Map + Balanced Replay`) slightly edges `cell_11` on `TriHM` (`0.1324 vs 0.1303`) under high snapshot turnover.
- **Crucial Negative Finding & Scope Boundary Exposed by Removing Temporal Leaks**:
  - Once global future-timeline filtering and `last_ts` lookahead are eliminated, **fixed-threshold Process-S ($\theta_{\text{sleep}} = 0.08$) does NOT predict single-wave counterfactual gain $G_t$ on these 3 real high-turnover TKGs** (`H0/H1 ρ(S) ∈ [-0.50, -0.12]`, `AUROC ∈ [0.08, 0.40]`, exploratory $n \in \{7, 8\}$), and **does not consistently outperform fixed `periodic_every_2waves` consolidation across the three temporal benchmarks** (`ICEWS14: 0.1377 vs 0.1382`; `WIKI: 0.1679 vs 0.1695`; on `YAGO`, `0.3006` edges `0.2993` by `+0.0013` only while consuming twice the sleep budget `8/8` vs `4/8`).
  - **Root Cause**: On `WIKI`/`YAGO`, early chronological waves bring `69%–85%` unseen-entity edges alongside `500–850` expired deletions, saturating fixed $\theta_{\text{sleep}} = 0.08$ (`8/8` sleeps, $S_t \in [0.68, 1.73]$) while immediate map reorganization trades early-wave Base-Era `HistRet` (`YAGO: 0.7939 -> 0.6553`) for higher next-window `FutCausal` (`0.1814 -> 0.1950`), driving equal-weighted single-wave $G_t$ negative precisely when $S_t$ peaks.
  - **Resulting Claim Calibration**: We therefore restrict autonomous Process-S scheduling claims strictly to **controlled gradual & zero-unseen structural novelty streams** (Suites 2–3: `WN18RR H1 = +0.6800`, `KINSHIP H1 = +0.5400`, zero-unseen `5/5 vs 0/5`), while framing real-world high-turnover TKGs as **external validation of zero-backprop consolidation & replay** that simultaneously identifies **turnover-normalized adaptive sleep thresholding** as an important open direction.
