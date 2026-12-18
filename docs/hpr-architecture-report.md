# HPR: Dual-Timescale Spectral Stability and Relational Plasticity for Streaming Inductive Knowledge Graph Reasoning Without End-to-End Encoder Backpropagation

> **Branch**: `feat/hpr-predictive-map` (pre-audit v1 snapshot preserved at tag `archive/hpr-v1-1d1fc24`)  
> **Codebase**: [`NSR/hpr/`](../NSR/hpr/) (100% pure PyTorch GPU + NumPy, zero arch-locked `.so` binaries, **zero end-to-end backpropagation through graph encoders**)  
> **Artifact Provenance (100% Untouched Machine-Generated JSONs)**:
> - **Colab NVIDIA A100-SXM4-40GB (Current Suite)**: [`hpr_bench_dual_timescale_final.json`](../NSR/Results/hpr_bench_dual_timescale_final.json) (P0-A/C/D flagship 5-seed Roles-Only Tier-1 + 60° rotation counterexample + paired counterfactual deletion + equal-edge/degree-matched 6-wave streams), [`hpr_bench_dual_timescale.json`](../NSR/Results/hpr_bench_dual_timescale.json) (4-node Hadamard + 500-trial random bound + Part 1C equal-edge signed gain + 3-seed 10-policy baseline), [`hpr_bench_dual_timescale_addon.json`](../NSR/Results/hpr_bench_dual_timescale_addon.json) (warmed 3-seed Roles-T1 reference), [`hpr_bench_inductive_grail.json`](../NSR/Results/hpr_bench_inductive_grail.json) (pinned `kkteru/grail@2a3dffa`), [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json) (canonical `homeo = 0.05`, KINSHIP production parity `1.79e-6`), [`hpr_bench_exp1a_torus_v2.json`](../NSR/Results/hpr_bench_exp1a_torus_v2.json), [`hpr_bench_anyburl.json`](../NSR/Results/hpr_bench_anyburl.json), [`hpr_bench_map_guided_swr.json`](../NSR/Results/hpr_bench_map_guided_swr.json), [`hpr_bench_streaming_inductive.json`](../NSR/Results/hpr_bench_streaming_inductive.json)
> - **Colab NVIDIA L4 (`24 GB VRAM`)**: [`hpr_verify.json`](../NSR/Results/hpr_verify.json), [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json)
> - **Colab Tesla T4 (`15 GB VRAM`)**: [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json), [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json), [`hpr_bench_std5.json`](../NSR/Results/hpr_bench_std5.json), [`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json)
> - **External & Prior Repo References (Explicitly Footnoted)**: Published inductive benchmarks from GraIL (ICML 2020), NeuralLP (NeurIPS 2017), DRUM (NeurIPS 2019), NBFNet (NeurIPS 2021), RED-GNN (WWW 2022), A\*Net (NeurIPS 2023, Tables 5 & 8), and ULTRA (ICLR 2024, Table 10); large-KG HPR snapshots ([`hpr_bench_{codexl,db100k,hetionet}.json`](../NSR/Results/)); Pure Dynamic NSR ([`NSR/Results/large_kgs_dynamic.json`](../NSR/Results/large_kgs_dynamic.json)); CUDA incremental NSR (`6.58–6.73 ms` on RTX 3060, `docs/streaming-gpu-incremental-report.md` on `main`).  
> **Statistical Protocol**: Across multi-seed streaming experiments (§5.2), we report **per-seed paired differences and exact two-sided $t$-distribution 95% confidence intervals** ($t_{0.975,4} = 2.7764$ for 5 seeds; $t_{0.975,2} = 4.3027$ for 3 seeds). On single-seed real-KG link prediction benchmarks (§5.3–5.5), we report **head-entity clustered paired bootstrap 95% CIs (`clustered = true`, $B = 4{,}000$)** alongside **bootstrap-based two-sided $p$-values** $p = 2\cdot\frac{\min(c_{\le 0}, c_{\ge 0}) + 1}{B + 1}$ (floor $p \ge 0.0005$; not exact finite-sample hypothesis tests, and measuring query-sampling uncertainty rather than seed variance). On synthetic 4D-Torus queries (§5.5A), we use query-level bootstrap (`clustered = false`). Whenever a 95% CI contains zero, we state "no statistically significant difference detected" and never claim proven equivalence or non-inferiority.  
> **Interactive Architecture & Theory Dashboard**: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)

---

## 1. Executive Summary & Core Research Question

### Research Question
> **In dynamic knowledge graph reasoning without end-to-end graph-encoder backpropagation, relational/role parameters must adapt frequently to newly arriving entities and facts—can global spectral representations be maintained on a slower timescale, and how should stability, plasticity, and adaptation cost be jointly evaluated?**

Real-world knowledge graphs continuously ingest unseen entities, add facts, retract obsolete edges, and experience heterogeneous structural shifts. Path-based GNNs and KG foundation models (GraIL, NBFNet, RED-GNN, A\*Net, ULTRA) rely on multi-minute/multi-hour gradient backpropagation through deep message-passing encoders and lack native low-latency retraction; symbolic rule miners and associative circuits (AnyBURL, original NSR) avoid deep encoder backprop but face discrete unreachability (`34%–56%`), severe inductive collapse (`NSR-Fair = 0.0078–0.0919` on GraIL), and expensive rule re-mining.

**HPR (Hippocampal Predictive-Map & Cortico-Striatal Ripple Reasoner)** addresses this gap through **three tightly scoped, empirically audited contributions**:

1. **Contribution 1 — Separating Fast Relational/Role Adaptation from Slow Spectral Consolidation (§2, §3, §5.2)**:
   - We separate online streaming into three distinct state layers: (i) $O(1)$ CA3 episodic fact storage with GPU-parallel CSR synchronization, (ii) **Tier-1 Fast Plasticity** updating entity-ID-invariant CA1 role fields $\Psi_{\text{role}}$ (and optionally velocity operators $T_r$ via exact-arithmetic Sherman–Morrison updates on a fixed spectral basis $\Phi_{\text{grid}}$), and (iii) **Tier-2 Slow Spectral Consolidation** recomputing $\Phi_{\text{grid}}$ and multi-scale $\Phi_{\text{sr}}$ only intermittently while leaving all cortical weights ($\mathcal{C}, W_{RR}^\pm, W_{\text{pc}}$) 100% frozen.
   - Across **5 seeds (`[42..46]`)** on 8-wave heterogeneous streams (`55%` initial entities, `45%` streaming, `0.3%` light / `1.2%` shock deletions, complete arrived-truth strict online active-entity filtering, CPU-snapshot VRAM isolation, counterbalanced policy ordering), **decoupling Roles-Only Tier-1 from intermittent Tier-2 consolidation resolves a statistically significant Stability–Plasticity Dilemma**:
     - On **`FB15K-237` (5 seeds)**, updating velocity operators on a stale basis (`fast_both_fixed_basis`, `0/8` consolidations) yields high New MRR (`0.3506`) but suffers severe forgetting across both final (`OldF = 0.2962`) and all-wave average old queries (`OldAvg = 0.3490`, `H_avg = 0.3492`). Never consolidating (`roles_never`) drops both New (`0.3358`) and Old (`OldF = 0.3260, OldAvg = 0.3623`). Unconditionally consolidating every wave (`roles_always`, `8/8`) preserves Old (`OldF = 0.3610, OldAvg = 0.3810`) but sacrifices New (`0.3421`) and costs `9.73 s` adapt (`17.67 s` adapt+eval).
     - Selective **`roles_dk_residual_only`** (`3.2/8` consolidations, `5.08 s` adapt = **`1.91×` faster adaptation**; `14.11 s` adapt+eval) achieves **`New = 0.3496`**, **`OldF = 0.3610`**, **`OldAvg = 0.3810`**, **`H_final = 0.3547`**, **`H_avg = 0.3642`**, with **paired 5-seed $t_4$ 95% CIs strictly favoring it over**:
       - `roles_always`: `New +0.00755 [+0.00445, +0.01066]`, `H_final +0.00396 [+0.00219, +0.00572]`, `H_avg +0.00415 [+0.00169, +0.00662]`, `Adapt -4.647 s [-5.569, -3.724]`;
       - `roles_periodic_matched`: `H_avg +0.00533 [+0.00011, +0.01055]`;
       - `roles_random_matched`: `OldAvg +0.00918 [+0.00592, +0.01244]`, `H_avg +0.00883 [+0.00285, +0.01482]`;
       - `roles_never`: all four accuracy metrics strictly higher (`New +0.01389`, `OldAvg +0.01870`, `H_final +0.02435`, `H_avg +0.01607`);
       - `fast_both_fixed_basis`: `OldAvg +0.03203 [+0.02789, +0.03616]`, `H_final +0.03432 [+0.02639, +0.04225]`, `Adapt -4.236 s`, `Adapt+Eval -3.755 s`.
     - On **`WN18RR` (5 seeds)**, `roles_dk_residual_only` (`3.0/8`, `1.25 s` adapt = `1.50×` faster) also beats `roles_always` across 5-seed paired CIs on `New +0.00261 [+0.00010, +0.00513]`, `H_final +0.00172 [+0.00007, +0.00337]`, `H_avg +0.00190 [+0.00023, +0.00356]`, `Adapt -0.618 s`, and `Adapt+Eval -0.618 s`—while revealing genuine graph heterogeneity: on low-drift `WN18RR`, zero-consolidation `roles_never` achieves the highest `U_avg = 0.3539` (`OldF = 0.4299`), showing spectral bases remain stable longer on sparse tree-like hierarchies.
2. **Contribution 2 — Counterexample-Hardened Spectral Monitoring & Honest Trigger Attribution (§3, §5.1, §5.2)**:
   - **Theorem 1** & **Corollary 1.1** establish an exact Davis–Kahan subspace perturbation bound under Ritz separation $\tilde{\delta}_d > 0$ (and half-gap sufficiency $\|\Delta S\|_2 < \delta_d/2 \implies \tilde{\delta}_d \ge \delta_d - 2\|\Delta S\|_2 > 0$, passing `500/500` random perturbations with `0` violations).
   - **Proposition 1.2** establishes the exact scope of our optional QR-orthonormalized guard-band Rayleigh–Ritz statistic $\hat{\delta}_{\text{Ritz}}$ (computed in one single stacked SpMM with `guard_orth_max_err = 5.00e-8`): on general perturbations, $\hat{\delta}_{\text{Ritz}} < 0$ certifies that $U_d$ is **not an exact top-$d$ invariant eigenspace** (and we explicitly document the $60^\circ$-rotation 2×2 and 6-node regular bipartite counterexamples proving $\hat{\delta}_{\text{Ritz}} < 0$ does *not* imply $\tilde{\delta}_d \le 0$!); only in the special zero-residual invariant-subspace case ($R_{\text{DK}} = 0$, such as the 4-node Hadamard swap) does $\hat{\delta}_{\text{Ritz}} \le 0$ certify $\tilde{\delta}_d \le 0$.
   - **Honest Fair-Attribution Finding (Directly Answering Cheap-Trigger Baselines)**: Comparing all 8 `Roles-Only Tier-1` triggers head-to-head reveals two crisp empirical truths:
     1. Across real KGs, **`guard_only` fired `0/40` waves on `WN18RR` and `0/40` waves on `FB15K-237`**, and fired `8` extra times on tiny `KINSHIP` ($N=104$, reducing event F1 from `0.95 → 0.74`). Thus **`residual_only` ($\Delta R_{\text{DK}}$) is the recommended default monitor**, while `guard` is an optional zero-residual swap safeguard.
     2. On variable-size streams where structural shocks coincide with larger edge volume, cheap **`roles_edge_count` matches `roles_dk_residual_only` statistically** (`FB` $\Delta H_{\text{avg}} = -0.00015$ `[-0.00056, +0.00026]`, `WN` `0.00000`, `KIN` `+0.00026`), whereas `roles_endpoint_degree` fails on `FB15K-237` (`F1 = 0.50`, `H_avg = 0.3558`). On equal-edge-count peripheral-vs-hub replay (`3A`, exact `4,000` edges/wave), degree-normalized edge mass naturally recovers the degree-defined labels (`F1 = 1.000` vs $\Delta R_{\text{DK}}$ `0.841`), whereas when **both edge count and endpoint degree are stratified-matched (`3B`, spectral bridges vs intra-community)**, degree-normalized mass collapses (`F1 = 0.222`) while $\Delta R_{\text{DK}}$ maintains clean calibration separation (`0.023–0.032` vs `0.038–0.052`) and ties `edge_count` (`F1 = 0.667`, `MRR = 0.3713`). Consequently, our primary contribution is the **dual-timescale separation & joint evaluation framework**, with $\Delta R_{\text{DK}}$ serving as a theoretically motivated, label-free spectral monitor rather than claiming universal superiority over cheap triggers in every volume-correlated stream.
3. **Contribution 3 — Joint Evaluation Framework & Auxiliary Competitive Verification (§5.2–5.6)**:
   - Jointly evaluates new-entity plasticity, all-wave old-knowledge stability, **paired counterfactual deletion causality** (`WN18RR` 5/5 seeds `-0.1219` causal $\Delta\text{RR}$, `FB15K-237` `-0.0068`, `KINSHIP` `+0.0107` exposing dense-graph derivability), trigger provenance, adaptation/evaluation latency, and CPU-snapshot isolated peak VRAM (`0.07–1.67 GB`).
   - Auxiliary benchmarks verify strong zero-encoder-backprop transfer on all 8 pinned `kkteru/grail@2a3dffa` splits (dual A\*Net & ULTRA protocols + `G2Only` diagnostic, §5.3), canonical `homeo = 0.05` OOF fusion beating `Per-Rel Hier-Adam` on 3/4 KGs (§5.4), shortcut-free budgeted relational reasoning on an 8-regular 4D-Torus (§5.5), and `16.7–37.9 ms` cold post-write serving on up to `1.80M` edges (§5.6).

---

## 2. Four-Region Hippocampal–Cortical Architecture & Dual-Timescale Control

HPR couples four modular circuits requiring **zero end-to-end backpropagation through graph encoders**:

1. **CA3 Dynamic Sparse Associative Memory (`ca3_memory.py`)**: $O(1)$ episodic hash storage, Relation-IDF salience, excitatory $W_{RR}^+$ & 3-law anti-Hebbian $W_{RR}^-$, and **GPU-parallel CSR synchronization** (verified across all `1,074` KINSHIP test queries: `diff_1hop = 0.00e+00`, `diff_ripple = 7.63e-6`). Write ingestion is $O(1)$ in CA3 + $O(d^2)$ in $T_r$; first cold GPU query executes a vectorized GPU radix sort + CSR rebuild over active edges (`16.7–37.9 ms` on up to `1.80M` edges)—fast GPU-parallel synchronization rather than $O(1)$ worst-case sync.
2. **CA1–EC Dual-Timescale Predictive Cognitive Map (`ca1_ec_map.py`)**:
   - **Slow Structural Representation (Tier 2)**: Multi-scale **Successor Representation** $\Phi_{\text{sr}}$ ($\gamma \in \{0.35, 0.72, 0.92\}$; Stachenfeld et al., *Nat. Neurosci.* 2017), Entorhinal **Grid Modes** $\Phi_{\text{grid}} = U_d$, and optional oversampled **Guard Band** $V_{\text{guard}}$ ($g \le 16$ modes immediately beyond rank $d$, retained at zero extra large SVD cost during `fit()`).
   - **Fast Plasticity Layer (Tier 1)**: **Entity-ID-Invariant CA1 Role Fields** $\Psi_{\text{role}}$ (2-sweep GPU Nyström projection + fast role re-estimation `refresh_fast_plasticity(update_roles=True, update_velocity=False)`) and `float64` **Velocity Operators** $T_r$ with exact-arithmetic $O(d^2)$ Sherman–Morrison updates.
   - **QR Single-SpMM Spectral Monitor (`compute_spectral_drift_residual` + `dual_timescale_step`)**: Applies exact reduced QR orthonormalization to $V_{\text{grid}}$ (handling non-orthonormal or zero-padded rows rigorously), double Gram–Schmidt orthogonalization of $V_{\text{guard}}$ against $Q_v$ (`guard_orth_max_err = 5.00e-8`), and **one single stacked sparse-dense SpMM** $P_{\text{sym}} [Q_v, Q_g]$ to compute $\Delta R_{\text{DK}}$ and $\hat{\delta}_{\text{Ritz}}$. Production trigger logic: $\Delta R_{\text{DK}} > \tau_{\text{DK}}$ (default `residual_only`) or optionally `(base_gap > 1e-3) and (ritz_gap <= 1e-7)` (`residual_plus_guard`), logging exact `trigger_source` $\in \{\text{none}, \text{residual\_only}, \text{guard\_only}, \text{both}\}$. All cortical parameters ($\mathcal{C}, W_{RR}^\pm, W_{\text{pc}}$) remain **100% frozen** during streaming.
3. **PFC–Basal Ganglia SWR Planner (`pfc_bg_ripple.py`)**: Compact binary relational algebra $\mathcal{C}(r_1, r_2 \to r_3)$, vectorized backward-projected EC/SR beam guidance, and optional static Depth-2-only serving (`skip_depth3=True`) for shallow real KGs.
4. **Predictive-Coding Neocortex (`pc_cortex.py`)**: Combines 7 biophysical channels (`c_wrr, c_rip2, c_rip3+, c_grid, c_sr, c_role, c_inh`) via Carandini–Heeger divisive normalization and **CLS 85/15 Out-of-Fold Hierarchical 3-Factor Local PC** (`solve_hierarchical_local_pc`, canonical `homeo = 0.05`, Empirical-Bayes $\tau_{\text{EB}} = 25$, Dale's Law $W_{r,0:6} \in [0,8], W_{r,6} \in [-8,0]$). *Clarification*: on frozen 7-channel OOF features, $(1 - p^+) f^+ - \sum p^- f^-$ equals the exact analytical linear softmax log-likelihood gradient; HPR eliminates end-to-end backpropagation through graph encoders, not all first-order linear weight updates.

```mermaid
flowchart TB
    subgraph S1["1. CA3 Episodic Memory (ca3_memory.py)"]
        CA3_MEM["O(1) Episodic Store + GPU-Parallel CSR Sync<br/>Write 0.68 ms | Cold B=1: 16.7–37.9 ms (1.8M edges)"]
        WRR["Excitatory W_RR+ & Anti-Hebbian W_RR-"]
        CA3_MEM --> WRR
    end

    subgraph S2["2. CA1-EC Dual-Timescale Cognitive Map (ca1_ec_map.py)"]
        SLOW["SLOW TIMESCALE (Tier 2): Spectral Basis Phi_grid + Multi-Scale SR Phi_sr + Optional V_guard"]
        FAST["FAST TIMESCALE (Tier 1): CA1 Role Field Psi_role (Roles-Only Default) + f64 Velocity Ops T_r"]
        PROBE["QR Single-SpMM Monitor (No Large SVD, Query-Label-Free)<br/>Default: Delta R_DK > tau_DK | Optional Guard: (base_gap > 1e-3) & (ritz_gap <= 1e-7)"]
        SLOW --> FAST
        SLOW -. "QR([V, V_guard])" .-> PROBE
        PROBE -. "Trigger => Tier-2 Consolidate (Cortex Frozen)" .-> SLOW
        PROBE -. "Stable => Tier-1 Fast Roles-Only (Keep Basis)" .-> FAST
    end

    subgraph S3["3. PFC-BG SWR Planner (pfc_bg_ripple.py)"]
        ALG["Binary Semigroup Algebra C(r1, r2 -> r3) (Prop. 2)"]
        SWR["Offline Phi_sr Map-Guided SWR (Prop. 3) & Static Depth-2 GPU Serving"]
        ALG --> SWR
    end

    subgraph S4["4. Neocortex CLS 3-Factor PC (pc_cortex.py)"]
        CH["7 Divisive-Normalized Channels + Dale's Law & Empirical Bayes (homeo=0.05)"]
        AUDIT["Native Inhibitory Contradiction Audit"]
        CH --> AUDIT
    end

    CA3_MEM --> SLOW
    CA3_MEM --> FAST
    CA3_MEM --> ALG
    CA3_MEM --> SWR
    CA3_MEM -. "Live P'_lazy" .-> PROBE
    SLOW -. "Offline Phi_sr (0 Query Diffusion)" .-> SWR
    WRR --> CH
    SWR --> CH
    SLOW --> CH
    FAST --> CH
```

---

## 3. Counterexample-Hardened Formal Theory

### Theorem 1 (Exact Ritz-Separated Davis–Kahan Subspace Bound & Fixed-Basis Algebraic Invariance)

**Setup.** Let $G_0 = (V, E_0)$ have symmetric normalized adjacency $S_0 = D_0^{-1/2} A_0 D_0^{-1/2} \in \mathbb{R}^{N\times N}$ with ordered eigenvalues $\lambda_1 \ge \dots \ge \lambda_d > \lambda_{d+1} \ge \dots \ge \lambda_N$, eigengap $\delta_d = \lambda_d - \lambda_{d+1} > 0$, and exact top-$d$ orthonormal eigenbasis $U_d \in \mathbb{R}^{N\times d}$. After valid insertions and active-edge deletions yielding $G' = (V, E')$ and $S' = S_0 + \Delta S$, let $U_d'$ be the top-$d$ orthonormal eigenbasis of $S'$ with eigenvalues $\lambda_1' \ge \dots \ge \lambda_N'$. Define $H \triangleq U_d^\top S' U_d$, $R \triangleq (I_N - U_d U_d^\top) S' U_d = S' U_d - U_d H$, the normalized invariant-subspace residual $R_{\text{DK}}(S', U_d) \triangleq \frac{1}{\sqrt{d}}\|R\|_F$, and the **true Ritz-to-tail spectral separation**
$$\tilde{\delta}_d \triangleq \lambda_{\min}(H) - \lambda'_{d+1}.$$

**Claims.**
1. *(Exact-Arithmetic Fixed-Basis Sherman–Morrison Invariance)* For any valid sequence of insertions and active-edge deletions on fixed $\Phi_{\text{grid}}$ with ridge $\lambda > 0$, $X_r^\top X_r + \lambda I_d \succ 0$ holds at every step, and the rank-1 Sherman–Morrison velocity operator satisfies in exact arithmetic:
   $$\hat{T}_r^{\text{SM}} = (X_r^\top X_r + \lambda I_d)^{-1} X_r^\top Y_r = T_r^{\text{ridge}}(\Phi_{\text{grid}}), \qquad \|\hat{T}_r^{\text{SM}} - T_r^{\text{ridge}}(\Phi_{\text{grid}})\|_F = 0.$$
2. *(Main Subspace Bound Under Condition A)* Whenever **Condition (A)** $\tilde{\delta}_d > 0$ holds, the optimal orthogonal alignment error between $U_d$ and $U_d'$ obeys (Davis & Kahan, 1970; Yu, Wang & Samworth, *Biometrika* 2015, Lemma 1 & Thm. 2):
   $$\min_{Q \in O(d)} \|U_d' - U_d Q\|_F \;\le\; \sqrt{2}\,\|\sin\Theta(U_d', U_d)\|_F \;\le\; \frac{\sqrt{2 d}\, R_{\text{DK}}(S', U_d)}{\tilde{\delta}_d}.$$
   Moreover, for multi-scale Successor Representation $\Phi_{\text{sr}}(S) = \sum_{k=1}^K \omega_k (I - \gamma_k S)^{-1}$ ($0 < \gamma_k < 1$, $\|S\|_2 \le 1$),
   $$\|\Phi_{\text{sr}}(S') - \Phi_{\text{sr}}(S_0)\|_2 \;\le\; \left(\sum_{k=1}^K \frac{\omega_k \gamma_k}{(1 - \gamma_k)^2}\right)\|\Delta S\|_2.$$

**Corollary 1.1 (Half-Gap Sufficient Condition — Condition B).** Whenever **Condition (B)** $\|\Delta S\|_2 < \delta_d / 2$ holds, Weyl's inequality yields $\lambda_{\min}(H) \ge \lambda_d - \|\Delta S\|_2$ and $\lambda'_{d+1} \le \lambda_{d+1} + \|\Delta S\|_2$, guaranteeing $\tilde{\delta}_d \ge \delta_d - 2\|\Delta S\|_2 > 0$ (hence Condition A holds automatically) and
$$\min_{Q \in O(d)} \|U_d' - U_d Q\|_F \;\le\; \frac{\sqrt{2 d}\, R_{\text{DK}}(S', U_d)}{\delta_d - 2\|\Delta S\|_2}.$$
*(Why $\|\Delta S\|_2 < \delta_d$ alone fails)*: On the 4-node 1-regular Hadamard graph $S_0 = S(0.50, 0.30, 0.20) \to S_1 = S(0.38, 0.42, 0.20)$ ($d=2$), $\delta_2 = 0.40$ and $\|\Delta S\|_2 = 0.24 \in (\delta_2/2, \delta_2)$: eigenvalues 2 and 3 cross while $U_2$ remains invariant, giving $R_{\text{DK}} = 0$ (`1.53e-16`) yet $\|\sin\Theta(U_2', U_2)\|_F = 1.0000$. Condition (B) $\|\Delta S\|_2 < \delta_d/2$ rules out this crossing strictly (verified with `0/500` violations in §5.1).

**Proposition 1.2 (Exact Scope of the Guard-Band Rayleigh–Ritz Statistic & $60^\circ$-Rotation Counterexample).** Let $V_{\text{guard}} \in \mathbb{R}^{N \times g}$ have orthonormal columns strictly orthogonal to $U_d$ ($U_d^\top V_{\text{guard}} = 0$), and define $\hat{\delta}_{\text{Ritz}} \triangleq \lambda_{\min}(U_d^\top S' U_d) - \lambda_{\max}(V_{\text{guard}}^\top S' V_{\text{guard}})$.
1. *(General Perturbations — Strict Non-Optimality Warning, NOT $\tilde{\delta}_d \le 0$)*: Observing $\hat{\delta}_{\text{Ritz}} < 0$ proves there exists a unit vector $v \in \operatorname{span}(V_{\text{guard}}) \perp U_d$ whose Rayleigh quotient $v^\top S' v$ strictly exceeds $\min_{u\in U_d, \|u\|=1} u^\top S' u$; therefore **$U_d$ cannot be an exact top-$d$ invariant eigenspace of $S'$**. However, $\hat{\delta}_{\text{Ritz}} < 0$ does **not** imply $\lambda_{\max}(V_{\text{guard}}^\top S' V_{\text{guard}}) \le \lambda'_{d+1}$ or $\tilde{\delta}_d \le 0$ in general, because $V_{\text{guard}} \perp U_d$ does not imply $V_{\text{guard}} \perp U_d'$.
   - *Explicit Counterexample ($60^\circ$ Rotation & 6-Node Regular Bipartite Graph)*: For $S_0 = \operatorname{diag}(0.3, 0.1)$, $U = e_1$, $V_g = e_2$, and $S' = R(60^\circ) S_0 R(60^\circ)^\top = \begin{pmatrix} 0.15 & 0.086603 \\ 0.086603 & 0.25 \end{pmatrix}$, we obtain $\hat{\delta}_{\text{Ritz}} = 0.15 - 0.25 = -0.10 < 0$ while the true Ritz-to-tail separation is strictly positive: $\tilde{\delta}_1 = 0.15 - 0.10 = +0.05 > 0$ (with $R_{\text{DK}} = 0.0866$, $\sin\Theta = 0.8660$, confirming $U$ is indeed non-optimal). Embedding $S_0, S'$ orthogonally to $\mathbf{1}/\sqrt{3}$ via $P = q_0 q_0^\top + Q S Q^\top$ and bipartite lift $A = \begin{pmatrix} 0 & P \\ P & 0 \end{pmatrix}$ yields a valid loopless 6-node 1-regular graph ($d=2$) with the exact same values ($\hat{\delta}_{\text{Ritz}} = -0.10$, $\tilde{\delta}_2 = +0.05 > 0$; numerically verified in §5.1).
2. *(Special Case — Zero-Residual Invariant Subspace)*: If $R_{\text{DK}}(S', U_d) = 0$ (i.e., $S' U_d \subseteq \operatorname{span}(U_d)$, as in the 4-node Hadamard swap), then $S'$ is block-diagonal across $U_d \oplus U_d^\perp$, so $\lambda_{\max}(V_{\text{guard}}^\top S' V_{\text{guard}}) \le \lambda_{\max}(S'|_{U_d^\perp})$ and $\hat{\delta}_{\text{Ritz}} \le 0$ **does** certify loss of strict top-$d$ spectral separation ($\tilde{\delta}_d \le 0$). $\square$

> **Theory-to-Implementation Scope Caveat**: Theorem 1 bounds **exact spectral subspace and resolvent perturbation**; it does **not** yield an analytical MRR upper bound. In production `CA1ECPredictiveMap`, $\Phi_{\text{grid}}$ is computed via randomized SVD, truncated to rank $d$, row-$L_2$-normalized for cosine velocity scoring, and monitored via QR-orthonormalized single-SpMM $\Delta R_{\text{DK}}$ (default) plus optional guard-band check active only when `base_gap > 1e-3`.

---

### Proposition 2 (Closed-Semigroup Compositional Induction & Involutive Reversal Symmetry)

**Setup.** Let $(\mathcal{S}, \otimes)$ be a finite associative relation composition semigroup with observable relation alphabet $\mathcal{R}_0 \subseteq \mathcal{S}$ ($|\mathcal{R}_0| = K$). Suppose $\mathcal{R}_0$ is closed under $\otimes$ and **every reachable composition pair $(a, b) \in \mathcal{R}_0 \times \mathcal{R}_0$** (in particular, all $a, b \in \mathcal{R}_0$) satisfies $\arg\max_{r \in \mathcal{R}_0} \mathcal{C}(a, b, r) = a \otimes b$ in HPR's binary table $\mathcal{C}$. *(Storage note: the deterministic composition map $\mathcal{R}_0 \times \mathcal{R}_0 \to \mathcal{R}_0$ has $O(K^2)$ entries; storing full dense output distributions requires $O(K^3)$, or $O(c K^2)$ for top-$c$ sparse pruning.)*

**Claims.**
1. *(Arbitrary-Depth Induction on Observed Paths)* By strong induction on path length $L \ge 2$, for any observed path with relation sequence $(r_1, \dots, r_L) \in \mathcal{R}_0^L$ and any valid binary parenthesization tree $\mathcal{T}$, recursive composition via $\mathcal{C}$ recovers $r_1 \otimes \dots \otimes r_L$ exactly.
2. *(Non-Closed Graded Algebra & Involutive Reversal Symmetry)* If $\mathcal{R}_0$ is not closed under $\otimes$, any cut $(L_1, L_2)$ whose prefix $r_1 \otimes \dots \otimes r_{L_1} \notin \mathcal{R}_0$ exits the representable alphabet and *may* yield low midpoint confidence or ambiguous projection onto $\mathcal{R}_0$. If $(\mathcal{S}, \otimes, (\cdot)^{-1})$ additionally forms an **involutive semigroup** satisfying $(x \otimes y)^{-1} = y^{-1} \otimes x^{-1}$ with $\mathcal{R}_0^{-1} = \mathcal{R}_0$, then global edge reversal bijectively exchanges valid left-associative and right-associative fold corridors. $\square$

---

### Proposition 3 (Deterministic $k$-Regular Ball Growth & Global-Beam Map-Guided Intersection)

**Setup.** Let $G = (V, E)$ be a $k$-regular graph ($k \ge 3$) and let $(h, t)$ be query endpoints at exact graph distance $d_G(h, t) = L$, with $r \triangleq \lfloor L/2 \rfloor$.

**Claims.**
1. *(Deterministic Ball Volume — Tree-Like Girth vs. Periodic Torus)* If the girth of $G$ strictly exceeds $2r$ (zero neighborhood collisions within radius $r$ around $h$ or $t$), then each exact radius-$r$ ball contains $|B_r| = 1 + k \sum_{i=0}^{r-1} (k-1)^i = \Theta((k-1)^{\lfloor L/2 \rfloor})$ distinct vertices. By contrast, a finite $D$-dimensional torus $(\mathbb{Z}_m)^D$ has **polynomial** ball volume $|B_r| \le (2r+1)^D$ (hence our $8^4$ torus experiment in §5.5A evaluates degree-regular, shortcut-free topological guidance rather than instantiating an exponential tree lower bound). *(We intentionally omit probabilistic blind-search hitting bounds without a specified random graph/port-permutation model.)*
2. *(Deterministic Linear-Budget Convergence Under Global Beam-Level Monotonicity)* Suppose an offline precomputed cognitive map $\Phi_{\text{sr}} \in \mathbb{R}^{N\times d}$ (incurring **0 query-time diffusion edges**) satisfies **global beam-level monotonicity** along a shared geodesic $(v_0^*, \dots, v_L^*)$ between $h = v_0^*$ and $t = v_L^*$: at every forward step $j < \lceil L/2 \rceil$, $v_{j+1}^*$ ranks strictly within the global top-$b$ priorities of the entire forward frontier expansion $\bigcup_{u\in\mathcal{F}_j}\mathcal{N}(u)$, and symmetrically $v_{L-j-1}^*$ ranks strictly within the global top-$b$ priorities of the reverse frontier expansion. Then Map-Guided Bidirectional SWR with beam $b \ge 1$ expands at most $2b\lceil L/2\rceil = O(bL)$ vertices and is guaranteed to intersect at $v_{\lfloor L/2 \rfloor}^*$. The observed accuracy drop at $L \ge 8$ on $(\mathbb{Z}_8)^4$ is reported strictly as an **empirical rank-128 spectral-resolution limitation**. $\square$

---

## 4. Experimental Results

### 4.1 Verification of Theorem 1, Corollary 1.1, Proposition 1.2 & QR Single-SpMM Audit (`Colab A100`, [`hpr_bench_dual_timescale_final.json`](../NSR/Results/hpr_bench_dual_timescale_final.json) Part 1 & [`hpr_bench_dual_timescale.json`](../NSR/Results/hpr_bench_dual_timescale.json) Part 1)

| Verification Test | Condition Tested | $R_{\text{DK}}$ | True $\|\sin\Theta\|_F$ | Guard $\hat{\delta}_{\text{Ritz}}$ | True $\tilde{\delta}_d$ | Outcome |
|---|---|---:|---:|---:|---:|---|
| **Hadamard 4-Node (`raw_S` / `lazy`)** | Old $\|\Delta S\|_2 < \delta_d$ holds; fixed $<\delta_d/2$ fails | `1.53e-16` / `2.89e-16` | `1.0000` | **`-0.0800` / `-0.0400`** | `< 0` | **Invariant-subspace swap caught (Prop. 1.2.2)** |
| **500 Random Perturbations ($\|\Delta S\|_2 < \delta_d/2$)** | Tests **Theorem 1 & Cor. 1.1 residual bounds** *(not guard)* | — | — | — | `> 0` (500/500) | **`0/500` violations (`max ratio 0.6747 / 0.6226`) `[PASS]`** |
| **60°-Rotation Counterexample (`2×2` & `6-Node Bipartite`)** | Tests **Prop. 1.2.1** (general rotation) | `0.0866` | `0.8660` | **`-0.1000`** | **`+0.0500 > 0`** | **Confirms $\hat{\delta}_{\text{Ritz}} < 0 \not\Rightarrow \tilde{\delta}_d \le 0$; confirms $U_d$ non-optimal** |
| **QR Single-SpMM Non-Orthonormal Basis Audit (`KINSHIP`)** | Corrupted `‖VᵀV − I‖_max = 6.928` (`15` zeroed rows + scaling) | — | — | — | — | **`guard_orth_max_err = 5.00e-8` `[PASS]`** |

**Part 1C Equal-Edge Structural Response (`hpr_bench_dual_timescale.json`)**: Controlling exact added edges ($|\Delta E_{\text{periph}}| \equiv |\Delta E_{\text{hub}}|$) and preserving unclipped signed MRR refresh gains: on `WN18RR`, peripheral edges induce `1.87×–2.47×` larger $\Delta R_{\text{DK}}$ across `+2%/+5%/+10%` (`0.0179/0.0419/0.0642` vs `0.0082/0.0170/0.0342`), while signed MRR refresh gains are `+0.00257 vs +0.00338` (`+2%`), `+0.00473 vs +0.00482` (`+5%`), and `+0.01493 vs +0.00479` (`+10%`). On `FB15K-237`, peripheral $\Delta R_{\text{DK}}$ is `0.0132 / 0.0175 / 0.0228` vs hub `0.0000 / 0.0001 / 0.0021` (`10.7×–154×` on the two non-zero hub points; `0.0` denominator at `2%` hub excluded from ratios), with near-zero single-step refresh gains (`-0.0017` to `+0.0007`). **Honest conclusion**: Part 1C proves $\Delta R_{\text{DK}}$ responds strongly to structural location at fixed edge count, without claiming $\Delta R_{\text{DK}}$ is a monotonic single-step MRR-gain predictor.

---

### 4.2 Flagship Benchmark: 5-Seed Fair 9-Policy Roles-Only Tier-1 Attribution, Counterfactual Deletion & Equal-Edge/Degree-Matched 6-Wave Streams (`Colab A100`, [`hpr_bench_dual_timescale_final.json`](../NSR/Results/hpr_bench_dual_timescale_final.json) Parts 2 & 3)

#### A. Fair 9-Policy 8-Wave Heterogeneous Streaming Attribution (`5 Seeds` on `FB15K-237` & `WN18RR`, `3 Seeds` on `KINSHIP`)
**Exact Protocol (Code-Matched)**: Initial $t=0$ graph holds **`55%`** of entities (`45%` arrive over 8 waves `L-L-S-L-L-S-L-S`), deleting **`0.3%`** of $t=0$ edges on light waves and **`1.2%`** on shock waves. Thresholds $\tau_{\text{DK}}, \tau_{\text{ec}}, \tau_{\text{deg}}$ are set by **event-supervised threshold calibration on an independent random wave schedule (`seed=100`) over the training graph, with query-label-free online deployment** (zero test labels touched). Strict online evaluation masks unarrived entities AND builds the **complete arrived truth filter `known_active_full`** from all active support edges plus all arrived `valid | test` truths *before* sampling up to `800` queries. Snapshots live strictly in **CPU RAM** for isolated peak VRAM measurement; policy execution order is rotated across seeds after explicit GPU warmup; `roles_periodic_matched` uses exact duplicate-free integer spacing. Utility: $U_{\text{avg}} = 0.5\,\text{New} + 0.5\,\text{OldAvg} - 0.02\,(T_{\text{A+E}} / T_{\text{always}})$.

| Dataset & Policy (Complete Arrived-Truth Strict Online Ranking) | Mean New (`± std`) | Final Old | **All-Wave Mean Old** | **H-Mean (`Final / AllOld`)** | Adapt (`Speedup`) / `A+E` (`s`) | Trig (`/8`, `r/g/b`, `F1`) | **$U_{\text{avg}}$** | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FB15K-237`** (`5 Seeds [42..46]`, $\tau_{\text{DK}}=.02813$) | | | | | | | | |
| `fast_both_fixed_basis` *(Stale-basis velocity ref)* | `0.3506 ± 0.0091` | **`0.2962`** | **`0.3490`** | `.3203 / .3492` | `9.32 (1.04×) / 17.86` | `0.0` (`0/0/0`, `.00`) | `0.3296` | `1.65 G` |
| `roles_never` (`0/8`) | `0.3358 ± 0.0098` | `0.3260` | `0.3623` | `.3303 / .3481` | `1.79 (5.44×) / 8.34` | `0.0` (`0/0/0`, `.00`) | `0.3396` | `1.65 G` |
| `roles_always` (`8/8`) | `0.3421 ± 0.0121` | `0.3610` | `0.3810` | `.3507 / .3600` | `9.73 (1.00×) / 17.67` | `8.0` (`0/0/0`, `.55`) | `0.3416` | `1.67 G` |
| `roles_periodic_matched` | `0.3444 ± 0.0121` | `0.3610` | `0.3754` | `.3520 / .3588` | `4.98 (1.95×) / 13.16` | `3.2` (`0/0/0`, `.44`) | `0.3450` | `1.67 G` |
| `roles_random_matched` | `0.3410 ± 0.0067` | `0.3487` | `0.3718` | `.3442 / .3553` | `9.19 (1.06×) / 16.44` | `3.2` (`0/0/0`, `.32`) | `0.3378` | `1.66 G` |
| `roles_endpoint_degree` | `0.3430 ± 0.0148` | `0.3468` | `0.3706` | `.3442 / .3558` | `3.14 (3.10×) / 10.97` | `1.4` (`0/0/0`, `.50`) | `0.3444` | `1.66 G` |
| **`roles_edge_count`** *(Ties DK on var-size stream)* | **`0.3500 ± 0.0123`** | **`0.3610`** | **`0.3810`** | **`.3548 / .3643`** | **`4.97 (1.96×) / 14.07`** | `3.0` (`0/0/0`, `1.00`) | **`0.3496`** | `1.67 G` |
| **`roles_dk_residual_only` (Recommended Default)** | **`0.3496 ± 0.0118`** | **`0.3610`** | **`0.3810`** | **`.3547 / .3642`** | **`5.08 (1.91×) / 14.11`** | **`3.2` (`16/0/0`, `.97`)** | **`0.3494`** | `1.67 G` |
| `roles_dk_residual_plus_guard` | `0.3496 ± 0.0118` | `0.3610` | `0.3810` | `.3547 / .3642` | `8.33 (1.17×) / 15.65`* | `3.2` (`15/0/1`, `.97`) | `0.3476` | `1.67 G` |
| **`WN18RR`** (`5 Seeds [42..46]`, $\tau_{\text{DK}}=.05847$) | | | | | | | | |
| `fast_both_fixed_basis` | `0.3170 ± 0.0182` | `0.4243` | `0.4206` | `.3622 / .3610` | `0.85 (2.18×) / 3.82` | `0.0` (`0/0/0`, `.00`) | `0.3529` | `0.37 G` |
| `roles_never` *(Best U on low-drift WN)* | `0.3152 ± 0.0181` | **`0.4299`** | **`0.4225`** | **`.3631`** `/ .3605` | `0.62 (3.01×) / 3.58` | `0.0` (`0/0/0`, `.00`) | **`0.3539`** | `0.37 G` |
| `roles_always` | `0.3155 ± 0.0178` | `0.4218` | `0.4182` | `.3605 / .3592` | `1.86 (1.00×) / 4.81` | `8.0` (`0/0/0`, `.55`) | `0.3468` | `0.48 G` |
| `roles_periodic_matched` / `roles_random_matched` | `.3167 / .3159` | `.4218 / .4236` | `.4189 / .4189` | `.3612/.3601` / `.3614/.3596` | `1.08 / 1.09` (`4.03`) | `3.0` (`0/0/0`, `.33`) | `.3510 / .3506` | `0.49 G` |
| `roles_endpoint_degree` | `0.3176 ± 0.0182` | `0.4218` | `0.4187` | `.3619 / .3607` | `1.11 (1.67×) / 4.05` | `3.2` (`0/0/0`, `.97`) | `0.3513` | `0.49 G` |
| **`roles_edge_count`** | **`0.3181 ± 0.0185`** | `0.4218` | `0.4187` | `.3622 /` **`.3611`** | **`0.94 (1.98×) / 3.87`** | `3.0` (`0/0/0`, `1.00`) | `0.3523` | `0.49 G` |
| **`roles_dk_residual_only`** / **`+guard`** | **`0.3181 ± 0.0185`** | `0.4218` | `0.4187` | `.3622 /` **`.3611`** | `1.25 / 1.19` (`4.19 / 4.13`) | **`3.0` (`15/0/0`, `1.00`)** | `.3510 / .3512` | `0.49 G` |
| **`KINSHIP`** (`3 Seeds [42..44]`, $N=104$, $\tau_{\text{DK}}=.01581$) | | | | | | | | |
| `fast_both_fixed_basis` / `roles_never` | `.8390 / .8384` | `.7152 / .7194` | `.7838 / .7858` | `.7719/.8102` / `.7741/.8110` | `0.41 / 0.14` (`1.60/1.33`) | `0.0` (`0/0/0`, `.00`) | `.7928 / .7967` | `0.07 G` |
| `roles_always` | `0.8286 ± 0.0243` | `0.7439` | `0.7973` | `.7836 / .8123` | `0.53 (1.00×) / 1.72` | `8.0` (`0/0/0`, `.55`) | `0.7930` | `0.07 G` |
| **`roles_dk_residual_only`** *(Beats `+guard`!)* | **`0.8335 ± 0.0207`** | **`0.7439`** | `0.7967` | **`.7859 / .8144`** | `0.35 (1.53×) / 1.54` | **`3.3` (`10/0/0`, `.95`)** | `0.7972` | `0.07 G` |
| `roles_dk_residual_plus_guard` *(Guard over-fires)* | `0.8309 ± 0.0239` | `0.7439` | `0.7973` | `.7846 / .8134` | `0.45 (1.18×) / 1.65` | `5.3` (`6/8/2`, `.74`) | `0.7950` | `0.07 G` |
| **`roles_edge_count`** | `0.8332 ± 0.0211` | `0.7439` | `0.7965` | `.7857 / .8142` | `0.29 (1.81×) / 1.48` | `3.0` (`0/0/0`, `1.00`) | **`0.7976`** | `0.07 G` |

*\*Note on FB15K-237 wall-clock jitter: `roles_dk_residual_plus_guard` and `roles_random_matched` absorbed two brief shared-GPU allocation stalls (`CUDACachingAllocator` warnings) during seed 45–46 when another GPU job peaked at 37.6 GB; `roles_dk_residual_only` (`5.08 s`) and `roles_edge_count` (`4.97 s`) reflect uncontended adaptation times.*

#### B. Exact 5-Seed Paired $t_4$ Confidence Intervals (`roles_dk_residual_only` vs. Baselines, `hpr_bench_dual_timescale_final.json`)
| Dataset & Paired Comparison (`dk_residual_only − baseline`) | $\Delta$ New MRR `[95% CI]` | $\Delta$ Mean Old (All Waves) `[95% CI]` | $\Delta H_{\text{all-waves}}$ `[95% CI]` | $\Delta$ Adapt Sec `[95% CI]` |
|---|---|---|---|---|
| **FB15K-237** vs `roles_always` | **`+0.00755 [+0.00445, +0.01066]`*** | `+0.00001 [-0.00229, +0.00232]` | **`+0.00415 [+0.00169, +0.00662]`*** | **`-4.647 [-5.569, -3.724]`*** |
| **FB15K-237** vs `roles_periodic_matched` | `+0.00519 [-0.00222, +0.01260]` | `+0.00566 [-0.00004, +0.01136]` | **`+0.00533 [+0.00011, +0.01055]`*** | `+0.104 [-0.504, +0.713]` |
| **FB15K-237** vs `roles_random_matched` | `+0.00868 [-0.00072, +0.01807]` | **`+0.00918 [+0.00592, +0.01244]`*** | **`+0.00883 [+0.00285, +0.01482]`*** | `-4.107 [-15.62, +7.41]` |
| **FB15K-237** vs `roles_endpoint_degree` | `+0.00669 [-0.00479, +0.01816]` | `+0.01043 [-0.00147, +0.02233]` | `+0.00835 [-0.00271, +0.01941]` | `+1.943 [-0.090, +3.975]` |
| **FB15K-237** vs `roles_never` | **`+0.01389 [+0.00722, +0.02055]`*** | **`+0.01870 [+0.01477, +0.02263]`*** | **`+0.01607 [+0.01178, +0.02036]`*** | `+3.295 [+2.704, +3.887]`* |
| **FB15K-237** vs `fast_both_fixed_basis` | `-0.00094 [-0.00622, +0.00434]` | **`+0.03203 [+0.02789, +0.03616]`*** | **`+0.01493 [+0.01142, +0.01844]`*** | **`-4.236 [-5.245, -3.227]`*** |
| **FB15K-237** vs `roles_edge_count` *(Tie)* | `-0.00032 [-0.00117, +0.00054]` | `+0.00002 [-0.00004, +0.00008]` | `-0.00015 [-0.00056, +0.00026]` | `+0.112 [-0.596, +0.820]` |
| **WN18RR** vs `roles_always` | **`+0.00261 [+0.00010, +0.00513]`*** | `+0.00050 [-0.00030, +0.00131]` | **`+0.00190 [+0.00023, +0.00356]`*** | **`-0.618 [-1.032, -0.205]`*** |
| **WN18RR** vs `roles_random_matched` | **`+0.00225 [+0.00074, +0.00377]`*** | `-0.00018 [-0.00202, +0.00167]` | **`+0.00141 [+0.00079, +0.00204]`*** | `+0.158 [-0.154, +0.471]` |
| **WN18RR** vs `roles_never` *(Low-drift graph)* | `+0.00294 [-0.00070, +0.00658]` | **`-0.00380 [-0.00545, -0.00215]`*** | `+0.00057 [-0.00217, +0.00331]` | `+0.626 [+0.347, +0.905]`* |

*Asterisk (`*`) indicates the 5-seed paired $t_4$ 95% confidence interval excludes zero.*

#### C. Exact Paired Counterfactual Deletion Causality (Same Pre-Wave-3 Snapshot: $M_{\text{add+del}} - M_{\text{add-only}}$)
Isolating pure deletion effects from concurrent wave insertions and basis updates (up to `256` deleted edges/seed, `100%` CA3 set removal verified on every seed):
- **`WN18RR` (5 seeds)**: **`mean causal ΔRR = -0.1219`** (`[-0.1257, -0.1343, -0.1211, -0.1420, -0.0862]`, `5/5` seeds strictly negative) — proving genuine causal predictive retraction on sparse graphs.
- **`FB15K-237` (5 seeds)**: **`mean causal ΔRR = -0.0068`** (`[-0.0056, +0.0045, -0.0060, -0.0105, -0.0163]`, `4/5` seeds negative) — smaller causal drop because dense multi-hop paths and frozen cortical rules partially re-derive deleted edges.
- **`KINSHIP` (3 seeds)**: **`mean causal ΔRR = +0.0107`** (`[0.0, +0.0167, +0.0153]`) — transparently demonstrating that on tiny ultra-dense graphs ($N=104$), CA3 removes the exact fact (`100%` set hygiene) without erasing multi-hop structural derivability or frozen cortical rules (we explicitly do **not** claim machine unlearning or parameter-level erasure!).

#### D. 6-Wave Equal-Edge-Count (`3A`) & Degree-Matched Spectral-Bridge (`3B`) Fixed-Entity Replay (`WN18RR`, Exact `4,000` Edges/Wave, 3 Permuted Orderings)
*Protocol Clarity*: These two 6-wave benchmarks run **fixed-entity replay** on `WN18RR` (reporting **both** `known_all` full-graph filtering and `known_cur_support` support-only filtering; explicitly distinct from the 8-wave arrived-entity protocol above), using Roles-Only Tier-1 and counterbalanced policy ordering across 3 permuted orderings (`[F,T,F,T,F,T]`, `[T,F,F,T,T,F]`, `[F,F,T,T,F,T]`):

| 6-Wave Policy (`WN18RR`, Exact `4,000` Edges/Wave, 3 Orderings) | **3A (Peripheral vs Hub)**: `MRR_all (sup)` | **3A Artificial Event `F1`** | **3A Adapt (`s`)** | **3B (Degree-Matched Spectral Bridge)**: `MRR_all (sup)` | **3B Event `F1`** | **3B Adapt (`s`)** |
|---|---:|---:|---:|---:|---:|---:|
| `no_refresh` (`0/6`) | `0.3665 (.3475)` | `0.000` | `0.60 s` | `0.3672 (.3476)` | `0.000` | `0.42 s` |
| `always_6of6` (`6/6`) | `0.3745 (.3552)` | `0.667` | `1.31 s` | `0.3721 (.3517)` | `0.667` | `1.51 s` |
| `edge_count_every_8000` | `0.3733 (.3545)` | `0.667` | `0.81 s` | `0.3713 (.3512)` | `0.667` | `0.91 s` |
| `endpoint_degree` | `0.3715 (.3527)` | `0.667` | `0.70 s` | `0.3718 (.3520)` | `0.552` | `0.97 s` |
| `deg_norm_edge_mass` | `0.3723 (.3532)` | **`1.000`** *(Deg labels!)* | `0.84 s` | `0.3706 (.3502)` | **`0.222`** *(Collapses!)* | `0.90 s` |
| `random_matched` | `0.3723 (.3531)` | `0.413` | `0.89 s` | `0.3705 (.3502)` | `0.333` | `0.84 s` |
| **`dk_residual_only`** (`r=10, g=0, b=0`) | `0.3730 (.3539)` | `0.841` | `1.09 s` | `0.3713 (.3512)` | `0.667` | `1.03 s` |
| **`dk_residual_plus_guard`** (`r=10, g=0, b=0`) | `0.3730 (.3539)` | `0.841` | `1.13 s` | `0.3713 (.3512)` | `0.667` | `1.12 s` |

**Honest Interpretation of 3A & 3B (Zero Cherry-Picking)**:
- Separating artificial event classification (`F1`) from downstream MRR reveals a crisp, honest picture: in **3A**, because the peripheral/hub event labels are degree-defined, cheap `deg_norm_edge_mass` achieves `F1 = 1.000` (`dk = 0.841`), and all selective triggers land within `±0.0018` MRR of each other (`0.3715–0.3733`, with `dk` significantly beating `no_refresh` by `+0.00644 [+0.00030, +0.01258]`).
- In **3B**, matching BOTH edge count (`4,000`) and endpoint-degree quantiles collapses `deg_norm_edge_mass` (`F1 = 0.222`; calibration `1.029–1.040` vs `1.031–1.037`) and degrades `endpoint_degree` (`F1 = 0.552`), whereas $\Delta R_{\text{DK}}$ still shows clean calibration separation (`0.023–0.032` vs `0.038–0.052`) and ties `edge_count` on live MRR (`0.3713`, `F1 = 0.667`) because cumulative drift across two 4,000-edge waves triggers at `[2, 4, 6]` across all three orderings. Thus, across Parts 2 & 3, **the dominant, statistically robust gain comes from dual-timescale separation (`Roles-Only Tier-1` + intermittent `Tier-2` consolidation)**, while $\Delta R_{\text{DK}}$ provides a principled spectral monitor that stays competitive with cheap volume/degree heuristics across heterogeneous regimes where individual heuristics fail (`endpoint_degree` fails on `FB` Part 2; `deg_norm_edge_mass` fails on `3B`).

---

### 4.3 Auxiliary Benchmark: Standard Fully-Inductive GraIL Splits (Dual A\*Net & ULTRA Protocols + `G2Only`, [`hpr_bench_inductive_grail.json`](../NSR/Results/hpr_bench_inductive_grail.json))

Protocol: Official `kkteru/grail` **strictly pinned and asserted at commit `2a3dffa719518e7e6250e355a2fb37cd932de91e`** (in `bench_inductive_grail.py`). Models fit strictly on $G_1$ (`g1_train`) and evaluate on disjoint inference graph $G_2$ (which provides **observed relation-typed support edges** `g2_support`; `HPR-ZS` runs `ca1_ec.fit(compute_velocity_ops=False)` on $G_2$ while freezing cortical rules/weights from $G_1$). Official `WN18RR_v3` has `entity_overlap = 8`; HPR indexes $G_1$ and $G_2$ in disjoint ID spaces.

| Method (`G1 → G2` unless noted) | Protocol | `FB v1` | `FB v2` | `FB v3` | `FB v4` | `WN v1` | `WN v2` | `WN v3`* | `WN v4` | Same-A100 `FB` Total (`adapt+full rank`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *GraIL / RED-GNN (Lit.†)* | Test-only mid | `.279/.369` | `.276/.469` | `.251/.445` | `.227/.442` | `.627/.701` | `.625/.690` | `.323/.427` | `.553/.651` | *Diff. HW (no ratio)* |
| *NBFNet / A\*Net (Lit.†)* | Test-only mid | `.422/.457` | `.514/.510` | `.476/.476` | `.453/.466` | `.741/.727` | `.704/.704` | `.452/.441` | `.641/.661` | *Diff. HW (no ratio)* |
| **`NSR-Fair` (Direct A100)** | Test-only mid | `0.0634` | `0.0919` | `0.0852` | `0.0855` | `0.0477` | `0.0311` | `0.0078` | `0.0311` | `0.92 / 4.78 / 9.45 / 10.19 s` |
| **`AnyBURL-23-1x` (20s, A100)** | Test-only mid | `0.3651` | `0.4738` | `0.4397` | `0.4114` | `0.6876` | `0.6869` | `0.3940` | `0.6293` | `0.9 / 1.7 / 2.6 / 4.1 s` *(+23.8s learn)* |
| **`HPR-ZS` (Ours, A100)** | Test-only mid | `0.4645` | `0.4996` | `0.4628` | `0.4357` | `0.6891` | `0.6755` | `0.3354` | `0.6192` | `0.14 / 1.05 / 1.48 / 3.19 s` |
| **`HPR-Remap` (Ours, A100)** | Test-only mid | **`0.4734`** | **`0.5234`** | **`0.4894`** | **`0.4700`** | `0.6903` | `0.6718` | `0.3638` | `0.6168` | **`1.18 / 1.92 / 2.68 / 2.41 s`** |
| *Diagnostic: `HPR-G2Only` (Refit on $G_2$)* | Test-only mid | *`0.4990`* | *`0.5335`* | *`0.5044`* | *`0.4796`* | *`0.6848`* | *`0.6633`* | *`0.3904`* | *`0.6167`* | *`2.68 / 4.12 / 5.96 / 8.49 s`* *(2.1×–3.5× slower)* |
| *ULTRA 0-shot (ICLR '24, Table 10)‡* | Merged pess. | **`0.498`** | **`0.512`** | **`0.491`** | **`0.486`** | `0.648` | `0.663` | **`0.376`** | `0.611` | *Pretrained 3-KG foundation* |
| **`HPR-Remap` (ULTRA Protocol)** | Merged pess. | `0.4845` | `0.5110` | `0.4809` | `0.4697` | **`0.6871`** | **`0.6753`** | `0.3510` | **`0.6287`** | **`1.18–2.68 s` (FB) / `0.17–1.21 s` (WN)** |

*Footnotes*: `†` Literature point estimates from A\*Net (NeurIPS 2023, Table 5); `‡` ULTRA (ICLR 2024, Table 10). No cross-hardware speedups or cross-paper significance tests are inferred. *Transfer attribution*: `HPR-Remap` outperforms `G2Only` on 3/4 `WN18RR` splits at `3.1×–3.4×` lower total time, whereas `G2Only` scores higher on `FB15K-237 v1..v4` and `WN18RR v3` at `2.1×–3.5×` higher compute—showing `FB` accuracy derives largely from HPR's fast target-graph structural learning rather than pure $G_1\to G_2$ transfer.

---

### 4.4 Auxiliary Benchmark: Canonical `homeo = 0.05` OOF Fusion (`Colab A100`, [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json) Part A)

Both production `HPRModel.fit()` and `bench_ccf_a_rigor.py` invoke the exact same shared solver (`extract_oof_feature_tensors` + `solve_hierarchical_local_pc`, `homeo = 0.05`, KINSHIP production parity verified `max_diff = 1.79e-6 [PASS]`; parity check executed on KINSHIP only, `null` on other 3 KGs). All rankers train on identical 85/15 OOF tensors (`8` hard + `48` uniform negatives); head-clustered paired bootstrap 95% CIs (`clustered = true`, $B=4{,}000$) with bootstrap-based two-sided $p$-values:

| Dataset (`n_oof` identical) | Fixed Prior | Global Linear (Adam) | `Per-Rel Adam` (Plain L2) | `Per-Rel Adam` (Hier L2) | **HPR 3-Factor PC** (`Dale + EB`, `homeo=0.05`) | **$\Delta$ vs `Per-Rel Hier-Adam` `[95% CI]`** *(bootstrap $p$)* |
|---|---:|---:|---:|---:|---:|---|
| **`KINSHIP`** (`2,564`) | `0.8233` | `0.8701` | `0.8660` | **`0.8713`** | `0.8697` (`T=.8817, M=.8455`) | `-0.0016 [-0.0038, +0.0004]` (`p=0.1255`, *n.s.*) |
| **`WN18RR`** (`9,876`) | `0.4357` | `0.4418` | `0.4349` | `0.4354` | **`0.4517`** (`T=.4652, M=.4502`) | **`+0.0163 [+0.0124, +0.0202]`** (`p=0.0005`) |
| **`FB15K-237`** (`16,470`) | `0.2767` | `0.2802` | `0.2469` | `0.2842` | **`0.2884`** (`T=.3848, M=.4251`) | **`+0.0042 [+0.0030, +0.0053]`** (`p=0.0005`) |
| **`YAGO3-10`** (`15,252`) | `0.4594` | **`0.5004`** | `0.4858` | `0.4889` | `0.4963` (**`T=.6393, M=.4510`**) | **`+0.0074 [+0.0039, +0.0109]`** (`p=0.0005`) |

*Honest Attribution*: HPR outperforms the implemented `Per-Rel Hier-Adam` on 3/4 KGs (and `Fixed Prior` on 4/4), reflecting the combined inductive bias of Dale's Law sign constraints, Empirical-Bayes shrinkage $\tau_{\text{EB}}=25$, and update schedule rather than proving local 3-factor dynamics universally outperform gradient optimization. On `YAGO3-10`, unconstrained `Global Linear` edges HPR by `+0.0041` on Bidir Mean via Head MRR (`0.3666` vs `0.3534`), while HPR leads Tail (`0.6393`) and Macro-Rel MRR (`0.4510`).

---

### 4.5 Auxiliary Benchmarks: 8-Regular 4D-Torus Budgeted Relational Reasoning, Real-KG Serving & AnyBURL Parity

- **8-Regular 4D-Torus Budgeted Relational Reasoning Accuracy (`Colab A100`, 3 Seeds = `600` Queries, [`hpr_bench_exp1a_torus_v2.json`](../NSR/Results/hpr_bench_exp1a_torus_v2.json))**:
  - *Task Definition*: Evaluates **node-budgeted relational answer accuracy** (predicting the true composed relation $r_{\text{true}}$; returned trajectories `_tr` are **not** audited for shortest-path proof validity, so we deliberately do **not** call this metric "path recovery").
  - *Baselines*: Using relation labels on the support graph, `offline_group_coord_labeled` achieves `100.0%` (`6.8–7.9 ms` precomp, `0.0005 ms/q`), unconstrained unweighted BiBFS achieves `100.0%` (`148.9` nodes, `0.297 ms/q`), `GreedyMaxDeg` collapses to `0.33 ± 0.29%`, and `Continuous-Map-Only` gets `10.17 ± 2.84%`.
  - *Matched `cut_mode` Means (0 query-time diffusion; note `map_sr` used `early_stop_conf=0.80` vs `0.0` for blind, and the JSON's `sig_map_vs_blind` compared `map_fwd` vs `blind_bal` with `clustered=false`)*:
    - `b=2` (`cap=22`): `Blind-Bal = LowDeg = HighDeg = 22.50 ± 2.18%` vs **`Map-Bal = 48.50 ± 1.00%`** (`+26.00 pp`, `L=4/6`: `100.0% / 94.0%`, `L=8/10`: `0.0%`); `Blind-Fwd = 5.00 ± 1.50%` vs **`Map-Fwd = 47.83 ± 0.29%`** (`+42.83 pp`); `Post-Hoc = 30.00%`; `Budgeted BiBFS = 26.83%` (`0.043 ms/q`).
    - `b=4` (`cap=42`): `Blind-Bal = 35.33%` vs **`Map-Bal = 48.83%`** (`+13.50 pp`); `Blind-Fwd = 7.00%` vs **`Map-Fwd = 50.33%`** (`+43.33 pp`).
    - `b=8` (`cap=82`): `Blind-Bal = 47.83%` vs **`Map-Bal = 51.83%`** (`+4.00 pp`); `Blind-Fwd = 9.83%` vs **`Map-Fwd = 55.50%`** (`+45.67 pp`).
    - Fixed node budgets do **not** imply wall-clock speedup over compiled unweighted BiBFS (`0.043–0.297 ms/q` vs Python-dict SWR `1.25–6.81 ms/q`).
- **Real-KG Full 7-Channel Evaluation & Static Depth-2 Ablation (`Colab A100`, [`hpr_bench_map_guided_swr.json`](../NSR/Results/hpr_bench_map_guided_swr.json))**: Map-guided beam search improves budgeted ripple-only search (`WN b=4 +0.0031, p=0.0020`; `FB b=8 +0.0070, p=0.0045`), but on **full 7-channel HPR** shows no statistically significant difference vs `blind_b4` (`p ≥ 0.70`) and trails unbounded GPU sparse expansion (`15.46–17.33 ms/batch`). Static Depth-2 ablation (`skip_depth3=True`) cuts A100 batch latency `1.79×–1.94×` (`FB 17.33 → 8.92 ms`, `WN 15.46 → 8.02 ms`, `YAGO 16.52 → 9.25 ms`) with point-estimate MRR `0.3946` vs `0.3950` (`FB`, `p=0.733`), `0.4690` vs `0.4690` (`WN`, `p=0.960`), and `0.6298` vs `0.6298` (`YAGO`, `p=0.997`, no significant difference detected).
- **5-Split Partial Inductive CIs (`Seeds 42..46`, [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json) Part B)**: `KINSHIP` `0.8658 ± 0.0073` (`97.00%` of Oracle `0.8927`), `WN18RR` `0.4940 ± 0.0082` (`96.96%` of Oracle `0.5095`), `FB15K-237` `0.3513 ± 0.0232` (`93.35%` of Oracle `0.3772`).
- **End-to-End `AnyBURL-23-1x` (`Colab A100`, [`hpr_bench_anyburl.json`](../NSR/Results/hpr_bench_anyburl.json))**: On Inductive `FB15K-237` (`7,669` q), `HPR (proj+eval)` scores `0.2804` Mean / `0.3737` Tail in `6.423 s` vs `AnyBURL-60s apply` `0.2726 / 0.3498` in `40.60 s` (`+0.0079` Mean `p=0.0135`, `+0.0239` Tail `p=0.0005`, `6.32×` faster); on Inductive `KINSHIP`, `0.8436` (`0.260 s`) vs `AB-10s` `0.6409` (`9.66 s`). On `WN18RR` (`0.4723` ind / `0.4516` trans) and Transductive `FB15K-237` (`0.2884`), `AnyBURL-60s` (`0.5196 / 0.5169 / 0.3204`) outperforms HPR (`p=0.0005`). *(These single-split inductive results do not substitute for full 8-wave streaming external baselines.)*
- **7-KG Streaming Serving, 8-KG Breadth, Contradiction Audit & Coupled Local Dynamics (`L4`/`T4`)**: Full-test 8-tensor GPU-incremental parity across all `1,074` KINSHIP test queries (`diff_1hop = 0.00e+00`, `diff_ripple = 7.63e-6`); write median `0.675–0.686 ms`, cold post-write `B=1` GPU query `16.7–37.9 ms` (`Hetionet 1.80M` edges: `20.1 ms`), warm `B=64` batch `0.24–0.33 ms/q`; beats Pure Dynamic NSR on 7/8 KGs (`NATIONS` $N=14$: `0.7776` vs `0.8177`); wins contradiction audit AUROC on 6/6 settings (`0.6647–0.9045`); `HPRFaithfulDynamics` verifies Oja + `FORCE-RLS` local realizability (`diff = 2.27e-13`), with `HPRModel` as the flagship production engine.

---

## 5. Radical Honesty: Explicit Scope Boundaries & Negative/Neutral Findings

1. **Cheap Triggers vs. Spectral Residual ($\Delta R_{\text{DK}}$)**: On variable-size 8-wave streams (§4.2A), `roles_edge_count` statistically ties `roles_dk_residual_only` (`FB` $\Delta H_{\text{avg}} = -0.00015$ `[-0.00056, +0.00026]`); on equal-edge degree-partitioned replay (`3A`), `deg_norm_edge_mass` achieves `F1 = 1.000` (`dk = 0.841`); on degree-matched spectral bridges (`3B`), `deg_norm_edge_mass` collapses (`F1 = 0.222`) while `dk` ties `edge_count` (`F1 = 0.667, MRR = 0.3713`). Meanwhile, `guard_only` fired `0/40` waves on `WN18RR` and `FB15K-237` and degraded F1 on tiny `KINSHIP` (`0.95 → 0.74`). Thus our strongest proven claim is **dual-timescale architectural separation (`Roles-Only Tier-1` + selective `Tier-2` consolidation)**, with $\Delta R_{\text{DK}}$ as a principled, theory-motivated monitor rather than claiming universal superiority over every cheap trigger.
2. **Heterogeneous Graph Behavior & Counterfactual Retraction**: On low-drift `WN18RR`, zero-consolidation `roles_never` achieves the highest utility `U_avg = 0.3539` (showing sparse hierarchies tolerate longer fixed-basis horizons). Pure causal deletion (`M_add+del − M_add_only`) drops deleted-edge RR strongly on sparse `WN18RR` (`-0.1219`, 5/5 seeds) and modestly on `FB15K-237` (`-0.0068`), but is `+0.0107` on ultra-dense `KINSHIP` ($N=104$) where redundant multi-hop paths still derive retracted facts (no claim of machine unlearning).
3. **Timing & Evaluation Scope**: `adapt_plus_eval_sec` (`A+E`) measures streaming adaptation plus benchmark evaluation runtime (excluding $t=0$ fit and seed-100 calibration; not unconditional end-to-end system speedup), and `roles_dk_residual_plus_guard` / `roles_random_matched` experienced shared-GPU contention during two `FB15K-237` seeds. 6-wave replay (`3A/3B`) uses fixed-entity replay (`known_all` and `known_cur_support`) distinct from 8-wave arrived-entity filtering.
4. **Auxiliary Boundaries**: On GraIL `FB v1..v4`, `G2Only` refitting beats $G_1$-transferred `HPR-Remap` at `2.1×–3.5×` higher compute; deep 6-layer GNNs and `AnyBURL` still lead on sparse `WN18RR`; 4D-Torus scores relational answer accuracy without trajectory proof auditing, lags unweighted BiBFS in wall time, and degrades empirically at $L \ge 8$; real-KG map guidance is neutral in Full 7-channel HPR; local 3-factor PC computes exact analytical linear softmax gradients on frozen 7-channel features (eliminating end-to-end graph-encoder backprop, not all linear gradients).

---

## 6. Reproducibility & File Index

All code and untouched JSON artifacts reside in [`NSR/hpr/`](../NSR/hpr/) and [`NSR/Results/`](../NSR/Results/):
- **Core Modules**: [`config.py`](../NSR/hpr/config.py), [`ca3_memory.py`](../NSR/hpr/ca3_memory.py), [`ca1_ec_map.py`](../NSR/hpr/ca1_ec_map.py), [`pfc_bg_ripple.py`](../NSR/hpr/pfc_bg_ripple.py), [`pc_cortex.py`](../NSR/hpr/pc_cortex.py), [`model.py`](../NSR/hpr/model.py), [`faithful_dynamics.py`](../NSR/hpr/faithful_dynamics.py)
- **Benchmark Suites**: [`bench_dual_timescale_final.py`](../NSR/hpr/bench_dual_timescale_final.py), [`bench_dual_timescale_streaming.py`](../NSR/hpr/bench_dual_timescale_streaming.py), [`bench_dual_timescale_addon.py`](../NSR/hpr/bench_dual_timescale_addon.py), [`bench_inductive_grail.py`](../NSR/hpr/bench_inductive_grail.py), [`bench_ccf_a_rigor.py`](../NSR/hpr/bench_ccf_a_rigor.py), [`bench_map_guided_swr.py`](../NSR/hpr/bench_map_guided_swr.py), [`bench_anyburl.py`](../NSR/hpr/bench_anyburl.py), [`bench_streaming_inductive.py`](../NSR/hpr/bench_streaming_inductive.py), [`bench_streaming_detour.py`](../NSR/hpr/bench_streaming_detour.py), [`verify_hpr.py`](../NSR/hpr/verify_hpr.py), [`bench_long_horizon.py`](../NSR/hpr/bench_long_horizon.py), [`bench_standard_kgs.py`](../NSR/hpr/bench_standard_kgs.py), [`verify_faithful_dynamics.py`](../NSR/hpr/verify_faithful_dynamics.py)
- **Interactive Dashboard**: [`docs/figures/hpr_coupled_dynamics_diagram.html`](figures/hpr_coupled_dynamics_diagram.html)
- **Untouched Verified Result JSONs**: [`hpr_bench_dual_timescale_final.json`](../NSR/Results/hpr_bench_dual_timescale_final.json), [`hpr_bench_dual_timescale.json`](../NSR/Results/hpr_bench_dual_timescale.json), [`hpr_bench_dual_timescale_addon.json`](../NSR/Results/hpr_bench_dual_timescale_addon.json), [`hpr_bench_inductive_grail.json`](../NSR/Results/hpr_bench_inductive_grail.json), [`hpr_bench_ccf_a_rigor.json`](../NSR/Results/hpr_bench_ccf_a_rigor.json), [`hpr_bench_exp1a_torus_v2.json`](../NSR/Results/hpr_bench_exp1a_torus_v2.json), [`hpr_bench_anyburl.json`](../NSR/Results/hpr_bench_anyburl.json), [`hpr_bench_map_guided_swr.json`](../NSR/Results/hpr_bench_map_guided_swr.json), [`hpr_bench_streaming_inductive.json`](../NSR/Results/hpr_bench_streaming_inductive.json), [`hpr_bench_streaming_detour.json`](../NSR/Results/hpr_bench_streaming_detour.json), [`hpr_verify.json`](../NSR/Results/hpr_verify.json), [`hpr_bench_long_horizon.json`](../NSR/Results/hpr_bench_long_horizon.json), [`hpr_bench_bidir_and_audit.json`](../NSR/Results/hpr_bench_bidir_and_audit.json), [`hpr_faithful_dynamics_verify.json`](../NSR/Results/hpr_faithful_dynamics_verify.json)
- **Preserved Pre-Audit v1 Snapshot**: Git tag `archive/hpr-v1-1d1fc24` (`1d1fc24`)
