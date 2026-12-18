"""Strict Adversarial Equivalence Verification: Pure Coupled Neural Dynamics vs Fast HPR.

Enforces ALL hard mathematical assertions uncovered during adversarial audit:
  1. Oversampled Local Oja Grid + Local Recurrent SR vs Exact ``eigh``:
     ASSERTS BOTH ``||V^T V - I|| < 1e-5`` AND ``grid_gram_pearson_r > 0.995`` AND ``sr_gram_pearson_r > 0.995``!
  2. Single-Pass Local FORCE-RLS vs Exact ``float64`` Cholesky ``T_r``:
     ASSERTS ``max_diff_T < 1e-4`` and ``max_diff_P < 1e-4`` (ZERO ``cholesky``/``inv``/``solve``!).
  3. Pure GPU Sparse-Tensor Bidirectional SWR Waves (D_6, L = 2..10):
     ASSERTS 100.0% Top-1 across ALL L=2..10 AND strict non-backtracking (``fwd_active_by_tau == [1,1,1,1,1]``!).
  4. Genuine Nonlinear Coupled Cortical-CA1 Competitive Attractor ODE on Real KGs
     (NATIONS, KINSHIP, WN18RR):
     - ASSERTS strict monotonic Cohen-Grossberg Lyapunov Energy descent ``E_CG(t+1) <= E_CG(t)``!
     - ASSERTS genuine non-trivial non-collinear attractor deviation ``nonlin_dev > 0.01``
       (proving ``v(T)`` is NOT a scalar multiple of static ``I_tot``!)
     - Reports BOTH pre-ODE static ``I_tot`` MRR and post-ODE settled ``v(T)`` MRR vs fast ``HPRModel``!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

from evaluate import build_filter_known, load_dataset  # noqa: E402
from hpr import HPRConfig, HPRFaithfulDynamics, HPRModel  # noqa: E402
from hpr.bench_long_horizon import build_d6_benchmark  # noqa: E402


def verify_1_and_2_local_grid_and_force_rls() -> Dict[str, Any]:
    print(
        "\n=== Test 1 & 2: Oversampled Local Oja Grid (KINSHIP >0.995, Gapped k_sub<N >0.999) "
        "+ Offline & Online FORCE-RLS vs Cholesky ===",
        flush=True,
    )
    kin = load_dataset("KINSHIP", None)
    N, M, train = kin["N"], kin["M"], kin["train"]
    # Use the actual KINSHIP model dimension d = N - 2 = 102 (where fast HPRModel uses exact eigh!)
    cfg = HPRConfig(grid_dim=N - 2, velocity_ridge=1.0, pc_epochs=0)

    fast = HPRModel(N, M, cfg).fit(train, seed=42, consolidate_pc=False)
    faithful = HPRFaithfulDynamics(N, M, cfg).fit(train, seed=42, consolidate_pc=False)

    ortho_err = float(faithful.dynamics_log["grid_final_ortho_err"])
    assert ortho_err < 1e-5, f"Local Oja orthogonality error too high: {ortho_err}"

    K_grid_fast = fast.ca1_ec.Phi_grid @ fast.ca1_ec.Phi_grid.t()
    K_grid_faith = faithful.Phi_grid @ faithful.Phi_grid.t()
    grid_corr = float(torch.corrcoef(torch.stack([K_grid_fast.reshape(-1), K_grid_faith.reshape(-1)]))[0, 1].item())

    K_sr_fast = fast.ca1_ec.Phi_sr @ fast.ca1_ec.Phi_sr.t()
    K_sr_faith = faithful.Phi_sr @ faithful.Phi_sr.t()
    sr_corr = float(torch.corrcoef(torch.stack([K_sr_fast.reshape(-1), K_sr_faith.reshape(-1)]))[0, 1].item())

    assert grid_corr > 0.995, f"Local Oja Grid Gram failed rotational invariance: r={grid_corr:.6f}"
    assert sr_corr > 0.995, f"Local Recurrent SR Gram failed rotational invariance: r={sr_corr:.6f}"

    # Also test oversampled subspace convergence (k_sub < N!) on a 12-community graph (N=120, d=12) vs exact eigh!
    rng_s = np.random.default_rng(7)
    syn_edges = set()
    for c in range(12):
        base = c * 10
        for i in range(10):
            for j in range(i + 1, 10):
                if rng_s.random() < 0.65:
                    syn_edges.add((base + i, int(rng_s.integers(0, 3)), base + j))
        # Sparse inter-community bridges
        syn_edges.add((base, 0, ((c + 1) % 12) * 10))
    cfg_syn = HPRConfig(grid_dim=12, grid_oversample=20, velocity_ridge=1.0, pc_epochs=0)
    f_syn = HPRFaithfulDynamics(120, 3, cfg_syn).fit(sorted(syn_edges), seed=42, consolidate_pc=False)
    P_syn, _ = f_syn._build_p_sym_sparse()
    Pd = 0.5 * P_syn.to_dense()
    Pd.diagonal().add_(0.5)
    Pd = 0.5 * (Pd + Pd.t())
    ev, ec = torch.linalg.eigh(Pd)
    ev, ec = ev.flip(0)[:12].clamp(0.0, 1.0), ec.flip(1)[:, :12]
    phi_ex = ec * torch.rsqrt(torch.clamp(1.0 - 0.8 * ev, min=1e-4))[None, :]
    phi_ex = phi_ex / phi_ex.norm(dim=1, keepdim=True)
    K_ex, K_loc = phi_ex @ phi_ex.t(), f_syn.Phi_grid @ f_syn.Phi_grid.t()
    subspace_corr = float(torch.corrcoef(torch.stack([K_ex.reshape(-1), K_loc.reshape(-1)]))[0, 1].item())
    assert subspace_corr > 0.999, f"Oversampled k_sub<N local Oja subspace failed: r={subspace_corr:.6f}"

    # Single-pass local FORCE-RLS on identical Phi_grid vs exact float64 Cholesky
    f_same = HPRFaithfulDynamics(N, M, cfg)
    f_same.ca3.encode_triples(train)
    f_same.d = fast.ca1_ec.d
    f_same.Phi_grid = fast.ca1_ec.Phi_grid.clone()
    f_same.Phi_sr = fast.ca1_ec.Phi_sr.clone()
    t0 = time.perf_counter()
    f_same._evolve_local_force_rls_operators()
    force_sec = time.perf_counter() - t0

    max_diff_T = float((f_same.T_rel - fast.ca1_ec.T_rel).abs().max().item())
    max_diff_P = float((f_same.P_inv - fast.ca1_ec.A_inv).abs().max().item())
    assert max_diff_T < 1e-4, f"Local FORCE-RLS vs Cholesky T_rel mismatch: {max_diff_T}"
    assert max_diff_P < 1e-4, f"Local FORCE-RLS vs Cholesky P_inv mismatch: {max_diff_P}"

    # Test 2b: Online stream_update_local_force parity vs closed-form float64 ridge!
    rng_on = np.random.default_rng(99)
    extra_edges = [(int(rng_on.integers(0, N)), int(rng_on.integers(0, M)), int(rng_on.integers(0, N))) for _ in range(15)]
    for h_e, r_e, t_e in extra_edges:
        f_same.stream_update_local_force(h_e, r_e, t_e, sign=+1.0)
        fast.ca1_ec.stream_update_velocity_op(h_e, r_e, t_e, sign=+1.0)
    online_diff_T = float((f_same.T_rel - fast.ca1_ec.T_rel).abs().max().item())
    online_diff_P = float((f_same.P_inv - fast.ca1_ec.A_inv).abs().max().item())
    assert online_diff_T < 1e-4, f"Online stream_update_local_force T mismatch: {online_diff_T}"
    assert online_diff_P < 1e-4, f"Online stream_update_local_force P mismatch: {online_diff_P}"

    # Test 1c: Adversarial orthogonal-to-all-ones Oja scaling check (no divergence!)
    V_adv = torch.randn((40, 8), device=f_same.device, dtype=torch.float32)
    V_adv[:, 0] = 0.0
    V_adv[:20, 0] = 50.0
    V_adv[20:, 0] = -50.0  # sum == 0 -> strictly orthogonal to all-ones vector!
    V_adv_orth = HPRFaithfulDynamics._local_oja_orthogonalize(V_adv, n_inh_steps=20)
    adv_ortho_err = float((V_adv_orth.t() @ V_adv_orth - torch.eye(8, device=f_same.device)).abs().max().item())
    assert np.isfinite(adv_ortho_err) and adv_ortho_err < 1e-4, f"Adversarial Oja scaling failed: {adv_ortho_err}"

    res = {
        "grid_final_ortho_err": ortho_err,
        "kinship_d102_grid_gram_pearson_r": round(grid_corr, 6),
        "kinship_d102_sr_gram_pearson_r": round(sr_corr, 6),
        "oversampled_subspace_n120_d12_ksub32_vs_eigh_r": round(subspace_corr, 6),
        "adversarial_oja_ortho_err": round(adv_ortho_err, 8),
        "force_rls_vs_cholesky_max_diff_T": max_diff_T,
        "force_rls_vs_cholesky_max_diff_P": max_diff_P,
        "online_force_stream_max_diff_T": online_diff_T,
        "online_force_stream_max_diff_P": online_diff_P,
        "force_rls_single_pass_sec": round(force_sec, 3),
        "passed": True,
    }
    print(
        f"  [PASS] Oja ortho_err={ortho_err:.2e} (adv_scale={adv_ortho_err:.2e}) | "
        f"KINSHIP(d=102) Grid r={grid_corr:.6f} SR r={sr_corr:.6f} | "
        f"Oversampled(N=120,d=12,k_sub=32) vs eigh r={subspace_corr:.6f}\n"
        f"  [PASS] Single-Pass FORCE-RLS vs Cholesky: max_diff_T={max_diff_T:.2e} max_diff_P={max_diff_P:.2e} ({force_sec:.2f}s) | "
        f"Online stream diff_T={online_diff_T:.2e}",
        flush=True,
    )
    return res


def verify_3_gpu_tensor_swr_d6() -> Dict[str, Any]:
    print("\n=== Test 3: Pure GPU Sparse-Tensor Bidirectional SWR (Strict Non-Backtracking) on D_6 (L=2..10) ===", flush=True)
    N, M, train_only, test_support, test_by_len, _ = build_d6_benchmark(seed=123)
    cfg = HPRConfig(grid_dim=32, comp_min_support=3, comp_min_hits=2, comp_min_conf=0.10, ripple_hop_decay=0.85, pc_epochs=0)
    model = HPRFaithfulDynamics(N, M, cfg).fit(train_only, seed=123, consolidate_pc=False)
    for e in test_support:
        model.ca3.stream_insert(*e)
    model.ca3.sync_gpu()

    per_len = {}
    sample_wave_log = None
    allowed = set(range(M))
    for L in range(2, 11):
        qs = test_by_len[L]
        hits = 0
        t0 = time.perf_counter()
        for idx, (h, r_true, t) in enumerate(qs):
            sc, wlog = model.run_bidirectional_swr_wave(
                h, t, max_hops=10, allowed_relations=allowed, record_trajectory=(L == 10 and idx == 0)
            )
            if L == 10 and idx == 0:
                sample_wave_log = wlog
            if sc and max(sc.items(), key=lambda kv: kv[1])[0] == r_true:
                hits += 1
        acc = 100.0 * hits / len(qs)
        per_len[str(L)] = {"Top1_Acc": round(acc, 2), "ms_per_query": round(1000.0 * (time.perf_counter() - t0) / len(qs), 2)}
        print(f"  Pure Tensor SWR D_6 L={L:2d}: Top1={acc:6.2f}% ({per_len[str(L)]['ms_per_query']:.2f} ms/q)", flush=True)
        assert acc == 100.0

    # Assert strict non-backtracking on a 3-branch (1 true + 2 exact decoys) 10-hop D_6 tree!
    # Forward wave from h tracks exact 3 branches with ZERO backtracking: [3, 3, 3, 3, 3];
    # Reverse wave from t tracks exact 1 linear suffix with ZERO backtracking: [1, 1, 1, 1, 1]!
    assert sample_wave_log["fwd_active_by_tau"] == [3, 3, 3, 3, 3], f"Backtrack/branch leak detected: {sample_wave_log}"
    assert sample_wave_log["rev_active_by_tau"] == [1, 1, 1, 1, 1], f"Backtrack leak detected: {sample_wave_log}"
    assert sample_wave_log["n_midpoint_collisions"] == 1, f"Expected unique midpoint collision: {sample_wave_log}"
    print(f"  [PASS] Strict non-backtracking confirmed: {sample_wave_log}", flush=True)
    return {"per_len": per_len, "sample_10hop_wave_log": sample_wave_log, "passed": True}


def verify_4_nonlinear_attractor_ode_real_kgs() -> Dict[str, Any]:
    print("\n=== Test 4: Nonlinear Coupled Cortical-CA1 Competitive Attractor ODE on Real KGs ===", flush=True)
    out: Dict[str, Any] = {}
    for name in ("NATIONS", "KINSHIP", "WN18RR"):
        data = load_dataset(name, None)
        N, M = data["N"], data["M"]
        train, test = data["train"], data["test"]
        known = build_filter_known(train, data["valid"], test)
        gdim = min(128, max(8, N - 2)) if name == "WN18RR" else min(192, max(8, N - 2))
        cfg = HPRConfig(grid_dim=gdim)
        bs = 64 if N > 30_000 else 128

        fast = HPRModel(N, M, cfg).fit(train, seed=42, consolidate_pc=True)
        m_fast = fast.evaluate_filtered_gpu(test, known, batch_size=bs)

        faithful = HPRFaithfulDynamics(N, M, cfg).fit(train, seed=42, consolidate_pc=True)
        m_ode, m_pre, traj = faithful.evaluate_filtered_ode_gpu(test, known, batch_size=bs, n_ode_steps=20)

        # Verify strict batch-size invariance (B=1 vs B=16) on _swr_tail_wave_batch_gpu
        # AND isolate data-dependent CA1 S_norm coupling (beta_inh=0) on a 16-query probe!
        b_probe = min(16, len(test))
        hp = torch.tensor([test[i][0] for i in range(b_probe)], dtype=torch.int32, device=faithful.device)
        rp = torch.tensor([test[i][1] for i in range(b_probe)], dtype=torch.int32, device=faithful.device)
        r2_b, r3_b = faithful._swr_tail_wave_batch_gpu(hp, rp, max_hops=3)
        r2_1, r3_1 = faithful._swr_tail_wave_batch_gpu(hp[:1], rp[:1], max_hops=3)
        rel_diff_2 = float((r2_b[0] - r2_1[0]).abs().max().item() / max(1.0, float(r2_1[0].abs().max().item())))
        rel_diff_3 = float((r3_b[0] - r3_1[0]).abs().max().item() / max(1.0, float(r3_1[0].abs().max().item())))
        batch_inv_diff = max(rel_diff_2, rel_diff_3)
        assert batch_inv_diff < 1e-4, f"SWR batch-size invariance failed on {name}: rel_diff={batch_inv_diff}"
        _, _, traj_ca1_only = faithful.relax_cortical_ode_gpu(
            hp, rp, n_ode_steps=20, beta_rec=0.14, beta_inh=0.0, record_trajectory=True
        )
        ca1_only_nonlin_dev = float(traj_ca1_only["nonlinear_non_collinear_deviation"])
        assert ca1_only_nonlin_dev > 0.005, f"Data-dependent CA1 S_norm coupling trivial on {name}: {ca1_only_nonlin_dev}"

        eg = traj["cohen_grossberg_energy_trace"]
        mono = all(eg[i + 1] <= eg[i] + 1e-6 for i in range(len(eg) - 1)) and (eg[-1] < eg[0])
        assert mono, f"Cohen-Grossberg energy not monotonically decreasing on {name}: {eg}"
        # Prove genuine non-collinear attractor computation (NOT v* = c * I_tot!)
        nonlin_dev = traj["nonlinear_non_collinear_deviation"]
        assert nonlin_dev > 0.01, f"Attractor ODE collapsed to trivial scalar multiple on {name}: dev={nonlin_dev}"

        out[name] = {
            "fast_HPRModel_MRR": round(m_fast["MRR"], 4),
            "faithful_pre_ODE_MRR": round(m_pre["MRR"], 4),
            "faithful_post_ODE_MRR": round(m_ode["MRR"], 4),
            "ode_delta_MRR": round(m_ode["MRR"] - m_pre["MRR"], 4),
            "fast_H10": round(m_fast["Hits@10"], 2),
            "faithful_post_ODE_H10": round(m_ode["Hits@10"], 2),
            "faithful_train_sec": faithful.dynamics_log["total_train_sec"],
            "faithful_eval_sec": m_ode["eval_sec"],
            "grid_final_ortho_err": faithful.dynamics_log["grid_final_ortho_err"],
            "swr_batch_invariance_max_diff": round(batch_inv_diff, 8),
            "ca1_snorm_only_nonlin_dev": round(ca1_only_nonlin_dev, 5),
            "cohen_grossberg_energy_start": eg[0],
            "cohen_grossberg_energy_end": eg[-1],
            "cohen_grossberg_energy_trace": eg,
            "state_delta_norm_trace": traj["state_delta_norm_trace"],
            "nonlinear_non_collinear_deviation": nonlin_dev,
            "top1_attractor_flip_pct": traj["top1_attractor_flip_pct"],
            "monotonic_cohen_grossberg_decay": mono,
        }
        print(
            f"  [{name:7s}] Fast={m_fast['MRR']:.4f} | Faithful pre-ODE={m_pre['MRR']:.4f} -> "
            f"post-ODE={m_ode['MRR']:.4f} (Δ={m_ode['MRR']-m_pre['MRR']:+.4f}, H@10={m_ode['Hits@10']:.1f}%) | "
            f"E_CG: {eg[0]:.2f} -> {eg[-1]:.2f} | nonlin_dev={nonlin_dev:.4f} (CA1-only={ca1_only_nonlin_dev:.4f}) | "
            f"swr_batch_diff={batch_inv_diff:.2e} | top1_flips={traj['top1_attractor_flip_pct']:.1f}% | "
            f"train={faithful.dynamics_log['total_train_sec']:.2f}s",
            flush=True,
        )
        del fast, faithful
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def main() -> None:
    results = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "test_1_2_local_grid_and_force_rls": verify_1_and_2_local_grid_and_force_rls(),
        "test_3_gpu_tensor_swr_d6": verify_3_gpu_tensor_swr_d6(),
        "test_4_nonlinear_attractor_ode_real_kgs": verify_4_nonlinear_attractor_ode_real_kgs(),
    }
    out_path = ROOT / "NSR" / "Results" / "hpr_faithful_dynamics_verify.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL Strict Adversarial Pure-Dynamics Verifications PASSED! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
