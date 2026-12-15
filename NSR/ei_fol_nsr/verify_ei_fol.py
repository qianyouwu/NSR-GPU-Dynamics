"""Fast unit & mathematical correctness verification suite for EI-NSR and Zero-Shot NSR-FOL.

Run on GPU (e.g. Colab L4):
    python NSR/ei_fol_nsr/verify_ei_fol.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT / "NSR") not in sys.path:
    sys.path.insert(0, str(_ROOT / "NSR"))

from NSR_Dynamic_Scalable import NSRConfig  # noqa: E402
from ei_fol_nsr import EIFOLConfig, EINSRModel, NSRFOLEngine  # noqa: E402
from ei_fol_nsr.betae_loader import ALL_14_TYPES, generate_synthetic_fol_benchmark  # noqa: E402
from ei_fol_nsr.fol_engine import parse_betae_query  # noqa: E402


def _build_synthetic_typed_world(seed: int = 42):
    """Build a controlled typed multi-relational KG testing EVERY E/I mechanism:
      * 2 disjoint entity types: People (0..59) and Cities (60..89)
      * Relations:
          0: parent_of (People -> People, antisymmetric -> mutually exclusive with 0^-1!)
          1: male_parent_of (People -> People, mutually exclusive with female_parent_of=2!)
          2: female_parent_of (People -> People, mutually exclusive with male_parent_of=1!)
          3: sibling_of (People -> People, symmetric)
          4: uncle_or_aunt_of (People -> People; compositional: parent_of^-1 -> sibling_of)
          5: lives_in (People -> Cities)
          6: works_in (People -> Cities)
          7: local_resident_of (People -> Cities; conjunctive: lives_in & works_in => local_resident_of!)
          8: city_connected_to (Cities -> Cities)
    """
    rng = np.random.default_rng(seed)
    N = 90
    M = 9
    triples = set()

    # 15 families of 4 people: (father, mother, child1, child2)
    for f in range(15):
        fa = 4 * f
        mo = 4 * f + 1
        c1 = 4 * f + 2
        c2 = 4 * f + 3
        triples.add((fa, 0, c1)); triples.add((fa, 0, c2))
        triples.add((mo, 0, c1)); triples.add((mo, 0, c2))
        triples.add((fa, 1, c1)); triples.add((fa, 1, c2))
        triples.add((mo, 2, c1)); triples.add((mo, 2, c2))
        triples.add((c1, 3, c2)); triples.add((c2, 3, c1))
        # Link fa with sibling in next family -> uncle_or_aunt_of!
        if f < 14:
            uncle = 4 * (f + 1)
            triples.add((fa, 3, uncle)); triples.add((uncle, 3, fa))
            triples.add((c1, 4, uncle)); triples.add((c2, 4, uncle))

    # People -> Cities: lives_in (5), works_in (6), conjunctive local_resident_of (7)
    for p in range(60):
        c_live = 60 + (p % 30)
        c_work = 60 + ((p + 1) % 30)
        triples.add((p, 5, c_live))
        if p % 2 == 0:
            triples.add((p, 6, c_live))
            triples.add((p, 7, c_live))  # holds iff BOTH lives_in AND works_in!
        else:
            triples.add((p, 6, c_work))

    # City graph
    for c in range(30):
        triples.add((60 + c, 8, 60 + ((c + 1) % 30)))

    all_t = sorted(triples)
    rng.shuffle(all_t)
    # Hold out 15% as test
    n_te = max(20, int(0.15 * len(all_t)))
    test = all_t[:n_te]
    train = all_t[n_te:]
    return N, M, train, test, all_t


def test_ei_core_and_mechanisms() -> dict:
    print("=== Test 1: Synthetic Typed World (Shunting, Conjunctive, Anti-Hebbian, Range Gate, Audit) ===")
    N, M, train, test, all_t = _build_synthetic_typed_world(seed=42)
    nsr_cfg = NSRConfig(C_max_hop=3, C_min_support=3, C_rule_threshold=0.15)
    ei_cfg = EIFOLConfig(conj_min_support=3, conj_min_conf=0.5, excl_min_expected=3.0)
    model = EINSRModel(N, M, nsr_cfg=nsr_cfg, ei_cfg=ei_cfg)
    model.fit(train, seed=42, max_hop=3, verbose=True)

    # Check 1a: Conjunctive rule (lives_in=5 & works_in=6 => local_resident_of=7) discovered!
    conj_for_7 = model.conj_rules_by_rk.get(7)
    assert conj_for_7 is not None, "Expected conjunctive rule for relation 7 (local_resident_of)"
    found_56 = any(
        (int(p) == 5 and int(q) == 6) for p, q in zip(conj_for_7[0].tolist(), conj_for_7[1].tolist())
    )
    assert found_56, f"Expected (5 & 6 => 7), got {conj_for_7}"
    print(f"  [OK] Conjunctive rule (lives_in & works_in => local_resident_of) discovered! (total conj rules={model.n_conj_rules})")

    # Check 1b: Anti-Hebbian mutual exclusion between male_parent_of (1) and female_parent_of (2),
    # and asymmetry between parent_of (0) and parent_of^-1 (0+M=9)!
    w_12 = float(model.W_RR_neg[1, 2])
    w_21 = float(model.W_RR_neg[2, 1])
    w_0_inv0 = float(model.W_RR_neg[0, 0 + M])
    print(f"  [OK] Anti-Hebbian W_RR^-: male_parent-|female_parent={w_12:.3f}/{w_21:.3f}, parent-|parent^-1={w_0_inv0:.3f}")
    assert w_12 > 0.5 and w_21 > 0.5, f"Expected strong mutual exclusion between rels 1 and 2, got {w_12}, {w_21}"
    assert w_0_inv0 > 0.5, f"Expected strong antisymmetry exclusion between 0 and 0^-1, got {w_0_inv0}"

    # Check 1c: Top-down range gating separates Cities (60..89) from People (0..59) for lives_in (5)!
    q_r = torch.full((N,), 5, dtype=torch.int32, device=model.device)
    q_b = torch.arange(N, dtype=torch.int32, device=model.device)
    q_e = torch.arange(N, dtype=torch.int32, device=model.device)
    gates = model._compute_range_gate_gpu(q_b, q_e, q_r, range_lambda=0.8, range_gamma=1.0).cpu().numpy()
    mean_people_gate = float(gates[:60].mean())
    mean_cities_gate = float(gates[60:].mean())
    print(f"  [OK] Range gate for lives_in: Cities={mean_cities_gate:.3f} >> People={mean_people_gate:.3f}")
    assert mean_cities_gate > mean_people_gate + 0.35

    # Check 1d: Contradiction Audit detects realistic ~10% injected contradictions + cross-type noise!
    corrupt_edges = []
    # 3 direct male->female parent contradictions (~12% of rel 1) + 4 reversed parent_of (~8% of rel 0)
    for h, r, t in train:
        if r == 1 and len(corrupt_edges) < 3:
            corrupt_edges.append((h, 2, t))
    n_rev = 0
    for h, r, t in train:
        if r == 0 and n_rev < 4:
            corrupt_edges.append((t, 0, h))
            n_rev += 1
    # Plus 12 cross-type noise edges (person -> person via lives_in)
    for p in range(12):
        corrupt_edges.append((p, 5, (p + 5) % 60))
    poisoned = list(train) + corrupt_edges
    m_audit = EINSRModel(N, M, nsr_cfg=nsr_cfg, ei_cfg=ei_cfg).fit(poisoned, seed=42, max_hop=3)
    res_aud = m_audit.audit_triples_ei(poisoned)
    en = res_aud["anomaly_energy"]
    n_clean = len(train)
    clean_mean = float(en[:n_clean].mean())
    corrupt_mean = float(en[n_clean:].mean())
    # Compute exact AUROC
    pos_scores = en[n_clean:]
    neg_scores = en[:n_clean]
    auroc = float(np.mean(pos_scores[:, None] > neg_scores[None, :]) + 0.5 * np.mean(pos_scores[:, None] == neg_scores[None, :]))
    print(f"  [OK] E/I Audit on poisoned graph: clean_E={clean_mean:.3f}, corrupt_E={corrupt_mean:.3f}, AUROC={auroc:.4f}")
    assert auroc > 0.90, f"Expected AUROC > 0.90 on synthetic contradictions, got {auroc:.4f}"

    # Check 1e: Zero-Shot FOL across all 14 query types + exact sparse vs dense rank check + Proof DAG!
    fol_data = generate_synthetic_fol_benchmark(train, all_t, N, M, max_per_type=40, seed=42)
    eng_obs = NSRFOLEngine(model, use_deductive=False)
    eng_ded = NSRFOLEngine(model, use_deductive=True)
    eval_obs = eng_obs.evaluate_fol_queries(
        fol_data["queries"], fol_data["easy_answers"], fol_data["hard_answers"], verbose=False
    )
    eval_ded = eng_ded.evaluate_fol_queries(
        fol_data["queries"], fol_data["easy_answers"], fol_data["hard_answers"], verbose=True
    )
    print(
        f"  [OK] Synthetic FOL Avg_all MRR: Observed-Only={eval_obs['summary']['Avg_all_MRR']:.2f} "
        f"-> EI-NSR-FOL={eval_ded['summary']['Avg_all_MRR']:.2f}"
    )
    assert eval_ded["summary"]["Avg_all_MRR"] > eval_obs["summary"]["Avg_all_MRR"] + 15.0

    # Verify exact sparse rank vs dense numpy rank on a negation query
    for qt in ("2i", "2in", "pin"):
        if fol_data["queries"][qt]:
            q0 = fol_data["queries"][qt][0]
            ea0 = fol_data["easy_answers"][qt][0]
            ha0 = fol_data["hard_answers"][qt][0]
            w0 = eng_ded.execute_batch([q0])[0]
            mrr_sp, *_ = eng_ded._rank_hard_answers(w0, ea0, ha0)
            # Independent dense reference
            full = np.full(N, w0.floor, dtype=np.float64)
            for ent, sc in w0.scores.items():
                full[ent] = sc
            all_a = ea0 | ha0
            mrr_dn = 0.0
            for a in ha0:
                sa = full[a]
                mask = np.ones(N, dtype=bool)
                for oa in all_a:
                    mask[oa] = False
                vals_other = full[mask]
                rk = 1.0 + np.sum(vals_other > sa) + 0.5 * np.sum(vals_other == sa)
                mrr_dn += 1.0 / rk
            mrr_dn /= len(ha0)
            assert abs(mrr_sp - mrr_dn) < 1e-12, f"Sparse vs dense rank mismatch on {qt}: {mrr_sp} vs {mrr_dn}"
            # Also verify Proof DAG extraction runs cleanly
            proof = eng_ded.explain_fol_query(q0, target_entity=next(iter(ha0)))
            assert proof["proof_dag"] is not None
    print("  [OK] Exact sparse-vs-dense BetaE ranking identity (diff < 1e-12) & Proof DAG extraction passed!")

    return {
        "conj_rules": model.n_conj_rules,
        "excl_pairs": model.n_excl_pairs,
        "w_12": w_12,
        "w_0_inv0": w_0_inv0,
        "range_gate_cities": mean_cities_gate,
        "range_gate_people": mean_people_gate,
        "audit_auroc": auroc,
        "fol_obs_only_mrr": eval_obs["summary"]["Avg_all_MRR"],
        "fol_ei_nsr_mrr": eval_ded["summary"]["Avg_all_MRR"],
    }


def main() -> None:
    t0 = time.perf_counter()
    res = test_ei_core_and_mechanisms()
    print(f"\nALL VERIFICATION CHECKS PASSED in {time.perf_counter() - t0:.2f}s!")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
