"""Contract and trace-audit tests for Main 3 vNext Stage A3:
Dual-target boundary-binned Beta calibration & arrival-stream random 9B pairing.
"""

from __future__ import annotations

import json
from dataclasses import replace

from eval.loaders import load_custom_bundle
from eval.metrics import evaluate as eval_outcome
from system.contracts import QueryContract
from system.layer3.valuation import EscalationBin, PairedEscalationVOI
from system.layer3.vnext import (
    BinnedBetaEstimator,
    OnlineBinnedBetaPolicy,
    VNextGroupPolicy,
    fit_dual_target_binned_beta,
)
from system.runner import audit_trace, run


def _make_dual_target_synthetic_bundle(
    *,
    n_items: int = 80,
    gold_positives: set[int] | None = None,
    low_raw_neg: float = 0.62,
    ref9b_pos_on_neg_rate_mod: int = 0,
    invalid_9b_cids: set[str] | None = None,
):
    """Build synthetic 2-tier (`tdec_0p8b`, `tdec_9b`) bundle to test calibration regimes:
    - True gold positives (`gold_positives`) have `p_0.8B = 0.90`, `p_9B = 0.92`.
    - True gold negatives have `p_0.8B = low_raw_neg` (overconfident uncalibrated raw score in boundary bin 4)
      and `p_9B = 0.80` when `i % ref9b_pos_on_neg_rate_mod == 0` (if `mod > 0`) else `0.08`.
    """
    pos_set = {2, 11, 25, 41} if gold_positives is None else set(gold_positives)
    inv_9b = set() if invalid_9b_cids is None else set(invalid_9b_cids)
    candidates = [
        {
            "candidate_id": f"c{i:03d}",
            "label": 1 if i in pos_set else 0,
            "bm25": float(n_items - i),
        }
        for i in range(n_items)
    ]
    s0_rows = []
    for i in range(n_items):
        cid = f"c{i:03d}"
        is_pos = i in pos_set
        p_lo = 0.90 if is_pos else low_raw_neg
        ref_fp = (not is_pos) and ref9b_pos_on_neg_rate_mod > 0 and (i % ref9b_pos_on_neg_rate_mod == 0)
        p_hi = 0.92 if is_pos else (0.80 if ref_fp else 0.08)
        s0_rows.append(
            {
                "tier": "tdec_0p8b",
                "task_id": "syn_a3",
                "candidate_id": cid,
                "prompt_tokens": 250,
                "prob_true": p_lo,
                "invalid": False,
                "overflow": False,
                "protocol": "p1",
            }
        )
        s0_rows.append(
            {
                "tier": "tdec_9b",
                "task_id": "syn_a3",
                "candidate_id": cid,
                "prompt_tokens": 250,
                "prob_true": p_hi,
                "invalid": cid in inv_9b,
                "overflow": False,
                "protocol": "p1",
            }
        )
    bundle, truth = load_custom_bundle(
        candidates,
        s0_rows,
        [],
        rates={"tdec_0p8b": 40.0, "tdec_9b": 240.0},
        feature_columns=("bm25",),
    )
    re_acts = [
        replace(a, cost=0.02 if a.tier == "tdec_0p8b" else 0.12)
        for a in bundle.actions
    ]
    return replace(bundle, actions=tuple(re_acts)), truth


def _extract_beta_records(outcome) -> dict[str, dict]:
    comp = dict(outcome.components)
    raw = comp.get("binned_beta_records")
    assert raw is not None, "missing binned_beta_records in outcome.components"
    parsed = json.loads(raw)
    return {rec["target_tier"]: rec for rec in parsed}


def test_binned_beta_table_monotonicity_and_dual_target_isolation():
    # Noisy non-monotone empirical counts where 9B has 5x higher positive rate than Gold
    recs = []
    for _ in range(40):
        recs.append((0.15, 0.0, 0.25))
    for _ in range(40):
        recs.append((0.40, 0.10, 0.55))
    # Deliberate dip in raw empirical rate at p_raw=0.58 to verify PAVA smoothing
    for _ in range(20):
        recs.append((0.58, 0.05, 0.45))
    for _ in range(40):
        recs.append((0.88, 0.65, 0.90))

    tbl = fit_dual_target_binned_beta("tdec_0p8b", recs, max_bin_strength=32.0)
    g_means = tbl.offline_gold_means()
    r_means = tbl.offline_ref9b_means()

    # Both offline curves are PAVA-monotone, and Gold remains isolated from 9B's higher positive rate
    assert all(g_means[i] <= g_means[i + 1] + 1e-12 for i in range(len(g_means) - 1))
    assert all(r_means[i] <= r_means[i + 1] + 1e-12 for i in range(len(r_means) - 1))
    assert g_means[3] < 0.20 and r_means[3] > 0.40

    grid = [i / 200.0 for i in range(201)]
    evals = [tbl.evaluate(x) for x in grid]
    assert all(evals[i] < evals[i + 1] for i in range(len(evals) - 1))


def test_indomain_9b_bias_retains_offline_gold_without_corruption():
    """BioDEX-like scenario: Gold prevalence is ~5%, while fixed-protocol 9B says positive on 50%
    of negatives (`ref9b_pos_on_neg_rate_mod=2`). Because offline `ref9b` already recorded that 50% rate,
    online 9B anchors exhibit zero drift (`|z_drift| < 1.96`) and retain the 5% offline Gold calibration!
    """
    bundle, truth = _make_dual_target_synthetic_bundle(
        n_items=240,
        gold_positives={2, 11, 25, 41, 88, 130, 175, 210},
        low_raw_neg=0.60,
        ref9b_pos_on_neg_rate_mod=2,
    )
    # Offline cal records matching the exact same distribution (Gold ~0.04 in bin 4, 9B ~0.50 in bin 4)
    cal_recs_08 = (
        [(0.60, 0.0, 1.0 if i % 2 == 0 else 0.0) for i in range(120)]
        + [(0.90, 1.0, 1.0) for _ in range(12)]
    )
    cal_recs_9b = (
        [(0.08, 0.0, 0.0) for _ in range(60)]
        + [(0.80, 0.0, 1.0) for _ in range(60)]
        + [(0.92, 1.0, 1.0) for _ in range(12)]
    )
    tables = {
        "tdec_0p8b": fit_dual_target_binned_beta("tdec_0p8b", cal_recs_08, max_bin_strength=32.0),
        "tdec_9b": fit_dual_target_binned_beta("tdec_9b", cal_recs_9b, max_bin_strength=32.0),
    }

    base_s0 = VNextGroupPolicy(
        tiers=("tdec_0p8b", "tdec_9b"),
        enable_groups=False,
        escalation_valuer=None,
    )
    pol_a33 = OnlineBinnedBetaPolicy(
        inner=base_s0,
        tables=tables,
        target_tiers=("tdec_0p8b",),
        apply_drift_update=True,
        max_anchor_budget_fraction=0.25,
        seed=20261211,
    )
    est = BinnedBetaEstimator(tables=tables, allow_online_update=True)
    contract = QueryContract(budget=6.40, weights=(1.0, 1.0, 1.0), wave_size=16)

    out = run(contract, pol_a33, bundle, estimator=est)
    rep = audit_trace(out, bundle)
    assert rep.overspend <= 1e-12

    recs = _extract_beta_records(out)
    r08 = recs["tdec_0p8b"]
    assert r08["paid_anchors"] >= 6
    assert abs(r08["z_drift"]) < 1.96
    assert r08["status"] == "retained_offline"
    assert r08["adjusted_gold_means"] == r08["offline_gold_means"]
    # None of the p_raw=0.60 false positives should be admitted via corrupted Gold table
    u_gold = eval_outcome(out, truth).utility
    assert u_gold >= 3.0


def test_cold_start_exact_anchor_pairing_and_positive_pure_calibration_gain():
    """Cold-start shift scenario: `0.8B` outputs `p_raw = 0.62` on negatives, while `9B` knows they are
    negative (`p_9B = 0.08`). Verifies:
    1. `A3.2_probe_reuse_only` and `A3.3_online_beta` draw the EXACT same random 9B anchors (`anchor_ids_by_bin`).
    2. `A3.3_online_beta` detects strong negative drift (`status == 'drift_adjusted'`), sweeps mid-run S0
       probabilities downward, passes `audit_trace`, and achieves strictly higher Gold utility than `A3.2`!
    """
    bundle, truth = _make_dual_target_synthetic_bundle(
        n_items=80,
        low_raw_neg=0.62,
        ref9b_pos_on_neg_rate_mod=0,
    )
    tables = {
        "tdec_0p8b": fit_dual_target_binned_beta("tdec_0p8b", (), cold_start_strength=2.0),
        "tdec_9b": fit_dual_target_binned_beta("tdec_9b", (), cold_start_strength=2.0),
    }
    contract = QueryContract(budget=3.00, weights=(1.0, 1.0, 1.0), wave_size=16)

    def _run_arm(apply_update: bool):
        base = VNextGroupPolicy(
            tiers=("tdec_0p8b", "tdec_9b"),
            enable_groups=False,
            escalation_valuer=None,
        )
        pol = OnlineBinnedBetaPolicy(
            inner=base,
            tables=tables,
            target_tiers=("tdec_0p8b",),
            apply_drift_update=apply_update,
            max_anchor_budget_fraction=0.35,
            seed=20261211,
        )
        est = BinnedBetaEstimator(tables=tables, allow_online_update=apply_update)
        out = run(contract, pol, bundle, estimator=est)
        rep = audit_trace(out, bundle)
        assert rep.overspend <= 1e-12
        return out

    out_a32 = _run_arm(False)
    out_a33 = _run_arm(True)

    rec_32 = _extract_beta_records(out_a32)["tdec_0p8b"]
    rec_33 = _extract_beta_records(out_a33)["tdec_0p8b"]

    assert rec_32["status"] == "probe_reuse_only"
    assert rec_33["status"] == "drift_adjusted"
    assert rec_33["z_drift"] <= -1.96
    # Atomic random pairing invariant: A3.2 and A3.3 draw bit-for-bit identical 9B anchor IDs
    assert rec_32["anchor_ids_by_bin"] == rec_33["anchor_ids_by_bin"]
    assert rec_32["paid_anchors"] == rec_33["paid_anchors"] >= 6

    u32 = eval_outcome(out_a32, truth).utility
    u33 = eval_outcome(out_a33, truth).utility
    # Pure calibration gain U(A3.3) - U(A3.2) is large and strictly positive
    assert u33 - u32 >= 25.0


def test_directed_9b_reviews_isolated_and_invalid_anchor_restored_and_tight_budget_skips():
    """Verifies three safety invariants:
    1. Directed 9B escalations from `inner` increment `directed_9b_reviews` and NEVER enter `paid_anchors`.
    2. An `invalid=True` 9B anchor restores the valid paid `0.8B` S0 decision rather than leaving `invalid`.
    3. Under tight budget where `max_anchor_budget_fraction * B < 6 * c_9b`, 0 deadweight anchors fire.
    """
    inv_cids = {f"c{i:03d}" for i in range(0, 80, 7)}
    bundle, _truth = _make_dual_target_synthetic_bundle(
        n_items=80,
        low_raw_neg=0.62,
        ref9b_pos_on_neg_rate_mod=0,
        invalid_9b_cids=inv_cids,
    )
    tables = {
        "tdec_0p8b": fit_dual_target_binned_beta("tdec_0p8b", (), cold_start_strength=2.0),
        "tdec_9b": fit_dual_target_binned_beta("tdec_9b", (), cold_start_strength=2.0),
    }

    # Give `inner` a profitable `0.8B -> 9B` escalation profile around `[0.50, 0.75)` so directed 9B fires
    esc_bins = (
        EscalationBin(0.0, 0.50, samples=((0.10, 0.08, 0.0),) * 10),
        EscalationBin(0.50, 0.75, samples=((0.62, 0.08, 0.0),) * 20),
        EscalationBin(0.75, 1.00, samples=((0.90, 0.92, 1.0),) * 10),
    )
    esc_voi = PairedEscalationVOI({"tdec_0p8b->tdec_9b": esc_bins})

    # Case A: Tight anchor cap (`0.05 * 2.00 = 0.10 < 6 * 0.12 = 0.72`) -> 0 anchors, directed 9B isolated
    pol_tight = OnlineBinnedBetaPolicy(
        inner=VNextGroupPolicy(
            tiers=("tdec_0p8b", "tdec_9b"),
            enable_groups=False,
            escalation_valuer=esc_voi,
        ),
        tables=tables,
        target_tiers=("tdec_0p8b",),
        apply_drift_update=True,
        max_anchor_budget_fraction=0.05,
        seed=20261211,
    )
    out_tight = run(
        QueryContract(budget=2.00, weights=(1.0, 1.0, 1.0), wave_size=16),
        pol_tight,
        bundle,
        estimator=BinnedBetaEstimator(tables=tables, allow_online_update=True),
    )
    audit_trace(out_tight, bundle)
    rec_tight = _extract_beta_records(out_tight)["tdec_0p8b"]
    assert rec_tight["status"] == "not_started"
    assert rec_tight["paid_anchors"] == 0
    assert rec_tight["observed_9b_positives"] == 0
    assert rec_tight["directed_9b_reviews"] >= 1

    # Case B: Ample budget with some invalid 9B observations -> valid 0.8B decisions restored & audited
    pol_inv = OnlineBinnedBetaPolicy(
        inner=VNextGroupPolicy(
            tiers=("tdec_0p8b", "tdec_9b"),
            enable_groups=False,
            escalation_valuer=None,
        ),
        tables=tables,
        target_tiers=("tdec_0p8b",),
        apply_drift_update=True,
        max_anchor_budget_fraction=0.35,
        seed=20261212,
    )
    out_inv = run(
        QueryContract(budget=3.20, weights=(1.0, 1.0, 1.0), wave_size=16),
        pol_inv,
        bundle,
        estimator=BinnedBetaEstimator(tables=tables, allow_online_update=True),
    )
    audit_trace(out_inv, bundle)
    dec_by_cid = {d.candidate_id: d for d in out_inv.decisions}
    rec_inv = _extract_beta_records(out_inv)["tdec_0p8b"]
    # Any planned anchor whose 9B observation was invalid must have been restored to its valid 0.8B S0 decision
    for cid in inv_cids:
        if dec_by_cid[cid].source != "prior":
            assert dec_by_cid[cid].source == "S0"
            assert dec_by_cid[cid].probability is not None
    assert rec_inv["planned_anchors"] >= 6


def test_a3_prior_builder_rejects_semceb_and_isolates_loto_and_cold_start():
    import pytest

    from experiments.main3.priors import load_config
    from experiments.main3.run_a3 import build_all_a3_priors

    cfg = load_config()
    with pytest.raises(ValueError, match="SemCEB or non-EXT8"):
        build_all_a3_priors(("semceb_Q047",), ("in_domain",), cfg)

    pri = build_all_a3_priors(
        ("enron_pipeline",), ("cold_start",), cfg, cache_path=None
    )["enron_pipeline", "cold_start"]
    assert pri.sources == ()
    assert pri.platt_calibration == ()

