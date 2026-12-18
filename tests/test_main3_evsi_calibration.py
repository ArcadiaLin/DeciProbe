"""Unit tests for Bayesian Laplace EVSI active calibration (`system/layer3/evsi_calibration.py`)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
import math

import numpy as np

from eval.loaders import load_external_natural_bundle
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a1 import build_a1_arm, fit_external_s0_priors
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer2.structures import S0_Pointwise
from system.layer3.evsi_calibration import (
    DriftPrior,
    EVSIActiveCalibrationPolicy,
    EVSICalibrationEstimator,
    compute_evsi_batch,
    fit_laplace_posterior,
    mackay_predictive_prob,
    safe_logit,
)
from system.runner import audit_trace, run


def test_mackay_predictive_matches_gauss_hermite():
    # Compare Mackay probit-logistic integral against 21-point Gauss-Hermite quadrature
    xs, ws = np.polynomial.hermite.hermgauss(21)
    ws = ws / math.sqrt(math.pi)
    mu = np.array([0.2, -0.4])
    sigma = np.array([[0.15, 0.03], [0.03, 0.30]])
    for z in (-3.0, -1.0, 0.0, 0.8, 2.5):
        m_eta = (1.0 + mu[0]) * z + mu[1]
        v_eta = sigma[0, 0] * z * z + 2.0 * sigma[0, 1] * z + sigma[1, 1]
        eta_pts = m_eta + math.sqrt(2.0 * v_eta) * xs
        gh_val = float(np.dot(ws, 1.0 / (1.0 + np.exp(-eta_pts))))
        mk_val = float(mackay_predictive_prob(z, mu, sigma, use_posterior_predictive=True))
        assert abs(mk_val - gh_val) < 0.005


def test_multibatch_evsi_resolves_myopic_zero_trap():
    """Demonstrates that `n=1` can yield 0 EVSI while `n=8` yields strictly positive EVSI."""
    # Prior centered below U_bal threshold (p* = 1/3 -> logit = -0.6931):
    # put mean at logit = -1.00 (p ≈ 0.269), moderate intercept variance sigma_b^2 = 0.20.
    # A single anchor cannot move posterior mean past -0.6931, whereas a batch of 8 can!
    mu = np.array([0.0, -0.30])
    sigma = np.array([[1e-4, 0.0], [0.0, 0.20]])
    prior = DriftPrior(mu0=(0.0, -0.30), sigma0=((1e-4, 0.0), (0.0, 0.20)))
    hist_z = np.array([-0.70])  # total eta = -1.00 < -0.6931 -> currently rejected
    hist_w = np.array([1000.0])

    evsi_1 = compute_evsi_batch(
        np.array([-0.70]),
        hist_z,
        hist_w,
        mu,
        sigma,
        prior,
        np.array([]),
        np.array([]),
        (1.0, 1.0, 1.0),
        n_qmc=24,
    )
    evsi_8 = compute_evsi_batch(
        np.full(8, -0.70),
        hist_z,
        hist_w,
        mu,
        sigma,
        prior,
        np.array([]),
        np.array([]),
        (1.0, 1.0, 1.0),
        n_qmc=24,
    )
    assert evsi_1 == 0.0
    assert evsi_8 > 0.0


def test_evsi_nonnegative_and_scales_with_partition_size():
    prior = DriftPrior(mu0=(0.0, 0.0), sigma0=((0.20, 0.0), (0.0, 0.60)))
    mu, sigma = prior.mu_array(), prior.sigma_array()
    hist_z = np.linspace(-2.0, 2.0, 9)
    cand_z = np.array([-0.6, -0.4, -0.2, 0.0])

    e_small = compute_evsi_batch(
        cand_z,
        hist_z,
        np.full(9, 10.0),
        mu,
        sigma,
        prior,
        np.array([]),
        np.array([]),
        (1.0, 1.0, 1.0),
    )
    e_large = compute_evsi_batch(
        cand_z,
        hist_z,
        np.full(9, 100.0),
        mu,
        sigma,
        prior,
        np.array([]),
        np.array([]),
        (1.0, 1.0, 1.0),
    )
    assert e_small > 0.0
    assert math.isclose(e_large / e_small, 10.0, rel_tol=1e-6)


def test_laplace_posterior_moves_toward_positive_shift():
    prior = DriftPrior(mu0=(0.0, 0.0), sigma0=((0.25, 0.0), (0.0, 1.0)))
    z = np.full(20, -1.0)
    y = np.ones(20)
    mu, sigma = fit_laplace_posterior(z, y, prior)
    # Must shift intercept upward and shrink variance relative to prior
    assert mu[1] > 0.8
    assert sigma[1, 1] < prior.sigma0[1][1]


def test_end_to_end_t2_to_t5_and_zero_unobserved_leakage_on_enron():
    cfg = load_config()
    surf = HardwareCostSurface.load()
    tid = "enron_entity"
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    fc = feature_costs_for_task(cfg, tid)
    bundle, truth = load_external_natural_bundle(
        tid,
        split="test",
        cost_mode="hardware_surface",
        surface=surf,
        feature_costs=fc,
        include_groups=False,
    )
    # Cold-start bundle (remove Platt calibration so raw 0.8B shows real shift vs 9B)
    b_cold = dc_replace(bundle, calibration=())
    c08 = sum(a.cost for a in b_cold.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    s0_p = fit_external_s0_priors(tid, cfg, cost_mode="hardware_surface", surface=surf, weights=weights)

    # Build external 9B oracle lookup from bundle
    s0_c = S0_Pointwise()
    obs_map = {o.key: o for o in b_cold.observations}
    a9_by_cid = {a.members[0]: a for a in b_cold.actions if a.kind == "S0" and a.tier == "tdec_9b"}

    def oracle_9b(cid: str) -> tuple[float, float]:
        a9 = a9_by_cid[cid]
        o9 = obs_map[a9.key]
        y = 1.0 if float(s0_c.decode((o9,))) >= 0.5 else 0.0
        return y, float(a9.cost)

    prior = DriftPrior(mu0=(0.0, 0.0), sigma0=((0.25, 0.0), (0.0, 0.80)))
    contract = QueryContract(budget=0.60 * c08, limit=None, weights=weights, wave_size=32, allow_prior=False)

    summaries = {}
    for mode in ("T2_map_unif", "T2.5_bayes_unif", "T3_evsi_part", "T4_evsi_part_stratum", "T5_evsi_adaptive_n"):
        sel, kw = build_a1_arm("vnext_s0_only", tid, len(b_cold.candidates), s0_p, cfg, limit=None, seed=20261211)
        inner_vnext = dc_replace(sel.inner, incremental_index=True)
        rec: dict = {}
        evsi_pol = EVSIActiveCalibrationPolicy(
            inner=inner_vnext,
            mode=mode,
            prior=prior,
            tune_oracle=oracle_9b,
            tune_budget_calls=16,
            seed=20261211,
            summary_sink=rec,
        )
        pol = dc_replace(sel, inner=evsi_pol)
        kw["estimator"] = EVSICalibrationEstimator(
            target_tier="tdec_0p8b",
            use_posterior_predictive=(mode != "T2_map_unif"),
        )
        out = run(contract, pol, b_cold, **kw)
        audit_trace(out, b_cold)
        assert out.cost <= contract.budget + 1e-6
        assert rec["tune_calls_spent"] <= 16
        assert rec["tune_calls_spent"] > 0
        summaries[mode] = (out, rec)

    # Strict zero-leakage check: corrupt ALL unvisited 0.8B observations from T5's run
    # and verify T5 produces bit-for-bit identical anchor selection & cost!
    out_t5, sum_t5 = summaries["T5_evsi_adaptive_n"]
    paid_keys = {a.key for w in out_t5.traces for a in w.dispatched}
    corrupted_obs = tuple(
        dc_replace(o, probabilities=(0.99, 0.01))
        if (o.key not in paid_keys and o.key.startswith("tdec_0p8b:"))
        else o
        for o in b_cold.observations
    )
    b_corrupt = dc_replace(b_cold, observations=corrupted_obs)
    sel2, kw2 = build_a1_arm("vnext_s0_only", tid, len(b_corrupt.candidates), s0_p, cfg, limit=None, seed=20261211)
    rec2: dict = {}
    pol2 = dc_replace(
        sel2,
        inner=EVSIActiveCalibrationPolicy(
            inner=dc_replace(sel2.inner, incremental_index=True),
            mode="T5_evsi_adaptive_n",
            prior=prior,
            tune_oracle=oracle_9b,
            tune_budget_calls=16,
            seed=20261211,
            summary_sink=rec2,
        ),
    )
    kw2["estimator"] = EVSICalibrationEstimator(target_tier="tdec_0p8b", use_posterior_predictive=True)
    out_c = run(contract, pol2, b_corrupt, **kw2)
    audit_trace(out_c, b_corrupt)
    assert out_c.returned == out_t5.returned
    assert rec2["anchor_records"] == sum_t5["anchor_records"]
