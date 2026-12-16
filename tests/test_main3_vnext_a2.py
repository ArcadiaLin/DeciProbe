"""Contract tests for Main 3 vNext Stage A2 (length-aware group routing, pre-screen, and loaders)."""

from __future__ import annotations

import pytest

from eval.loaders import (
    load_controlled_sparse_bundle,
    load_custom_bundle,
    load_selectivity_sweep_bundle,
)
from experiments.main3.priors import load_config
from experiments.main3.run_a2 import build_all_external_a2_priors
from system.contracts import QueryContract
from system.layer3.valuation import EscalationBin, PairedEscalationVOI
from system.layer3.vnext import (
    VNextGroupPolicy,
    VNextS0Policy,
    fit_length_conditioned_group_risk,
)
from system.layer3.voi import GroupRiskStats
from system.runner import audit_trace, run


def _make_long_member_synthetic_bundle():
    """Synthetic sparse table (40 items, 10 groups of k=4):
    - Each S0 item has 1000 tokens; each S1 group has 3760 tokens (`tok_ratio = 0.94 < 1.0`).
    - Under uniform linear token pricing (100 card-s / M tok), S1 looks cheaper (`0.376 < 0.400`).
    - Under physical quadratic surface pricing, S1 (`L=3760`) costs `0.540 > 0.400` (`rho_phys = 1.35`).
    """
    n_items = 40
    candidates = [
        {"candidate_id": f"c{i:02d}", "label": 1 if i in (7, 29) else 0, "bm25": float(40 - i)}
        for i in range(n_items)
    ]
    s0_rows = []
    for i in range(n_items):
        is_pos = i in (7, 29)
        s0_rows.append(
            {
                "tier": "tdec_0p8b",
                "task_id": "syn",
                "candidate_id": f"c{i:02d}",
                "prompt_tokens": 1000,
                "prob_true": 0.85 if is_pos else 0.04,
                "invalid": False,
                "overflow": False,
                "protocol": "p1",
            }
        )
    group_rows = []
    for g_idx in range(10):
        mems = [f"c{4 * g_idx + j:02d}" for j in range(4)]
        has_pos = any(m in ("c07", "c29") for m in mems)
        group_rows.append(
            {
                "tier": "tdec_0p8b",
                "structure": "S1",
                "structure_template_hash": "h1",
                "task_id": "syn",
                "base_protocol": "p1",
                "group_key": f"g{g_idx:02d}",
                "member_item_ids": mems,
                "group_size": 4,
                "bucket_id": "b0",
                "requested_k": 4,
                "p_group_positive": 0.90 if has_pos else 0.10,
                "prompt_tokens": 3760,
                "invalid": False,
                "overflow": False,
            }
        )
    bundle, _truth = load_custom_bundle(
        candidates,
        s0_rows,
        group_rows,
        rates={"tdec_0p8b": 100.0},
        feature_columns=("bm25",),
    )
    # Physical settlement where L=3760 incurs 1.35x quadratic penalty relative to 4 x L=1000
    from dataclasses import replace

    re_acts = []
    for a in bundle.actions:
        if a.kind == "S0":
            re_acts.append(replace(a, cost=0.10))
        else:
            re_acts.append(replace(a, cost=0.54))
    return replace(bundle, actions=tuple(re_acts))


def test_length_conditioned_risk_fallback_and_simplex_bounds():
    base = GroupRiskStats(0.25, 0.12, 0.30, 0.04)
    # Insufficient samples (< 30) must fall back cleanly to `base`
    tiny_recs = [(500, 120.0, 0.52, 8, 0, 0)] * 10 + [(600, 130.0, 0.58, 8, 1, 1)] * 8
    m_fallback = fit_length_conditioned_group_risk(
        tiny_recs, kind="S2", tier="tdec_4b", base=base, min_samples=30, min_events=5
    )
    assert m_fallback.w_empty_open is None
    assert m_fallback.w_nonempty_close is None
    assert m_fallback.predict(8000, 1200.0, 0.95, 8) == base

    # Sufficient samples must fit slopes and preserve simplex bounds at extreme token counts
    rich_recs = (
        [(400, 100.0, 0.50, 8, 0, 0)] * 25
        + [(4500, 1100.0, 0.95, 8, 0, 8)] * 15
        + [(400, 100.0, 0.50, 8, 1, 1)] * 25
        + [(4500, 1100.0, 0.95, 8, 1, 0)] * 15
    )
    m_fitted = fit_length_conditioned_group_risk(
        rich_recs, kind="S2", tier="tdec_4b", base=base, min_samples=30, min_events=5
    )
    assert m_fitted.w_empty_open is not None
    assert m_fitted.w_nonempty_close is not None
    st_short = m_fitted.predict(350, 90.0, 0.48, 8)
    st_long = m_fitted.predict(16000, 3500.0, 1.10, 8)
    assert st_long.nonempty_close_rate > st_short.nonempty_close_rate
    for tok in (16, 250, 4096, 32768):
        pred = m_fitted.predict(tok, tok / 4.0, 0.95, 8)
        assert 0.0 <= pred.empty_single_rate <= pred.empty_open_rate <= 1.0
        assert 0.0 <= pred.nonempty_close_rate + pred.nonempty_single_rate <= 1.0


def test_a2_0_matches_vnext_s0_and_a2_2_prescreens_long_member_groups():
    bundle = _make_long_member_synthetic_bundle()
    contract = QueryContract(budget=2.40, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16)

    s0_pol = VNextS0Policy(
        tiers=("tdec_0p8b",),
        signal_rates={"tdec_0p8b": (0.85, 0.05)},
        default_prevalence=0.05,
    )
    a2_0_pol = VNextGroupPolicy(
        tiers=("tdec_0p8b",),
        signal_rates={"tdec_0p8b": (0.85, 0.05)},
        default_prevalence=0.05,
        enable_groups=False,
    )
    out_s0 = run(contract, s0_pol, bundle)
    out_a2_0 = run(contract, a2_0_pol, bundle)
    assert out_a2_0.returned == out_s0.returned
    assert abs(out_a2_0.cost - out_s0.cost) <= 1e-12
    assert len(out_a2_0.traces) == len(out_s0.traces)

    # A2.2 with physical cost curve (`rho_phys = 1.35 > 1.0`) skips all S1 pilots and groups
    hw_curves = {
        ("tdec_0p8b", "S0"): lambda tok: 0.10,
        ("tdec_0p8b", "S1"): lambda tok: 0.54,
    }
    a2_2_pol = VNextGroupPolicy(
        tiers=("tdec_0p8b",),
        signal_rates={"tdec_0p8b": (0.85, 0.05)},
        default_prevalence=0.05,
        enable_groups=True,
        enable_prescreen=True,
        risk_stats={("S1", "tdec_0p8b"): GroupRiskStats(0.10, 0.15, 0.0, 0.0)},
    )
    out_a2_2 = run(contract, a2_2_pol, bundle, curves=hw_curves)
    rep_a2_2 = audit_trace(out_a2_2, bundle, curves=hw_curves)
    assert rep_a2_2.overspend <= 1e-12
    assert sum(1 for w in out_a2_2.traces for a in w.dispatched if a.kind == "S1") == 0

    # A2.1 with uniform linear token curve (`tok_ratio = 0.94 < 1.0`) attempts S1 group pilots
    lin_curves = {
        ("tdec_0p8b", "S0"): lambda tok: float(tok) * 100.0 / 1e6,
        ("tdec_0p8b", "S1"): lambda tok: float(tok) * 100.0 / 1e6,
    }
    a2_1_pol = VNextGroupPolicy(
        tiers=("tdec_0p8b",),
        signal_rates={"tdec_0p8b": (0.85, 0.05)},
        default_prevalence=0.05,
        enable_groups=True,
        enable_prescreen=False,
        risk_stats={("S1", "tdec_0p8b"): GroupRiskStats(0.10, 0.15, 0.0, 0.0)},
    )
    out_a2_1 = run(contract, a2_1_pol, bundle, curves=lin_curves)
    audit_trace(out_a2_1, bundle, curves=lin_curves)
    assert sum(1 for w in out_a2_1.traces for a in w.dispatched if a.kind == "S1") > 0


def test_constructed_loaders_strip_stratum_and_selectivity_tags():
    b_ctrl, tr_ctrl = load_controlled_sparse_bundle(
        "movie_negative", 4, "R1_empty_dom", tiers=("tdec_0p8b",)
    )
    assert len(b_ctrl.candidates) == 400
    grp_acts = [a for a in b_ctrl.actions if a.kind in ("S1", "S2")]
    assert len(grp_acts) == 200  # 100 S1 + 100 S2
    for a in grp_acts:
        assert a.bucket == "constructed_b0"
        assert "pos" not in a.bucket and "R1" not in a.bucket
    # Verify groups are shuffled (positives are not concentrated strictly at the tail of the list)
    s1_acts = [a for a in grp_acts if a.kind == "S1"]
    first_half_pos = sum(
        any(tr_ctrl.labels[m] == 1 for m in a.members) for a in s1_acts[:50]
    )
    assert 3 <= first_half_pos <= 17

    b_sw, tr_sw = load_selectivity_sweep_bundle(
        "movie_negative", 0.0, 20261221, tiers=("tdec_0p8b",)
    )
    assert len(b_sw.candidates) == 400
    assert sum(y for y in tr_sw.labels.values() if y is not None) == 0
    for a in b_sw.actions:
        if a.kind in ("S1", "S2"):
            assert a.bucket == "constructed_b0"


def test_a2_priors_reject_semceb():
    cfg = load_config()
    with pytest.raises(ValueError, match="SemCEB or non-EXT8"):
        build_all_external_a2_priors(("semceb_Q047",), cfg)
