"""Synthetic tests for paid in-query IPW-Platt calibration and cross-partition propagation.

Covers exact/known inclusion probabilities under non-uniform designs, fixed probe size, budget
truncation with phase-2 response correction, right-tail strata, missing-support fallback,
reproducibility, and invariance to undispatched observations. No held-out data, no model calls.
"""

import json
from dataclasses import replace
from math import exp, log
from statistics import mean

import pytest

from eval import load_custom_bundle
from system.contracts import Candidate, Decision, QueryContract
from system.layer2.backends.replay import ReplayBackend
from system.layer3.online import (
    CalibrationRecord,
    CrossPartitionPolicy,
    OnlineCalibrationPolicy,
    apply_platt,
    estimate_partition_rates,
    fit_ipw_platt,
    sample_calibration_probe,
)
from system.layer3.policies import StaticS0
from system.layer3.state import ControllerState
from system.runner import audit_trace, run

TRUE_COEFF = (2.0, -1.0)
N = 20


def logit(p):
    return log(p / (1 - p))


def expit(z):
    return 1 / (1 + exp(-z))


def frame(n=N, parts=None, feature=lambda i: float(i), missing=()):
    cands = {}
    for i in range(n):
        feats = () if i in missing else (("bm25", feature(i)),)
        cands[f"c{i:02d}"] = Candidate(f"c{i:02d}", 0.5, feats)
    parts = parts or {"all": tuple(cands)}
    return ControllerState(cands, parts)


def raw_prob(i):
    return 0.05 + 0.9 * i / (N - 1)


def bundle(ref=None, invalid_ref=(), label_flip=False):
    """Target tier `t`; reference `r` follows the exact Platt map TRUE_COEFF of the raw target."""
    ref = ref or (lambda i: apply_platt(raw_prob(i), TRUE_COEFF))
    rows = [
        {"candidate_id": f"c{i:02d}", "bm25": float(i), "label": int((i % 2 == 0) ^ label_flip)}
        for i in range(N)
    ]
    acts = []
    for i in range(N):
        cid = f"c{i:02d}"
        acts.append(
            {"candidate_id": cid, "tier": "t", "prob_true": raw_prob(i), "prompt_tokens": 1}
        )
        acts.append(
            {
                "candidate_id": cid,
                "tier": "r",
                "prob_true": ref(i),
                "prompt_tokens": 1,
                "invalid": cid in invalid_ref,
            }
        )
    b, _ = load_custom_bundle(rows, acts, feature_columns=("bm25",), rates={"t": 1e6, "r": 1e6})
    return b


class MeasuredReplay(ReplayBackend):
    budget_mode = "measured_replay"


def measured(b, ref_seconds):
    """Same bundle, but reference calls measure `ref_seconds` while their estimate stays 1."""
    tier = {a.key: a.tier for a in b.actions}
    obs = tuple(
        replace(o, card_seconds=ref_seconds if tier[o.key] == "r" else 1.0) for o in b.observations
    )
    return replace(b, observations=obs)


def calibrate(b, backend=None, budget=float("inf"), wave_size=8, **kw):
    kw = {"reference_tier": "r", "sample_size": 8, "max_budget_fraction": 1.0, **kw}
    policy = OnlineCalibrationPolicy(StaticS0("t"), "t", **kw)
    out = run(
        QueryContract(budget=budget, wave_size=wave_size),
        policy,
        b,
        backend=backend,
        estimator="IPWPlattEstimator",
    )
    audit_trace(out, b)
    raw = dict(out.components).get("calibration_records")
    recs = json.loads(raw) if raw else []
    return out, recs


def dispatched(out):
    return {a.key: a for t in out.traces for a in t.dispatched}


def target_decisions(out):
    """Final decisions that rest on a single target-tier S0 observation, keyed by candidate."""
    return {
        d.candidate_id: d
        for d in out.decisions
        if d.source == "S0" and json.loads(d.dependencies[0])[0] == "t"
    }


# ---------------------------------------------------------------------------
# Sampling design
# ---------------------------------------------------------------------------

SCHEMES = ["uniform", "stratified", "right_tail", "poisson"]
PARTS = {
    "lo": tuple(f"c{i:02d}" for i in range(12)),
    "hi": tuple(f"c{i:02d}" for i in range(12, 20)),
}


@pytest.mark.parametrize("scheme", SCHEMES)
def test_fixed_size_positive_known_probabilities_and_reproducible(scheme):
    st = frame(parts=PARTS)
    for m in (1, 2, 4, 7):
        for seed in range(30):
            ids, pi, parts, n_pop = sample_calibration_probe(
                st, sample_size=m, scheme=scheme, seed=seed
            )
            assert len(ids) <= m and len(set(ids)) == len(ids) and set(pi) == set(ids)
            assert all(0.0 < p <= 1.0 for p in pi.values())
            again = sample_calibration_probe(st, sample_size=m, scheme=scheme, seed=seed)
            assert again == (ids, pi, parts, n_pop)
            if scheme != "poisson":
                assert len(ids) == m


@pytest.mark.parametrize("scheme", SCHEMES)
def test_horvitz_thompson_population_size_is_unbiased(scheme):
    st = frame(parts=PARTS)
    totals = []
    for seed in range(3000):
        ids, pi, _, n_pop = sample_calibration_probe(st, sample_size=4, scheme=scheme, seed=seed)
        assert n_pop == N
        totals.append(sum(1 / pi[c] for c in ids))
    assert mean(totals) == pytest.approx(N, rel=0.06)


def test_design_probabilities_per_scheme():
    st = frame(parts=PARTS)
    _, pi, _, _ = sample_calibration_probe(st, sample_size=5, scheme="uniform")
    assert set(pi.values()) == {5 / N}
    ids, pi, _, _ = sample_calibration_probe(st, sample_size=5, scheme="stratified")
    lo = [c for c in ids if c in PARTS["lo"]]
    assert {pi[c] for c in lo} == {len(lo) / 12}
    assert {pi[c] for c in ids if c in PARTS["hi"]} == {(5 - len(lo)) / 8}


def test_right_tail_respects_size_and_keeps_both_strata():
    st = frame()
    ids, pi, _, _ = sample_calibration_probe(
        st, sample_size=2, scheme="right_tail", tail_fraction=0.9
    )
    tail = [c for c in ids if int(c[1:]) >= 15]  # 0.8 quantile of 0..19 is 15.2 -> 16..19
    assert len(ids) == 2 and len(tail) == 1
    ids, pi, _, _ = sample_calibration_probe(st, sample_size=6, scheme="right_tail")
    tail = [c for c in ids if int(c[1:]) >= 16]
    body = [c for c in ids if int(c[1:]) < 16]
    assert {pi[c] for c in tail} == {len(tail) / 4} and {pi[c] for c in body} == {len(body) / 16}


def test_right_tail_without_tail_support_falls_back_to_uniform():
    st = frame(feature=lambda i: 1.0)  # all ties at the cutoff -> no body stratum
    ids, pi, _, _ = sample_calibration_probe(st, sample_size=4, scheme="right_tail")
    assert len(ids) == 4 and set(pi.values()) == {4 / N}


def test_poisson_ties_share_probability_and_cap_rescales():
    st = frame(feature=lambda i: float(i // 5))  # four tie groups
    for seed in range(200):
        ids, pi, _, _ = sample_calibration_probe(st, sample_size=3, scheme="poisson", seed=seed)
        assert len(ids) <= 3
        by_group = {}
        for c in ids:
            by_group.setdefault(int(c[1:]) // 5, set()).add(round(pi[c], 12))
        assert all(len(v) == 1 for v in by_group.values())


def test_eligible_frame_and_rule_resolved_items_are_excluded():
    st = frame()
    st.update(Decision("c00", 1.0, "rule", ("r",)))
    eligible = {f"c{i:02d}" for i in range(0, N, 2)}
    ids, pi, _, n_pop = sample_calibration_probe(
        st, sample_size=4, scheme="uniform", eligible=eligible
    )
    assert n_pop == len(eligible) - 1 and set(ids) <= eligible - {"c00"}
    assert set(pi.values()) == {4 / n_pop}


# ---------------------------------------------------------------------------
# IPW-Platt fit
# ---------------------------------------------------------------------------


def test_fit_recovers_platt_map_and_weights_are_relative():
    ps = [raw_prob(i) for i in range(N)]
    ys = [apply_platt(p, TRUE_COEFF) for p in ps]
    a, b = fit_ipw_platt(ps, ys, [0.3] * N, l2=0.0)
    assert (a, b) == pytest.approx(TRUE_COEFF, abs=1e-3)
    # Hajek normalisation: a common factor on pi does not change the fit.
    pis = [0.1 + 0.04 * i for i in range(N)]
    assert fit_ipw_platt(ps, ys, pis) == pytest.approx(
        fit_ipw_platt(ps, ys, [p / 3 for p in pis]), abs=1e-9
    )
    # Inverse-probability weighting equals replication for an integer weight ratio (l2 -> 0).
    ps2, ys2 = [0.2, 0.7], [0.4, 0.6]
    w = fit_ipw_platt(ps2, ys2, [0.5, 0.25], l2=0.0)
    rep = fit_ipw_platt([0.2, 0.7, 0.7], [0.4, 0.6, 0.6], [1.0, 1.0, 1.0], l2=0.0)
    assert w == pytest.approx(rep, abs=1e-4)
    with pytest.raises(ValueError):
        fit_ipw_platt([0.5], [0.5], [0.0])


# ---------------------------------------------------------------------------
# End-to-end calibration policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", SCHEMES)
def test_end_to_end_fit_scope_accounting_and_dispatch(scheme):
    b = bundle()
    out, (rec,) = calibrate(b, scheme=scheme)
    disp = dispatched(out)
    assert rec["status"] == "fitted" and rec["scheme"] == scheme
    assert rec["effective_scheme"] == scheme and rec["covered_size"] == -1
    assert len(rec["planned_ids"]) <= 8 and set(rec["sample_ids"]) <= set(rec["planned_ids"])
    # Every probe call is a dispatched, paid action and probe cost equals its charges.
    assert set(rec["evidence_keys"]) <= disp.keys()
    assert rec["probe_cost"] == pytest.approx(sum(disp[k].cost for k in rec["evidence_keys"]))
    assert dict(rec["inclusion_probs"]) == pytest.approx(dict(rec["planned_inclusion_probs"]))
    assert tuple(rec["fitted_coeff"]) == pytest.approx(TRUE_COEFF, abs=0.05)
    # No double billing: total = N target calls + one reference per probed item.
    assert out.cost == N + len(rec["planned_ids"])
    raw = {f"c{i:02d}": raw_prob(i) for i in range(N)}
    for cid, d in target_decisions(out).items():
        assert d.probability == pytest.approx(apply_platt(raw[cid], tuple(rec["fitted_coeff"])))


def test_reproducible_and_invariant_to_undispatched_observations_and_labels():
    out1, recs1 = calibrate(bundle(), scheme="right_tail")
    out2, recs2 = calibrate(bundle(), scheme="right_tail")
    assert recs1 == recs2 and out1.decisions == out2.decisions and out1.cost == out2.cost
    probed = {int(c[1:]) for c in recs1[0]["planned_ids"]}
    # Poison every reference observation that is never dispatched, and flip all labels.
    poisoned = bundle(
        ref=lambda i: apply_platt(raw_prob(i), TRUE_COEFF) if i in probed else 0.999,
        label_flip=True,
    )
    out3, recs3 = calibrate(poisoned, scheme="right_tail")
    assert recs3 == recs1 and out3.decisions == out1.decisions


def test_budget_truncation_corrects_inclusion_and_accounts_partial_pairs():
    b = measured(bundle(), ref_seconds=3.0)
    out, (rec,) = calibrate(
        b, backend=MeasuredReplay(b), budget=40.0, wave_size=1, max_budget_fraction=0.25
    )
    planned = rec["planned_ids"]
    used = rec["sample_ids"]
    assert len(planned) == 5  # cap 10 // estimated pair cost 2
    assert 0 < len(used) < len(planned)
    disp = dispatched(out)
    # Probe spend: every paid target (1s each) + every paid reference (3s each).
    paid_t = [c for c in planned if f'["t","S0",0,"{c}"]' in disp]
    assert rec["probe_cost"] == pytest.approx(len(paid_t) * 1.0 + len(used) * 3.0)
    assert rec["probe_cost"] <= 10.0 + 3.0  # cap plus at most one measured overrun
    # Uniform design, one stratum: pi_eff = pi * used / planned.
    plan_pi = dict(rec["planned_inclusion_probs"])
    for cid, p in rec["inclusion_probs"]:
        assert p == pytest.approx(plan_pi[cid] * len(used) / len(planned))
    # Truncated pairs (target paid, reference cut) are still recalibrated by the sweep.
    cut = set(paid_t) - set(used)
    final = target_decisions(out)
    coeff = tuple(rec["fitted_coeff"])
    for cid in cut:
        i = int(cid[1:])
        assert final[cid].probability == pytest.approx(apply_platt(raw_prob(i), coeff))
    assert out.cost <= 40.0


def test_missing_stratum_support_shrinks_scope_and_falls_back_to_prior():
    tail = {f"c{i:02d}" for i in range(16, N)}
    b = bundle(invalid_ref=tail)
    out, (rec,) = calibrate(b, scheme="right_tail", sample_size=6)
    assert rec["supported_strata"] == ["body"] and rec["covered_size"] == 16
    assert not set(rec["sample_ids"]) & tail
    # Probed tail items keep their paid target observation despite the invalid reference.
    assert not any(d.source == "invalid" for d in out.decisions)
    assert set(target_decisions(out)) == {f"c{i:02d}" for i in range(N)} - set(rec["sample_ids"])
    coeff = tuple(rec["fitted_coeff"])
    for cid, d in target_decisions(out).items():
        i = int(cid[1:])
        expected = raw_prob(i) if cid in tail else apply_platt(raw_prob(i), coeff)
        assert d.probability == pytest.approx(expected), cid


def test_insufficient_or_single_class_evidence_keeps_prior_and_is_recorded():
    everything = {f"c{i:02d}" for i in range(N)}
    out, (rec,) = calibrate(bundle(invalid_ref=everything), sample_size=4)
    assert rec["status"] == "insufficient_samples" and rec["sample_ids"] == []
    assert rec["probe_cost"] == 8.0 and tuple(rec["fitted_coeff"]) == (1.0, 0.0)
    for cid, d in target_decisions(out).items():
        assert d.probability == pytest.approx(raw_prob(int(cid[1:])))
    out, (rec,) = calibrate(bundle(ref=lambda i: 0.99), sample_size=4, target_mode="hard")
    assert rec["status"] == "single_class" and tuple(rec["fitted_coeff"]) == (1.0, 0.0)


def test_record_constructor_stays_backward_compatible():
    rec = CalibrationRecord("S0", "t", "r", "uniform", 1, (), (), (), 0.0, (1, 0), (1, 0), ())
    assert rec.status == "fitted" and rec.covered_size == -1


# ---------------------------------------------------------------------------
# Cross-partition propagation
# ---------------------------------------------------------------------------


def observed_state(missing_feature_part=None):
    parts = {f"p{j}": tuple(f"c{j}{k}" for k in range(4)) for j in range(3)}
    cands = {}
    for j, ids in enumerate(parts.values()):
        for cid in ids:
            feats = () if f"p{j}" == missing_feature_part else (("bm25", float(j)),)
            cands[cid] = Candidate(cid, 0.5, feats)
    st = ControllerState(cands, parts)
    for k in range(4):  # p0 fully observed positive; p1, p2 unobserved
        st.update(Decision(f"c0{k}", 1.0, "S0", (f"k{k}",)))
    return st


def test_kernel_propagation_transfers_by_coordinate_and_falls_back_without_support():
    st = observed_state()
    ind = estimate_partition_rates(st, mode="independent")
    ker = estimate_partition_rates(st, mode="kernel", bandwidth=0.5)
    assert (
        ind["p1"].posterior_rate == pytest.approx(0.5) and ind["p1"].effective_mode == "independent"
    )
    assert ker["p1"].effective_mode == "kernel"
    assert ker["p1"].posterior_rate > ker["p2"].posterior_rate > 0.5  # nearer partition moves more
    st_missing = observed_state(missing_feature_part="p2")
    for mode in ("kernel", "linear_logit"):
        est = estimate_partition_rates(st_missing, mode=mode)
        assert all(e.effective_mode == "independent" for e in est.values())
        assert est["p1"].posterior_rate == pytest.approx(ind["p1"].posterior_rate)
    assert estimate_partition_rates(st_missing, mode="global_shift")["p1"].effective_mode == (
        "global_shift"
    )


def test_cross_partition_policy_is_reproducible_and_reads_only_dispatched():
    def data(flip):
        rows = [
            {"candidate_id": f"c{i:02d}", "bm25": float(i), "label": int((i > 9) ^ flip)}
            for i in range(N)
        ]
        acts = [
            {"candidate_id": f"c{i:02d}", "tier": "t", "prob_true": raw_prob(i), "prompt_tokens": 1}
            for i in range(N)
        ]
        return load_custom_bundle(rows, acts, feature_columns=("bm25",), rates={"t": 1e6})[0]

    policy = CrossPartitionPolicy("t", mode="kernel", initial_probe_per_partition=1)
    runs = []
    for flip in (False, False, True):
        b = data(flip)
        out = run(
            QueryContract(limit=3, budget=10, wave_size=2),
            policy,
            b,
            partitioner={"name": "QuantilePartition", "bins": 4},
        )
        audit_trace(out, b)
        runs.append(out)
    assert runs[0].decisions == runs[1].decisions == runs[2].decisions
    assert runs[0].traces[0].reason == "partition probe:kernel"
    assert runs[0].cost <= 10


@pytest.mark.parametrize("mode", ["global_shift", "linear_logit"])
def test_only_other_buckets_inform_transferred_prior(mode):
    state = observed_state()
    independent = estimate_partition_rates(state)
    cross = estimate_partition_rates(state, mode=mode)
    assert cross["p0"].posterior_rate == pytest.approx(independent["p0"].posterior_rate)
    assert cross["p1"].posterior_rate > independent["p1"].posterior_rate
