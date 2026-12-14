"""Main 3 §3.4b budget split / target-matched references and §3.5 scheduler timing."""

from types import SimpleNamespace

import pytest

from eval import load_custom_bundle
from eval.metrics import evaluate, frozen_proxy
from eval.report import certificate_check, soft_proxy_delta
from experiments.main3.run_cpu import _audit_total_cap
from system.contracts import QueryContract
from system.layer3.certification import AuditSpec
from system.layer3.policies import StaticS0
from system.runner import _describe, audit_frozen, run


def make_pair(limit=None, budget=12):
    rows = [{"candidate_id": str(i), "label": i % 2} for i in range(6)]
    scores = {"cheap": [0.9, 0.8, 0.1, 0.1, 0.1, 0.1], "tdec_9b": [0.9, 0.1, 0.85, 0.1, 0.1, 0.8]}
    points = [
        {"candidate_id": str(i), "tier": t, "prob_true": p, "prompt_tokens": 1}
        for t, v in scores.items()
        for i, p in enumerate(v)
    ]
    b, y = load_custom_bundle(rows, points, rates=dict.fromkeys(scores, 1e6))
    out = run(QueryContract(budget=budget, limit=limit), StaticS0("cheap"), b)
    ref = run(QueryContract(budget=float("inf"), limit=limit), StaticS0("tdec_9b"), b)
    return b, y, out, ref


def test_audit_allowance_is_independent_of_unspent_execution_budget():
    # Total budget 20 split 80/20: execution may use 16 but only needs 6 unit-cost calls.
    b_total, audit_share = 20.0, 0.20
    b, _y, out, _ref = make_pair(budget=0.80 * b_total)
    assert out.cost == 6
    cap = _audit_total_cap(out.cost, b_total, audit_share)
    assert cap == pytest.approx(10.0)

    frozen = audit_frozen(out, b, AuditSpec(), budget=cap)
    assert frozen.cost == pytest.approx(audit_share * b_total)
    assert frozen.total_cost <= cap + 1e-12
    # The pre-fix call let the audit drain the idle execution budget and reach a full census.
    leaky = audit_frozen(out, b, AuditSpec(), budget=b_total)
    assert leaky.cost == 6 > frozen.cost
    assert (len(frozen.draws), len(leaky.draws)) == (4, 6)
    # The cap never exceeds the query budget even if execution consumed its whole share.
    assert _audit_total_cap(19.0, b_total, audit_share) == b_total


def test_soft_certificates_are_scored_against_the_soft_reference():
    b, y, out, ref = make_pair(3)
    hard_delta = evaluate(out, y, proxy=frozen_proxy(ref), proxy_reference=ref).proxy_delta
    soft_delta = soft_proxy_delta(out, ref)
    assert soft_delta < 0 and soft_delta != pytest.approx(hard_delta)

    metrics = SimpleNamespace(proxy_delta=hard_delta)
    hard = certificate_check(audit_frozen(out, b, AuditSpec(epsilon=5)), out, ref, metrics)
    soft_cert = audit_frozen(out, b, AuditSpec(target="soft"))
    soft = certificate_check(soft_cert, out, ref, metrics)
    assert hard["delta"] == hard_delta and hard["covered"]
    assert soft["delta"] == pytest.approx(soft_delta) and soft["covered"]
    assert soft_cert.lower <= soft_delta <= soft_cert.upper


def test_scheduler_timer_keeps_policy_identity_and_trajectory():
    live = pytest.importorskip("experiments.main3.run_live_gpu")
    b, _y, plain, _ref = make_pair(3)
    policy = StaticS0("cheap")
    described = _describe(policy)
    timer = live._instrument_policy(policy)

    assert isinstance(policy, StaticS0) and _describe(policy) == described
    timed = run(QueryContract(budget=12, limit=3), policy, b)
    assert timed == plain
    assert timer.propose_calls >= 1
    assert timer.wall_sec > 0 and 0 <= timer.cpu_sec <= timer.wall_sec + 0.05
