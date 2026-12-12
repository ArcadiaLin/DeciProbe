from dataclasses import replace
from itertools import combinations

import pytest

from eval import load_custom_bundle
from eval.metrics import evaluate, frozen_proxy
from system.contracts import QueryContract
from system.layer3.certification import AuditSpec, count_interval
from system.layer3.policies import StaticS0
from system.runner import audit_frozen, run


def make_pair(limit=None):
    rows = [{"candidate_id": str(i), "label": i % 2} for i in range(6)]
    scores = {"cheap": [0.9, 0.8, 0.1, 0.1, 0.1, 0.1], "tdec_9b": [0.9, 0.1, 0.85, 0.1, 0.1, 0.8]}
    points = [
        {"candidate_id": str(i), "tier": t, "prob_true": p, "prompt_tokens": 1}
        for t, v in scores.items()
        for i, p in enumerate(v)
    ]
    b, y = load_custom_bundle(rows, points, rates=dict.fromkeys(scores, 1e6))
    q = QueryContract(budget=12, limit=limit)
    return b, y, run(q, StaticS0("cheap"), b), run(q, StaticS0("tdec_9b"), b)


def test_full_census_and_reuse_and_weighted_strata():
    b, y, out, ref = make_pair()
    spec = AuditSpec(epsilon=4, strata={str(i): str(i % 2) for i in range(6)}, weights={"1": 3})
    cert = audit_frozen(out, b, spec)
    assert cert.lower == cert.upper == evaluate(out, y, proxy=frozen_proxy(ref)).proxy_delta == -5
    assert cert.status == "violated" and cert.cost == 6 and cert.total_cost == 12
    assert cert.draws == audit_frozen(out, b, spec).draws
    assert cert.draws[0].stratum == "1"
    assert audit_frozen(out, b, replace(spec, epsilon=5)).status == "certified"
    reuse = audit_frozen(ref, b, AuditSpec(), budget=6)
    assert reuse.cost == 0 and reuse.status == "certified" and all(d.reused for d in reuse.draws)
    limited = audit_frozen(out, b, AuditSpec(), budget=8)
    assert len(limited.draws) == 2 and limited.total_cost == 8
    assert limited.lower <= -5 <= limited.upper
    assert audit_frozen(out, b, AuditSpec(tier="missing")).status == "uncertified"
    assert audit_frozen(out, b, AuditSpec(), budget=5).reason == "overspend"


def test_finite_quota_hard_and_soft_include_shortage():
    b, y, out, ref = make_pair(3)
    hard = audit_frozen(out, b, AuditSpec(epsilon=5))
    assert hard.status == "certified" and hard.cost == 2
    assert hard.lower == -5 <= evaluate(out, y, proxy=frozen_proxy(ref)).proxy_delta <= hard.upper
    soft = audit_frozen(out, b, AuditSpec(target="soft"))
    assert soft.lower == pytest.approx(-5)
    assert soft.status == "uncertified"
    no_money = audit_frozen(out, b, AuditSpec(), budget=6)
    assert no_money.cost == 0 and no_money.status == "uncertified"
    with pytest.raises(ValueError):
        audit_frozen(out, b, AuditSpec(strata={"0": "x"}))


def test_time_uniform_coverage_by_exact_binary_permutation_counts():
    size = 10
    delta = 0.20
    intervals = {
        (n, x): count_interval(size, n, x, delta / (n * (n + 1)))
        for n in range(1, size + 1)
        for x in range(n + 1)
    }
    for positives in range(size + 1):
        bad = 0
        total = 0
        for positions in combinations(range(size), positives):
            seen = 0
            total += 1
            for n in range(1, size + 1):
                seen += int(n - 1 in positions)
                low, high = intervals[n, seen]
                if not low <= positives <= high:
                    bad += 1
                    break
        assert bad <= delta * total


def test_finite_full_domain_can_tighten_when_supply_is_low():
    b, y, out, ref = make_pair(6)
    full = audit_frozen(out, b, AuditSpec(full_domain=True))
    partial = audit_frozen(out, b, AuditSpec())
    delta = evaluate(out, y, proxy=frozen_proxy(ref)).proxy_delta
    assert full.lower == full.upper == delta
    assert partial.lower <= delta <= partial.upper and partial.cost < full.cost
