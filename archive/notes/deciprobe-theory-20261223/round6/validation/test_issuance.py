"""T141. Independently enumerate remaining domains and test the hard audit contract."""

from dataclasses import replace
from itertools import combinations, product
from random import Random

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.applicability.issuance import required_peak
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.examples import presets
from round6.host import query, verify_document
from round6.operators.board import Board
from round6.optimizer.universal import certify
from round6.runtime.check import check
from round6.runtime.ledger import NS, debit
from round6.runtime.session import run
from system.v2.contract import Budgets, Pool, QueryContract


class Unsteady:
    version = "audit-tariff"

    def __init__(self, seed):
        rnd = Random(seed)
        self.table = [[rnd.randint(1, 30) for _ in range(8)] for _ in range(65)]

    def call_cost(self, tier, kind, tokens, wave_size=32):
        return self.table[wave_size][(tokens - 100) % 8]


def test_reserve_matches_enumeration_of_every_unknown_reference_frame():
    for n, width, target, seed in product((3, 5, 7), (1, 2, 4, 6), (1, 3, 6, 9), range(4)):
        b, cat, c = make_domain(n, groups=False, prices=Unsteady(seed))
        b = replace(
            b, actions=tuple(replace(a, tokens=100 + int(a.members[0][1:])) for a in b.actions)
        )
        rule = Requirements(
            QueryContract(), audit_n=target, audit_seed=29, audit_delta=0.05, require_audit=True
        )
        j = Job(rule, Controls(widths=tuple(sorted({1, width}))), Guarantees(TIERS[-1:]))
        board = Board(j, b, cat, c)
        worst = 0
        for left in range(1, n + 1):
            for frame in combinations(board.ids, left):
                sample = min(left, target)
                hold = 0
                for start in range(0, sample, width):
                    w = min(width, sample - start)
                    hold += w * max(debit(c.call(board.point[board.ref, i], w)) for i in frame)
                worst = max(worst, hold)
        assert worst == required_peak(board)


def test_obligation_takes_priority_over_execution_and_survives_reserialization():
    doc = presets()["issuance"]
    assert query(doc)["proposal"]["issuance"]["reserve_ns"] == 16 * NS
    actual = query(doc, execute=True, trace=True)
    r = actual["result"]
    assert r["spent_ns"]["exec"] == 6_400_000_000 and r["spent_ns"]["audit"] == 16 * NS
    assert verify_document(actual)["acceptance"]["issuance_status"] == "BOUND"
    actual["result"]["issuance"]["reserve_ns"] -= 1
    with pytest.raises(ValueError):
        verify_document(actual)
    doc["contract"]["require_audit"] = False
    discretionary = query(doc, execute=True, trace=True)
    assert discretionary["result"]["spent_ns"]["exec"] > 22 * NS
    assert verify_document(discretionary)["acceptance"]["issuance_status"] == "UNFUNDED"


def test_preflight_rejection_and_coverage_implying_exact_evidence():
    for issue in (
        "NEED_AUDIT_FRAME",
        "NO_FUNDED_AUDIT_WITNESS",
        "NO_JOINT_WITNESS",
        "INFEASIBLE_COUNT",
    ):
        d = presets()["issuance"]
        if issue == "NEED_AUDIT_FRAME":
            d.pop("guarantees")
        elif issue == "NO_FUNDED_AUDIT_WITNESS":
            d["query"]["budgets"]["audit"] = 15.999999999
        else:
            d["contract"]["coverage"] = "direct"
            d["guarantees"]["success"] = TIERS
            if issue == "INFEASIBLE_COUNT":
                d["contract"]["minimum"] = 13
        x = query(d, execute=True, trace=True)
        assert x["status"] == issue and not x["target_reads"]
        assert not verify_document(x)["valid"]
    d = presets()["issuance"]
    d["source"]["n"] = 2
    d["query"]["budgets"] = {"exec": 16}
    d["contract"]["coverage"] = "reference"
    x = query(d, execute=True, trace=True)
    assert verify_document(x)["acceptance"]["issuance_status"] == "EXACT"
    assert x["result"]["issuance"]["reserve_ns"] == 0


def test_guard_applies_to_model_selection_and_post_freeze_sampling_only():
    d = presets()["issuance"]
    d["risk"] = {"mode": "worst", "scenarios": [{"seed": 15}], "include_frozen": False}
    costs = []
    for s in (0, 1, 40):
        d["contract"]["audit_seed"] = s
        x = query(d, execute=True, trace=True)
        assert verify_document(x)["selection_verified"]
        assert x["result"]["audit"]["status"] == "BOUND"
        for row in x["portfolio"]["rows"]:
            if row["valid"]:
                assert row["audit"]["expected_ns"] == str(16 * NS)
        costs.append(x["portfolio"]["selection"])
    assert costs[0] == costs[1] == costs[2]


def test_all_non_audit_accounts_respect_their_joint_hold_and_verifier_recomputes_it():
    b, c, t = make_domain(8)
    pool = Pool("whole", ("part", "exec", "tune", "audit"), 31)
    q = QueryContract(budgets=Budgets(exec=20, tune=16, audit=16, pools=(pool,)))
    job = Job(
        Requirements(q, audit_n=2, audit_delta=0.1, audit_seed=2, require_audit=True),
        Controls(probe=2, local_map=True, anchors=2, widths=(1,), groups=()),
        Guarantees(TIERS),
    )
    r = run(job, b, c, t, Endpoint(t, response(3)))
    assert r.valid and r.spent_ns["exec"] + r.spent_ns["tune"] <= 15 * NS
    assert r.spent_ns["audit"] == 16 * NS
    check(job, b, c, t, r)
    r.stats["issuance"]["reserve_ns"] = 0
    with pytest.raises(ValueError, match="issuance guard"):
        check(job, b, c, t, r)


def test_promise_breach_cannot_issue_certificate():
    b, c, t = make_domain(4)
    q = QueryContract(budgets=Budgets(exec=0, audit=64))
    job = Job(
        Requirements(q, audit_n=2, audit_delta=0.1, audit_seed=2, require_audit=True),
        Controls(),
        Guarantees(TIERS),
    )
    r = run(job, b, c, t, Endpoint(t, lambda a: None))
    assert not r.valid and r.status == "SUCCESS_BREACH" and r.audit["status"] == "ABORTED"
    assert r.spent_ns["audit"] > 0 and not r.returned
    check(job, b, c, t, r)


def test_universal_plan_completes_the_frame_when_sampling_is_unfunded():
    d = presets()["issuance"]
    d["source"]["n"] = 2
    d["query"] = {"budgets": {"exec": 16}, "limit": 1}
    assert query(d)["status"] == "NO_FUNDED_AUDIT_WITNESS"
    d["strategy"] = "auto"
    x = query(d, execute=True, trace=True)
    assert x["proof"]["status"] == "A2_COMMON_UTILITY_MAXIMUM"
    assert x["target_reads"] == 2 and x["result"]["audit"]["status"] == "EXACT"
    assert verify_document(x)["valid"]


def test_converse_needs_eligible_competitors_and_optimistic_opponent_budget():
    d = presets()["unknown"]
    d["contract"] = {"require_audit": True, "audit_n": 1, "audit_delta": 0.05, "audit_seed": 2}
    # No all-reference plan and no audit funding for a single S0 comparator.
    assert query(d)["status"] == "NO_CERTIFICATE"
    b = d["query"]["budgets"]
    b["audit"] = 8
    b["pools"] = [{"name": "both", "accounts": ["exec", "audit"], "cap": 15}]
    assert query(d)["status"] == "NO_CERTIFICATE"
    b["pools"][0]["cap"] = 16
    res = query(d)
    assert res["status"] == "B1_NO_COMMON_POLICY"
    x = res["proof"]["obstruction"]
    assert x["competitor_audit_reserve_ns"] == 8 * NS
    assert x["reference_calls_at_most"] == 2 and x["randomized_regret_at_least"] == "2/3"


def test_partial_reference_coverage_limits_the_size_of_the_unknown_frame():
    d = presets()["issuance"]
    d["source"]["n"] = 4
    d["query"] = {"budgets": {"exec": 24, "audit": 8}, "limit": 0}
    d["contract"].update(coverage="reference", minimum=3, audit_n=4)
    assert query(d)["proposal"]["issuance"]["reserve_ns"] == 8 * NS
    x = query(d, execute=True, trace=True)
    assert x["result"]["spent_ns"]["exec"] == 24 * NS
    assert x["result"]["audit"]["n"] == 1
    assert verify_document(x)["valid"]


def test_common_policy_can_stop_early_and_use_the_reserved_audit():
    b, cat, costs = make_domain(4, groups=False)
    for k in (0, 1):
        q = QueryContract(limit=k, budgets=Budgets(exec=32 * k, audit=8))
        j = Job(
            Requirements(q, audit_n=1, audit_seed=9, audit_delta=0.05, require_audit=True),
            Controls(widths=(1,)),
            Guarantees(TIERS[-1:]),
        )
        proof = certify(j, b, cat, costs)
        assert proof.status == "A2_COMMON_UTILITY_MAXIMUM"
        assert proof.compiled.contract.coverage == "best"
        d = run(proof.compiled, b, cat, costs, Endpoint(costs, lambda a: 1))
        check(proof.compiled, b, cat, costs, d)
        assert len(d.returned) == k and d.spent_ns["exec"] == k * 8 * NS
        assert d.valid and d.audit["status"] == "BOUND" and d.spent_ns["audit"] == 8 * NS


def test_zero_quota_certificate_can_use_a_guaranteed_direct_tier():
    d = presets()["common"]
    d["query"].update(limit=0)
    d["contract"] = {"coverage": "direct"}
    d["guarantees"]["success"] = [TIERS[0]]
    d["controls"]["tiers"] = [TIERS[0]]
    x = query(d, execute=True, trace=True)
    assert x["proof"]["status"] == "A2_COMMON_UTILITY_MAXIMUM"
    assert x["result"]["covered"] == 4 and x["result"]["result_count"] == 0
    assert verify_document(x)["valid"]


def test_a_single_foreground_tier_keeps_the_declared_audit_frame():
    for required in (True, False):
        d = presets()["issuance"]
        d["contract"]["require_audit"] = required
        d["query"]["budgets"].pop("pools")
        d["risk"] = {
            "mode": "worst",
            "scenarios": [{"seed": 15}],
            "plans": ["only_tdec_0p8b"],
        }
        x = query(d, execute=True, trace=True)
        assert x["portfolio"]["rows"][0]["audit"]["status"] == "FUNDED"
        assert x["result"]["physical_calls"].keys() == {"scan/S0/tdec_0p8b", "audit/S0/tdec_9b"}
        assert verify_document(x)["acceptance"]["issuance_status"] == "BOUND"
