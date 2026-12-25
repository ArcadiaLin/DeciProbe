"""Synthetic cross-module regressions for qualification, joint coverage and hard caps."""

from dataclasses import replace
from itertools import product

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.contracts.config import parse_job
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.runtime.check import check
from round6.runtime.session import run
from system.v2.contract import Budgets, QueryContract

LOW, REF = TIERS[0], TIERS[-1]


@pytest.mark.parametrize("coverage", ["direct", "logical"])
def test_identity_map_cannot_restore_unqualified_items(coverage):
    b, c, f = make_domain(3)
    job = Job(
        Requirements(
            QueryContract(epsilon_ref=2, budgets=Budgets(exec=18, tune=13)),
            coverage=coverage,
            eligibility="reference",
            goal="cost",
        ),
        Controls(
            widths=(1, 2, 3),
            probe=3,
            probe_tier=LOW,
            anchors=2,
            local_map=True,
            upgrades=False,
        ),
        Guarantees(TIERS),
    )

    def answer(a):
        # The paired half-scores have one positive and one negative. A zero
        # MAP offset still causes V2 to reindex the third, unpaired item.
        return 0.5 if a.tier != REF else float(a.members[0] == "i000000")

    result = run(job, b, c, f, Endpoint(f, answer))
    assert result.valid and result.status == "FLOOR_MET"
    assert result.stats["map"][-1]["theta"] == (0.0, 0.0)
    assert result.frozen.known == (("i000000", 1), ("i000002", 0))
    assert result.returned == ("i000000",)
    assert check(job, b, c, f, result) is None


@pytest.mark.parametrize("coverage", ["direct", "logical", "best"])
@pytest.mark.parametrize("support", ["low_only", "one_reference", "unfunded"])
def test_direct_and_reference_support_are_distinct(coverage, support):
    b, c, f = make_domain(4)
    if support == "one_reference":
        b = replace(
            b,
            actions=tuple(a for a in b.actions if a.tier != REF or a.members == ("i000000",)),
        )
    # A=2 and epsilon=4 require two reference judgments in the backup.
    # 8 seconds suffice for all four ordinary calls but not for two references.
    job = Job(
        Requirements(QueryContract(epsilon_ref=4, budgets=Budgets(exec=8)), coverage=coverage),
        Controls(completion_only=True),
        Guarantees((LOW,) if support == "low_only" else TIERS),
    )
    result = run(job, b, c, f, Endpoint(f, response(0)))
    expected = "NO_FUNDED_WITNESS" if support == "unfunded" else "NEED_DIRECT_GUARANTEE"
    assert result.status == expected
    assert not result.valid and not result.waves
    assert check(job, b, c, f, result) is None


@pytest.mark.parametrize(
    ("total", "share", "feasible"), [(8, 0, True), (8, 0.8, True), (7.999999999, 0.8, False)]
)
def test_unused_tuning_share_returns_exact_ticks(total, share, feasible):
    b, c, f = make_domain(1)
    job = parse_job(
        {
            "query": {"epsilon_ref": 0, "budgets": {"total": total, "tune_share": share}},
            "contract": {"coverage": "direct"},
            "controls": {"completion_only": True, "widths": [1], "tiers": [REF]},
            "guarantees": {"success": [REF]},
        }
    )
    result = run(job, b, c, f, Endpoint(f, response(0)))
    assert result.spent_ns["tune"] == 0
    if feasible:
        assert result.valid and result.frozen.covered == 1
        assert result.spent_ns["exec"] == 8_000_000_000
    else:
        assert result.status == "INFEASIBLE_COVERAGE_IN_MENU"
        assert not result.waves
    assert check(job, b, c, f, result) is None


@pytest.mark.parametrize("coverage", ["direct", "logical"])
@pytest.mark.parametrize("eligibility", ["direct", "reference"])
@pytest.mark.parametrize("goal", ["utility", "cost"])
@pytest.mark.parametrize("limit", [None, 2])
@pytest.mark.parametrize("epsilon", [0, 4, 8])
def test_small_joint_contracts(coverage, eligibility, goal, limit, epsilon):
    b, c, f = make_domain(4)
    job = Job(
        Requirements(
            QueryContract(limit=limit, epsilon_ref=epsilon, budgets=Budgets(exec=32)),
            coverage=coverage,
            eligibility=eligibility,
            goal=goal,
        ),
        Controls(widths=(1, 2, 4), tiers=(LOW, REF), max_quotes=24),
        Guarantees((LOW, REF)),
    )
    result = run(job, b, c, f, Endpoint(f, response(20261224)))
    assert result.valid and result.frozen.covered == 4
    assert result.spent_ns["exec"] <= 32_000_000_000
    assert check(job, b, c, f, result) is None

    # Enumerate only completions of the paid evidence. The known reference
    # results stay fixed and no further request goes to the endpoint.
    known = dict(result.frozen.known)
    returned = set(result.returned)
    if eligibility == "reference":
        assert returned <= {i for i, y in known.items() if y}
    unknown = [a.candidate_id for a in b.candidates if a.candidate_id not in known]
    gaps = []
    for bits in product((0, 1), repeat=len(unknown)):
        truth = known | dict(zip(unknown, bits, strict=True))
        reference_hits = min(4 if limit is None else limit, sum(truth.values()))
        hits = sum(truth[i] for i in returned)
        gaps.append(-2 * (reference_hits - hits) - (len(returned) - hits))
    assert result.frozen.quality["paired"] == (min(gaps), max(gaps))
    assert min(gaps) >= -epsilon
