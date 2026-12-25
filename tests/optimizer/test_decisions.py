"""Check action changes against hand-computed finite examples."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import pytest

from system.contract.query import Budgets, QueryContract
from system.reference.examples import LOW, REF, backend, binary, choice, coverage, direct, feedback
from system.reference.model import NS, Task
from system.reference.planner import Law, World
from system.reference.programs import Program, fixed
from system.reference.session import Session, verify


def test_same_candidate_changes_tier_when_a_slot_is_taken():
    """After a common prefix, compare two cheap judgments with one reference call."""
    q = QueryContract(op="join", limit=2, reference=REF, budgets=Budgets(exec=3))
    actions = (
        direct("a", 1),
        direct("b", 1, LOW),
        direct("c", 1, LOW),
        direct("b", 2),
        direct("c", 2),
    )
    task = Task(q, ("a", "b", "c"), actions)
    base = Program("cheap pair scan", ("ref:a", "low:b", "low:c"))

    def responses(a, b, c):
        return (
            binary("ref:a", a),
            binary("low:b", 0.7),
            binary("low:c", 0.55),
            binary("ref:b", b),
            binary("ref:c", c),
        )

    law = Law(
        "independent",
        tuple(
            World((7 if b else 3) * (11 if c else 9), responses(a, b, c))
            for a, b, c in product(range(2), repeat=3)
        ),
    )
    for hit in (0, 1):
        session = Session(task, backend(task, responses(hit, 0, 1)), base, (law,))
        session.advance()
        report = session.plan()
        cheap = report.options[0].values[0].gain
        verify_b = next(o.values[0].gain for o in report.options if o.program.name == "ref:b")
        assert cheap == (F(31, 10) if hit else F(7, 4))
        assert verify_b == 2 * hit + F(7, 5)
        session.commit(report)
        final = session.finish()
        assert final.history.used[1:] == (("ref:b",) if hit else ("low:b", "low:c"))
        assert final.history.spent == 3 * NS
        verify(final)


@pytest.mark.parametrize(
    "kwargs,values,key",
    [
        ({}, (F(7, 5), F(11, 10), F(31, 20)), "ref:y"),
        ({"loss": 5}, (F(7, 5), 0, 1), "ref:x"),
        ({"reference_only": True}, (F(7, 5), 0, 1), "ref:x"),
        ({"limit": 2}, (F(7, 5), F(11, 10), F(21, 10)), "ref:y"),
    ],
)
def test_admission_and_replacement_without_future_leakage(kwargs, values, key):
    reports = []
    for x, y in product(range(2), repeat=2):
        session = choice(**kwargs, x=x, y=y)
        assert session.snapshot().returned == ()
        prefix = session.advance()
        assert prefix.history.used == ("low:x",)
        assert prefix.history.spent == NS
        report = session.plan()
        reports.append(report)
        assert tuple(o.values[0].gain for o in report.options) == values
        assert session.snapshot() == prefix
        session.commit(report)
        frozen = session.finish()
        verify(frozen)
        assert frozen.history.used == ("low:x", key)
        assert frozen.history.spent == 3 * NS
        if key == "ref:x":
            assert frozen.returned == (("x",) if x else ())
        elif not y:
            assert frozen.returned == ("x",)
        else:
            assert frozen.returned == ("y", "x")[: frozen.task.query.limit]
    assert len(set(reports)) == 1


@pytest.mark.parametrize("protect", [False, True])
def test_law_specific_paired_differences(protect):
    session = feedback(protect=protect)
    session.advance()
    report = session.plan()
    baseline = report.options[0]
    z = next(o for o in report.options if o.program.name == "ref:z")
    assert tuple(v.gain - b.gain for v, b in zip(z.values, baseline.values, strict=True)) == (
        F(3, 5),
        -F(3, 5),
    )
    assert not z.issues and z.protection == ("adverse: negative_delta",)
    assert report.nominal == z.program
    assert report.protected == baseline.program
    assert report.selected == (baseline.program if protect else z.program)
    assert report.reason == ("protection" if protect else "higher_model_value")


@pytest.mark.parametrize("p_hit", [F(9, 10), F(3, 10)])
@pytest.mark.parametrize("limit", [1, 2])
def test_whole_program_hit_counts_under_fixed_law(p_hit, limit):
    totals = [F(), F(), F()]
    for x, y, z in product(range(2), repeat=3):
        pz = p_hit if x else F(1, 10)
        mass = F(1, 2) * (F(3, 5) if y else F(2, 5)) * (pz if z else 1 - pz)
        for i in range(3):
            session = feedback(protect=i == 2, limit=limit, x=x, y=y, z=z)
            session.advance()
            if i:
                session.commit(session.plan())
            s = session.finish()
            assert s.history.spent == NS * (1 if limit == 1 and x else 2)
            totals[i] += mass * len(s.returned)
    if limit == 1:
        assert totals == [F(4, 5)] * 3
    else:
        assert totals == [F(11, 10), F(4, 5) + p_hit / 2, F(11, 10)]


@pytest.mark.parametrize(
    "kwargs,reason,keys,spent",
    [
        ({"budget": 8}, "hard_cap", ("ref:x", "ref:y"), 8),
        ({}, "higher_model_value", ("s1:xy",), 2),
        ({"opened": True}, "higher_model_value", ("s1:xy", "ref:x", "ref:y"), 10),
        ({"direct_only": True}, "incumbent_tied_or_better", ("ref:x", "ref:y"), 8),
    ],
)
def test_conditional_cost_and_hard_completion(kwargs, reason, keys, spent):
    session = coverage(**kwargs)
    report = session.plan()
    base, group = report.options
    assert base.values[0].cost_ns == 8 * NS
    assert group.values[0].cost_ns == (10 if kwargs.get("direct_only") else 4) * NS
    assert group.values[0].reference_gap == 0
    assert group.order.reserve_ns == 10 * NS
    assert report.reason == reason
    session.commit(report)
    s = session.finish()
    verify(s)
    assert s.history.used == keys and s.history.spent == spent * NS
    assert s.returned == (("x",) if kwargs.get("opened") else ())
    assert not s.history.pending and not s.history.unfulfilled


def test_zero_open_mass_does_not_buy_a_smaller_reservation():
    s = coverage(budget=8).snapshot()
    law = Law("always closed", s.laws[0].worlds[:1])
    session = Session(s.task, backend(s.task, law.worlds[0].responses), s.baseline, (law,))
    report = session.plan()
    group = report.options[1]
    assert group.values[0].cost_ns == 2 * NS
    assert group.issues == ("reserve_exceeds_cap",)
    assert report.selected == s.baseline


def test_cheaper_gate_failing_quality_is_excluded():
    s = coverage().snapshot()
    closed, opened = s.laws[0].worlds
    missed = World(1, (*opened.responses[:2], binary("s1:xy", 0)))
    law = Law("noisy", (closed, missed))
    session = Session(s.task, backend(s.task, missed.responses), s.baseline, (law,))
    report = session.plan()
    group = report.options[1]
    assert group.values[0].reference_gap == -F(1, 2)
    assert group.values[0].cost_ns == 2 * NS
    assert group.issues == ("noisy: below_reference",)
    assert report.selected == s.baseline


def test_unknown_support_is_not_zero_or_an_optimality_claim():
    s = feedback().snapshot()
    law = Law(
        "miss only", tuple(w for w in s.laws[0].worlds if not w.responses[0].probabilities[1])
    )
    target = tuple(binary(k, 1) for k in ("ref:x", "ref:y", "ref:z"))
    session = Session(s.task, backend(s.task, target), s.baseline, (law,))
    session.advance()
    report = session.plan()
    assert report.reason == "incumbent_unpriced"
    assert report.options[0].values == (None,)
    assert "outside model support" in report.options[0].issues[0]
    session.commit(report)
    assert session.finish().history.used == ("ref:x", "ref:y")


def test_missing_adverse_statistic_only_blocks_protection():
    s = feedback().snapshot()
    target = tuple(binary(k, 1) for k in ("ref:x", "ref:y", "ref:z"))
    incomplete = Law("partial", (World(1, target[:2]),))
    for risk in ("expected", "protected"):
        task = replace(s.task, risk=risk)
        session = Session(task, backend(task, target), fixed(task), (s.laws[0], incomplete))
        session.advance()
        report = session.plan()
        assert report.options[-1].values[1] is None
        assert report.nominal.name == "ref:z" and report.protected == s.baseline
        assert report.selected == (report.nominal if risk == "expected" else report.protected)
