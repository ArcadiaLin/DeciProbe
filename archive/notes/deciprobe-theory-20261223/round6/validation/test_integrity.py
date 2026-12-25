"""Binding of the simulated policy, selection evidence and independent audit draw."""

from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction as F
from itertools import product

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.contracts.config import split_total
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.examples import presets, switch_case, synthetic_world
from round6.host import query, verify_document
from round6.optimizer.portfolio import Strategy, compare, dispatch
from round6.runtime.ledger import cap
from system.v2.contract import Budgets, QueryContract


def test_preserve_all_discrete_ticks_and_validate_shares():
    for budget, share in product((0, 0.000000009, 8, 9.97), (0, 0.1, 0.2, 0.7)):
        b = split_total(budget, tune_share=share, part_share=0.1, audit_share=0.2)
        assert cap(budget) == sum(cap(getattr(b, k)) for k in ("exec", "tune", "part", "audit"))
    with pytest.raises(ValueError):
        split_total(5, tune_share=0.2, part_share=0.8000000000000002)
    with pytest.raises(ValueError):
        split_total(5, tune_share=True)


def test_same_name_program_substitution_and_mutable_aliases_are_rejected():
    j, b, cat, c, plans, worlds = switch_case()
    choice = compare(j, b, cat, c, plans, worlds, adapt=("p1t1", "p1t2"))
    end = Endpoint(c, response(0))
    with pytest.raises(ValueError, match="immutable"):
        replace(choice.selected.controls, reactions=list(choice.selected.controls.reactions))
    changed = replace(choice.selected, controls=plans[0].controls)
    for other in (replace(choice, selected=changed), replace(choice, quality_scope="model")):
        with pytest.raises(ValueError, match="changed"):
            dispatch(other, b, cat, c, end)
    pairs = list(b.candidates[0].features)
    bb = replace(b, candidates=(replace(b.candidates[0], features=pairs), *b.candidates[1:]))
    trial = compare(j, bb, cat, c, plans, worlds, adapt=("p1t1", "p1t2"))
    pairs[0] = ("bm25", 33.0)
    with pytest.raises(ValueError, match="changed"):
        dispatch(trial, bb, cat, c, end)
    c._cache[TIERS[0], "S0", 100, 1] = 7
    with pytest.raises(ValueError, match="changed"):
        dispatch(choice, b, cat, c, end)
    assert not end.used


def test_reference_is_evaluated_on_the_wire_score():
    b, cat, c = make_domain(1, groups=False)
    w = synthetic_world(b, 1)
    j = Job(Requirements(QueryContract()), Controls(tiers=TIERS[-1:]))
    plans = (Strategy("ref", j.controls),)

    def altered(value):
        return replace(
            w, answers=tuple((k, value if k.endswith(TIERS[-1]) else v) for k, v in w.answers)
        )

    assert w.reference[0][1] == 0
    for score in (F(1, 2) - F(1, 10**20), Decimal(0)):
        with pytest.raises(ValueError):
            compare(j, b, cat, c, plans, (altered(score),))


def test_menu_trace_rechecks_the_hypotheses_and_selection():
    x = query(presets()["expectation"], execute=True, trace=True)
    assert verify_document(x)["selection_verified"]
    for key in ("cost", "name", "probabilities"):
        bad = deepcopy(x)
        if key == "cost":
            bad["portfolio"]["selection"]["value"] = "1000"
        elif key == "name":
            bad["selected"] = bad["portfolio"]["selection"]["name"] = "invented"
        else:
            bad["risk_request"]["probabilities"] = ["0", "1"]
        with pytest.raises(ValueError, match="model selection"):
            verify_document(bad)


def test_audit_seed_cannot_change_the_model_selection_or_sample_before_freeze():
    b, cat, c = make_domain(12, groups=False)
    q = QueryContract(budgets=Budgets(exec=8, audit=64))
    cfg = Controls(groups=(), widths=(1,))
    plans = tuple(Strategy(t, replace(cfg, tiers=(t, TIERS[-1]))) for t in TIERS[:2])
    worlds = tuple(synthetic_world(b, k) for k in (7, 8))
    selections = []
    for s in (14, 62, 138):
        j = Job(
            Requirements(q, audit_n=8, audit_seed=s, audit_delta=0.05), cfg, Guarantees(TIERS[-1:])
        )
        x = compare(j, b, cat, c, plans, worlds, mode="regret")
        assert all(row["audit"]["expected_ns"] == "64000000000" for row in x.rows)
        selections.append(x.result)
        r = dispatch(x, b, cat, c, Endpoint(c, response(3)))
        assert r.valid and r.audit["status"] == "BOUND"
        assert r.spent_ns["audit"] == 64 * 10**9
    assert len(set(selections)) == 1


def test_frozen_candidates_share_the_authorized_executable_domain():
    from round6.optimizer.library import library

    b, cat, c = make_domain(1, groups=False)
    # Context failure is not an observed negative. The unavailable key has
    # no response even in this hypothesis and cannot disable a legal 9B plan.
    bad = replace(b.actions[0], tokens=50000)
    bb = replace(b, actions=(bad, *b.actions[1:]))
    world = synthetic_world(bb, 2)
    w = replace(world, answers=world.answers[1:])
    j = Job(Requirements(QueryContract()), Controls(groups=()))
    menu = library(j, bb, cat, c)
    names = {s.name for s in menu}
    assert "fixed_9b" in names and "fixed_0p8b" not in names
    x = compare(j, bb, cat, c, (Strategy("fixed_9b"),), (w,))
    endpoint = Endpoint(c, response(2))
    dispatch(x, bb, cat, c, endpoint)
    assert endpoint.used == {b.actions[-1].key}
