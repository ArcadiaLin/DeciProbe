"""Cross-module route regressions independent of the choice of map or value kernel."""

from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.runtime.check import check
from round6.runtime.session import run
from round6.runtime.trace_io import dump, load_and_check
from round6.validation.test_mixed_groups import _margins, _stats
from system.v2.contract import Budgets, QueryContract


def test_compare_nominal_prices_even_when_reservations_are_inflated():
    b, cat, c = make_domain(4)
    ref = TIERS[-1]
    # All groups open regardless of their positive count. No verification saving.
    stats = _stats(_margins([(4, i, 2, i) for i in (0, 1, 2)]), 4, "S1")
    cat.structures["S1", ref, 4] = stats
    cat.version = cat.digest()
    j = Job(
        Requirements(QueryContract(budgets=Budgets(exec=100)), "logical", goal="cost"),
        Controls(widths=(1,), tiers=(ref,), groups=("S1",), detail=True),
        Guarantees((ref,), 2, "sim"),
    )
    d = run(j, b, cat, c, Endpoint(c, lambda a: 1, ratio=2))
    assert d.cost == 64 and all(w["phase"] == "cover" for w in d.waves)
    s0, s1 = d.routes[0]["menu"]
    assert s0["objective_value"] == 0
    assert s1["facts"]["nominal_release_s"] == 32
    assert s1["objective_value"] == pytest.approx(32 - 41.4)
    assert s1["reserve_change_ns"] == -18_800_000_000
    assert load_and_check(dump(j, b, cat, c, d), j, b, cat, c).valid


def test_unreachable_items_do_not_create_scan_capacity():
    outcomes = []
    for n in (2, 4):
        b, cat, c = make_domain(n, groups=False)
        domain = (
            (b.candidates[0].candidate_id, TIERS[1]),
            (b.candidates[1].candidate_id, TIERS[-1]),
        )
        b = replace(b, actions=tuple(a for a in b.actions if (a.members[0], a.tier) in domain))
        j = Job(Requirements(QueryContract(l_fn=0, budgets=Budgets(exec=8))), Controls(widths=(1,)))
        d = run(j, b, cat, c, Endpoint(c, response(2)))
        head = d.routes[0]
        outcomes.append((head["winner"]["name"], head["lambda"]))
        assert head["winner"]["capacity"] == 1
        check(j, b, cat, c, d)
    assert outcomes[0] == outcomes[1] and "tdec_9b" in outcomes[1][0]


def test_frozen_utility_can_eliminate_every_affordable_scan():
    b, cat, c = make_domain(2, groups=False)
    cat.selectivity_prior = 5 / 8
    cat.selectivity_n = 8
    cat.signal[TIERS[0]] = {
        0: np.array([0.5, 0.5, 0.75]),
        1: np.array([0.5, 0.5, 0.75, 0.75, 0.75]),
    }
    cat.version = cat.digest()
    j = Job(
        Requirements(QueryContract(limit=1, utility_floor=-1, budgets=Budgets(exec=2.61))),
        Controls(tiers=TIERS[:1], price=0.1, detail=True),
    )
    for enabled in (False, True):
        job = replace(j, controls=replace(j.controls, terminal=enabled))
        d = run(job, b, cat, c, Endpoint(c, lambda a: 0.75))
        assert d.valid and not d.returned
        check(job, b, cat, c, d)
        top = d.routes[0]
        assert top["terminal"] == enabled and top["lambda"] == 0.1
        if enabled:
            assert not d.waves and d.cost == 0
            assert all(x["facts"]["floor"]["upper"] == 0 for x in top["menu"])
        else:
            assert d.cost == 2.6 and top["winner"]["value"] == 1.0625
        assert load_and_check(dump(job, b, cat, c, d), job, b, cat, c).valid


def test_trace_binds_exogenous_price_and_gate_obligations():
    b, cat, c = make_domain(4)
    j = Job(Requirements(QueryContract(budgets=Budgets(exec=20))), Controls(groups=(), price=0.025))
    d = run(j, b, cat, c, Endpoint(c, response(1)))
    check(j, b, cat, c, d)
    for fault in ("lambda", "joint", "net"):
        trial = deepcopy(d)
        h = trial.routes[0]
        win = h["winner"]
        if fault == "lambda":
            h["lambda"] = 500
        elif fault == "joint":
            win.update(joint_lower=True, net=1e10, objective_value=1e10)
        else:
            win.update(value=-1, per_second=-1 / win["expected_s"])
            win["net"] = win["objective_value"] = -1 - h["lambda"] * win["expected_s"]
        with pytest.raises(ValueError):
            check(j, b, cat, c, trial)

    q = QueryContract(l_fn=0, utility_floor=0, budgets=Budgets(exec=100))
    job = Job(
        Requirements(q),
        Controls(widths=(1,), tiers=TIERS[-1:], groups=("S1",), price=0),
        Guarantees(TIERS[-1:]),
    )
    d = run(job, b, cat, c, Endpoint(c, response(2)))
    assert d.waves[0]["phase"] == "group"
    check(job, b, cat, c, d)
    wrong = replace(job, guarantees=Guarantees())
    d.stats["query"] = asdict(wrong)
    with pytest.raises(ValueError, match="gate forbidden"):
        check(wrong, b, cat, c, d)


def test_large_noninteger_gain_preserves_discrete_concavity():
    b, cat, c = make_domain(8)
    q = QueryContract(r_tp=9999999.33, budgets=Budgets(exec=200))
    j = Job(Requirements(q), Controls(widths=(1, 2), tiers=TIERS[-1:], groups=("S1",), price=0))
    d = run(j, b, cat, c, Endpoint(c, response(3)))
    assert d.valid and d.waves
    check(j, b, cat, c, d)
    load_and_check(dump(j, b, cat, c, d), j, b, cat, c)
