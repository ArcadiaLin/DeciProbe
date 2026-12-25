"""Positive traces and individual path corruptions, entirely synthetic."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from experiments.v3_unified.check_path import verify
from experiments.v3_unified.data import Receipts
from system.v2.contract import Budgets, Pool, QueryContract, ReferenceProtocol
from system.v3.contract import Contract
from system.v3.unified.domain import Groups, Mapping, Menu, compile_query
from system.v3.unified.session import Session


def fixture(
    *,
    coverage="best_effort",
    k=None,
    evidence="any_direct",
    total=10_000,
    tune=50,
    tie="ge",
    eps=None,
):
    n = 12
    keys = tuple(f"key-{n - i:02}" for i in range(n))
    members = ((0, 2, 1), (5, 3, 4), (6, 7), (8, 9), (10, 11), (2, 3))
    costs = {t: np.full((n, 64), (t + 1) * 3, dtype=np.int64) for t in range(3)}
    # At width two the two most expensive members exceed every complete
    # wave. A realized empty or narrow branch cannot justify a smaller hold.
    costs[0][1, 1], costs[0][3, 1] = 20, 34
    costs[0][0, 3] = 37
    fees = {
        (t, kind): np.full((len(members), 64), 5 + t, dtype=np.int64)
        for t in range(3)
        for kind in ("S1", "S2")
    }
    menu = Menu(
        keys,
        np.zeros(n),
        {0: np.arange(n)},
        ("lo", "mid", "tdec_9b"),
        costs,
        Groups(members, tuple(range(5, 11)), fees),
    )
    budgets = Budgets(
        exec=2 * total / 1e9, tune=tune / 1e9, pools=(Pool("joint", ("exec", "tune"), total / 1e9),)
    )
    q = QueryContract(
        limit=k,
        l_fn=0.0,
        budgets=budgets,
        epsilon_ref=eps,
        reference=ReferenceProtocol(tie_rule=tie),
    )
    p = compile_query(Contract(q, coverage, evidence))
    mapping = Mapping(2, {0: (1.0, 0.0), 1: (1.0, 0.0)}, ge=tie == "ge")
    s0 = {0: np.full(n, 0.5), 1: np.full(n, 0.6), 2: np.full(n, 0.5)}
    s1 = (0.5, 0.495, 0.01, 1, 0.99, None)
    s2 = (
        None,
        None,
        (0.05, 0.0, 0.9, 0.05),
        (0.91, 0.09, 0.0, 0.0),
        (0.90, 0.05, 0.04, 0.01),
        (0.5, 0.5, 0, 0),
    )
    receipts = Receipts(s0, {(t, kind): s1 if kind == "S1" else s2 for t, kind in fees})
    return p, menu, mapping, receipts


def fresh(env):
    p, menu, mapping, receipts = env
    return Session(p, menu, mapping, 0, receipts)


def change(frozen, j, **fields):
    waves = list(frozen.waves)
    waves[j] = waves[j]._replace(**fields)
    return replace(frozen, waves=tuple(waves))


def reject(env, *corruptions):
    for frozen in corruptions:
        with pytest.raises(ValueError):
            verify(*env, frozen)


def test_all_branches_feedback_order_and_escrow_against_exhaustive_subsets():
    env = fixture(coverage="logical_full")
    s = fresh(env)
    s.check_groups("S1", 0, [0, 1], hold=41)
    s.check_groups("S2", 1, [2, 3, 4])
    f = s.finish("complete_cover")
    assert f.waves[1].ids == (0, 2, 1) and f.waves[3].ids == (7, 10, 11)
    assert f.judged == 6 and f.closed == 6
    worst = max(
        sum(int(s.menu.costs[0][i, w - 1]) for i in part)
        for w in range(1, 7)
        for part in combinations(range(6), w)
    )
    assert f.waves[0].hold == 41 + worst == 95
    assert verify(*env, f) is None
    reject(
        env,
        change(f, 0, hold=worst - 1),
        change(f, 0, ids=(0, 5)),
        change(f, 0, kind="S4"),
        change(f, 1, purpose="scan"),
        change(f, 1, tier=1),
        change(f, 1, hold=40),
        change(f, 1, ids=(0, 1, 2)),
        change(f, 2, ids=(2, 3, 3)),
        change(f, 3, ids=(6, 10, 11)),
        replace(f, waves=f.waves[:-1]),
        replace(f, closed=f.closed - 1),
        replace(f, events=({"kind": "note", "after": 1},)),
    )
    reject(fixture(coverage="direct_full"), f)
    reject(fixture(coverage="reference_full"), f)


@pytest.mark.parametrize("kind,g", [("S1", 5), ("S2", 0), ("S2", 5)])
def test_missing_group_readouts_and_none_ties_expand(kind, g):
    env = fixture()
    s = fresh(env)
    checked = s.check_groups(kind, 0, [g])
    assert tuple(checked) == s.menu.groups.members[g]
    f = s.finish("done")
    verify(*env, f)
    reject(env, change(f, 1, ids=(int(checked[0]),)))


def test_closed_groups_unpaid_scores_and_stale_members():
    env = fixture()
    s = fresh(env)
    s.check_groups("S2", 0, [3])
    s.dispatch(0, [0, 1])
    f = s.finish("done")
    assert f.closed == 2
    env[-1].s0[0][2:] = np.nan  # Unpaid addresses must remain irrelevant.
    verify(*env, f)
    reject(
        env,
        change(f, 0, hold=0),
        change(f, 1, ids=(8, 9)),
        replace(f, waves=f.waves + f.waves[:1]),
        replace(f, waves=f.waves + f.waves[1:]),
    )
    env[-1].s0[0][0] = np.nan
    reject(env, f)


def test_chained_upgrade_anchor_caps_and_final_mapping_after_same_wave():
    env = fixture(k=3, tune=9)
    p, menu, base, backend = env
    s = fresh(env)
    s.dispatch(0, [0, 1, 2, 3], "probe")
    s.dispatch(1, [1, 2], "upgrade")
    s.log("information", anchor=2)
    s.dispatch(2, [2], "anchor")
    s.recalibrate(replace(base, coefficients={0: (1.0, -3.0), 1: (1.0, 0.0)}))
    s.recalibrate(replace(base, coefficients={0: (1.0, 3.0), 1: (1.0, 0.0)}))
    f = s.finish("quota_filled")
    assert f.tune == 9 and f.result == (2, 3, 0)
    assert [e["after"] for e in f.events] == [2, 3, 3]
    verify(*env, f)
    reject(
        env,
        change(f, 0, purpose="upgrade"),
        change(f, 1, tier=0),
        change(f, 1, purpose="anchor"),
        change(f, 1, ids=(2, 4)),
        change(f, 2, ids=(1,)),
        change(f, 2, purpose="upgrade"),
        replace(f, events=f.events[:-1]),
        replace(f, events=tuple(reversed(f.events))),
        replace(f, events=f.events + (dict(f.events[-1], after=4),)),
        replace(f, events=f.events + (dict(f.events[-1], coefficients={"1": [1, 0]}),)),
        replace(f, result=(2, 0, 3)),
        replace(f, result=(2, 3)),
        replace(f, result=(2, 3, 0, 1)),
        replace(f, tune=0),
        replace(f, spent=f.spent - 1),
        replace(f, judged=7),
    )
    reject((p, menu.restrict((0, 1)), base, backend), f)
    reject((p, menu, replace(base, ge=False), backend), f)
    reject(fixture(k=3, tune=8), f)
    reject(fixture(k=3, total=f.spent - 1), f)
    reject(fixture(k=3, evidence="reference_only"), f)
    verify(*fixture(k=3, total=f.spent), f)


@pytest.mark.parametrize("tie,expected", [("ge", (2,)), ("gt", ())])
def test_reference_ties_and_unsorted_original_keys(tie, expected):
    env = fixture(k=1, evidence="reference_only", tie=tie)
    s = fresh(env)
    s.dispatch(0, [3, 4])
    s.dispatch(2, [1, 2])
    f = s.finish("done")
    assert f.result == expected
    verify(*env, f)
    reject(env, replace(f, result=(1,)), replace(f, result=(4,)))


def test_funded_primary_suffix_and_actual_width_are_recomputed():
    env = fixture(coverage="direct_full", eps=3)
    s = fresh(env)
    s.dispatch(0, [0, 1, 2, 3], hold=48)
    s.dispatch(1, np.arange(4, 12))
    s.log("primary", hold=94, counts={"S0/0": 4, "S0/1": 8})
    f = s.finish("complete_cover", forecast=2)
    verify(*env, f)
    reject(
        env,
        change(f, 0, hold=47),
        change(f, 0, hold=10_000),
        change(f, 0, hold=-1),
        change(f, 0, fee=12),
        change(f, 0, ids=(0, 0, 1, 2)),
        change(f, 0, ids=(0, -1, 1, 2)),
        change(f, 0, ids=(0, 12, 1, 2)),
        change(f, 0, ids=(0, True, 3, 2)),
        change(f, 1, purpose="verify"),
        replace(f, events=(dict(f.events[0], hold=93),)),
        replace(f, forecast=3.1),
        replace(f, forecast=float("nan")),
    )
    s = fresh(fixture())
    s.dispatch(0, [3])
    reject(env, s.finish("partial"))


def test_decision_hold_and_immutable_raw_reads_without_session_methods(monkeypatch):
    env = fixture()
    s = fresh(env)
    s.log("decision", tier=1, source="scan", reserve=12)
    s.dispatch(1, [4, 5])
    f = s.finish("done")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the checker must reconstruct independently")

    monkeypatch.setattr(Receipts, "__call__", forbidden)
    monkeypatch.setattr(Session, "__init__", forbidden)
    monkeypatch.setattr(Mapping, "apply", forbidden)
    monkeypatch.setattr("system.v3.unified.domain.admission", forbidden)
    verify(*env, f)
    reject(
        env,
        replace(f, events=(dict(f.events[0], reserve=11),)),
        replace(f, stop="reference_saturated"),
        replace(f, stop="limit_zero"),
        replace(f, stop="quota_filled"),
    )
