"""T140. Joint enumeration with actual R6 Feedback and post-wave freeze on synthetic data."""

import json
from dataclasses import replace
from fractions import Fraction as Q
from itertools import product
from math import comb, prod
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain
from round6.contracts.query import Controls, Job, Requirements
from round6.operators.board import Board
from round6.optimizer.floor_value import floor_delta
from round6.runtime.check import check
from round6.runtime.finish import freeze
from round6.runtime.session import run
from round6.statistics.behavior import MissingEvidence
from round6.statistics.feedback import Feedback
from system.v2.catalog import TransitionTable
from system.v2.contract import Budgets, QueryContract
from system.v2.utility import platt

LO, MID, _, REF = TIERS
RAW = ((0.1, 0.75), (0.5, 0.875))
BINS = (((0.5, 0.75), (0.1, 0.875)), ((0.1, 0.875), (0.1, 0.5)))


def _make(n, q, old=(), *, raw=RAW, eligibility="direct", slope=1.0, prior=0.25, theta=None):
    public, cat, costs = make_domain(n, groups=False)
    cat.selectivity_prior = prior
    cat.platt[MID] = (slope, 0.0)

    def calibrated(row):
        return {y: np.array([platt(p, slope, 0.0) for p in row[y]]) for y in (0, 1)}

    cat.signal[MID] = calibrated(raw)
    cat.transitions[LO, MID] = TransitionTable(
        (0.0, 0.5, 1.0), [calibrated(row) for row in BINS], calibrated(raw)
    )
    cat.version = cat.digest()
    cfg = Controls(rank_work=None, groups=())
    job = Job(Requirements(q, eligibility=eligibility), cfg)
    board = Board(job, public, cat, costs)

    def replay():
        e = Feedback(board)
        e.assign()
        for ix, tier, x in old:
            e.direct(board.point[tier, board.ids[ix]], x, 1, "scan")
        if theta is not None:
            e.store.set_map("all", MID, *theta, 1)
        return e

    return SimpleNamespace(
        q=q, cfg=cfg, b=board, e=replay(), replay=replay, raw=raw, backup=SimpleNamespace(jobs={})
    )


def _actions(p, tier, *idx):
    return tuple(p.b.point[tier, p.b.ids[j]] for j in idx)


def _enumerate(p, actions):
    """Enumerate reference bits and raw scores. Keep the production freeze independent of T140."""
    e, q = p.e, p.q
    before = freeze(p.b, e)
    assert before.met
    baseline = sum((Q(e.store.index.gain(i)) for i in before.returned), Q())

    def worlds(a):
        i = a.members[0]
        it = e.store.items[i]
        pi = Q(e.pi("all") if it.best is None else it.p)
        for y, prob in ((0, 1 - pi), (1, pi)):
            if not prob:
                continue
            if a.tier == REF:
                raw = [float(y)]
            elif it.best is None:
                raw = p.raw[y]
            else:
                raw = BINS[int(it.p0 >= 0.5)][y]
            for score in raw:
                yield prob / len(raw), y, score

    total = Q()
    for world in product(*(worlds(a) for a in actions)):
        after, pay = p.replay(), {}
        for a, (_, y, score) in zip(actions, world, strict=True):
            after.direct(a, score, 2, "scan")
            pay[a.members[0]] = Q(q.A if y else -q.F)
        terminal = freeze(p.b, after)
        assert terminal.met
        value = sum(
            (pay[i] if i in pay else Q(e.store.index.gain(i)) for i in terminal.returned), Q()
        )
        total += prod(x[0] for x in world) * value
    return total - baseline


def _verify(p, actions):
    expected = _enumerate(p, actions)
    methods = set()
    old_index = tuple(p.e.store.index._pos)
    for budget in (0, 10, 64, 100_000, None):
        p.cfg = replace(p.cfg, rank_work=budget)
        v = floor_delta(p, actions, "all")
        assert v.lower <= v.exact_lower <= expected <= v.exact_upper <= v.upper
        assert budget is None or v.work <= budget
        assert budget is not None or v.exact
        methods.add(v.method)
        json.dumps(v.report(), allow_nan=False)
    assert old_index == tuple(p.e.store.index._pos)
    return methods


def test_multi_score_cannot_enter_and_pricing_is_external():
    q = QueryContract(limit=1, utility_floor=-1)
    raw = ((0.5, 0.5, 0.75), (0.5, 0.5, 0.75, 0.75, 0.75))
    p = _make(2, q, raw=raw, prior=0.625)
    actions = _actions(p, MID, 0, 1)
    assert _verify(p, actions) == {"quota_no_slots"}
    result = floor_delta(p, actions, "all")
    assert result.exact_lower == result.exact_upper == 0
    for price, terminal in product((None, 0, 0.1, 10), (False, True)):
        p.cfg = replace(p.cfg, price=price, terminal=terminal)
        assert floor_delta(p, actions, "all") == result


def test_terminal_route_retains_explicit_price_and_can_stop_without_a_receipt():
    public, cat, costs = make_domain(2, groups=False)
    cat.selectivity_prior = 0.625
    cat.signal[LO] = {0: np.array([0.5, 0.5, 0.75]), 1: np.array([0.5, 0.5, 0.75, 0.75, 0.75])}
    cat.version = cat.digest()
    q = QueryContract(limit=1, utility_floor=-1, budgets=Budgets(exec=2.61))
    cfg = Controls(tiers=(LO,), groups=(), widths=(1, 2), detail=True, price=0.1)
    job = Job(Requirements(q), cfg)
    result = run(job, public, cat, costs, Endpoint(costs, lambda a: pytest.fail(a.key)))
    check(job, public, cat, costs, result)
    assert result.cost == 0 and not result.waves
    record = result.routes[0]
    assert record["lambda"] == 0.1 and record["terminal"] and record["winner"] is None
    assert len(record["menu"]) == 2
    for offer in record["menu"]:
        assert offer["facts"]["floor"]["exact"] and offer["value"] == 0


def test_nonmonotone_floor_can_require_a_joint_hit():
    # h(0), h(1), h(2) = -6, -7, -5. One admission fails, two pass again.
    q = QueryContract(limit=2, utility_floor=-6, l_fn=3)
    p = _make(3, q, raw=((0.1,), (0.75,)))
    actions = _actions(p, MID, 0, 1)
    assert floor_delta(p, actions, "all").exact_lower == Q(8, 16)
    methods = _verify(p, actions)
    assert {"gap_count_bounds", "gap_count_bounds_support", "gap_interpolation"} <= methods
    # Here the short quota is 1, the long one 3. Both depend on actual score order.
    q = QueryContract(limit=3, utility_floor=-10, l_fn=3)
    p = _make(5, q, ((1, LO, 0.75), (3, LO, 0.2)))
    assert "gap_interpolation" in _verify(p, _actions(p, MID, 0, 3, 4))


def test_reference_negative_can_unlock_the_existing_low_queue():
    p = _make(3, QueryContract(limit=2, utility_floor=-2), ((0, LO, 0.75), (1, LO, 0.75)))
    a = _actions(p, REF, 2)
    assert not freeze(p.b, p.e).returned
    assert floor_delta(p, a, "all").lower > 2.49
    assert _verify(p, a) == {"reference_count"}


def test_large_gap_uses_only_a_count_distribution_under_the_work_cap():
    # With a 64-slot quota, a suffix reappears at 43. Both classes give
    # the same score law, so a selected item has signed value 1/2 on average.
    q = QueryContract(limit=64, utility_floor=-256, l_fn=4)
    row = (0.01, 0.875) * 500
    p = _make(96, q, raw=(row, row))
    p.cfg = replace(p.cfg, rank_work=100_000)
    v = floor_delta(p, _actions(p, MID, *range(64)), "all")
    expected = Q(sum(s * comb(64, s) for s in range(43, 65)), 2**65)
    assert v.method == "gap_count_bounds" and v.work == 2144
    assert v.exact_lower <= expected <= v.exact_upper


def test_signed_interpolation_on_both_prefixes():
    rng = Random(14025)
    count = 0
    for _ in range(32):
        q = QueryContract(limit=3, utility_floor=-10, l_fn=3)
        old = [(1, LO, rng.choice((0.3, 0.5, 0.75)))]
        old += [(i, LO, rng.choice((0.1, 0.5, 0.9))) for i in (0, 2, 4) if rng.randrange(2)]
        p = _make(
            5,
            q,
            old,
            prior=rng.choice((0.125, 0.25, 0.625)),
            raw=((0.01, 0.875), (0.1, 0.5)),
            theta=rng.choice((None, (0.1, -0.05))),
        )
        count += "gap_interpolation" in _verify(p, _actions(p, MID, 0, 2, 4))
    assert count == 32


def test_tied_zero_reference_negatives_and_belief_mismatch():
    q = QueryContract(limit=1, utility_floor=-1, l_fp=0)
    p = _make(2, q, ((0, REF, 0.0),), raw=((0.0,), (0.0,)), slope=100.0)
    actions = _actions(p, MID, 1)
    _verify(p, actions)
    # One known zero-ranked negative occupies the original index before freeze.
    assert floor_delta(p, actions, "all").exact_upper == 0
    p = _make(2, q, ((1, REF, 0.0),), raw=((0.0,), (0.0,)), slope=100.0)
    actions = _actions(p, MID, 0)
    _verify(p, actions)
    assert floor_delta(p, actions, "all").exact_lower > 0


def test_against_independent_freezes():
    rng = Random(14024)
    methods = set()
    for _ in range(144):
        n = rng.randrange(1, 8)
        k = rng.choice((None, 0, 1, 2, 3, n + 1))
        r, f, h = rng.choice(((1, 1, 1), (1, 0, 2), (2, 5, 0), (1, 1, 3), (0.6, 0.2, 0.5)))
        m = min(n, k if k is not None else n)
        margin = rng.choice((0.01, 1, 3))
        params = (
            {"utility_floor": -h * m - margin}
            if rng.randrange(2)
            else {"epsilon_ref": (r + h) * m + margin}
        )
        q = QueryContract(limit=k, r_tp=r, l_fp=f, l_fn=h, **params)
        target = rng.sample(range(n), rng.randint(1, min(n, 3)))
        old = []
        for i in range(n):
            if i not in target and rng.randrange(3) == 0:
                old.append((i, REF, rng.choice((0.0, 1.0))))
            elif rng.randrange(2):
                old.append((i, LO, rng.choice((0.125, 0.5, 0.75, 0.875))))
        p = _make(
            n,
            q,
            old,
            prior=rng.choice((0.0, 0.25, 0.625, 1.0)),
            eligibility=rng.choice(("reference", "direct", "direct", "direct")),
            theta=rng.choice((None, (0.2, -0.4))),
        )
        methods.update(_verify(p, _actions(p, rng.choice((MID, MID, REF)), *target)))
    assert {"reference_count", "no_admission", "quota_rank_sweep"} <= methods


def test_uncovered_inputs_are_explicit():
    p = _make(2, QueryContract(utility_floor=0))
    with pytest.raises(MissingEvidence, match="known positives"):
        floor_delta(p, _actions(p, REF, 0), "all")
    p = _make(3, QueryContract(epsilon_ref=6), ((0, LO, 0.5), (1, LO, 0.2), (2, LO, 0.8)))
    with pytest.raises(MissingEvidence, match="homogeneous"):
        floor_delta(p, _actions(p, REF, 0) + _actions(p, MID, 1), "all")
    p.cfg = replace(p.cfg, local_map=True)
    assert floor_delta(p, _actions(p, REF, 0), "all").exact
    p.cfg = replace(p.cfg, reuse_min_pairs=2)
    with pytest.raises(MissingEvidence, match="MAP"):
        floor_delta(p, _actions(p, REF, 0, 1), "all")
    p.backup.jobs = {0: 1}
    with pytest.raises(MissingEvidence, match="outstanding"):
        floor_delta(p, _actions(p, MID, 0), "all")
