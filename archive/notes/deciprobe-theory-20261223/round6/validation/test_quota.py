"""Independent complete hit-vector enumeration, including joint removal and backfill."""

from itertools import product
from math import inf
from random import Random
from types import SimpleNamespace

import pytest

from round6.optimizer.quota import Boundary, Hit, top_value
from system.v2.utility import AdmissionIndex


def enumerate_delta(old, k, hits, touched):
    total = 0.0
    n = None if k == inf else int(k)
    start = sum(sorted((g for g in old.values() if g >= 0), reverse=True)[:n])
    for outcomes in product((0, 1), repeat=len(hits)):
        mass = 1.0
        result = [(-g, cid, g) for cid, g in old.items() if cid not in touched and g >= 0]
        for x, a in zip(outcomes, hits, strict=True):
            mass *= a.probability if x else 1 - a.probability
            if x and a.rank >= 0:
                result.append((-a.rank, a.cid, a.payoff))
        total += mass * (sum(v for _, _, v in sorted(result)[:n]) - start)
    return total


def test_joint_backfill():
    rng = Random(20261224)
    for _ in range(1200):
        n = rng.randrange(1, 10)
        k = rng.choice((0, 1, 2, 4, 6, 10, inf))
        index = AdmissionIndex(k)
        old = {str(i): rng.randint(-1, 4) for i in range(n)}
        for i, v in old.items():
            index.update(i, v)
        touched = rng.sample([str(i) for i in range(n + 3)], rng.randint(1, 4))
        hits = [
            Hit(i, rng.choice((0.0, 0.25, 0.5, 1.0)), rng.randint(0, 4), rng.randint(-2, 5))
            for i in touched
        ]
        got = Boundary(SimpleNamespace(index=index), k, touched).delta(hits)
        assert got == pytest.approx(enumerate_delta(old, k, hits, touched), abs=1e-11)


def test_two_new_winners_share_last_slot():
    hits = [Hit(i, 0.5, 2.0, 2.0) for i in "ab"]
    assert top_value(hits, 1) == 1.5
    assert top_value(hits, 2) == 2.0
    with pytest.raises(ValueError):
        top_value(hits * 2, 1)


def test_reference_negative_zero_payoff_does_not_block_the_positive():
    from dataclasses import replace

    from round6.adapters.synthetic import TIERS, make_domain
    from round6.contracts.query import Controls, Job, Requirements
    from round6.runtime.session import Session
    from system.v2.contract import QueryContract

    b, c, t = make_domain(2, groups=False)
    c = replace(c, selectivity_prior=0.5, version="")
    q = QueryContract(limit=1, l_fp=0, l_fn=0)
    s = Session(Job(Requirements(q), Controls(tiers=TIERS[-1:])), b, c, t, None)
    value, _ = s.planner._direct_value(tuple(s.board.point.values()), "all")
    assert value == 0.75
