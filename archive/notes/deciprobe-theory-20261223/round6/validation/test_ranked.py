"""T134. Enumerate actual (reference bit, score) products and sort the entire result."""

from dataclasses import asdict, replace
from fractions import Fraction as Q
from itertools import product
from math import inf, prod
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from round6.optimizer.quota import Boundary, collapse
from round6.optimizer.ranked import Incumbents, Item, cdf_radius, compressed_cdf, ranked_delta
from round6.statistics.behavior import Behavior, MissingEvidence
from system.v2.catalog import Catalog, TransitionTable
from system.v2.catalog_build import compress
from system.v2.contract import ReferenceProtocol
from system.v2.utility import AdmissionIndex, logit, sigmoid


def _row(neg, pos):
    return {0: np.array(neg, dtype=float), 1: np.array(pos, dtype=float)}


def _catalog():
    cat = Catalog.cold_start(("low", "mid", "ref"), asdict(ReferenceProtocol(tier="ref")))
    cat.signal = {"mid": _row([0, 0.5, 0.75], [0.25, 0.75, 1])}
    # The second bin reverses the ranking. The first deliberately has fewer negatives.
    bins = [_row([0, 0.5], [0.25, 0.5, 0.875]), _row([0.5, 0.75, 1], [0, 0.25, 0.5])]
    pooled = _row([0, 0.5, 0.5, 0.75, 1], [0, 0.25, 0.25, 0.5, 0.5, 0.875])
    cat.transitions["low", "mid"] = TransitionTable((0.0, 0.5, 1.0), bins, pooled)
    cat.version = cat.digest()
    return cat


def _boundary(old, k, items):
    index = AdmissionIndex(k)
    for cid, value in old.items():
        index.update(cid, value)
    return Boundary(SimpleNamespace(index=index), k, [it.cid for it in items])


def _enumerate(old, k, items, rows, a, f, theta=None, old_values=None):
    """No use of Boundary thresholds, model estimates, or compressed candidates."""

    def outcomes(it, row):
        for y in (0, 1):
            p = Q(float(it.p))
            if not y:
                p = 1 - p
            if p:
                for v in row[y]:
                    x = float(v)
                    if theta is not None:
                        x = sigmoid((1 + theta[0]) * logit(x) + theta[1])
                    yield (p / len(row[y]), it.cid, a * x - f * (1 - x), a if y else -f)

    def top(ranked):
        limit = None if k == inf else k
        return sum((Q(v) for _, _, v in sorted(ranked)[:limit]), Q())

    values = old if old_values is None else old_values
    before = [(-v, i, values[i]) for i, v in old.items() if v is not None and v >= 0]
    fixed = [r for r in before if r[1] not in {it.cid for it in items}]
    total = Q()
    for world in product(*(outcomes(it, row) for it, row in zip(items, rows, strict=True))):
        prob = prod(p for p, *_ in world)
        eligible = [(-rank, i, value) for _, i, rank, value in world if rank >= 0]
        total += prob * top(fixed + eligible)
    return total - top(before)


def test_independent_sorting_and_nested_bounds():
    cat, rng = _catalog(), Random(13424)
    model = Behavior(cat)
    methods = set()
    for _ in range(288):
        k = rng.choice((0, 1, 1, 2, 2, 3, 4, 8, inf))
        a, f = rng.choice(((2, 1), (1, 1), (2, 5), (1, 0), (4, 1)))
        tier = rng.choice(("mid", "mid", "mid", "ref"))
        theta = None if tier == "ref" else rng.choice((None, (0.2, -0.25), (0.0, 0.0)))
        old = {i: rng.choice((None, -1.0, 0.0, a / 4, a / 2, float(a))) for i in "acegi"}
        items, rows = [], []
        for i in rng.sample("abcdefghi", rng.randint(1, 3)):
            p = rng.choice((0.0, 0.125, 0.25, 0.5, 0.625, 0.75, 1.0))
            if i in old:
                frozen = rng.choice((0.0, 0.375, 0.5, 1.0))
                items.append(Item(i, p, "low", frozen))
                rows.append(cat.transitions["low", "mid"].hi[int(frozen >= 0.5)])
                if old[i] is not None:
                    old[i] = a * p - f * (1 - p)
            else:
                items.append(Item(i, p))
                rows.append(cat.signal["mid"])
        if tier == "ref":
            rows = [_row([0], [1])] * len(items)
        expected = _enumerate(old, k, items, rows, a, f, theta)
        boundary = _boundary(old, k, items)
        previous = None
        for limit in (0, 4, 8, 16, 24, 32, 48, None):
            r = ranked_delta(model, boundary, tier, items, a, f, theta=theta, max_work=limit)
            methods.add(r.method)
            assert limit is None or r.work <= limit
            assert r.lower <= r.exact_lower <= expected <= r.exact_upper <= r.upper
            if previous:
                assert previous.exact_lower <= r.exact_lower
                assert previous.exact_upper >= r.exact_upper
            previous = r
        assert r.exact
        assert (
            ranked_delta(model, boundary, tier, items[::-1], a, f, theta=theta, max_work=None) == r
        )
    assert methods == {"rank_sweep", "rank_bounds", "count_bounds", "no_slots", "no_competition"}


def test_restores_oracle_and_allows_negative_rank_effects():
    cat = _catalog()
    cat.signal["mid"] = _row([0.5, 0.5, 0.75], [0.5, 0.5, 0.75, 0.75, 0.75])
    for p, old, expected in ((5 / 8, Q(7, 8), Q(17, 16)), (0.5, Q(), Q(-1, 2))):
        if p == 0.5:
            # Every false positive outranks every true positive.
            cat.signal["mid"] = _row([0.875], [0.625])
        model = Behavior(cat)
        a = 2 if p == 5 / 8 else 1
        estimate = model.scan("mid", p, a, 1)
        items = [Item(i, p, estimate=estimate) for i in "ab"]
        boundary = _boundary({}, 1, items)
        assert boundary.delta([collapse(i, estimate, a, 1, 0) for i in "ab"]) == old
        r = ranked_delta(model, boundary, "mid", items, a, 1)
        assert r.exact and r.exact_lower == expected
        assert r.report()["upper"] == expected


def test_zero_margin_competes_by_id():
    cat = _catalog()
    cat.signal["mid"] = _row([0.5], [0.5])
    model = Behavior(cat)
    old = {"m": 0.0}
    for items, expected in (
        ([Item("a", 0)], -1),
        ([Item("z", 0)], 0),
        ([Item("a", 0), Item("b", 1)], -1),
        ([Item("a", 1), Item("b", 0)], 1),
    ):
        boundary = _boundary(old, 1, items)
        r = ranked_delta(model, boundary, "mid", items, 1, 1)
        assert r.exact and r.exact_lower == expected


def test_signed_incumbents_and_cancelled_prefix():
    cat = _catalog()
    model = Behavior(cat)
    old = {"a": 2.0, "b": 1.75, "c": 1.5, "d": 1.25, "x": 1.0, "y": 0.75}
    items = [Item("c", 0.25, "low", 0.4), Item("z", 0.5)]
    boundary = _boundary(old, 4, items)
    assert [h.cid for h in boundary.fixed] == ["d", "x"]
    current = Incumbents(frozenset("abcd"), {"d": 0.0, "x": 1.0})
    rows = [cat.transitions["low", "mid"].hi[0], cat.signal["mid"]]
    values = old | {"c": -0.25, "d": -1, "x": 2}
    actual = _enumerate(old, 4, items, rows, 2, 1, old_values=values)
    for limit in (0, 20, None):
        r = ranked_delta(model, boundary, "mid", items, 2, 1, max_work=limit, incumbents=current)
        assert r.exact_lower <= actual <= r.exact_upper
    assert r.exact
    with pytest.raises(MissingEvidence):
        ranked_delta(model, boundary, "mid", items, 2, 1, incumbents=replace(current, posterior={}))


def test_reference_when_false_positives_are_free():
    model = Behavior(_catalog())
    items = [Item(i, 0.5) for i in "ab"]
    boundary = _boundary({}, 1, items)
    estimate = model.scan("ref", 0.5, 1, 0)
    assert boundary.delta([collapse(i, estimate, 1, 0, 0) for i in "ab"]) == 0.5
    r = ranked_delta(model, boundary, "ref", items, 1, 0)
    assert r.exact and r.exact_lower == Q(3, 4)


def test_pooling_and_precedence_of_the_frozen_bin():
    cat = _catalog()
    model = Behavior(cat, min_n=3)
    items = [Item("a", 0.75, "low", 0.25), Item("c", 0.25, "low", 0.5)]
    old = {"a": 1.25, "c": None, "b": 0.5}
    boundary = _boundary(old, 1, items)
    with pytest.raises(MissingEvidence):
        ranked_delta(model, boundary, "mid", items, 2, 1, max_work=0)
    model = Behavior(cat, min_n=3, allow_pool=True)
    table = cat.transitions["low", "mid"]
    rows = [{0: table.pooled[0], 1: table.hi[0][1]}, table.hi[1]]
    r = ranked_delta(model, boundary, "mid", items, 2, 1)
    assert r.exact and r.exact_lower == _enumerate(old, 1, items, rows, 2, 1)
    # A zero-probability reference class need not have conditional observations.
    one = [Item("a", 1.0, "low", 0.25)]
    r = ranked_delta(Behavior(cat, min_n=3), _boundary({}, 1, one), "mid", one, 2, 1)
    assert r.exact and r.exact_lower == Q(4, 3)
    with pytest.raises(ValueError, match="inconsistent"):
        stale = model.scan("mid", 0.75, 2, 1)
        ranked_delta(model, boundary, "mid", [replace(items[0], estimate=stale), items[1]], 2, 1)
    with pytest.raises(ValueError, match="one independent"):
        ranked_delta(model, boundary, "mid", items * 2, 2, 1)
    with pytest.raises(ValueError, match="max_work"):
        ranked_delta(model, boundary, "mid", items, 2, 1, max_work=-1)


def test_thousand_scores_per_class_bounded_work():
    cat = _catalog()
    xs = np.linspace(0.5, 1.0, 1000)
    cat.signal["mid"] = _row(xs, xs)
    model = Behavior(cat)
    items = [Item(str(i), 0.25) for i in range(64)]
    boundary = _boundary({}, 32, items)
    previous = None
    for limit in (0, 8192, 16384, 100000):
        r = ranked_delta(model, boundary, "mid", items, 2, 1, max_work=limit)
        assert r.raw_events == 128000 and r.work <= limit and r.events < 2000
        # Same score distribution under Y=0,1. Selected labels have base rate 1/4.
        assert r.exact_lower <= -8 <= r.exact_upper
        if previous:
            assert previous.exact_lower <= r.exact_lower <= r.exact_upper <= previous.exact_upper
        previous = r
    assert r.method == "rank_bounds" and r.work == 99968
    unbounded = ranked_delta(model, _boundary({}, inf, items), "mid", items, 2, 1, max_work=0)
    assert unbounded.exact and unbounded.exact_lower == -16
    cat.signal["mid"] = _row([0.75] * 1000, [0.75] * 1000)
    tied = ranked_delta(Behavior(cat), boundary, "mid", items, 2, 1, max_work=4096)
    assert tied.exact and tied.exact_lower == -8 and tied.events == 128


def test_uniform_tail_and_signed_utility_error():
    rng = Random(13425)
    for n, capacity in product((5, 16, 63, 130), (8, 16, 32)):
        values = sorted(rng.randrange(128) / 128 for _ in range(n))
        saved = np.round(compress(values, capacity), decimals=3)
        eps = compressed_cdf(saved, capacity, score_error=Q(1, 1000))
        for t in set(values) | set(saved):
            for ties in (False, True):

                def rate(xs, t=t, ties=ties):
                    return Q(sum(int(v > t or (ties and v == t)) for v in xs), len(xs))

                assert abs(rate(values) - rate(saved)) <= eps
    assert compressed_cdf([], 1000, score_error=0) == 1
    assert compressed_cdf([0.25, 0.75], 1000, score_error=0) == 0
    # Tight one-coordinate example. A false positive with score 1 displaces
    # a true positive with score .75. Only one class-CDF moves by 1/4.
    items = [Item("a", 0), Item("b", 1)]
    old = [_row([0, 0, 0, 0], [1]), _row([0], [0.75])]
    new = [_row([0, 0, 0, 1], [1]), old[1]]
    delta = _enumerate({}, 1, items, old, 2, 1) - _enumerate({}, 1, items, new, 2, 1)
    assert delta == cdf_radius(items, 2, 1, {"a": (Q(1, 4), 0), "b": (0, 0)}) == Q(3, 4)
