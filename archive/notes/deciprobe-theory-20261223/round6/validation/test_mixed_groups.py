"""T129. Exhaust the original group worlds, then project each onto V2 margins."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import nextafter
from pathlib import Path
from random import Random

import pytest

from round6.statistics.behavior import MissingEvidence
from round6.statistics.groups import quota_envelope, recover
from round6.statistics.mixed_groups import _full_peak, _longest, mixed_bounds
from system.v2.catalog import Catalog, StructureStats


def _groups(k, kind):
    # (actual length, true positives, branch, detected positives)
    rows = set()
    for length in range(2, k + 1):
        for truth in product((0, 1), repeat=length):
            positives = sum(truth)
            rows.add((length, positives, 0, 0))
            if kind == "S2":
                rows.update((length, positives, 1, x) for x in truth)
            rows.add((length, positives, 2, positives))
    return tuple(sorted(rows))


def _margins(world):
    rows = [[0] * 7 for _ in range(3)]
    for length, y, gate, h in world:
        row = rows[min(2, y)]
        row[gate] += 1
        row[3] += length
        row[4] += y
        row[5] += (length, length - 1, 0)[gate]
        row[6] += y - h
    return tuple(tuple(r) for r in rows)


def _stats(margins, k, kind, smoothing=2):
    keys = {0: "closed", 2: "open"} if kind == "S1" else {0: "close", 1: "one", 2: "expand"}
    counts = tuple(sum(r[:3]) for r in margins)
    total = sum(counts)
    branches, members, skipped = {}, {}, {}
    for c, row in enumerate(margins):
        branches[c] = {}
        for j, label in keys.items():
            r = sum(x[j] for x in margins)
            pseudo = smoothing * (r + 1) / (total + len(keys))
            if counts[c] + smoothing:
                branches[c][label] = (row[j] + pseudo) / (counts[c] + smoothing)
        members[c, 0], members[c, 1] = row[3] - row[4], row[4]
        skipped[c, 0], skipped[c, 1] = row[5] - row[6], row[6]
    return StructureStats(
        kind, "tdec_9b", k, counts, branches, members, {}, skipped, source_groups=total
    )


def _check_stratum(stats, length, worlds):
    pay = (0, 5, 2, -3, 4, -2)[: length + 1]  # intentionally nonconcave
    fees = (2, 5, 4)
    choices = [[(branch, h) for size, _, branch, h in world if size == length] for world in worlds]
    if not all(choices):
        with pytest.raises(MissingEvidence, match="guaranteed"):
            mixed_bounds(stats, length, pay, fees)
        return 0
    val = [Q(sum(pay[h] for _, h in xs), len(xs)) for xs in choices]
    cost = [Q(sum(fees[j] for j, _ in xs), len(xs)) for xs in choices]
    price = Q(2, 3)
    net = [v - price * c for v, c in zip(val, cost, strict=True)]
    got = mixed_bounds(stats, length, pay, fees, price=price)
    assert (got.min_groups, got.max_groups) == (min(map(len, choices)), max(map(len, choices)))
    assert got.exact_value == (min(val), max(val))
    assert got.exact_cost == (min(cost), max(cost))
    assert got.exact_net == (min(net), max(net))
    for pair, exact in ((got.value, got.exact_value), (got.cost, got.exact_cost)):
        assert pair[0] <= exact[0] <= exact[1] <= pair[1]
    return 1


@pytest.mark.parametrize(
    ("k", "n", "kind", "multi_only"),
    [
        (3, 3, "S2", False),
        (4, 2, "S2", False),
        (4, 3, "S1", False),
        (4, 3, "S2", True),
        (5, 2, "S2", False),
    ],
)
def test_full_world_enumeration(k, n, kind, multi_only):
    types = [g for g in _groups(k, kind) if not multi_only or g[1] >= 2]
    grouped = defaultdict(list)
    for world in combinations_with_replacement(types, n):
        grouped[_margins(world)].append(world)
    valid = 0
    for shape, worlds in grouped.items():
        stats = _stats(shape, k, kind)
        valid += sum(_check_stratum(stats, length, worlds) for length in range(2, k + 1))
    assert valid > 100


def test_residual_length_holes_and_false_witness_capacity():
    for k in range(2, 9):
        for length in range(2, k + 1):
            choices = [x for x in range(2, k + 1) if x != length]
            for n in range(7):
                maxima = defaultdict(lambda: -1)
                for xs in combinations_with_replacement(choices, n):
                    maxima[sum(xs)] = max(maxima[sum(xs)], sum(x >= 3 for x in xs))
                for m in range(2 * n - 1, k * n + 2):
                    assert _longest(n, m, k, length) == maxima[m]


def test_residual_convolution_against_standard_integer_dp():
    rng = Random(12924)
    for width in range(7):
        for _ in range(5):
            pay = tuple(rng.randint(-10, 10) for _ in range(width + 1))
            row = [0]
            for n in range(1, 56):
                nxt = [None] * (n * width + 1)
                for old, v in enumerate(row):
                    for pos, w in enumerate(pay):
                        idx = old + pos
                        if nxt[idx] is None or v + w > nxt[idx]:
                            nxt[idx] = v + w
                row = nxt
                q = rng.randrange(len(row))
                r = rng.randrange(q, len(row))
                for lo, hi in ((q, q), (q, r), (0, r), (q, len(row) - 1)):
                    assert _full_peak(pay, n, 2 * n + lo, 2 * n + hi) == max(row[lo : hi + 1])


def test_conditional_ratio_and_unidentified_stratum():
    # N=4, M=14. Both closure lengths (2,4) and (3,3) give identical summaries.
    w1 = [(4, 1, 2, 1), (4, 1, 2, 1), (2, 1, 0, 0), (4, 1, 0, 0)]
    w2 = [(4, 1, 2, 1), (4, 1, 2, 1), (3, 1, 0, 0), (3, 1, 0, 0)]
    assert _margins(w1) == _margins(w2)
    for smoothing in (0, 2):
        s = _stats(_margins(w1), 4, "S1", smoothing)
        b = mixed_bounds(s, 4, range(5), (0, 1, 4), price=Q(1, 5))
        assert (b.min_groups, b.max_groups) == (2, 3)
        assert b.exact_value == (Q(2, 3), 1)
        assert b.exact_cost == (Q(8, 3), 4)
        assert b.exact_value[0] - b.exact_cost[1] / 5 == Q(-2, 15)
        assert b.exact_net == (Q(2, 15), Q(1, 5))
        assert 0 < b.net[0] <= b.exact_net[0] < b.exact_net[1] <= b.net[1]
        assert b.value[0] <= Q(2, 3) < nextafter(b.value[0], 1)
        for size in (2, 3):
            with pytest.raises(MissingEvidence, match="guaranteed"):
                mixed_bounds(s, size, range(size + 1), (0, 1, size))


def test_input_guards_and_full_width_consistency():
    w = [(4, 1, 2, 1), (4, 3, 2, 3), (4, 3, 1, 0), (4, 2, 1, 1), (4, 0, 0, 0)]
    s = _stats(_margins(w), 4, "S2")
    for v in ([0, 2, 3, 4, 4], [0, 1, 1, 1, 1], list(range(5))):
        result = mixed_bounds(s, 4, v, (0, 0.25, 1))
        assert tuple(map(float, result.exact_value)) == pytest.approx(
            quota_envelope(s, recover(s), v)
        )
        assert result.exact_cost == (Q(1, 2),) * 2
    with pytest.raises(MissingEvidence, match="reference"):
        mixed_bounds(s, 4, range(5), (0, 1, 4), reference="other")
    with pytest.raises(ValueError):
        mixed_bounds(s, 4, range(4), (0, 1, 4))
    with pytest.raises(ValueError):
        mixed_bounds(s, 4, range(5), (0, -1, 4))
    s.branch[2]["one"] += 1e-8
    with pytest.raises(MissingEvidence, match="branch"):
        mixed_bounds(s, 4, range(5), (0, 1, 4))
    s = _stats(_margins(w), 4, "S2")
    s.n_skip[2, 0] += 1
    with pytest.raises(MissingEvidence):
        mixed_bounds(s, 4, range(5), (0, 1, 4))
    s = _stats(_margins([(2, 2, 1, 1)]), 4, "S2")
    # Fabricate a false witness inside an entirely positive pair.
    s.n_skip[2, 1] = 2
    with pytest.raises(MissingEvidence):
        mixed_bounds(s, 2, range(3), (0, 1, 2))


def _check_integer_witnesses(stats, length, pay, bounds):
    """Find witnesses on the original cell counts, with no decomposition by class or x."""
    import numpy as np
    from scipy.optimize import LinearConstraint, milp

    # Invert the pooled branch count directly and round it before decoding rows.
    groups, keys = stats.n_groups, stats.branches
    n = sum(groups)
    rows = np.zeros((3, 7), dtype=int)
    for j, key in enumerate(keys):
        mix = sum((groups[c] + 2) * stats.branch[c][key] for c in range(3))
        pooled = round(((n + len(keys)) * mix - 6) / (n + len(keys) + 6))
        for c in range(3):
            count = (groups[c] + 2) * stats.branch[c][key] - 2 * (pooled + 1) / (n + len(keys))
            rows[c, j if stats.kind == "S2" else 2 * j] = round(count)
    for c in range(3):
        for start, totals in ((3, stats.n_members), (5, stats.n_skip)):
            rows[c, start] = sum(totals.get((c, y), 0) for y in (0, 1))
            rows[c, start + 1] = totals.get((c, 1), 0)

    types = _groups(stats.k, stats.kind)
    matrix = np.array([np.array(_margins([g])).ravel() for g in types]).T
    rhs = rows.ravel()
    count = np.array([int(g[0] == length) for g in types])
    objectives = [(count, bounds.min_groups), (-count, -bounds.max_groups)]
    for scores, pos, interval in (
        (pay, 3, bounds.exact_value),
        ((0, 1, length), 2, bounds.exact_cost),
    ):
        numerator = np.array([scores[g[pos]] if g[0] == length else 0 for g in types])
        for sign, price in zip((1, -1), interval, strict=True):
            objectives.append((sign * (price.denominator * numerator - price.numerator * count), 0))

    for objective, expected in objectives:
        solution = milp(
            c=objective,
            integrality=np.ones(len(types)),
            constraints=LinearConstraint(matrix, rhs, rhs),
            options={"mip_rel_gap": 0.0},
        )
        assert solution.success
        witness = np.rint(solution.x).astype(np.int64)
        assert (witness >= 0).all() and np.array_equal(matrix @ witness, rhs)
        assert objective @ witness == expected


@pytest.mark.parametrize(
    ("task", "version"),
    [
        ("biodex_reaction", "e26120ac835acf7a5d22c52358e887cdf15ea0a85502eb3b62e660bd2cc7da20"),
        ("esci_exact", "a2cd2e498e9690075019db8e5449df260831d14d92ee682015c554e80b78be38"),
    ],
)
def test_local_cal_catalog_only(task, version):
    path = Path("runs/main4/portable-a-v1/bundle/metadata/catalog") / f"{task}.json"
    if not path.exists():
        pytest.skip("Main4 local cal catalog unavailable")
    cat = Catalog.load(path)
    assert cat.version == version
    cat.validate_sources(require_sources=True, task=task)
    expected = {
        ("biodex_reaction", 4, 4): (3125, 3125),
        ("biodex_reaction", 8, 8): (1125, 1540),
        ("esci_exact", 4, 4): (6120, 6198),
        ("esci_exact", 4, 3): (3, 159),
        ("esci_exact", 8, 8): (2746, 3101),
    }
    for kind, k in product(("S1", "S2"), (4, 8)):
        s = cat.structure(kind, cat.ref_tier, k)
        for length in range(2, k + 1):
            counts = expected.get((task, k, length))
            pay = [min(i, 2) for i in range(length + 1)]
            if counts is None:
                with pytest.raises(MissingEvidence, match="guaranteed"):
                    mixed_bounds(s, length, pay, (0, 1, length))
                continue
            b = mixed_bounds(s, length, pay, (0, 1, length))
            if (task, k, kind) == ("esci_exact", 8, "S2"):
                counts = (2746, 3102)
            assert (b.min_groups, b.max_groups) == counts
            assert 0 <= b.value[0] <= b.value[1] <= 2
            assert 0 <= b.cost[0] <= b.cost[1] <= length
            if (task, k, kind) == ("biodex_reaction", 8, "S2"):
                assert b.exact_value == (Q(571, 1457), Q(661, 1208))
                assert b.exact_cost == (Q(6348, 1361), Q(974, 163))
            if (task, k) != ("biodex_reaction", 4):
                _check_integer_witnesses(s, length, pay, b)
