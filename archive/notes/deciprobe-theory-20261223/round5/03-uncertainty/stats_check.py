"""T96. Exact synthetic checks. No unpurchased observations in the evidence layer."""

from fractions import Fraction as F
from itertools import combinations, product

from stats import Catalog, Source, Unsupported


def source(kind="declared"):
    return Source(
        "synthetic", "T96-v1", "fixed toy query", "whole query", "exact enumeration", kind
    )


def rejects(error, action):
    try:
        action()
    except error:
        return
    raise AssertionError("unsupported input admitted")


def parity():
    # T93. All screenable two-draw rules, stopping, returning and omitting.
    worlds = tuple(product(range(2), repeat=3))
    laws = tuple(tuple(F(sum(w) % 2 == j, 4) for j in range(2)) for w in worlds)
    root = Catalog(source("envelope"), laws).condition()
    menu = {"empty": tuple(-int(any(w)) for w in worlds)}
    for i in range(3):
        rest = [j for j in range(3) if i != j]
        no = [None, *rest]
        # With the first hit known (K=1), any legal decision either returns
        # one confirmed hit or omits it. A second draw can affect that decision.
        for j, k, decision in product(no, no, product((0, 1), repeat=4)):
            gains = []
            for row in worlds:
                first = row[i]
                follow = k if first else j
                second = 0 if follow is None else row[follow]
                returned = (first or second) and decision[first * 2 + second]
                gains.append(2 * returned - int(any(row)))
            menu[i, j, k, decision] = tuple(gains)
    result = root.compare(menu, floor=F(2, 3))
    assert result.status == "COMMON_OPTIMUM" and result.common
    for key, (e, o) in result.values.items():
        assert e - o == F(1, 4)
        if key in result.common:
            assert (e, o) == (F(3, 4), F(1, 2))
            assert result.quality[key] == "UNKNOWN"
    for j, expected in enumerate((F(3, 4), F(1, 2))):
        m = root.compare(menu, floor=F(2, 3), prior=(1 - j, j))
        best = m.common[0]
        assert m.intervals[best] == (expected, expected)
        assert (m.quality[best] == "PASS") == (j == 0)
    prefix = root.catalog.condition(((0, 0),), lambda i, wave: worlds[i][wave])
    assert prefix.mean(tuple(2 * w[1] - int(any(w)) for w in worlds)) == (F(1, 2), 0)
    print("T93 payoff rules", len(menu), "common", len(result.common), "absolute 3/4 1/2")


def isolation():
    rows = (((0, 1), "A"), ((0, 1), "B"), ((1, 1), "C"), (("fail", 1), "D"))
    original = [[F(1, 2), 0], [0, F(1, 4)], [F(1, 2), F(3, 4)], [0, 0]]
    table = Catalog(source(), original)
    original[0][0] = 0
    visits = []

    def predict(i, wave):
        visits.append((i, wave))
        return rows[i][wave[0]]

    def scenario(real):
        paid = (((0,), real[0]),)
        ev = table.condition(paid, predict)
        info = ev.compare({"A": (1, 0, 0, 0), "B": (0, 1, 0, 0)})
        return ev, info

    ev, info = scenario(rows[0])
    assert scenario(rows[1]) == (ev, info)
    assert all(wave == (0,) for _, wave in visits) and len(visits) == 8
    assert info.status == "NEED_PREFERENCE_OR_SIGNAL" and not info.common
    assert ev.mass == (F(1, 2), F(1, 4)) and ev.rows == (0, 1)
    assert ev.posterior((F(1, 2), F(1, 2))) == (F(2, 3), F(1, 3))
    options = {"A": (1, 0, 0, 0), "B": (0, 1, 0, 0)}
    assert ev.compare(options, prior=(F(1, 2), F(1, 2))).common == ("A",)
    assert ev.impact(options["A"], options["B"]) == (F(-1, 2), F(1, 4))
    child = ev.branches((1,), predict)["B"]
    assert child.mean(options["B"]) == (None, 1)
    assert child.posterior((1, 0)) is None
    assert child.compare(options, prior=(1, 0)).status == "ZERO_MASS"
    dead = table.condition((((0,), ("fail", 1)),), predict)
    assert dead.rows == (3,) and not dead.active and dead.mass == (0, 0)
    assert dead.compare(options, floor=0).quality["A"] == "UNKNOWN"
    assert dead.impact(options["B"], options["A"]) == (0, 0)
    assert dead.probe((1,), predict, options, {"D": options}) is None
    rejects(Unsupported, lambda: table.condition((((0,), (0, 2)),), predict))
    rejects(ValueError, lambda: ev.probe((1,), predict, options, {"A": options}))
    rejects(
        ValueError,
        lambda: table.condition().probe((0,), predict, options, {(0, 1): options, (1, 1): options}),
    )
    rejects(ValueError, lambda: Catalog(source(), [(1,), (1,)]))
    rejects(TypeError, lambda: Catalog(source(), [(1.0,)]))
    rejects(ValueError, lambda: ev.posterior((0, 0)))
    weak = Catalog(source("ranking"), table.mass).condition()
    order = weak.compare(options, floor=0)
    assert not order.common and order.quality["A"] == "UNKNOWN" and order.status == "RANKING_ONLY"
    rejects(ValueError, lambda: weak.probe((0,), predict, options, {}))
    print("same paid prefix", len(ev.rows), "posterior 2/3 1/3 hard-only", dead.rows)


def examples():
    # Only one of two targets is positive. After a paid signal, one can still
    # confirm a target. The objective debit is a declared loss in the same units.
    ev = Catalog(source(), ((F(3, 4), F(1, 4)), (F(1, 4), F(3, 4)))).condition()
    menu = {"A": (1, 0), "B": (0, 1)}
    assert not ev.compare(menu).common
    for t in (F(1, 8), F(1, 4), F(3, 8)):
        answer = ev.probe("p", lambda i, _: i, menu, {0: menu, 1: menu}, debit=(t, t))
        assert answer.lower == answer.upper == F(1, 4) - t
        assert answer.pure == {0: "A", 1: "B"}
    # Same signal but no confirmation fits in the residual budget.
    stop = {"stop": (0, 0)}
    empty = ev.probe("p", lambda i, _: i, menu, {0: stop, 1: stop})
    assert empty.upper == F(-3, 4)
    print("paid signal gains 1/8 0 -1/8 no confirmation", empty.upper)
    # A query may need one random choice even with only one feedback cell.
    ev = Catalog(source(), ((1, 0), (0, 1))).condition()
    before = {"base": (F(1, 4), F(1, 4))}
    pivot = ev.probe("fixed", lambda i, _: None, before, {None: menu})
    assert pivot.lower == F(-1, 4) and pivot.upper == F(1, 4)
    assert pivot.rounding == F(1, 2) and len(pivot.mixture) == 2
    # The linear sweep can also leave a valid pure improvement undecided.
    sizes = (2, 3, 2, 1)
    mass = tuple((F(x, 8), 0) for x in sizes) + tuple((0, F(x, 8)) for x in sizes)
    actions = {"A": (1,) * 4 + (0,) * 4, "B": (0,) * 4 + (1,) * 4}
    hint = (
        Catalog(source(), mass)
        .condition()
        .probe("p", lambda i, _: i % 4, {"base": (F(7, 16),) * 8}, dict.fromkeys(range(4), actions))
    )
    pure = max(
        min(sum(sizes[j] for j in range(4) if bit[j] == model) for model in (0, 1))
        for bit in product((0, 1), repeat=4)
    )
    assert hint.lower == F(-1, 16) and hint.upper == F(pure, 8) - F(7, 16) == F(1, 16)
    print(
        "tight rounding",
        pivot.rounding,
        "inconclusive witness",
        hint.lower,
        "pure optimum",
        hint.upper,
    )


def brute(ev, before, after, debit, feedback, prior):
    """Independently weight complete mappings by rows, intersect every segment."""
    matrix = ev.catalog.mass
    columns = list(zip(*matrix, strict=True))
    if prior is not None:
        columns = [tuple(sum(p * a for p, a in zip(prior, row, strict=True)) for row in matrix)]
    columns = [col for col in columns if any(col[i] for i in ev.rows)]

    def mean(col, v):
        return sum(col[i] * v[i] for i in ev.rows) / sum(col[i] for i in ev.rows)

    goal = tuple(max(mean(col, v) for v in before.values()) for col in columns)

    def score(selection):
        value = {i: after[feedback[i]][selection[feedback[i]]][i] - debit[i] for i in ev.rows}
        return tuple(mean(col, value) - b for col, b in zip(columns, goal, strict=True))

    table = {score(dict(zip(after, choices, strict=True))) for choices in product(*after.values())}
    pure = max(map(min, table))
    optimum = pure
    if len(goal) == 2:
        for (x, y), (u, v) in combinations(table, 2):
            if (x - y) * (u - v) < 0:
                p = (u - v) / (u - v - x + y)
                optimum = max(optimum, p * x + (1 - p) * u)
    result = ev.probe("p", lambda i, _: feedback[i], before, after, debit=debit, prior=prior)
    assert result.target == goal
    assert result.gains == score(result.pure) and result.lower == min(result.gains)
    assert result.individual == tuple(map(max, zip(*table, strict=True)))
    assert result.lower <= pure <= optimum <= result.upper
    assert result.upper == max(
        sum(p * x for p, x in zip(result.support, vector, strict=True)) for vector in table
    )
    assert min(result.support) >= 0 and sum(result.support) == 1
    assert result.upper - result.lower <= result.rounding
    if len(goal) <= 2:
        assert result.upper == optimum
        assert sum(p for p, _ in result.mixture) == 1
        assert all(p > 0 for p, _ in result.mixture)
        assert sum(len({plan[z] for _, plan in result.mixture}) > 1 for z in after) <= 1
        assert (
            min(sum(p * score(plan)[j] for p, plan in result.mixture) for j in range(len(goal)))
            == optimum
        )
    if len(result.mixture) > 1:
        (_, left), (_, right) = result.mixture
        changes = [z for z in after if left[z] != right[z]]
        z = changes[0]
        widths = []
        for col in columns:
            available = [i for i in ev.rows if feedback[i] == z]
            values = [
                sum(col[i] * v[i] for i in available) / sum(col[i] for i in ev.rows)
                for v in after[z].values()
            ]
            widths.append(max(values) - min(values))
        a, b = widths
        assert a > 0 and b > 0 and result.rounding <= a * b / (a + b)
    return int(len(result.mixture) > 1)


def exhaustive():
    checked = pivots = 0
    for n, seed in product(range(1, 5), range(36)):
        # Two rows per signal, one incompatible row, one hard failure.
        indices = range(2 * n + 2)
        feedback = tuple(i % n if i < 2 * n else "failure" for i in indices)
        raw = [
            [(seed * (j + 2) + (i + 3) * (j * j + 1)) % 7 for i in range(2 * n + 1)] + [0]
            for j in range(3)
        ]
        columns = [tuple(F(x, sum(row)) for x in row) for row in raw]
        after = {
            z: {
                a: tuple((seed * (i + a + 1) + 3 * a * i + i * i + a) % 9 - 4 for i in indices)
                for a in range(2 + int(j == 0))
            }
            for j, z in enumerate((*range(n), "failure"))
        }
        before = {a: tuple((a * seed + i * i) % 5 - 2 for i in indices) for a in (1, 2)}
        debit = tuple(F((i + seed) % 3, 7) for i in indices)
        for h, prior in ((2, None), (2, (F(1, 3), F(2, 3))), (3, None)):
            catalog = Catalog(source(), tuple(zip(*columns[:h], strict=True)))
            ev = catalog.condition((("screen", True),), lambda i, _, n=n: i != 2 * n)
            pivots += brute(ev, before, after, debit, feedback, prior)
            checked += 1
    assert pivots > 10
    print("full mapping checks", checked, "single-cell lotteries", pivots)


if __name__ == "__main__":
    parity()
    isolation()
    examples()
    exhaustive()
