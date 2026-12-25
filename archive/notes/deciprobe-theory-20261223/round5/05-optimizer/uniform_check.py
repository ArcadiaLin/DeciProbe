"""T98.6. Pólya urns, unrestricted T98, paid identities and large output boundaries."""

import sys
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import comb
from random import Random
from time import process_time
from unittest.mock import patch

if __package__:
    from . import scaling as s
    from . import uniform as u
else:
    import scaling as s
    import uniform as u


def urn(a, b, size):
    probabilities = [F(1)]
    yield probabilities
    for m in range(size):
        row = [F(0)] * (m + 2)
        for i, p in enumerate(probabilities):
            row[i] += p * (b + m - i) / (a + b + m)
            row[i + 1] += p * (a + i) / (a + b + m)
        yield row
        probabilities = row


def formulas():
    checked = bounded = 0
    size = 11
    for a, b in product((1, 2, 3, 6, 10_000), repeat=2):
        rows = tuple(urn(a, b, size))
        for k in range(size + 2):
            for bits in (0, 38, 10_000):
                through = u._through(size, k, a, b, bits)

                def score(n, a=a, b=b, k=k, through=through):
                    assert n <= through
                    return u._exact(n, k, a, b)

                lo = hi = 0
                for n, row in enumerate(rows):
                    true = sum(min(k, i) * p for i, p in enumerate(row))
                    assert true == u._exact(n, k, a, b)
                    left, right = u._bounds(n, k, a, b, through, score)
                    assert lo <= left <= true <= right and hi <= right
                    assert n > through or left == right
                    lo, hi = left, right
                    checked += 1
                    bounded += left < right
    print("urn checks", checked, "nontrivial intervals", bounded)


def identity(plan, mode):
    def read(order):
        assert order.kind == "S0"
        bits = tuple((i + j) % 2 if mode == 2 else mode for i, j in order.keys)
        return s.Receipt(bits, order.fee)

    used = set()
    link = plan.bridge(scope="T98.6-virtual", max_items=12)
    native = plan.execute(read)
    projected = link.execute(read)
    assert native.status == projected.status == "FROZEN"
    assert native.returned == link.returned(projected)
    assert native.spent == projected.spent.exec <= plan.job.budget
    hist = ()
    for order, z in native.records:
        assert plan.next(hist) == order
        assert not used.intersection(order.keys)
        used.update(order.keys)
        hist += ((order, z),)
    assert plan.freeze(hist) == native.returned
    assert plan.next(hist) is None
    assert len(native.returned) <= plan.job.k


def small():
    rng = Random(9816)
    cases = paths = 0
    for _ in range(32):
        sizes = rng.randrange(5), rng.randrange(5)
        menu = tuple(
            s.Batch(shape, rng.randrange(1, 5))
            for shape in ((1, 0), (0, 1), (1, 1), (0, 2), (2, 0), (2, 1))
            if rng.randrange(3)
        )
        for sign in (-1, 1):
            job = s.Job(
                sizes,
                (sign, sign),
                menu,
                (s.Probe(1, 1), s.Probe(3, 2)),
                rng.randrange(8),
                rng.randrange(7),
                rng.randrange(1, 6),
                rng.randrange(1, 6),
                True,
            )
            exact = s.solve(job, screen=False)
            fast = u.solve(job)
            assert fast.optimal and fast.complete and fast.lower == exact.lower == exact.upper
            assert fast.baseline == exact.baseline
            assert (
                fast.baseline_plan.execute(lambda o: s.Receipt((0,) * len(o.keys), o.fee)).status
                == "FROZEN"
            )
            for limit in (0, 1):
                for bits in (0, 10_000):
                    cut = u.solve(job, limit=limit, bits=bits)
                    assert (
                        cut.baseline
                        <= cut.fixed_interval[0]
                        <= cut.lower
                        <= fast.lower
                        <= cut.upper
                    )
                    assert cut.fixed_interval[0] <= exact.baseline <= cut.fixed_interval[1]
                    assert cut.expanded <= limit
            for mode in (0, 1, 2):
                identity(fast, mode)
                paths += 1
            cases += 1
    mixed = s.Job(
        (1, 1),
        (1, -1),
        (s.Batch((1, 0), 2), s.Batch((0, 1), 2)),
        (s.Probe(1, 1),),
        3,
        1,
        1,
        1,
        True,
    )
    assert s.solve(mixed).lower == F(2, 3)
    assert s.solve(mixed, probe=False).lower == F(1, 2)
    try:
        u.solve(mixed)
    except s.Missing:
        pass
    else:
        raise AssertionError("opposite signs accepted")
    print("T98 comparisons", cases, "T95 paths", paths, "opposite signal 1/2 -> 2/3 refused")


def direct(m, k, a, b):
    # Independent full lower tail PMF. Used only with a+b and k small.
    scale = comb(m + a + b - 1, m)
    loss = sum((k - i) * comb(a + i - 1, i) * comb(b + m - i - 1, m - i) for i in range(k))
    return k - F(loss, scale)


def large():
    menu = tuple(
        s.Batch(shape, fee)
        for shape, fee in (
            ((1, 0), 5),
            ((0, 1), 7),
            ((7, 1), 17),
            ((0, 6), 15),
            ((4, 4), 15),
            ((6, 0), 9),
        )
    )
    job = s.Job((61_327, 44_861), (1, 1), menu, (s.Probe(4, 45),), 99_078, 125, 2, 3, True)
    target = direct(64_476, job.k, 2, 3)
    left, right = 0, job.k
    for splits in (0, 8, 32, 64, 100, None):
        result = u.solve(job, limit=splits)
        assert left <= result.lower <= target <= result.upper <= right
        assert result.lower == direct(result.packing.lower, job.k, 2, 3)
        assert result.upper == direct(result.packing.upper, job.k, 2, 3)
        left, right = result.lower, result.upper
    assert left == target == right and result.expanded == 113
    assert result.baseline == direct(61_326, job.k, 2, 3)
    negative = result.execute(lambda o: s.Receipt((0,) * len(o.keys), o.fee))
    assert negative.status == "FROZEN" and negative.spent == job.budget
    print("N 106188 splits", result.expanded, "expected", target, "baseline", result.baseline)
    mid = replace(s.witness(), signs=(1, 1), budget=12, k=13)
    start = process_time()
    full = s.solve(mid)
    elapsed = process_time() - start
    start = process_time()
    fast = u.solve(mid)
    saved = process_time() - start
    assert fast.lower == fast.upper == full.lower == full.upper
    print("N 100000 expected", full.lower, "T98 states", full.states, "splits", fast.expanded)
    return job, elapsed, saved


def giant():
    n = 10**20
    base = s.Job((n,), (1,), (s.Batch((1,), 1),), (), n, n // 2, 1, 1, True)

    def checked(n, r):
        assert min(r, n - r) < 160
        return comb(n, r)

    # No path below may construct the denominator of the last two expectations.
    with patch.object(u, "comb", checked):
        flat = u.solve(base, limit=0)
        k = base.k
        assert flat.lower == flat.upper == k - F(k * (k + 1), 2 * (n + 1))
        low = u.solve(replace(base, beta=n, k=1), limit=0)
        assert low.lower == low.upper == F(1, 2)
        high = u.solve(replace(base, alpha=n, k=n - 1), limit=0)
        assert high.lower == high.upper == F(n * n, n + 1) - F(1, 2)
        concentrated = u.solve(replace(base, alpha=n, beta=n), limit=0)
        hard = u.solve(replace(base, alpha=n, k=1), limit=0)
        for plan in (concentrated, hard):
            assert plan.optimal and not plan.complete and plan.expanded == 0
            assert plan.upper == plan.chosen_upper
            assert plan.packing.lower == plan.packing.upper == n
            assert plan.exact_through < n
            assert plan.baseline <= plan.lower < plan.upper
        assert concentrated.upper == k and concentrated.upper - concentrated.lower == F(
            6123724357, 2
        )
        assert hard.upper == 1 and hard.upper - hard.lower < F(1, n)
        assert hard.execute(lambda order: s.Receipt((1,), 1)).spent == 1
        assert hard.execute(lambda order: s.Receipt((), 3)).spent == 3
    print(
        "10^20 exact tails, optimal plan with unresolved numerical values, central width",
        concentrated.upper - concentrated.lower,
    )


if __name__ == "__main__":
    formulas()
    small()
    big, old, new = large()
    giant()
    if "--time" in sys.argv:
        print(f"same-direction T98 CPU {old:.6f} fast {new:.6f}")
        for bound in (0, None):
            start = process_time()
            answer = u.solve(big, limit=bound)
            print(f"limit {bound} CPU {process_time() - start:.6f} expanded {answer.expanded}")
