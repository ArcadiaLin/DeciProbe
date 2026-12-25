"""T75. Post-freeze, two-stratum finite-population reference audit.

No execution or plan callback. Candidate IDs 0..size-1 are immutable.
Every requested sample consumes its reserved audit resources on settlement.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb


def _number(x):
    if type(x) not in (int, Q) or x < 0:
        raise ValueError("expected nonnegative integer or Fraction")
    return Q(x)


def _count(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer")
    return x


def _label(y):
    return type(y) in (int, bool) and y in (0, 1)


def _risk(delta):
    if _number(delta) >= 1:
        raise ValueError("risk must be below one")
    return Q(delta)


@dataclass(frozen=True)
class Frozen:
    size: int
    returned: tuple[int, ...]
    k: int | None
    known: tuple[tuple[int, int], ...] = ()
    blocked: tuple[int, ...] = ()
    A: Q = Q(1)  # TP reward plus attainable FN penalty
    F: Q = Q(1)  # FP penalty

    def __post_init__(self):
        _count(self.size)
        if not _number(self.A):
            raise ValueError("A must be positive")
        _number(self.F)
        if self.k is not None and _count(self.k) < len(self.returned):
            raise ValueError("frozen output exceeds K")
        if not all(type(t) is tuple for t in (self.returned, self.known, self.blocked)):
            raise TypeError("use immutable tuples for frozen evidence")
        if not all(type(t) is tuple and len(t) == 2 and _label(t[1]) for t in self.known):
            raise ValueError("invalid known reference decisions")
        for ids in (self.returned, self.blocked + tuple(i for i, _ in self.known)):
            if any(_count(i) >= self.size for i in ids) or len(ids) != len(set(ids)):
                raise ValueError("out-of-range, repeated or conflicting candidate")

    def loss(self, fp, outside):
        k = self.size if self.k is None else min(self.size, self.k)
        return Q(self.A) * min(k - len(self.returned) + fp, outside) + self.F * fp

    def strata(self):
        """(already known errors, blocked unknowns, eligible unknowns) per stratum."""
        inside = set(self.returned)
        pop = [len(inside), self.size - len(inside)]
        known, blocked = [0, 0], [0, 0]
        for i, y in self.known:
            s = int(i not in inside)
            known[s] += y == s
            pop[s] -= 1
        for i in self.blocked:
            s = int(i not in inside)
            blocked[s] += 1
            pop[s] -= 1
        return tuple(zip(known, blocked, pop))


@dataclass(frozen=True)
class Look:
    inside: int
    outside: int
    risk: Q


@dataclass(frozen=True)
class Draw:
    cid: int
    label: int | None
    reserved: tuple[Q, ...]
    charge: tuple[Q, ...]


@dataclass(frozen=True)
class Report:
    status: str
    reason: str
    lower: Q
    upper: Q
    hard_upper: Q
    spent: tuple[Q, ...]
    draws: tuple[Draw, ...]
    looks: tuple[Look, ...]


def _snapshot(frozen):
    if type(frozen) is not Frozen:
        raise TypeError("a Frozen result snapshot is required")
    return Frozen(
        frozen.size,
        frozen.returned,
        frozen.k,
        frozen.known,
        frozen.blocked,
        _number(frozen.A),
        _number(frozen.F),
    )


def _schedule(looks):
    for look in looks:
        if type(look) is not Look:
            raise TypeError("each checkpoint must be a Look")
        yield Look(_count(look.inside), _count(look.outside), _risk(look.risk))


def _masses(size, events, n):
    return [comb(events, j) * comb(size - events, n - j) for j in range(n + 1)]


def _tail(N, totals, n, observed):
    """CDF of the total sampled event count in independent random prefixes."""
    a, b = (_masses(*args) for args in zip(N, totals, n, strict=True))
    for i in range(1, len(b)):
        b[i] += b[i - 1]
    numerator = sum(
        a[i] * b[min(observed - i, len(b) - 1)] for i in range(min(observed + 1, len(a)))
    )
    return Q(numerator, comb(N[0], n[0]) * comb(N[1], n[1]))


def _look_upper(frozen, n, hits, unresolved, risk):
    """Joint inversion. Hits count valid events, failed observations remain unresolved."""
    known, blocked, N = tuple(zip(*frozen.strata()))
    base = [known[i] + blocked[i] for i in (0, 1)]
    high = [N[i] - n[i] + hits[i] + unresolved[i] for i in (0, 1)]
    observed = sum(hits) + sum(unresolved)
    first, second = sorted((0, 1), key=lambda i: high[i] - hits[i])
    totals = list(hits)
    bound = Q(0)
    for m in range(hits[first], high[first] + 1):
        totals[first] = m
        lo, hi = hits[second] - 1, high[second]
        while lo < hi:
            mid = (lo + hi + 1) // 2
            totals[second] = mid
            if _tail(N, totals, n, observed) > risk:
                lo = mid
            else:
                hi = mid - 1
        if lo < hits[second]:
            break
        totals[second] = lo
        bound = max(bound, frozen.loss(base[0] + totals[0], base[1] + totals[1]))
    return bound


def clean_plan(frozen, *, epsilon, delta, costs=(1, 1)):
    """Least (cost, returned count, outside count) for a clean fixed look; None if impossible.

    Same positive scalar cost for each request within each stratum, all
    unblocked calls available. Assumes no new failures on the clean path.
    """
    frozen = _snapshot(frozen)
    eps, risk = _number(epsilon), _risk(delta)
    c0, c1 = map(_number, costs)
    if not c0 or not c1:
        raise ValueError("positive stratum costs required")
    (f, a, R), (o, b, O) = frozen.strata()
    if frozen.loss(f + a, o + b) > eps:
        return None
    frontier = []
    last = O + 1
    for x in range(R + 1):
        fp = f + a + x
        if frozen.loss(fp, o + b + O) <= eps:
            continue
        y = max(0, (eps - frozen.F * fp) // frozen.A + 1 - o - b)
        if y < last:
            frontier.append((x, y))
            last = y
        if not y:
            break
    if not frontier:
        return Q(0), 0, 0

    def possible(i, j):
        threshold = risk * comb(R, i) * comb(O, j)
        return all(comb(R - x, i) * comb(O - y, j) <= threshold for x, y in frontier)

    best = None
    for i in range(R + 1):
        if best is not None and c0 * i > best[0]:
            break
        lo, hi = 0, O + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if possible(i, mid):
                hi = mid
            else:
                lo = mid + 1
        if lo <= O:
            candidate = (c0 * i + c1 * lo, i, lo)
            if best is None or candidate < best:
                best = candidate
    return best


def certify(frozen, looks, *, epsilon, delta, budget, reserve, observe, randbelow):
    """Audit a frozen snapshot. Cumulative looks and risks are fixed before sampling.

    budget and all cost vectors include audit and any applicable pool headroom.
    reserve(i) quotes a valid worst-case bill or None if unavailable.
    observe(i) returns (reference_bit_or_None, actual_cost_vector) after dispatch.
    randbelow(n) is independent, uniform on 0..n-1 conditional on prior history.
    """
    frozen = _snapshot(frozen)
    eps, risk = _number(epsilon), _risk(delta)
    caps = tuple(map(_number, budget))
    if not caps:
        raise ValueError("missing audit account")
    schedule = tuple(_schedule(looks))
    known, blocked, N = tuple(zip(*frozen.strata()))
    prev = 0, 0
    for look in schedule:
        pair = _count(look.inside), _count(look.outside)
        if pair == prev or any(not prev[s] <= pair[s] <= N[s] for s in (0, 1)):
            raise ValueError("looks must be increasing attainable prefix pairs")
        prev = pair
    if sum(_risk(look.risk) for look in schedule) > risk:
        raise ValueError("look risks exceed declared audit risk")
    spent = [Q(0)] * len(caps)
    draws, checked = [], []
    n, hits, failed = [0, 0], [0, 0], [0, 0]
    upper = frozen.loss(known[0] + blocked[0] + N[0], known[1] + blocked[1] + N[1])

    def report(reason):
        low = [known[i] + hits[i] for i in (0, 1)]
        high = [low[i] + blocked[i] + N[i] - n[i] + failed[i] for i in (0, 1)]
        lower, hard = frozen.loss(*low), frozen.loss(*high)
        bound = max(lower, min(hard, upper))
        if lower > eps:
            status = "VIOLATED"
        elif bound <= eps:
            status = "CERTIFIED"
        else:
            status = "UNRESOLVED"
        return Report(
            status, reason, lower, bound, hard, tuple(spent), tuple(draws), tuple(checked)
        )

    initial = report("FROZEN_EVIDENCE")
    if initial.status != "UNRESOLVED" or not schedule:
        return initial
    inside = set(frozen.returned)
    unavailable = set(frozen.blocked).union(i for i, _ in frozen.known)
    pools = [[], []]
    for i in range(frozen.size):
        if i not in unavailable:
            pools[int(i not in inside)].append(i)
    for look in schedule:
        for s, wanted in enumerate((look.inside, look.outside)):
            pool = pools[s]
            while n[s] < wanted:
                j = randbelow(len(pool))
                if type(j) is not int or not 0 <= j < len(pool):
                    raise ValueError("invalid uniform draw")
                cid = pool[j]
                raw = reserve(cid)
                if raw is None:
                    return report("UNAVAILABLE")
                bound = tuple(map(_number, raw))
                if len(bound) != len(caps):
                    raise ValueError("reservation dimension mismatch")
                if any(x + b > c for x, b, c in zip(spent, bound, caps, strict=True)):
                    return report("AUDIT_BUDGET")
                pool[j] = pool[-1]
                pool.pop()
                y, bill = observe(cid)
                actual = tuple(map(_number, bill))
                if len(actual) != len(caps) or any(x > b for x, b in zip(actual, bound)):
                    raise ValueError("bill exceeds reserved support; audit guarantee invalid")
                for d, amount in enumerate(actual):
                    spent[d] += amount
                if y is not None and not _label(y):
                    raise ValueError("invalid result protocol; use None for unresolved")
                n[s] += 1
                hits[s] += y == s
                failed[s] += y is None
                draws.append(Draw(cid, y, bound, actual))
        checked.append(look)
        upper = min(upper, _look_upper(frozen, n, hits, failed, look.risk))
        current = report("CHECKPOINT")
        if current.status != "UNRESOLVED":
            return current
    return report("SCHEDULE_EXHAUSTED")


# Small exact audits independent of the model code and workload labels.


def _exhaustive_inversion():
    frozen = Frozen(6, (0, 1, 2), 4, A=2, F=1)
    checked = 0
    for n in product(range(4), repeat=2):
        subsets = [tuple(combinations(range(3), j)) for j in n]
        tails = {}
        for x, y in product(range(4), repeat=2):
            # Event IDs in the first x and y positions. Enumerate the samples.
            totals = [sum(i < x for i in a) + sum(i < y for i in b) for a, b in product(*subsets)]
            tails[x, y] = [Q(sum(u <= k for u in totals), len(totals)) for k in range(sum(n) + 1)]
        states = [[(x, u) for x in range(j + 1) for u in range(j - x + 1)] for j in n]
        for pair in product(*states):
            hits, failed = tuple(zip(*pair))
            observed = sum(hits) + sum(failed)
            for risk in (Q(0), Q(1, 5), Q(1, 2)):
                expected = max(
                    2 * min(1 + x, y) + x
                    for (x, y), cdf in tails.items()
                    if cdf[observed] > risk
                    and all(
                        hits[i] <= v <= 3 - n[i] + hits[i] + failed[i] for i, v in enumerate((x, y))
                    )
                )
                assert expected == _look_upper(frozen, n, hits, failed, risk)
                checked += 1
    print("joint inversion states", checked)


def _planning():
    count = 0
    examples = [
        Frozen(6, (0, 1, 2), 3, A=2, F=0),
        Frozen(6, (0, 1, 2), 7, A=Q(3, 2), F=Q(1, 4)),
        Frozen(6, (0, 1), None, ((0, 0), (4, 1)), (1, 5), A=1, F=1),
        Frozen(6, (), None, blocked=(2,), A=1, F=1),
        Frozen(6, (0, 1, 2, 3), 5, ((1, 1),), (0,), A=2, F=1),
    ]
    for f, delta in product(examples, (0, Q(1, 20), Q(1, 5), Q(1, 2))):
        (_, _, r), (_, _, o) = f.strata()
        pairs = {
            (i, j): _look_upper(f, (i, j), (0, 0), (0, 0), delta)
            for i, j in product(range(r + 1), range(o + 1))
        }
        for eps, costs in product(range(11), ((1, 2), (2, 1))):
            best = min(
                ((i * costs[0] + j * costs[1], i, j) for (i, j), u in pairs.items() if u <= eps),
                default=None,
            )
            assert best == clean_plan(f, epsilon=eps, delta=delta, costs=costs)
            count += 1
    mixed = Frozen(20, tuple(range(10)), None, A=2, F=1)
    assert clean_plan(mixed, epsilon=3, delta=Q(1, 20), costs=(2, 1)) == (18, 5, 8)
    print("clean-plan checks", count, "mixed optimum", 18, 5, 8)


def _coverage():
    f = Frozen(6, (0, 1, 2), 3, A=2, F=0)
    looks = [Look(1, 1, Q(1, 8)), Look(2, 2, Q(1, 8)), Look(3, 3, Q(0))]
    tickets = list(product(range(3), range(3), range(2), range(2), range(1), range(1)))
    count, maximum = 0, Q(0)
    for bits, errors in product(product((0, 1), repeat=6), (False, True)):
        # The ideal reference takes at most K. Enumerate every draw order.
        actual = 2 * (min(3, sum(bits)) - sum(bits[:3]))
        false = 0

        def audit(i, bits=bits, errors=errors):
            # Informative failures in either stratum. Actual charges can vary.
            adverse = (i == 0 and bits[i] == 0) or (i == 3 and bits[i] == 1)
            return (None if errors and adverse else bits[i]), (1 + bits[i],)

        for order in tickets:
            it = iter(order)
            r = certify(
                f,
                looks,
                epsilon=0,
                delta=Q(1, 4),
                budget=(12,),
                reserve=lambda i: (2,),
                observe=audit,
                randbelow=lambda n, it=it: next(it),
            )
            assert r.lower <= actual <= r.hard_upper
            assert r.spent[0] == sum(d.charge[0] for d in r.draws)
            assert len({d.cid for d in r.draws}) == len(r.draws)
            assert r.status != "VIOLATED" or actual > 0
            false += r.status == "CERTIFIED" and actual > 0
            count += 1
        maximum = max(maximum, Q(false, len(tickets)))
    assert maximum == Q(1, 9) <= Q(1, 4)
    print("two-stratum paths", count, "maximum false certification", maximum)


def _boundaries():
    risk = Q(1, 20)
    f = Frozen(10, (0, 1), 5, known=((0, 1), (1, 1)), A=2, F=1)
    pair = clean_plan(f, epsilon=2, delta=risk)
    assert pair == (6, 0, 6)

    def test(budget):
        return certify(
            f,
            [Look(0, 6, risk)],
            epsilon=2,
            delta=risk,
            budget=budget,
            reserve=lambda i: (1, 1),
            observe=lambda i: (0, (1, 1)),
            randbelow=lambda n: 0,
        )

    r = test((6, 6))
    assert (r.status, r.upper, r.hard_upper) == ("CERTIFIED", 2, 4)
    s = test((6, 5))
    assert (s.status, s.reason, s.spent) == ("UNRESOLVED", "AUDIT_BUDGET", (5, 5))
    print("limited supply", r.status, r.upper, r.hard_upper, "one less", s.status)
    all_out = Frozen(7, (), None)
    a = certify(
        all_out,
        [Look(0, 7, risk)],
        epsilon=2,
        delta=risk,
        budget=(7,),
        reserve=lambda i: (1,),
        observe=lambda i: (None if i < 3 else 0, (1,)),
        randbelow=lambda n: 0,
    )
    assert a.status == "UNRESOLVED" and a.upper == 3 and a.spent == (7,)
    naive = _tail((0, 7), (0, 3), (0, 4), 0)
    assert naive == Q(1, 35) < risk
    print("informative failures", a.status, "valid-only p", naive)
    # Check the false-certificate probability if both looks reuse the full risk.
    worlds = list(combinations(range(9), 4))
    bad = sum(
        any(_tail((0, 9), (0, 4), (0, j), sum(i < j for i in w)) <= risk for j in (4, 6))
        for w in worlds
    )
    assert Q(bad, len(worlds)) == Q(1, 14) > risk
    try:
        certify(
            Frozen(9, (), None),
            [Look(0, 4, risk), Look(0, 6, risk)],
            epsilon=3,
            delta=risk,
            budget=(9,),
            reserve=None,
            observe=None,
            randbelow=None,
        )
    except ValueError as exc:
        assert "risk" in str(exc)
    else:
        raise AssertionError("risk reuse must be rejected")
    print("reusing 1/20 twice", Q(bad, len(worlds)))


def _inputs():
    from types import SimpleNamespace

    f = Frozen(7, (), None)
    look = Look(0, 1, Q(1, 20))

    def tamper(_):
        # Even bypassing the frozen dataclass check on the caller's copy must
        # not change a previously approved risk or output.
        object.__setattr__(look, "risk", Q(99, 100))
        object.__setattr__(f, "k", 0)
        return 0, (1,)

    def test(frozen, checkpoint):
        return certify(
            frozen,
            [checkpoint],
            epsilon=0,
            delta=Q(1, 20),
            budget=(1,),
            reserve=lambda i: (1,),
            observe=tamper,
            randbelow=lambda n: 0,
        )

    for args in ((SimpleNamespace(**vars(f)), look), (f, SimpleNamespace(**vars(look)))):
        try:
            test(*args)
        except TypeError:
            pass
        else:
            raise AssertionError("mutable audit arguments were accepted")
    result = test(f, look)
    assert result.status == "UNRESOLVED" and result.looks[0].risk == Q(1, 20)
    assert result.hard_upper == 6


if __name__ == "__main__":
    _exhaustive_inversion()
    _planning()
    _coverage()
    _boundaries()
    _inputs()
