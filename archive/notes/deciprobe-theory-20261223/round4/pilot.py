"""T85. Paid, paired S1 pilots and reuse with no population prior.

All costs use one integral unit. Terminal semantic loss is counted in missed
reference positives. Only the test functions know unsampled synthetic outcomes.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, comb, floor


def _int(x, low=0):
    if type(x) is not int or x < low:
        raise ValueError("out-of-range integer")
    return x


def _risk(x):
    if type(x) not in (int, F) or not 0 <= x < 1:
        raise ValueError("risk must be an integer or Fraction in [0,1)")
    return F(x)


def _miss(N, n, k):
    return F(comb(N - k, n), comb(N, n)) if k <= N else F(0)


def _tail(N, n, k, s):
    """Left-tail bound for bounded samples, integer null population mass >= k."""
    if not s:
        return _miss(N, n, k)
    if s >= n:
        return F(1)
    denom = comb(N, n)
    best = F(1)
    mass = moment = 0
    for j in range(n):
        z = comb(k, j) * comb(N - k, n - j)
        mass += z
        moment += j * z
        if j + 1 > s:
            best = min(best, ((j + 1) * mass - moment) / ((j + 1 - s) * denom))
    return best


def unseen(N, n, s, risk):
    """One-sided upper confidence bound on the remaining adverse mass."""
    if _int(n) > _int(N) or type(s) not in (int, F) or not 0 <= s <= n:
        raise ValueError("invalid finite-population sample")
    s = F(s)
    risk = _risk(risk)
    lo, hi = 0, N
    while lo < hi:
        k = (lo + hi + 1) // 2
        if _tail(N, n, k, s) > risk:
            lo = k
        else:
            hi = k - 1
    return min(N - n, lo + int(bool(s)) - s)


def window(N, r, L, cap, risk):
    """Sharp fixed-sample range for adoption on every clean observation."""
    _int(N, 1)
    _int(r, 1)
    _int(L)
    _int(cap)
    risk = _risk(risk)
    D = N - r
    if D < 0:
        return None

    def first(hi, ok):
        lo = 0
        while lo < hi:
            n = (lo + hi) // 2
            if ok(n):
                hi = n
            else:
                lo = n + 1
        return lo

    def cheap(n):
        return _miss(N, n, D - n + 1) <= risk

    mid = (D + 1) // 2
    if not cheap(mid):
        return None
    left = first(mid, cheap)
    required = first(N, lambda n: _miss(N, n, L + 1) <= risk)
    a, b = max(required, left), min(D + 1 - left, D, cap)
    return (a, b) if a <= b else None


def diagonal(N, L, cap):
    """r=1. Minimax risk and unnormalized draw weights, assuming clean adoption."""
    _int(N, 1)
    _int(L)
    cap = min(_int(cap), N - 1)
    a = max(0, N - L - 1)
    if cap < a:
        return _miss(N, cap, L + 1), ((cap, 1),)
    weights = tuple((n, comb(N, n)) for n in range(a, cap + 1))
    return F(1, sum(z for _, z in weights)), weights


@dataclass(frozen=True)
class Pool:
    groups: int
    width: int  # number of members per group
    direct: int  # upper bound, full S0 bill for one group
    gate: int  # upper bound, one S1 bill
    minimum: int  # lower bound, one S1 bill
    sample: int | None = None  # None requests the one-pool design

    def __post_init__(self):
        _int(self.groups, 1)
        _int(self.width, 2)
        _int(self.direct, 1)
        if _int(self.minimum) > _int(self.gate, 1):
            raise ValueError("inconsistent gate prices")
        if self.sample is not None and _int(self.sample) > self.groups:
            raise ValueError("oversampling")


@dataclass(frozen=True)
class Bound:
    reserve: int
    gain: int
    missed: int
    adverse: F


@dataclass(frozen=True)
class Result:
    status: str
    sample: tuple
    selected: tuple
    gain_lower: int
    missed_upper: int
    spent: int
    pilot_extra: int
    returned: tuple
    trace: tuple
    bounds: tuple


class Unsupported(Exception):
    """Physical guarantee lost. Trace contains even the offending response."""

    def __init__(self, trace):
        super().__init__("out-of-support response")
        self.trace = tuple(trace)


def _draw(randbelow, n):
    j = randbelow(n) if n > 1 else 0
    if _int(j) >= n:
        raise ValueError("invalid random draw")
    return j


def _auto(p, d, loss, budget, probe_cap, risk, randbelow, sample_plan):
    if p.gate != p.minimum:
        raise ValueError("automatic design needs a fixed S1 price")
    N, c, g = p.groups, p.direct, p.gate
    if N * (c + g) > budget:
        return 0, False
    r = (N * g + d + c - 1) // c
    L, cap = loss // p.width, probe_cap // g
    if sample_plan is not None:
        from sample_game import Game

        return Game(N, r, L, cap).draw(sample_plan, risk, randbelow), True
    interval = window(N, r, L, cap, risk)
    if interval:
        return interval[0], False
    if r == 1:
        required, weights = diagonal(N, L, cap)
        if required <= risk:
            j = _draw(randbelow, sum(z for _, z in weights))
            for n, z in weights:
                j -= z
                if j < 0:
                    return n, True
    return 0, False


def _select(bounds, headroom, loss, required):
    # Sparse integral knapsack, with the empty choice always available.
    table = {(0, 0): (0, ())}
    for i, b in enumerate(bounds):
        if b.gain <= 0:
            continue
        for (c, u), (value, selected) in tuple(table.items()):
            key = c + b.reserve, u + b.missed
            if key[0] > headroom or key[1] > loss:
                continue
            if key not in table or table[key][0] < value + b.gain:
                table[key] = value + b.gain, (*selected, i)
    value, selected = max(table.values(), key=lambda pair: pair[0])
    return selected if value >= required else ()


def run(
    pools, *, budget, probe_cap, min_gain, misses, risk, randbelow, gate, direct, sample_plan=None
):
    """Full logical coverage. Gate returns (open bit or None for failure, fee).
    Direct returns (tuple of valid reference bits in group order, full fee).
    Both callbacks take only (pool index, group index).
    Optional sample_plan contains (probability, size) pairs for clean-only adoption.
    """
    pools = tuple(pools)
    if not pools or any(type(p) is not Pool for p in pools):
        raise TypeError("nonempty list of Pool records required")
    _int(budget)
    _int(probe_cap)
    _int(min_gain, 1)
    _int(misses)
    risk = _risk(risk)
    base = sum(p.groups * p.direct for p in pools)
    if base > budget:
        raise ValueError("cannot reserve the direct fallback")
    sizes = tuple(p.sample for p in pools)
    clean_only = False
    if sample_plan is not None and sizes != (None,):
        raise ValueError("a random-size plan needs one pool without a fixed sample size")
    if None in sizes:
        if len(pools) != 1:
            raise ValueError("declare sample sizes before multi-pool execution")
        n, clean_only = _auto(
            pools[0], min_gain, misses, budget, probe_cap, risk, randbelow, sample_plan
        )
        sizes = (n,)
    extra_max = sum(n * p.gate for p, n in zip(pools, sizes, strict=True))
    if extra_max > probe_cap or base + extra_max > budget:
        sizes = (0,) * len(pools)

    trace = []
    returned = []
    spent = 0
    extra = 0

    def read(h, i, is_gate):
        nonlocal spent
        p = pools[h]
        out = (gate if is_gate else direct)(h, i)
        trace.append((h, i, "S1" if is_gate else "S0", out))
        if type(out) is not tuple or len(out) != 2 or type(out[1]) is not int:
            raise Unsupported(trace)
        data, fee = out
        if is_gate:
            if not p.minimum <= fee <= p.gate or (data is not None and type(data) is not bool):
                raise Unsupported(trace)
        else:
            if (
                not 0 <= fee <= p.direct
                or type(data) is not tuple
                or len(data) != p.width
                or any(type(b) is not int or b not in (0, 1) for b in data)
            ):
                raise Unsupported(trace)
            returned.extend((h, i, j) for j, y in enumerate(data) if y)
        spent += fee
        return data, fee

    bounds = []
    rest = []
    alpha = risk / max(1, sum(n > 0 for n in sizes))
    fallback = 0
    for h, (p, n) in enumerate(zip(pools, sizes, strict=True)):
        pool = list(range(p.groups))
        score = F(0)
        b = p.direct - p.minimum
        span = b + p.gate
        for _ in range(n):
            j = _draw(randbelow, len(pool))
            i = pool[j]
            pool[j] = pool[-1]
            pool.pop()
            opened, g = read(h, i, True)
            extra += g
            bits, c = read(h, i, False)
            saving, miss = (c - g, sum(bits)) if opened is False else (-g, 0)
            score += max(F(b - saving, span), F(miss, p.width))
        rest.append(pool)
        m = len(pool)
        fallback += m * p.direct
        if clean_only:
            # In this randomized design the joint risk is across all sizes.
            r = (p.groups * p.gate + min_gain + p.direct - 1) // p.direct
            bound = m if score else min(m - r, misses // p.width)
        else:
            bound = unseen(p.groups, n, score, alpha)
        bounds.append(
            Bound(m * p.gate, ceil(m * b - span * bound), floor(p.width * bound), F(bound))
        )
    assert spent + fallback <= budget
    selected = _select(bounds, budget - spent - fallback, misses, min_gain + extra)
    gain = sum(bounds[h].gain for h in selected) - extra
    lost = sum(bounds[h].missed for h in selected)
    assert spent + fallback + sum(bounds[h].reserve for h in selected) <= budget
    for h, pool in enumerate(rest):
        for i in sorted(pool):
            if h not in selected or read(h, i, True)[0] is not False:
                read(h, i, False)
    assert spent <= budget and extra <= probe_cap
    status = "S1" if selected else "FALLBACK" if any(sizes) else "DIRECT"
    return Result(
        status,
        sizes,
        selected,
        gain,
        lost,
        spent,
        extra,
        tuple(sorted(returned)),
        tuple(trace),
        tuple(bounds),
    )


# Synthetic verification only. Explicit set enumeration and truthful device stubs.
def _check_mass():
    from functools import cache
    from itertools import combinations_with_replacement

    get = cache(unseen)
    checks = 0
    largest = F(0)
    for N in range(1, 7):
        for x in combinations_with_replacement((F(0), F(1, 3), F(2, 3), F(1)), N):
            for n in range(N + 1):
                samples = list(map(sum, combinations(x, n)))
                for risk in (0, F(1, 20), F(1, 5), F(1, 2)):
                    failures = sum(sum(x) - s > get(N, n, s, risk) for s in samples)
                    rate = F(failures, len(samples))
                    assert rate <= risk
                    if risk == F(1, 20):
                        largest = max(largest, rate)
                    checks += 1
    print("fractional mass checks", checks, "peak at risk 1/20", largest)


def _check_window():
    checks = 0
    for N in range(1, 13):
        for r, L, risk in product(
            range(1, N + 2), range(N + 1), (F(0), F(1, 20), F(1, 4), F(1, 2))
        ):
            cap = (r + L) % (N + 1)
            valid = []
            for n in range(cap + 1):
                # Exhaust adverse counts for the two different violation modes.
                bad = max(
                    (F(comb(N - k, n), comb(N, n)) for k in range(N + 1) if k > L or N - n - k < r),
                    default=0,
                )
                if bad <= risk:
                    valid.append(n)
            bounds = window(N, r, L, cap, risk)
            assert valid == ([] if bounds is None else list(range(bounds[0], bounds[1] + 1)))
            checks += 1
    print(
        "window checks",
        checks,
        "N=25000",
        window(25000, 2501, 0, 25000, F(1, 20)),
        window(25000, 2501, 10, 25000, F(1, 20)),
    )


def _play():
    N = 5
    risk = F(1, 20)
    p = Pool(N, 2, 6, 1, 1)
    assert not window(N, 1, 2, 3, risk)
    assert diagonal(N, 2, 3) == (risk, ((2, 10), (3, 10)))
    cases = 0
    peak = F(0)
    for world in product(range(3), repeat=N):

        def gate(h, i, world=world):
            return (None if world[i] == 1 else False), 1

        def direct(h, i, world=world):
            return (int(world[i] != 0),) * 2, 6

        wrong = []
        for n in (2, 3):
            for subset in combinations(range(N), n):
                pool = list(range(N))
                tickets = [10 * (n - 2)]
                for i in subset:
                    j = pool.index(i)
                    tickets.append(j)
                    pool[j] = pool[-1]
                    pool.pop()
                it = iter(tickets)
                a = run(
                    (p,),
                    budget=35,
                    probe_cap=3,
                    min_gain=1,
                    misses=4,
                    risk=risk,
                    randbelow=lambda b, it=it: next(it),
                    gate=gate,
                    direct=direct,
                )
                assert a.pilot_extra == n and a.spent <= 35
                assert len({key[:3] for key in a.trace}) == len(a.trace)
                assert sum(x[-1][1] for x in a.trace) == a.spent
                seen = {x[1] for x in a.trace if x[2] == "S0"}
                assert set(subset) <= seen and all(i in seen for i, v in enumerate(world) if v == 1)
                truth = {(0, i, j) for i, v in enumerate(world) if v for j in range(2)}
                assert set(a.returned) <= truth
                loss = len(truth - set(a.returned))
                if a.selected:
                    assert not any(world[i] for i in subset)
                    assert a.gain_lower >= 1 and a.missed_upper <= 4
                else:
                    assert loss == 0 and a.spent == 30 + n
                wrong.append(30 - a.spent < a.gain_lower or loss > a.missed_upper)
                cases += 1
        peak = max(peak, F(sum(wrong), len(wrong)))
    assert peak == risk
    print("random-size paths", cases, "peak", peak, "fixed infeasible")


def _two():
    pools = (Pool(60, 3, 10, 2, 1, 18),) * 2

    def gate(h, i):
        if h == 1 and i == 59:
            return None, 1
        return i in (0, 1), 1 + int(i < 8)

    def direct(h, i):
        return (int(i in (0, 1, 2, 59)), 0, 0), 10 - int(i < 10)

    def execute(budget):
        return run(
            pools,
            budget=budget,
            probe_cap=72,
            min_gain=150,
            misses=42,
            risk=F(1, 20),
            randbelow=lambda n: n - 1,
            gate=gate,
            direct=direct,
        )

    a = execute(1320)
    assert (
        a.selected == (0,) and a.pilot_extra == 36 and a.gain_lower == 225 and a.missed_upper == 32
    )
    cost = sum(direct(h, i)[1] for h, i in product((0, 1), range(60)))
    assert cost == 1180 and cost - a.spent >= a.gain_lower and 8 - len(a.returned) == 1
    b = execute(1319)
    assert b.status == "FALLBACK" and b.spent == cost + 36 and len(b.returned) == 8
    c = execute(1271)
    assert c.status == "DIRECT" and c.spent == cost
    print(
        "two pools", a.selected, "gain", a.gain_lower, cost - a.spent, "missed", a.missed_upper, 1
    )
    print(
        "decreasing hard headroom", a.status, b.status, c.status, "costs", a.spent, b.spent, c.spent
    )


if __name__ == "__main__":
    _check_mass()
    _check_window()
    _play()
    _two()
