"""Exact paid-wave selector and deterministic stock bounds for T69–T70."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import comb, lcm, prod
from types import MappingProxyType

Shape = tuple[tuple[int, ...], tuple[int, ...]]
State = tuple[int, int, tuple[int, ...]]


def _prob(x):
    if type(x) not in (int, F) or x < 0 or x > 1:
        raise ValueError("use integer or Fraction probabilities")
    return F(x)


def _snapshot(types, stock, B, K, W, step):
    types = tuple((s, _prob(p), tuple(map(_prob, rates))) for s, p, rates in types)
    stock = tuple((n, g) for n, g in stock)
    if not types or len(types) != len(stock):
        raise ValueError("one stock per type")
    if any(type(x) is not int or x < 0 for x in (B, K, W, step)) or min(W, step) == 0:
        raise ValueError("nonnegative integers, positive width and step required")
    for (size, _, rates), (n, g) in zip(types, stock):
        if any(type(x) is not int or x < 0 for x in (size, n, g)) or size < 2 or size * g > n:
            raise ValueError("invalid type or group inventory")
        if len(rates) != size + 1:
            raise ValueError("one open rate per hit count")
    return types, stock


def _bill(x):
    if type(x) is not int or x <= 0:
        raise ValueError("positive integer wave fee required")
    return x


def _bit(x):
    if type(x) not in (int, bool, F) or x not in (0, 1):
        raise ValueError("nonbinary receipt")
    return int(x)


def _counts(slots, left):
    if slots == 0:
        yield ()
        return
    for n in range(left + 1):
        for sub in _counts(slots - 1, left - n):
            yield (n, *sub)


def _kernels(types, K):
    """Local law over (opened, confirmed hits), keeping false opens separate."""
    direct = []
    gate = []
    for size, p, rates in types:
        p = F(p)
        direct.append({(0, 0): 1 - p, (0, 1): p})
        u = defaultdict(F)
        for j, rate in enumerate(rates):
            w = comb(size, j) * p**j * (1 - p) ** (size - j)
            u[1, min(j, K)] += w * rate
            u[0, 0] += w * (1 - rate)
        gate.append({z: m for z, m in u.items() if m})
    return (*direct, *gate)


def _law(kernels, shape, K, price):
    """Convolve local laws, then bill the whole wave and its mandatory follow-up."""
    d, r = shape
    m = len(d)
    law = {((0,) * m, 0): F(1)}
    for j, count in enumerate(d + r):
        for _ in range(count):
            nxt = defaultdict(F)
            for (opens, hits), w in law.items():
                for (opened, h), p in kernels[j].items():
                    if not p:
                        continue
                    o = list(opens)
                    o[j % m] += opened
                    nxt[tuple(o), min(K, hits + h)] += w * p
            law = nxt
    rows = defaultdict(F)
    for (o, h), p in law.items():
        bill = price(d, r, o)
        rows[bill, h] += p
    assert sum(rows.values()) == 1
    return rows


@dataclass(frozen=True)
class Move:
    load: tuple[int, ...]
    least: int
    reserve: int
    # (actual charge, hits capped at initial quota, mass times unit**charge)
    rows: tuple[tuple[int, int, int], ...]


class Plan:
    """Scores all feasible first moves. Restore later moves via choice(state)."""

    def __init__(self, types, stock, B, K, W, price, gates, step, upper):
        types, stock = _snapshot(types, stock, B, K, W, step)
        if type(gates) is not bool or type(upper) is not bool:
            raise TypeError("explicit gates and upper flags required")
        self.types, self.stock, self.price = types, stock, price
        self.step, self.upper = step, upper
        self.problem = (types, stock, B, K, W)
        self.gates = gates
        m = len(types)
        kernels = _kernels(types, K)
        base = lcm(*(p.denominator for row in kernels for p in row.values()))
        raw = {}
        exponent = 1
        quotes = {}

        def quote(d, r, o):
            key = d, r, o
            if key not in quotes:
                quotes[key] = _bill(price(*key))
            return quotes[key]

        for x in _counts(2 * m if gates else m, W):
            if not sum(x):
                continue
            d, r = x[:m], x[m:] if gates else (0,) * m
            law = _law(kernels, (d, r), K, quote)
            hi = max(b for b, h in law)
            if hi > B:
                continue
            lo = min(b for b, h in law)
            exponent = max(exponent, (sum(x) + lo - 1) // lo)
            costs = tuple(d[i] + types[i][0] * r[i] for i in range(m)) + r
            load = tuple((v + (0 if upper else step - 1)) // step for v in costs)
            raw[d, r] = load, lo, hi, law
        self.quotes = MappingProxyType(quotes)
        unit = base**exponent
        self.scale = [1]
        for _ in range(B):
            self.scale.append(self.scale[-1] * unit)
        self.moves = {}
        for a, (load, lo, hi, law) in raw.items():
            rows = []
            for (bill, h), w in law.items():
                weight = w * self.scale[bill]
                assert weight.denominator == 1
                rows.append((bill, h, int(weight)))
            self.moves[a] = Move(load, lo, hi, tuple(rows))
        self.cap = []
        for b in range(B + 1):
            best = [0] * (2 * m)
            for move in self.moves.values():
                if move.reserve <= b:
                    tail = self.cap[b - move.least]
                    for i, q in enumerate(move.load):
                        best[i] = max(best[i], q + tail[i])
            self.cap.append(tuple(best))
        qty = tuple(n // step for n, g in stock) + tuple(g // step for n, g in stock)
        self.start = B, K, tuple(map(min, qty, self.cap[B]))
        self._fill(B)
        self.q = {a: F(v, self.scale[B]) for a, v in self._scores(self.start)}
        self.action = self.choice(self.start)
        self.value = self.q[self.action]

    def choice(self, state):
        return self.table[state][1]

    def _available(self, state):
        b, k, qty = state
        if not k:
            return
        for a, m in self.moves.items():
            if m.reserve <= b and all(x >= y for x, y in zip(qty, m.load)):
                yield a, m

    def _next(self, state, m, bill, h):
        b, k, qty = state
        after = self.cap[b - bill]
        if qty != self.cap[b]:
            after = tuple(min(x - y, z) for x, y, z in zip(qty, m.load, after))
        return b - bill, max(k - h, 0), after

    def _scores(self, state):
        b, k, _ = state
        yield None, 0
        for a, m in self._available(state):
            score = 0
            for bill, h, w in m.rows:
                child = self._next(state, m, bill, h)
                score += w * (min(k, h) * self.scale[b - bill] + self.table[child][0])
            yield a, score

    def _fill(self, B):
        # Forward reachable states, then backward values. No recursion in B.
        layers = [set() for _ in range(B + 1)]
        layers[B].add(self.start)
        for layer in reversed(layers):
            for state in layer:
                for _, m in self._available(state):
                    for bill, h, _ in m.rows:
                        child = self._next(state, m, bill, h)
                        layers[child[0]].add(child)
        self.table = {}
        for layer in layers:
            for state in layer:
                a, v = max(self._scores(state), key=lambda pair: pair[1])
                self.table[state] = v, a


def solve(types, stock, B, K, W, price, *, gates=True, step=1, upper=False):
    """Each type is (size, p, open_rates). Each stock is (items, intact_groups)."""
    return Plan(tuple(types), tuple(stock), B, K, W, price, gates, step, upper)


def play(plan, observe, *, guard=False):
    """Execute via an actual observation callback. Never pre-expand a partition."""
    if plan is None:
        return (), 0
    if plan.upper and plan.step > 1 and not guard:
        raise ValueError("relaxed stock table does not define a safe policy")
    lo = [0] * len(plan.stock)
    hi = [n for n, g in plan.stock]
    hits = []
    state = plan.start
    while (a := plan.choice(state)) is not None:
        d, r = a
        if any(
            lo[t] + size * r[t] > min(hi[t] - d[t], size * plan.stock[t][1])
            for t, (size, _, _) in enumerate(plan.types)
        ):
            if guard:
                break
            raise AssertionError("physical stock exhausted")
        direct = []
        groups = []
        for t, (size, _, _) in enumerate(plan.types):
            end = lo[t] + size * r[t]
            assert end <= min(hi[t] - d[t], size * plan.stock[t][1])
            for start in range(lo[t], end, size):
                groups.append(tuple((t, i) for i in range(start, start + size)))
            direct.extend((t, i) for i in range(hi[t] - d[t], hi[t]))
            lo[t] = end
            hi[t] -= d[t]
        obs, opened = observe(tuple(direct), tuple(groups))
        obs = tuple(map(_bit, obs))
        opened = tuple(None if y is None else tuple(map(_bit, y)) for y in opened)
        if len(obs) != len(direct) or len(opened) != len(groups):
            raise ValueError("missing or extra receipts")
        count = [0] * len(plan.stock)
        actual = list(zip(direct, obs))
        for g, y in zip(groups, opened):
            if y is not None:
                if len(y) != len(g):
                    raise ValueError("open group needs full confirmation")
                if not plan.types[g[0][0]][2][sum(y)]:
                    raise ValueError("unsupported open confirmation")
                actual.extend(zip(g, y))
                count[g[0][0]] += 1
            elif not _kernels((plan.types[g[0][0]],), plan.start[1])[1].get((0, 0)):
                raise ValueError("unsupported close")
        if any(plan.types[t][1] == 1 - bit for (t, _), bit in actual):
            raise ValueError("impossible reference bit")
        fresh = [i for i, y in actual if y]
        key = d, r, tuple(count)
        bill = _bill(plan.price(*key))
        if bill != plan.quotes[key]:
            raise ValueError("settlement differs from the frozen quote")
        h = min(len(fresh), plan.start[1])
        m = plan.moves[a]
        if not any((b, j) == (bill, h) for b, j, w in m.rows):
            raise ValueError("unsupported wave, model violated")
        hits.extend(fresh[: state[1]])
        state = plan._next(state, m, bill, h)
    return tuple(hits), plan.start[0] - state[0]


def sample_price(d, r, o):
    return 1 + sum(d) + sum(r) + int(d[1] + r[1] > 0) + (1 + 2 * sum(o) if sum(o) else 0)


def guarded_bound(plan):
    """Bound expected lost suffix separately for each original stock coordinate."""
    B, _, _ = plan.start
    m = len(plan.types)
    limits = tuple(t for t, g in plan.stock) + tuple(g for t, g in plan.stock)
    losses = []
    for i, limit in enumerate(limits):
        # Forward mass reaching b has denominator scale[B-b]. Follow the
        # relaxed policy until this one coordinate fails, ignoring the others.
        layers = [defaultdict(int) for _ in range(B + 1)]
        layers[B][plan.start, 0] = 1
        lost = 0
        for layer in reversed(layers):
            for (state, spent), mass in layer.items():
                a = plan.choice(state)
                if a is None:
                    continue
                d, r = a
                total = spent + (d[i] + r[i] * plan.types[i][0] if i < m else r[i - m])
                if total > limit:
                    lost += mass * plan.table[state][0]
                    continue
                move = plan.moves[a]
                for bill, h, w in move.rows:
                    child = plan._next(state, move, bill, h)
                    layers[child[0]][child, total] += mass * w
            layer.clear()
        losses.append(F(lost, plan.scale[B]))
    return max(F(0), plan.value - sum(losses)), tuple(losses)


@dataclass(frozen=True)
class Certificate:
    step: int | None
    lower: F
    upper: F
    plan: Plan | None
    strict_first: bool

    def execute(self, observe):
        return play(self.plan, observe, guard=True)


def checkpoints(types, stock, B, K, W, price, *, gates=True, start=4, baseline=None):
    """Keep the last yielded certificate if planning is interrupted."""
    types, stock = _snapshot(types, stock, B, K, W, start)
    if type(gates) is not bool:
        raise TypeError("explicit gates flag required")
    if start & (start - 1):
        raise ValueError("start must be a power of 2")
    return _checkpoints(types, stock, B, K, W, price, gates, start, baseline)


def _checkpoints(types, stock, B, K, W, price, gates, start, baseline):
    lower = F(0)
    upper = min(F(K), sum(F(p) * n for (_, p, _), (n, _) in zip(types, stock)))
    if baseline is not None:
        if (
            type(baseline) is not Plan
            or baseline.problem != (types, stock, B, K, W)
            or baseline.price is not price
            or (baseline.gates and not gates)
            or baseline.upper
            or any(_bill(price(*key)) != v for key, v in baseline.quotes.items())
        ):
            raise ValueError("baseline must be a safe plan for this query and price")
        lower = baseline.value
    saved = baseline
    quotes = None
    yield Certificate(None, lower, upper, saved, False)
    step = start
    while step:
        opt = solve(types, stock, B, K, W, price, gates=gates, step=step, upper=step > 1)
        if quotes is None:
            if baseline and any(opt.quotes[key] != v for key, v in baseline.quotes.items()):
                raise ValueError("price changed after the baseline certificate")
            quotes = opt.quotes
        elif opt.quotes != quotes:
            raise ValueError("price changed between stock levels")
        upper = min(upper, opt.value)
        if step > 1:
            safe = solve(types, stock, B, K, W, price, gates=gates, step=step)
            if safe.quotes != quotes:
                raise ValueError("the two bounds require the same price")
            partial, _ = guarded_bound(opt)
            if safe.value > lower:
                saved, lower = safe, safe.value
            if partial > lower:
                saved, lower = opt, partial
        else:
            saved, lower = opt, opt.value
        assert lower <= upper
        first = saved.action if saved else None
        strict = first is not None and all(v < lower for a, v in opt.q.items() if a != first)
        yield Certificate(step, lower, upper, saved, strict)
        if lower == upper:
            return
        step //= 2


def large_price(d, r, o):
    return (
        2 + sum(d) + sum(r) + 2 * int(d[1] + r[1] > 0) + (2 + 4 * o[0] + 3 * o[1] if sum(o) else 0)
    )


def identity_oracle(types, stock, W, price, *, gates=True):
    """Small independent check: label all items, enumerate every legal batch."""
    candidates = tuple((t, i) for t, (n, g) in enumerate(stock) for i in range(n))
    blocks = []
    if gates:
        for t, ((n, g), (size, p, rates)) in enumerate(zip(stock, types)):
            for u in range(g):
                blocks.append(tuple((t, i) for i in range(size * u, size * (u + 1))))

    def counts(seq):
        return tuple(sum(t == j for j in seq) for t in range(len(types)))

    @cache
    def actions(rest):
        rows = []
        intact = [g for g in blocks if set(g) <= rest]
        for gcount in range(min(len(intact), W) + 1):
            for selected in combinations(intact, gcount):
                used = set().union(*selected)
                others = sorted(rest - used)
                for dcount in range(int(not gcount), min(W - gcount, len(others)) + 1):
                    for direct in combinations(others, dcount):
                        d = counts([i[0] for i in direct])
                        r = counts([g[0][0] for g in selected])
                        at = sorted(used | set(direct))
                        masses = defaultdict(F)
                        for bits in product((0, 1), repeat=len(at)):
                            y = dict(zip(at, bits))
                            w = prod(types[t][1] if y[t, i] else 1 - types[t][1] for t, i in at)
                            if not w:
                                continue
                            for flags in product((0, 1), repeat=gcount):
                                h = sum(y[i] for i in direct)
                                opens = []
                                weight = w
                                for g, flag in zip(selected, flags):
                                    t = g[0][0]
                                    hits = sum(y[i] for i in g)
                                    p = types[t][2][hits]
                                    weight *= p if flag else 1 - p
                                    if flag:
                                        opens.append(t)
                                        h += hits
                                if weight:
                                    masses[price(d, r, counts(opens)), h] += weight
                        assert sum(masses.values()) == 1
                        rows.append((rest - set(at), masses))
        return rows

    @cache
    def value(rest, b, k):
        if not k or not b:
            return F(0)
        best = F(0)
        for nxt, masses in actions(rest):
            if any(bill > b for bill, h in masses):
                continue
            score = sum(
                w * (min(h, k) + value(nxt, b - bill, max(k - h, 0)))
                for (bill, h), w in masses.items()
            )
            best = max(best, score)
        return best

    return lambda b, k: value(frozenset(candidates), b, k)


def replay(plan):
    """Replay all small ideal OR worlds through the paid callback."""
    ids = [(t, i) for t, (n, g) in enumerate(plan.stock) for i in range(n)]
    assert all(rates == (0,) + (1,) * size for size, p, rates in plan.types)
    value = F(0)
    for bits in product((0, 1), repeat=len(ids)):
        y = dict(zip(ids, bits))
        mass = prod(plan.types[t][1] if y[t, i] else 1 - plan.types[t][1] for t, i in ids)
        visited = set()

        def observe(direct, groups, visited=visited, y=y):
            taken = direct + sum(groups, ())
            assert len(taken) == len(set(taken)) and not visited.intersection(taken)
            visited.update(taken)
            checks = [tuple(y[i] for i in g) for g in groups]
            return tuple(y[i] for i in direct), tuple(out if any(out) else None for out in checks)

        result, spent = play(plan, observe, guard=True)
        assert all(y[i] for i in result) and len(set(result)) == len(result) <= plan.start[1]
        assert spent <= plan.start[0]
        value += mass * len(result)
    return value


def _discount(d, r, o):
    # Artificial tariff in which a partial opening is more expensive than all open.
    return 1 + sum(d) + sum(r) + (4 if sum(o) == 1 else 3 if sum(o) > 1 else 0)


def check_snapshots():
    types = [[2, F(3, 4), [0, 1, 1]]]
    stock = [[1, 0]]
    fee = 1

    def price(d, r, o):
        return fee

    base = solve(types, stock, 1, 1, 1, price, gates=False)
    stream = checkpoints(types, stock, 1, 1, 1, price, baseline=base)
    types[0][1] = F(1, 4)
    stale = checkpoints(types, stock, 1, 1, 1, price, baseline=base)
    try:
        next(stale)
    except ValueError:
        pass
    else:
        raise AssertionError("old baseline accepted after probability change")
    first = next(stream)
    assert first.lower == first.upper == F(3, 4)
    types[0][2][0] = 1
    stock[0][0] = 0
    last = list(stream)[-1]
    assert last.lower == last.upper == F(3, 4)
    assert last.execute(lambda d, g: ((F(1),), ())) == (((0, 0),), 1)
    assert base.types[0][2] == (0, 1, 1) and base.stock == ((1, 0),)
    fee = 2
    try:
        next(checkpoints(*base.problem, price, baseline=base))
    except ValueError:
        pass
    else:
        raise AssertionError("old baseline accepted after price change")

    # Independent bits, but group gates depend on each other's members.
    def pair_only(d, r, o):
        return 1 if r == (2,) else 2

    iid = solve(((2, F(1, 2), (F(1, 2),) * 3),), ((4, 2),), 1, 1, 2, pair_only)
    parity = F(sum(sum(y) % 2 for y in product((0, 1), repeat=4)), 16)
    assert parity == F(1, 2) < iid.value == F(39, 64)
    print("frozen inputs checked, parity vs local gates", parity, iid.value)


def check_small():
    perfect = ((2, F(1, 4), (0, 1, 1)), (2, F(1, 2), (0, 1, 1)))
    noisy = ((2, F(1, 4), (F(1, 8), 1, F(3, 4))), (2, F(2, 3), (0, F(3, 4), 1)))
    stock = ((3, 1), (3, 1))
    count = 0
    for types, items, fee in [
        (perfect, stock, sample_price),
        (noisy, stock, _discount),
        (perfect, ((4, 2), (2, 1)), sample_price),
    ]:
        for gate in (False, True):
            oracle = identity_oracle(types, items, 2, fee, gates=gate)
            for B, K in product((3, 6, 7, 8, 10), (1, 2, 3)):
                plan = solve(types, items, B, K, 2, fee, gates=gate)
                assert plan.value == oracle(B, K)
                count += 1
    print("identity states", count)
    exact = solve(perfect, stock, 7, 2, 2, sample_price)
    base = solve(perfect, stock, 7, 2, 2, sample_price, gates=False)
    assert exact.value == replay(exact) == F(191, 128)
    assert base.value == F(11, 8)
    fallback = next(checkpoints(perfect, stock, 7, 2, 2, sample_price, baseline=base))
    assert fallback.plan is base and fallback.lower == base.value
    assert exact.action == ((0, 1), (0, 1))
    assert sum(v == exact.value for v in exact.q.values()) == 1
    print("two partitions", base.value, exact.value, exact.action, len(exact.table))
    assert ((0, 0), (1, 1)) not in solve(perfect, stock, 6, 2, 2, _discount).q
    print("partial-open overrun rejected")
    checks = 0
    for B in (6, 7, 9, 11):
        truth = solve(perfect, stock, B, 2, 2, sample_price).value
        lo, hi = F(0), F(2)
        for step in (4, 2, 1):
            safe = solve(perfect, stock, B, 2, 2, sample_price, step=step)
            opt = solve(perfect, stock, B, 2, 2, sample_price, step=step, upper=True)
            assert lo <= safe.value == replay(safe) <= truth <= opt.value <= hi
            guarded, losses = guarded_bound(opt)
            actual = replay(opt)
            assert guarded <= actual <= truth
            if sum(bool(v) for v in losses) <= 1:
                assert guarded == actual
            lo, hi = safe.value, opt.value
            checks += 1
    print("rounded brackets", checks, "world replays", 64 * (1 + 2 * checks))
    assert list(checkpoints(perfect, stock, 0, 2, 2, sample_price))[-1].upper == 0
    assert not list(checkpoints(perfect, stock, 7, 0, 2, sample_price))[-1].strict_first
    assert solve(perfect, stock, 7, 0, 2, sample_price).action is None
    # Two independent fair block bits; members inside each block are copies.
    worlds = list(product((0, 1), repeat=2))
    packed = F(sum(a for a, b in worlds), 4)
    split = F(sum(a or b for a, b in worlds), 4)
    assert packed == F(1, 2) < split == F(3, 4)
    print("correlated pairs packed/split", packed, split)


def check_large():
    types = ((4, F(1, 16), (0, 1, 1, 1, 1)), (3, F(1, 8), (0, 1, 1, 1)))
    ample = ((16000, 4000), (9000, 3000))
    scarce = ((24985, 6246), (15, 5))
    exact = solve(types, ample, 60, 6, 3, large_price)
    direct = solve(types, ample, 60, 6, 3, large_price, gates=False)
    assert exact.start[2] == exact.cap[60] == (125, 68, 30, 22)
    assert exact.value > direct.value and exact.action == ((0, 0), (0, 3))
    assert len(exact.table) <= (60 + 1) * (6 + 1)
    print(
        "ample N=25000",
        len(exact.table),
        "states",
        exact.start[2],
        f"direct={float(direct.value):.9f} both={float(exact.value):.9f}",
        exact.action,
    )
    for B, K in ((21, 4), (32, 5)):
        exact = solve(types, scarce, B, K, 3, large_price)
        print("scarce N=25000 budget", B, "exact states", len(exact.table))
        base = solve(types, scarce, B, K, 3, large_price, gates=False)
        for cert in checkpoints(types, scarce, B, K, 3, large_price, start=8, baseline=base):
            assert cert.lower <= exact.value <= cert.upper
            if cert.strict_first:
                assert (
                    cert.plan.action == exact.action
                    and sum(x == exact.value for x in exact.q.values()) == 1
                )
            print(
                "level",
                cert.step,
                f"[{float(cert.lower):.9f}, {float(cert.upper):.9f}]",
                "strict",
                cert.strict_first,
            )
            if cert.step == 8 and B == 21:
                assert cert.strict_first and cert.upper > cert.lower and cert.plan.upper
        assert cert.lower == cert.upper == exact.value


if __name__ == "__main__":
    check_snapshots()
    check_small()
    check_large()
