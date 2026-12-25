"""T71–T72. Certified worst shortfall from a scalar best-response oracle.

Inputs are exact integer/Fraction vectors. A response is (values, policy)
or (values, policy, additive_error). Policies remain opaque to this module.
The oracle is responsible for a common hard support and correct valuation.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from math import isqrt, lcm

ZERO, ONE = F(0), F(1)
Vector = tuple[F, ...]
Parts = tuple[tuple[F, object], ...]


def _exact(x):
    if type(x) not in (int, F):
        raise TypeError("use integers or Fractions")
    return F(x)


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), ZERO)


def _diff(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class Certificate:
    lower: F | None  # None means -infinity before the first support query.
    upper: F
    parts: Parts
    values: Vector
    weights: Vector | None  # A dual witness, not an estimate of the true model.
    support_cap: F | None
    calls: int
    tolerance: F
    stop: str
    rate_bound: F | None = None

    @property
    def gap(self):
        return None if self.lower is None else self.upper - self.lower

    @property
    def status(self):
        if self.upper <= self.tolerance:
            return "PROTECTED"
        if self.lower is not None and self.lower > self.tolerance:
            return "PROTECTION_CONFLICT"
        return "UNRESOLVED"

    def draw(self, randbelow):
        """Call once at query start with an unbiased integer generator."""
        den = lcm(*(p.denominator for p, _ in self.parts))
        ticket = randbelow(den) if den > 1 else 0
        if type(ticket) is not int or not 0 <= ticket < den:
            raise ValueError("invalid random draw")
        for p, policy in self.parts:
            ticket -= int(p * den)
            if ticket < 0:
                return policy
        raise ValueError("invalid mixture")


class _Problem:
    def __init__(self, target, oracle, tolerance, target_lower):
        self.t = tuple(map(_exact, target))
        self.h = len(self.t)
        if not self.h:
            raise ValueError("at least one model is required")
        self.lo = self.t if target_lower is None else self.vector(target_lower)
        self.width = max(_diff(self.t, self.lo))
        if min(_diff(self.t, self.lo)) < 0:
            raise ValueError("inconsistent target interval")
        self.oracle = oracle
        self.tolerance = _exact(tolerance)
        self.calls = 0
        self.lower = self.weights = self.cap = None

    def vector(self, raw):
        v = tuple(map(_exact, raw))
        if len(v) != self.h:
            raise ValueError("wrong dimension")
        return v

    def ask(self, w):
        result = tuple(self.oracle(w))
        if len(result) not in (2, 3):
            raise ValueError("expected (values, policy[, additive_error])")
        v, policy = self.vector(result[0]), result[1]
        error = _exact(result[2]) if len(result) == 3 else ZERO
        if error < 0:
            raise ValueError("negative oracle error")
        cap = _dot(w, v) + error
        lower = _dot(w, self.lo) - cap
        self.calls += 1
        if self.lower is None or self.lower < lower:
            self.lower, self.weights, self.cap = lower, w, cap
        return v, policy, error, cap

    def certificate(self, values, parts, reason, rate=None):
        upper = max(_diff(self.t, values))
        if self.lower is not None and self.lower > upper:
            raise ValueError("inconsistent support or oracle error certificate")
        return Certificate(
            self.lower,
            upper,
            parts,
            values,
            self.weights,
            self.cap,
            self.calls,
            self.tolerance,
            reason,
            rate,
        )


def _master(t, columns):
    """Restricted zero-sum game. Shift losses to positive entries, use exact simplex."""
    h, n = len(t), len(columns)
    shift = ONE - min(min(_diff(t, v)) for v in columns)
    rows = [
        [t[i] - v[i] + shift for v in columns] + [F(i == k) for k in range(h)] + [ONE]
        for i in range(h)
    ]
    objective = [-ONE] * n + [ZERO] * (h + 1)
    basic = list(range(n, n + h))
    while True:
        j = next((c for c, z in enumerate(objective[:-1]) if z < 0), None)
        if j is None:
            break

        # Lexicographic ratio with symbolic RHS (1+e, 1+e^2, ...).
        def ratio(i, j=j):
            row = rows[i]
            return tuple(x / row[j] for x in (row[-1], *row[n:-1]))

        i = min((k for k in range(h) if rows[k][j] > 0), key=ratio)
        pivot = rows[i]
        pivot[:] = [x / pivot[j] for x in pivot]
        for row in [*rows, objective]:
            if row is not pivot and row[j]:
                factor = row[j]
                row[:] = [x - factor * y for x, y in zip(row, pivot, strict=True)]
        basic[i] = j
    scale = objective[-1]
    probabilities = [ZERO] * n
    for row, j in zip(rows, basic, strict=True):
        if j < n:
            probabilities[j] = row[-1] / scale
    weights = tuple(x / scale for x in objective[n:-1])
    assert min(weights) >= 0 and sum(weights) == 1
    assert min(probabilities) >= 0 and sum(probabilities) == 1
    active = [(p, v) for p, v in zip(probabilities, columns, strict=True) if p]
    values = tuple(sum(p * v[i] for p, v in active) for i in range(h))
    parts = tuple((p, columns[v]) for p, v in active)
    loss = max(_diff(t, values))
    assert loss == min(_dot(weights, _diff(t, v)) for v in columns) == ONE / scale - shift
    return values, parts, weights


def robust(
    target,
    oracle,
    *,
    max_calls=None,
    tolerance=0,
    seed=(),
    stop_when_decided=False,
    target_lower=None,
    checkpoint=None,
):
    """Column generation. Return a certificate after at most max_calls queries.

    For each model, target is an exact benchmark or the certified upper
    endpoint if target_lower is provided. Seed entries are (values, policy).
    No prior is required. An oracle exception propagates unchanged. Pass
    checkpoint to receive an incumbent before the next oracle call.
    """
    if max_calls is not None and (type(max_calls) is not int or max_calls < 0):
        raise ValueError("max_calls must be a nonnegative integer or None")
    game = _Problem(target, oracle, tolerance, target_lower)
    columns = {}
    cuts = []
    for v, policy in seed:
        columns.setdefault(game.vector(v), policy)
    if not columns:
        if max_calls == 0:
            raise ValueError("zero calls require a feasible seed")
        w = (ONE / game.h,) * game.h
        v, policy, _, cap = game.ask(w)
        columns[v] = policy
        cuts.append((w, cap))

    while True:
        values, parts, w = _master(game.t, columns)
        result = game.certificate(values, parts, "EXACT")
        if result.gap == 0:
            return result
        if stop_when_decided and result.status != "UNRESOLVED":
            return game.certificate(values, parts, "DECIDED")
        if game.calls == max_calls:
            return game.certificate(values, parts, "CALL_LIMIT")
        if checkpoint is not None:
            checkpoint(game.certificate(values, parts, "CHECKPOINT"))
        support = max(_dot(w, v) for v in columns)
        v, policy, _, cap = game.ask(w)
        if support > cap or any(_dot(u, v) > bound for u, bound in cuts):
            raise ValueError("oracle bound excludes a known feasible policy")
        if _dot(w, v) <= support:
            reason = "EXACT" if result.upper == game.lower else "ORACLE_OR_TARGET_GAP"
            return game.certificate(values, parts, reason)
        cuts.append((w, cap))
        columns[v] = policy


def robust_mw(target, oracle, *, rounds, tolerance=0, target_lower=None, stop_when_decided=False):
    """Bounded-round alternative without a simplex solve or a user learning rate.

    Adaptive restarts depend only on spreads of the already returned columns.
    The mixture selects a round uniformly once at the query root.
    """
    if type(rounds) is not int or rounds <= 0:
        raise ValueError("rounds must be a positive integer")
    game = _Problem(target, oracle, tolerance, target_lower)
    h = game.h
    log_bound = (h - 1).bit_length()
    eta = min(ONE, F(isqrt(4 * rounds * log_bound) + 1, rounds))
    scale = peak = error_sum = ZERO
    sums, weights = [ZERO] * h, [ONE] * h
    selected = {}
    for t in range(1, rounds + 1):
        norm = sum(weights)
        w = tuple(x / norm for x in weights)
        v, policy, error, _ = game.ask(w)
        error_sum += error
        count = selected.get(v, (0, None))[0]
        selected[v] = (count + 1, policy)
        sums = [x + y for x, y in zip(sums, v, strict=True)]
        values = tuple(x / t for x in sums)
        upper = max(_diff(game.t, values))
        if upper == game.lower:
            reason = "EXACT"
            break
        if stop_when_decided and (upper <= game.tolerance or game.lower > game.tolerance):
            reason = "DECIDED"
            break
        loss = _diff(game.t, v)
        low = min(loss)
        spread = max(loss) - low
        peak = max(peak, spread)
        if spread > scale:
            scale = max(2 * scale, spread)
            weights = [ONE] * h
        elif scale:
            weights = [
                x * (ONE + eta * (u - low) / scale) for x, u in zip(weights, loss, strict=True)
            ]
    else:
        reason = "CALL_LIMIT"

    # Even the strongest dual witness must cover every observed feasible column.
    if any(_dot(game.weights, v) > game.cap for v in selected):
        raise ValueError("oracle bound excludes a known feasible policy")
    parts = tuple((F(c, t), policy) for c, policy in selected.values())
    if reason == "EXACT":
        return game.certificate(values, parts, reason, ZERO)
    # Include a last round that triggered early exit before the weight update.
    loss = _diff(game.t, v)
    peak = max(peak, max(loss) - min(loss))
    rate = peak * ((4 * log_bound / eta + 4) / t + eta) + error_sum / t + game.width
    cert = game.certificate(values, parts, reason, rate)
    assert cert.gap <= rate
    return cert


def scan_oracle(models, budget, *, preferred_miss=F(1, 2), ordinary_miss=1):
    """T71. Single slot, unit S0 actions only. Each type has at least budget rows."""
    from heapq import heapify, heapreplace

    q, r = _exact(preferred_miss), _exact(ordinary_miss)
    if type(models) is not int or models < 1 or type(budget) is not int or budget < 0:
        raise ValueError("invalid model count or scan capacity")
    if not 0 < q < r <= 1:
        raise ValueError("need 0 < preferred_miss < ordinary_miss <= 1")
    ratio, factor = q / r, r**budget

    def solve(weights):
        if len(weights) != models or min(weights) < 0:
            raise ValueError("invalid scan weights")
        heap = [(-_exact(w), i) for i, w in enumerate(weights)]
        heapify(heap)
        counts = [0] * models
        for _ in range(budget):
            neg, i = heap[0]
            counts[i] += 1
            heapreplace(heap, (neg * ratio, i))
        return tuple(ONE - factor * ratio**c for c in counts), tuple(counts)

    return solve


def run_scan(counts, observe):
    """observe(type_id, local_id) charges one S0 and returns its binary decision."""
    for i, n in enumerate(counts):
        for j in range(n):
            hit = observe(i, j)
            if type(hit) not in (bool, int) or hit not in (0, 1):
                raise ValueError("unexpected S0 outcome")
            if hit:
                return ((i, j),)
    return ()


def _scan_loss(h, b, q=F(1, 2), r=ONE):
    m, u = divmod(b, h)
    s = q / r
    return r**b * s**m * (ONE - F(u, h) * (ONE - s)) - q**b


# Independent tests. Only these small checks enumerate full payoff tables.


def _vertices(target, table):
    """Enumerate active constraints on the original unshifted mixture LP."""
    h = len(target)
    optimum = None
    for s in range(1, min(h, len(table)) + 1):
        for support in combinations(table, s):
            for active in combinations(range(h), s):
                # Unknowns (mixture probabilities, worst shortfall).
                mat = [[ONE] * s + [ZERO, ONE]] + [
                    [v[i] for v in support] + [ONE, target[i]] for i in active
                ]
                for j in range(s + 1):
                    pivot = next((i for i in range(j, s + 1) if mat[i][j]), None)
                    if pivot is None:
                        break
                    mat[j], mat[pivot] = mat[pivot], mat[j]
                    mat[j] = [F(x, mat[j][j]) for x in mat[j]]
                    for k in range(s + 1):
                        if k != j:
                            mat[k] = [x - mat[k][j] * y for x, y in zip(mat[k], mat[j])]
                else:
                    p = [row[-1] for row in mat[:-1]]
                    if min(p) < 0:
                        continue
                    loss = max(
                        target[i] - sum(prob * v[i] for prob, v in zip(p, support))
                        for i in range(h)
                    )
                    if loss == mat[-1][-1] and (optimum is None or loss < optimum):
                        optimum = loss
    assert optimum is not None
    return optimum


def _lookup(table):
    def query(w):
        j = max(range(len(table)), key=lambda i: _dot(w, table[i]))
        return table[j], j

    return query


def _verify(cert, target, table, answer):
    assert sum(p for p, _ in cert.parts) == 1 and all(p > 0 for p, _ in cert.parts)
    assert cert.lower <= answer <= cert.upper
    assert cert.values == tuple(
        sum(p * table[j][i] for p, j in cert.parts) for i in range(len(target))
    )
    assert cert.upper == max(_diff(target, cert.values))
    assert max(_dot(cert.weights, v) for v in table) <= cert.support_cap
    assert cert.lower == _dot(cert.weights, target) - cert.support_cap


def _games():
    total = 0
    for h, n, k in product(range(1, 6), range(1, 6), range(3)):
        target = tuple(F((i + k) % 4 - 1, 3) for i in range(h))
        table = [
            tuple(F(((i + k + 1) * (j + 3) + j * j) % 7 - 3, 2) for i in range(h)) for j in range(n)
        ]
        answer, oracle = _vertices(target, table), _lookup(table)
        cert = robust(target, oracle)
        _verify(cert, target, table, answer)
        assert cert.gap == 0 and len(cert.parts) <= h
        for t in (1, 3):
            _verify(robust(target, oracle, max_calls=t), target, table, answer)
        _verify(robust_mw(target, oracle, rounds=16), target, table, answer)
        total += 1
    print("vertex cross-checks", total, "games x 4 modes")


def _boundaries():
    # Three models, one inspection. Every point on the simplex boundary
    # has support 1, yet the two problems differ in their attainable guarantee.
    axes = [(0, 1, 1), (1, 0, 1), (1, 1, 0)]
    target = (F(3, 4),) * 3
    for p in (F(1, 4), F(3, 4)):
        table = [*axes, (p,) * 3]
        cert = robust(target, _lookup(table))
        _verify(cert, target, table, _vertices(target, table))
        print("hidden column", p, cert.status, cert.upper)
    prior = []
    oracle = _lookup(axes)
    cert = robust(target, oracle, tolerance=F(1, 12), checkpoint=prior.append)
    assert cert.status == "PROTECTED" and cert.gap == 0
    assert prior[0].status == "UNRESOLVED" and cert.upper == F(1, 12)
    assert robust(target, oracle, stop_when_decided=True).calls == 1
    assert len(cert.parts) == 3
    print("interrupted", prior[0].lower, prior[0].upper, prior[0].status)
    fallback = robust((0, 1, 1), oracle, seed=[(axes[0], 0)], max_calls=0)
    assert fallback.status == "PROTECTED" and fallback.lower is None
    assert fallback.draw(lambda _: 0) == 0

    # Missing columns: a fallback alone is not a certified optimal response.
    def rough(w):
        return axes[0], 0, ONE - _dot(w, axes[0])

    via = robust(target, rough)
    assert via.lower == -F(1, 4) and via.upper == F(3, 4)
    assert via.status == "UNRESOLVED"
    print("approximate", via.lower, via.upper, via.stop)
    interval = robust(target, oracle, target_lower=(F(2, 3),) * 3)
    assert interval.lower == 0 and interval.upper == F(1, 12)
    assert interval.status == "UNRESOLVED"
    unit = robust((1,), lambda w: ((1,), "policy", F(1, 8)))
    assert unit.lower == -F(1, 8) and unit.upper == 0
    assert robust((0,), lambda w: ((1,), "policy")).upper == -1
    contradictory = iter([((1, 1), 0), ((0, 0), 1)])
    try:
        robust_mw((1, 0), lambda _: next(contradictory), rounds=2)
    except ValueError as exc:
        assert "oracle bound" in str(exc)
    else:
        raise AssertionError("inconsistent oracle at the same weight")


def _feedback():
    """K=1, two purchases. P yields a grade only on misses. X_i hits in model i."""
    # Plan = first item, actions for grades 0,1,2. -1 means stop, 3 means P.
    plans = [(-1, ())]
    plans.extend((3, nexts) for nexts in product(range(-1, 3), repeat=3))
    plans.extend((i, (j,)) for i in range(3) for j in range(-1, 4) if i != j)
    table = []
    for first, nexts in plans:
        values = []
        for env in range(3):
            u = ZERO
            for p, z in product((0, 1), range(3)):
                mass = F(4 if z == env else 1, 12)
                bits = [i == env for i in range(3)] + [p]
                if first == -1:
                    continue
                if bits[first]:
                    u += mass
                    continue
                last = nexts[z if first == 3 else 0]
                if last != -1 and bits[last]:
                    u += mass
            values.append(u)
        table.append(tuple(values))
    assert len(table) == 77
    scored = robust((1, 1, 1), _lookup(table))
    assert scored.upper == scored.lower == F(1, 6)
    assert plans[scored.draw(lambda _: 0)] == (3, (0, 1, 2))
    reset = F(1, 2) + F(1, 2) * F(1, 3)
    print("graded feedback", len(plans), "policies", scored.values[0], "reset", reset)


def _scans():
    total = 0
    for h, b, r in product(range(2, 5), range(5), (ONE, F(3, 4))):
        oracle = scan_oracle(h, b, ordinary_miss=r)
        target = (ONE - F(1, 2) ** b,) * h
        cert = robust(target, oracle)
        assert cert.lower == cert.upper == _scan_loss(h, b, r=r)
        # Every all-miss sequence of candidate types is evaluated directly.
        for w in (cert.weights, tuple(F(2 * (i + 1), h * (h + 1)) for i in range(h))):
            optimum = max(
                sum(
                    w[i] * (ONE - F(1, 2) ** order.count(i) * r ** (b - order.count(i)))
                    for i in range(h)
                )
                for order in product(range(h), repeat=b)
            )
            assert _dot(w, oracle(w)[0]) == optimum
            total += 1
    print("all-miss sequence checks", total)
    # 100,000 exchangeable candidates per type; only a type count vector is needed.
    h, b = 10, 81
    target = (ONE - F(1, 2) ** b,) * h
    oracle = scan_oracle(h, b)
    seed = []
    for i in range(h):
        counts = tuple(8 + int(i == j) for j in range(h))
        seed.append((tuple(ONE - F(1, 2) ** k for k in counts), counts))
    cold = robust(target, oracle, max_calls=12, tolerance=_scan_loss(h, b))
    warm = robust(target, oracle, seed=seed, max_calls=1, tolerance=_scan_loss(h, b))
    assert cold.status == "UNRESOLVED" and warm.status == "PROTECTED"
    assert warm.lower == warm.upper == _scan_loss(h, b)
    print("million-item calls/gap", cold.calls, cold.gap, warm.calls, warm.gap)
    for ticket in range(h):
        calls = []

        def read(i, j, calls=calls, ticket=ticket):
            calls.append((i, j))
            return len(calls) == ticket + 1

        policy = warm.draw(lambda _, t=ticket: t)
        assert policy[ticket] == 9
        assert run_scan(policy, read) == (calls[-1],)
        assert len(calls) == ticket + 1 and len(set(calls)) == len(calls)
    print("million-item loss", warm.upper, "plans", len(warm.parts))
    mw = robust_mw(target, oracle, rounds=64)
    assert mw.lower <= warm.upper <= mw.upper
    print("multiplicative gap <= bound", mw.gap, mw.rate_bound)


if __name__ == "__main__":
    _games()
    _boundaries()
    _feedback()
    _scans()
