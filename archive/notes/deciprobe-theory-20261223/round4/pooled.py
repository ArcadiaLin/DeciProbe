"""T90.4. Joint post-freeze lotteries for a mandatory clean-path certificate.

The lottery is fixed before seeing any new audit evidence. T81 runtime
audits use the same one-shot account and never revise the returned set.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, lcm

from certification import Draw, Frozen, Look, _count, _number, _risk, _snapshot, _tail, clean_plan
from physical import Missing, ordered
from robust import _master, _vertices
from search import Illegal

Pair = tuple[int, int]
Lottery = tuple[tuple[Q, Pair], ...]


@dataclass(frozen=True)
class Design:
    budget: Q
    risk: Q
    parts: Lottery
    adversary: Lottery


def _clean(size, count, n):
    return Q(comb(size - count, n), comb(size, n))


def _bad(f, eps):
    (c, b, R), (d, e, O) = f.strata()
    last = O + 1
    for x in range(R + 1):
        lo, hi = -1, last
        while hi - lo > 1:
            y = (hi + lo) // 2
            if f.loss(c + b + x, d + e + y) > eps:
                hi = y
            else:
                lo = y
        if hi < last:
            yield x, hi
            last = hi
        if last == 0:
            break


def _affordable(R, O, fees, cap):
    d, e = fees
    last = -1
    for i in range(R if not d else min(R, cap // d), -1, -1):
        j = O if not e else min(O, (cap - d * i) // e)
        if j > last:
            yield i, j
            last = j
        if j == O:
            break


def _game(R, O, bad, fees, cap):
    if not bad:
        return Design(cap, Q(0), ((Q(1), (0, 0)),), ())
    columns = {
        tuple(-_clean(R, x, i) * _clean(O, y, j) for x, y in bad): (i, j)
        for i, j in _affordable(R, O, fees, cap)
    }
    values, parts, weights = _master((Q(0),) * len(bad), columns)
    dual = tuple((w, row) for w, row in zip(weights, bad, strict=True) if w)
    return Design(cap, -min(values), parts, dual)


def _problem(frozen, epsilon, fees):
    f, eps = _snapshot(frozen), _number(epsilon)
    d, e = map(_number, ordered(fees))
    (_, _, R), (_, _, O) = f.strata()
    return R, O, tuple(_bad(f, eps)), (d, e)


def design(frozen, *, epsilon, budget, fees=(1, 1)):
    """Exact smallest worst false certification risk under a hard audit cap."""
    return _game(*_problem(frozen, epsilon, fees), _number(budget))


def minimum(frozen, *, epsilon, delta, fees=(1, 1)):
    """Exact least hard budget for a mandatory certificate on every clean audit."""
    target = _risk(delta)
    R, O, bad, prices = _problem(frozen, epsilon, fees)
    if (0, 0) in bad:
        return None
    if not bad:
        return _game(R, O, bad, prices, Q(0))
    d, e = prices
    caps = sorted({d * i + e * j for i in range(R + 1) for j in range(O + 1)})
    lo, hi = -1, len(caps) - 1
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if _game(R, O, bad, prices, caps[mid]).risk <= target:
            hi = mid
        else:
            lo = mid
    return _game(R, O, bad, prices, caps[hi])


def uniform_size(frozen, *, epsilon, delta):
    """Equal loss weights, no K truncation. Least worst-case sample size."""
    f, eps, risk = _snapshot(frozen), _number(epsilon), _risk(delta)
    if (f.k is not None and f.k < f.size) or f.A != f.F:
        raise ValueError("equal A and F and no truncation required")
    (c, b, R), (d, e, O) = f.strata()
    m = eps // f.A - c - b - d - e + 1
    N = R + O
    if m <= 0:
        return None
    if m > N:
        return 0
    lo, hi = -1, N
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _clean(N, m, mid) <= risk:
            hi = mid
        else:
            lo = mid
    return hi


def uniform_split(frozen, n):
    """Hypergeometric quota distribution of one simple random sample."""
    (_, _, R), (_, _, O) = _snapshot(frozen).strata()
    if _count(n) > R + O:
        raise ValueError("sample too large")
    denominator = comb(R + O, n)
    return tuple(
        (Q(comb(R, i) * comb(O, n - i), denominator), (i, n - i))
        for i in range(max(0, n - O), min(R, n) + 1)
    )


def _pair(pair):
    x, y = map(_count, pair)
    return x, y


def upper(frozen, parts, sizes, hits, failed, delta):
    """Invert the *joint* law at one look. Caller must honor the precommitted draw."""
    f, risk = _snapshot(frozen), _risk(delta)
    (c, b, R), (d, e, O) = f.strata()
    mix = tuple((_number(w), _pair(pair)) for w, pair in parts)
    n, h, u = map(_pair, (sizes, hits, failed))
    if (
        any(not w or i > R or j > O for w, (i, j) in mix)
        or sum(w for w, _ in mix) != 1
        or n not in {pair for _, pair in mix}
        or any(h[s] + u[s] > n[s] for s in (0, 1))
    ):
        raise ValueError("inconsistent lottery, quota or feedback counts")
    totals = (range(h[s], N - n[s] + h[s] + u[s] + 1) for s, N in enumerate((R, O)))
    z = sum(h) + sum(u)
    return max(
        f.loss(c + b + x, d + e + y)
        for x, y in product(*totals)
        if sum(w * _tail((R, O), (x, y), pair, z) for w, pair in mix) > risk
    )


@dataclass(frozen=True)
class JointReport:
    status: str
    reason: str
    lower: Q
    upper: Q
    hard_upper: Q
    spent: tuple[Q, ...]
    draws: tuple[Draw, ...]
    parts: Lottery
    sizes: Pair | None
    delta: Q


def _ticket(parts, randbelow):
    denominator = lcm(*(p.denominator for p, _ in parts))
    ticket = _count(randbelow(denominator)) if denominator > 1 else 0
    if ticket >= denominator:
        raise ValueError("invalid uniform draw")
    for p, pair in parts:
        ticket -= int(p * denominator)
        if ticket < 0:
            return pair
    raise AssertionError("incomplete lottery")


def audit(receipt, *, epsilon, delta, fees, observe, randbelow):
    """One T81 audit, with integer layer prices. Observe returns (bit or None, fee).

    The same account is used by runtime.audit. It is opened before the first
    random draw. There is no retry after a missing or unsupported receipt.
    """
    import runtime

    if type(receipt) is not runtime.Run:
        raise TypeError("a T81 receipt is required")
    reason, parts, sizes = "FROZEN_EVIDENCE", (), None
    f = receipt.final
    inside = set(f.returned) if f is not None else set()
    account = receipt.audit_account
    prices = ()

    def schedule():
        # runtime.audit consumes the account *before* iterating this generator.
        nonlocal reason, parts, sizes, prices
        d, e = map(_count, ordered(fees))
        prices = d, e
        (c, b, R), (g, u, O) = f.strata()
        if f.loss(c, g) > epsilon or f.loss(c + b + R, g + u + O) <= epsilon:
            return
        if f.loss(c + b, g + u) > epsilon:
            reason = "BLOCKED"
            return
        cap = _count(account.limit)
        if (f.k is None or f.k >= f.size) and f.A == f.F and d == e:
            n = uniform_size(f, epsilon=epsilon, delta=delta)
            assert n is not None
            if n * d > cap:
                reason = "AUDIT_BUDGET"
                return
            parts = uniform_split(f, n)
        else:
            candidate = minimum(f, epsilon=epsilon, delta=delta, fees=prices)
            assert candidate is not None
            if candidate.budget > cap:
                reason = "AUDIT_BUDGET"
                return
            parts = candidate.parts
        if any(i * d + j * e > cap for _, (i, j) in parts):
            raise Illegal("unfunded quota")
        sizes = _ticket(parts, randbelow)
        reason = "JOINT_CHECKPOINT"
        # T75 handles the draw and hard bounds. No separate risk is spent here.
        yield Look(*sizes, Q(0))

    def quote(i):
        return prices[int(i not in inside)]

    def read(i):
        try:
            outcome = observe(i)
        except Exception as exc:
            account.charges.append((i, None))
            raise Missing("missing audit receipt", receipt, i) from exc
        if type(outcome) is not tuple or len(outcome) != 2:
            account.charges.append((i, None))
            raise Missing("malformed audit receipt", receipt, i, outcome)
        bit, amount = outcome
        if (bit is not None and (type(bit) is not int or bit not in (0, 1))) or (
            type(amount) is not int or amount != quote(i)
        ):
            # Invalid receipts cannot be returned to T81 as valid observations.
            account.charges.append((i, amount if type(amount) is int and amount >= 0 else None))
            raise Missing("audit price or protocol changed", receipt, i, outcome)
        return outcome

    hard = runtime.audit(
        receipt,
        schedule(),
        epsilon=epsilon,
        delta=delta,
        reserve=quote,
        observe=read,
        randbelow=randbelow,
    )
    bound = hard.hard_upper
    if sizes is not None:
        if len(hard.looks) != 1 or len(hard.draws) != sum(sizes):
            raise Missing("incomplete quota", receipt)
        hits, failed = [0, 0], [0, 0]
        for draw in hard.draws:
            s = int(draw.cid not in inside)
            hits[s] += draw.label == s
            failed[s] += draw.label is None
        bound = upper(f, parts, sizes, hits, failed, delta)
    status = (
        "VIOLATED" if hard.lower > epsilon else "CERTIFIED" if bound <= epsilon else "UNRESOLVED"
    )
    return JointReport(
        status,
        reason,
        hard.lower,
        bound,
        hard.hard_upper,
        hard.spent,
        hard.draws,
        parts,
        sizes,
        Q(delta),
    )


def _sets(ids):
    return [frozenset(p) for n in range(len(ids) + 1) for p in combinations(ids, n)]


def _identity(f, eps, fees):
    """Labeled subsets and LP vertex enumeration, with no count aggregation."""
    inside = set(f.returned)
    known = {i for i, y in f.known if y == int(i not in inside)}
    blocked = set(f.blocked)
    ids = set(range(f.size)) - blocked - dict(f.known).keys()
    pop = _sets(ids)
    bad = []
    paid = {}
    for s in pop:
        errors = s | blocked | known
        if f.loss(len(errors & inside), len(errors - inside)) > eps:
            bad.append(s)
        paid[s] = sum((fees[int(i not in inside)] for i in s), Q(0))
    bad = [s for s in bad if not any(t < s for t in bad)]
    for cap in sorted(set(paid.values())):
        ok = [s for s in pop if paid[s] <= cap]
        ok = [s for s in ok if not any(s < t for t in ok)]
        table = {tuple(Q(-s.isdisjoint(t)) for t in bad) for s in ok}
        yield cap, _vertices((Q(0),) * len(bad), table) if bad else Q(0)


def _check_games():
    cases = [
        (Frozen(n, tuple(range(r)), k, A=A, F=F), eps, fees)
        for n in range(4)
        for r in range(n + 1)
        for k in {r, n}
        for A, F, eps, fees in [
            (1, 1, 0, (1, 1)),
            (2, 1, 1, (1, 2)),
            (1, 0, 0, (0, 1)),
            (Q(2, 3), 2, Q(2, 3), (Q(3, 2), 0)),
        ]
    ]
    cases.extend(
        (Frozen(6, (0, 1, 2), 4, ((0, 0), (3, 0)), (5,), A=2), eps, (2, 1)) for eps in range(7)
    )
    cases.append((Frozen(4, (0, 1), None, A=2), 1, (1, 2)))
    count = 0
    for f, eps, fees in cases:
        grid = list(_identity(f, eps, fees))
        for cap, answer in grid:
            a = design(f, epsilon=eps, budget=cap, fees=fees)
            assert a.risk == answer and sum(p for p, _ in a.parts) == 1
            assert all(p > 0 and i * fees[0] + j * fees[1] <= cap for p, (i, j) in a.parts)
            count += 1
        for risk in (0, Q(1, 3), Q(1, 2)):
            expected = next((cap for cap, value in grid if value <= risk), None)
            answer = minimum(f, epsilon=eps, delta=risk, fees=fees)
            assert expected == (answer.budget if answer else None)
    print("identity LP cases/caps/minima", len(cases), count, len(cases) * 3)


def _check_uniform():
    checks = 0
    for N in range(7):
        pop = _sets(range(N))
        samples = [[s for s in pop if len(s) == n] for n in range(N + 1)]
        for m in range(1, N + 2):
            values = [
                max(
                    (Q(sum(s.isdisjoint(t) for s in row), len(row)) for t in pop if len(t) >= m),
                    default=Q(0),
                )
                for row in samples
            ]
            for r, risk in product(range(N + 1), (0, Q(1, 4), Q(1, 2))):
                f = Frozen(N, tuple(range(r)), None, A=2, F=2)
                n = uniform_size(f, epsilon=2 * m - 1, delta=risk)
                assert n == next(i for i, v in enumerate(values) if v <= risk)
                row = samples[n]
                hist = [len(s.intersection(f.returned)) for s in row]
                assert uniform_split(f, n) == tuple(
                    (Q(hist.count(i), len(row)), (i, n - i)) for i in sorted(set(hist))
                )
                checks += 1
    f = Frozen(5, (0, 1), 5, ((0, 0), (4, 0)), (1,))
    assert uniform_size(f, epsilon=1, delta=0) is None
    assert uniform_size(f, epsilon=2, delta=0) == 2
    assert uniform_size(f, epsilon=4, delta=0) == 0
    print("simple random samples", checks, "known/blocked", 3)


def _check_inversion(f, parts, delta):
    """Every truth and failure mask. Also maximize over masks per realized sample."""
    inside, outside = set(f.returned), set(range(f.size)) - set(f.returned)
    pop = _sets(range(f.size))

    def counts(s):
        return len(s & inside), len(s & outside)

    samples = []
    for p, pair in parts:
        row = [s for s in pop if counts(s) == pair]
        samples.extend((p / len(row), pair, s) for s in row)
    worst, worst_issue = Q(0), Q(0)
    calls = 0
    for bad in pop:
        loss = f.loss(*counts(bad))
        miss, issue = Q(0), Q(0)
        for p, pair, s in samples:
            bounds = []
            for failed in pop:
                h, u = counts((s & bad) - failed), counts(s & failed)
                bound = upper(f, parts, pair, h, u, delta)
                assert sum(h) + sum(u) or bound <= 1
                bounds.append(bound)
                calls += 1
            miss += p * (min(bounds) < loss)
            issue += p * (min(bounds) <= 1 < loss)
        worst, worst_issue = max(worst, miss), max(worst_issue, issue)
    assert worst_issue == worst == delta
    print("joint inversions", calls, "worst misses/false issues", worst, worst_issue)


def _check_runtime():
    from copy import deepcopy

    import runtime
    from decide import Lottery as PlanLottery
    from decide import expected
    from physical import Bill, Budget, Device, Query, Request, Space, Wave, World
    from search import evaluate

    def execute(*, cap=3, extra=True):
        # Low-tier affirmative at 0 and 1. Optional valid and failed reference.
        truth = (1, 1, 0, 0) + ((1, 0, 0) if extra else ())
        ids = (0, 1, 4, 5) if extra else (0, 1)
        keys = tuple(str(i) for i in ids)
        specs = tuple(Request(str(i), "S0", (i,), tier=int(i >= 4)) for i in ids)
        world = World((1,), truth, {str(i): () if i == 5 else (1,) for i in ids})
        budget = Budget(Bill(exec=len(ids), audit=8), ((("exec", "audit"), len(ids) + cap),))
        p = Space(Query(budget, fn=int(not extra)), Device(1, complete=True), specs, (world,))
        goal = runtime.Intent(((expected(p, (1,)),),), (), False)
        answer = (0, 1, 4) if extra else (0, 1)
        point = evaluate(p, lambda h: Wave((keys[len(h)],)) if len(h) < len(ids) else answer)
        receipt = runtime.run(
            p,
            goal,
            PlanLottery(((Q(1), point),)),
            observe=lambda wave: p.predict(wave.keys, 0),
            randbelow=lambda n: 0,
            auditable=range(6 if extra else 4),
        )
        assert receipt.audit_account.limit == cap
        if extra:
            assert receipt.final.known == ((4, 1),) and receipt.final.blocked == (5, 6)
        return receipt

    def inspect(r, coin=0, bit=lambda i: (int(i < 2), 1), eps=2):
        return audit(
            r, epsilon=eps, delta=Q(1, 4), fees=(1, 1), observe=bit, randbelow=lambda n: coin % n
        )

    def old(r):
        return runtime.audit(r, (), epsilon=0, delta=0, reserve=None, observe=None, randbelow=None)

    def reject(call, error):
        try:
            call()
        except error:
            return
        raise AssertionError("bad receipt or reused account admitted")

    for coin, pair in enumerate(((1, 2), (2, 1))):
        r = execute()
        copy, before = deepcopy(r), r.final
        out = inspect(r, coin)
        assert out.sizes == pair and out.status == "CERTIFIED" and out.upper == 2
        assert out.spent == (3,) and out.hard_upper == 3 and r.final == before
        bought = {d.cid for d in out.draws}
        assert len(bought) == 3 and bought <= set(range(4))
        assert r.audit_account.charges == [(d.cid, 1) for d in out.draws]
        reject(lambda r=r: old(r), Illegal)
        reject(lambda copy=copy: inspect(copy), Illegal)
    used = execute()
    old(used)
    reject(lambda: inspect(used), Illegal)
    for ticket, pair in enumerate(((2, 1), (2, 1), (0, 2))):
        r = execute(cap=4, extra=False)
        out = audit(
            r,
            epsilon=1,
            delta=Q(1, 3),
            fees=(1, 2),
            observe=lambda i: (int(i < 2), 1 + int(i >= 2)),
            randbelow=lambda n, ticket=ticket: ticket % n,
        )
        assert out.status == "CERTIFIED" and out.spent == (4,) and out.sizes == pair
    violated = inspect(execute(), bit=lambda i: (int(i >= 2), 1))
    assert violated.status == "VIOLATED" and violated.lower == 3
    failed = inspect(execute(), bit=lambda i: (None, 1))
    assert failed.status == "UNRESOLVED" and failed.spent == (3,)
    for cap, eps, reason in ((2, 2, "AUDIT_BUDGET"), (3, 1, "BLOCKED"), (3, 6, "FROZEN_EVIDENCE")):
        r = execute(cap=cap)
        out = inspect(r, bit=None, eps=eps)
        assert out.reason == reason and out.spent == (0,) and not r.audit_account.charges
        assert out.status == ("CERTIFIED" if eps == 6 else "UNRESOLVED")
        reject(lambda r=r: inspect(r), Illegal)

    def bad_draw(n):
        raise RuntimeError("no audit receipt")

    for observe, amount in (
        (lambda i: (1, 2), 2),
        (lambda i: (2, 1), 1),
        (lambda i: (), None),
        (bad_draw, None),
    ):
        r = execute()
        reject(lambda r=r, observe=observe: inspect(r, bit=observe), Missing)
        assert r.audit_account.charges == [(0, amount)]
        reject(lambda r=r: old(r), Illegal)

    r = execute()

    def ticket(n):
        reject(lambda: old(r), Illegal)
        return n

    reject(
        lambda: audit(r, epsilon=2, delta=Q(1, 4), fees=(1, 1), observe=None, randbelow=ticket),
        ValueError,
    )
    assert r.audit_account.opened and not r.audit_account.charges
    print("T81 quotas equal/unequal 2 3 failures paid", failed.spent[0], "bad receipts 4")


def _examples():
    f = Frozen(20, tuple(range(10)), None)
    risk = Q(1, 20)
    fixed = clean_plan(f, epsilon=0, delta=risk)
    n = uniform_size(f, epsilon=0, delta=risk)
    assert fixed == (20, 10, 10) and n == 19
    parts = uniform_split(f, n)
    assert parts == ((Q(1, 2), (9, 10)), (Q(1, 2), (10, 9)))
    a = minimum(f, epsilon=0, delta=risk)
    assert a.budget == n and a.risk == risk
    for _, pair in parts:
        assert upper(f, parts, pair, (0, 0), (0, 0), risk) == 0
        assert upper(f, ((1, pair),), pair, (0, 0), (0, 0), risk) == 1
    print("equal fixed/joint", fixed[0], n, "risk", a.risk)
    f = Frozen(4, (0, 1), None, A=2)
    risk, fees = Q(1, 3), (1, 2)
    fixed = clean_plan(f, epsilon=1, delta=risk, costs=fees)
    a = minimum(f, epsilon=1, delta=risk, fees=fees)
    assert fixed == (5, 1, 2) and a.budget == 4 and a.risk == risk
    assert sorted(a.parts) == [(Q(1, 3), (0, 2)), (Q(2, 3), (2, 1))]
    print("unequal fixed/joint", fixed[0], a.budget, "risk", a.risk)
    _check_inversion(f, a.parts, risk)


if __name__ == "__main__":
    _examples()
    _check_games()
    _check_uniform()
    _check_runtime()
