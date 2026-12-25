"""T106. Different direct prices, fixed successes, shared LIMIT and private coins."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate
from math import comb, gcd

if __package__:
    from .blindfold import Missing, Receipt, Record, Ticket
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "round4"))
    from blindfold import Missing, Receipt, Record, Ticket

from physical import count, ordered


@dataclass(frozen=True)
class Job:
    scope: str  # frozen candidate order, protocol and price version
    prices: tuple[int, ...]  # reliable exact single-call prices, including paid failures
    budget: int
    k: int | None
    failures: int | None = None  # at most this many invalid items, fixed before any draw
    complete: bool = False

    def __post_init__(self):
        if self.complete is not True:
            raise Missing("need exact singleton prices and full fixed-layout support")
        if type(self.scope) is not str or not self.scope.strip():
            raise ValueError("bind the request map and protocol")
        object.__setattr__(self, "prices", ordered(self.prices))
        if any(not count(c) for c in self.prices):
            raise ValueError("positive integer charges required")
        count(self.budget)
        if self.k is not None:
            count(self.k)
        if self.failures is not None and count(self.failures) > len(self.prices):
            raise ValueError("invalid failure cap")

    @property
    def limit(self):
        return len(self.prices) if self.k is None else min(self.k, len(self.prices))


def gate(k, h):
    """Probability of taking the expensive item after h hits in k-1 cheap reads."""
    if count(k) < 2 or count(h) >= k:
        raise ValueError("require K >= 2 and a paid count between zero and K-1")
    n = k + 1
    # Sum the shorter side of one parity class of Pascal's triangle.
    reflect = h > (n - 2) // 2
    stop = n - h - 2 if reflect else h
    j = stop % 2
    term = n if j else 1
    total = term
    while j < stop:
        term = term * (n - j) * (n - j - 1) // ((j + 1) * (j + 2))
        total += term
        j += 2
    if reflect:
        total = (1 << k) - total
    return F(total, (1 << k) * comb(k - 1, h))


def _omit(items, rank):
    """Uniform rank in [0,C(n,2)); return the paid prefix and two spare IDs."""
    n = len(items)
    for i in range(n - 1):
        if rank < n - i - 1:
            j = i + rank + 1
            return items[:i] + items[i + 1 : j] + items[j + 1 :], (items[i], items[j])
        rank -= n - i - 1
    raise ValueError("invalid pair rank")


@dataclass(frozen=True)
class Run:
    status: str
    reason: str
    spent: int | None
    returned: tuple[int, ...] | None
    records: tuple[Record, ...]
    draws: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Plan:
    job: Job
    mode: str
    ids: tuple[int, ...]
    regret: F  # upper guarantee for this plan
    fee: int  # maximum over all fixed layouts and allowed draws

    def execute(self, observe, *, randbelow=None):
        job = self.job
        if self.mode != "fixed" and not callable(randbelow):
            raise Missing("need private uniform draws independent of the frozen layout")
        if len(set(self.ids)) != len(self.ids) or any(
            count(i) >= len(job.prices) for i in self.ids
        ):
            raise ValueError("invalid item sequence")
        records, returned, draws = [], [], []
        spent = invalid = 0

        def finish(reason, *, frozen=False, known=True):
            return Run(
                "FROZEN" if frozen else "SUPPORT_FAILURE",
                reason,
                spent if known else None,
                tuple(returned) if frozen else None,
                tuple(records),
                tuple(draws),
            )

        def draw(denominator):
            try:
                x = randbelow(denominator)
            except (OSError, RuntimeError, ValueError, EOFError, StopIteration):
                return None
            if type(x) is not int or not 0 <= x < denominator:
                return None
            draws.append((denominator, x))
            return x

        def emit(ids, allowance):
            nonlocal spent, invalid
            for i in ids:
                if len(returned) >= job.limit:
                    return finish("SATISFIED", frozen=True)
                fee = job.prices[i]
                if not fee <= allowance <= min(self.fee, job.budget) - spent:
                    raise ValueError("bad path reserve")
                ticket = Ticket(job.scope, len(records), (i,), fee)
                try:
                    z = observe(ticket)
                except (OSError, RuntimeError, EOFError, StopIteration) as e:
                    z = ("TRANSPORT_ERROR", type(e).__name__)
                records.append(Record(ticket, allowance, z))
                if type(z) is not Receipt or z.ticket is not ticket:
                    return finish("UNBOUND_RECEIPT", known=False)
                if type(z.fee) is not int or z.fee < 0:
                    return finish("UNKNOWN_PRICE", known=False)
                spent += z.fee
                if z.fee != fee:
                    return finish("PRICE_CHANGED")
                allowance -= fee
                if type(z.bits) is not tuple or len(z.bits) != 1:
                    return finish("INVALID_READOUT")
                bit = z.bits[0]
                if bit is None:
                    invalid += 1
                    if job.failures is not None and invalid > job.failures:
                        return finish("FAILURE_CAP")
                elif type(bit) is not int or bit not in (0, 1):
                    return finish("INVALID_READOUT")
                elif bit:
                    returned.append(i)
            return None

        def tail(ids):
            return emit(ids, sum(job.prices[i] for i in ids)) or finish("END", frozen=True)

        route = self.start(draw)
        if route is None:
            return finish("BAD_DRAW")
        if refusal := emit(route.prefix, self.fee):
            return refusal
        ids = route.after(len(returned), draw)
        if ids is None:
            return finish("BAD_DRAW")
        return tail(ids)

    def start(self, draw):
        job = self.job
        if self.mode == "fixed":
            return Route((), self.ids)
        if self.mode == "ticks":
            prices, width, total = _ticks(job, self.ids)
            start = draw(total)
            if start is None:
                return None
            order = []
            offset = 0
            for i, price in zip(self.ids, prices, strict=True):
                if (offset - start) % total + price <= width:
                    order.append(i)
                offset += price
            return Route((), tuple(order))
        if self.mode == "cyclic":
            start = draw(len(self.ids))
            if start is None:
                return None
            order = self.ids[start:] + self.ids[:start]
            bill = 0
            for j, i in enumerate(order):
                bill += job.prices[i]
                if bill > job.budget:
                    order = order[:j]
                    break
            return Route((), tuple(order))
        if self.mode not in ("adaptive", "mixed"):
            raise ValueError("unknown policy")
        cheap, expensive = self.ids[:-1], self.ids[-1:]
        rank = draw(comb(len(cheap), 2))
        if rank is None:
            return None
        first, pair = _omit(cheap, rank)
        if self.mode == "mixed":
            # Both coins precede the first dispatch, independent of every response.
            prior = draw(5)
            if prior is None:
                return None
            return Route((), first + (expensive if prior < 3 else pair))
        return Route(first, pair, expensive)


@dataclass(frozen=True)
class Route:
    prefix: tuple
    tail: tuple
    expensive: tuple = ()

    def after(self, h, draw):
        if not self.expensive:
            return self.tail
        probability = gate(len(self.prefix) + 1, h)
        pick = draw(probability.denominator)
        if pick is None:
            return None
        return self.expensive if pick < probability.numerator else self.tail


@dataclass(frozen=True)
class Certificate:
    kind: str
    ids: tuple[int, ...] = ()
    hits: int = 0


@dataclass(frozen=True)
class Decision:
    lower: F
    plan: Plan
    static: Plan
    deterministic: Plan
    witness: Certificate

    @property
    def upper(self):
        return self.plan.regret

    @property
    def status(self):
        return "OPTIMAL" if self.lower == self.upper else "FEASIBLE"


def _fixed(job, ids, m, prefix):
    used = ids[:m] if job.limit else ()
    remaining = bisect_right(prefix, prefix[m] + job.budget) - 1 - m
    return Plan(job, "fixed", used, F(min(job.limit, remaining)), prefix[len(used)])


def _circle(job, ids, m):
    """Mix maximal affordable circular windows. Use marginals for two upper bounds."""
    n = len(ids)
    # Interleave largest and smallest costs to reduce differences in starting positions.
    h = n // 2
    circle = tuple(i for j in range(h) for i in (ids[-j - 1], ids[j])) + ids[h : n - h]
    delta = [0] * (2 * n + 1)
    end = fee = maximum = 0
    for j in range(n):
        while end < j + n and fee + job.prices[circle[end % n]] <= job.budget:
            fee += job.prices[circle[end % n]]
            end += 1
        maximum = max(maximum, fee)
        delta[j] += 1
        delta[end] -= 1
        fee -= job.prices[circle[j]]
    contain = tuple(accumulate(delta))
    loss = [(F(n - contain[j] - contain[j + n], n), job.prices[i]) for j, i in enumerate(circle)]
    quota = sum((x for x, c in sorted(loss, reverse=True)[: min(job.limit, m)]), F(0))
    fractional = F(0)
    budget = job.budget
    for x, fee in sorted(loss, key=lambda t: -t[0] / t[1]):
        fractional += x * min(budget, fee) / fee
        budget -= fee
        if budget <= 0:
            break
    return Plan(job, "cyclic", circle, min(quota, fractional), maximum)


def _ticks(job, ids):
    raw = tuple(job.prices[i] for i in ids)
    factor = gcd(*raw)
    prices = tuple(c // factor for c in raw)
    return prices, job.budget // factor, sum(prices)


def _cost_circle(job, ids, m, circle):
    """Uniform rotation in price space. Only fully contained items are dispatched."""
    prices, width, total = _ticks(job, ids)
    t = min(m, job.limit)
    extra = min(width, sum(prices[-t:]))
    upper = F((total - width - 1) * t + extra, total)
    return Plan(job, "ticks", circle.ids, upper, circle.fee)


def _lower(job, ids, m, prefix, feedback):
    """Adversarial laws for a lower bound. The deployed policy receives none of them."""
    n = len(ids)
    start, end, hits = 0, 0, 0
    r = n - bisect_left(prefix, prefix[n] - job.budget)
    prices, width, total = _ticks(job, ids)
    collisions = sum(c * (c - 1) for c in prices)
    t = min(job.limit, r)
    if collisions:
        t = min(t, ((total - width) * (total - 1) + collisions - 1) // collisions)
    lower = F(t * (total - width), total) - F(comb(t, 2) * collisions, total * (total - 1))
    witness = Certificate("ticks", ids, t)
    if not feedback:
        # A systematic sample gives exact marginals. Its correlations would leak information.
        spaced = min(job.limit, r, total // prices[-1])
        candidate = F(spaced * (total - width), total)
        if candidate > lower:
            lower, witness = candidate, Certificate("lattice", ids, spaced)
    for j in range(1, n + 1):
        # A uniform target in the first j cheapest items or the j most expensive items.
        first = min(job.limit, j - bisect_left(prefix, prefix[j] - job.budget))
        last = min(job.limit, r, j)
        width = bisect_right(prefix, prefix[n - j] + job.budget) - 1 - (n - j)
        for x, left, t in (
            (F(first * max(0, j - m), j), 0, first),
            (F(last * (j - width), j), n - j, last),
        ):
            if x > lower:
                lower = x
                start, end, hits = left, left + j, t
    if hits:
        witness = Certificate("uniform", ids[start:end], hits)
    return lower, witness


def solve(job, *, randomize, feedback=True):
    """Minimize worst expected missed confirmations versus a feasible informed plan."""
    if type(job) is not Job or type(randomize) is not bool or type(feedback) is not bool:
        raise TypeError("supply a Job and explicit private randomization permission")
    ids = tuple(
        sorted((i for i, c in enumerate(job.prices) if c <= job.budget), key=job.prices.__getitem__)
    )
    prefix = tuple(accumulate((job.prices[i] for i in ids), initial=0))
    m = bisect_right(prefix, job.budget) - 1
    fixed = _fixed(job, ids, m, prefix)
    if not randomize or not fixed.regret:
        return Decision(fixed.regret, fixed, fixed, fixed, Certificate("deterministic", ids))
    k = job.limit
    if (
        k >= 2
        and len(ids) == k + 2
        and job.prices[ids[0]] == job.prices[ids[-2]]
        and m == k + 1
        and prefix[k - 1] + job.prices[ids[-1]] <= job.budget < prefix[k] + job.prices[ids[-1]]
    ):
        high = prefix[k - 1] + job.prices[ids[-1]]
        fee = max(high, prefix[k + 1])
        static = Plan(job, "mixed", ids, F(4, 5), fee) if k == 2 else fixed
        adaptive = Plan(job, "adaptive", ids, 1 - F(1, 1 << k), fee)
        chosen = adaptive if feedback else static
        kind = "parity" if feedback else "static"
        return Decision(chosen.regret, chosen, static, fixed, Certificate(kind, ids))
    circle = _circle(job, ids, m)
    ticks = _cost_circle(job, ids, m, circle)
    best = min((fixed, circle, ticks), key=lambda p: (p.regret, p.fee))
    lower, witness = _lower(job, ids, m, prefix, feedback)
    assert lower <= best.regret
    return Decision(lower, best, best, fixed, witness)
