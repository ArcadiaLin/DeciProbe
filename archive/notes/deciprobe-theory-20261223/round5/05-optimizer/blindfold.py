"""T104. Exact worst expected TP regret for direct batches with possible invalid reads.

The support is all fixed truth/failure layouts obeying a total failure cap.
The price menu and this support are contractual inputs, not estimated from data.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F


class Missing(Exception):
    """A required guarantee or source of randomness has not been provided."""


def _natural(x):
    return type(x) is int and x >= 0


@dataclass(frozen=True)
class Job:
    scope: str  # binds the frozen index-to-request map, protocol and tariff
    size: int
    k: int | None
    budget: int
    prices: tuple[tuple[int, int], ...]  # (width, total price), no repeated width
    failures: int | None = None  # None gives no success guarantee
    coverage: int = 0  # global number of distinct valid direct reads required
    complete: bool = False

    def __post_init__(self):
        if self.complete is not True:
            raise Missing("require T104 direct-only support and exact universal width prices")
        if type(self.scope) is not str or not self.scope:
            raise ValueError("bind one immutable scope")
        if not all(_natural(x) for x in (self.size, self.budget, self.coverage)):
            raise ValueError("expected nonnegative integer counts and budget")
        if self.k is not None and not _natural(self.k):
            raise ValueError("use None or a nonnegative LIMIT")
        if self.failures is not None and not (
            _natural(self.failures) and self.failures <= self.size
        ):
            raise ValueError("bad global failure cap")
        if type(self.prices) is not tuple or any(
            type(row) is not tuple or len(row) != 2 or not all(_natural(x) and x for x in row)
            for row in self.prices
        ):
            raise ValueError("positive integer width and whole-wave fee required")
        if len(dict(self.prices)) != len(self.prices):
            raise ValueError("a width can have only one fee")

    @property
    def f(self):
        return self.size if self.failures is None else self.failures

    @property
    def limit(self):
        return self.size if self.k is None else min(self.k, self.size)

    @property
    def required(self):
        return self.coverage + self.f if self.coverage else 0


@dataclass(frozen=True)
class Ticket:
    scope: str
    turn: int
    ids: tuple[int, ...]
    fee: int


@dataclass(frozen=True)
class Receipt:
    ticket: Ticket
    bits: tuple[int | None, ...]  # None is an invalid paid call
    fee: int


@dataclass(frozen=True)
class Record:
    ticket: Ticket
    reserve: int  # price of the entire unexecuted suffix including this wave
    receipt: object


@dataclass(frozen=True)
class Run:
    status: str
    reason: str
    start: int
    spent: int | None
    returned: tuple[int, ...] | None
    valid: int  # supported prefix only on failure
    invalid: int
    records: tuple[Record, ...] | None  # None when streaming to the caller's journal
    attempted: int
    known_spent: int


@dataclass(frozen=True)
class Plan:
    job: Job
    randomize: bool
    runs: tuple[tuple[int, int], ...]  # (width, repetitions)
    attempts: int
    fee: int  # worst spend
    regret: F  # attained against the originally budgeted comparator

    def execute(self, observe, *, randbelow=None, journal=None):
        """Dispatch only the next ordered batch. Journal must persist records if supplied."""
        j = self.job
        prices = dict(j.prices)
        if (
            any(w not in prices or not _natural(r) or not r for w, r in self.runs)
            or not j.required <= self.attempts <= j.size
            or self.attempts != sum(w * r for w, r in self.runs)
            or self.fee != sum(prices[w] * r for w, r in self.runs)
            or self.fee > j.budget
        ):
            raise ValueError("invalid reserved schedule")
        start = 0
        if self.randomize and 0 < self.attempts < j.size:
            if not callable(randbelow):
                raise Missing("need an independent uniform start")
            start = randbelow(j.size)
            if not _natural(start) or start >= j.size:
                raise ValueError("bad rotation")
        records, returned = [], []
        emit = records.append if journal is None else journal
        if not callable(emit):
            raise TypeError("need a callable journal")
        paid = valid = invalid = turn = attempted = 0

        def finish(reason, spent, success=False):
            return Run(
                "FROZEN" if success else "SUPPORT_FAILURE",
                reason,
                start,
                spent,
                tuple(returned) if success else None,
                valid,
                invalid,
                tuple(records) if journal is None else None,
                attempted,
                paid,
            )

        for width, repetitions in self.runs:
            for _ in range(repetitions):
                if len(returned) >= j.limit and valid >= j.coverage:
                    return finish("SATISFIED", paid, True)
                offset = valid + invalid
                ids = tuple((start + offset + i) % j.size for i in range(width))
                ticket = Ticket(j.scope, turn, ids, prices[width])
                reserve = self.fee - paid
                attempted += width
                try:
                    z = observe(ticket)
                except (RuntimeError, OSError, EOFError, StopIteration) as e:
                    z = ("TRANSPORT_ERROR", type(e).__name__)
                emit(Record(ticket, reserve, z))
                if type(z) is not Receipt or z.ticket is not ticket:
                    return finish("UNBOUND_RECEIPT", None)
                if not _natural(z.fee):
                    return finish("UNKNOWN_PRICE", None)
                paid += z.fee
                if z.fee != ticket.fee:
                    return finish("PRICE_CHANGED", paid)
                if (
                    type(z.bits) is not tuple
                    or len(z.bits) != width
                    or any(
                        b is not None and (type(b) is not int or b not in (0, 1)) for b in z.bits
                    )
                ):
                    return finish("INVALID_READOUT", paid)
                missing = z.bits.count(None)
                if invalid + missing > j.f:
                    return finish("FAILURE_CAP", paid)
                invalid += missing
                valid += width - missing
                turn += 1
                for i, bit in zip(ids, z.bits, strict=True):
                    if bit == 1 and len(returned) < j.limit:
                        returned.append(i)
        assert valid >= j.coverage
        return finish("END", paid, True)


@dataclass(frozen=True)
class Decision:
    status: str
    comparator: str
    capacity: int  # original budget, same even when solve chooses to spend less
    minimum: F | None
    plan: Plan | None


class CapacityLimit(Exception):
    """A finite search limit interrupts the capacity calculation."""


def _pack(job, work=None):
    """Prefix costs and predecessors. Above the bounded prefix, repeat one pivot."""
    offers = [(w, c) for w, c in job.prices if w <= job.size and c <= job.budget]
    if not offers:
        return 1, job.budget + 1, [(0, 0)]
    p, price = min(offers, key=lambda pair: (F(pair[1], pair[0]), pair[0]))
    others = [(w, c) for w, c in offers if w != p]
    width = max((w for w, _ in others), default=0)
    limit = min(job.size, job.budget * p // price, (p - 1) * width)
    if work is not None and limit > work:
        raise CapacityLimit(f"need {limit} rows of capacity DP")
    dp = [(0, 0)]
    for i in range(1, limit + 1):
        dp.append(
            min(
                ((dp[i - w][0] + c, w) for w, c in others if w <= i),
                default=(job.budget + 1, 0),
            )
        )
    return p, price, dp


def solve(job, *, comparator, randomize, tolerance=None, limit=None):
    """Minimize worst TP regret then worst charge, or minimize charge under a TP tolerance.

    comparator='feasible' uses a knowing policy under the original cap.
    comparator='ideal' uses the capped true positives in the entire latent domain.
    """
    if type(job) is not Job or type(randomize) is not bool:
        raise TypeError("supply a Job and an explicit randomization permission")
    if type(comparator) is not str or comparator not in ("feasible", "ideal"):
        raise ValueError("specify feasible or ideal")
    if tolerance is not None and (type(tolerance) not in (int, F) or tolerance < 0):
        raise ValueError("use a nonnegative exact TP tolerance")
    if limit is not None and not _natural(limit):
        raise ValueError("invalid capacity limit")
    p, price, dp = _pack(job, limit)
    n = max(
        i + p * min((job.size - i) // p, (job.budget - c) // price)
        for i, (c, _) in enumerate(dp)
        if c <= job.budget
    )
    if n < job.required:
        return Decision("HARD_INFEASIBLE", comparator, n, None, None)
    cap, f = (job.limit, job.f) if comparator == "ideal" else (min(job.limit, n), 0)

    def regret(m):
        if randomize:
            return cap - F(m * max(0, cap - f), job.size or 1)
        return F(min(cap, job.size - m + f))

    best = regret(n)
    target = best if tolerance is None else tolerance
    if best > target:
        return Decision("PROMISE_CONFLICT", comparator, n, best, None)
    lo, hi = job.required, n
    while lo < hi:
        mid = (lo + hi) // 2
        if regret(mid) > target:
            lo = mid + 1
        else:
            hi = mid

    def schedules():
        for i, (c, _) in enumerate(dp):
            copies = max(0, (lo - i + p - 1) // p)
            m, fee = i + p * copies, c + copies * price
            if m <= job.size and fee <= job.budget:
                yield fee, -m, i, copies

    fee, negative, i, copies = min(schedules())
    counts = Counter({p: copies}) if copies else Counter()
    while i:
        w = dp[i][1]
        counts[w] += 1
        i -= w
    runs = tuple(sorted(counts.items(), reverse=True))
    plan = Plan(job, randomize, runs, -negative, fee, regret(-negative))
    return Decision("OPTIMAL", comparator, n, best, plan)
