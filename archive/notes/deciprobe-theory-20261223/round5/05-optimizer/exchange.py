"""T98.5. A prior-free exact menu under conditional exchangeability of all unread bits.

No probabilities are supplied or synthesized. The search is an integer packing
problem. Its lower and upper values count possible direct judgments, not hits.
"""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from heapq import heappop, heappush
from math import comb
from types import MappingProxyType

if __package__:
    from .scaling import Batch, Missing, Order, Probe, Receipt, _receipt, _stream
    from .scaling_bridge import Bridge, _Codec
else:
    from scaling import Batch, Missing, Order, Probe, Receipt, _receipt, _stream
    from scaling_bridge import Bridge, _Codec

from engine.contract import Contract, Denied
from engine.guards import Board, Stock
from engine.plans import Program
from engine.running import Send, Stop
from generate import Domain, Registry
from physical import Bill, Budget, Query, Request, Wave, count, ordered


@dataclass(frozen=True)
class Job:
    sizes: tuple[int, ...]
    batches: tuple[Batch, ...]
    budget: int
    k: int
    probes: tuple[Probe, ...] = ()
    complete: bool = False
    exchangeable: bool = False

    def __post_init__(self):
        if self.complete is not True:
            raise Missing("need fixed admissible batches, exact fees, and reliable binary S0")
        if self.exchangeable is not True:
            raise Missing(
                "need exchangeability of all remaining labels after every allowed history"
            )
        for field in ("sizes", "batches", "probes"):
            object.__setattr__(self, field, ordered(getattr(self, field)))
        if not self.sizes:
            raise ValueError("need partition sizes")
        for n in (*self.sizes, self.budget, self.k):
            count(n)
        if any(type(x) is not Batch or len(x.counts) != len(self.sizes) for x in self.batches):
            raise ValueError("one nonnegative width per partition")
        if len({x.counts for x in self.batches}) != len(self.batches):
            raise ValueError("a shape needs a unique price")
        if any(type(x) is not Probe for x in self.probes) or len(
            {x.width for x in self.probes}
        ) != len(self.probes):
            raise ValueError("one price per offered signal panel")


def _at(n, t, m, k, *, tail=False):
    """Capped expectation, or P[X < k] for the discrete derivative."""
    if tail and k > m:
        return F(1)
    if not tail and k >= m:
        return F(m * t, n) if n else F(0)
    low = max(0, m + t - n)
    high = min(k - 1, t, m)
    short = sum(
        (1 if tail else k - j) * comb(t, j) * comb(n - t, m - j) for j in range(low, high + 1)
    )
    q = F(short, comb(n, m))
    return q if tail else k - q


def sharp_gap(n, k, lower, upper):
    """Return (t, gap) maximizing the advantage of upper draws over lower draws.

    This optional exact calculation uses integers up to the size of binomial coefficients.
    """
    for x in (n, k, lower, upper):
        count(x)
    if not lower <= upper <= n:
        raise ValueError("invalid cardinality bounds")
    if lower == upper or not k:
        return 0, F(0)
    if k >= upper or not lower:
        return n, F(min(k, upper) - min(k, lower))
    lo, hi = 0, n
    while lo < hi:
        t = (lo + hi) // 2
        more = upper * _at(n - 1, t, upper - 1, k, tail=True)
        less = lower * _at(n - 1, t, lower - 1, k, tail=True)
        if more > less:
            lo = t + 1
        else:
            hi = t
    return lo, _at(n, lo, upper, k) - _at(n, lo, lower, k)


@dataclass(frozen=True)
class Result:
    job: Job
    runs: tuple[tuple[Batch, int], ...]  # shape, maximum repetitions
    lower: int
    upper: int
    expanded: int
    pending: int
    baseline: int

    @property
    def complete(self):
        return self.lower == self.upper

    @property
    def status(self):
        return "COMMON_OPTIMUM" if self.complete or not self.job.k else "FEASIBLE"

    @property
    def max_fee(self):
        return sum(x.fee * r for x, r in self.runs) if self.job.k else 0

    @property
    def gap(self):
        if not self.upper:
            return F(0)
        return F((self.upper - self.lower) * min(self.job.k, self.upper), self.upper)

    def sharp(self):
        return sharp_gap(sum(self.job.sizes), self.job.k, self.lower, self.upper)

    def fixed(self):
        """Best legal single repeated shape under the same bill. Keep global upper bound."""
        for x in self.job.batches:
            r = _fits(self.job.sizes, self.job.budget, x)
            if r and sum(x.counts) * r == self.baseline:
                return replace(self, runs=((x, r),), lower=self.baseline)
        return replace(self, runs=(), lower=0)

    def prefix(self, max_items):
        """Explicitly reduce the executable prefix; preserve the original upper certificate."""
        left = count(max_items)
        runs = []
        for x, r in self.runs:
            take = min(left // sum(x.counts), r)
            if take:
                runs.append((x, take))
                left -= take * sum(x.counts)
            if take < r:
                break
        return replace(self, runs=tuple(runs), lower=max_items - left)

    def orders(self):
        """Lazy all-negative path. Actual execution stops as soon as K hits are paid."""
        if not self.job.k:
            return
        used = [0] * len(self.job.sizes)
        for x, r in self.runs:
            for _ in range(r):
                keys = []
                for i, width in enumerate(x.counts):
                    end = used[i] + width
                    keys.extend((i, t) for t in range(used[i], end))
                    used[i] = end
                yield Order("S0", tuple(keys), x.fee)

    def _step(self, history):
        stream = self.orders()
        good = []
        for ticket, z in ordered(history):
            if (
                len(good) >= self.job.k
                or type(ticket) is not Order
                or type(ticket.kind) is not str
                or type(ticket.fee) is not int
                or type(ticket.keys) is not tuple
                or any(
                    type(k) is not tuple or any(type(i) is not int for i in k) for k in ticket.keys
                )
                or ticket != next(stream, None)
            ):
                raise ValueError("history does not belong to this plan")
            if not _receipt(ticket, z):
                raise Missing("unsupported paid response")
            good.extend(k for k, y in zip(ticket.keys, z.bits, strict=True) if y)
        if len(good) < self.job.k and (order := next(stream, None)) is not None:
            return order, None
        return None, tuple(good[: self.job.k])

    def next(self, history: tuple[tuple[Order, Receipt], ...] = ()):
        return self._step(history)[0]

    def freeze(self, history: tuple[tuple[Order, Receipt], ...] = ()):
        order, answer = self._step(history)
        if order is not None:
            raise ValueError("pending direct wave")
        return answer

    def execute(self, observe):
        """Execute without projecting all reachable identities or replaying the past."""
        _validate(self)

        def driver():
            good = []
            for order in self.orders():
                receipt = yield order
                for key, bit in zip(order.keys, receipt.bits, strict=True):
                    if bit and len(good) < self.job.k:
                        good.append(key)
                if len(good) >= self.job.k:
                    break
            return tuple(good)

        return _stream(driver(), observe, self.job.budget)

    def bridge(self, *, scope, protocol="T98.5-binary-v1", version="packing-v1", max_items=None):
        return bridge(self, scope=scope, protocol=protocol, version=version, max_items=max_items)


def _fits(stock, cash, shape):
    return min(cash // shape.fee, *(n // d for n, d in zip(stock, shape.counts, strict=True) if d))


def _consume(stock, shape, r):
    return tuple(n - r * d for n, d in zip(stock, shape.counts, strict=True))


def solve(job, *, limit=None):
    """Best-bound integer search. The limit counts binary splits, not elapsed CPU."""
    if type(job) is not Job:
        raise TypeError("use an attested exchange.Job")
    if limit is not None:
        count(limit)
    shapes = tuple(sorted(job.batches, key=lambda x: -F(sum(x.counts), x.fee)))
    start = tuple(_fits(job.sizes, job.budget, x) for x in shapes)
    width = tuple(sum(x.counts) for x in shapes)
    baseline = max((w * t for w, t in zip(width, start, strict=True)), default=0)
    # For each bound remove a partition's contribution and upper-bound it by stock.
    directions = []
    for i in (None, *range(len(job.sizes))):
        values = tuple(
            w - (0 if i is None else x.counts[i]) for x, w in zip(shapes, width, strict=True)
        )
        order = tuple(sorted(range(len(shapes)), key=lambda t: -F(values[t], shapes[t].fee)))
        directions.append((i, values, order))
    queue = []
    best = -1
    choice = ()
    serial = 0

    def offer(base, cap, inherited):
        nonlocal best, choice, serial
        stock = job.sizes
        cash = job.budget
        for shape, n in zip(shapes, base, strict=True):
            if n:
                cash -= shape.fee * n
                stock = _consume(stock, shape, n)
        if cash < 0 or min(stock) < 0:
            return
        used = sum(job.sizes) - sum(stock)
        room = tuple(
            min(v - u, _fits(stock, cash, x)) for u, v, x in zip(base, cap, shapes, strict=True)
        )
        # A fixed repeated shape is also tried in every residual problem.
        for j, r in enumerate(room):
            score = used + width[j] * r
            if score > best:
                best = score
                choice = base[:j] + (base[j] + r,) + base[j + 1 :]
        bought = list(base)
        residual = stock
        budget = cash
        for j, x in enumerate(shapes):
            n = min(room[j], _fits(residual, budget, x))
            if n:
                bought[j] += n
                residual = _consume(residual, x, n)
                budget -= n * x.fee
        score = sum(job.sizes) - sum(residual)
        if score > best:
            best = score
            choice = tuple(bought)
        upper = min(sum(stock), inherited - used)
        for i, values, order in directions:
            amount = 0 if i is None else stock[i]
            money = cash
            for j in order:
                cost = shapes[j].fee
                if room[j] * cost > money:
                    amount += values[j] * money // cost
                    break
                amount += values[j] * room[j]
                money -= room[j] * cost
            upper = min(upper, amount)
        if used + upper <= best:
            return
        serial += 1
        end = tuple(a + b for a, b in zip(base, room, strict=True))
        heappush(queue, (-used - upper, serial, base, end))

    offer((0,) * len(shapes), start, sum(job.sizes))
    expanded = 0
    while queue and -queue[0][0] > best and (limit is None or expanded < limit):
        neg_bound, _, left, right = heappop(queue)
        j = max(range(len(left)), key=lambda j: width[j] * (right[j] - left[j]))
        mid = (left[j] + right[j]) // 2
        assert mid < right[j]
        offer(left, right[:j] + (mid,) + right[j + 1 :], -neg_bound)
        offer(left[:j] + (mid + 1,) + left[j + 1 :], right, -neg_bound)
        expanded += 1
    upper = max(best, -queue[0][0]) if queue else best
    runs = tuple((x, n) for x, n in zip(shapes, choice, strict=True) if n)
    assert baseline <= best <= upper and sum(x.fee * r for x, r in runs) <= job.budget
    pending = sum(-item[0] > best for item in queue)
    return Result(job, runs, best, upper, expanded, pending, baseline)


def _validate(result):
    if type(result) is not Result or type(result.job) is not Job:
        raise TypeError("expected an exchange.Result")
    job = result.job
    stock = job.sizes
    registered = set(job.batches)
    for shape, repeats in result.runs:
        if type(shape) is not Batch or shape not in registered or not count(repeats):
            raise ValueError("unknown or empty batch run")
        stock = _consume(stock, shape, repeats)
    if (
        min(stock) < 0
        or sum(job.sizes) - sum(stock) != count(result.lower)
        or result.max_fee > job.budget
    ):
        raise ValueError("inconsistent or infeasible plan")
    return tuple(n - b if job.k else 0 for n, b in zip(job.sizes, stock, strict=True))


def bridge(result, *, scope, protocol="T98.5-binary-v1", version="packing-v1", max_items=None):
    """Materialize only the chosen plan's reachable S0 prefix for execution by T95."""
    if type(version) is not str or not version:
        raise ValueError("supply a frozen serving version")
    prefixes = _validate(result)
    job = result.job
    if max_items is not None and sum(prefixes) > count(max_items):
        raise ValueError("projection too large; call prefix(max_items) explicitly to revalue it")
    items = tuple((i, j) for i, n in enumerate(prefixes) for j in range(n))
    index = MappingProxyType({item: i for i, item in enumerate(items)})
    domain = Domain(scope, "filter", tuple((f"{i}/{j}",) for i, j in items))
    budget = Budget(Bill(exec=job.budget), units=("tick",) * 4)
    contract = Contract(domain, Query(budget, k=job.k, min_score=1, fn=0), 0, protocol)
    names = {k: f"T98.5.S0.{k[0]}.{k[1]}" for k in items}
    req = tuple(Request(names[k], "S0", (i,)) for i, k in enumerate(items))
    direct = {x.counts: x.fee for x, r in result.runs} if job.k else {}
    codec = _Codec(
        len(prefixes),
        MappingProxyType(names),
        MappingProxyType({k: i for i, k in names.items()}),
        MappingProxyType(direct),
        MappingProxyType({}),
        MappingProxyType({r.key: r for r in req}),
    )
    available = Stock(Registry(domain, req, ()), frozenset(names.values()))

    def offers(state):
        if state.history:
            codec.pair(*state.history[-1])
        return available

    def shape(batch):
        try:
            codec.read(Wave(tuple(x.key for x in batch)))
        except Denied:
            return False
        return True

    def prices(state, batch):
        fee = codec.read(Wave(tuple(x.key for x in batch))).fee
        base, rest = divmod(fee, len(batch))
        return tuple(base + int(i < rest) for i in range(len(batch)))

    width = max((1, *map(sum, direct)))
    board = Board(contract, version, width, offers, prices, hard=True, shape=shape)

    def step(frame):
        if frame.contract != contract:
            raise Denied("T98.5_SCOPE")
        history = tuple(codec.pair(w, z) for w, z in frame.state.history)
        try:
            order, answer = result._step(history)
        except (Missing, ValueError) as e:
            raise Denied("T98.5_PREFIX") from e
        if order is None:
            return Stop(tuple(index[k] for k in answer), "T98.5_FROZEN")
        return Send(codec.wave(order), "T98.5_S0")

    return Bridge(board, Program("T98.5", step), items, prefixes, codec)
