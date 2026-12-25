"""T98. Adaptive batches and one optional paid signal panel under a shared beta law.

A hard cap and a single LIMIT K. Pure policy extraction from ordered paid receipts.
Only synthetic or independently warranted input tables belong here.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction as F
from functools import cache
from math import comb, prod
from types import MappingProxyType
from typing import NamedTuple


class Missing(Exception):
    """The declared hard support or price guarantee is absent or was contradicted."""


def _ordered(xs):
    if isinstance(xs, (str, bytes, set, frozenset, Mapping)):
        raise TypeError("ordered collection required")
    return tuple(xs)


def _check_int(x, least=0):
    if type(x) is not int or x < least:
        raise ValueError("wrong exact integral count or charge")


@dataclass(frozen=True)
class Batch:
    counts: tuple[int, ...]
    fee: int

    def __post_init__(self):
        object.__setattr__(self, "counts", _ordered(self.counts))
        for x in self.counts:
            _check_int(x)
        if not sum(self.counts):
            raise ValueError("empty direct wave")
        _check_int(self.fee, 1)


@dataclass(frozen=True)
class Probe:
    width: int
    fee: int

    def __post_init__(self):
        _check_int(self.width, 1)
        _check_int(self.fee, 1)


@dataclass(frozen=True)
class Job:
    sizes: tuple[int, ...]
    signs: tuple[int, ...]  # +1: success theta, -1: success 1-theta
    batches: tuple[Batch, ...]
    probes: tuple[Probe, ...]  # distinct options on ONE shared source, choose at most one
    budget: int
    k: int
    alpha: int
    beta: int
    complete: bool = False

    def __post_init__(self):
        if self.complete is not True:
            raise Missing("need complete binary support, certified waves and fixed charges")
        for k in ("sizes", "signs", "batches", "probes"):
            object.__setattr__(self, k, _ordered(getattr(self, k)))
        if not self.sizes or len(self.signs) != len(self.sizes):
            raise ValueError("one orientation per partition")
        for n in self.sizes:
            _check_int(n)
        for s in self.signs:
            if type(s) is not int or s not in (-1, 1):
                raise ValueError("orientation must be 1 or -1")
        seen = set()
        for a in self.batches:
            if type(a) is not Batch or len(a.counts) != len(self.sizes) or a.counts in seen:
                raise ValueError("need unique complete batch shapes")
            seen.add(a.counts)
        if any(type(a) is not Probe for a in self.probes):
            raise TypeError("expected signal panel options")
        if len({a.width for a in self.probes}) != len(self.probes):
            raise ValueError("each signal panel width has one price")
        _check_int(self.budget)
        _check_int(self.k)
        _check_int(self.alpha, 1)
        _check_int(self.beta, 1)


@dataclass(frozen=True)
class Order:
    kind: str
    keys: tuple[tuple[int, int], ...]  # (partition, local index), -1 is the signal panel
    fee: int


@dataclass(frozen=True)
class Receipt:
    bits: tuple[int, ...]
    fee: int


@dataclass(frozen=True)
class Run:
    status: str
    records: tuple
    spent: int | None
    returned: tuple | None


class _State(NamedTuple):
    budget: int
    k: int
    a: int
    b: int
    unused: bool
    left: tuple


class _Move(NamedTuple):
    action: Batch | Probe
    plus: int
    minus: int
    used: tuple  # scarce coordinates only


class _Entry(NamedTuple):
    lower: F
    upper: F
    move: _Move | None
    repeat: int  # number of direct waves in a certified fixed suffix


# Work cutoffs only. They never change eligibility, billing or the exact optimum.
_MAX_BALANCES = 4096
_MAX_TAIL_BITS = 4096
_BASELINE_TARGET = 128


def _balances(budget, actions, panels):
    """Sparse reachable costs. One optional paid panel can be commuted for this bound."""
    known = {budget, *(budget - a.fee for a in panels)}
    stack = list(known)
    prices = {a.fee for a in actions}
    if len(known) > _MAX_BALANCES:
        return None
    while stack:
        c = stack.pop()
        for fee in prices:
            if c >= fee and c - fee not in known:
                known.add(c - fee)
                if len(known) > _MAX_BALANCES:
                    return None
                stack.append(c - fee)
    return sorted(known)


@dataclass(frozen=True)
class _Rate:
    rate: F

    def __getitem__(self, c):
        return c * self.rate.numerator // self.rate.denominator


def _capacity(balances, actions, width):
    offered = [(x.fee, width(x)) for x in actions]
    if balances is None:
        return _Rate(max((F(n, fee) for fee, n in offered), default=F(0)))
    values = {}
    for b in balances:
        values[b] = max((n + values[b - fee] for fee, n in offered if fee <= b), default=0)
    return MappingProxyType(values)


@dataclass(frozen=True)
class _Model:
    job: Job
    root: _State
    moves: tuple
    caps: tuple
    total: Mapping | _Rate

    def can(self, s, m):
        if not s.k or m.action.fee > s.budget:
            return False
        if type(m.action) is Probe:
            return s.unused
        return all(t <= x for x, t in zip(s.left, m.used, strict=True))

    def child(self, s, m, coins, hits):
        fee = m.action.fee
        left = tuple(
            min(x - t, cap[s.budget - fee])
            for x, t, cap in zip(s.left, m.used, self.caps, strict=True)
        )
        return _State(
            s.budget - fee,
            max(s.k - hits, 0),
            s.a + coins,
            s.b + m.plus + m.minus - coins,
            s.unused and type(m.action) is Batch,
            left,
        )


def _compile(job, probe):
    actions = tuple(
        x
        for x in job.batches
        if x.fee <= job.budget and all(q <= n for q, n in zip(x.counts, job.sizes, strict=True))
    )
    panels = [x for x in job.probes if probe and x.fee <= job.budget]
    balances = _balances(job.budget, actions, panels)
    total = _capacity(balances, actions, lambda x: sum(x.counts))
    sparse = {}
    for i, n in enumerate(job.sizes):
        cap = _capacity(balances, actions, lambda x, i=i: x.counts[i])
        if n < cap[job.budget]:
            sparse[i] = cap
    stock = tuple(job.sizes[i] for i in sparse)
    k = min(job.k, sum(job.sizes), total[job.budget])
    root = _State(job.budget, k, job.alpha, job.beta, bool(panels), stock)
    unique = {}
    for x in actions:
        plus = sum(t for t, s in zip(x.counts, job.signs, strict=True) if s == 1)
        used = tuple(x.counts[i] for i in sparse)
        move = _Move(x, plus, sum(x.counts) - plus, used)
        unique.setdefault((move.plus, move.minus, used, x.fee), move)
    signals = tuple(_Move(x, x.width, 0, (0,) * len(stock)) for x in panels)
    return _Model(job, root, (*signals, *unique.values()), tuple(sparse.values()), total)


def _rising(a, n):
    return prod(range(a, a + n))


def _law(a, b, plus, minus):
    """Probability of a beta-trial count and a direct hit count, by multiplicity."""
    w = plus + minus
    scale = _rising(a + b, w)
    z = _rising(b, w)
    for j in range(w + 1):
        for i in range(max(0, j - minus), min(j, plus) + 1):
            mass = comb(plus, i) * comb(minus, j - i) * z
            yield j, i + minus - (j - i), F(mass, scale)
        if j < w:
            z = z * (a + j) // (b + w - j - 1)


def _repeats(s, move):
    n = min(s.budget // move.action.fee, max(1, _BASELINE_TARGET // (move.plus + move.minus)))
    for left, cost in zip(s.left, move.used, strict=True):
        if cost:
            n = min(n, left // cost)
    return n


@dataclass(frozen=True)
class Replacement:
    action: Batch | Probe
    waves: int


def _substitute(model, s, panel):
    """A sufficient test. Preserve all scarce stocks the old suffix could use."""
    for m in model.moves:
        x = m.action
        if type(x) is Probe:
            if x.fee <= panel.fee and x.width > panel.width:
                return Replacement(x, 1)
            continue
        r = (panel.width + m.plus + m.minus - 1) // (m.plus + m.minus)
        if r * x.fee > panel.fee:
            continue
        if all(
            not d or have >= r * d + cap[s.budget - panel.fee]
            for have, d, cap in zip(s.left, m.used, model.caps, strict=True)
        ):
            return Replacement(x, r)
    return None


def _cheap(a, b, draws, k):
    # max(t,1-t) <= 1 - t(1-t). This bound is affine in posterior expectations.
    return min(F(k), draws * (1 - F(a * b, (a + b) * (a + b + 1))))


def _oracle(a, b, draws, k):
    """E[min(k, Bin(draws, max(theta,1-theta)))], integer beta parameters."""
    size = a + b + draws - 1
    if size > _MAX_TAIL_BITS:
        return _cheap(a, b, draws, k)
    denominator = (1 << size) * _rising(a + b, draws)
    total = 0
    for x, y in ((a, b), (b, a)):
        tail = sum(comb(size, t) for t in range(x))
        z = _rising(y, draws)
        for hits in range(1, draws + 1):
            tail += comb(size, x + hits - 1)
            z = z * (x + hits - 1) // (y + draws - hits)
            total += min(k, hits) * comb(draws, hits) * z * tail
    return F(total, denominator)


def _order(move, offsets):
    x = move.action
    if type(x) is Probe:
        return Order("S4", tuple((-1, i) for i in range(x.width)), x.fee)
    keys = tuple(
        (i, t) for i, count in enumerate(x.counts) for t in range(offsets[i], offsets[i] + count)
    )
    return Order("S0", keys, x.fee)


def _receipt(order, z):
    return (
        type(z) is Receipt
        and type(z.fee) is int
        and z.fee == order.fee
        and type(z.bits) is tuple
        and len(z.bits) == len(order.keys)
        and all(type(t) is int and t in (0, 1) for t in z.bits)
    )


@dataclass(frozen=True)
class Plan:
    _model: _Model = field(repr=False)
    _table: Mapping = field(repr=False)

    def _walk(self, trace=None):
        model = self._model
        s = model.root
        pos = [0] * len(model.job.sizes)
        returned = []
        lock, remaining = None, 0
        while True:
            if lock is not None:
                m = lock if remaining and model.can(s, lock) else None
                remaining -= 1
            else:
                line = self._table[s]
                m = line.move
                if line.repeat:
                    lock, remaining = m, line.repeat - 1
            if trace is not None:
                trace(s, m, remaining + 1 if m and lock else 0, lock is not None)
            if m is None:
                return tuple(returned)
            assert model.can(s, m)
            order = _order(m, pos)
            z = yield order
            if not _receipt(order, z):
                raise Missing("unsupported receipt")
            direct = order.kind == "S0"
            coins = hits = 0
            for key, bit in zip(order.keys, z.bits, strict=True):
                i, j = key
                if direct:
                    assert j == pos[i] < model.job.sizes[i]
                    pos[i] += 1
                    if bit:
                        hits += 1
                        if len(returned) < model.job.k:
                            returned.append(key)
                coins += bit if not direct or model.job.signs[i] > 0 else 1 - bit
            s = model.child(s, m, coins, hits)

    def _replay(self, history, trace=None):
        driver = self._walk(trace)
        try:
            order = next(driver)
        except StopIteration as end:
            order, returned = None, end.value
        for issued, z in _ordered(history):
            if (
                order is None
                or type(issued) is not Order
                or type(issued.fee) is not int
                or type(issued.kind) is not str
                or type(issued.keys) is not tuple
                or any(
                    type(k) is not tuple or any(type(i) is not int for i in k) for k in issued.keys
                )
                or issued != order
            ):
                raise ValueError("history must match this policy")
            try:
                order = driver.send(z)
            except StopIteration as end:
                order, returned = None, end.value
        return order, None if order is not None else returned

    def next(self, history=()):
        """Pure interface. None means the verified plan can freeze."""
        return self._replay(history)[0]

    def freeze(self, history=()):
        order, result = self._replay(history)
        if order is not None:
            raise ValueError("unexecuted suffix")
        return result

    def execute(self, observe):
        return _stream(self._walk(), observe, self._model.job.budget)


def _stream(driver, observe, cap):
    """Single-account binary fast path. A valid response settles its reserved price."""
    records = []
    spent = 0
    z = None
    while True:
        try:
            wave = driver.send(z)
        except StopIteration as end:
            return Run("FROZEN", tuple(records), spent, end.value)
        if spent + wave.fee > cap:
            return Run("REFUSED", tuple(records), spent, None)
        try:
            z = observe(wave)
        except (OSError, RuntimeError, EOFError, StopIteration) as error:
            z = ("TRANSPORT_ERROR", type(error).__name__)
        records.append((wave, z))
        if not _receipt(wave, z):
            paid = (
                spent + z.fee if type(z) is Receipt and type(z.fee) is int and z.fee >= 0 else None
            )
            return Run("SUPPORT_FAILURE", tuple(records), paid, None)
        spent += z.fee


@dataclass(frozen=True)
class Result(Plan):
    lower: F
    upper: F
    baseline: F
    baseline_plan: Plan
    expanded: int
    states: int
    cut: int
    capacity_mode: str
    bound_mode: str
    screen: bool
    pruned: int

    @property
    def complete(self):
        return self.lower == self.upper


def solve(job, *, probe=True, limit=None, screen=True):
    """Optimize expected confirmed hits. limit counts expanded decision states."""
    if type(job) is not Job or type(probe) is not bool or type(screen) is not bool:
        raise TypeError("supply a Job and the signal permission")
    if limit is not None:
        _check_int(limit)
    model = _compile(job, probe)
    table = {}
    expanded = cut = pruned = 0
    panel = max((m.plus for m in model.moves if type(m.action) is Probe), default=0)
    # Choose once per solve, not adaptively at deeper cut nodes.
    exact_tail = job.alpha + job.beta + model.total[job.budget] + panel - 1 <= _MAX_TAIL_BITS
    bound = cache(_oracle if exact_tail else _cheap)
    direct = tuple(m for m in model.moves if type(m.action) is Batch)

    @cache
    def fixed(a, b, plus, minus, k):
        return sum(min(h, k) * w for _, h, w in _law(a, b, plus, minus))

    def fallback(s):
        value, move, count = F(0), None, 0
        for m in direct:
            if model.can(s, m):
                t = _repeats(s, m)
                score = fixed(s.a, s.b, t * m.plus, t * m.minus, s.k)
                if score > value:
                    value, move, count = score, m, t
        return _Entry(value, value, move, count)

    safe = fallback(model.root)
    baseline = Plan(model, MappingProxyType({model.root: safe}))

    @cache
    def feedback(a, b, r, l):
        return tuple(_law(a, b, r, l))

    def visit(s):
        nonlocal expanded, cut, pruned
        if not s.k or not any(model.can(s, m) for m in direct):
            return _Entry(F(0), F(0), None, 0)
        if limit is not None and expanded >= limit:
            cut += 1
            base = fallback(s)
            return _Entry(
                base.lower, bound(s.a, s.b, model.total[s.budget], s.k), base.move, base.repeat
            )
        expanded += 1
        lower = upper = F(0)
        pick = None
        for m in model.moves:
            if not model.can(s, m):
                continue
            if screen and type(m.action) is Probe and _substitute(model, s, m.action):
                pruned += 1
                continue
            lo = hi = F(0)
            for coins, raw, w in feedback(s.a, s.b, m.plus, m.minus):
                hits = raw if type(m.action) is Batch else 0
                gain = min(s.k, hits)
                child = model.child(s, m, coins, hits)
                if child not in table:
                    yield child
                line = table[child]
                lo += w * (gain + line.lower)
                hi += w * (gain + line.upper)
            if lo > lower:
                lower, pick = lo, m
            upper = max(upper, hi)
        return _Entry(lower, upper, pick, 0)

    # A child's budget is strictly smaller. Only unvisited states need a stack frame.
    stack = [(model.root, visit(model.root))]
    while stack:
        state, frame = stack[-1]
        try:
            child = next(frame)
        except StopIteration as finished:
            table[state] = finished.value
            stack.pop()
        else:
            stack.append((child, visit(child)))
    entry = table[model.root]
    assert safe.lower <= entry.lower <= entry.upper <= model.root.k
    return Result(
        model,
        MappingProxyType(table),
        entry.lower,
        entry.upper,
        safe.lower,
        baseline,
        expanded,
        len(table),
        cut,
        "RATE" if type(model.total) is _Rate else "SPARSE",
        "TAIL" if exact_tail else "MOMENT",
        screen,
        pruned,
    )


def witness():
    """The signal uses the price difference between a width-eight and width-seven wave."""
    prices = (
        ((1, 0), 2),
        ((0, 1), 2),
        ((7, 0), 3),
        ((0, 7), 3),
        ((4, 4), 4),
        ((8, 0), 4),
        ((0, 8), 4),
    )
    return Job(
        (50000, 50000),
        (1, -1),
        tuple(Batch(x, c) for x, c in prices),
        (Probe(9, 1),),
        4,
        5,
        1,
        1,
        True,
    )


@dataclass(frozen=True)
class Contrast:
    disabled: Result
    enabled: Result

    @property
    def plan(self):
        return self.enabled if self.enabled.lower > self.disabled.lower else self.disabled

    @property
    def gain(self):
        return max(
            F(0), self.enabled.lower - self.disabled.upper
        ), self.enabled.upper - self.disabled.lower


def contrast(job, *, limit=None, screen=True):
    """Separate search limits per side. Retain the better executable plan."""
    return Contrast(
        solve(job, probe=False, limit=limit, screen=screen),
        solve(job, probe=True, limit=limit, screen=screen),
    )


@dataclass(frozen=True)
class Alternative:
    action: Batch | Probe
    lower: F | None
    upper: F | None
    replaced_by: Replacement | None = None


@dataclass(frozen=True)
class Review:
    state: _State
    order: Order | None
    locked: bool
    remaining: int
    lower: F
    upper: F
    options: tuple[Alternative, ...]


def review(result, history=()):
    """Reconstruct local intervals only from the accepted prefix and the planning table.

    The credited reward is future confirmed hits. A locked fallback is reported
    as such even when the same state occurs in a separately expanded subtree.
    """
    if type(result) is not Result:
        raise TypeError("review requires the optimizer result and its bounds")
    model = result._model
    last = None

    def record(*args):
        nonlocal last
        last = args

    order, _ = result._replay(history, trace=record)
    s, chosen, remaining, locked = last
    if locked:
        value = F(0)
        if chosen:
            values = _law(s.a, s.b, chosen.plus * remaining, chosen.minus * remaining)
            value = sum(min(h, s.k) * mass for _, h, mass in values)
        oracle = _oracle if result.bound_mode == "TAIL" else _cheap
        upper = oracle(s.a, s.b, model.total[s.budget], s.k)
        return Review(s, order, True, remaining, value, upper, ())
    line = result._table[s]
    options = []
    for m in model.moves if chosen else ():
        if not model.can(s, m):
            continue
        x = m.action
        if result.screen and type(x) is Probe and (swap := _substitute(model, s, x)):
            options.append(Alternative(x, None, None, swap))
            continue
        lo = hi = F(0)
        for n, raw, w in _law(s.a, s.b, m.plus, m.minus):
            hits = raw if type(x) is Batch else 0
            child = result._table[model.child(s, m, n, hits)]
            lo += w * (min(hits, s.k) + child.lower)
            hi += w * (min(hits, s.k) + child.upper)
        options.append(Alternative(x, lo, hi))
    return Review(s, order, False, 0, line.lower, line.upper, tuple(options))
