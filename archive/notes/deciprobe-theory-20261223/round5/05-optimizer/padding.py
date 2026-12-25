"""T122. Universal reference slots with explicitly priced, single-use auxiliaries."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import accumulate

from physical import Bill, Wave, count

from .contract import Denied
from .direct_risk import _draw
from .plans import WindowProgram
from .running import Send, Stop


@dataclass(frozen=True)
class Batch:
    slots: int
    extra: tuple[str, ...]
    ceiling: int


@dataclass(frozen=True)
class Schedule:
    batches: tuple[Batch, ...]
    maximum: int

    @property
    def size(self):
        return sum(b.slots for b in self.batches)

    @property
    def fee(self):
        return sum(b.ceiling for b in self.batches)


def neutral(r):
    return (
        r.kind in ("S0", "S4")
        and r.account == "exec"
        and not (r.exclude or r.needs or r.when or r.anchor_for)
    )


def capacity(price, singles, extra, width, cash):
    """The caller screens off auxiliaries unable to affect the reference width."""
    n = len(singles)
    hard = min(width, n)
    infinity = cash + 1
    lo = [infinity] * (hard + 1)
    plain_low = lo.copy()
    pairs = None
    direct = [infinity] * (hard + 1)
    mixed = {}
    for w in range(1, min(width, n + len(extra)) + 1):
        charges = [count(v) for r in singles if (v := price.rate(r, w)) is not None]
        low = tuple(accumulate(sorted(charges), initial=0))
        high = tuple(accumulate(sorted(charges, reverse=True), initial=0))
        possible = []
        safe = []
        for r in extra:
            cost = price.rate(r, w)
            if cost is None:
                continue
            v = count(cost) if r.account == "exec" else 0
            possible.append(v)
            if neutral(r):
                safe.append((v, r.key))
        safe.sort()
        if width == 2 and w == 2 and charges:
            pairs = (
                tuple(low[1] + v for v in sorted(possible)),
                tuple(Batch(1, (key,), high[1] + v) for v, key in safe)
                if len(charges) == n
                else (),
            )
        pad = tuple(accumulate(sorted(possible), initial=0))
        verified = tuple(accumulate((p for p, _ in safe), initial=0))
        for a in range(max(1, w - len(possible)), min(w, len(charges)) + 1):
            b = w - a
            lo[a] = min(lo[a], low[a] + pad[b])
            if not b:
                plain_low[a] = low[a]
            if len(charges) != n or b > len(safe):
                continue
            cost = high[a] + verified[b]
            if b == 0:
                direct[a] = cost
            elif cost < direct[a] and (a not in mixed or cost < mixed[a].ceiling):
                mixed[a] = Batch(a, tuple(k for _, k in safe[:b]), cost)
    # Optimistic relaxation may reuse every cheap key. The executable upper
    # price uses distinct identities, with at most one wave of auxiliary keys.
    floor, pure, last = [0], [0], [0]
    clean = [0]
    size = z = fee = 0
    head = None
    for i in range(1, n + 1):
        top = min(i, hard)
        clean.append(min(clean[i - a] + plain_low[a] for a in range(1, top + 1)))
        # One auxiliary permits at most one mixed wave. Otherwise this first
        # relaxation permits repeated cheap padding, refined below for width 2.
        base = clean if len(extra) <= 1 else floor
        floor.append(min(base[i - a] + lo[a] for a in range(1, top + 1)))
        if floor[i] <= cash:
            z = i
        bill, slots = min((pure[i - a] + direct[a], a) for a in range(1, top + 1))
        pure.append(bill)
        last.append(slots)
        first = None
        for a, wave in mixed.items():
            if a <= i and (cost := pure[i - a] + wave.ceiling) < bill:
                bill, first = cost, wave
        if bill <= cash:
            size, head, fee = i, first, bill
    if pairs is not None:
        optimistic, safe_batches = pairs
        z, _, _ = _pairs(clean, optimistic, cash)
        size, used, fee = _pairs(pure, tuple(b.ceiling for b in safe_batches), cash)
        blocks = list(safe_batches[:used])
        left = size - used
    else:
        blocks = [] if head is None else [head]
        left = size if head is None else size - head.slots
    while left:
        a = last[left]
        blocks.append(Batch(a, (), direct[a]))
        left -= a
    route = Schedule(tuple(blocks), z)
    if route.size != size or route.fee != fee or size > z:
        raise ArithmeticError("invalid physical slot certificate")
    return route


def _pairs(pure, charges, cash):
    """As more distinct extras are used, remaining capacity and cash can only shrink."""
    n = i = len(pure) - 1
    best = (0, 0, 0)
    for j, cost in enumerate(accumulate(charges, initial=0)):
        if cost > cash or j > n:
            break
        i = min(i, n - j)
        while pure[i] + cost > cash:
            i -= 1
        fee = pure[i] + cost
        if i + j > best[0] or (i + j == best[0] and fee < best[2]):
            best = (i + j, j, fee)
    return best


def interval(n, k, m, z, randomize):
    if not 0 <= m <= z <= n or not n:
        raise ValueError("invalid reference capacities")
    d, h = min(k, m), min(k, z)
    if randomize:
        return F(d * (n - z), n), F(h * (n - m), n)
    return F(min(d, n - z)), F(min(h, n - m))


def program(board, schedule, private, randbelow):
    """Draw one cyclic reference window. Only the actual mixed tickets are charged."""
    c = board.contract
    first = board.frame()
    n, size = c.n, schedule.size
    offset = _draw(randbelow, n) if private and 0 < size < n else 0
    used = set()
    paid = 0
    route = []
    for batch in schedule.batches:
        refs = tuple(first.singles[c.ref, (offset + i) % n] for i in range(batch.slots))
        wave = Wave(refs + batch.extra)
        bill = board.quote(first, wave)
        if (
            used.intersection(wave.keys)
            or bill != Bill(exec=bill.exec)
            or bill.exec > batch.ceiling
        ):
            raise Denied("T122_PRICE_OR_REUSE")
        if any(
            (r := first.spec[k]).grouped or (r.kind == "S0" and r.tier >= c.query.min_tier)
            for k in batch.extra
        ):
            raise Denied("T122_NON_NEUTRAL_PADDING")
        used.update(wave.keys)
        route.append((wave, bill))
        paid += bill.exec
        offset += len(refs)
    if not c.query.budget.fits(Bill(exec=paid)):
        raise Denied("T122_SCHEDULE_CAP")

    def step(f):
        history = f.state.history
        if f.contract != c or f.spec != first.spec or len(history) > len(route):
            raise Denied("T122_SCOPE")
        for j, (wave, receipt) in enumerate(history):
            if (wave, receipt.bill) != route[j]:
                raise Denied("T122_SETTLEMENT")
        hits = [i for i in f.eligible if f.top[i] == (c.ref, 1)]
        if len(hits) >= c.k or len(history) == len(route):
            return Stop(tuple(sorted(hits, key=c.tie_ids.__getitem__)[: c.k]), "T122_COMPLETE")
        wave, due = route[len(history)]
        if board.quote(f, wave) != due:
            raise Denied("T122_PRICE_CHANGED")
        return Send(
            wave,
            "T122_MIXED"
            if len(wave.keys) != schedule.batches[len(history)].slots
            else "T122_DIRECT",
            (),
            retain=Bill(exec=paid - f.log.spent.exec),
            at_quote=True,
        )

    return WindowProgram(
        "T122",
        step,
        tuple(
            (w, due, "T122_MIXED" if block.extra else "T122_DIRECT")
            for (w, due), block in zip(route, schedule.batches, strict=True)
        ),
        "T122_COMPLETE",
        "T122_COMPLETE",
    )
