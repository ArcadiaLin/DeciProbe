"""02. Conditional programs on a shared public frame. No realized backend access."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations, product

from physical import Wave, count, exact, ordered

from .contract import Denied
from .guards import validate
from .running import Send, Stop


@dataclass(frozen=True)
class Program:
    name: str
    step: Callable

    def __call__(self, frame):
        return self.step(frame)


@dataclass(frozen=True)
class WindowProgram(Program):
    """Compiled, fixed direct attempts. Stop after a wave if the quota is full."""

    schedule: tuple  # (wave, exact Bill, dispatch reason) in order
    filled: str
    exhausted: str


def permutation(c, ids):
    ids = ordered(ids)
    if any(type(i) is not int for i in ids) or tuple(sorted(ids)) != tuple(range(c.n)):
        raise ValueError("expected a full public order")
    return ids


def _width(f, width):
    if width is None:
        return f.width
    if not count(width) or width > f.width:
        raise Denied("WIDTH_NOT_SUPPORTED")
    return width


def _window(f, ids, tier, w):
    paid = f.state.paid
    result = []
    for i in ids:
        k = f.singles.get((tier, i))
        if k is None:
            raise Denied("MISSING_DIRECT", (tier, i))
        if k not in paid:
            if f.spec[k].anchor_for is not None:
                raise Denied("TUNING_IS_NOT_AN_UPGRADE", k)
            result.append(k)
            if len(result) == w:
                break
    return result


def _issue(keys, reason):
    if not keys:
        return Stop(reason="DOMAIN_EXHAUSTED")
    return Send(Wave(tuple(keys)), reason)


def fixed(tier, ids, *, width=None, stop_when_full=True):
    ids = ordered(ids)
    count(tier)

    def step(f):
        c = f.contract
        if stop_when_full and c.query.k is not None and len(f.admission()) >= c.query.k:
            return Stop(reason="QUOTA_FILLED")
        return _issue(_window(f, permutation(c, ids), tier, _width(f, width)), "FIXED")

    return Program("fixed", step)


def cascade(low, high, ids, band, *, width=None, interleave=False):
    ids = ordered(ids)
    left, right = map(exact, band)
    if count(low) >= count(high) or not 0 <= left <= right:
        raise ValueError("invalid ordered tiers or confidence band")

    def step(f):
        c, w = f.contract, _width(f, width)
        scan = _window(f, permutation(c, ids), low, w)
        upgrades = []
        if interleave or not scan:
            ranked = sorted(
                (abs(p - c.tau), c.tie_ids[i], i)
                for i, (t, p) in f.top.items()
                if t == low and left <= p < right
            )
            upgrades = _window(f, (i for _, _, i in ranked), high, w)
        return _issue((upgrades + scan)[:w], "INTERLEAVED" if interleave else "CASCADE")

    return Program("interleaved" if interleave else "cascade", step)


def obligations(f, width=None):
    if not f.log.owed:
        return None
    keys = []
    slots = set(f.log.owed)
    for wave, _ in f.state.history:
        for k in wave.keys:
            r = f.spec[k]
            if r.grouped:
                for i in r.ids:
                    slot = (r.tier, i)
                    if slot in slots:
                        slots.remove(slot)
                        keys.append(f.singles.get(slot))
    if slots or None in keys or any(k in f.state.paid for k in keys):
        raise Denied("UNFULFILLABLE_DEBT")
    return _issue(keys[: _width(f, width)], "CONFIRM")


def reduction(ids, tier, gates, *, width=None, complete_direct=False):
    """Ordered groups, then tail S0. A requested coverage repair has a distinct name."""
    ids, gates = ordered(ids), ordered(gates)

    def step(f):
        c, w = f.contract, _width(f, width)
        need = obligations(f, w)
        if need:
            return need
        grouped = set()
        paid = f.state.paid
        for key, gate in gates:
            r = f.spec.get(key)
            if r is None or not r.grouped or r.tier != tier:
                raise Denied("UNKNOWN_GROUP", key)
            if grouped.intersection(r.ids):
                raise Denied("OVERLAPPING_LAYOUT")
            grouped.update(r.ids)
            if key not in paid:
                return Send(Wave((key,), (gate,)), r.kind)
        scan = [i for i in permutation(c, ids) if i not in grouped or complete_direct]
        return _issue(_window(f, scan, tier, w), "TAIL_OR_COVERAGE")

    return Program("reduction+direct" if complete_direct else "reduction", step)


def after(key, route, *, gate=None, name="probe_then_pin"):
    """Select a continuation by a single visible receipt. The selector is a pure function."""

    def step(f):
        paid = f.state.paid
        if key not in paid:
            return Send(Wave((key,), (gate,) if gate is not None else ()), name)
        return route(paid[key])(f)

    return Program(name, step)


def partition(c, queues, *, width=None):
    """A public partition baseline, balancing number of attempts / weight."""
    queues = tuple(
        (name, ordered(ids), count(t), exact(weight)) for name, ids, t, weight in ordered(queues)
    )
    if len({name for name, _, _, _ in queues}) != len(queues) or any(
        w <= 0 for _, _, _, w in queues
    ):
        raise ValueError("unique partitions and positive weights required")
    permutation(c, tuple(i for _, ids, _, _ in queues for i in ids))

    def step(f):
        if f.contract != c:
            raise Denied("WRONG_SCOPE")
        w = _width(f, width)
        pending = []
        for name, ids, t, weight in queues:
            rest = _window(f, ids, t, len(ids))
            done = len(ids) - len(rest)
            pending.extend(((done + j + 1) / weight, name, k) for j, k in enumerate(rest[:w]))
        return _issue([k for _, _, k in sorted(pending)[:w]], "PARTITION")

    return Program("partition", step)


def proposals(f, *, widths=None, kinds=None, ordered_items=False):
    """Raw tuples. A planning cap may charge attempts even when a shape is rejected."""
    from itertools import permutations

    pool = tuple(sorted(k for k in f.ready if kinds is None or f.spec[k].kind in kinds))
    pick = permutations if ordered_items else combinations
    sizes = range(1, min(len(pool), f.width) + 1) if widths is None else widths
    for n in sizes:
        if not 1 <= count(n) <= f.width:
            raise ValueError("unsupported wave width")
        for keys in pick(pool, n):
            for gates in product(*(f.spec[k].gates for k in keys if f.spec[k].grouped)):
                yield Wave(keys, gates)


def waves(f, shape, *, widths=None, kinds=None, ordered_items=False):
    """Lazy action generator. The default uses a fixed order within a batch."""
    for a in proposals(f, widths=widths, kinds=kinds, ordered_items=ordered_items):
        try:
            validate(f, a, shape)
        except Denied:
            continue
        yield a


def menu(f, *, orders=(), bands=(), width=None):
    """Baseline templates generated from visible tiers, named orders and supplied bands."""
    c = f.contract
    tiers = sorted({t for t, i in f.singles if f.spec[f.singles[t, i]].anchor_for is None})
    orders = (("input", tuple(range(c.n))),) + ordered(orders)
    bands = ordered(bands)
    if len({name for name, _ in orders}) != len(orders):
        raise ValueError("duplicate order label")
    for label, ids in orders:
        ids = permutation(c, ids)
        for t in tiers:
            if not all((t, i) in f.singles for i in ids):
                continue
            yield f"fixed/{label}/{t}", fixed(t, ids, width=width)
            for low, high, band in bands:
                if low == t:
                    for flag in (False, True):
                        op = cascade(low, high, ids, band, width=width, interleave=flag)
                        yield f"{op.name}/{label}/{low}/{high}/{band}", op
        for k in f.ready:
            r = f.spec[k]
            if not r.grouped:
                continue
            for j, g in enumerate(r.gates):
                needs_direct = any(
                    x.kind != "logical" and x.need and set(r.ids).intersection(x.scope)
                    for x in c.needs
                )
                for extra in (False, True) if needs_direct else (False,):
                    op = reduction(ids, r.tier, ((k, g),), width=width, complete_direct=extra)
                    yield f"{op.name}/{label}/{k}/{j}", op


def v2_queue(board, program):
    """Frozen V2 pointwise queue adapter under deterministic prices and no extras.

    V2 tries successively shorter prefixes, repricing the entire wave each time.
    Strict group reserve and hard width remain properties of 06.
    """

    def step(f):
        if f.contract.query.k == 0:
            return Stop(reason="LIMIT_ZERO")
        p = program(f)
        if isinstance(p, Stop):
            return p
        if not isinstance(p, Send) or any(
            f.spec[k].kind != "S0" or f.spec[k].account != "exec" for k in p.wave.keys
        ):
            raise Denied("NOT_POINTWISE")
        for end in range(len(p.wave.keys), 0, -1):
            a = Wave(p.wave.keys[:end])
            try:
                board.quote(f, a)
            except Denied as e:
                if e.code != "WAVE_CAP":
                    raise
            else:
                return Send(a, p.reason)
        return Stop(reason="NO_AFFORDABLE_ACTION")

    return Program("V2/" + program.name, step)
