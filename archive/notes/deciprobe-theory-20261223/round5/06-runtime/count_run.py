"""Dispatch T111 and T123 over the original domain, with a pre-drawn private ordering per class."""

from math import lcm

from physical import Bill, Wave

from .contract import Denied
from .count_game import State
from .coverage_game import Batch, Window, _program
from .plans import Program
from .running import Send, Stop


def _select(choice, draw):
    den = lcm(*(p.denominator for p, _ in choice.parts))
    z = draw(den) if den > 1 else 0
    for p, route in choice.parts:
        z -= int(p * den)
        if z < 0:
            return route
    raise Denied("T111_MISSING_TICKET")


def _shuffle(ids, draw):
    order = list(ids)
    for i in range(len(order) - 1, 0, -1):
        j = draw(i + 1)
        order[i], order[j] = order[j], order[i]
    return tuple(order)


def _take(groups, seen, batch):
    return tuple(i for ids, x, b in zip(groups, seen, batch, strict=True) for i in ids[x : x + b])


def program(board, choice, cash, draw):
    route = _select(choice, draw)
    if isinstance(route, Window):
        return _program(board, route, family="T111")
    groups = choice.groups
    # Reference identities are indices, one-use auxiliary keys are strings.
    family = "T123" if any(type(ids[0]) is str for ids in groups) else "T111"
    if choice.randomize:
        groups = tuple(_shuffle(ids, draw) if type(ids[0]) is int else ids for ids in groups)
    zero = (0,) * len(groups)
    if route.fixed is not None:
        batches = []
        used = zero
        for batch, fee in route.fixed:
            ids = _take(groups, used, batch)
            real = tuple(i for i in ids if type(i) is int)
            extra = tuple(i for i in ids if type(i) is str)
            batches.append(Batch(real, fee, extra))
            used = tuple(x + b for x, b in zip(used, batch, strict=True))
        return _program(board, Window(tuple(batches)), family=family)

    start = board.frame()

    def lookup(s):
        order = route.table.get(s)
        if order is None:
            return None, None
        ids = _take(groups, s.seen, order.batch)
        wave = Wave(
            tuple(i if type(i) is str else start.singles[start.contract.ref, i] for i in ids)
        )
        return order, wave

    def step(f):
        if (f.contract, f.spec) != (start.contract, start.spec):
            raise Denied(f"{family}_SCOPE")
        s = State(zero, zero, cash)
        for a, z in f.state.history:
            order, wave = lookup(s)
            if a != wave or order is None:
                raise Denied(f"{family}_FOREIGN_PREFIX")
            if z.bill != Bill(exec=order.cost):
                raise Denied(f"{family}_SETTLEMENT")
            counts = tuple(x + b for x, b in zip(s.seen, order.batch, strict=True))
            found = tuple(
                sum(f.top.get(i) == (f.contract.ref, 1) for i in ids[:x])
                for ids, x in zip(groups, counts, strict=True)
            )
            s = State(counts, found, s.cash - order.cost)
        order, wave = lookup(s)
        if order is None:
            keep = sorted(
                (i for i in f.eligible if f.top[i] == (f.contract.ref, 1)),
                key=f.contract.tie_ids.__getitem__,
            )[: f.contract.k]
            return Stop(tuple(keep), "CONFIRMED" if len(keep) == f.contract.k else "END")
        if board.quote(f, wave) != Bill(exec=order.cost):
            raise Denied(f"{family}_CHANGED_PRICE")
        return Send(wave, f"{family}_FEEDBACK", retain=Bill(exec=order.reserve), at_quote=True)

    return Program(f"{family}/counts", step)
