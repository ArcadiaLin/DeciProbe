"""T98 execution projection onto the T95 public interpreter, with exact binary feedback."""

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

if __package__:
    from . import scaling
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import scaling

from engine.contract import Contract, Denied, typed_bill
from engine.guards import Board, Stock
from engine.plans import Program
from engine.running import Receipt as Signed
from engine.running import Send, Stop, Ticket, run
from generate import Domain, Registry
from physical import Bill, Budget, Feedback, Query, Request, Wave, count


def _projection(plan):
    """Per-partition maximum prefix under the chosen policy, never expanding identities."""
    model = plan._model
    zero = (0,) * len(model.job.sizes)
    caps = {}
    active = set()
    stack = [(model.root, None)]
    while stack:
        s, children = stack.pop()
        if s in caps:
            continue
        line = plan._table[s]
        m = line.move
        if m is None:
            caps[s] = zero
            continue
        action = m.action
        active.add(action)
        direct = type(action) is scaling.Batch
        cost = action.counts if direct else zero
        if line.repeat:
            caps[s] = tuple(n * line.repeat for n in cost)
        elif children is not None:
            caps[s] = tuple(n + max(caps[t][i] for t in children) for i, n in enumerate(cost))
        else:
            branches = {
                model.child(s, m, i + j, i + m.minus - j if direct else 0)
                for i in range(m.plus + 1)
                for j in range(m.minus + 1)
            }
            stack.append((s, branches))
            stack.extend((t, None) for t in branches if t not in caps)
    limits = caps[model.root]
    assert all(x <= n for x, n in zip(limits, model.job.sizes, strict=True))
    return limits, active


@dataclass(frozen=True)
class _Codec:
    """Translate a single shape. History order and spending are separately checked by 06."""

    size: int
    key: Mapping
    identity: Mapping
    direct: Mapping
    panel: Mapping
    spec: Mapping

    def read(self, wave):
        if (
            type(wave) is not Wave
            or wave.gates
            or not wave.keys
            or any(type(k) is not str or k not in self.identity for k in wave.keys)
        ):
            raise Denied("T98_FOREIGN_WAVE")
        keys = tuple(self.identity[k] for k in wave.keys)
        if keys[0][0] == -1:
            fee = self.panel.get(len(keys))
            if fee is None or keys != tuple((-1, j) for j in range(len(keys))):
                raise Denied("T98_PANEL")
            return scaling.Order("S4", keys, fee)
        if any(i < 0 for i, j in keys) or tuple(sorted(set(keys))) != keys:
            raise Denied("T98_ORDER")
        counts = [0] * self.size
        for i, j in keys:
            counts[i] += 1
        fee = self.direct.get(tuple(counts))
        if fee is None:
            raise Denied("T98_SHAPE")
        return scaling.Order("S0", keys, fee)

    def wave(self, order):
        if (
            type(order) is not scaling.Order
            or type(order.fee) is not int
            or type(order.kind) is not str
            or type(order.keys) is not tuple
            or any(
                type(k) is not tuple
                or len(k) != 2
                or any(type(i) is not int for i in k)
                or k not in self.key
                for k in order.keys
            )
        ):
            raise Denied("T98_UNKNOWN_KEY")
        wave = Wave(tuple(self.key[k] for k in order.keys))
        if self.read(wave) != order:
            raise Denied("T98_CHANGED_ORDER")
        return wave

    def pair(self, wave, z):
        order = self.read(wave)
        if (
            type(z) is not Feedback
            or not typed_bill(z.bill)
            or z.bill != Bill(exec=order.fee)
            or type(z.reads) is not tuple
            or len(z.reads) != len(order.keys)
            or any(
                type(x) is not tuple
                or len(x) != 1
                or type(x[0]) not in (int, Fraction)
                or x[0] not in (0, 1)
                for x in z.reads
            )
        ):
            raise Denied("T98_SUPPORT")
        return order, scaling.Receipt(tuple(int(x[0]) for x in z.reads), z.bill.exec)


@dataclass(frozen=True)
class Bridge:
    board: Board
    program: Program
    items: tuple  # compact answer index -> (original partition, local index)
    prefixes: tuple
    _codec: _Codec

    def ticket(self, order, turn):
        c = self.board.contract
        wave = self._codec.wave(order)
        return Ticket(
            c.domain.identity,
            c.protocol,
            self.board.version,
            count(turn),
            wave,
            requests=tuple(self._codec.spec[k] for k in wave.keys),
        )

    def order(self, ticket):
        if type(ticket) is not Ticket or type(ticket.turn) is not int or ticket.turn < 0:
            raise Denied("T98_TICKET")
        order = self._codec.read(ticket.wave)
        if ticket != self.ticket(order, ticket.turn):
            raise Denied("T98_TICKET")
        return order

    def feedback(self, order, receipt):
        self._codec.wave(order)
        if not scaling._receipt(order, receipt):
            raise Denied("T98_SUPPORT")
        return Feedback(tuple((bit,) for bit in receipt.bits), Bill(exec=receipt.fee))

    def receipt(self, ticket, z):
        self.order(ticket)
        return self._codec.pair(ticket.wave, z)[1]

    def observe(self, backend):
        """Wrap an Order backend. Preserve even a refuted receipt and any typed actual price."""

        def pay(ticket):
            order = self.order(ticket)
            z = backend(order)
            if (
                type(z) is scaling.Receipt
                and type(z.bits) is tuple
                and all(type(x) is int for x in z.bits)
            ):
                evidence = Feedback(tuple((x,) for x in z.bits), Bill(exec=z.fee))
            else:
                # Keep the raw object and never fabricate a valid empty signal.
                evidence = Feedback((z, None), Bill(exec=getattr(z, "fee", None)))
            return Signed(ticket, evidence)

        return pay

    def execute(self, backend):
        return run(self.board, self.program, self.observe(backend))

    def returned(self, outcome):
        if outcome.status != "FROZEN" or outcome.final is None:
            return None
        if outcome.frame.contract != self.board.contract:
            raise Denied("T98_SCOPE")
        return tuple(self.items[i] for i in outcome.final.returned)


def bridge(plan, *, scope, protocol="T98-binary-v1", version="T98-frozen-v1"):
    """Bind a computed policy to a unique frozen execution scope. No oracle table is needed."""
    if type(plan) not in (scaling.Plan, scaling.Result):
        raise TypeError("use a solver policy or its baseline from the same module")
    if type(version) is not str or not version:
        raise ValueError("supply an immutable serving version")
    job = plan._model.job
    prefixes, active = _projection(plan)
    items = tuple((i, j) for i, n in enumerate(prefixes) for j in range(n))
    index = MappingProxyType({item: i for i, item in enumerate(items)})
    domain = Domain(scope, "filter", tuple((f"{i}/{j}",) for i, j in items))
    budget = Budget(Bill(exec=job.budget), units=("tick",) * 4)
    contract = Contract(domain, Query(budget, k=job.k, min_score=1, fn=0), 0, protocol)
    direct = {x.counts: x.fee for x in job.batches if x in active}
    panel = {x.width: x.fee for x in job.probes if x in active}
    names = {k: f"T98.S0.{k[0]}.{k[1]}" for k in items}
    req = [Request(names[k], "S0", (i,)) for i, k in enumerate(items)]
    probe = set()
    anchors = tuple(range(len(items)))
    for j in range(max(panel, default=0)):
        key = f"T98.S4.{j}"
        names[-1, j] = key
        probe.add(key)
        # S4 describes this entire scope, and never creates a candidate of its own.
        req.append(Request(key, "S4", anchors))
    codec = _Codec(
        len(prefixes),
        MappingProxyType(names),
        MappingProxyType({k: i for i, k in names.items()}),
        MappingProxyType(direct),
        MappingProxyType(panel),
        MappingProxyType({r.key: r for r in req}),
    )
    stock = Stock(Registry(domain, tuple(req), ()), frozenset(names.values()))

    def offers(state):
        # Before transition can publish the new frame, exclude even syntactically valid
        # generic scores or discounts outside the declared T98 law.
        if state.history:
            codec.pair(*state.history[-1])
        return stock

    def wave(batch):
        return Wave(tuple(x.key for x in batch))

    def shape(batch):
        try:
            codec.read(wave(batch))
        except Denied:
            return False
        return True

    def prices(state, batch):
        fee = codec.read(wave(batch)).fee
        base, rest = divmod(fee, len(batch))
        return tuple(base + int(i < rest) for i in range(len(batch)))

    width = max((1, *panel, *map(sum, direct)))
    board = Board(
        contract, version, width, offers, prices, hard=True, shape=shape, probes=frozenset(probe)
    )

    def step(f):
        if f.contract != contract:
            raise Denied("T98_SCOPE")
        history = tuple(codec.pair(w, z) for w, z in f.state.history)
        try:
            order = plan.next(history)
        except (ValueError, scaling.Missing) as e:
            raise Denied("T98_PREFIX") from e
        if order is None:
            answer = tuple(index[k] for k in plan.freeze(history))
            return Stop(answer, "T98_FROZEN")
        return Send(codec.wave(order), "T98_" + order.kind)

    return Bridge(board, Program("T98", step), items, prefixes, codec)
