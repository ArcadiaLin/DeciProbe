"""T119. One-pass realization of a verified reference program over a fixed wire table."""

from bisect import insort
from collections import deque
from dataclasses import dataclass, replace

from physical import Bill, Evidence

from . import certified, coverage_game, direct_risk, menu_regret, wide_quota
from .certified import Action
from .certified_run import _advance, _hold, draw_route
from .contract import Denied, State, describe
from .guards import Board
from .plans import WindowProgram
from .running import Outcome, Record, Stop, Ticket, _check_receipt, _freeze, _request, canonical


@dataclass(frozen=True)
class _Table:
    # Only wire.parse builds this wrapper. Capture the price and admission callbacks,
    # so replacing even one of them requires going through the ordinary runner.
    original: Board

    def __call__(self, state):
        return self.original.offers(state)


def _bind_table(board):
    return replace(board, offers=_Table(board))


def supported(board):
    if type(board) is not Board or type(board.offers) is not _Table or not board.closed_menu:
        return False
    orig = board.offers.original
    return (
        board.price is orig.price
        and board.shape is orig.shape
        and replace(board, offers=orig.offers) == orig
    )


def streamable(answer):
    if not isinstance(answer, (certified.Answer, menu_regret.Answer, direct_risk.Answer)):
        return False
    board = answer.board
    if not supported(board):
        return False
    if type(answer) is certified.Answer:
        return True
    budget = board.contract.query.budget
    if budget.earmark is not None or budget.hold or board.probes or board.contract.needs:
        return False
    if type(answer) is menu_regret.Answer:
        if answer.use_counts:
            return all(route.fixed is not None for _, route in answer.refinement.parts)
        if answer.direct is None:
            return answer.window is not None or answer.slots is not None
        answer = answer.direct
    return answer.board is board and type(answer.result) in (
        coverage_game.Decision,
        wide_quota.Decision,
    )


def _window(answer, randbelow):
    board = answer.board
    first = board.frame()
    c = board.contract
    program = answer.program(randbelow)
    if type(program) is not WindowProgram:
        raise Denied("FIXED_WINDOW_REQUIRED")
    seen = set()
    route = []
    for wave, bill, reason in program.schedule:
        if bill != Bill(exec=bill.exec) or board.quote(first, wave) != bill:
            raise Denied("CHANGED_WINDOW_PRICE")
        for k in wave.keys:
            r = first.spec[k]
            if (
                k in seen
                or r.account != "exec"
                or r.kind not in ("S0", "S4")
                or r.needs
                or r.when
                or r.exclude
                or r.anchor_for
                or (r.kind == "S0" and r.tier != c.ref and r.tier >= c.query.min_tier)
            ):
                raise Denied("NOT_A_FIXED_WINDOW")
            seen.add(k)
        route.append((Action(wave, bill.exec), reason))
    return first, route, program


def dispatch(answer, observe, *, randbelow=None, compact=False):
    """Keep an exact ledger and update the remaining reserve by local substitution."""
    if not streamable(answer) or type(compact) is not bool:
        raise Denied("STATIC_TABLE_REQUIRED")
    board = answer.board
    program = None
    if type(answer) is certified.Answer:
        initial, items = draw_route(answer, randbelow)
    else:
        initial, items, program = _window(answer, randbelow)
    c = board.contract
    q = c.query
    limits = q.budget.rows()
    pending = deque(items)
    reserve = sum(_hold(item) for item, _ in items)
    paid = {}
    spent = Bill()
    history = []
    closed = set()
    owed = set()
    records = []
    provisional = []
    confirmed = 0

    def current():
        log = Evidence(tuple(paid.items()), spent, frozenset(closed), frozenset(owed))
        state = State(log, tuple(history))
        return describe(
            c,
            state,
            initial.width,
            initial.spec.values(),
            initial.declined,
            initial.good,
            initial.missing_kinds,
        )

    while pending:
        item, reason = pending.popleft()
        first = item if type(item) is Action else item.first
        wave = first.wave
        quote = Bill(exec=first.price)
        entries = tuple(initial.spec[k] for k in wave.keys)
        holds = tuple(reserve if "exec" in names else 0 for names, _ in limits)
        try:
            if any(r.key in paid or not r.ready(paid) for r in entries):
                raise Denied("DEPENDENCY")
            if board.quote(initial, wave) != quote:
                raise Denied("CHANGED_GATE_PRICE")
            if not first.price <= _hold(item) <= reserve or not q.budget.fits(
                spent.add(Bill(exec=reserve))
            ):
                raise Denied("COMPLETION_CAP")
        except Denied as error:
            return Outcome("REFUSED", str(error), current(), tuple(records), spent)
        ticket = Ticket(c.domain.identity, c.protocol, board.version, len(records), wave, entries)
        receipt, bill = _request(ticket, observe)
        error = None
        z = None
        try:
            data = _check_receipt(receipt, ticket, bill, quote, True)
            z = canonical(board, initial, wave, data)
            next_steps = _advance(item, initial, z)
            extra = sum(_hold(sub) for sub, _ in next_steps)
            if first.price + extra > _hold(item):
                raise Denied("BROKEN_COMPLETION_BOUND")
        except Denied as exc:
            error = str(exc)
        if error is None:
            reserve += extra - _hold(item)
            pending.extendleft(reversed(next_steps))
            history.append((wave, z))
            spent = spent.add(bill)
            for r, raw in zip(entries, z.reads, strict=True):
                paid[r.key] = raw
                if r.grouped:
                    demand = wave.gates[0].expand(r.kind, r.ids, raw)
                    closed.update(set(r.ids) - set(demand))
                    owed.update((r.tier, j) for j in demand)
                elif r.kind == "S0" and r.tier == c.ref and raw:
                    i = r.ids[0]
                    owed.discard((r.tier, i))
                    value = c.mapped(r.tier, i, raw[0])
                    confirmed += int(value)
                    if not compact and c.k and raw[0] >= q.min_score and value >= c.tau:
                        insort(provisional, (-value, c.tie_ids[i], i))
                        if len(provisional) > c.k:
                            provisional.pop()
        records.append(
            Record(
                ticket,
                reason,
                holds,
                quote,
                receipt,
                None if compact else tuple(sorted(owed)),
                None if compact else tuple(t[2] for t in provisional),
                False,
                z.reads if error is None else None,
                len(owed) if compact else None,
            )
        )
        if error is not None:
            actual = spent.add(bill) if bill is not None else None
            return Outcome("SUPPORT_FAILURE", error, current(), tuple(records), actual)
        if program is not None and confirmed >= c.k:
            # The remaining attempts are optional. Nothing was paid for them.
            reserve = 0
            break

    f = current()
    hits = sorted((i for i in f.eligible if f.top[i] == (c.ref, 1)), key=c.tie_ids.__getitem__)
    try:
        if reserve:
            raise Denied("UNRELEASED_RESERVE")
        end = "CERTIFIED_PLACEMENT_COMPLETE"
        if program is not None:
            end = program.filled if confirmed >= c.k else program.exhausted
        return _freeze(f, records, Stop(tuple(hits[: c.k]), end), ())
    except Denied as error:
        return Outcome("REFUSED", str(error), f, tuple(records), spent)
