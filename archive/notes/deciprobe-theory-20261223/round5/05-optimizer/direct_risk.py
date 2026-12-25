"""Compile an explicit worst-regret query to T105, T106, T110 or T111 and run it through T95."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cache

from physical import Bill, Missing, Wave, count

from . import count_game, count_run, coverage_game, multi_quota, reference, wide_quota
from .contract import Denied
from .guards import Board
from .plans import Program
from .running import Send, Stop, run


@dataclass(frozen=True)
class DirectRegret:
    """No prior. Compare to the informed feasible optimum at the same budget."""

    randomize: bool
    complete: bool
    width_prices: bool
    feedback: bool = True

    def __post_init__(self):
        if any(
            type(v) is not bool
            for v in (self.randomize, self.complete, self.width_prices, self.feedback)
        ):
            raise ValueError("explicit support, price and strategy-class flags required")


@dataclass(frozen=True)
class Answer:
    board: Board
    result: (
        coverage_game.Decision | multi_quota.Decision | wide_quota.Decision | count_game.Decision
    )
    tariff: reference.Tariff | None = None
    cash: int = 0
    certified_floor: F = F()
    base_interval: tuple | None = None
    count_search: count_game.Decision | None = None

    @property
    def lower(self):
        return max(self.result.lower, self.certified_floor)

    @property
    def upper(self):
        return self.result.upper

    @property
    def status(self):
        return "OPTIMAL" if self.lower == self.upper else "FEASIBLE"

    def program(self, randbelow=None):
        """Allocate a private ticket for one execution. Never share a lazy coin across queries."""
        if isinstance(self.result, count_game.Decision):
            return count_run.program(
                self.board, self.result, self.cash, lambda n: _draw(randbelow, n)
            )
        if isinstance(self.result, coverage_game.Decision):
            return self.result.draw(randbelow)
        if isinstance(self.result, wide_quota.Decision):
            return _wide_program(self.board, self.result, self.tariff, randbelow)
        return _program(self.board, self.result.plan, randbelow)

    def execute(self, observe, *, randbelow=None):
        return _checked(run(self.board, self.program(randbelow), observe))

    def session(self, session, *, randbelow=None):
        from .portable import Session

        if type(session) is not Session or session.board is not self.board:
            raise Denied("FOREIGN_SESSION")
        return _checked(session.run(self.program(randbelow)))


def _checked(outcome):
    if outcome.status == "REFUSED" and outcome.reason in {
        "T105_SETTLEMENT",
        "T106_SETTLEMENT",
        "T110_SETTLEMENT",
        "T111_SETTLEMENT",
        "T121_SETTLEMENT",
        "T122_SETTLEMENT",
        "T123_SETTLEMENT",
    }:
        return replace(outcome, status="SUPPORT_FAILURE")
    return outcome


def _draw(randbelow, n):
    if not callable(randbelow):
        raise Missing("need independent private draws")
    try:
        x = randbelow(n)
    except (RuntimeError, OSError, ValueError, EOFError, StopIteration) as exc:
        raise Denied("BAD_DRAW") from exc
    if type(x) is not int or not 0 <= x < n:
        raise Denied("BAD_DRAW")
    return x


def _wide_program(board, choice, tariff, randbelow):
    n = len(choice.reachable)
    m = choice.m if board.contract.k else 0
    offset = _draw(randbelow, n) if choice.randomize and 0 < m < n else 0
    batches = []
    for w in choice.sizes if m else ():
        ids = tuple(choice.reachable[(offset + j) % n] for j in range(w))
        offset += w
        fee = sum(tariff.prices[i][w - 1] for i in ids)
        batches.append(coverage_game.Batch(ids, fee))
    window = coverage_game.Window(tuple(batches))
    if len(window.ids) != m or window.fee > choice.fee:
        raise Denied("T110_ROUTE")
    return coverage_game._program(board, window, family="T110")


def _program(board, plan, randbelow):
    start = board.frame()

    def draw(n):
        return _draw(randbelow, n)

    route = plan.start(draw)
    prefix = route.prefix

    @cache
    def suffix(hits):
        # Equivalent to a private draw for each prefix hit count before dispatch.
        return route.after(hits, draw)

    def step(f):
        if (f.contract, f.spec) != (start.contract, start.spec):
            raise Denied("T106_SCOPE")
        h = f.state.history
        sent = tuple(f.spec[wave.keys[0]].ids[0] for wave, z in h)
        if any(
            len(wave.keys) != 1 or z.bill != Bill(exec=plan.job.prices[i])
            for i, (wave, z) in zip(sent, h, strict=True)
        ):
            raise Denied("T106_SETTLEMENT")
        hit = tuple(i for i in sent if f.top.get(i) == (f.contract.ref, 1))
        target = prefix
        if len(h) >= len(prefix):
            if sent[: len(prefix)] != prefix:
                raise Denied("T106_FOREIGN_PREFIX")
            count_hits = sum(f.top.get(i) == (f.contract.ref, 1) for i in prefix)
            target = prefix + suffix(count_hits)
        if sent != target[: len(sent)]:
            raise Denied("T106_FOREIGN_PREFIX")
        if len(hit) >= f.contract.k or len(sent) == len(target):
            return Stop(hit[: f.contract.k], "CONFIRMED" if len(hit) >= f.contract.k else "END")
        i = target[len(sent)]
        wave = Wave((f.singles[f.contract.ref, i],))
        if board.quote(f, wave) != Bill(exec=plan.job.prices[i]):
            raise Denied("T106_CHANGED_PRICE")
        cap = plan.fee if len(h) < len(prefix) else sum(plan.job.prices[i] for i in target)
        return Send(wave, "T106_DIRECT", retain=Bill(exec=cap - f.log.spent.exec), at_quote=True)

    return Program("T106/" + plan.mode, step)


def _refine(answer, table, cash, target, limit, offers, profiles, calls, save):
    if answer.status == "OPTIMAL":
        return answer
    answer = replace(answer, cash=cash, base_interval=(answer.lower, answer.upper))

    def improve(best, test):
        # If the nominal circle only certifies an empty route, break ties in
        # favor of a nonempty confirmed witness.
        empty = isinstance(best.result, wide_quota.Decision) and not best.result.m
        take = test.upper < best.upper or (empty and test.upper == best.upper)
        candidate = replace(
            best,
            result=test if take else best.result,
            certified_floor=max(best.lower, test.lower),
            count_search=test,
        )
        if candidate.lower > candidate.upper:
            raise ArithmeticError("inconsistent direct bounds")
        return candidate

    if isinstance(answer.result, wide_quota.Decision):
        answer = improve(
            answer,
            count_game.cover(
                table, cash, answer.board.contract.query.k, randomize=target.randomize
            ),
        )
    save(answer)
    if answer.status == "OPTIMAL":
        return answer
    for trial in count_game.refine(
        table,
        cash,
        answer.board.contract.query.k,
        randomize=target.randomize,
        feedback=target.feedback,
        states=limit,
        offers=offers,
        profiles=profiles,
        calls=calls,
    ):
        answer = improve(answer, trial)
        save(answer)
        if answer.status == "OPTIMAL":
            break
    return answer


def solve(
    board, target, *, limit=None, offers=None, profiles=None, calls=None, save=lambda x: None
):
    c = board.contract
    q = c.query
    if not target.complete or not board.closed_menu or board.hard is not True:
        raise Missing(
            "B2 need direct-only fixed outcomes, all binary layouts without leakage and fixed charges"
        )
    if q.monitor:
        raise Missing("B2 direct-regret does not optimize event rates")
    if q.k == 1:
        table = reference.prices(board, certified=True) if target.width_prices and c.n else None
        if table is None and limit is not None and c.n:
            raise Missing("B2 certify width tariffs for bounded single-slot optimization")
        answer = coverage_game.solve(
            board,
            randomize=target.randomize,
            certified=True,
            tariff=table,
            checks=limit if c.n else None,
        )
        return Answer(board, answer)
    f, cash = coverage_game._contract(board, certified=True, multi=True)
    table = None
    if board.width > 1 and c.n:
        table = reference.prices(board, certified=target.width_prices)
        wide = wide_quota.solve(table, cash, q.k, randomize=target.randomize)
        if not wide.singles_dominate:
            return _refine(
                Answer(board, wide, table),
                table,
                cash,
                target,
                limit,
                offers,
                profiles,
                calls,
                save,
            )
        prices = tuple(row[0] for row in table.prices)
    else:
        fees = []
        for i in range(c.n):
            batch = (f.spec[f.singles[c.ref, i]],)
            if not board.shape(batch):
                raise Missing("B2 every singleton must be available")
            price = reference._fees(board, f, batch)[0]
            if not count(price):
                raise Missing("B2 multi-slot solver needs strictly positive singleton fees")
            fees.append(price)
        prices = tuple(fees)
    job = multi_quota.Job(c.domain.identity, prices, cash, q.k, complete=True)
    answer = Answer(
        board, multi_quota.solve(job, randomize=target.randomize, feedback=target.feedback), table
    )
    if answer.status == "OPTIMAL" or not prices:
        return answer
    reduced = reference.Tariff(tuple((c,) for c in prices), True)
    return _refine(answer, reduced, cash, target, limit, offers, profiles, calls, save)
