"""T121. Robust reference search with an auxiliary menu and possible direct failures."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import accumulate

from generate import Registry
from physical import Missing, count

from . import (
    count_game,
    count_run,
    coverage_game,
    direct_risk,
    mixed_game,
    padding,
    reference,
    wide_quota,
)
from .contract import Denied
from .guards import Board, Stock, WidthFees, isolated_views, regular, same_tier
from .running import run


@dataclass(frozen=True)
class MenuRegret:
    """Compare to an informed, same-budget, reference-confirmed full-menu policy."""

    randomize: bool
    fixed_outcomes: bool
    binary_family: bool
    feedback: bool = True

    def __post_init__(self):
        if any(
            type(x) is not bool
            for x in (self.randomize, self.fixed_outcomes, self.binary_family, self.feedback)
        ):
            raise ValueError("set support and strategy permissions explicitly")


@dataclass(frozen=True)
class Screen:
    method: str
    auxiliaries: int
    trials: int
    first_gap: tuple | None
    universal_count: int
    maximum_count: int
    direct_count: int = 0


@dataclass(frozen=True)
class Answer:
    board: Board
    target: MenuRegret
    screen: Screen
    lower: F
    upper: F
    direct: direct_risk.Answer | None = None
    window: coverage_game.Window | None = None
    slots: padding.Schedule | None = None
    refinement: count_game.Decision | None = None
    initial_interval: tuple | None = None

    @property
    def use_counts(self):
        return self.refinement is not None and self.slots is self.direct is self.window is None

    @property
    def status(self):
        return "OPTIMAL" if self.lower == self.upper else "FEASIBLE"

    def program(self, randbelow=None):
        if self.window is not None:
            return coverage_game._program(self.board, self.window, family="T121")
        if self.slots is not None:
            return padding.program(self.board, self.slots, self.target.randomize, randbelow)
        if self.use_counts:
            rows = self.board.contract.query.budget.rows()
            cash = min(cap for keys, cap in rows if "exec" in keys)
            return count_run.program(
                self.board, self.refinement, cash, lambda n: direct_risk._draw(randbelow, n)
            )
        return self.direct.program(randbelow)

    def execute(self, observe, *, randbelow=None):
        return direct_risk._checked(run(self.board, self.program(randbelow), observe))

    def session(self, session, *, randbelow=None):
        from .portable import Session

        if type(session) is not Session or session.board is not self.board:
            raise Denied("FOREIGN_SESSION")
        return direct_risk._checked(session.run(self.program(randbelow)))


def _project(board, target):
    c = board.contract
    q = c.query
    if (
        not target.fixed_outcomes
        or type(board.price) is not WidthFees
        or not any(board.shape is mode for mode in (regular, isolated_views, same_tier))
        or not board.closed_menu
        or not board.hard
    ):
        raise Missing(
            "B2 require fixed direct outcomes, unrestricted reference batches and closed width fees"
        )
    if not c.n or q.monitor or board.probes or q.budget.earmark is not None or q.budget.hold:
        raise Missing("B2 menu-regret needs an unreserved, unmonitored nonempty menu")
    f = board.frame()
    if any(code == "UNOBSERVED" for _, code in f.declined):
        raise Missing("B2 missing replay keys could change the mixed wave prices")
    direct, extra = [], []
    for r in f.spec.values():
        if r.kind == "S0" and r.tier == c.ref:
            if r.anchor_for is not None:
                raise Missing("B2 a tuning anchor cannot be freely attempted as reference S0")
            direct.append(r)
        else:
            if r.kind == "S0" and r.tier >= q.min_tier:
                raise Missing("B2 non-reference direct judgments can also qualify")
            extra.append(r)
    valid = f.good.intersection(r.key for r in direct)
    stock = Stock(Registry(c.domain, tuple(direct), ()), valid)
    sub = replace(board, offers=lambda _: stock)
    root, cash = coverage_game._contract(sub, certified=True, multi=True)
    rates = reference.prices(sub, certified=True)
    singles = tuple(root.spec[root.singles[c.ref, i]] for i in range(c.n))
    return sub, singles, tuple(extra), rates, cash


def _affecting(board, extra):
    price = board.price
    tier = board.contract.ref
    return tuple(
        r
        for r in extra
        if (not (price.by_tier or board.shape is same_tier) or r.tier == tier)
        and (board.shape is not isolated_views or r.kind != "view")
        and (not r.grouped or len(r.ids) < board.contract.n)
    )


def _screen(board, singles, extra, table, cash):
    """Discard only if even the largest reference discount fits the cheapest padding."""
    n = len(singles)
    price = board.price
    aux = _affecting(board, extra)
    largest = min(board.width, n + len(aux))
    minima = list(map(min, table.prices))
    trials = 0
    gap = None
    for w in range(2, largest + 1):
        if not aux:
            break
        column = []
        for i, r in enumerate(singles):
            rate = price.rate(r, w)
            if rate is not None:
                minima[i] = min(minima[i], count(rate))
                column.append((i, rate))
        if not column or gap is not None:
            continue
        extras = []
        for r in aux:
            v = price.rate(r, w)
            if v is not None:
                extras.append((r, count(v) if r.account == "exec" else 0))
        cheapest = tuple(accumulate(sorted(x for _, x in column), initial=0))
        for a in range(max(1, w - len(extras)), min(len(column), w - 1) + 1):
            b = w - a
            pad = sorted(v for r, v in extras if not r.grouped or len(r.ids) + a <= n)
            if len(pad) < b:
                continue
            trials += 1
            low = sum(pad[:b])
            if cheapest[a] + low > cash:
                continue
            savings = sorted((table.prices[i][a - 1] - x for i, x in column), reverse=True)
            high = sum(savings[:a])
            if high > low:
                gap = (a, w, high, low)
                break
    z = bisect_right(tuple(accumulate(sorted(minima))), cash)
    wide = wide_quota.solve(table, cash, board.contract.query.k, randomize=False)
    m = wide.m if len(wide.reachable) == n else 0
    if m > z:
        raise ArithmeticError("invalid reference capacity interval")
    if gap is None:
        return Screen("PROJECTION", len(extra), trials, None, m, min(z, wide.n), m), None
    slots = padding.capacity(price, singles, aux, board.width, cash)
    z = min(z, slots.maximum)
    return Screen("ENVELOPE", len(extra), trials, gap, max(m, slots.size), z, m), slots


def _transfer(board, target, s, x):
    # Bind all programs to the original registry before taking any decision.
    choice = x.result
    if isinstance(choice, coverage_game.Decision):
        choice = replace(choice, board=board)
    direct = replace(x, board=board, result=choice)
    if s.method == "PROJECTION":
        lo, hi = direct.lower, direct.upper
    else:
        n, k = board.contract.n, board.contract.k
        m, z = s.universal_count, s.maximum_count
        lo, _ = padding.interval(n, k, m, z, target.randomize)
        hi = min(F(min(k, z)), direct.upper + min(k, z) - min(k, s.direct_count))
    lo = lo if target.binary_family else F(0)
    if not 0 <= lo <= hi:
        raise ArithmeticError("inconsistent menu-regret bounds")
    return Answer(board, target, s, lo, hi, direct=direct)


def solve(board, target, work, save=lambda answer: None):
    c = board.contract
    sub, singles, extra, table, cash = _project(board, target)
    if not c.k:
        return Answer(
            board,
            target,
            Screen("EMPTY_QUOTA", len(extra), 0, None, 0, c.n),
            F(0),
            F(0),
            window=coverage_game.Window(()),
        )
    packed = reference.pack(table, checks=0)
    if packed.upper <= cash:
        blocks = tuple(
            coverage_game.Batch(ids, sum(table.prices[i][len(ids) - 1] for i in ids))
            for ids in packed.schedule
        )
        return Answer(
            board,
            target,
            Screen("AFFORDABLE_SCAN", len(extra), 0, None, c.n, c.n, c.n),
            F(0),
            F(0),
            window=coverage_game.Window(blocks),
        )

    screen, slots = _screen(board, singles, extra, table, cash)
    padded = None
    if slots is not None:
        z = screen.maximum_count
        lo, _ = padding.interval(c.n, c.k, screen.universal_count, z, target.randomize)
        _, hi = padding.interval(c.n, c.k, slots.size, z, target.randomize)
        padded = Answer(board, target, screen, lo if target.binary_family else F(), hi, slots=slots)
        if padded.status == "OPTIMAL":
            return padded
        save(padded)
    direct = direct_risk.DirectRegret(target.randomize, True, True, target.feedback)

    def transfer(x):
        plain = _transfer(board, target, screen, x)
        if padded and (padded.upper < plain.upper or (padded.upper == plain.upper and slots.size)):
            return padded
        return plain

    if padded and mixed_game.eligible(aux := _affecting(board, extra)):
        # Spend the refinement allowance once, on the full mixed class.
        best = transfer(direct_risk.solve(sub, direct, limit=0))
        if best.status == "OPTIMAL":
            return best
        save(best)
        initial = best.lower, best.upper
        for y in mixed_game.refine(board, singles, aux, cash, target, work):
            low = max(best.lower, y.lower) if target.binary_family else F()
            if y.upper < best.upper or best.use_counts:
                if best.use_counts and y.upper > best.upper:
                    raise ArithmeticError("nonmonotone mixed upper bound")
                best = Answer(
                    board, target, screen, low, y.upper, refinement=y, initial_interval=initial
                )
            else:
                best = replace(best, lower=low, refinement=y, initial_interval=initial)
            if best.lower > best.upper:
                raise ArithmeticError("mixed prices conflict with capacity proof")
            save(best)
            if best.status == "OPTIMAL":
                break
        return best

    if screen.method == "PROJECTION" and screen.universal_count == screen.maximum_count:
        if c.query.k == 1:
            simple = direct_risk.solve(sub, direct, limit=0)
            if simple.status == "OPTIMAL":
                return transfer(simple)
        route = wide_quota.solve(table, cash, c.query.k, randomize=target.randomize)
        return transfer(direct_risk.Answer(sub, route, table))

    if work.cpu_ms is not None and work.states != 0 and c.query.k == 1:
        save(transfer(direct_risk.solve(sub, direct, limit=0)))
    x = direct_risk.solve(
        sub,
        direct,
        limit=work.states,
        offers=work.offers,
        profiles=work.profiles,
        calls=work.calls,
        save=lambda y: save(transfer(y)),
    )
    return transfer(x)
