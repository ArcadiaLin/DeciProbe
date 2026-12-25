"""T107. Fixed independent stages with an additive loss constraint and a single hard cap.

Each option is an indivisible *local program*. Every event is a hard possibility;
loss is a conditional expectation, never an input to the selected execution policy.
"""

from dataclasses import dataclass, field
from fractions import Fraction as F
from math import gcd, lcm, prod
from types import MappingProxyType
from typing import NamedTuple


def _natural(value):
    if type(value) is not int or value < 0:
        raise ValueError("nonnegative integer required")
    return value


def _exact(value):
    if type(value) not in (int, F) or value < 0:
        raise ValueError("nonnegative integer or Fraction required")
    return F(value)


@dataclass(frozen=True)
class Event:
    fee: int
    mass: F
    loss: F

    def __post_init__(self):
        _natural(self.fee)
        object.__setattr__(self, "mass", _exact(self.mass))
        object.__setattr__(self, "loss", _exact(self.loss))


@dataclass(frozen=True)
class Option:
    name: str
    events: tuple[Event, ...]

    def __post_init__(self):
        if type(self.name) is not str or not self.name:
            raise ValueError("name a local program")
        if type(self.events) is not tuple or any(type(e) is not Event for e in self.events):
            raise TypeError("supply a tuple of events")
        if sum(e.mass for e in self.events) != 1:
            raise ValueError("option masses must sum to one")


class _Grid(NamedTuple):
    floor: int
    ceiling: int
    step: int

    def key(self, b):
        if b < self.floor:
            raise ValueError("below hard suffix minimum")
        if b >= self.ceiling:
            return self.ceiling
        return b - (b - self.floor) % self.step


@dataclass(frozen=True, eq=False)
class Policy:
    cost: F
    loss: F
    _grids: tuple = field(repr=False)
    _table: tuple = field(repr=False)

    def balance_key(self, stage_index, remaining):
        """Representative for a verified reachable balance, including the terminal stage."""
        return self._grids[_natural(stage_index)].key(_natural(remaining))

    def _cell(self, stage_index, remaining):
        if _natural(stage_index) >= len(self._table):
            raise ValueError("not a decision stage")
        key = self.balance_key(stage_index, remaining)
        try:
            return self._table[stage_index][key]
        except KeyError as e:
            raise ValueError("unreachable balance") from e

    def pick(self, stage_index: int, remaining: int) -> str:
        return self._cell(stage_index, remaining)[0]

    def reserve(self, stage_index: int, remaining: int) -> int:
        """Maximum remaining debit along this policy, including the next stage."""
        if _natural(stage_index) == len(self._table):
            _natural(remaining)
            return 0
        return self._cell(stage_index, remaining)[1]


@dataclass(frozen=True)
class Decision:
    status: str
    lower: F | None
    upper: F | None
    parts: tuple[tuple[F, Policy], ...]
    loss: F | None
    minimum_loss: F | None
    minimum_reserve: int | None
    states: int
    transitions: int
    calls: int  # scalar DPs including endpoints


class _Arc(NamedTuple):
    name: str
    fee: int
    loss: int
    edges: tuple  # (paid fee, integer mass, normalized child balance)


class _Stage(NamedTuple):
    scale: int
    worst: tuple
    costs: tuple


def _compile(options):
    rates = []
    worst = []
    scale = 1
    for op in options:
        paid = {}
        for e in op.events:
            paid[e.fee] = paid.get(e.fee, 0) + e.mass
        loss = sum(e.loss * e.mass for e in op.events)
        scale = lcm(scale, loss.denominator, *(p.denominator for p in paid.values()))
        rates.append((op.name, loss, paid))
        worst.append(max(paid))
    # One denominator per stage. All Bellman comparisons are exact integer operations.
    costs = []
    for name, loss, paid in rates:
        masses = tuple((f, int(p * scale)) for f, p in paid.items())
        costs.append((name, sum(f * p for f, p in masses), int(loss * scale), masses))
    return _Stage(scale, tuple(worst), tuple(costs))


def _grids(compiled):
    floor = ceiling = step = 0
    grids = [_Grid(0, 0, 0)]
    for row in reversed(compiled):
        w = min(row.worst)
        floor += w
        ceiling += max(row.worst)
        step = gcd(step, *(c - w for _, _, _, masses in row.costs for c, _ in masses))
        grids.append(_Grid(floor, ceiling, step))
    return tuple(reversed(grids))


class _Entry(NamedTuple):
    cost: int
    loss: int
    reserve: int
    choice: int


_ZERO = _Entry(0, 0, 0, 0)


def _apply(arc, child, choice):
    cost, loss, hold = arc.fee, arc.loss, 0
    for fee, mass, b in arc.edges:
        result = child[b]
        cost += mass * result.cost
        loss += mass * result.loss
        hold = max(hold, fee + result.reserve)
    return _Entry(cost, loss, hold, choice)


class _Problem:
    def __init__(self, compiled, grids, cap):
        self.grids = grids
        self.root = grids[0].key(cap)
        self.rows = []
        self.calls = self.states = self.transitions = 0
        balances = {self.root}
        unit = self.unit = prod(row.scale for row in compiled)
        for i, row in enumerate(compiled):
            unit //= row.scale
            grid = grids[i + 1]
            next_balances = set()
            layer = {}
            for b in sorted(balances):
                options = []
                for worst, (name, cost, loss, masses) in zip(row.worst, row.costs, strict=True):
                    if worst + grid.floor > b:
                        continue
                    edges = tuple((fee, mass, grid.key(b - fee)) for fee, mass in masses)
                    next_balances.update(key for _, _, key in edges)
                    self.transitions += len(edges)
                    options.append(_Arc(name, cost * unit, loss * unit, edges))
                layer[b] = tuple(options)
            self.states += len(layer)
            self.rows.append(layer)
            balances = next_balances

    def line(self, c, l):
        """Minimize c * cost + l * loss. Lexicographic tie break for both endpoints."""
        self.calls += 1
        child = {0: _ZERO}
        layers = [child]
        for layer in reversed(self.rows):
            current = {}
            for b, arcs in layer.items():
                best = None
                for k, arc in enumerate(arcs):
                    x = _apply(arc, child, k)
                    key = (c * x.cost + l * x.loss, x.loss, x.cost, x.reserve, k)
                    if best is None or key < best:
                        best, chosen = key, x
                current[b] = chosen
            layers.append(current)
            child = current
        return tuple(reversed(layers))

    def policy(self, lines):
        tables = tuple(
            MappingProxyType(
                {b: (arcs[line[b].choice].name, line[b].reserve) for b, arcs in layer.items()}
            )
            for layer, line in zip(self.rows, lines[:-1], strict=True)
        )
        p = lines[0][self.root]
        return Policy(F(p.cost, self.unit), F(p.loss, self.unit), self.grids, tables)

    def pure(self, x, y, target):
        """Try each stage cut in both directions and each one-cell change of y."""
        root = self.root
        a, b = x[0][root], y[0][root]
        best = (b.cost, b.loss)
        patch = None
        for forward, backward, start in ((x, y, a), (y, x, b)):
            freq = {root: 1}
            for t, layer in enumerate(self.rows):
                # Prefix masses use the product of stage scales strictly before t.
                cost, loss = start.cost, start.loss
                later = {}
                for r, mass in freq.items():
                    prev = forward[t][r]
                    nxt = backward[t][r]
                    cost += mass * (nxt.cost - prev.cost)
                    loss += mass * (nxt.loss - prev.loss)
                    for _, p, r2 in layer[r][prev.choice].edges:
                        if p:
                            later[r2] = later.get(r2, 0) + p * mass
                    if forward is y:
                        for k, arc in enumerate(layer[r]):
                            if k == prev.choice:
                                continue
                            alt = _apply(arc, y[t + 1], k)
                            updated = (
                                b.cost + mass * (alt.cost - prev.cost),
                                b.loss + mass * (alt.loss - prev.loss),
                            )
                            if updated[1] <= target and updated < best:
                                best = updated
                                patch = (y, y, t, r, k)
                if loss <= target and (cost, loss) < best:
                    best = (cost, loss)
                    patch = (forward, backward, t, None, None)
                freq = later
        if patch is None:
            return y
        forward, backward, t, r, k = patch
        lines = list(backward)
        # Reprice path maxima too, including all incoming zero-mass edges.
        for i in range(t, -1, -1):
            lines[i] = {}
            for key, arcs in self.rows[i].items():
                j = forward[i][key].choice if i < t else backward[i][key].choice
                if i == t and key == r:
                    j = k
                lines[i][key] = _apply(arcs[j], lines[i + 1], j)
        assert lines[0][root][:2] == best
        return tuple(lines)


def solve(
    stages: tuple[tuple[Option, ...], ...],
    cap: int,
    epsilon: F,
    *,
    randomize: bool,
    limit: int | None = None,
) -> Decision:
    """One loss allowance for the entire trajectory, checked at the root.

    limit counts extra supporting prices beyond both endpoints. With no lottery,
    return the convex lower bound and a verified pure incumbent; gaps are explicit.
    """
    _natural(cap)
    epsilon = _exact(epsilon)
    if limit is not None:
        _natural(limit)
    if type(randomize) is not bool or type(stages) is not tuple:
        raise TypeError("supply a tuple of stages and an explicit randomization flag")
    for options in stages:
        if type(options) is not tuple or any(type(op) is not Option for op in options):
            raise TypeError("each stage is a tuple of options")
        if len({op.name for op in options}) != len(options):
            raise ValueError("duplicate local option name")
    if any(not options for options in stages):
        return Decision("HARD_INFEASIBLE", None, None, (), None, None, None, 0, 0, 0)
    compiled = tuple(map(_compile, stages))
    grids = _grids(compiled)
    minimum = grids[0].floor
    if minimum > cap:
        return Decision("HARD_INFEASIBLE", None, None, (), None, None, minimum, 0, 0, 0)
    p = _Problem(compiled, grids, cap)
    target = epsilon * p.unit
    x = p.line(1, 0)
    y = p.line(0, 1)
    minimum_loss = F(y[0][p.root].loss, p.unit)

    def issue(lower, parts):
        if not parts:
            return Decision(
                "PROMISE_CONFLICT",
                None,
                None,
                (),
                None,
                minimum_loss,
                minimum,
                p.states,
                p.transitions,
                p.calls,
            )
        upper = sum(w * z.cost for w, z in parts)
        loss = sum(w * z.loss for w, z in parts)
        assert lower <= upper and loss <= epsilon and sum(w for w, z in parts) == 1
        return Decision(
            "OPTIMAL" if lower == upper else "FEASIBLE",
            lower,
            upper,
            parts,
            loss,
            minimum_loss,
            minimum,
            p.states,
            p.transitions,
            p.calls,
        )

    if minimum_loss > epsilon:
        return issue(None, ())
    a, b = x[0][p.root], y[0][p.root]
    lower = F(a.cost, p.unit)
    if a.loss <= target:
        return issue(lower, ((F(1), p.policy(x)),))
    if b.loss == target:
        return issue(F(b.cost, p.unit), ((F(1), p.policy(y)),))
    incumbent = None if randomize else p.pure(x, y, target)
    while limit is None or p.calls - 2 < limit:
        dc, dl = b.cost - a.cost, a.loss - b.loss
        g = gcd(dc, dl)
        c, l = dl // g, dc // g
        z = p.line(c, l)
        m = z[0][p.root]
        value = c * m.cost + l * m.loss
        lower = max(lower, (value - l * target) / (c * p.unit))
        if value == c * a.cost + l * a.loss:
            break
        assert b.loss < m.loss < a.loss
        if m.loss == target:
            return issue(lower, ((F(1), p.policy(z)),))
        if m.loss > target:
            a, x = m, z
        else:
            b, y = m, z
        if incumbent is not None:
            trial = p.pure(x, y, target)
            if trial[0][p.root] < incumbent[0][p.root]:
                incumbent = trial
    if incumbent is not None:
        return issue(lower, ((F(1), p.policy(incumbent)),))
    weight = (target - b.loss) / (a.loss - b.loss)
    return issue(lower, ((weight, p.policy(x)), (1 - weight, p.policy(y))))
