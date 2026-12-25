"""Exact rational bounds for a visible, acyclic action graph (children precede parents)."""

from dataclasses import dataclass
from fractions import Fraction as Q


def scalar(x):
    if type(x) not in (Q, int):
        raise TypeError("expected a rational")
    return Q(x)


def span(lo, hi):
    if scalar(lo) > scalar(hi):
        raise ValueError("inverted interval")


def local_gap(scores, errors, choice, omitted_upper=None):
    """Contrast true optimal Q with scores. errors = [lower,upper] on true Q minus score."""
    if len(errors) != len(scores) or type(choice) is not int or not 0 <= choice < len(scores):
        raise ValueError("bad menu")
    for x, (lo, hi) in zip(scores, errors, strict=True):
        scalar(x)
        span(lo, hi)
    chosen_lower = scores[choice] + errors[choice][0]
    others = [x + errors[i][1] for i, x in enumerate(scores) if i != choice]
    if omitted_upper is not None:
        others.append(scalar(omitted_upper))
    return max([Q(0)] + [x - chosen_lower for x in others])


def extreme(values, p, radius, *, high):
    """LP over the simplex with total variation at most radius. Return objective and witness."""
    radius = scalar(radius)
    if not 0 <= radius <= 1 or not values or len(values) != len(p) or type(high) is not bool:
        raise ValueError("bad uncertainty set")
    v = tuple(map(scalar, values))
    x = list(map(scalar, p))
    if sum(x) != 1 or min(x) < 0:
        raise ValueError("not a probability vector")
    order = sorted(range(len(v)), key=v.__getitem__, reverse=not high)
    target = order[-1]
    left = min(radius, 1 - x[target])
    for src in order[:-1]:
        if not left or v[src] == v[target]:
            break
        take = min(left, x[src])
        x[src] -= take
        x[target] += take
        left -= take
    return sum(y * z for y, z in zip(x, v, strict=True)), tuple(x)


@dataclass(frozen=True)
class Arc:
    # Payoffs and probabilities use the same observation alphabet.
    # None marks a terminal transition. Immediate payoffs need not be public.
    next_nodes: tuple[int | None, ...]
    p: tuple[Q, ...]
    tv: Q
    low: tuple[Q, ...]
    high: tuple[Q, ...]


@dataclass(frozen=True)
class Gap:
    optimistic: Q
    conservative: Q
    regret: Q


def check(a, i):
    n = len(a.next_nodes)
    if n == 0 or n != len(a.low) or n != len(a.high) or n != len(a.p):
        raise ValueError("observation row mismatch")
    for x, y, s in zip(a.low, a.high, a.next_nodes, strict=True):
        span(x, y)
        if s is not None and (type(s) is not int or not 0 <= s < i):
            raise ValueError("children must precede parents")
    if not 0 <= scalar(a.tv) <= 1 or min(map(scalar, a.p)) < 0 or sum(a.p) != 1:
        raise ValueError("bad uncertainty row")


def compare(rows, policy):
    """Paired robust regret. Exact for rectangular full-history trees, otherwise a bound.

    Each menu contains only legal, finishable full wave choices. A hidden outcome
    must be integrated into a conditional reward, never used as a child index.
    """
    if not rows or len(rows) != len(policy):
        raise ValueError("missing policy")
    computed = []
    for i, (options, j) in enumerate(zip(rows, policy, strict=True)):
        if type(j) is not int or not 0 <= j < len(options):
            raise ValueError("illegal choice")
        for a in options:
            check(a, i)
        ub = []
        for a in options:
            optimistic = [
                x + (computed[k].optimistic if k is not None else 0)
                for x, k in zip(a.high, a.next_nodes, strict=True)
            ]
            ub.append(extreme(optimistic, a.p, a.tv, high=True)[0])
        a = options[j]
        incumbent = [
            x + (computed[k].conservative if k is not None else 0)
            for x, k in zip(a.low, a.next_nodes, strict=True)
        ]
        lb = extreme(incumbent, a.p, a.tv, high=False)[0]
        shared = [computed[k].regret if k is not None else 0 for k in a.next_nodes]
        defer = extreme(shared, a.p, a.tv, high=True)[0]
        regret = max([defer] + [x - lb for t, x in enumerate(ub) if t != j])
        assert 0 <= regret <= max(ub) - lb
        computed.append(Gap(max(ub), lb, regret))
    return tuple(computed)


def stop_reserve(arcs, loss_upper):
    """Bound expected signed loss over stopping times just before each switch.

    loss_upper[i] is for incumbent minus replacement in the same world, measured
    on the whole continuation before any subsequent optimization. Ancillary arc
    payoffs are unused. Exact for a fixed true kernel and exact losses. Empty or unknown support is never interpreted as zero.
    """
    if not arcs or len(arcs) != len(loss_upper):
        raise ValueError("missing loss row")
    need = []
    for i, (a, loss) in enumerate(zip(arcs, loss_upper, strict=True)):
        check(a, i)
        next_credit = [need[k] if k is not None else 0 for k in a.next_nodes]
        future = extreme(next_credit, a.p, a.tv, high=True)[0]
        need.append(max(Q(0), scalar(loss) + future))
    return tuple(need)


@dataclass(frozen=True)
class Result:
    status: str
    eligible: tuple[int, ...]
    possible: tuple[int, ...]
    winner: int | None = None
    gap: Q | None = None


def qualify(values, slacks):
    """Each row is a full policy. Slacks are quality/protection intervals per constraint.

    Values have higher-is-better orientation, e.g. minus all-in expenditure.
    The caller filters hard eligibility, including non-probabilistic support.
    """
    if len(values) != len(slacks):
        raise ValueError("missing constraint or objective")
    inside, outside = [], []
    for i, ((lo, hi), row) in enumerate(zip(values, slacks, strict=True)):
        span(lo, hi)
        if len(row) != len(slacks[0]):
            raise ValueError("different constraints per policy")
        for l, h in row:
            span(l, h)
        if all(l >= 0 for l, _ in row):
            inside.append(i)
        if all(h >= 0 for _, h in row):
            outside.append(i)
    inner, outer = tuple(inside), tuple(outside)
    if not outer:
        return Result("EMPTY_IN_MENU", inner, outer)
    if not inner:
        return Result("UNRESOLVED", inner, outer)
    j = max(inner, key=lambda k: values[k][0])
    gap = max([Q(0)] + [values[k][1] - values[j][0] for k in outer if k != j])
    return Result("CERTIFIED_IN_MENU", inner, outer, j, gap)
