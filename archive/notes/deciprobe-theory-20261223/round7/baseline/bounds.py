"""T151–T154. Rational outer bounds and implementable baseline templates.

Inputs are *hypotheses* and certified lower tariffs, not dispatches or realized
observations. No plan can use a latent value. See README.md for assumptions.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappop, heappush
from typing import NamedTuple


def _num(x):
    if type(x) not in (int, F) or x < 0:
        raise ValueError("expected nonnegative int or Fraction")
    return F(x)


def _prob(x):
    q = _num(x)
    if q > 1:
        raise ValueError("expected probability")
    return q


def _size(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected nonnegative int")
    return x


def _ids(values, n):
    values = tuple(values)
    if any(_size(i) >= n for i in values) or len(set(values)) != len(values):
        raise ValueError("expected distinct ids in range")
    return values


@dataclass(frozen=True)
class BudgetRow:
    """One independent necessary inequality on the set of touched blocks."""

    cap: F
    charges: tuple[F, ...]

    def __post_init__(self):
        object.__setattr__(self, "cap", _num(self.cap))
        object.__setattr__(self, "charges", tuple(map(_num, self.charges)))


def check_bill(touched, direct, bill, initial, reference):
    """Sufficient price test on ONE public wave. Check all possible waves externally.

    touched includes direct. direct lists all reference attempts on the wave,
    including reference on previously touched identities.
    """
    initial, reference = tuple(map(_num, initial)), tuple(map(_num, reference))
    if len(initial) != len(reference):
        raise ValueError("different dimensions")
    new = set(_ids(touched, len(initial)))
    ref = set(_ids(direct, len(initial)))
    if not ref <= new:
        raise ValueError("direct outside touched")
    return sum(reference[i] if i in ref else initial[i] for i in new) <= _num(bill)


def prefix_caps(order, budgets):
    """T152. Upper bound on the number visited in each prefix of a permutation."""
    order = tuple(order)
    n = len(order)
    _ids(order, n)
    caps = list(range(1, n + 1))
    for row in budgets:
        if len(row.charges) != n:
            raise ValueError("wrong number of blocks")
        kept = []
        cost = F(0)
        for j, i in enumerate(order):
            fee = row.charges[i]
            heappush(kept, -fee)
            cost += fee
            if cost > row.cap:
                cost += heappop(kept)
            caps[j] = min(caps[j], len(kept))
    return tuple(caps)


def _blocks(raw):
    clean = []
    for block in raw:
        atoms = tuple((_prob(w), tuple(map(_num, scores))) for w, scores in block)
        if sum(w for w, _ in atoms) != 1:
            raise ValueError("a block needs a probability distribution")
        clean.append(atoms)
    return tuple(clean)


def _tail(block, cutoff, width):
    # Pr(count >= j), j=1,...,width
    mass = [F(0)] * (width + 1)
    for w, scores in block:
        mass[min(width, sum(x >= cutoff for x in scores))] += w
    for i in range(width - 1, 0, -1):
        mass[i] += mass[i + 1]
    return tuple(mass[1:])


def _capped_mean(tails, k):
    # Only the shortfall needs a distribution. O(k * sum of effective widths).
    if not k:
        return F(0)
    mass = [F(1)] + [F(0)] * (k - 1)
    for tail in tails:
        probs = tuple(x - y for x, y in zip((F(1), *tail), (*tail, F(0)), strict=True))
        updated = [F(0)] * k
        for i, x in enumerate(mass):
            if x:
                for j, y in enumerate(probs[: k - i]):
                    if y:
                        updated[i + j] += x * y
        mass = updated
    return k - sum((k - i) * x for i, x in enumerate(mass))


class Layer(NamedTuple):
    cutoff: F
    contribution: F
    order: tuple[int, ...]
    ranks: tuple[int, ...]
    raised: int


def envelope(blocks, budgets, k, *, fixed=None):
    """T151–152. Expected shifted gain bound, or exact local-plan value.

    Each block lists (probability, tuple of nonnegative posterior scores).
    Supply local posteriors of a feasible baseline for fixed=selected_ids,
    and full-observation upper envelopes otherwise. No feasibility claim here.
    """
    blocks, budgets = _blocks(blocks), tuple(budgets)
    n = len(blocks)
    widths = [max(len(v) for _, v in b) for b in blocks]
    k = min(_size(k), sum(widths))
    if not k:
        return F(0), ()
    if fixed is not None:
        if budgets:
            raise ValueError("check feasibility separately before valuing a fixed plan")
        fixed = _ids(fixed, n)
    width = min(k, max(widths))
    levels = sorted({v for block in blocks for _, values in block for v in values if v})
    layers = []
    previous = F(0)
    for cutoff in levels:
        tails = [_tail(b, cutoff, width) for b in blocks]
        raised = 0
        if fixed is not None:
            order = fixed
            ranks = tuple(range(1, len(order) + 1))
            chosen = [tails[i] for i in order]
        else:
            order = tuple(sorted(range(n), key=lambda i: (-sum(tails[i]), i)))
            ranks = prefix_caps(order, budgets)
            chosen = []
            above = (F(0),) * width
            for j in reversed(range(n)):
                own = tails[order[j]]
                above = tuple(max(a, b) for a, b in zip(above, own, strict=True))
                if ranks[j] > (ranks[j - 1] if j else 0):
                    chosen.append(above)
                    raised += int(above != own)
        value = (cutoff - previous) * _capped_mean(chosen, k)
        layers.append(Layer(cutoff, value, order, ranks, raised))
        previous = cutoff
    return sum((x.contribution for x in layers), F(0)), tuple(layers)


def _add_hit(mass, p):
    for i in reversed(range(1, len(mass))):
        mass[i] += p * (mass[i - 1] - mass[i])
    mass[0] *= 1 - p


class Cascade(NamedTuple):
    order: tuple[int, ...]
    optimistic: tuple[int, ...]
    reachable: tuple[int, ...]
    upper: F
    perfect: F
    fixed_high: F
    noise_bound: F | None
    max_shortfall: int


def cascade(probabilities, k, budget, low, high, *, errors=None):
    """T153. Common lower tariff; 'perfect' and 'fixed_high' require attainable fees.

    errors[i] bounds Pr(low trigger differs from truth) at the original id i.
    """
    p = tuple(map(_prob, probabilities))
    B, L, H = map(_num, (budget, low, high))
    if not 0 < L <= H:
        raise ValueError("require 0 < L <= H")
    n = len(p)
    k = min(_size(k), n, B // H)
    order = tuple(sorted(range(n), key=lambda i: -p[i]))
    if errors is not None:
        errors = tuple(map(_prob, errors))
        if len(errors) != n:
            raise ValueError("missing trigger errors")
    targets = {}
    upper, lower = [], []
    if not k:
        return Cascade(order, (), (), F(0), F(0), F(0), F(0) if errors is not None else None, 0)
    for s in range(1, k + 1):
        m = (B - s * H) // L
        upper.append(min(n, m + s))
        lower.append(min(n, m + 1))
        for mode, item in enumerate((upper, lower)):
            targets.setdefault(item[-1], []).append((mode, s))
    q = min(n, B // H)
    values = [F(0), F(0)]
    mass = [F(1)] + [F(0)] * (k - 1)
    noise = F(0)
    fixed = F(0)
    for j, i in enumerate(order[: upper[0]], 1):
        if errors is not None:
            noise += errors[i] * sum(
                (k - a) * v for a, v in enumerate(mass) if j * L + (a + 1) * H <= B
            )
        _add_hit(mass, p[i])
        if j == q:
            fixed = k - sum((k - a) * v for a, v in enumerate(mass))
        if j in targets:
            survival = [F(1)]
            for x in mass:
                survival.append(survival[-1] - x)
            for mode, s in targets[j]:
                values[mode] += survival[s]
    rounded = -(-((k - 1) * L) // (H + L))
    return Cascade(
        order,
        tuple(upper),
        tuple(lower),
        values[0],
        values[1],
        fixed,
        min(noise, values[1]) if errors is not None else None,
        rounded,
    )


@dataclass(frozen=True)
class Item:
    """Reference positive probability; reference and other first-touch price floors."""

    p: F
    high: F
    low: F
    required: bool = False

    def __post_init__(self):
        object.__setattr__(self, "p", _prob(self.p))
        object.__setattr__(self, "high", _num(self.high))
        object.__setattr__(self, "low", _num(self.low))
        if type(self.required) is not bool:
            raise ValueError("required must be boolean")

    @property
    def base(self):
        return min(self.low, self.high) if self.required else F(0)

    @property
    def screen(self):
        return self.low + self.p * self.high < self.high

    @property
    def rate(self):
        if self.p == 0:
            raise ValueError("zero-rate items have no eligible positive")
        return min((self.low - self.base) / self.p + self.high, (self.high - self.base) / self.p)


class Knot(NamedTuple):
    hits: F
    cost: F
    reserve: F


class Mix(NamedTuple):
    lower_cost: F
    prefix: int
    other: int
    probability_other: F


@dataclass(frozen=True)
class Frontier:
    order: tuple[int, ...]
    knots: tuple[Knot, ...]

    def need(self, target):
        """Outer lower bound and mathematical interpolation; does not certify dispatch."""
        target = _num(target)
        prev = self.knots[0]
        for j, t in enumerate(self.knots):
            if target == t.hits:
                return Mix(t.cost, j, j, F(0))
            if target < t.hits:
                w = (target - prev.hits) / (t.hits - prev.hits)
                return Mix(prev.cost + w * (t.cost - prev.cost), j - 1, j, w)
            prev = t
        return None


def frontier(items, k):
    """T154. Lower hull on expected fee at a prescribed expected hit count.

    The reserve is for unit-at-a-time perfect screens at the exact certified
    tariffs with no other obligations. It permits all truth assignments.
    """
    items = tuple(items)
    if any(type(x) is not Item for x in items):
        raise ValueError("expected Item objects")
    k = min(_size(k), len(items))
    base = sum((x.base for x in items), F(0))
    if not k:
        return Frontier((), (Knot(F(0), base, base),))
    order = sorted((i for i, x in enumerate(items) if x.p), key=lambda i: items[i].rate)
    mass = [F(1)] + [F(0)] * (k - 1)
    extras = []
    sums = hits = F(0)
    paid = cost = reserve = base
    knots = [Knot(hits, cost, reserve)]
    for i in order:
        x = items[i]
        chance = sum(mass)
        inc = x.p * chance
        hits += inc
        cost += x.rate * inc
        first, extra = (x.low, x.high) if x.screen else (x.high, F(0))
        paid += first - x.base
        reserve = max(reserve, paid + sums + extra)
        heappush(extras, extra)
        sums += extra
        if len(extras) > k - 1:
            sums -= heappop(extras)
        knots.append(Knot(hits, cost, reserve))
        _add_hit(mass, x.p)
    return Frontier(tuple(order), tuple(knots))


def screen_value(items, k, selected, triggered):
    """T154. Public prefix with noisy triggers and one reference-only quota.

    triggered[i] gives Pr(screen fires), Pr(screen fires AND truth is positive).
    Triggers and truths are independent between items, not within an item.
    Returns expectation and a conservative reserve including false triggers.
    """
    items = tuple(items)
    if any(type(x) is not Item for x in items):
        raise ValueError("expected Item objects")
    pairs = tuple(triggered)
    selected = _ids(selected, len(items))
    if len(pairs) != len(items):
        raise ValueError("missing joint statistics")
    k = min(_size(k), len(selected))
    hits = F(0)
    cost = reserve = sum((x.base for x in items), F(0))
    mass = [F(1)] + [F(0)] * (k - 1)
    if k:
        for i in selected:
            item = items[i]
            gate, pp = map(_prob, pairs[i])
            if pp > min(gate, item.p) or pp < item.p + gate - 1:
                raise ValueError("impossible joint statistics")
            if item.screen:
                first, extra, p, trigger = item.low, item.high, pp, gate
            else:
                first, extra, p, trigger = item.high, F(0), item.p, F(0)
            alive = sum(mass)
            hits += alive * p
            cost += alive * (first - item.base + extra * trigger)
            reserve += first - item.base + extra
            _add_hit(mass, p)
    return Knot(hits, cost, reserve)
