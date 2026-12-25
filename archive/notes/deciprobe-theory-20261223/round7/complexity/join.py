"""T144–T146. Fixed scans under independent endpoint bits and pairwise AND."""

from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from heapq import nlargest
from math import prod


def probability(x):
    if not (type(x) is int or isinstance(x, Fraction)) or not 0 <= x <= 1:
        raise ValueError("expected exact probability")
    return Fraction(x)


def limit(k, count):
    if k is None:
        return count
    if type(k) is not int or k < 0:
        raise ValueError("expected nonnegative integer quota or None")
    return min(k, count)


@dataclass(frozen=True)
class Forecast:
    """Conditional law of new confirmed hits, capped at the remaining quota."""

    pmf: tuple[Fraction, ...]
    expected_calls: Fraction
    evidence_probability: Fraction
    max_bag: int
    peak_states: int
    transitions: int

    @property
    def expected_hits(self):
        return sum((i * prob for i, prob in enumerate(self.pmf)), Fraction(0))


def forecast(left, right, edges, k, *, paid=(), width_limit=None):
    """Account for paid triples (l, r, bit) before predicting an ordered edge list.

    Pricing is one unit per direct S0. No low-tier observations or additional
    side information. A zero-probability history or infeasible width raises.
    """
    probs = tuple(map(probability, left)) + tuple(map(probability, right))
    if width_limit is not None and (type(width_limit) is not int or width_limit < 0):
        raise ValueError("expected nonnegative integer bag limit or None")
    todo = tuple(edges)
    cap = limit(k, len(todo))
    pairs, seen, last = [], set(), {}

    def add(i, j, y):
        if type(i) is not int or not 0 <= i < len(left):
            raise ValueError("unknown left index")
        if type(j) is not int or not 0 <= j < len(right):
            raise ValueError("unknown right index")
        if (i, j) in seen:
            raise ValueError("each reference key can only be used once")
        seen.add((i, j))
        u, v = i, len(left) + j
        last[u] = last[v] = len(pairs)
        pairs.append((u, v, y))

    for i, j, y in paid:
        if type(y) is not int or y not in (0, 1):
            raise ValueError("history must contain binary direct replies")
        add(i, j, y)
    for i, j in todo:
        add(i, j, None)

    # Common denominator is the product over all vertices introduced so far.
    table = {(0, 0): 1}
    active = ()
    denom, calls, width, states, steps = 1, 0, 0, 1, 0
    for e, (u, v, outcome) in enumerate(pairs):
        fresh = tuple(vertex for vertex in (u, v) if vertex not in active)
        bag = active + fresh
        width = max(width, len(bag))
        if width_limit is not None and width > width_limit:
            raise OverflowError("frontier bag exceeds planning limit")
        factors, scale = [1], 1
        for x in fresh:
            a, b = probs[x].as_integer_ratio()
            factors = [w * (b - a) for w in factors] + [w * a for w in factors]
            scale *= b
        denom *= scale
        if outcome is None:
            # Costs for the fixed order with stop on the K-th hit.
            calls += sum(mass for (_, c), mass in table.items() if c < cap)
        calls *= scale
        needed = (1 << bag.index(u)) | (1 << bag.index(v))
        remap = [(1 << i, x) for i, x in enumerate(bag) if last[x] > e]
        following = {}
        for (bits, c), mass in table.items():
            for mask, factor in enumerate(factors):
                steps += 1
                z = bits | (mask << len(active))
                hit = int(z & needed == needed)
                if not factor or (outcome is not None and outcome != hit):
                    continue
                nxt = sum(1 << i for i, (bit, _) in enumerate(remap) if z & bit)
                # Paid evidence was charged earlier and consumes no new quota.
                key = (nxt, min(cap, c + hit) if outcome is None else c)
                following[key] = following.get(key, 0) + mass * factor
        if not following:
            raise ValueError("paid evidence outside declared support")
        table = following
        active = tuple(x for _, x in remap)
        states = max(states, len(table))

    surviving = sum(table.values())
    pmf = tuple(Fraction(table.get((0, j), 0), surviving) for j in range(cap + 1))
    return Forecast(
        pmf, Fraction(calls, surviving), Fraction(surviving, denom), width, states, steps
    )


def independent_cap(probs, k):
    """Exact expected min(k, count) for independent Bernoulli variables."""
    probs = tuple(map(probability, probs))
    cap = limit(k, len(probs))
    mass = [1] + [0] * cap
    denominator = 1
    for p in probs:
        a, b = p.as_integer_ratio()
        daughter = [0] * (cap + 1)
        for i, w in enumerate(mass):
            daughter[i] += w * (b - a)
            daughter[min(cap, i + 1)] += w * a
        mass = daughter
        denominator *= b
    return Fraction(sum(i * w for i, w in enumerate(mass)), denominator)


def _marginals(left, right, edges):
    marginal = {}
    for u, v in edges:
        if (
            type(u) is not int
            or type(v) is not int
            or not 0 <= u < len(left)
            or not 0 <= v < len(right)
            or (u, v) in marginal
        ):
            raise ValueError("invalid or repeated edge")
        marginal[u, v] = left[u] * right[v]
    return marginal


def _matching_top(marginal, top):
    """Find a matching of the top multiset, including other boundary ties."""
    threshold = marginal[top[-1]]
    forced = tuple(e for e in top if marginal[e] > threshold)
    rows, cols = {i for i, _ in forced}, {j for _, j in forced}
    if len(rows) < len(forced) or len(cols) < len(forced):
        return None
    ties = {}
    for (i, j), value in marginal.items():
        if value == threshold and i not in rows and j not in cols:
            ties.setdefault(i, []).append(j)
    forward, reverse = {}, {}

    def augment():
        # An occupied row enters the queue only through its own matched column.
        pending = deque(i for i in ties if i not in forward)
        previous = {}
        while pending:
            i = pending.popleft()
            for j in ties[i]:
                if j in previous:
                    continue
                previous[j] = i
                if j in reverse:
                    pending.append(reverse[j])
                    continue
                while j is not None:
                    i = previous[j]
                    old = forward.get(i)
                    forward[i], reverse[j] = j, i
                    j = old
                return True
        return False

    for _ in range(len(top) - len(forced)):
        if not augment():
            return None
    return forced + tuple(forward.items())


def static_upper(left, right, edges, b, k, *, resolve_ties=True):
    """Unconditional upper bound on fixed lists, exact if the top edges are disjoint."""
    left, right = tuple(map(probability, left)), tuple(map(probability, right))
    if type(b) is not int or b < 0:
        raise ValueError("nonnegative scan capacity required")
    marginal = _marginals(left, right, edges)
    top = nlargest(b, marginal, key=marginal.get)
    matching = len({u for u, _ in top}) == len(top) == len({v for _, v in top})
    if resolve_ties and not matching and (alternate := _matching_top(marginal, top)):
        top, matching = alternate, True
    return independent_cap([marginal[e] for e in top], k), tuple(top), matching


@dataclass(frozen=True)
class SplitBound:
    lower: Fraction
    upper: Fraction
    segments: int
    max_bag: int


def split_bound(left, right, edges, k, *, width):
    """Fixed ex ante scan only. Bound truncated utility when the frontier is too wide."""
    if type(width) is not int or width < 2:
        raise ValueError("need room for the two endpoints of an edge")
    left, right = tuple(map(probability, left)), tuple(map(probability, right))
    marg = _marginals(left, right, edges)
    if not marg:
        limit(k, 0)
        return SplitBound(Fraction(0), Fraction(0), 0, 0)
    cap = limit(k, len(marg))
    base = (*left, *right)
    n = len(left)
    last = {x: pos for pos, (u, v) in enumerate(marg) for x in (u, n + v)}
    active, cut = set(), 0
    clone_l, clone_r, moved, retained = {}, {}, [], []
    copies = Counter()
    edge_loss = Fraction(0)
    for pos, ((u, v), pi) in enumerate(marg.items()):
        ends = {u, n + v}
        if len(active) + sum(x not in active for x in ends) > width:
            cut += 1
            active.clear()
        active.update(ends)
        for x in ends:
            if last[x] == pos:
                active.remove(x)
        # Each first copy of a vertex represents its original bit in the coupling.
        if (cut, u) not in clone_l:
            clone_l[cut, u] = len(clone_l)
            copies[u] += 1
        if (cut, v) not in clone_r:
            clone_r[cut, v] = len(clone_r)
            copies[n + v] += 1
        moved.append((clone_l[cut, u], clone_r[cut, v]))
        changed = [x for x in ends if copies[x] > 1]
        if not changed:
            retained.append((u, v))
        edge_loss += pi * (1 - prod(base[x] for x in changed))

    expanded = forecast(
        [left[i] for _, i in clone_l], [right[j] for _, j in clone_r], moved, cap, width_limit=width
    )
    upper = expanded.expected_hits
    if not cut or cap == len(marg):
        return SplitBound(upper, upper, cut + 1, expanded.max_bag)
    consistent = prod(base[x] ** r + (1 - base[x]) ** r for x, r in copies.items())
    lower = max(
        forecast(left, right, retained, cap, width_limit=width).expected_hits,
        upper - min(edge_loss, cap * (1 - consistent)),
        cap * sum(marg.values()) / len(marg),
    )
    return SplitBound(lower, upper, cut + 1, expanded.max_bag)
