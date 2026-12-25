"""T114. Exact additive path menus with a pathwise reserve and a root loss promise."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as F
from operator import attrgetter


def _natural(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer")
    return x


def _exact(x):
    if type(x) not in (int, F) or x < 0:
        raise ValueError("expected a nonnegative integer or Fraction")
    return F(x)


@dataclass(frozen=True, slots=True)
class Edge:
    start: int
    end: int
    tag: str
    hold: int
    cost: F
    loss: F

    def __post_init__(self):
        if _natural(self.start) >= _natural(self.end):
            raise ValueError("edge must advance")
        if type(self.tag) is not str or not self.tag.strip():
            raise ValueError("name the edge")
        if _exact(self.cost) > _natural(self.hold):
            raise ValueError("expected cost exceeds reserve")
        object.__setattr__(self, "cost", F(self.cost))
        object.__setattr__(self, "loss", _exact(self.loss))


@dataclass(frozen=True, slots=True)
class Answer:
    status: str
    lower: F | None
    upper: F | None
    loss: F | None
    parts: tuple[tuple[F, tuple[Edge, ...]], ...]
    generated: int


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class _Label:
    hold: int
    cost: F
    loss: F
    previous: "_Label | None"
    edge: Edge | None

    def add(self, e):
        return _Label(self.hold + e.hold, self.cost + e.cost, self.loss + e.loss, self, e)

    def path(self):
        edges = []
        p = self
        while p.edge is not None:
            edges.append(p.edge)
            p = p.previous
        return tuple(reversed(edges))


_ROOT = _Label(0, F(), F(), None, None)
_CHEAP = attrgetter("cost", "loss", "hold")
_SAFE = attrgetter("loss", "cost", "hold")
_LIGHT = attrgetter("hold", "loss", "cost")


def _trim(n, edges, budget):
    """Keep precisely the edges on at least one affordable path."""
    tags, dag = set(), {}
    for e in edges:
        if type(e) is not Edge or e.end > n or e.tag in tags:
            raise ValueError("expected edges in range, each with a distinct tag")
        tags.add(e.tag)
        dag.setdefault(e.start, []).append(e)
    starts = sorted(dag)
    infinity = budget + 1
    suffix = {n: 0}
    for i in reversed(starts):
        suffix[i] = min(e.hold + suffix.get(e.end, infinity) for e in dag[i])
    if suffix.get(0, infinity) > budget:
        return None
    prefix, kept = {0: 0}, {}
    for i in starts:
        if i not in prefix:
            continue
        for e in sorted(dag[i], key=attrgetter("tag")):
            h = prefix[i] + e.hold
            if h + suffix.get(e.end, infinity) <= budget:
                kept.setdefault(i, []).append(e)
                prefix[e.end] = min(h, prefix.get(e.end, infinity))
    return kept, suffix


def _shortest(dag, n, key, *, zero=False):
    """One additive lexicographic shortest path, without a total reserve filter."""
    table = {0: _ROOT}
    for i, edges in dag.items():
        p = table.pop(i, None)
        if p is None:
            continue
        for e in edges:
            if zero and e.loss:
                continue
            q = p.add(e)
            if e.end not in table or key(q) < key(table[e.end]):
                table[e.end] = q
    return table.get(n)


def _seeds(dag, n, budget, eps):
    """A constant number of scalar DAG scans, independent of the frontier limit."""
    light = _shortest(dag, n, _LIGHT)
    cheap = _shortest(dag, n, _CHEAP)
    safe = _shortest(dag, n, _SAFE)
    if safe.loss > eps:
        return None
    if cheap.hold <= budget and cheap.loss <= eps:
        return cheap.cost, [cheap]
    if safe.loss == eps and safe.hold <= budget:
        return safe.cost, [safe]
    clean = _shortest(dag, n, _LIGHT, zero=True)
    seeds = [p for p in (light, cheap, safe, clean) if p is not None and p.hold <= budget]
    # One loss price followed, if needed, by a reserve price. Only lower
    # bounds use over-budget paths. Any added witness must itself fit.
    lam = (safe.cost - cheap.cost) / (cheap.loss - safe.loss) if cheap.loss > eps else F()

    def price(p):
        return p.cost + lam * p.loss

    x = _shortest(dag, n, lambda p: (price(p), p.hold, p.loss)) if lam else cheap
    low = max(cheap.cost, price(x) - lam * eps)
    if x.hold <= budget:
        seeds.append(x)
    else:
        y = min(seeds, key=price)
        mu = (price(y) - price(x)) / (x.hold - y.hold)

        def taxed(p):
            return price(p) + mu * p.hold

        z = _shortest(dag, n, lambda p: (taxed(p), p.hold, p.loss))
        low = max(low, taxed(z) - lam * eps - mu * budget)
        if z.hold <= budget:
            seeds.append(z)
    return low, seeds


def _front(labels):
    """Sorted reserve sweep. Fenwick prefix minima over compressed loss ranks."""
    if len(labels) < 2:
        return labels
    losses = sorted(p.loss for p in labels)
    tree = [None] * (len(losses) + 1)
    out = []
    for p in sorted(labels, key=_LIGHT):
        k = rank = bisect_left(losses, p.loss) + 1
        while k:
            if tree[k] is not None and tree[k] <= p.cost:
                break
            k -= k & -k
        if k:
            continue
        out.append(p)
        k = rank
        while k < len(tree):
            if tree[k] is None or p.cost < tree[k]:
                tree[k] = p.cost
            k += k & -k
    return out


def _search(dag, suffix, n, budget, limit, pure_cap):
    pending = {0: [_ROOT]}
    generated = 0
    for i, edges in dag.items():
        for p in _front(pending.pop(i, [])):
            for e in edges:
                if generated == limit:
                    return pending.get(n, []), generated, False
                generated += 1
                if pure_cap is not None and p.loss + e.loss > pure_cap:
                    continue
                if p.hold + e.hold + suffix[e.end] <= budget:
                    pending.setdefault(e.end, []).append(p.add(e))
    return pending.get(n, []), generated, True


def _select(paths, eps, randomize):
    """Choose at most two complete paths. A pure optimum may be unsupported."""
    if not randomize:
        best = min((p for p in paths if p.loss <= eps), key=_CHEAP, default=None)
        return () if best is None else ((F(1), best),)
    hull = []
    for p in sorted(paths, key=_SAFE):
        if hull and (p.loss == hull[-1].loss or p.cost >= hull[-1].cost):
            continue
        while len(hull) > 1:
            a, b = hull[-2:]
            if (b.cost - a.cost) * (p.loss - b.loss) < (p.cost - b.cost) * (b.loss - a.loss):
                break
            hull.pop()
        hull.append(p)
    if not hull or hull[0].loss > eps:
        return ()
    a = hull[0]
    for b in hull[1:]:
        if b.loss > eps:
            if eps == a.loss:
                break
            w = (eps - a.loss) / (b.loss - a.loss)
            return ((1 - w, a), (w, b))
        a = b
    return ((F(1), a),)


def solve(n, edges, budget, epsilon, *, randomize: bool, limit: int | None = None) -> Answer:
    """Select a path or private root lottery. Only frontier attempts count toward limit."""
    _natural(n)
    _natural(budget)
    eps = _exact(epsilon)
    if type(randomize) is not bool:
        raise ValueError("declare permission for a private root draw")
    if limit is not None:
        _natural(limit)
    graph = _trim(n, edges, budget)
    if graph is None:
        return Answer("HARD_INFEASIBLE", None, None, None, (), 0)
    dag, suffix = graph
    start = _seeds(dag, n, budget, eps)
    if start is None:
        return Answer("PROMISE_CONFLICT", None, None, None, (), 0)
    low, seeds = start
    pick = _select(seeds, eps, randomize)
    generated = 0
    complete = False
    if limit != 0 and (not pick or sum(w * p.cost for w, p in pick) > low):
        paths, generated, complete = _search(
            dag, suffix, n, budget, limit, None if randomize else eps
        )
        pick = _select(paths + seeds, eps, randomize)
    if not pick:
        if complete:
            return Answer("PROMISE_CONFLICT", None, None, None, (), generated)
        return Answer("UNRESOLVED", low, None, None, (), generated)
    cost = sum(w * p.cost for w, p in pick)
    loss = sum(w * p.loss for w, p in pick)
    if low > cost or loss > eps:
        raise AssertionError("inconsistent path certificate")
    if complete:
        low = cost
    parts = tuple((w, p.path()) for w, p in pick)
    return Answer("OPTIMAL" if low == cost else "FEASIBLE", low, cost, loss, parts, generated)
