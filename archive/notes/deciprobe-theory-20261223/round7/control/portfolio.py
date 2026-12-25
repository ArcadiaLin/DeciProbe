"""Template portfolios for paid feedback. Inputs are legal conditional values, never raw futures."""

from dataclasses import dataclass
from fractions import Fraction as Q


def rational(x):
    if type(x) not in (Q, int):
        raise TypeError("use integer or Fraction")
    return Q(x)


def matrix(weights, rows):
    w = tuple(map(rational, weights))
    table = tuple(tuple(map(rational, row)) for row in rows)
    if not w or min(w) < 0 or sum(w) != 1:
        raise ValueError("supply the law of paid observations")
    if not table or any(len(row) != len(w) for row in table):
        raise ValueError("row 0 is the feasible fallback")
    return w, table


def count(k):
    if type(k) is not int or k < 0:
        raise ValueError("need nonnegative integer")
    return k


@dataclass(frozen=True)
class Portfolio:
    value: Q
    upper: Q
    installed: tuple[int, ...]
    dispatch: tuple[int, ...]


def greedy(weights, rows, limit):
    """Row 0 is free. An unavailable route is assigned the fallback value."""
    w, v = matrix(weights, rows)
    n, m = len(w), len(v)
    left = set(range(1, m))
    k = min(count(limit), m - 1)
    chosen = []
    owner = [0] * n
    upper = None
    for step in range(k + 1):
        best = tuple(v[j][i] for i, j in enumerate(owner))
        value = sum(p * x for p, x in zip(w, best, strict=True))
        margins = {j: sum(w[i] * max(0, v[j][i] - best[i]) for i in range(n)) for j in left}
        bound = value + sum(sorted(margins.values(), reverse=True)[:k])
        upper = bound if upper is None else min(bound, upper)
        if step == k or not margins or not max(margins.values()):
            return Portfolio(value, upper, tuple(chosen), tuple(owner))
        j = min(left, key=lambda t: (-margins[t], t))
        chosen.append(j)
        left.remove(j)
        for i in range(n):
            if v[j][i] > best[i]:
                owner[i] = j
    raise AssertionError("unreachable")


def affine(weights, beliefs, lines, limit):
    """Exact portfolio with binary latent state and a common residual environment.

    lines[j] contains conditional payoffs at latent 0, 1. Uses a running
    maximum per optional template, never enumerates template subsets.
    """
    w = tuple(map(rational, weights))
    q = tuple(map(rational, beliefs))
    if len(w) != len(q) or not all(0 <= z <= 1 for z in q):
        raise ValueError("need one binary posterior per observation")
    values = [tuple((1 - z) * rational(a) + z * rational(b) for z in q) for a, b in lines]
    w, v = matrix(w, values)
    m, n = len(v), len(w)
    k = min(count(limit), m - 1, n)
    order = sorted(range(n), key=q.__getitem__)
    base = sum(w[i] * v[0][i] for i in order)
    dp = [Q(0)] * (n + 1)
    trail = []
    for _ in range(k):
        running = [Q(0)] * m
        prefix = [Q(0)] * m
        starts = [0] * m
        prev, dp = dp, [Q(0)] * (n + 1)
        pred = [(0, 0)] * (n + 1)
        for s, i in enumerate(order, 1):
            for j in range(1, m):
                candidate = prev[s - 1] - prefix[j]
                if candidate > running[j]:
                    running[j], starts[j] = candidate, s - 1
                prefix[j] += w[i] * max(0, v[j][i] - v[0][i])
                gain = running[j] + prefix[j]
                if gain > dp[s]:
                    dp[s] = gain
                    pred[s] = (starts[j], j)
        trail.append(pred)
    installed, owner = set(), [0] * n
    s = n
    for pred in reversed(trail):
        start, j = pred[s]
        for i in order[start:s]:
            if v[j][i] > v[0][i]:
                owner[i] = j
                installed.add(j)
        s = start
    total = base + dp[n]
    assert sum(w[i] * v[j][i] for i, j in enumerate(owner)) == total
    assert len(installed) <= k
    return Portfolio(total, total, tuple(sorted(installed)), tuple(owner))
