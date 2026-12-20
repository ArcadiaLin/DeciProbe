"""Partition plan frontier and execution-budget shadow price λ (§3.3).

Each selection unit (a bucket's remaining work, or one independently schedulable re-check)
contributes its non-dominated (cost, gain) plans plus the zero "defer" plan. The fractional
relaxation is solved by taking each unit's upper concave hull and spending budget along hull
increments in decreasing slope; λ is the first positive slope that cannot be fully paid (0 if
every positive increment is affordable). Under LIMIT K the gains of all increments are
re-evaluated jointly with a pseudo top-K multiset so that shared slots are not counted twice
(lazy greedy). In utility-floor mode the same greedy stops when the required gain is reached.
"""

from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import dataclass, field
from math import inf

import numpy as np

from .quota import MassIndex, independent_topk
from .utility import topk_sum_with_pseudo


@dataclass(frozen=True)
class PlanPoint:
    unit: str
    name: str
    G: float
    C: float
    tier: str | None = None
    structure: str = "S0"
    admits: tuple[tuple[float, float], ...] = ()  # expected new eligible gains (value, count)
    G_other: float = 0.0  # losses outside the slot competition, or exhaustive-only bonus
    detail: dict = field(default_factory=dict, compare=False, hash=False)
    replaces: float | None = None  # old gain removed by an independent re-check


DEFER = "defer"


def upper_hull(points: list[PlanPoint], unit: str) -> list[PlanPoint]:
    """Upper concave hull by increasing cost, starting at the zero-cost defer plan."""
    base = PlanPoint(unit, DEFER, 0.0, 0.0)
    pts = sorted(
        (p for p in points if p.C > 0 and p.G > 0),
        key=lambda p: (p.C, -p.G, p.name),
    )
    nd = [base]
    for p in pts:  # drop dominated: higher cost must buy strictly higher gain
        if p.G > nd[-1].G + 1e-15:
            nd.append(p)
    hull = [nd[0]]
    for p in nd[1:]:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # remove b if it lies on or below segment a->p
            if (b.G - a.G) * (p.C - a.C) <= (p.G - a.G) * (b.C - a.C) + 1e-18:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def slopes(hull: list[PlanPoint]) -> list[float]:
    return [(hull[j].G - hull[j - 1].G) / (hull[j].C - hull[j - 1].C) for j in range(1, len(hull))]


@dataclass
class Allocation:
    lam: float
    value: float
    spent: float
    reached: dict[str, int]  # unit -> hull index fully funded
    partial: tuple[str, int, float] | None  # (unit, index, fraction) of the cut increment
    feasible: bool = True
    increments: int = 0


def allocate(
    hulls: dict[str, list[PlanPoint]],
    D: float,
    *,
    K: float = inf,
    existing: np.ndarray | None = None,
    need: float | None = None,
    eps: float = 1e-12,
    independent: bool = False,
    incremental: bool = False,
) -> Allocation:
    """Fractional-knapsack allocation along hull increments; returns λ and the allocation.

    budget mode: need=None, spend at most D. utility-floor mode: need=required gain, D may be inf.
    """
    E = np.zeros(0) if existing is None else np.asarray(existing, float)
    E_cum = np.cumsum(E) if len(E) else np.zeros(0)
    joint = K != inf
    cur = {u: 0 for u in hulls}
    selected: dict[str, PlanPoint] = {}
    before = topk_sum_with_pseudo(E, E_cum, [], K) if joint else 0.0

    index = MassIndex(E, hulls, K) if joint and incremental and not independent else None

    def joint_value(u: str, point: PlanPoint) -> float:
        # Override the previous plan of this unit. Each re-check removes one
        # occurrence of its old gain, including ties outside the current top K.
        if index is not None:
            return index.swap(hulls[u][cur[u]], point)
        plans = selected | {u: point}
        if independent:
            return independent_topk(E, plans.values(), int(K))
        removed = Counter(p.replaces for p in plans.values() if p.replaces is not None and p.replaces >= 0)
        admits = [a for p in plans.values() for a in p.admits]
        if not removed:
            return topk_sum_with_pseudo(E, E_cum, admits, K)
        # At most one additional substitute per removed item is needed.
        kept = []
        for v in E[:int(K) + sum(removed.values())]:
            if removed[v]:
                removed[v] -= 1
            else:
                kept.append(v)
        return topk_sum_with_pseudo(np.asarray(kept), np.cumsum(kept), admits, K)

    def inc_gain(u: str, j: int) -> float:
        h = hulls[u]
        if not joint:
            return h[j].G - h[j - 1].G
        after = joint_value(u, h[j])
        return (after - before) + (h[j].G_other - h[j - 1].G_other)

    heap: list[tuple[float, str, int]] = []
    for u, h in hulls.items():
        if len(h) > 1:
            s = (h[1].G - h[0].G) / (h[1].C - h[0].C)
            if s > eps:
                heapq.heappush(heap, (-round(s, 12), u, 1))
    remaining = D
    value = spent = 0.0
    got = 0.0
    lam = 0.0
    partial = None
    n_inc = 0
    while heap:
        _neg_s, u, j = heapq.heappop(heap)
        h = hulls[u]
        dC = h[j].C - h[j - 1].C
        dG = inc_gain(u, j)
        s = dG / dC if dC > 0 else inf
        if s <= eps:
            continue  # no longer positive after joint re-evaluation
        rkey = (-round(s, 12) if s != inf else -inf, u, j)
        if heap and rkey > heap[0]:
            heapq.heappush(heap, rkey)  # lazy re-insertion with 12-decimal tie order
            continue
        n_inc += 1
        if need is not None and got + dG >= need - eps:
            frac = max(0.0, need - got) / dG if dG > 0 else 1.0
            lam = s
            if frac >= 1.0 - 1e-12:
                cur[u] = j
            else:
                partial = (u, j, frac)
            value = got + frac * dG
            spent += frac * dC
            return Allocation(lam, value, spent, dict(cur), partial, True, n_inc)
        if dC <= remaining + eps:
            cur[u] = j
            if index is not None:
                before = index.swap(h[j - 1], h[j], commit=True)
            elif joint:
                selected[u] = h[j]
                before += dG - (h[j].G_other - h[j - 1].G_other)
            remaining -= dC
            spent += dC
            got += dG
            value = got
            if j + 1 < len(h):
                nG = inc_gain(u, j + 1)
                ns = nG / (h[j + 1].C - h[j].C)
                if ns > eps:
                    heapq.heappush(heap, (-round(ns, 12), u, j + 1))
            continue
        frac = max(0.0, remaining) / dC
        lam = s
        partial = (u, j, frac)
        value = got + frac * dG
        spent += max(0.0, remaining)
        break
    feasible = need is None or got >= need - eps
    return Allocation(lam, value, spent, dict(cur), partial, feasible, n_inc)


def standalone_gain(admits, G_other: float, K: float, existing: np.ndarray | None = None) -> float:
    """Ĝ of one plan alone: V_K(E ∪ admits) - V_K(E) + additive part (Σ v n when K = inf)."""
    if K == inf:
        return sum(v * n for v, n in admits if v >= 0) + G_other
    E = np.zeros(0) if existing is None else np.asarray(existing, float)
    cum = np.cumsum(E) if len(E) else np.zeros(0)
    return topk_sum_with_pseudo(E, cum, list(admits), K) - topk_sum_with_pseudo(E, cum, [], K) + G_other
