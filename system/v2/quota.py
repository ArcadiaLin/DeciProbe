"""Finite-quota valuation for an allocation, with history held fixed (§3.4)."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from math import inf
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .frontier import PlanPoint


def quota_method(units, existing, K, mode, limit):
    """Use a common estimator for every comparison in one allocation."""
    if K == inf:
        return "linear"
    if mode == "mass":
        return "mass"
    size = 0
    for plans in units.values():
        if any(p.structure != "S0" for p in plans):
            return "mass:shared"
        size += max((p.detail.get("n", 1) for p in plans if p.C > 0), default=0)
    if size > limit:
        return "mass:screen" if mode == "auto" else "mass:limit"
    if mode == "auto" and len(existing) + size <= K:
        return "mass:slack"
    return "independent"


def screen_units(hulls, alloc, D: float, band: float = 1.25):
    """Prune mass-screened hulls to funded and near-cut affordable S0 options (§3.4)."""
    lam = alloc.lam
    p_unit = alloc.partial[0] if alloc.partial and alloc.partial[2] > 0 else None
    p_idx = alloc.partial[1] if p_unit is not None else 0
    active: dict[str, list] = defaultdict(list)
    extras = []
    for u, h in hulls.items():
        r = alloc.reached.get(u, 0)
        top = max(r, p_idx if u == p_unit else 0)
        for j in range(1, len(h)):
            pt = h[j]
            if j <= top:
                active[u].append(pt)
                continue
            if pt.C > D + 1e-12:
                continue
            dC = pt.C - h[j - 1].C
            slope = (pt.G - h[j - 1].G) / dC if dC > 0 else inf
            if lam > 0:
                if slope >= lam / band - 1e-12:
                    active[u].append(pt)
            elif slope > 1e-12:
                extras.append((-round(slope, 12), u, j, dC, pt))
    if lam == 0 and extras:
        # Mass can saturate early (lam=0) while D still has unspent room: keep the
        # highest-slope unfunded competitors up to band * D cumulative cost.
        extras.sort()
        budget_left = max(0.0, band * D - alloc.spent) if D != inf else inf
        for _ns, u, _j, dC, pt in extras:
            if dC <= budget_left + 1e-12:
                active[u].append(pt)
                budget_left -= dC
    size = sum(max((p.detail.get("n", 1) for p in pts), default=0) for pts in active.values())
    return dict(active), size


def _expected_count(probs, k):
    if k >= len(probs):
        return sum(probs)
    dp = [1.0] + [0.0] * k
    for i, q in enumerate(probs):
        dp[k] += q * dp[k - 1]
        for j in range(min(i + 1, k - 1), 0, -1):
            dp[j] += q * (dp[j - 1] - dp[j])
        dp[0] *= 1 - q
    return sum(j * p for j, p in enumerate(dp))


def independent_topk(existing, plans, K: int) -> float:
    """Expected sum of up to K positive gains. Existing gains are descending.

    One plan has n independent trials with mutually exclusive outcomes. Missing
    mass has no positive gain. Each upgrade withdraws exactly one old trial.
    """
    if K <= 0:
        return 0.0
    removed = Counter()
    events = defaultdict(list)
    probs = []
    for p in plans:
        n = p.detail.get("n", 1)
        if p.structure != "S0" or n <= 0 or int(n) != n or sum(m for _, m in p.admits) > n + 1e-9:
            raise ValueError("independent valuation needs integer, independent trials")
        if p.replaces is not None and p.replaces > 0:
            removed[p.replaces] += 1
        start = len(probs)
        probs.extend([0.0] * int(n))
        for v, m in p.admits:
            if v > 0 and m > 0:
                events[v].append((start, int(n), m / n))
    fixed = Counter()
    for v in existing[:K + sum(removed.values())]:
        if removed[v]:
            removed[v] -= 1
        elif v > 0:
            fixed[float(v)] += 1
    total = count = 0
    levels = sorted(events.keys() | fixed.keys(), reverse=True) + [0.0]
    for v, lower in itertools.pairwise(levels):
        count += fixed[v]
        if count >= K:
            return total + v * K
        for start, n, prob in events.get(v, ()):
            for j in range(start, start + n):
                probs[j] = min(1.0, probs[j] + prob)
        total += (v - lower) * (count + _expected_count(probs, K - count))
    return total


class MassTotals:
    """Exact dyadic sums for the supplied binary64 values, with a sorted rebuild oracle.

    All denominators are powers of two. A common scale for each axis keeps
    additions, withdrawals and differences exact even at tiny marginal costs.
    """

    def __init__(self, existing, hulls, K):
        initial = Counter(float(v) for v in existing if v > 0)
        values = set(initial)
        unit = 1
        for h in hulls.values():
            for p in h:
                if p.replaces is not None and p.replaces > 0:
                    values.add(p.replaces)
                for v, n in p.admits:
                    if v > 0 and n > 0:
                        values.add(v)
                        unit = max(unit, float(n).as_integer_ratio()[1])
        gain_unit = max((float(v).as_integer_ratio()[1] for v in values), default=1)

        def scaled(x, scale):
            num, den = float(x).as_integer_ratio()
            return num * (scale // den)

        self.scale = unit * gain_unit
        self.K = int(K) * unit
        gains = {v: scaled(v, gain_unit) for v in values}
        self.initial = {gains[v]: n * unit for v, n in initial.items()}
        self.values = sorted(gains.values(), reverse=True)
        self.terms = {}
        for h in hulls.values():
            for p in h:
                terms = [(gains[v], scaled(n, unit)) for v, n in p.admits if v > 0 and n > 0]
                if p.replaces is not None and p.replaces > 0:
                    terms.append((gains[p.replaces], -unit))
                self.terms[id(p)] = terms

    def rebuild(self, plans):
        counts = self.initial.copy()
        for p in plans:
            for v, n in self.terms[id(p)]:
                counts[v] = counts.get(v, 0) + n
        left, result = self.K, 0
        for v in sorted(counts, reverse=True):
            take = min(left, max(0, counts[v]))
            result += v * take
            left -= take
            if not left:
                break
        return result


class MassIndex(MassTotals):
    """Segment tree of expected counts and sums. Each trial changes only its paths."""

    def __init__(self, existing, hulls, K):
        super().__init__(existing, hulls, K)
        self.size = 1 << max(0, (len(self.values) - 1).bit_length())
        self.pos = {v: self.size + i for i, v in enumerate(self.values)}
        self.count = [0] * (2 * self.size)
        self.weight = [0] * (2 * self.size)
        for v, n in self.initial.items():
            self.count[self.pos[v]] = n
            self.weight[self.pos[v]] = v * n
        for i in range(self.size - 1, 0, -1):
            self._pull(i)

    def _pull(self, i):
        self.count[i] = self.count[2*i] + self.count[2*i+1]
        self.weight[i] = self.weight[2*i] + self.weight[2*i+1]

    def _set(self, i, n):
        self.count[i] = n
        self.weight[i] = n * self.values[i - self.size]
        while i > 1:
            i //= 2
            self._pull(i)

    def value(self):
        return self.numerator() / self.scale

    def numerator(self):
        left, result, i = self.K, 0, 1
        while left > 0:
            if self.count[i] <= left:
                return result + self.weight[i]
            if i >= self.size:
                return result + left * self.values[i - self.size]
            i *= 2
            if self.count[i] <= left:
                left -= self.count[i]
                result += self.weight[i]
                i += 1
        return result

    def swap(self, old: PlanPoint, new: PlanPoint, *, commit=False):
        return self.swap_numerator(old, new, commit=commit) / self.scale

    def swap_numerator(self, old, new, *, commit=False):
        delta = defaultdict(int)
        for plan, sign in ((old, -1), (new, 1)):
            for v, n in self.terms[id(plan)]:
                delta[v] += sign * n
        saved = {}
        try:
            for v, d in delta.items():
                if d:
                    i = self.pos[v]
                    saved[i] = self.count[i]
                    self._set(i, max(0, self.count[i] + d))
            return self.numerator()
        finally:
            if not commit:
                for i, n in saved.items():
                    self._set(i, n)
