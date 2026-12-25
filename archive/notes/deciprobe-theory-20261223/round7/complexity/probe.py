"""T143. Buy one finite signal, scan first, or skip. Inputs are scenario laws."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Bound:
    """Mass in integer units. The list achieves lo, not necessarily hi."""

    lo: int
    hi: int
    columns: tuple[int, ...]


@dataclass(frozen=True)
class Cell:
    best: Bound
    first: tuple[Bound, ...]


@dataclass(frozen=True)
class Choice:
    mass: int
    no_probe: Bound
    after: Mapping[int, Cell]

    @property
    def now(self) -> tuple[int, int]:
        return (
            sum(c.best.lo for c in self.after.values()),
            sum(c.best.hi for c in self.after.values()),
        )

    @property
    def scan(self) -> tuple[int, int]:
        """Best scan-first route, including lists that buy later if no hit."""
        lo, hi = self.no_probe.lo, self.no_probe.hi
        for group in zip(*(c.first for c in self.after.values()), strict=True):
            lo = max(lo, sum(x.lo for x in group))
            hi = max(hi, sum(x.hi for x in group))
        return lo, hi

    @property
    def decision(self) -> str:
        if self.now[0] > self.scan[1]:
            return "MUST_PROBE_FIRST"
        if self.now[1] <= self.no_probe.lo:
            return "SKIP_SUFFICES"
        if self.now[0] > self.no_probe.hi:
            if self.now[1] <= self.scan[0]:
                return "PROBE_STRICTLY_USEFUL_DELAY_OK"
            return "PROBE_STRICTLY_USEFUL_TIMING_OPEN"
        return "UNDECIDED"


def _cell(rows, d, r, force_all, exact):
    weights = tuple(weight for _, weight in rows)
    total = sum(weights)
    masks = tuple(sum(1 << j for j, (y, _) in enumerate(rows) if y >> i & 1) for i in range(d))

    def score(bits):
        return sum(w for j, w in enumerate(weights) if bits >> j & 1)

    def greedy(first):
        chosen = () if first is None else (first,)
        prefix = 0 if first is None else masks[first]
        extra, hi = r - len(chosen), total
        for step in range(extra + 1):
            gains = sorted((score(c & ~prefix), i) for i, c in enumerate(masks))
            hi = min(hi, score(prefix) + sum(g for g, _ in gains[d - extra :]))
            if step == extra or gains[-1][0] == 0:
                break
            i = gains[-1][1]
            chosen += (i,)
            prefix |= masks[i]
        return Bound(score(prefix), hi, chosen)

    if not exact:
        return Cell(greedy(None), tuple(greedy(i) for i in range(d)) if force_all else ())

    # Reachability by minimum number of scans. Repeating a column cannot help.
    level = [0]
    distance = {0: 0}
    parent = {}
    for step in range(r):
        previous, level = level, []
        for x in previous:
            for i, c in enumerate(masks):
                y = x | c
                if y not in distance:
                    distance[y] = step + 1
                    parent[y] = (x, i)
                    level.append(y)
        if not level:
            break

    def solve(first):
        fixed = () if first is None else (first,)
        bits = 0 if first is None else masks[first]
        eligible = (x for x, dist in distance.items() if dist <= r - len(fixed))
        x = max(eligible, key=lambda y: score(y | bits))
        value = score(x | bits)
        path = []
        while x:
            x, i = parent[x]
            if i != first:
                path.append(i)
        return Bound(value, value, fixed + tuple(reversed(path)))

    return Cell(solve(None), tuple(solve(i) for i in range(d)) if force_all else ())


def choose(rows, d, k, *, exact=False) -> Choice:
    """rows = (signal symbol, reference-positive mask, nonnegative integer mass).

    d >= 1 columns. k >= 1 scans after buying, k+1 without. Greedy is default.
    Exact mode is exponential in the number of distinct reference masks.
    """
    if any(type(x) is not int or x < 1 for x in (d, k)):
        raise ValueError("positive integer candidate count and post-probe capacity required")
    merged = defaultdict(int)
    parts = defaultdict(lambda: defaultdict(int))
    for z, bits, weight in rows:
        if (
            type(z) is not int
            or type(bits) is not int
            or not 0 <= bits < 1 << d
            or type(weight) is not int
            or weight < 0
        ):
            raise ValueError("expected integer signal, d-bit mask and nonnegative weight")
        merged[bits] += weight
        parts[z][bits] += weight
    if not (mass := sum(merged.values())):
        raise ValueError("zero total mass")
    base = _cell(tuple(merged.items()), d, min(d, k + 1), False, exact)
    after = {
        z: _cell(tuple(row_set.items()), d, min(d, k), True, exact) for z, row_set in parts.items()
    }
    return Choice(mass, base.best, MappingProxyType(after))
