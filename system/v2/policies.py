"""Deployable comparison strategies sharing the engine's execution, accounting and admission.

* FixedTierPolicy        fixed single tier, fixed order (random / input / lexical), fixed batch;
* BandCascadePolicy      low-tier full scan, then upgrade a fixed confidence band to a high tier;
* InterleavedCascade     low-tier scan interleaved with immediate band upgrades;
* probe-then-freeze      OptimizerPolicy with re-wave disabled after paid probes (see api.py).
Bands are fitted on the calibration split (Catalog) before any test query (fit_band).
"""

from __future__ import annotations

import numpy as np

from .catalog import Catalog
from .controller import Engine, Proposal
from .layer2 import Request
from .utility import tau_K


def _order(E: Engine, order: str, feature: str) -> list[str]:
    if order == "input":
        return list(E.cands)
    if order == "lexical":
        vals = E.proxy_values(feature)
        return sorted(E.cands, key=lambda c: (-vals.get(c, 0.0), E.perm_pos[c]))
    return list(E.perm)


class FixedTierPolicy:
    def __init__(self, tier: str, *, order: str = "random", feature: str = "bm25", w: int = 32, stop_when_full: bool = True):
        self.tier, self.order_kind, self.feature, self.w = tier, order, feature, w
        self.stop_when_full = stop_when_full
        self.name = f"fixed_{order}_{tier}"
        self._order: list[str] | None = None
        self._ptr = 0

    def _next(self, E: Engine, n: int) -> list[str]:
        if self._order is None:
            self._order = _order(E, self.order_kind, self.feature)
        out = []
        i = self._ptr
        while i < len(self._order) and len(out) < n:
            c = self._order[i]
            it = E.store.items[c]
            if self.tier in it.ev or self.tier in it.failed:
                if i == self._ptr:
                    self._ptr += 1
            elif not it.inflight:
                out.append(c)
            i += 1
        return out

    def propose(self, E: Engine, rec) -> Proposal:
        rec["phase"] = "fixed"
        if self.stop_when_full and E.contract.limit is not None and len(E.store.returned()) >= E.contract.limit:
            return Proposal([], 0, "quota_filled", {"policy": self.name})
        reqs = []
        for c in self._next(E, self.w):
            a = E.point.get((self.tier, c))
            if a is None or not E.costs.dispatchable(a):
                continue
            reqs.append(Request(a, "scan", gain=0.0, predicted=E.c_dir(self.tier, c), reason=self.name))
        stop = None if reqs else "domain_exhausted"
        return Proposal(reqs, self.w, stop, {"policy": self.name})


class BandCascadePolicy:
    """Two-stage cascade: finish the low-tier scan, then upgrade the fixed band."""

    def __init__(self, low: str, high: str, band: tuple[float, float], *, order: str = "random", w: int = 32, interleave: bool = False):
        self.low, self.high, self.band = low, high, tuple(band)
        self.order_kind, self.w, self.interleave = order, w, interleave
        self.name = f"{'interleaved' if interleave else 'band'}_cascade_{low}_{high}"
        self.scan = FixedTierPolicy(low, order=order, w=w, stop_when_full=False)

    def _band_items(self, E: Engine) -> list[str]:
        lo, hi = self.band
        tau = tau_K(0.0, E.contract.A, E.contract.F)
        out = []
        for c, it in E.store.items.items():
            if it.status != "judged" or it.best != self.low or it.inflight or self.high in it.ev or self.high in it.failed:
                continue
            if lo <= it.p < hi:
                out.append((abs(it.p - tau), c))
        return [c for _, c in sorted(out)]

    def propose(self, E: Engine, rec) -> Proposal:
        rec["phase"] = "cascade"
        scan_left = self.scan._next(E, self.w)
        reqs = []
        if self.interleave or not scan_left:
            for c in self._band_items(E)[: self.w]:
                a = E.point.get((self.high, c))
                if a is not None and E.costs.dispatchable(a):
                    reqs.append(Request(a, "upgrade", gain=1.0, predicted=E.c_dir(self.high, c), reason=f"{self.name}:band"))
        for c in scan_left:
            if len(reqs) >= self.w:
                break
            a = E.point.get((self.low, c))
            if a is not None and E.costs.dispatchable(a):
                reqs.append(Request(a, "scan", gain=0.5, predicted=E.c_dir(self.low, c), reason=f"{self.name}:scan"))
        stop = None if reqs else "domain_exhausted"
        n_low = sum(1 for it in E.store.items.values() if self.low in it.ev)
        return Proposal(reqs, self.w, stop, {"policy": self.name, "low_scanned": n_low, "stage": "scan" if scan_left else "upgrade"})


def fit_band(catalog: Catalog, low: str, *, target: float = 0.95, A: float = 2.0, F: float = 1.0, grid: int = 60) -> tuple[float, float]:
    """Narrowest-mass band around τ0 = F/(A+F) whose outside-band disagreement with the reference
    is at most 1 - target on the calibration split (catalog signal distributions)."""
    s = catalog.signal.get(low)
    if not s:
        return (0.2, 0.8)
    pi = catalog.selectivity_prior
    y1, y0 = s[1], s[0]
    tau0 = F / (A + F)

    def cdf(a, x):
        return np.searchsorted(a, x, side="left") / max(1, len(a))

    best = None
    for lo in np.linspace(0.0, tau0, grid):
        for hi in np.linspace(tau0, 1.0 + 1e-9, grid):
            err = pi * cdf(y1, lo) + (1 - pi) * (1 - cdf(y0, hi))
            if err > 1 - target:
                continue
            mass = pi * (cdf(y1, hi) - cdf(y1, lo)) + (1 - pi) * (cdf(y0, hi) - cdf(y0, lo))
            if best is None or mass < best[0]:
                best = (mass, float(lo), float(hi))
    return (best[1], best[2]) if best else (0.0, 1.0 + 1e-9)
