"""T133. Query-local, settled reference gate history. No latent labels or backend.

Only completed homogeneous waves enter this accumulator. Catalog uncertainty
and the empirical law are combined under an explicit user-supplied prior mass.
The bounds apply to this model, not to an unobserved population by default.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isclose, isfinite
from numbers import Real
from typing import NamedTuple

from system.v2.gates import existence, witness_gate

from .behavior import MissingEvidence, _rational
from .groups import recover
from .mixed_groups import _outward, mixed_bounds


class _Event(NamedTuple):
    branch: str
    position: int | None  # zero-based original S2 witness
    hits: int  # positives among the required same-tier direct confirmations
    invalid_gate: bool


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


def _ordered(lo, hi):
    a, b = _rational(lo), _rational(hi)
    if a > b:
        if not isclose(a, b, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError("reversed gate bounds")
        # A near tie can round in opposite directions after f(m*j)/m.
        return b, a
    return a, b


@dataclass(frozen=True, slots=True)
class Estimate:
    """Current empirical expectations for ONE future group. Omit gate cost."""

    n: int
    kappa: Fraction
    lo: Fraction
    hi: Fraction
    cost: Fraction

    def _mix(self, prior, sample):
        return (self.kappa * _rational(prior) + self.n * sample) / (self.kappa + self.n)

    def blend(self, term):
        """Blend one supported T128/T129 term before summing or clipping wave bounds."""
        lo, hi, low_fee, high_fee, facts = term
        if facts.get("law") not in {"counts", "v2", "length_margins"} or "history" in facts:
            raise MissingEvidence("need an unmodified catalog gate term")
        lo, hi = _ordered(lo, hi)
        low_fee, high_fee = _ordered(low_fee, high_fee)
        if low_fee < 0:
            raise ValueError("negative fallback fee")
        pay = _outward((self._mix(lo, self.lo), self._mix(hi, self.hi)))
        fees = _outward((self._mix(low_fee, self.cost), self._mix(high_fee, self.cost)))
        note = {
            "n": self.n,
            "kappa": float(self.kappa),
            "sample_weight": float(self.n / (self.n + self.kappa)),
            "payoff": (float(self.lo), float(self.hi)),
            "fallback_s": float(self.cost),
        }
        return *pay, *fees, facts | {"history": note}

    def net(self, prior_net, price):
        """Blend the joint lower bound on f - price * fallback, without the gate fee."""
        rate = _rational(price)
        if rate < 0:
            raise ValueError("negative opportunity price")
        value = self._mix(prior_net, self.lo - rate * self.cost)
        return _outward((value, value))[0]


def _read(action, row):
    if row.key != action.key or not _finite(row.card_seconds) or row.card_seconds < 0:
        raise MissingEvidence("unsettled or mismatched gate history receipt")
    if (row.error or "").startswith("SUPPORT_FAILURE"):
        raise MissingEvidence("gate history outside physical support")
    if row.invalid or row.overflow or not row.probabilities:
        return None
    p = row.probabilities
    arity = len(action.members) + 2 if action.kind == "S2" else 2
    if len(p) != arity or not all(_finite(x) and 0 <= x <= 1 for x in p) or abs(fsum(p) - 1) > 1e-6:
        raise ValueError("malformed gate history receipt")
    return p


class GateHistory:
    """One instance per query. Call observe only on the paid, complete local wave."""

    def __init__(self, board, *, kappa):
        if not _finite(kappa) or kappa <= 0:
            raise ValueError("supply an explicit positive finite gate prior weight")
        self.kappa = _rational(kappa)
        self._board = board
        self._reference = board.job.q.reference
        self._gates = dict(board.cat.gates)
        self._support = set()
        self._used = set()
        self._counts = {}

    def _key(self, bucket, action):
        b = self._board
        if not isinstance(bucket, str) or not bucket:
            raise ValueError("need a bound access bucket")
        if (
            action.kind not in ("S1", "S2")
            or type(action.k) is not int
            or action.tier != self._reference.tier
            or b.by_key.get(action.key) != action
            or b.cat.gates != self._gates
            or b.job.q.reference != self._reference
        ):
            raise MissingEvidence("require a frozen reference-tier S1/S2 action")
        if not self._used.isdisjoint(action.members):
            raise ValueError("repeated or overlapping history group")
        kind, tier, k, size = shape = action.kind, action.tier, action.k, len(action.members)
        if shape not in self._support:
            names = ("theta_open",) if kind == "S1" else ("theta0", "theta1")
            if any(not _finite(self._gates.get(s)) or not 0 <= self._gates[s] <= 1 for s in names):
                raise MissingEvidence("missing frozen gate threshold")
            stats = b.cat.structure(kind, tier, k)
            if stats is None or (stats.kind, stats.tier, stats.k) != (kind, tier, k):
                raise MissingEvidence("missing gate prior")
            # Match gate_terms: require a legal whole-width histogram or
            # guaranteed positive support of the actual length under T129.
            summary = None
            if k == size:
                try:
                    summary = recover(stats)
                except MissingEvidence:
                    pass
            if summary is None:
                mixed_bounds(stats, size, (0,) * (size + 1), (0, 0, 0), reference=tier)
            self._support.add(shape)
        return bucket, *shape

    def observe(self, bucket, groups, verified):
        """Atomic registration of (ActionSpec, Observation) pairs in physical order.

        Invalid gate readouts still require the full expansion. A failed or
        missing confirmation invalidates the wave, including its closed groups.
        """
        groups, verified = tuple(groups), iter(verified)
        if not groups:
            raise ValueError("empty group wave")
        cell, members, events, records = None, set(), Counter(), []
        for a, row in groups:
            key = self._key(bucket, a)
            if (cell is not None and key != cell) or not members.isdisjoint(a.members):
                raise ValueError("need one homogeneous disjoint gate wave")
            cell = key
            members.update(a.members)
            direct = self._board.fallback(a)
            if len(direct) != len(a.members):
                raise MissingEvidence("incomplete same-tier fallback")
            p = _read(a, row)
            fresh = tuple(range(len(a.members)))
            if a.kind == "S1":
                branch = existence(None if p is None else p[1], fresh, self._gates["theta_open"])
            else:
                branch = witness_gate(p, fresh, self._gates["theta0"], self._gates["theta1"])
            hits = 0
            for j in branch.verify:
                pair = next(verified, None)
                if not isinstance(pair, (tuple, list)) or len(pair) != 2 or pair[0] != direct[j]:
                    raise MissingEvidence("missing, off-tier or reordered verification")
                raw = _read(*pair)
                if raw is None:
                    raise MissingEvidence("failed verification, stop before updating history")
                hits += self._reference.decide(raw[1])
            event = _Event(branch.branch, branch.witness, hits, p is None)
            events[event] += 1
            records.append({"key": a.key, **event._asdict()})
        if any(True for _ in verified):
            raise MissingEvidence("unrelated verification in gate wave")
        self._used.update(members)
        self._counts.setdefault(cell, Counter()).update(events)
        return tuple(records)

    def quote(self, bucket, a, rec, lower, upper) -> Estimate | None:
        """Revalue positions and counts for the next fresh group in this stratum."""
        cell = self._key(bucket, a)
        hist = self._counts.get(cell)
        if not hist:
            return None
        if not rec.direct or rec.direct != self._board.fallback(a):
            raise MissingEvidence("fallback does not belong to this group")
        if len(lower) != len(a.members) + 1 or len(upper) != len(lower) or lower[0] or upper[0]:
            raise ValueError("need a zero-origin payoff for every hit count")
        pay = tuple(_ordered(x, y) for x, y in zip(lower, upper, strict=True))
        full = _rational(rec.full_cost)
        if full <= 0:
            raise ValueError("unpriced full fallback")
        lo = hi = cost = Fraction(0)
        for event, n in hist.items():
            v, u = pay[event.hits]
            lo += n * v
            hi += n * u
            if event.position is not None:
                cost += n * _rational(self._board.quote(rec.direct[event.position], 1))
            elif event.branch in ("open", "expand"):
                cost += n * full
        count = hist.total()
        return Estimate(count, self.kappa, lo / count, hi / count, cost / count)

    def snapshot(self):
        """JSON-safe histogram only, without direct scores or hidden labels."""
        strata = []
        for (bucket, kind, tier, k, length), counts in sorted(self._counts.items()):
            strata.append(
                {
                    "bucket": bucket,
                    "kind": kind,
                    "tier": tier,
                    "k": k,
                    "length": length,
                    "n": counts.total(),
                    "events": [dict(e._asdict(), count=n) for e, n in sorted(counts.items())],
                }
            )
        return {"n": sum(x["n"] for x in strata), "kappa": float(self.kappa), "strata": strata}
