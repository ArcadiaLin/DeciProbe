"""Layer-3 evidence store: candidate states, calibrated probabilities and eligibility (§1.3, §5.2).

Only paid observations enter this store. Each candidate keeps its first valid S0 judgment per
(tier, protocol). A valid reference decision fixes p_i = Y_i regardless of model size.
Group verdicts never make a candidate eligible and never overwrite pointwise evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .catalog import Catalog
from .contract import QueryContract, ReferenceProtocol
from .utility import AdmissionIndex, g, logit, platt, sigmoid


@dataclass
class Item:
    cid: str
    bucket: str = "all"
    status: str = "unjudged"  # unjudged | judged | closed
    ev: dict[str, tuple[float, str, int]] = field(default_factory=dict)  # tier -> (q, key, wave)
    failed: dict[str, str] = field(default_factory=dict)  # tier -> action key of invalid readout
    best: str | None = None
    p: float | None = None
    p0: float | None = None  # frozen-calibrated score of the best tier
    z0: float | None = None
    calib: tuple = ()  # (tier, a, b, d_a, d_b, map_version)
    inflight: set[str] = field(default_factory=set)
    closed_by: list[str] = field(default_factory=list)
    p_closed: float | None = None
    sampled: bool = False  # part of the uniform initial sample
    witness_of: str = ""  # pending S2 witness awaiting same-tier confirmation


class EvidenceStore:
    def __init__(self, cids, tiers, catalog: Catalog, contract: QueryContract):
        # Evidence priority, also used by the upgrade and residual planners (§1.1).
        self.tiers = tuple(sorted(tiers, key=lambda t: t == contract.reference.tier))
        self.rank = {t: i for i, t in enumerate(self.tiers)}
        self.catalog = catalog
        self.contract = contract
        self.ref: ReferenceProtocol = contract.reference
        self.items: dict[str, Item] = {c: Item(c) for c in cids}
        self.index = AdmissionIndex(contract.K)
        self.map_theta: dict[tuple[str, str], tuple[float, float, int]] = {}  # (bucket, tier)
        self.A, self.F = contract.A, contract.F
        self.version = 0  # bumps whenever any probability changes
        self.support: dict[tuple[str, str], set[str]] = {}  # (bucket, best tier) -> cids

    def _support_move(self, it: Item, old: tuple[str, str] | None) -> None:
        if old is not None and old[1] is not None:
            self.support.get(old, set()).discard(it.cid)
        if it.best is not None:
            self.support.setdefault((it.bucket, it.best), set()).add(it.cid)

    def assign_bucket(self, cid: str, bucket: str) -> None:
        it = self.items[cid]
        old = (it.bucket, it.best)
        it.bucket = bucket
        self._support_move(it, old)
        if it.best is not None and it.best != self.ref.tier:
            self._calibrate(it)
            self._reindex(it)

    # -- probabilities -----------------------------------------------------------------------
    def _calibrate(self, it: Item) -> None:
        if it.best is None:
            it.p = it.p0 = it.z0 = None
            it.calib = ()
            return
        q = it.ev[it.best][0]
        if it.best == self.ref.tier:
            it.p = float(self.ref.decide(q))
            it.p0, it.z0 = it.p, None
            it.calib = (it.best, "reference", self.ref.threshold)
            return
        a, b = self.catalog.platt_ab(it.best)
        p0 = platt(q, a, b)
        z0 = logit(p0)
        th = self.map_theta.get((it.bucket, it.best))
        if th is None:
            p = p0
            it.calib = (it.best, a, b, 0.0, 0.0, 0)
        else:
            da, db, ver = th
            p = sigmoid((1.0 + da) * z0 + db)
            it.calib = (it.best, a, b, da, db, ver)
        it.p0, it.z0, it.p = p0, z0, p

    def _reindex(self, it: Item) -> None:
        if it.status == "judged" and it.p is not None:
            self.index.update(it.cid, g(it.p, self.A, self.F))
        else:
            self.index.update(it.cid, None)

    def record_s0(self, cid: str, tier: str, q: float | None, key: str, wave: int) -> tuple[float | None, float | None]:
        """Register a settled S0 observation. Returns (p_before, p_after)."""
        it = self.items[cid]
        it.inflight.discard(tier)
        before = it.p
        if q is None:
            it.failed[tier] = key  # failure is not a negative
            it.witness_of = ""
            return before, it.p
        if tier in it.ev:  # duplicate protocol evidence is never re-dispatched; keep the first
            return before, it.p
        it.ev[tier] = (float(q), key, wave)
        if it.best is None or self.rank[tier] > self.rank[it.best]:
            old = (it.bucket, it.best)
            it.best = tier
            self._support_move(it, old)
        it.status = "judged"
        it.witness_of = ""
        self._calibrate(it)
        self._reindex(it)
        self.version += 1
        return before, it.p

    def close(self, cid: str, group_key: str, p_closed: float) -> None:
        it = self.items[cid]
        if it.status == "judged":
            return  # never overwrite pointwise evidence
        it.status = "closed"
        it.closed_by.append(group_key)
        it.p_closed = p_closed

    def set_map(self, bucket: str, tier: str, da: float, db: float, version: int) -> list[tuple[str, float, float]]:
        """Install a bucket/tier MAP offset and refresh candidates supported by that evidence."""
        self.map_theta[bucket, tier] = (da, db, version)
        changed = []
        for cid in sorted(self.support.get((bucket, tier), ())):
            it = self.items[cid]
            if it.status == "judged":
                old = it.p
                self._calibrate(it)
                self._reindex(it)
                if old != it.p:
                    changed.append((it.cid, old, it.p))
        self.version += 1
        return changed

    # -- views --------------------------------------------------------------------------------
    def eligible(self, cid: str) -> bool:
        return self.items[cid].status == "judged"

    def returned(self) -> tuple[str, ...]:
        return self.index.returned()

    def mu_minus(self, cid: str | None) -> float:
        return self.index.mu_minus(cid)

    def has_tier_or_higher(self, cid: str, tier: str) -> bool:
        """True if `cid` already has settled or in-flight pointwise evidence at >= `tier`."""
        it = self.items[cid]
        r = self.rank[tier]
        if it.best is not None and self.rank[it.best] >= r:
            return True
        if not it.inflight:
            return False
        return any(self.rank[t] >= r for t in it.inflight if t in self.rank)

    def needs_tier(self, cid: str, tier: str) -> bool:
        """True if a same-tier direct verification is still missing, dispatchable, and not superseded."""
        it = self.items[cid]
        if tier in it.ev or tier in it.failed or tier in it.inflight:
            return False
        return not self.has_tier_or_higher(cid, tier)

    def decision_record(self, cid: str) -> dict:
        it = self.items[cid]
        return {
            "cid": cid,
            "status": it.status,
            "bucket": it.bucket,
            "best": it.best,
            "p": it.p,
            "q": None if it.best is None else it.ev[it.best][0],
            "deps": [v[1] for v in it.ev.values()],
            "calib": list(it.calib),
            "closed_by": list(it.closed_by),
            "failed": dict(it.failed),
        }
