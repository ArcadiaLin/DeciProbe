"""Validate public actions once. Width is the actual dispatched same-tier count."""

import json
from collections import Counter
from dataclasses import dataclass, replace
from math import isfinite

from system.contracts import ActionSpec, ReplayBundle
from system.v2.catalog import Catalog
from system.v2.costs import CostModel
from system.v2.data import FREE_FEATURES, PAID_FEATURES, WORKLOAD_TASKS, paid_group_dependencies

from ..contracts.query import Job
from ..statistics.behavior import Behavior


@dataclass(frozen=True)
class Packet:
    actions: tuple[ActionSpec, ...]
    purpose: str
    account: str = "exec"


class Board:
    def __init__(self, job: Job, bundle: ReplayBundle, cat: Catalog, costs: CostModel):
        if bundle.observations or bundle.calibration:
            raise PermissionError("planning takes only public request metadata")
        if cat.version != cat.digest():
            raise ValueError("catalog changed without a new version")
        self.model = Behavior(cat)
        self.job, self.cat, self.costs = job, cat, costs
        self.ref = job.q.reference.tier
        if job.q.reference != self.model.reference:
            raise ValueError("reference protocol mismatch")
        self.provenance = pv = dict(bundle.provenance)
        if len(pv) != len(bundle.provenance):
            raise ValueError("duplicate metadata")
        for name, value in (
            ("task", cat.task),
            ("catalog", cat.version),
            ("protocol", job.q.reference.protocol),
            ("op", job.q.op),
            ("surface", costs.version),
        ):
            if name in pv and pv[name] != value:
                raise ValueError(f"scope mismatch: {name}")
        if pv.get("split") not in (None, "cal", "synthetic"):
            raise PermissionError("development scope is synthetic or cal only")
        if pv.get("split") == "cal":
            if (
                cat.task not in WORKLOAD_TASKS
                or WORKLOAD_TASKS[cat.task]["op"] != job.q.op
                or not pv.get("projection")
                or pv.get("catalog") != cat.version
                or pv.get("surface") != costs.version
                or not pv.get("models")
            ):
                raise ValueError("missing or inconsistent cal projection identity")
            cat.validate_sources(
                task=cat.task,
                snapshot_version=pv["snapshot"],
                models=json.loads(pv["models"]),
                require_sources=True,
            )
            if pv.get("pricing") == "surface_w32" and costs.mode != "surface":
                raise ValueError("tariff mismatch")
        self.ids = tuple(c.candidate_id for c in bundle.candidates)
        ids = set(self.ids)
        if len(ids) != len(self.ids) or any(type(i) is not str or not i for i in self.ids):
            raise ValueError("candidate identity")
        self.features = {c.candidate_id: dict(c.features) for c in bundle.candidates}
        paid = set(PAID_FEATURES) | {f for f, fee in bundle.feature_costs if fee > 0}
        for c in bundle.candidates:
            if (
                c.prior is not None
                or c.text
                or len(self.features[c.candidate_id]) != len(c.features)
            ):
                raise PermissionError("expected public candidates, no hidden priors or raw text")
            if any(k not in FREE_FEATURES or k in paid or not isfinite(v) for k, v in c.features):
                raise PermissionError("unpriced or invalid feature")
        bindings = {k: s["feature"] for k, s in cat.bucket_specs.items()}
        for key, feature in json.loads(pv.get("bucket_features", "{}")).items():
            if bindings.setdefault(key, feature) != feature:
                raise ValueError("inconsistent feature binding")
        cfg = job.controls
        wanted = set(cfg.tiers or cat.tiers)
        self.tiers = tuple(t for t in self.model.tiers if t in wanted)
        if not wanted <= set(self.tiers) or not set(job.guarantees.success) <= set(
            self.model.tiers
        ):
            raise ValueError("unregistered tier")
        if any(
            not set(ts) <= wanted
            for ts in (cfg.route_tiers, *(tiers for _, tiers in cfg.reactions))
        ):
            raise ValueError("post-pilot tier outside physical menu")
        if cfg.probe_tier and cfg.probe_tier not in wanted:
            raise ValueError("probe tier outside menu")
        self.point = {}
        self.by_key = {}
        self.groups = []
        self.omitted = Counter()
        self._cache = {}
        seen = set()
        all_keys = set()
        for a in bundle.actions:
            if not a.key or a.key in all_keys or a.tier not in cat.tiers:
                raise ValueError("ambiguous physical key or unknown tier")
            all_keys.add(a.key)
            if costs.batch_key(a) != a.tier:
                raise ValueError("priced waves require the actual same-tier batch key")
            if pv.get("split") == "cal" and (
                not a.fingerprint or not a.rate_source.startswith("surface_w32:")
            ):
                raise ValueError("unbound cal request")
            if (
                not a.members
                or len(set(a.members)) != len(a.members)
                or not ids.issuperset(a.members)
            ):
                raise ValueError("invalid ordered members")
            if paid_group_dependencies(a.bucket, paid, bindings):
                raise PermissionError("dependent groups must be held outside the public menu")
            if a.kind == "S0":
                if len(a.members) != 1 or (a.tier, a.members[0]) in seen:
                    raise ValueError("ambiguous direct action")
                seen.add((a.tier, a.members[0]))
            elif a.kind in ("S1", "S2"):
                if len(a.members) < 2 or a.k < len(a.members):
                    raise ValueError("invalid group")
            else:
                self.omitted["unsupported_kind"] += 1
                continue
            if a.tier not in wanted or (a.kind != "S0" and a.kind not in cfg.groups):
                self.omitted["outside_menu"] += 1
                continue
            if type(a.tokens) is not int:
                raise ValueError("integer token count required")
            if not costs.dispatchable(a):
                self.omitted["context" if a.tokens > 0 else "missing_length"] += 1
                continue
            if a.tier != self.ref and a.tier not in cat.platt:
                self.omitted["missing_mapping"] += 1
                continue
            self.quote(a, 1)
            self.by_key[a.key] = a
            if a.kind == "S0":
                self.point[a.tier, a.members[0]] = a
            else:
                self.groups.append(a)

    def quote(self, a, w):
        if self.costs.mode == "static":
            price = float(a.cost)
        else:
            key = (a.tier, a.tokens, a.kind, w)
            price = self._cache.get(key)
            if price is None:
                price = self.costs.call(a, w)
                self._cache[key] = price
        if not isfinite(price) or price <= 0:
            raise ValueError("cannot certify a physical action with missing price")
        return price

    def prices(self, actions):
        widths = Counter(a.tier for a in actions)
        return tuple(self.quote(a, widths[a.tier]) for a in actions)

    def fallback(self, group):
        """Return the exact original order of the complete same-tier obligation."""
        direct = tuple(self.point.get((group.tier, cid)) for cid in group.members)
        return direct if all(direct) else ()

    def packets(self, actions, purpose, account="exec"):
        w = self.job.controls.widths[-1]
        return tuple(
            Packet(tuple(actions[i : i + w]), purpose, account) for i in range(0, len(actions), w)
        )


def comparable_menu(job, bundle, cat, costs):
    """Give the frozen controller the same authorized executable domain as native routes."""
    public = Board(job, bundle, cat, costs)
    return replace(bundle, actions=tuple(public.by_key.values()))
