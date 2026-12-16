"""Per-query inventory and accounting. No backend or policy dependencies."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import fsum, inf, isfinite

from .contracts import ActionSpec, Balance, Observation, group_required_paid_features


@dataclass
class BudgetLedger:
    budget: float = inf
    charges: dict[str, float] = field(default_factory=dict)
    inflight: dict[str, float] = field(default_factory=dict)
    committed: dict[str, float] = field(default_factory=dict)
    new: dict[str, float] = field(default_factory=dict)
    _spent: float = field(default=0.0, init=False)
    _reserved: float = field(default=0.0, init=False)

    @property
    def balance(self):
        return Balance(
            self._spent,
            fsum(self.inflight.values()),
            fsum(self.committed.values()),
            fsum(self.new.values()),
        )

    @property
    def available(self):
        return self.budget - self._spent - self._reserved

    def reserve(self, key, cost, followup=0.0):
        if key in self.charges or key in self.new or key in self.inflight:
            raise ValueError(f"duplicate reservation {key}")
        if min(cost, followup) < 0 or not isfinite(cost + followup):
            raise ValueError("invalid reservation")
        if key in self.committed:
            if followup:
                raise ValueError("committed action cannot add followup")
            prior = self.committed[key]
            if self.available + prior + 1e-12 < cost:
                self.release(key)
                return False
            self.committed.pop(key)
            self.new[key] = cost
            self._reserved += cost - prior
            return True
        if self.available + 1e-12 < cost + followup:
            return False
        self.new[key] = cost
        self._reserved += cost + followup
        if followup:
            self.committed[key] = followup
        return True

    def reserve_auxiliary(self, key: str, cost: float) -> bool:
        """Reserve a one-off auxiliary charge (e.g. feature/view materialization) in this wave."""
        if (
            not key
            or key in self.charges
            or key in self.new
            or key in self.inflight
            or key in self.committed
        ):
            raise ValueError(f"invalid or duplicate auxiliary reservation {key!r}")
        if not isfinite(cost) or cost < 0:
            raise ValueError("invalid auxiliary cost")
        if self.available + 1e-12 < cost:
            return False
        self.new[key] = float(cost)
        self._reserved += float(cost)
        return True

    def commit(self, key, cost):
        if key in self.charges or key in self.new or key in self.inflight or key in self.committed:
            return False
        if not isfinite(cost) or cost < 0:
            raise ValueError("invalid commitment")
        if self.available + 1e-12 < cost:
            return False
        self.committed[key] = cost
        self._reserved += cost
        return True

    def dispatch(self):
        self.inflight.update(self.new)
        self.new.clear()

    def settle(self, key, actual):
        if not isfinite(actual) or actual < 0:
            raise ValueError("invalid charge")
        self._reserved -= self.inflight.pop(key)
        self.charges[key] = actual
        self._spent += actual

    def release(self, key):
        self._reserved -= self.committed.pop(key, 0.0)
        if not self.new and not self.inflight and not self.committed:
            self._reserved = 0.0


class Catalog:
    def __init__(
        self,
        actions,
        *,
        rates=(),
        calibration=(),
        admissions=None,
        curves=None,
        bucket_specs=(),
        feature_costs=(),
    ):
        self.rates = dict(rates)
        self.calibration = {(k, t, b): (a, d) for k, t, b, a, d in calibration}
        self.admissions = dict(admissions or {})
        self.curves = dict(curves or {})
        self.bucket_specs = {
            (f, bool(z), int(k)): (bool(hz), tuple(e)) for f, z, k, hz, e in bucket_specs
        }
        self.feature_costs = {str(k): float(v) for k, v in dict(feature_costs).items()}
        for k, v in self.feature_costs.items():
            if not isfinite(v) or v < 0:
                raise ValueError(f"invalid feature cost {k}={v}")
        self.registered_features: set[str] = set(self.feature_costs)
        self.materialized_features: set[str] = set()
        self.sampled_features: dict[str, set[str]] = defaultdict(set)
        self.paid_feature_charges: dict[str, float] = defaultdict(float)
        self.paid: dict[str, Observation] = {}
        self.actions: dict[str, ActionSpec] = {}
        self.point = {}
        self.groups = defaultdict(list)
        self.entities = {}
        paid_feats = {k for k, v in self.feature_costs.items() if v > 0.0}
        self._group_order: dict[str, int] = {}
        self._group_paid_reqs: dict[str, tuple[str, ...]] = {}
        self._gated_groups: dict[tuple[str, ...], list[ActionSpec]] = defaultdict(list)
        for idx_a, a in enumerate(actions):
            if a.key in self.actions or not isfinite(a.cost) or a.cost < 0:
                raise ValueError(a.key)
            self.actions[a.key] = a
            if a.kind == "S0":
                self.point[a.tier, a.members[0]] = a
            elif a.kind == "S4":
                self.entities[a.tier, a.entity_key] = a
            else:
                self._group_order[a.key] = idx_a
                reqs = group_required_paid_features(a.bucket, paid_feats)
                if reqs:
                    self._group_paid_reqs[a.key] = reqs
                    self._gated_groups[reqs].append(a)
                else:
                    self.groups[a.tier, a.kind, a.k].append(a)

    def is_action_unlocked(self, a: ActionSpec) -> bool:
        reqs = self._group_paid_reqs.get(a.key)
        if not reqs:
            return True
        return all(f in self.materialized_features for f in reqs)

    def has_gated_groups_for(self, features) -> bool:
        """Return whether materializing `features` (+ already materialized features) unlocks groups.

        Exposes only a schema-level boolean (zero group membership, bucket, or token leakage).
        """
        avail = self.materialized_features | {str(f) for f in features if f}
        return any(all(req in avail for req in reqs) for reqs in self._gated_groups)

    def price(self, a) -> float:
        if not self.curves:
            return float(a.cost)
        curve = self.curves.get((a.tier, a.kind))
        return float(curve(a.tokens) if curve else a.cost)

    def estimate(self, a):
        if a.key in self.paid:
            return 0.0
        if not self.curves:
            return float(a.cost)
        curve = self.curves.get((a.tier, a.kind))
        return float(curve(a.tokens) if curve else a.cost)

    def record(self, obs):
        if obs.key not in self.actions or obs.key in self.paid:
            raise ValueError(obs.key)
        self.paid[obs.key] = obs

    def has_feature(self, feature: str) -> bool:
        return str(feature) in self.registered_features

    def feature_state(self, feature: str) -> str:
        feat = str(feature)
        if feat in self.materialized_features or self.feature_costs.get(feat, 0.0) <= 0.0:
            return "full_materialized"
        if self.sampled_features.get(feat):
            return "sample_materialized"
        return "unmaterialized"

    def feature_fee(self, feature: str) -> float:
        feat = str(feature)
        if feat in self.materialized_features:
            return 0.0
        total = float(self.feature_costs.get(feat, 0.0))
        return max(0.0, total - self.paid_feature_charges.get(feat, 0.0))

    def sample_feature_fee(self, feature: str, sample_ids, candidates) -> float:
        feat = str(feature)
        if feat in self.materialized_features:
            return 0.0
        total = float(self.feature_costs.get(feat, 0.0))
        if total <= 0.0 or not candidates:
            return 0.0
        already = self.sampled_features.get(feat, set())
        new_ids = [
            str(cid)
            for cid in dict.fromkeys(sample_ids)
            if str(cid) in candidates and str(cid) not in already
        ]
        if not new_ids:
            return 0.0
        if all(bool(c.entities) for c in candidates.values()):
            all_units = {e for c in candidates.values() for e in c.entities}
            paid_units = {
                e for cid in already if cid in candidates for e in candidates[cid].entities
            }
            new_units = {e for cid in new_ids for e in candidates[cid].entities} - paid_units
            frac = (len(new_units) / len(all_units)) if all_units else 0.0
        else:
            frac = len(new_ids) / len(candidates)
        return min(self.feature_fee(feat), total * frac)

    def record_feature_sample(self, feature: str, sample_ids, charge: float) -> None:
        feat = str(feature)
        if not isfinite(charge) or charge < 0:
            raise ValueError(f"invalid sample feature charge {charge}")
        self.sampled_features[feat].update(map(str, sample_ids))
        self.paid_feature_charges[feat] += float(charge)

    def mark_materialized(self, feature: str, charge: float = 0.0) -> None:
        feat = str(feature)
        if not isfinite(charge) or charge < 0:
            raise ValueError(f"invalid feature charge {charge}")
        if feat not in self.materialized_features:
            self.materialized_features.add(feat)
            self.paid_feature_charges[feat] += float(charge)
            unlocked_keys: set[tuple[str, str, int]] = set()
            for reqs in list(self._gated_groups):
                if all(f in self.materialized_features for f in reqs):
                    for act in self._gated_groups.pop(reqs):
                        g_key = (act.tier, act.kind, act.k)
                        self.groups[g_key].append(act)
                        unlocked_keys.add(g_key)
            for g_key in unlocked_keys:
                self.groups[g_key].sort(key=lambda act: self._group_order[act.key])
