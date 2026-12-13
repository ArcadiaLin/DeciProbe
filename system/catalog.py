"""Per-query inventory and accounting. No backend or policy dependencies."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import fsum, inf, isfinite

from .contracts import ActionSpec, Balance, Observation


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
        if not key or key in self.charges or key in self.new or key in self.inflight or key in self.committed:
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
        self.materialized_features: set[str] = set()
        self.paid: dict[str, Observation] = {}
        self.actions: dict[str, ActionSpec] = {}
        self.point = {}
        self.groups = defaultdict(list)
        self.entities = {}
        for a in actions:
            if a.key in self.actions or not isfinite(a.cost) or a.cost < 0:
                raise ValueError(a.key)
            self.actions[a.key] = a
            if a.kind == "S0":
                self.point[a.tier, a.members[0]] = a
            elif a.kind == "S4":
                self.entities[a.tier, a.entity_key] = a
            else:
                self.groups[a.tier, a.kind, a.k].append(a)

    def price(self, a) -> float:
        curve = self.curves.get((a.tier, a.kind))
        return float(curve(a.tokens) if curve else a.cost)

    def estimate(self, a):
        if a.key in self.paid:
            return 0.0
        return self.price(a)

    def record(self, obs):
        if obs.key not in self.actions or obs.key in self.paid:
            raise ValueError(obs.key)
        self.paid[obs.key] = obs

    def feature_fee(self, feature: str) -> float:
        if feature in self.materialized_features:
            return 0.0
        return float(self.feature_costs.get(feature, 0.0))

    def mark_materialized(self, feature: str) -> None:
        self.materialized_features.add(str(feature))
