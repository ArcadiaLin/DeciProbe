"""Deployable controls for §§5.2, 5.6 and 5.7. All fits are external or paid."""

from dataclasses import dataclass, replace
from math import fsum, isfinite
from random import Random

from ..contracts import Decision, Plan, Proposal
from .admission import QueryConstraints
from .certification import count_interval
from .policies import (
    GlobalWaveJoint,
    StaticGroups,
    StaticS0,
    StaticScore,
    _resolve_options,
    batch,
    ordered_ids,
)


@dataclass(frozen=True)
class BandCascade:
    tier: str
    low: float
    high: float
    upgrade: str = "tdec_9b"
    enforce_cost_break_even: bool = False
    cost_margin: float = 1.0
    order_by_risk_per_cost: bool = False

    def __post_init__(self):
        if (
            not 0 <= self.low <= self.high <= 1
            or self.tier == self.upgrade
            or not isfinite(self.cost_margin)
            or self.cost_margin <= 0
        ):
            raise ValueError("invalid escalation band or tier")

    def _break_even_allowance(self, state, catalog) -> float:
        domain = [
            cid
            for cid, d in state.decisions.items()
            if d.source != "rule"
            and (self.tier, cid) in catalog.point
            and (self.upgrade, cid) in catalog.point
        ]
        if not domain:
            return 0.0
        c_low = fsum(catalog.price(catalog.point[self.tier, cid]) for cid in domain)
        c_high = fsum(catalog.price(catalog.point[self.upgrade, cid]) for cid in domain)
        cap = max(0.0, self.cost_margin * (c_high - c_low))
        spent_up = fsum(
            catalog.price(catalog.point[self.upgrade, cid])
            for cid in domain
            if catalog.point[self.upgrade, cid].key in state.requested
            and catalog.point[self.tier, cid].key in state.requested
        )
        return max(0.0, cap - spent_up)

    def propose_wave(self, state, catalog, contract):
        # Interleave escalation with scanning so upgrades can be paid at tight budgets.
        candidates = []
        r, f, n = contract.weights
        for i, d in state.decisions.items():
            if d.source != "S0" or not self.low <= d.probability <= self.high:
                continue
            if catalog.actions[d.dependencies[0]].tier != self.tier:
                continue
            p = catalog.point.get((self.upgrade, i))
            if p is None:
                return Proposal(reason="no coverage")
            if p.key not in state.requested and catalog.estimate(p) <= state.available + 1e-12:
                candidates.append((i, d.probability, p))
        if self.order_by_risk_per_cost or self.enforce_cost_break_even:
            candidates.sort(
                key=lambda item: (
                    -min((r + n) * item[1], f * (1.0 - item[1]))
                    / max(catalog.estimate(item[2]), 1e-12),
                    catalog.estimate(item[2]),
                    item[0],
                )
            )
        actions = []
        if self.enforce_cost_break_even:
            rem_cap = self._break_even_allowance(state, catalog)
            for _cid, _prob, p in candidates:
                est = catalog.estimate(p)
                if est < rem_cap - 1e-12:
                    actions.append(p)
                    rem_cap -= est
        else:
            actions = [p for _cid, _prob, p in candidates]
        if actions:
            return batch(state, contract, actions, "band upgrade")
        return StaticS0(self.tier).propose_wave(state, catalog, contract)


@dataclass(frozen=True)
class ProxyCascade:
    tier: str
    feature: str
    low: float
    high: float
    positive_probability: float = 1.0
    reverse: bool = False

    def __post_init__(self):
        if not self.low < self.high or not 0 <= self.positive_probability <= 1:
            raise ValueError("invalid proxy thresholds")

    def prepare(self, state, catalog, contract):
        for i, c in state.candidates.items():
            v = dict(c.features).get(self.feature)
            if (
                v is None
                or not isfinite(v)
                or self.low < v < self.high
                or state.decisions[i].source != "prior"
            ):
                continue
            pos = (v >= self.high) != self.reverse
            state.update(
                Decision(
                    i,
                    self.positive_probability if pos else 0.0,
                    "proxy",
                    ("proxy:" + self.feature,),
                    pos,
                )
            )

    def propose_wave(self, state, catalog, contract):
        ids = [i for i in ordered_ids(state) if state.decisions[i].source == "prior"]
        if any((self.tier, i) not in catalog.point for i in ids):
            return Proposal(reason="no coverage")
        return batch(state, contract, (catalog.point[self.tier, i] for i in ids), "proxy residual")


@dataclass(frozen=True)
class QuotaScan:
    """Frozen S0 scan. Statistical stop bounds unseen scores above a FIXED cutoff.

    With probability 1-delta, at most max_rivals of the K incumbents could
    be displaced. Only an uninterrupted uniform random permutation qualifies.
    """

    tier: str
    order: str = "random"
    feature: str = "bm25"
    seed: int = 20261212
    stopping: str = "heuristic"
    threshold: float = 0.0
    upper_feature: str | None = None
    delta: float = 0.05
    max_rivals: int = 0
    reverse: bool = False

    def __post_init__(self):
        if (
            self.order not in ("random", "proxy", "input")
            or self.stopping not in ("full", "deterministic", "statistical", "heuristic")
            or not 0 <= self.threshold <= 1
            or not 0 < self.delta < 1
            or self.max_rivals < 0
            or self.stopping == "statistical"
            and self.order != "random"
        ):
            raise ValueError("invalid quota scan or stop design")

    def prepare(self, state, catalog, contract):
        if contract.limit is None and self.stopping != "full":
            raise ValueError("quota stop requires LIMIT")
        if contract.allow_prior and self.stopping in ("deterministic", "statistical"):
            raise ValueError("certified scan requires ineligible priors")
        ids = list(ordered_ids(state))
        if self.order == "random":
            Random(self.seed).shuffle(ids)
        if self.order == "proxy":
            ids.sort(
                key=lambda i: dict(state.candidates[i].features)[self.feature],
                reverse=not self.reverse,
            )
        state.memory["scan_order"] = ids

    def propose_wave(self, state, catalog, contract):
        ids = state.memory["scan_order"]
        if any((self.tier, i) not in catalog.point for i in ids):
            return Proposal(reason="no coverage")
        todo = [i for i in ids if state.decisions[i].source == "prior"]
        if not todo:
            return Proposal(reason="complete")
        k = contract.limit
        if k and len(state.returned) == k:
            floor = state.decisions[state.returned[-1]].probability
            if self.stopping == "heuristic" and floor >= self.threshold:
                return Proposal(reason="heuristic quota")
            if self.stopping == "deterministic" and self.upper_feature:
                bounds = [dict(state.candidates[i].features)[self.upper_feature] for i in todo]
                if any(not 0 <= b <= 1 for b in bounds):
                    raise ValueError("invalid certified score bound")
                if max(bounds) < floor:
                    return Proposal(reason="deterministic bound")
            if self.stopping == "statistical" and floor > self.threshold:
                n = len(ids) - len(todo)
                observed = [state.decisions[i] for i in ids[:n]]
                if any(
                    d.source != "S0" or catalog.actions[d.dependencies[0]].tier != self.tier
                    for d in observed
                ):
                    raise ValueError("statistical stop needs an unmodified S0 prefix")
                hits = sum(d.probability > self.threshold for d in observed)
                _, upper = count_interval(len(ids), n, hits, self.delta / (n * (n + 1)))
                if upper - hits <= self.max_rivals:
                    return Proposal(reason="statistical bound")
        actions = []
        remaining = state.available
        for i in todo[: contract.wave_size]:
            p = catalog.point[self.tier, i]
            if catalog.estimate(p) > remaining + 1e-12:
                break
            actions.append(p)
            remaining -= catalog.estimate(p)
        return Proposal(tuple(actions), "quota scan" if actions else "budget exhausted")


def _rank_options(options, forecaster, state, catalog, contract):
    by_name = {}
    plans = []
    for j, o in enumerate(options):
        if o.structure == "S4" and not catalog.admissions.get("S4"):
            continue
        if o.structure in ("S1", "S2") and not catalog.groups.get((o.tier, o.structure, o.k)):
            continue
        name = f"freeze/{j}/{o.tier}/{o.structure}/{o.k}"
        plan = forecaster.estimate_global(Plan(name, 0), o, state, catalog, contract)
        if plan is not None and plan.utility is not None:
            plans.append(plan)
            by_name[name] = o
    state.memory["alternatives"] = tuple(plans)
    chosen = QueryConstraints().select(plans, state, contract)
    if not contract.has_floor and chosen is None and plans:
        stop = forecaster.estimate_stop(state, catalog, contract)
        chosen = max(plans, key=lambda p: (p.utility - stop) / max(p.cost, 1e-12))
    return (by_name[chosen.name], chosen) if chosen else (None, None)


@dataclass(frozen=True)
class ProbeSelectFreeze:
    """Spend one S0 pilot to update the population estimate, then freeze one plan."""

    options: tuple
    forecaster: object
    probe_tier: str = "tdec_9b"
    sample_size: int = 8
    seed: int = 20261212

    def prepare(self, state, catalog, contract):
        ids = [i for i in ordered_ids(state) if state.decisions[i].source == "prior"]
        if self.sample_size < 0:
            raise ValueError("invalid pilot size")
        state.memory["pilot_ids"] = Random(self.seed).sample(ids, min(len(ids), self.sample_size))

    def propose_wave(self, state, catalog, contract):
        if "frozen_option" not in state.memory:
            pilot = batch(
                state,
                contract,
                (catalog.point[self.probe_tier, i] for i in state.memory["pilot_ids"]),
                "plan pilot",
            )
            if pilot.actions:
                return pilot
            opt, plan = _rank_options(
                _resolve_options(self.options, catalog), self.forecaster, state, catalog, contract
            )
            if opt is None:
                return Proposal(
                    reason="infeasible" if state.memory["alternatives"] else "unknown utility"
                )
            state.memory["frozen_option"] = opt
        else:
            opt = state.memory["frozen_option"]
            plan = None
        state.memory["thresholds"] = opt.thresholds
        if opt.structure == "S0":
            ids = (i for i in ordered_ids(state) if state.decisions[i].source == "prior")
            proposal = batch(
                state, contract, (catalog.point[opt.tier, i] for i in ids), "frozen S0"
            )
        else:
            policy = (
                StaticScore(opt.tier)
                if opt.structure == "S4"
                else StaticGroups(opt.tier, opt.structure, opt.k)
            )
            proposal = policy.propose_wave(state, catalog, contract)
        return replace(proposal, estimate=plan)


@dataclass(frozen=True)
class TierFirstThenStructure:
    options: tuple
    forecaster: object

    def propose_wave(self, state, catalog, contract):
        options = _resolve_options(self.options, catalog)
        if "fixed_tier" not in state.memory:
            opt, _ = _rank_options(
                [o for o in options if o.structure == "S0"],
                self.forecaster,
                state,
                catalog,
                contract,
            )
            if opt is None:
                return Proposal(
                    reason="infeasible" if state.memory["alternatives"] else "unknown utility"
                )
            state.memory["fixed_tier"] = opt.tier
        return GlobalWaveJoint(
            tuple(o for o in options if o.tier == state.memory["fixed_tier"]),
            forecaster=self.forecaster,
        ).propose_wave(state, catalog, contract)
