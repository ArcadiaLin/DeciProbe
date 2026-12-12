"""Conditional forecasts using frozen calibration scenarios and paid observations.

Continuation = repeat the chosen option across remaining partitions and use
S0 for uncovered rows. Scores are resampled jointly within a group. For K,
the plug-in forecast fills slots from a fractional score histogram. This is an
approximation, especially for correlated joins. It provides no certificate.
"""

from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from math import fsum, isfinite

from scipy.stats import binom

from ..contracts import Observation
from .gates import ExistenceGate, SelectiveVerifyGate


def _gate(action, scores, state, thresholds):
    if not scores:
        return range(len(action.members))
    if action.kind == "S1":
        gate = ExistenceGate(*thresholds) if thresholds else state.s1_gate
        return gate.decide(scores[0], len(action.members))
    gate = SelectiveVerifyGate(*thresholds) if thresholds else state.s2_gate
    return gate.decide(scores[0], scores[1:-1], scores[-1])


def _best(hist, q):
    left = q.limit
    total = 0.0
    for p, n in sorted(hist.items(), reverse=True):
        if q.gain(p) < 0 or left == 0:
            break
        take = n if left is None else min(left, n)
        total += take * q.gain(p)
        if left is not None:
            left -= take
    return total


@dataclass(frozen=True)
class EmpiricalForecast:
    records: tuple
    reference: str = "tdec_9b"
    prior_strength: float = 16
    origins: tuple = ()

    def __post_init__(self):
        if not isfinite(self.prior_strength) or self.prior_strength <= 0:
            raise ValueError("invalid prior strength")

    @cached_property
    def pools(self):
        return {(t, k, n, b): rows for t, k, n, b, rows in self.records}

    def scenarios(self, tier, kind, n, bucket):
        return self.pools.get((tier, kind, n, bucket), self.pools.get((tier, kind, n, "*"), ()))

    def _snapshot(self, state, catalog, q):
        key = ("forecast", id(self))
        prev = state.memory.get(key)
        if prev and prev[0] == state.wave:
            return prev[1:]
        buckets = {i: b for b, ids in state.partitions.items() for i in ids}
        prior = {}
        for b, ids in state.partitions.items():
            pool = self.scenarios(self.reference, "S0", 1, b)
            mu = fsum(row[1][0] for row in pool) / len(pool) if pool else None
            paid = [
                state.decisions[i].probability for i in ids if state.decisions[i].source == "S0"
            ]
            if mu is not None:
                mu = (mu * self.prior_strength + fsum(paid)) / (self.prior_strength + len(paid))
            for i in ids:
                d = state.decisions[i]
                prior[i] = d.probability if d.probability is not None else mu
        target = None
        if None not in prior.values():
            n = len(prior)
            m = fsum(prior.values())
            if q.limit is None or q.limit >= n:
                target = m
            else:
                # Moment-matched binomial approximation to E[min(K,M*)].
                k = q.limit
                target = float(m * binom.cdf(k - 2, n - 1, m / n) + k * binom.sf(k - 1, n, m / n))
        state.memory[key] = (state.wave, buckets, prior, target, {})
        return state.memory[key][1:]

    def estimate_stop(self, state, catalog, contract):
        _, _, target, _ = self._snapshot(state, catalog, contract)
        if target is None:
            return None
        return (
            fsum(contract.gain(state.decisions[i].probability) for i in state.returned)
            - contract.weights[2] * target
        )

    def _continuation(self, option, state, catalog, q, scope=None, reference=False):
        _, prior, _, cache = self._snapshot(state, catalog, q)
        tier = self.reference if reference else option.tier
        kind = "S0" if reference else option.structure
        key = (tier, kind, option.k, option.thresholds, scope, reference)
        if key in cache:
            return cache[key]
        hist = Counter()
        cost = 0.0
        materialized = set()
        for b, ids in state.partitions.items():
            todo = set()
            for i in ids:
                d = state.decisions[i]
                if reference or (d.source == "prior" and (scope is None or b == scope)):
                    if (tier, i) not in catalog.point:
                        return None
                    point = catalog.point[tier, i]
                    if reference and point.key in catalog.paid:
                        o = catalog.paid[point.key]
                        if o.invalid:
                            return None
                        hist[state.estimator.estimate(o.probabilities[1], point, catalog)] += 1
                    else:
                        todo.add(i)
                elif (
                    d.eligible
                    and d.probability is not None
                    and (q.allow_prior or d.source != "prior")
                ):
                    hist[d.probability] += 1
            if not todo:
                continue
            if kind in ("S1", "S2"):
                groups = catalog.groups.get((tier, kind, option.k), ())
                for g in state.assembler.assemble(todo, groups):
                    if g.key in state.requested or len(g.members) == 1:
                        continue
                    rows = self.scenarios(tier, kind, len(g.members), b)
                    if not rows:
                        return None
                    todo.difference_update(g.members)
                    cost += catalog.estimate(g)
                    for scores, points in rows:
                        for j in _gate(g, scores, state, option.thresholds):
                            cost += catalog.estimate(catalog.point[tier, g.members[j]]) / len(rows)
                            hist[points[j]] += 1 / len(rows)
            for i in sorted(todo):
                entities = state.candidates[i].entities
                score = (
                    kind == "S4"
                    and entities
                    and all((tier, e) in catalog.entities for e in entities)
                )
                rows = self.scenarios(tier, "S4" if score else "S0", 1, b)
                if not rows:
                    return None
                price = catalog.estimate(catalog.point[tier, i])
                if score:
                    for e in entities:
                        if e not in materialized:
                            materialized.add(e)
                            cost += catalog.estimate(catalog.entities[tier, e])
                    cost += price * fsum(r[0][0] for r in rows) / len(rows)
                else:
                    cost += price
                # Reweight the reference-tier signal by the pilot-adjusted prior.
                mean = fsum(r[1][0] for r in rows) / len(rows)
                for _, (p,) in rows:
                    weight = 1.0
                    if (
                        0 < mean < 1
                        and tier == self.reference
                        and not score
                        and prior[i] is not None
                    ):
                        weight = p * prior[i] / mean + (1 - p) * (1 - prior[i]) / (1 - mean)
                    hist[p] += weight / len(rows)
        cache[key] = (_best(hist, q), cost)
        return cache[key]

    def estimate_global(self, plan, option, state, catalog, contract):
        result = self._continuation(option, state, catalog, contract)
        if result is None:
            return None
        value, cost = result
        _, _, target, _ = self._snapshot(state, catalog, contract)
        utility = None if target is None else value - contract.weights[2] * target
        paired = None
        if contract.epsilon is not None and contract.reference.lower() in (
            self.reference.lower(),
            self.reference.removeprefix("tdec_").lower(),
        ):
            ref = self._continuation(option, state, catalog, contract, reference=True)
            if ref is not None:
                paired = value - ref[0]
        return replace(plan, cost=cost, utility=utility, paired_delta=paired)

    def estimate(self, plan, option, state, catalog, contract):
        if contract.has_floor:
            return self.estimate_global(plan, option, state, catalog, contract) or replace(
                plan, utility=None, paired_delta=None
            )
        bucket = plan.name.rsplit("/", 4)[0]
        result = self._continuation(option, state, catalog, contract, scope=bucket)
        _, _, target, _ = self._snapshot(state, catalog, contract)
        if result is None or target is None:
            return replace(plan, utility=None)
        return replace(plan, cost=result[1], utility=result[0] - contract.weights[2] * target)


@dataclass(frozen=True)
class EmpiricalVOI:
    """Use the same calibrated scenarios and cost basis in three ranking arms.

    A group includes its affordable confirmations. S4 values only newly completed
    pairs. Cold-start pairs require a pilot or a continuation plan. Conditional
    estimates are hypotheses to compare with offline alternative-action replay.
    """

    forecast: EmpiricalForecast
    mode: str = "one_step"
    simulate_closure: bool = False

    def __post_init__(self):
        if self.mode not in ("risk", "perfect", "one_step"):
            raise ValueError("unknown action value")

    def estimate_step(self, action, state, catalog, contract):
        return self.estimate_option(action, None, state, catalog, contract)

    def estimate_option(self, a, option, state, catalog, q):
        buckets, prior, _, cache = self.forecast._snapshot(state, catalog, q)
        tier = a.tier
        cost = catalog.estimate(a)
        ids = a.members
        if a.kind == "S4":
            ids = tuple(
                i
                for i in ids
                if state.decisions[i].source == "prior"
                and all(
                    e == a.entity_key or catalog.entities[tier, e].key in catalog.paid
                    for e in state.candidates[i].entities
                )
            )
        if not ids:
            return 0.0, cost
        kind = "atom" if a.kind == "S4" else a.kind
        rows = self.forecast.scenarios(
            tier, kind, 1 if kind == "atom" else len(ids), buckets[ids[0]]
        )
        if not rows:
            return None
        if "incumbents" not in cache:
            cache["incumbents"] = (
                sorted(
                    (
                        (d.probability, i)
                        for i, d in state.decisions.items()
                        if d.eligible
                        and d.probability is not None
                        and (d.source != "prior" or q.allow_prior)
                        and q.gain(d.probability) >= 0
                    ),
                    reverse=True,
                )
                if q.limit is not None
                else []
            )
        incumbents = cache["incumbents"]

        def gain(values):
            if q.limit is None:
                return fsum(max(0.0, q.gain(p)) for p in values if p is not None)
            return fsum(
                sorted(
                    (q.gain(p) for p in values if p is not None and q.gain(p) > 0), reverse=True
                )[: q.limit]
            )

        def delta(changes):
            before = []
            for i in changes:
                d = state.decisions[i]
                if d.eligible and (d.source != "prior" or q.allow_prior):
                    before.append(d.probability)
            rest = (
                [p for p, i in incumbents[: q.limit + len(changes)] if i not in changes]
                if q.limit is not None
                else []
            )
            return gain([*changes.values(), *rest]) - gain([*before, *rest])

        thresholds = option.thresholds if option else None
        expected = extra = 0.0
        touched = set(ids)
        mu = fsum(row[1][0] for row in rows) / len(rows) if kind == "S0" else None
        # The standard reservation path commits the cheapest affordable
        # followups first. Never count a branch that cannot be confirmed.
        positions = list(enumerate(ids))
        if kind != "S0" and state.feasibility.reservation_mode != "best_effort":
            positions.sort(
                key=lambda item: (catalog.estimate(catalog.point[tier, item[1]]), item[1])
            )
        for branch, (scores, points) in enumerate(rows):
            changes = {}
            rem = state.available - cost
            weight = 1 / len(rows)
            if kind == "S0":
                i = ids[0]
                p = points[0]
                changes[i] = p
                if 0 < mu < 1 and prior[i] is not None:
                    weight *= p * prior[i] / mu + (1 - p) * (1 - prior[i]) / (1 - mu)
                engine = state.memory.get("active_closure")
                if self.simulate_closure and engine is not None:
                    from copy import deepcopy

                    from ..contracts import Decision

                    clone = deepcopy(state)
                    clone.updates.clear()
                    clone.update(Decision(i, p, "S0", (a.key,)))
                    clone.memory["active_closure"].apply_wave(clone, catalog, state.wave)
                    for cid, d in clone.updates.items():
                        changes[cid] = (
                            d.probability
                            if d.eligible and (d.source != "prior" or q.allow_prior)
                            else None
                        )
                    touched.update(changes)
            elif kind in ("S1", "S2"):
                selected = _gate(a, scores, state, thresholds)
                for j, i in positions:
                    if state.decisions[i].source != "prior":
                        continue
                    changes[i] = None
                    price = catalog.estimate(catalog.point[tier, i])
                    if j in selected and price <= rem + 1e-12:
                        rem -= price
                        extra += price * weight
                        changes[i] = points[j]
            else:
                codec = state.memory["score_decoder"]
                for j, i in positions:
                    observations = [
                        Observation(a.key, scores)
                        if e == a.entity_key
                        else catalog.paid[catalog.entities[tier, e].key]
                        for e in state.candidates[i].entities
                    ]
                    if not any(o.invalid for o in observations):
                        p, tie = codec.decode(observations)
                        if not tie:
                            changes[i] = state.estimator.estimate(p, a, catalog)
                            continue
                    changes[i] = None
                    fallback = self.forecast.scenarios(tier, "S0", 1, buckets[i])
                    price = catalog.estimate(catalog.point[tier, i])
                    if price <= rem + 1e-12:
                        if not fallback:
                            return None
                        rem -= price
                        extra += weight * price
                        changes[i] = fallback[(branch + j) % len(fallback)][1][0]
            expected += weight * delta(changes)
        cost += extra
        if self.mode == "one_step":
            return expected, cost
        if any(prior[i] is None for i in touched):
            return None
        r, f, n = q.weights
        if self.mode == "risk":
            return max(min((r + n) * prior[i], f * (1 - prior[i])) for i in touched), cost
        # Simultaneous changes can displace one another. Use the separable
        # unconstrained upper bound for shared actions, exact replacement for S0.
        if len(touched) == 1:
            i = next(iter(touched))
            p = prior[i]
            return p * delta({i: 1.0}) + (1 - p) * delta({i: 0.0}), cost
        return (r + n) * fsum(prior[i] for i in sorted(touched)), cost
