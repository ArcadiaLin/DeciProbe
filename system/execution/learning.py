"""Query-local Bayesian proposals using only settled S0 receipts.

Each lexical half has its own latent model. Conditional on that model, fresh
rows in the half are IID even after public selection. Different tiers on one
row are independent given its reference bit. These forecast assumptions can
fail for sorted prefixes, rows with shared entities or distribution shift.
The engine still owns pricing, hard feasibility, execution and termination.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from math import isfinite

import numpy as np
from scipy.special import expit, logit

from system.contract.compiler import UnsupportedContract
from system.physical.menu import Mapping, Menu, admission
from system.statistics.information import Action, Decision, Outcome, Probe, choose_information

from .session import Session


def _strata(menu):
    # Keep equal public lexical scores together. A constant feature has one cell.
    return (menu.lexical > np.median(menu.lexical)).astype(int)


def _bin(raw, bins):
    return np.minimum((raw * bins).astype(int), bins - 1)


def _scope(menu, mapping):
    return menu.tier_names, mapping.ref, mapping.threshold, mapping.ge


@dataclass(frozen=True)
class World:
    """Per-tier joint masses [lexical half, raw equal-width bin, reference bit].

    A zero-mass half has no support. The same prior on worlds is instantiated
    independently in each half. Manually supplied worlds must match the host
    protocol and hypothesis order.
    """

    name: str
    weight: float
    joint: dict[int, np.ndarray]
    scope: tuple | None = None


def world_from_cal(
    name, weight, menu: Menu, mapping: Mapping, s0, *, split, bins=16, smoothing=0.0
) -> World:
    """Aggregate authorized calibration rows. Retain no row identities or readouts.

    Optional smoothing is total uniform pseudo-count per half. A reference
    outside the deployment mask is a calibration target only. The host verifies
    the split, tier versions, reference protocol and row alignment.
    """
    if split != "cal" or type(bins) is not int or bins < 2:
        raise ValueError("need a calibration split and at least two bins")
    if not isfinite(smoothing) or smoothing < 0:
        raise ValueError("invalid smoothing mass")
    cells = _strata(menu)
    y = mapping.apply(mapping.ref, s0[mapping.ref]).astype(int)
    if y.shape != (menu.n,):
        raise ValueError("unaligned calibration reference")
    joint = {}
    for t in menu.tiers:
        if t == mapping.ref:
            table = np.zeros((2, bins, 2))
            table[:, 0, 0] = table[:, -1, 1] = smoothing / 2
            column = y * (bins - 1)
        else:
            raw = np.asarray(s0[t], dtype=float)
            if raw.shape != y.shape or not ((raw >= 0) & (raw <= 1)).all():
                raise ValueError("unaligned or invalid calibration readouts")
            table = np.full((2, bins, 2), smoothing / (2 * bins))
            column = _bin(raw, bins)
        np.add.at(table, (cells, column, y), 1)
        joint[t] = table
    return World(name, weight, joint, _scope(menu, mapping))


def cold_worlds(
    menu: Menu,
    mapping: Mapping,
    *,
    bins=16,
    prevalences=(0.05, 0.5, 0.95),
    accuracies=(0.6, 0.9),
) -> tuple[World, ...]:
    """Opt into an explicit, equally weighted sensitivity grid without a catalog.

    All non-reference tiers have the specified probability of landing on the
    correct side of 0.5, uniformly within that half. This symmetric assumption
    supplies neither evidence that a larger model is better nor a quality bound.
    """
    if type(bins) is not int or bins < 2 or bins % 2:
        raise ValueError("need even cold score bins")
    result = []
    for p, a in product(prevalences, accuracies):
        if not (0 <= p <= 1 and 0 <= a <= 1):
            raise ValueError("invalid cold hypothesis")
        joint = {}
        for t in menu.tiers:
            table = np.zeros((2, bins, 2))
            if t == mapping.ref:
                table[:, 0, 0], table[:, -1, 1] = 1 - p, p
            else:
                for y, mass in enumerate((1 - p, p)):
                    correct = (np.arange(bins) >= bins // 2) == y
                    table[:, :, y] = mass * np.where(correct, a, 1 - a) / (bins // 2)
            joint[t] = table
        result.append(World(f"cold/{p}/{a}", 1.0, joint, _scope(menu, mapping)))
    return tuple(result)


@dataclass(frozen=True)
class Proposal:
    """Fresh direct forecasts before slot competition, indexed by deployed tier.

    The immediate tier/direction and stop flag refer to the no-purchase menu.
    If anchor is set, dispatch that single reference before revisiting the
    recommendation. An unsupported report carries no forecast arrays.
    """

    anchor: int | None
    tier: int | None
    direction: str | None
    stop: bool
    mapping: Mapping
    gain: dict[int, np.ndarray]
    accept: dict[int, np.ndarray]
    positive: np.ndarray | None
    weights: tuple[tuple[float, ...], ...]
    decision: Decision
    information_gain: float | None = None
    map_ready: bool = False

    @property
    def supported(self):
        return self.decision.reason != "no_support"


def _divide(x, total):
    return np.divide(x, total, out=np.zeros_like(x), where=total > 0)


def _information(report, probe, *, quota):
    """Adaptive value minus the stronger post-payment control.

    Compare both a frozen suffix and, for LIMIT, a controller that recomputes
    the slot state but retains the pre-review law for fresh rows. Break ties
    by the same fixed menu order. Mechanical slot changes alone earn no credit.
    """
    prior = [Fraction()] * len(probe.outcomes[0].likelihood)
    if quota:
        for branch in report.outcomes:
            if branch.probability:
                for i, w in enumerate(branch.posterior):
                    prior[i] += branch.probability * w
    mechanical = [[] for _ in report.outcomes]
    fixed = []
    for policy in zip(*(z.actions for z in probe.outcomes), strict=True):
        if len({a.name for a in policy}) != 1:
            raise ValueError("mismatched suffix actions")
        value = Fraction()
        for branch, action, scores in zip(report.outcomes, policy, mechanical, strict=True):
            if branch.probability:
                u = tuple(map(Fraction, action.values))
                actual = sum(w * v for w, v in zip(branch.posterior, u, strict=True))
                realized = branch.probability * actual
                value += realized
                if quota:
                    predicted = sum(w * v for w, v in zip(prior, u, strict=True))
                    scores.append((predicted, realized))
        fixed.append(value)
    if quota:
        fixed.append(sum(max(scores, key=lambda x: x[0])[1] for scores in mechanical if scores))
    return report.value - max(fixed)


def _prefix(prices, ids, room):
    """Longest affordable W64 queue with one repriced tail. No monotone-price assumption."""
    n = len(ids)
    column = prices[ids, 63]
    dtype = object if n * int(column.max(initial=0)) >= 2**63 else np.int64
    bills = column.cumsum(dtype=dtype)[63::64]
    k = int(bills.searchsorted(room, side="right"))
    count = 64 * k
    cost = int(bills[k - 1]) if k else 0
    width = min(n - count, 63)
    if width:
        block = prices[ids[count : count + width], :width]
        dtype = object if width * int(block.max()) >= 2**63 else np.int64
        tails = block.cumsum(axis=0, dtype=dtype).diagonal()
        fits = np.flatnonzero(tails <= room - cost)
        if len(fits):
            count += int(fits[-1]) + 1
            cost += int(tails[fits[-1]])
    return count, cost


class Learner:
    """Bind once per session. Observe after each wave, before overwriting a low score.

    The optional purchase compares a screened W1 reference against the same
    fixed W64 suffix family with and without the charge. This is a proposal for
    the wider engine. It does not price future refits, entities or group actions.
    For finite K the suffix uses a marginal slot approximation only. Enabling
    allow_policy_floor requires the host to qualify the complete policy before
    execution. Neither these estimates nor a positive gain grant qualification.
    """

    def __init__(
        self, session: Session, worlds, *, max_anchors=4, min_pairs=4, allow_policy_floor=False
    ):
        p, m = session.problem, session.menu
        if (
            p.full
            or p.minimize
            or p.contract.risk != "expected"
            or p.query.utility_floor is not None
            or (p.query.has_floor and allow_policy_floor is not True)
        ):
            raise UnsupportedContract("learning requires best-effort expected utility")
        if (
            type(max_anchors) is not int
            or max_anchors < 0
            or type(min_pairs) is not int
            or min_pairs < 2
        ):
            raise ValueError("invalid learning limits")
        self.session = session
        self.max_anchors, self.min_pairs = max_anchors, min_pairs
        self.base = session.mapping
        self.cells = _strata(m)
        self._occupied = np.unique(self.cells)
        self.orders = {key: m.order(session.seed, key) for key in ("random", "lexical", "reverse")}
        self._next = self._anchors = 0
        self._excluded = np.zeros(m.n, bool)
        self._paid = {t: np.full(m.n, np.nan) for t in m.tiers}
        worlds = tuple(worlds)
        if len({w.name for w in worlds}) != len(worlds) or any(
            not w.name
            or not isfinite(w.weight)
            or w.weight < 0
            or (w.scope is not None and w.scope != _scope(m, self.base))
            or not set(m.tiers) <= w.joint.keys()
            for w in worlds
        ):
            raise ValueError("incompatible world or hypothesis weights")
        self._tables = {}
        self._conditional = {}
        self._log = np.full((2, len(worlds)), -np.inf)
        if not worlds:
            return
        self._prior = None
        for t in m.tiers:
            a = np.stack([w.joint[t] for w in worlds], axis=1).astype(float)
            if (
                a.ndim != 4
                or a.shape[0] != 2
                or a.shape[2] < 2
                or a.shape[3] != 2
                or not np.isfinite(a).all()
                or np.any(a < 0)
            ):
                raise ValueError("invalid joint masses")
            marginal = a.sum(axis=2)
            total = marginal.sum(axis=2, keepdims=True)
            if not np.isfinite(total).all():
                raise ValueError("joint mass overflow")
            # Normalize the two raw marginals directly. Summing rounded bin
            # probabilities could assign nonzero support to an impossible bit.
            prior = _divide(marginal, total)
            a = _divide(a, total[:, :, None, :])
            if self._prior is None:
                self._prior = prior
            elif a.shape[2] != self.bins or not np.allclose(prior, self._prior, rtol=0, atol=1e-10):
                raise ValueError("inconsistent bin counts or reference marginal")
            self.bins = a.shape[2]
            self._tables[t] = a
            self._conditional[t] = _divide(a, prior[:, :, None, :]).transpose(0, 2, 1, 3)
        with np.errstate(divide="ignore"):
            self._log[:] = np.log([float(w.weight) for w in worlds])
        # An empty calibration stratum is a missing law, not evidence against
        # the corresponding hypothesis. Never silently discard just that world.
        missing = (self._prior.sum(axis=2) == 0) & np.isfinite(self._log)
        self._log[missing.any(axis=1)] = -np.inf
        self._belief = self._prior[self.cells, :, 1].copy()

    def observe(self):
        """Consume each new direct receipt once. Keep gate-selected rows out of this law."""
        s = self.session
        if s._failed or s._finished or s._pending is not None:
            raise ValueError("learning requires a settled open session")
        while self._next < len(s.waves):
            wave = s.waves[self._next]
            if wave.kind == "S0":
                ids = np.asarray(wave.ids)
                t = wave.tier
                if np.any(s.tiers[ids] != t):
                    raise ValueError("observe before upgrading a paid row")
                if wave.purpose == "verify":
                    self._excluded[ids] = True
                if wave.purpose == "anchor":
                    self._anchors += len(ids)
                ids = ids[~self._excluded[ids]]
                if self._tables and len(ids):
                    self._update(t, ids, s.raw[ids])
            self._next += 1

    def _update(self, tier, ids, raw):
        self._paid[tier][ids] = raw
        cells = self.cells[ids]
        p = self._belief[ids]
        if tier == self.base.ref:
            bit = self.base.apply(tier, raw)[:, None]
            mass = np.where(bit, p, 1 - p)
            self._belief[ids] = bit
        else:
            likelihood = self._conditional[tier][cells, _bin(raw, self.bins)]
            positive = p * likelihood[:, :, 1]
            mass = positive + (1 - p) * likelihood[:, :, 0]
            self._belief[ids] = _divide(positive, mass)
        with np.errstate(divide="ignore"):
            np.add.at(self._log, cells, np.log(mass))

    def _support(self, t, anchor=None):
        low = self._paid[t]
        paired = np.isfinite(low) & np.isfinite(self._paid[self.base.ref])
        if anchor is not None:
            if not np.isfinite(low[anchor]):
                return None
            paired[anchor] = True
        if (
            paired.sum() < self.min_pairs
            or self.cells[paired].max() != self.cells.max()
            or self.cells[paired].min() != self.cells.min()
        ):
            return None
        a, b = self.base.coefficients[t]
        x = a * logit(np.clip(low[paired], 1e-6, 1 - 1e-6)) + b
        if not expit(x.min()) < self.session.problem.threshold <= expit(x.max()):
            return None
        return paired, x

    def _mapping(self):
        """MAP intercept with a unit normal prior centered on the frozen map.

        Require paired support in every populated lexical cell and on both
        sides of the original admission threshold. A shared intercept assumes
        transferable conditional calibration across the covered cells.
        """
        ref = self.base.ref
        if ref not in self._paid:
            return self.base
        coefficients = self.base.coefficients.copy()
        for t in self._paid:
            if t == ref:
                continue
            support = self._support(t)
            if support is None:
                continue
            paired, x = support
            a, b = coefficients[t]
            y = self.base.apply(ref, self._paid[ref][paired])
            left, right = -len(y), len(y)
            for _ in range(48):
                shift = (left + right) / 2
                residual = float((y - expit(x + shift)).sum()) - shift
                if residual == 0:
                    left = right = shift
                    break
                if residual > 0:
                    left = shift
                else:
                    right = shift
            coefficients[t] = a, float(b + (left + right) / 2)
        return replace(self.base, coefficients=coefficients)

    def _moments(self, mapping):
        p = self.session.problem
        gain, accept = {}, {}
        # Representative centers are an explicit approximation to within-bin scores.
        raw = (np.arange(self.bins) + 0.5) / self.bins
        for t, table in self._tables.items():
            if t == mapping.ref:
                accept[t] = self._prior[:, :, 1]
                gain[t] = p.query.A * accept[t]
            else:
                scores = mapping.apply(t, raw)
                take = p.query.A * scores - p.query.F * (1 - scores) >= 0
                if p.contract.evidence == "reference_only":
                    take[:] = False
                rows = table[:, :, take, :].sum(axis=2)
                accept[t] = rows.sum(axis=2)
                gain[t] = p.query.A * rows[:, :, 1] - p.query.F * rows[:, :, 0]
        return gain, accept

    def _anchor(self, weights, room, kept, mu):
        s, ref = self.session, self.base.ref
        q = s.problem.query
        if (
            ref not in s.menu.costs
            or self._anchors >= self.max_anchors
            or not s.tune_available
            or q.limit == 0
        ):
            return None
        fees = s.menu.costs[ref][:, 0]
        ids = np.flatnonzero(
            (s.tiers >= 0)
            & (s.tiers < ref)
            & ~self._excluded
            & ~s.closed
            & (fees <= min(room, s.tune_available))
        )
        if not len(ids):
            return None
        # Screen one candidate by correction value plus a sensitivity term.
        # Sum w_i |p_i - p| equals expected posterior TV for a binary signal.
        # Ranking by this proxy per ns is not an exhaustive comparison of probes.
        w = weights[self.cells[ids]]
        signal = self._belief[ids]
        prob = (w * signal).sum(axis=1)
        correction = np.where(kept[ids], q.F * (1 - prob), (q.A - mu) * prob)
        span = (q.A + q.F) * min(q.K, int(s.fresh.sum()))
        merit = correction + span * (w * abs(signal - prob[:, None])).sum(axis=1)
        return int(ids[np.argmax(merit / fees[ids])])

    def supported(self):
        """A zero predictive mass revokes the last forecast on settlement."""
        return bool(np.isfinite(self._log[self._occupied]).any(axis=1).all())

    def propose(self, *, allow_anchor=True, hold=0) -> Proposal:
        """Reprice after settlement. Never dispatch, read hidden rows or apply a fit here."""
        self.observe()
        s, q = self.session, self.session.problem.query
        if type(hold) is not int or not 0 <= hold <= s.available:
            raise ValueError("invalid completion hold")
        room = s.available - hold
        weights = np.zeros_like(self._log)
        for cell in self._occupied:
            if not np.isfinite(self._log[cell]).any():
                d = choose_information(None, (), budget=room)
                return Proposal(None, None, None, True, s.mapping, {}, {}, None, (), d)
            w = np.exp(self._log[cell] - self._log[cell].max())
            weights[cell] = w / w.sum()
        mapping = self._mapping()
        gain, accept = self._moments(mapping)
        scores = s.scores.copy()
        if mapping != s.mapping:
            for t in s.menu.tiers:
                ids = np.flatnonzero(s.tiers == t)
                if t != mapping.ref:
                    scores[ids] = mapping.apply(t, s.raw[ids])
        incumbents = admission(s.problem, s.menu, s.tiers, scores)
        kept = np.zeros(s.menu.n, bool)
        kept[incumbents] = True
        mu = s.problem.gain(float(scores[incumbents[-1]])) if 0 < q.K == len(incumbents) else 0
        anchor = self._anchor(weights, room, kept, mu) if allow_anchor else None
        # Only one stratum's latent state affects the screened anchor. Integrate
        # out the other half before the finite choice, avoiding a product grid.
        cell = int(self.cells[anchor]) if anchor is not None else 0
        selected = {}
        fresh = s.fresh
        queues = []
        for order, ranked in self.orders.items():
            ids = ranked[fresh[ranked]]
            if not len(ids):
                continue
            queues.append((order, "", ids))
            if order != "random":
                # An expensive or harmful second cell need not be scanned.
                first = self.cells[ids[0]]
                change = np.flatnonzero(self.cells[ids] != first)
                if len(change):
                    queues.append((order, "/first", ids[: change[0]]))

        def options(cap, held=incumbents, mapped=scores, suffix=""):
            threshold = s.problem.gain(float(mapped[held[-1]])) if 0 < q.K == len(held) else 0
            if q.limit is not None:
                incumbent = q.A * mapped[held] - q.F * (1 - mapped[held])
                headroom = max(0.0, q.A * q.limit - float(incumbent.sum()))
            actions = [Action("stop", (0,) * len(weights[cell]))]
            if q.limit == 0:
                return tuple(actions)
            for t in s.menu.tiers:
                if s.problem.contract.evidence == "reference_only" and t != mapping.ref:
                    continue
                net = gain[t] - threshold * accept[t]
                prefix_lengths = {}
                for order, variant, ids in queues:
                    count, cost = _prefix(s.menu.costs[t], ids, cap)
                    if not count or prefix_lengths.get(order) == count:
                        continue
                    prefix_lengths[order] = count
                    n = int(np.count_nonzero(self.cells[ids[:count]] == cell))
                    value = n * net[cell] + (count - n) * (weights[1 - cell] @ net[1 - cell])
                    if q.limit is not None:
                        value = np.minimum(value, headroom)
                    name = f"{t}/{order}{variant}{suffix}"
                    selected[name] = t, order
                    actions.append(Action(name, tuple(value.tolist()), cost))
            return tuple(actions)

        now, probes = options(room), ()
        if anchor is not None:
            fee = int(s.menu.costs[mapping.ref][anchor, 0])
            # Any shorter post-purchase queue is also legal without the purchase.
            after = options(room - fee, suffix="/short")
            now += after[1:]
            response = self._belief[anchor]
            outcomes = []
            for bit, likelihood in ((0, 1 - response), (1, response)):
                correction = (1 - bit) * q.F if kept[anchor] else bit * (q.A - mu)
                if q.limit is not None:
                    # Re-rank all paid rows under this hypothetical outcome.
                    # In both sets the same anchor has the same reference bit.
                    tiers, mapped = s.tiers.copy(), scores.copy()
                    tiers[anchor], mapped[anchor] = mapping.ref, bit
                    held = admission(s.problem, s.menu, tiers, mapped)
                    reward = q.A * mapped - q.F * (1 - mapped)
                    correction = float(reward[held].sum() - reward[incumbents].sum())
                    after = options(room - fee, held, mapped)
                branch = tuple(
                    replace(a, values=tuple(u + correction for u in a.values)) for a in after
                )
                outcomes.append(Outcome(str(bit), tuple(likelihood.tolist()), branch))
            probes = (Probe(f"anchor/{anchor}", fee, tuple(outcomes)),)
        d = choose_information(
            weights[cell].tolist(), now, probes, budget=room, tune_cap=s.tune_available
        )
        information, map_ready = None, False
        if probes:
            info = _information(d.probes[0], probes[0], quota=q.limit is not None)
            information = float(info)
            affordable = {selected[a.name][0] for a in after[1:]}
            map_ready = s.problem.contract.evidence == "any_direct" and any(
                t != mapping.ref
                and self._support(t, anchor) is not None
                and (t in affordable or np.count_nonzero(s.tiers == t) > int(s.tiers[anchor] == t))
                for t in s.menu.tiers
            )
            # Pure corrections belong to execution, even when they improve
            # the returned set. Never shift such an upgrade to the tune cap.
            updates = np.ptp(response[weights[cell] > 0]) > 0
            # Fractions are exact for the supplied numbers. Raw log-likelihoods
            # and conditional expectations, however, came from binary64.
            tol = 1e-12 * max(1.0, abs(float(d.action_value)), abs(float(d.value)))
            review_only = (info <= tol or not updates) and not map_ready
            if review_only or (d.purchase and d.gain <= tol):
                blocked = replace(
                    d.probes[0],
                    value=None,
                    reason="execution_review_only" if review_only else "numerical_tie",
                )
                d = replace(
                    d,
                    purchase=None,
                    value=d.action_value,
                    gain=Fraction(),
                    probes=(blocked,),
                    reason="act",
                )
        tier, direction = selected.get(d.action, (None, None))

        def forecast(rows):
            return ((weights * rows).sum(axis=1))[self.cells]

        return Proposal(
            anchor if d.purchase else None,
            tier,
            direction,
            d.action == "stop" and not d.purchase,
            mapping,
            {t: forecast(g) for t, g in gain.items()},
            {t: forecast(a) for t, a in accept.items()},
            forecast(self._prior[:, :, 1]),
            tuple(tuple(w.tolist()) for w in weights),
            d,
            information,
            map_ready,
        )
