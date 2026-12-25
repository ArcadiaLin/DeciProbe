"""Prior-only entry valuation when no target calibration receipts are licensed.

This is a one-signal lookahead for best-effort, uncapped-result queries.
A representative first score bin can move the estimates for its lexical
stratum only. Both the paid production wave and the optional single reference
query shrink the continuation budget. Estimates need not be attained by the
rolling controller. All assumptions are passed in World, never inferred from
a task name or external labels.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from system.contract.compiler import UnsupportedContract
from system.execution.adaptive import Mode, Router
from system.execution.learning import _prefix, _scope, _strata
from system.execution.session import Session
from system.physical.menu import ns

from .selection import Estimate


def _model(opt):
    knowledge = opt.knowledge
    mapping = knowledge.mapping
    q = opt.problem.query
    weights = np.asarray([h.weight for h in knowledge.worlds], float)
    if (
        not len(weights)
        or np.any(weights < 0)
        or not np.isfinite(weights).all()
        or not weights.sum()
    ):
        raise ValueError("need an explicit prior")
    weights /= weights.sum()
    moments = {}
    tables = {}
    events = {}
    if any(
        (w.scope is not None and w.scope != _scope(opt.menu, mapping))
        or not set(opt.menu.tiers) <= w.joint.keys()
        for w in knowledge.worlds
    ):
        raise ValueError("incompatible prior")
    active = np.bincount(_strata(opt.menu), minlength=2) > 0
    used = (weights[:, None] > 0) & active
    marginal = None
    for t in opt.menu.tiers:
        joint = np.stack([w.joint[t] for w in knowledge.worlds]).astype(float)
        if joint.ndim != 4 or joint.shape[1] != 2 or joint.shape[2] < 2 or joint.shape[3] != 2:
            raise ValueError("invalid input shape")
        totals = joint.sum(axis=(2, 3), keepdims=True)
        if not np.isfinite(totals).all() or (joint < 0).any():
            raise ValueError("unsupported prior")
        if (totals[:, :, 0, 0][used] <= 0).any():
            return None
        tables[t] = joint = np.divide(joint, totals, out=np.zeros_like(joint), where=totals > 0)
        mass = joint.sum(axis=2)
        if marginal is None:
            marginal = mass
        elif not np.allclose(mass[used], marginal[used], rtol=0, atol=1e-10):
            raise ValueError("inconsistent reference marginals")
        if t == mapping.ref:
            moments[t] = q.A * mass[:, :, 1]
            continue
        bins = joint.shape[2]
        p = mapping.apply(t, (np.arange(bins) + 0.5) / bins)
        events[t] = q.A * p - q.F * (1 - p) >= 0
        if opt.problem.contract.evidence == "reference_only" and t != mapping.ref:
            events[t][:] = False
        mass = joint[:, :, events[t], :].sum(axis=2)
        moments[t] = q.A * mass[:, :, 1] - q.F * mass[:, :, 0]
    return weights, tables, moments, events


def _forecast(opt, seed, weights, tables, moments, events):
    m = opt.menu
    q = opt.problem.query
    ref = opt.knowledge.mapping.ref
    cell = _strata(m)
    orders = {k: m.order(seed, k) for k in ("lexical", "random", "reverse")}
    means = {t: weights @ a for t, a in moments.items()}

    def gain(t, ids):
        return float(means[t][cell[ids]].sum())

    def future(room, left, observed):
        result = [np.zeros(len(weights))]
        for t in m.tiers:
            for ids in orders.values():
                queue = ids[left[ids]]
                count, _ = _prefix(m.costs[t], queue, room)
                n = np.count_nonzero(cell[queue[:count]] == observed)
                result.append(n * moments[t][:, observed] + (count - n) * means[t][1 - observed])
        return np.asarray(result)

    # Lock to the production router's actual first bid. A hypothetical
    # low-margin first prefix cannot justify buying information later.
    def forbidden(*_):
        raise AssertionError("prior estimation may not read receipts")

    s = Session(opt.problem, m, opt.knowledge.mapping, seed, forbidden)
    router = Router(s, Mode(learn=True), None, {}, opt.knowledge.worlds)
    router.information()
    first = router.proposals().best

    def contingent(anchors):
        if first is None:
            return 0.0
        prefix = first.ids
        t = first.tier
        i = prefix[0]
        observed = cell[i]
        room = opt.cap - int(first.price)
        left = np.ones(m.n, bool)
        left[prefix] = False
        after = future(room, left, observed)
        mass = tables[t][:, observed] * weights[:, None, None]
        z = mass.sum(axis=1 if t == ref else 2)
        value = (after @ z).max(axis=0)
        if anchors and t < ref and ref in m.tiers:
            extra = int(m.costs[ref][i, 0])
            if extra <= min(room, ns(q.budgets.tune)):
                tail = future(room - extra, left, observed)
                response = sum((tail @ mass[:, :, y]).max(axis=0) for y in (0, 1))
                # A decision that can only repair its own row is a
                # production review, not a measurement for this model.
                benefit = response - (tail @ z).max(axis=0)
                repair = np.where(
                    events[t],
                    q.F * mass[:, :, 0].sum(axis=0),
                    q.A * mass[:, :, 1].sum(axis=0),
                )
                value = np.where(benefit > 1e-10, np.maximum(value, response + repair), value)
        return gain(t, prefix) + float(value.sum())

    output = {}
    for name, p in opt.programs.items():
        if p.kind == "stop":
            output[name] = (0.0, 0.0)
        elif p.kind == "queue" and not p.spec.cascade:
            t = p.tiers[0]
            ids = orders[p.spec.order]
            if p.family in ("B64", "B"):
                # Prior-only estimate of B uses its W64 endpoint. Actual
                # production batching uses the paid history and prior.
                n, fee = _prefix(m.costs[t], ids, opt.cap)
            else:
                part = opt._order_lane(seed, p.spec.order, t).fit(opt.cap)
                n, fee = len(part.ids), part.cost
            output[name] = (gain(t, ids[:n]), fee)
        elif p.kind == "stripe":
            plan = opt._stripe(p, seed)
            output[name] = (sum(gain(a.tier, a.ids) for a in plan.parts), plan.cost)
        elif p.kind == "probe":
            # No assumption of free direction knowledge. Approximate with
            # an unreordered W64 queue, including the initial production.
            t = p.spec
            n, fee = _prefix(m.costs[t], orders["random"], opt.cap)
            output[name] = (gain(t, orders["random"][:n]), fee)
        elif p.kind == "adaptive" and p.spec.learn:
            output[name] = (contingent(p.spec.anchors), opt.cap)
    return output


def prior_estimates(opt, seeds):
    """Predict gains relative to empty. No positive count is needed to rank them."""
    if (
        opt.problem.full
        or opt.problem.cardinality.k is not None
        or opt.problem.query.has_floor
        or opt.problem.contract.risk != "expected"
    ):
        raise UnsupportedContract("prior-only projection is for partial, unlimited utility")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("need distinct seeds")
    summary = defaultdict(list)
    inputs = _model(opt)
    if inputs is None:
        return {}
    for seed in seeds:
        for name, pair in _forecast(opt, seed, *inputs).items():
            summary[name].append(pair)
    return {
        name: Estimate(
            tuple(x for x, _ in a),
            tuple(fee / opt.menu.n for _, fee in a),
            (0.0,) * len(seeds),
            "prior_increment_only",
        )
        for name, a in summary.items()
    }
