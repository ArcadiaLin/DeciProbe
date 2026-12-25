"""Entity-cross-fitted joint outcomes for direct, grouped and conditional paths."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum, inf, isfinite, nextafter

from system.contract.compiler import Problem
from system.dm.gates import group_gate
from system.physical.cascade import Band, Choice, risk_band
from system.physical.waves import WIDTHS, Prices

from .estimates import Bins, Inputs

RISK_LEVELS = (0.25, 0.5, 0.75)


def fitted_band(problem, labelled_scores, epsilon):
    """Symmetric fixed band, fit only on the training entities of this table."""
    tau = problem.threshold
    errors = []
    for p, y in labelled_scores:
        admit = problem.contract.evidence == "any_direct" and problem.gain(p) >= 0
        if admit != bool(y):
            errors.append((abs(p - tau), problem.query.A if y else problem.query.F))
    residual = 0.0
    for d, loss in sorted(errors, reverse=True):
        residual += loss
        if residual > epsilon:
            d = nextafter(d, inf)
            return Band(
                "fitted",
                max(0.0, nextafter(tau - d, -inf)),
                nextafter(min(1.0, tau + d), inf),
            )
    return Band("fitted", tau, tau)


class Calibration:
    """Immutable calibration receipts. No evaluation labels or test menu are accepted."""

    def __init__(self, data, rows, folds, catalog, problem: Problem):
        if (
            data.split != "cal"
            or catalog.task != data.task
            or vars(problem.query.reference) != catalog.reference
        ):
            raise ValueError("need matching calibration protocol")
        self.rows = tuple(rows)
        self.catalog = catalog
        self.folds = folds
        self.problem = problem
        ref = problem.query.reference
        obs = {o.key: o for o in data.bundle.observations}
        self.raw, self.y, self.verified = {}, {}, {}
        self.points = defaultdict(dict)
        gates = catalog.gates
        inventory = {a.key: a for a in data.bundle.actions}
        for r in self.rows:
            a = r.action
            if inventory.get(a.key) != a or len({folds[c] for c in a.members}) != 1:
                raise ValueError("unmatched call or group crossing folds")
            o = obs[a.key]
            if o.invalid or o.error or o.overflow or not o.probabilities:
                raise ValueError("missing paired calibration result")
            if a.kind == "S0":
                c = a.members[0]
                q = self.raw[a.key] = o.probabilities[1]
                self.points[a.tier][c] = q
                if a.tier == ref.tier:
                    self.y[c] = ref.decide(q)
            else:
                gate = group_gate(
                    a.kind,
                    o.probabilities,
                    tuple(range(len(a.members))),
                    gates["theta_open"],
                    gates["theta0"],
                    gates["theta1"],
                )
                self.verified[a.key] = gate.verify
        if (
            not self.y
            or self.y.keys() != folds.keys()
            or set(self.points) != set(catalog.tiers)
            or any(x.keys() != self.y.keys() for x in self.points.values())
        ):
            raise ValueError("incomplete aligned low/reference data")

    def scores(self, excluded, fit_platt, calibrate):
        """A held-out entity cannot affect its own estimator or fitted thresholds."""
        keep = [c for c in self.y if excluded is None or self.folds[c] != excluded]
        if not keep:
            raise ValueError("no training entities")
        target = [self.y[c] for c in keep]
        ab, values = {}, {}
        for t, raw in self.points.items():
            if t == self.problem.query.reference.tier:
                values[t] = dict(zip(keep, target, strict=True))
            else:
                if excluded is None:
                    ab[t] = self.catalog.platt_ab(t)
                else:
                    ab[t] = fit_platt([raw[c] for c in keep], target)
                values[t] = {c: calibrate(raw[c], *ab[t]) for c in keep}
        return values, ab

    def measurements(self, row: Inputs, band: Band | None, scores):
        """One joint vector per original block, including all closed positives."""
        a, p = row.action, self.problem
        flags = [] if a.kind == "S0" else [0] * len(a.members)
        trigger = [0] * len(a.members) if band else []
        checked = (0,) if a.kind == "S0" else self.verified[a.key]
        value, lost = 0.0, 0.0
        for i, cid in enumerate(a.members):
            y = self.y[cid]
            admit = False
            if i in checked:
                if flags:
                    flags[i] = 1
                score = scores[a.tier][cid]
                if band and band.accepts(score):
                    trigger[i] = 1
                    admit = bool(y)
                else:
                    admit = p.eligible(a.tier, score) and p.gain(score) >= 0
            if admit:
                value += p.query.A if y else -p.query.F
            if admit != bool(y):
                lost += p.query.A if y else p.query.F
        return (value, lost, *flags, *trigger)


def bands_for(problem, scores, y, n):
    result = {}
    for tier, values in scores.items():
        bands = [None]
        if tier != problem.query.reference.tier:
            bands.extend(risk_band(problem, x) for x in RISK_LEVELS)
            if problem.minimize:
                pairs = ((p, y[c]) for c, p in values.items())
                bands.append(
                    fitted_band(problem, pairs, problem.query.epsilon_ref * len(values) / n)
                )
        result[tier] = [b for b in bands if b is None or b.low < b.high]
    return result


def alternatives(problem, a, bands):
    if not problem.can_finish_block(a.kind, a.tier):
        return
    for band in bands[a.tier]:
        if (
            band is None
            and not problem.full
            and problem.contract.evidence == "reference_only"
            and a.tier != problem.query.reference.tier
        ):
            continue
        yield band


@dataclass
class Table:
    bins: Bins
    bands: dict
    values: dict
    counts: dict
    coefficients: dict

    def lookup(self, row, band):
        name = band.name if band else ""
        v, support, depth = None, 0, 0
        for level, k in enumerate(self.bins.keys(row), 1):
            key = name, k
            if key not in self.values:
                break
            v, support, depth = self.values[key], self.counts[key], level
        return v, support, depth


def fit_table(cal: Calibration, excluded, fit_platt, calibrate, *, mass=8.0):
    if not isfinite(mass) or mass < 0:
        raise ValueError("invalid pooling mass")
    p = cal.problem
    scores, coefficients = cal.scores(excluded, fit_platt, calibrate)
    keep = [r for r in cal.rows if excluded is None or cal.folds[r.action.members[0]] != excluded]
    bins = Bins.fit(
        r for r in keep if r.action.kind == "S0" and r.action.tier == cal.catalog.tiers[0]
    )
    bands = bands_for(p, scores, cal.y, len(cal.y))
    totals, counts = {}, Counter()
    for r in keep:
        keys = tuple(bins.keys(r))
        for band in alternatives(p, r.action, bands):
            outcome = cal.measurements(r, band, scores)
            name = band.name if band else ""
            for k in keys:
                key = name, k
                if key not in totals:
                    totals[key] = [0.0] * len(outcome)
                counts[key] += 1
                v = totals[key]
                for i, x in enumerate(outcome):
                    v[i] += x
    values = {}
    for key in sorted(totals, key=lambda x: len(x[1])):
        name, k = key
        parent = values.get((name, k[:-1]))
        n = counts[key]
        if parent is None:
            values[key] = tuple(v / n for v in totals[key])
        else:
            values[key] = tuple(
                (v + mass * x) / (n + mass) for v, x in zip(totals[key], parent, strict=True)
            )
    return Table(bins, bands, values, counts, coefficients)


def compile_options(
    problem: Problem, rows: list[Inputs], table_for, prices: Prices
) -> tuple[tuple[Choice, ...], dict]:
    """Price only public target requests. Backoff is reported, never imputed as zero."""
    ref = problem.query.reference.tier
    high = {
        r.action.members[0]: r.action
        for r in rows
        if r.action.kind == "S0" and r.action.tier == ref
    }
    minimum = {c: min(prices(a, w) for w in WIDTHS) for c, a in high.items()}
    counts, choices = Counter(), []
    for r in rows:
        a = r.action
        fit = table_for(r)
        for band in alternatives(problem, a, fit.bands):
            values, support, depth = fit.lookup(r, band)
            if not support:
                counts["missing_shape"] += 1
                continue
            counts[("missing_shape", "shape", "lexical", "length")[depth]] += 1
            gain, loss, *other = values
            checks = tuple(zip(r.direct, other[: len(r.direct)], strict=True))
            first = prices.offer(a, gain, checks, loss=loss)
            if band is None:
                choices.append(Choice(first))
            else:
                prob = tuple(other[len(r.direct) :])
                refs = tuple(high[c] for c in a.members)
                upgrade = fsum(minimum[c] * x for c, x in zip(a.members, prob, strict=True))
                choices.append(Choice(first, band, refs, prob, upgrade))
    return tuple(choices), dict(counts)
