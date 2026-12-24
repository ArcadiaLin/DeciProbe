"""Build Slice 2 menus from public features and paired calibration data only."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from math import ceil, floor, fsum, inf, nextafter
from time import process_time

import numpy as np

from experiments import v3_slice1 as s1
from system.layer2.acquisition.common import digest
from system.v2.catalog_build import _logit, fit_logistic
from system.v2.utility import platt
from system.v3.allocation import Offer
from system.v3.cascade import Band, Choice, Frontier, benefit, risk_band
from system.v3.conditional_estimates import Calibration, compile_options, fit_table, fitted_band
from system.v3.stages import Prefix, complete, rolling
from system.v3.waves import WIDTHS

SEARCH_STEPS = 4
PREFIX_LEVELS = (0.5, 0.75)
EXTREME_FACTOR = 0.80
CRITICAL_TIER = "tdec_2b"


def fit_platt(raw, y):
    if not 0 < sum(y) < len(y):
        return 1.0, 0.0
    return fit_logistic(_logit(np.asarray(raw)), np.asarray(y, dtype=float))


def change_cap(problem, cap):
    q = replace(problem.query, budgets=replace(problem.query.budgets, exec=cap))
    return s1.compile_contract(replace(problem.contract, query=q))


def fit_benefit(problem, pairs, epsilon):
    """Give the uniform comparator the same contract-aware priority as mixed plans."""
    losses = []
    for p, y in pairs:
        eligible = problem.contract.evidence == "any_direct" and problem.gain(p) >= 0
        if eligible != bool(y):
            losses.append((benefit(problem, p), problem.query.A if y else problem.query.F))
    loss = 0
    for u, penalty in sorted(losses):
        loss += penalty
        if loss > epsilon:
            # Include all ties by using the actually observed interval endpoints.
            scores = [p for p, _ in pairs if benefit(problem, p) >= u]
            return Band("repair", min(scores), nextafter(max(scores), inf))
    return Band("repair", 0, 0)


def uniform_specs(cal, prices):
    p = cal.problem
    points = {
        a.action.members[0]: a.action
        for a in cal.rows
        if a.action.kind == "S0" and a.action.tier == p.query.reference.tier
    }
    scores, _ = cal.scores(None, fit_platt, platt)
    specs = {}
    for tier in cal.catalog.tiers:
        if tier == p.query.reference.tier or not p.can_finish_block("S0", tier):
            continue
        pairs = [(score, cal.y[c]) for c, score in scores[tier].items()]
        bands = (
            [fitted_band(p, pairs, p.query.epsilon_ref), fit_benefit(p, pairs, p.query.epsilon_ref)]
            if p.full
            else [risk_band(p, z) for z in PREFIX_LEVELS]
        )
        direct = [r for r in cal.rows if r.action.kind == "S0" and r.action.tier == tier]
        for band in bands:
            values = [cal.measurements(r, band, scores) for r in direct]
            gain, loss, rate = [fsum(v) / len(v) for v in zip(*values, strict=True)]
            low_fee = fsum(prices(r.action, 32) for r in direct)
            high_fee = fsum(
                prices(points[r.action.members[0]], 32) * v[-1]
                for r, v in zip(direct, values, strict=True)
            )
            specs[f"{tier}_{band.name}"] = {
                "tier": tier,
                "band": asdict(band),
                "gain": gain,
                "loss": loss,
                "rate": rate,
                "share": low_fee / (low_fee + high_fee),
                "triggers": sum(v[-1] for v in values),
            }
    return specs


def tight_caps(points, specs, cal_rows, prices):
    """Use calibration prices only. Preserve both absolute caps on the target split."""
    x = specs[f"{CRITICAL_TIER}_fitted"]
    direct = [r.action for r in cal_rows if r.action.kind == "S0"]
    head = fsum(prices.upper(a) for a in direct if a.tier == CRITICAL_TIER)
    ordered = sorted((prices.upper(a) for a in direct if a.tier == s1.REF), reverse=True)
    critical = ceil(head + fsum(ordered[: x["triggers"]]))
    extreme = floor(EXTREME_FACTOR * points["mix_group/nominal"].bound)
    if not 0 < extreme < critical:
        raise ValueError("invalid calibration cuts")
    return {"A_low": extreme, "A_mid": critical}


def uniforms(problem, rows, specs, prices):
    """All tiers use the same fixed-queue DP. A capped pool is common to all rows."""
    pts = {(r.action.tier, r.action.members[0]): r.action for r in rows if r.action.kind == "S0"}
    ref = problem.query.reference.tier
    high = {c: x for (t, c), x in pts.items() if t == ref}
    hi_price = {c: min(prices(x, w) for w in WIDTHS) for c, x in high.items()}
    programs, excluded = {}, {}
    for name, spec in specs.items():
        t = spec["tier"]
        band = Band(**spec["band"])
        rate = spec["rate"]
        opts = []
        for c, h in high.items():
            a = pts[t, c]
            low = Offer(a, spec["gain"], min(prices(a, w) for w in WIDTHS), loss=spec["loss"])
            opts.append(Choice(low, band, (h,), (rate,), rate * hi_price[c]))
        if not problem.full:
            programs[f"Capped/{name}_lexical"] = Prefix(tuple(opts), spec["share"])
            # The cal-average trigger rate can badly understate demand in the
            # lexical head. Give the same comparator a conservative second split.
            programs[f"Capped/{name}_half"] = Prefix(tuple(opts), 0.5)
            continue
        for order in ("random", "lexical"):
            key = f"Capped/{name}_{order}"
            program = complete(
                problem, opts, prices, capped=True, order=order, by_distance=band.name == "fitted"
            )
            if program is None:
                excluded[key] = "unfunded first-stage envelope"
            else:
                programs[key] = program
    return programs, excluded


def fit_guards(frontier, cal, scores):
    """One residual correction plus a bounded calibration-only loss-price search.

    Measuring the uncapped lists here never certifies a capped program. Each
    retained list is replayed on cal with all holds, checks and truncation.
    """
    p = cal.problem
    by_key = {r.action.key: r for r in cal.rows}
    eps = p.query.epsilon_ref
    trials = []

    def trial(guard):
        q = frontier.quote(guard)
        actual = None
        if q.loss_fits:
            actual = fsum(
                cal.measurements(by_key[x.first.action.key], x.band, scores)[1] for x in q.roster
            )
        trials.append({"guard": guard, "loss": actual, "cost": q.estimate, "price": q.price})
        return q, actual

    start, loss = trial(0.0)
    result = {"nominal": start}
    if loss is None or loss <= eps:
        return result, trials
    hi = min(eps, loss - start.loss)
    fixed, observed = trial(hi)
    result["residual"] = fixed
    lo = 0.0
    if observed is not None and observed > eps:
        lo, hi = hi, eps
    feasible = []
    for _ in range(SEARCH_STEPS):
        g = (lo + hi) / 2
        if g == lo or g == hi:
            break
        q, value = trial(g)
        if value is None:
            break
        if value <= eps:
            feasible.append(q)
            hi = g
        else:
            lo = g
    if feasible:
        result["search"] = min(feasible, key=lambda q: q.estimate)
    return result, trials


@dataclass
class Menus:
    points: dict
    rolling: dict
    uniforms: dict
    trial_log: dict
    tables: dict
    support: dict
    rows: list
    n: int
    timings: dict

    def locks(self):
        return {
            "allowances": {name: q.guard / self.n for name, q in self.points.items()},
            "uniforms": self.uniforms,
        }


def build_menus(problem, cal, public, cat, prices, locked=None):
    """No future observations are permitted, including on the target calibration fold."""
    if (
        cal.split != "cal"
        or cal.task != public.task
        or public.split not in ("cal", "test")
        or (public.split == "test") != (locked is not None)
    ):
        raise ValueError("expected cal training and a locked target")
    start = process_time()
    rows = s1.inputs(public, cat)
    fit_start = process_time()
    cal_rows = s1.inputs(s1.public_data(cal), cat)
    folds = s1.folds_for(cal)
    corpus = Calibration(cal, cal_rows, folds, cat, problem)
    tables = {
        i: fit_table(corpus, i, fit_platt, platt, mass=s1.pilot.MASS)
        for i in (range(s1.pilot.FOLDS) if locked is None else (None,))
    }
    spec = uniform_specs(corpus, prices) if locked is None else locked["uniforms"]
    online = process_time()

    def table_for(row):
        return tables[folds[row.action.members[0]] if locked is None else None]

    choices, support = compile_options(problem, rows, table_for, prices)
    domain = [c.candidate_id for c in public.bundle.candidates]
    direct = tuple(x for x in choices if not x.first.verify)
    alternatives = {"mix_direct": direct}
    if problem.may_close and len(choices) > len(direct):
        alternatives["mix_group"] = choices
    points, trial_log, streams = {}, {}, {}
    if locked is None and problem.full:
        paid, _ = corpus.scores(None, fit_platt, platt)
    for label, menu in alternatives.items():
        if not problem.full:
            streams[label] = rolling(problem, menu)
            continue
        frontier = Frontier(problem, domain, menu, prices)
        if locked is None:
            quotes, trial_log[label] = fit_guards(frontier, corpus, paid)
            points.update({f"{label}/{k}": v for k, v in quotes.items()})
        else:
            for name, rate in locked["allowances"].items():
                if name.split("/")[0] == label:
                    points[name] = frontier.quote(rate * len(domain))
    info = {
        str(i): {
            "coefficients": t.coefficients,
            "bins": asdict(t.bins),
            "bands": {k: [asdict(b) for b in v if b] for k, v in t.bands.items()},
        }
        for i, t in tables.items()
    }
    times = {
        "fit_cpu": online - fit_start,
        "public_and_solver_cpu": fit_start - start + (process_time() - online),
    }
    return Menus(points, streams, spec, trial_log, info, support, rows, len(domain), times)


def roster_summary(items):
    return {
        "roster": digest([(x.first.action.key, asdict(x.band) if x.band else None) for x in items]),
        "shape": dict(
            Counter(
                f"{x.action.kind}/{x.action.tier}/" + (x.band.name if x.band else "plain")
                for x in items
            )
        ),
        "estimated_upgrades": fsum(fsum(x.trigger) for x in items),
    }


def bind(menus, problem, prices):
    """Map a common menu to the coverage obligation and the actual cap."""
    fixed, excluded = uniforms(problem, menus.rows, menus.uniforms, prices)
    programs = dict(fixed)
    plans = {}
    for name, r in menus.rolling.items():
        if name.startswith("mix_group") and not problem.may_close:
            continue
        programs[name] = r
        plans[name] = roster_summary(r.initial) | {
            "price": r.price,
            "screen": asdict(r.replacement),
            "relaxed": r.relaxed_gain,
        }
    for name, q in menus.points.items():
        if name.startswith("mix_group") and not problem.may_close:
            continue
        status = q.status(problem.cap)
        plans[name] = roster_summary(q.roster) | {
            "uncapped": status,
            "uncapped_hold": q.hold,
            "dual": q.bound,
            "price": q.price,
            "min_loss": q.min_loss,
            "cost": q.estimate,
            "loss": q.loss,
            "guard": q.guard,
        }
        if not q.loss_fits:
            excluded[name] = status
            continue
        # The alternative is explicitly capped *before* it is offered. The
        # numerical certificate above always refers to the uncapped menu.
        program = complete(problem, q.roster, prices, capped=status != "estimated_feasible")
        if program is None:
            excluded[name] = "insufficient first-stage reserve"
            continue
        programs[name] = program
        plans[name].update(funding=asdict(program.funding), capped=program.capped)
    return programs, plans, excluded
