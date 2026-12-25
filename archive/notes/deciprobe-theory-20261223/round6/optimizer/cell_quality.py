"""T138. Optimize a measurable continuation with world-by-world quality constraints."""

from dataclasses import replace
from math import prod

from .information import inspect_pilots


def solve(selection, controls, signals):
    """Return a small set of executable rules preserving the full optimum and regret base.

    Every pilot strategy used for splicing must remain physically valid everywhere.
    The declared quality floor only needs to hold where that continuation is chosen.
    All signed scores are exact and larger is better.
    """
    if selection.mode == "expected" or (
        selection.utility_floor is None and selection.epsilon_ref is None
    ):
        raise ValueError("requires world-by-world quality")
    rows, groups = inspect_pilots(selection, controls, signals)
    valid = sorted(a for a in controls if not rows[a].invalid)
    fixed = sorted(a for a, p in rows.items() if p.qualified)
    options = {
        sig: tuple(a for a in valid if all(rows[a].quality_slacks[i] >= 0 for i in ix))
        for sig, ix in groups
    }
    scope = {
        "scope": "per_world_quality_after_paid_signal",
        "fixed_qualified": tuple(fixed),
        "excluded_physical": tuple(sorted(set(controls) - set(valid))),
        "eligible": tuple(sorted(options.items())),
        "feasible_rules": prod(map(len, options.values())),
        "metric": selection.metric,
    }
    if any(not menu for menu in options.values()):
        return {}, scope | {
            "status": "EMPTY_CELL",
            "empty_signals": tuple(s for s, menu in options.items() if not menu),
        }
    if selection.mode == "protect" and selection.baseline not in fixed:
        return {}, scope | {"status": "NEED_FEASIBLE_BASELINE"}
    # Fix the regret base *before* pruning whole pilot policies on quality.
    signed = {n: rows[n].signed(selection.goal) for n in set(valid) | set(fixed)}
    best = [None] * len(rows[valid[0]].rows)
    for sig, ix in groups:
        active = (*fixed, *options[sig])
        for i in ix:
            best[i] = max(signed[n][i] for n in active)

    def score(a, ix):
        if selection.mode == "protect":
            ref = signed[selection.baseline]
            return min(signed[a][i] - ref[i] for i in ix)
        if selection.mode in ("regret", "common"):
            return min(signed[a][i] - best[i] for i in ix)
        return min(signed[a][i] for i in ix)

    values = {s: {a: score(a, ix) for a in options[s]} for s, ix in groups}
    first = {s: max(cell, key=cell.get) for s, cell in values.items()}
    optimum = min(values[s][a] for s, a in first.items())
    rivals = [score(a, range(len(best))) for a in fixed]
    overall = max([optimum, *rivals])
    opt_rules = prod(sum(v >= overall for v in cell.values()) for cell in values.values())
    # Materialize the improving rule and at most one repaired rule per
    # previously ineligible label. All other rules are implicit.
    out = {}
    seen = set()
    labels = []
    fallback = min(set(fixed) & set(valid), default=valid[0])

    def emit(name, rule):
        key = tuple(rule[s] for s, _ in groups)
        if key in seen:
            return
        if name in rows:
            raise ValueError("reserved conditional strategy name")
        seen.add(key)
        table = tuple((s, controls[rule[s]].route_tiers) for s, _ in groups)
        cfg = replace(controls[fallback], reactions=table)
        composite = [None] * len(best)
        for s, ix in groups:
            for i in ix:
                composite[i] = rows[rule[s]].rows[i]
        out[name] = (cfg, tuple(composite))
        labels.append((name, tuple((s, rule[s]) for s, _ in groups)))

    emit("conditional", first)
    for j, a in enumerate(valid):
        if a not in fixed:
            # Preserve each attainable per-world optimum by replacing only
            # those cells where this particular continuation fails quality.
            repaired = {s: a if a in menu else first[s] for s, menu in options.items()}
            emit(f"conditional_support_{j}", repaired)
    return out, scope | {
        "status": "OPTIMAL_CONDITIONAL",
        "cells": labels[0][1],
        "representatives": tuple(labels),
        "fallback": fallback,
        "signed_world_best": tuple(map(str, best)),
        "signed_adaptive": str(optimum),
        "signed_overall": str(overall),
        "optimal_rules": opt_rules,
        "blocking_signals": tuple(s for s, cell in values.items() if max(cell.values()) < 0)
        if selection.mode in ("regret", "common")
        else (),
        "comparison": "ties, gaps and conflict rows of the materialized representatives only",
    }
