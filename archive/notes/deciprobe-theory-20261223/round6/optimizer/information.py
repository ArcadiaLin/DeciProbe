"""T131. A priced pilot followed by an observation-measurable tier menu."""

from collections.abc import Mapping
from dataclasses import replace

from ..contracts.query import Controls
from .robust import Selection, select


def inspect_pilots(selection, controls, signals):
    """Check the common deterministic prefix, signal cells and exact outcome table."""
    if not isinstance(selection, Selection):
        raise TypeError("invalid strategy comparison")
    # The joint program uses even those assessments without individual metrics.
    # Revalidate the full menu so stale flags never authorize a continuation.
    rows = {p.name: p for p in selection.plans}
    if len(rows) != len(selection.plans) or selection != select(
        {name: p.rows for name, p in rows.items()},
        mode=selection.mode,
        baseline=selection.baseline,
        goal=selection.goal,
        probabilities=selection.probabilities,
        utility_floor=selection.utility_floor,
        epsilon_ref=selection.epsilon_ref,
    ):
        raise ValueError("inconsistent selection")
    if (
        not isinstance(controls, Mapping)
        or not controls
        or not isinstance(signals, Mapping)
        or not set(controls) <= rows.keys() & signals.keys()
    ):
        raise ValueError("need registered pilot controls and matching signal vectors")
    names = sorted(controls)
    template = controls[names[0]]
    signature = None
    aliases = {}
    for name in names:
        x = controls[name]
        if (
            not isinstance(x, Controls)
            or not x.probe
            or x.reactions
            or x.access == "paid"
            or x.cpu_ms is not None
            or replace(x, route_tiers=template.route_tiers) != template
        ):
            raise ValueError("require a common deterministic paid prefix, varying only route_tiers")
        allowed = set(x.tiers)
        pilot = () if x.probe_tier is None else (x.probe_tier,)
        if any(type(t) is not str or not t for t in (*x.tiers, *x.route_tiers, *pilot)) or (
            allowed and not {*x.route_tiers, *pilot} <= allowed
        ):
            raise ValueError("tier outside the declared menu")
        # Planner.bind treats route_tiers as a membership mask.
        menu = frozenset(x.route_tiers or x.tiers)
        if aliases.setdefault(menu, rows[name].rows) != rows[name].rows:
            raise ValueError("identical continuations cannot have different outcomes")
        vector = signals[name]
        if (
            type(vector) not in (tuple, list)
            or len(vector) != len(rows[name].rows)
            or any(
                type(s) is not tuple
                or len(s) > x.probe
                or any(type(v) is not int or v not in (-1, 0, 1) for v in s)
                for s in vector
            )
        ):
            raise ValueError("invalid paid signal vector")
        if signature is None:
            signature = tuple(vector)
        elif tuple(vector) != signature:
            raise ValueError("unmatched pilots")
    cells = {}
    for i, signal in enumerate(signature):
        cells.setdefault(signal, []).append(i)
    return rows, sorted(cells.items())


def condition(selection, controls, signals):
    """All changes below are signed so larger is better, including cost and regret."""
    if selection.mode == "expected" and (
        selection.utility_floor is not None or selection.epsilon_ref is not None
    ):
        raise ValueError("an expected floor couples signal cells, use the unsplit portfolio")
    if selection.status not in {"COMMON_OPTIMUM", "OPTIMAL", "NEED_PREFERENCE_OR_SIGNAL"}:
        raise ValueError("resolve missing support, feasibility or preferences first")
    checked, grouped = inspect_pilots(selection, controls, signals)
    # An invalid policy is excluded even when its bad world has probability
    # zero. This does not invalidate a different policy on the same prefix.
    excluded = tuple(sorted(name for name in controls if checked[name].invalid))
    names = sorted(controls.keys() - set(excluded))
    if not names:
        return None, None, {"status": "NO_PHYSICAL_CONTINUATION", "excluded_physical": excluded}
    rows = {p.name: p for p in selection.plans if p.qualified}
    if not set(names) <= rows.keys():
        raise ValueError("world-specific quality requires cell-level qualification")
    groups = dict(grouped)
    n = len(signals[names[0]])

    def rewards(p):
        if selection.mode in ("common", "regret"):
            return tuple(-x for x in p.regret)
        if selection.mode == "protect":
            return p.improvement
        return p.signed(selection.goal)

    def aggregate(pairs):
        if selection.mode == "expected":
            return sum(x * selection.probabilities[i] for i, x in pairs)
        return min(x for _, x in pairs)

    def score(name, chosen):
        xs = rewards(rows[name])
        return aggregate((i, xs[i]) for i in chosen)

    fixed = max(names, key=lambda name: score(name, range(n)))
    assignment = {}
    cells = []
    for sig, ix in groups.items():
        winner = max(names, key=lambda name: score(name, ix))
        cells.append((sig, winner, controls[winner].route_tiers))
        assignment.update(dict.fromkeys(ix, winner))
    composite = tuple(rows[assignment[i]].rows[i] for i in range(n))
    actual = aggregate((i, rewards(rows[assignment[i]])[i]) for i in range(n))
    paid = score(fixed, range(n))
    rivals = {name: score(name, range(n)) for name in rows if name not in controls}
    outside = max(rivals.values()) if rivals else None
    record = {
        "cells": tuple((sig, name) for sig, name, _ in cells),
        "excluded_physical": excluded,
        "fixed": fixed,
        "metric": selection.metric,
        "signed_adaptive": str(actual),
        "signed_fixed": str(paid),
        "information": str(actual - paid),
        "best_other": str(outside) if rivals else None,
        "prefix_gap": str(outside - paid) if rivals else None,
        "net": str(actual - outside) if rivals else None,
    }
    new = replace(controls[fixed], reactions=tuple((sig, menu) for sig, _, menu in cells))
    return new, composite, record
