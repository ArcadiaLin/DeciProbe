"""T136. One paid pilot followed by a deterministic policy per observable cell.

The quality floor is on a single weighted expectation. Only physical validity
is tested row by row. The caller supplies complete, aligned, paid-policy rows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as F

from .information import inspect_pilots
from .robust import Selection


@dataclass(frozen=True, slots=True)
class _State:
    slack: F
    score: F
    parent: int
    name: str


def _check(selection, controls, signals):
    if not isinstance(selection, Selection) or selection.mode != "expected":
        raise ValueError("expected risk mode required")
    if selection.probabilities is None or (
        (selection.utility_floor is None) == (selection.epsilon_ref is None)
    ):
        raise ValueError("supply probabilities and exactly one expectation floor")
    return inspect_pilots(selection, controls, signals)


def _advance(previous, choices, min_remaining, max_remaining):
    # previous and choices are lexically ordered. Exact numerical ties keep
    # the earliest history without copying a full reaction table per state.
    buckets = {}
    for parent, node in enumerate(previous):
        for name, dq, dz in choices:
            q = node.slack + dq
            if q + max_remaining < 0:
                continue
            z = node.score + dz
            # Above this threshold every possible suffix meets the floor.
            key = min(q, -min_remaining)
            other = buckets.get(key)
            if other is None or (z, q) > (other.score, other.slack):
                buckets[key] = _State(q, z, parent, name)
    keep = []
    for node in sorted(buckets.values(), key=lambda x: x.slack, reverse=True):
        if not keep or node.score > keep[-1].score:
            keep.append(node)
    return sorted(keep, key=lambda x: (x.parent, x.name))


def _show(x):
    return None if x is None else str(x)


def solve(selection, controls, signals, *, max_states):
    """Optimize the conditional branch table or return an explicit scoped obstruction.

    max_states counts all attempted prefix extensions before dominance pruning.
    A layer is started only when its entire expansion fits. On interruption no
    partial policy is returned and the original qualified menu is untouched.
    """
    if type(max_states) is not int or max_states < 0:
        raise ValueError("explicit nonnegative integer max_states required")
    rows, groups = _check(selection, controls, signals)
    weights = selection.probabilities
    names = sorted(name for name in controls if not rows[name].invalid)
    sign = 1 if selection.goal == "utility" else -1
    eligible = {p.name: sign * p.metric for p in rows.values() if p.qualified}
    fixed = max((n for n in names if n in eligible), key=eligible.get, default=None)
    paid = eligible.get(fixed)
    outside = max((v for n, v in eligible.items() if n not in controls), default=None)
    info = {
        "metric": selection.metric,
        "score_sign": sign,
        "cost_unit": "gpu_s",
        "tie_rule": "maximum_quality_margin_then_name_sequence_by_sorted_signal",
        "cells": (),
        "weighted_cells": (),
        "conditional_feasible": False,
        "signal_cells": len(groups),
        "physical": tuple(names),
        "excluded": {n: rows[n].invalid for n in sorted(controls) if rows[n].invalid},
        "fixed": fixed,
        "signed_fixed": _show(paid),
        "best_other": _show(outside),
        "prefix_gap": _show(outside - paid) if outside is not None and paid is not None else None,
        "signed_adaptive": None,
        "information": None,
        "net": None,
        "quality_margin": None,
        "max_quality_margin": None,
        "restored_feasibility": False,
        "restored_pilot_feasibility": False,
        "original_winner": selection.name,
        "off_support": None,
        "max_states": max_states,
        "states": 0,
        "peak_frontier": 0,
        "processed_cells": 0,
        "signed_lower": None,
        "signed_upper": None,
    }
    if not names:
        return None, None, info | {"status": "NO_PHYSICAL_CONTINUATION"}
    scores = {n: rows[n].signed(selection.goal) for n in names}
    cells = []
    for _, indices in groups:
        cells.append(
            tuple(
                (
                    n,
                    sum((weights[i] * rows[n].quality_slacks[i] for i in indices), F()),
                    sum((weights[i] * scores[n][i] for i in indices), F()),
                )
                for n in names
            )
        )

    # All weights here are unconditional. Zero-mass cells remain in the table.
    r = len(cells)
    low, high, ceiling = ([F()] * (r + 1) for _ in range(3))
    witness = F()
    for j in reversed(range(r)):
        best_q, best_z = max((q, z) for _, q, z in cells[j])
        low[j] = low[j + 1] + min(q for _, q, _ in cells[j])
        high[j] = high[j + 1] + best_q
        ceiling[j] = ceiling[j + 1] + max(z for _, _, z in cells[j])
        witness += best_z
    info["max_quality_margin"] = str(high[0])
    if high[0] < 0:
        return None, None, info | {"status": "NO_FEASIBLE_CONDITIONAL"}
    # The maximum-margin policy and every qualifying fixed pilot are feasible.
    # They provide numerical lower bounds even if planning is interrupted.
    info["conditional_feasible"] = True
    info["signed_lower"] = str(witness if paid is None else max(witness, paid))
    layers = [[_State(F(), F(), -1, "")]]
    info["peak_frontier"] = 1
    for j, choices in enumerate(cells):
        needed = len(layers[-1]) * len(choices)
        if info["states"] + needed > max_states:
            upper = max(x.score for x in layers[-1]) + ceiling[j]
            return (
                None,
                None,
                info
                | {
                    "status": "STATE_LIMIT",
                    "signed_upper": str(upper),
                    "next_layer_states": needed,
                },
            )
        frontier = _advance(layers[-1], choices, low[j + 1], high[j + 1])
        layers.append(frontier)
        info["states"] += needed
        info["peak_frontier"] = max(info["peak_frontier"], len(frontier))
        info["processed_cells"] = j + 1

    # The last threshold is zero, so all feasible terminals are in one bucket.
    (best,) = layers[-1]
    node = best
    path = []
    for j in reversed(range(r)):
        path.append(node.name)
        node = layers[j][node.parent]
    assigned = dict(zip((s for s, _ in groups), reversed(path), strict=True))
    weighted = []
    for (signal, indices), choices in zip(groups, cells, strict=True):
        name = assigned[signal]
        q, z = next((q, z) for n, q, z in choices if n == name)
        weighted.append(
            {
                "signal": signal,
                "plan": name,
                "worlds": len(indices),
                "mass": str(sum((weights[i] for i in indices), F())),
                "weighted_quality_slack": str(q),
                "weighted_score": str(z),
            }
        )
    reactions = tuple((s, controls[n].route_tiers) for s, n in assigned.items())
    signature = signals[names[0]]
    composite = tuple(rows[assigned[s]].rows[i] for i, s in enumerate(signature))
    # A deterministic fallback makes the program total, without extending
    # its expected quality certificate to signals outside the modeled support.
    fallback = fixed or max(names, key=lambda n: rows[n].quality_margin)
    new = replace(controls[fallback], reactions=reactions)
    return (
        new,
        composite,
        info
        | {
            "status": "OPTIMAL",
            "cells": tuple(assigned.items()),
            "weighted_cells": tuple(weighted),
            "off_support": fallback,
            "quality_margin": str(best.slack),
            "signed_adaptive": str(best.score),
            "signed_lower": str(best.score),
            "signed_upper": str(best.score),
            "information": _show(best.score - paid) if paid is not None else None,
            "net": _show(best.score - outside) if outside is not None else None,
            "restored_feasibility": not eligible,
            "restored_pilot_feasibility": fixed is None,
        },
    )
