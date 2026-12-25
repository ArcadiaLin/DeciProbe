"""Conditional two-output and quality tests. The queries have already ended."""

from fractions import Fraction
from math import gcd

import numpy as np
from sampling import cert, exact, least


def bound_bill(costs, k):
    """Bounds for any k unknown unique references; upper for at most k.

    Upper pays separate full-width blocks and one tail. Minimum across
    schedules is taken for each exact count before maximizing over counts.
    """
    if not k:
        return 0, 0
    k = min(k, len(costs))
    low = int(np.sort(costs.min(1))[:k].sum())
    if k <= 5:
        upper = int(np.sort(costs[:, 0])[-k:].sum())
        return low, upper
    j = np.arange(k + 1)
    best = np.full(k + 1, 2**62, dtype=np.int64)
    tail = [0]
    for w in range(1, 1 + min(k, costs.shape[1])):
        ordered = np.sort(costs[:, w - 1])[::-1]
        prefix = np.concatenate(([0], np.cumsum(ordered[:k])))
        tail.append(int(prefix[w]))
        if w in (1, 4, 8, 16, 32, 64) or w == k:
            best = np.minimum(best, prefix[j - j % w] + np.asarray(tail)[j % w])
    assert low <= best[k] and np.max(best) <= costs[:, 0].sum()
    return low, int(np.max(best))


def prefix_to(weights, amount):
    if amount <= 0:
        return 0
    if sum(weights) < amount:
        return None
    return int(np.cumsum(sorted(weights, reverse=True)).searchsorted(amount) + 1)


def ticket_design(lower, weights, margin=1, alpha=Fraction(1, 20)):
    """No hidden bits. Favorable tickets each contribute the same integer step.

    Inputs are the guaranteed lower score, absolute integer slopes on unknown
    bits, and a predeclared tolerated separation. A tie does not count as an error.
    """
    assert margin >= 1
    weights = np.asarray(weights, dtype=np.int64)
    assert np.all(weights > 0)
    width = int(weights.sum())
    if lower + width < margin:
        return {"k": 0, "choose": "second"}
    if lower > -margin:
        return {"k": 0, "choose": "first"}
    step = gcd(*np.unique(weights).tolist())
    n = width // step
    h = (margin - lower + step - 1) // step
    l = (-margin - lower) // step
    assert 0 <= l < h <= n
    k = least(n, h, l, alpha)
    test = exact(n, h, l, k)
    return {
        "k": k,
        "choose": "sample",
        "step": step,
        "n": n,
        "h": h,
        "l": l,
        "cut": test.cut,
        "high_at_cut": test.high_at_cut,
        "risk": test.error,
    }


def resolution(lower, weights, draws=4, alpha=Fraction(1, 20)):
    # Smallest integer m with both sides possible and certified error at most
    # alpha by this ticket design. None means no nontrivial such threshold.
    width = int(weights.sum())
    last = min(-lower, width + lower)
    if last < 1:
        return None
    step = gcd(*np.unique(weights).tolist())
    n = width // step
    left, right = 0, last + 1
    while right - left > 1:
        g = (left + right) // 2
        h = (g - lower + step - 1) // step
        l = (-g - lower) // step
        if exact(n, h, l, min(n, draws)).error <= alpha:
            right = g
        else:
            left = g
    return right if right <= last else None


def analyze(d, coefficients, labels, paid, price, scale, *, sample=True):
    # D is a signed integral margin; a positive value favors the first action.
    # Coefficients give D(Y_i=1)-D(Y_i=0) in the same integer units.
    active = (~paid) & (coefficients != 0)
    weights = np.abs(coefficients[active])
    favor = (coefficients[active] > 0) == (labels[active] == 1)
    positive = int(weights[favor].sum())
    width = int(weights.sum())
    lo = d - positive
    hi = lo + width
    assert lo <= d <= hi
    out = {
        "difference": d / scale,
        "lo": lo / scale,
        "hi": hi / scale,
        "d": d,
        "scale": scale,
        "low_raw": lo,
        "high_raw": hi,
        "paid": int(paid.sum()),
        "relevant": int(np.count_nonzero(coefficients)),
        "unknown": int(active.sum()),
        "opposite_possible": lo < 0 < hi,
        "strict_identified": (lo > 0 or hi < 0),
        "radius_paired": abs(d) / width if width else None,
    }
    # Full sign test at the smallest nonzero integer margin. Unlike the
    # retrospective pair below, this design does not use the actual gap.
    if sample:
        t = ticket_design(lo, weights)
        sensitive = resolution(lo, weights)
        out.update(
            strict_upper_k=t["k"],
            strict_upper_unique=min(t["k"], len(weights)),
            ticket_four_threshold=sensitive / scale if sensitive else None,
        )
    if not d:
        return out, []
    good = favor if d > 0 else ~favor
    positive_good = weights[good].tolist()
    m = abs(d)
    total = sum(positive_good)
    cover = prefix_to(positive_good, total - m + 1)
    assert cover is not None
    out.update(
        {
            "radius_one_sided": m / total if total >= m else None,
            "flips_to_weak": prefix_to(positive_good, m),
            "flips_to_reverse": prefix_to(positive_good, m + 1),
            "reveal_for_strict": cover,
            "reveal_lower_ns": int(np.sort(price[active][good].min(1))[:cover].sum())
            if cover
            else 0,
        }
    )
    if not sample or total < 2 * m:
        return out, []
    # Test the separated hypotheses D >= m, D <= -m. Exactly sample a
    # uniform set of virtual tickets. Every ticket costs at most one label.
    plan = ticket_design(lo, weights, m)
    out.update(cert("upper_", plan["n"], plan["h"], plan["l"]))
    out["ticket_weight"] = plan["step"]
    k = out["upper_k"]
    out["upper_unique"] = min(k, len(weights))
    out["upper_ns"] = bound_bill(price[active], k)[1]
    # All other labels and both frozen execution paths are granted in each
    # lower-bound subproblem. Only a single equal-weight stratum varies.
    strata = []
    for weight in sorted(map(int, np.unique(weights))):
        stratum = weights == weight
        count = int(stratum.sum())
        won = int(good[stratum].sum())
        other = won - (2 * m + weight - 1) // weight
        if other < 0:
            continue
        k0 = least(count, won, other)
        assert k0 <= out["upper_unique"]
        p = price[active][stratum]
        cheaper = np.sort(p.min(1))
        first = np.sort(p[:, 0])
        strata.append(
            {
                "weight": weight,
                **cert("lower_", count, won, other),
                "lower_ns": int(cheaper[:k0].sum()),
                "lower_serial_ns": int(first[:k0].sum()),
            }
        )
    # In the absence of an equal-weight witness, the opposite completion
    # still forces one observation for any error target below 1/2.
    out.update(
        {
            "strata": len(strata),
            "lower_ns": max((r["lower_ns"] for r in strata), default=int(price[active].min())),
            "lower_serial_ns": max(
                (r["lower_serial_ns"] for r in strata), default=int(price[active, 0].min())
            ),
            "lower_k": max((r["lower_k"] for r in strata), default=1),
            "worst_risk4": max((r["lower_risk4"] for r in strata), default=None),
        }
    )
    assert out["lower_ns"] <= out["upper_ns"]
    return out, strata
