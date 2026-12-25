"""Local cal surfaces. Only public lengths and per-task frozen statistics enter quotes."""

from collections import Counter
from fractions import Fraction as Q
from math import isclose

from round6.adapters.portable import TIERS, first_cids, open_cal
from round6.runtime.ledger import NS, debit
from round6.statistics.behavior import (
    Behavior,
    RateBand,
    compressed_rate,
    price_intervals,
    stable_prices,
)

from system.v2.costs import CostModel
from system.v2.data import WORKLOAD_TASKS

WIDTHS = (1, 4, 8, 16, 32)
PROFILES = {"bal": (2, 1), "hp": (2, 5), "hr": (6, 1)}
NAMES = dict(zip(TIERS, ("0.8", "2", "4", "9"), strict=True))


def quote(costs, actions):
    if not actions:
        return 0
    prices = costs.wave(actions)
    assert len(prices) == len(actions) and all(v > 0 for v in prices.values())
    return sum(map(debit, prices.values()))


def endpoints(plans):
    # Independent intersection of all linear inequalities. Also handles ties.
    out = {}
    for i, (g, c) in plans.items():
        lo, hi = Q(0), None
        for h, d in plans.values():
            if d > c:
                lo = max(lo, (h - g) / (d - c))
            elif d < c:
                h0 = (g - h) / (c - d)
                hi = h0 if hi is None else min(hi, h0)
            elif h > g:
                hi = Q(-1)
        if hi is None or lo <= hi:
            out[i] = (lo, hi)
    return out


def shift_radius(points, density, incumbent, a, f):
    """Extra sensitivity check, not a statistical interval or an estimated drift."""
    ref = TIERS[-1]
    ci = points[incumbent][1]
    out = {}
    for j, v in density.items():
        if j == incumbent:
            continue
        cj = points[j][1]
        d = density[incumbent] - v
        harm = max(0, a / cj - a / ci) if incumbent == ref else max(a / cj, f / ci)
        out[j] = d / (d + harm) if d else Q(0)
    return out


def frequency(rate, n):
    value = Q(round(rate * n), n)
    assert n > 0 and n < 2**45 and float(value) == rate
    return value


def direct(sl, width, label):
    cat, p = sl.catalog, sl.catalog.selectivity_prior
    a, f = PROFILES[label]
    assert 0 < p < 1
    pi = frequency(p, cat.selectivity_n)
    model, costs = Behavior(cat), CostModel(sl.surface)
    plans = {"stop": (Q(0), Q(0))}
    bands = {"stop": RateBand(0, (0, 0), (0, 0))}
    rates = {}
    for t in TIERS:
        rows = [x for x in sl.bundle.actions if x.tier == t and x.kind == "S0"]
        assert len(rows) == 32 and len(rows) % width == 0
        ns = sum(quote(costs, rows[j : j + width]) for j in range(0, len(rows), width))
        assert ns == sum(
            debit(sl.surface.call_cost(t, "S0", x.tokens, wave_size=width)) for x in rows
        )
        c = Q(ns, len(rows) * NS)
        v = model.scan(t, p, a, f)
        assert isclose(v.gain, a * p * v.accept_y1 - f * (1 - p) * v.accept_y0, abs_tol=1e-14)
        tp, fp = (
            frequency(z, len(cat.signal[t][y]) if t != cat.ref_tier else 1)
            for y, z in ((1, v.accept_y1), (0, v.accept_y0))
        )
        gain = a * pi * tp - f * (1 - pi) * fp
        assert isclose(gain, v.gain, rel_tol=1e-14, abs_tol=1e-14)
        plans[t] = gain, c
        if t == cat.ref_tier:
            h, b = (1, 1), (0, 0)
        else:
            h, b = (
                compressed_rate(cat.signal[t][y], 1000, a, f, 0, score_error=1e-6) for y in (1, 0)
            )
        bands[t] = RateBand(c, h, b)
        rates[t] = (tp, fp)
    prices = price_intervals(plans)
    assert prices == endpoints(plans)
    robust = stable_prices(bands, (pi, pi), a, f, 0)
    # Positive gains always exist here because the reference tier can be bought.
    density = {t: plans[t][0] / plans[t][1] for t in TIERS}
    best = max(density.values())
    leaders = tuple(t for t in TIERS if density[t] == best)
    assert prices["stop"] == (best, None)
    # Price support and a cost cap are different optimization questions.
    floor = {}
    ideal = plans[TIERS[-1]][0]
    for t, (g, c) in plans.items():
        # first and last normalized tolerances at which no cheaper choice qualifies
        threshold = (ideal - g) / ideal
        bound = min(((ideal - h) / ideal for h, d in plans.values() if d < c), default=None)
        if bound is None or threshold < bound:
            floor[t] = (threshold, bound)
    assert "stop" in floor
    switch = {}
    for t in TIERS:
        alt = max(Q(0), *(density[u] for u in TIERS if u != t))
        switch[t] = max(Q(0), density[t]) / alt if alt else None
        if switch[t]:
            assert density[t] == switch[t] * alt

    # Conditional on the compression model only. Use a one-sided lower bound on
    # the winner and upper bounds on all competitors, without uniqueness at ties.
    def density_bound(t, side):
        band = bands[t]
        tp, fp = band.accept_y1[side], band.accept_y0[1 - side]
        return (a * pi * Q(tp) - f * (1 - pi) * Q(fp)) / plans[t][1]

    safe = tuple(
        t for t in TIERS if density_bound(t, 0) >= max(density_bound(u, 1) for u in TIERS if u != t)
    )
    return {
        "points": plans,
        "rates": rates,
        "density": density,
        "leaders": leaders,
        "shift": shift_radius(plans, density, leaders[0], a, f),
        "safe": safe,
        "price": prices,
        "robust": {k: v.always for k, v in robust.items()},
        "floor": floor,
        "switch": switch,
    }


def all_curves():
    out = {}
    for task in sorted(WORKLOAD_TASKS):
        sl = open_cal(task, first_cids(task, 32))
        assert not sl.bundle.observations and not sl.backend.used
        out[task] = {
            "projection": dict(sl.bundle.provenance)["projection"],
            "catalog": sl.catalog.version,
            "surface": sl.surface.version,
            "p": sl.catalog.selectivity_prior,
            "points": {(label, w): direct(sl, w, label) for label in PROFILES for w in WIDTHS},
        }
        assert not sl.backend.used and not sl.backend.spent
    return out


def codes(plans):
    return "/".join(NAMES.get(t, t) for t in plans)


def summary(all_rows):
    print("tasks", len(all_rows))
    for label in PROFILES:
        for w in WIDTHS:
            cells = [r["points"][label, w] for r in all_rows.values()]
            print(
                label,
                w,
                dict(Counter(codes(c["leaders"]) for c in cells)),
                "compression sufficient",
                sum(bool(c["safe"]) for c in cells),
            )

    def changed(seq):
        return len({c["leaders"] for c in seq}) > 1

    for name, unique in (
        ("profile", [(p, 32) for p in PROFILES]),
        ("width", [("bal", w) for w in WIDTHS]),
    ):
        print(name, [t for t, r in all_rows.items() if changed([r["points"][i] for i in unique])])
    for task, r in all_rows.items():
        print(
            task,
            *[codes(r["points"][label, w]["leaders"]) for label in PROFILES for w in WIDTHS],
            "max_cost_factor",
            *[
                float(r["points"]["bal", 32]["switch"][t] or 0)
                if r["points"]["bal", 32]["switch"][t] is not None
                else "inf"
                for t in TIERS
            ],
        )


if __name__ == "__main__":
    summary(all_curves())
