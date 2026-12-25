"""Conditional catalog sensitivity. One marginal comparison, zero request-level reads."""

from bisect import bisect_right
from math import isfinite

from ..adapters.portable import load_catalog, load_surface
from .behavior import (
    Behavior,
    MissingEvidence,
    RateBand,
    compressed_rate,
    price_intervals,
    stable_prices,
)


def surface(
    task,
    *,
    tokens,
    width,
    price,
    A=2.0,
    F=1.0,
    mu=0.0,
    pi=None,
    low=None,
    frozen=None,
    prevalence=None,
):
    if type(width) is not int or not 1 <= width <= 64 or type(tokens) is not int or tokens <= 0:
        raise ValueError("positive token length and a width in [1,64] required")
    if not isfinite(price) or price < 0:
        raise ValueError("invalid marginal resource price")
    if (low is None) != (frozen is None) or (
        low is not None and (pi is None or prevalence is not None)
    ):
        raise ValueError("conditional upgrades require low, frozen p0 and current posterior pi")
    cat, tariff = load_catalog(task), load_surface()
    model = Behavior(cat)
    if low is not None and low not in model.tiers[:-1]:
        raise ValueError("expected an upgradable tier")
    p = cat.selectivity_prior if pi is None else pi
    band = tuple(prevalence) if prevalence is not None else (p, p)
    if len(band) != 2 or not 0 <= band[0] <= p <= band[1] <= 1:
        raise ValueError("prevalence interval must contain current p")
    options = {"keep": (0.0, 0.0)}
    bands = {"keep": RateBand(0.0, (0, 0), (0, 0))}
    details = {}
    unavailable = {}
    for t in model.tiers:
        if low is not None and model.tiers.index(t) <= model.tiers.index(low):
            continue
        if tokens >= tariff.tables[t].context_limit:
            unavailable[t] = "overflow"
            continue
        try:
            value = (
                model.scan(t, p, A, F, mu)
                if low is None
                else model.upgrade(low, t, frozen, p, A, F, mu)
            )
        except MissingEvidence as exc:
            unavailable[t] = str(exc)
            continue
        cost = tariff.call_cost(t, "S0", tokens, wave_size=width)
        if cost <= 0 or not isfinite(cost):
            raise ValueError("missing marginal price")
        if t == cat.ref_tier:
            rates = [(x, x) for x in (value.accept_y1, value.accept_y0)]
        else:
            if low is None:
                row, capacity = cat.signal[t], 1000
            else:
                table = cat.transitions[low, t]
                j = min(len(table.hi) - 1, bisect_right(table.edges, frozen) - 1)
                row, capacity = table.hi[j], 300
            rates = [
                compressed_rate(row.get(y, ()), capacity, A, F, mu, score_error=1e-6)
                for y in (1, 0)
            ]
        bands[t] = RateBand(cost, *rates, was_in=value.was_in)
        options[t] = (value.gain, cost)
        details[t] = {
            "gain": value.gain,
            "price_s": cost,
            "density": value.gain / cost,
            "delta_tp": value.delta_tp,
            "delta_fp": value.delta_fp,
            "source": value.source,
            "counts": (value.n1, value.n0),
            "was_in": value.was_in,
        }
    points = price_intervals(options)
    stability = stable_prices(bands, band, A, F, mu)

    def interval(v):
        return None if v is None else [float(v[0]), None if v[1] is None else float(v[1])]

    def winners(regions):
        return [
            k
            for k, r in regions.items()
            if r is not None and r[0] <= price and (r[1] is None or price <= r[1])
        ]

    return {
        "scope": "local cal representation, conditional on valid direct evidence and fixed mu",
        "task": task,
        "catalog": cat.version,
        "surface": tariff.version,
        "reference": cat.reference,
        "tokens": tokens,
        "width": width,
        "A": A,
        "F": F,
        "mu": mu,
        "p": p,
        "prevalence": band,
        "low": low,
        "frozen": frozen,
        "lambda": price,
        "unpriced": unavailable,
        "tiers": details,
        "point_winners": winners(points),
        "stable_winners": winners({k: v.always for k, v in stability.items()}),
        "price_intervals": {
            k: {
                "point": interval(points.get(k)),
                "always": interval(v.always),
                "possible": interval(v.possible),
            }
            for k, v in stability.items()
        },
    }
