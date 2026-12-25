"""Bounds for calibrated gates. A branch and a direct judgment have different roles."""

from math import fsum

from ..statistics.behavior import MissingEvidence
from ..statistics.groups import noisy_linear, quota_envelope, recover
from ..statistics.mixed_groups import mixed_bounds


def gate_terms(planner, a, recourse, bucket, lower, upper):
    b, e = planner.b, planner.e
    stats = b.cat.structure(a.kind, a.tier, a.k)
    if stats is None:
        raise MissingEvidence("no joint gate statistics")
    key = (a.kind, a.tier, a.k)
    if key not in planner.gate_stats:
        try:
            planner.gate_stats[key] = recover(stats)
        except MissingEvidence:
            if a.tier != b.ref:
                raise
            planner.gate_stats[key] = None
    summary = planner.gate_stats[key]
    k = len(a.members)
    if summary is None or k != stats.k:
        if a.tier != b.ref:
            raise MissingEvidence("need length-specific noisy history")
        low = mixed_bounds(
            stats, k, lower, (0.0, recourse.single_min, recourse.full_cost), reference=b.ref
        )
        high = mixed_bounds(
            stats, k, upper, (0.0, recourse.single_max, recourse.full_cost), reference=b.ref
        )
        return (
            low.value[0],
            high.value[1],
            low.cost[0],
            high.cost[1],
            {"law": "length_margins", "n_min": low.min_groups, "n_max": low.max_groups},
        )
    full = summary.weight(2) * recourse.full_cost
    c_lo = full + summary.weight(1) * recourse.single_min
    c_hi = full + summary.weight(1) * recourse.single_max
    if a.tier == b.ref:
        lo = quota_envelope(stats, summary, lower)[0]
        hi = quota_envelope(stats, summary, upper)[1]
    elif planner.r.eligibility == "reference" or planner.q.K == 0:
        lo = hi = 0.0
    else:
        lo = hi = noisy_linear(b, stats, summary, e.theta(bucket, a.tier))
    return lo, hi, c_lo, c_hi, {"law": summary.recovered, "by_class": summary.branches}


def gate_range(planner, actions, recourses, bucket):
    k, m = len(actions[0].members), len(actions)
    if (
        actions[0].tier != planner.b.ref
        and planner.r.eligibility == "direct"
        and planner.q.K
        and len(planner.e.store.index._pos) + m * k > planner.q.K
    ):
        raise MissingEvidence("need noisy joint quota outcomes")
    values = planner.reference_values(k * m)
    lower = tuple(values[m * j] / m for j in range(k + 1))
    upper = tuple(values[: k + 1])
    parts = []
    for a, rec in zip(actions, recourses, strict=True):
        cache_key = (
            a.kind,
            a.tier,
            a.k,
            k,
            bucket,
            lower,
            upper,
            rec.single_min,
            rec.single_max,
            rec.full_cost,
        )
        term = planner.rate_cache.get(cache_key)
        if term is None:
            term = gate_terms(planner, a, rec, bucket, lower, upper)
            planner.rate_cache[cache_key] = term
        if planner.history is not None and a.tier == planner.b.ref:
            empirical = planner.history.quote(bucket, a, rec, lower, upper)
            if empirical is not None:
                term = empirical.blend(term)
        parts.append(term)
    lo, hi, c_lo, c_hi = (fsum(p[j] for p in parts) for j in range(4))
    if actions[0].tier == planner.b.ref:
        hi = min(hi, float(values[-1]))
    facts = parts[0][-1]
    if m > 1 and "history" in facts:
        facts = {
            "law": facts["law"],
            "history_n": facts["history"]["n"],
            "sample_weight": facts["history"]["sample_weight"],
            "sample_fallback_s": fsum(x[-1]["history"]["fallback_s"] for x in parts),
        }
    return lo, hi, c_lo, c_hi, facts


def joint_lower(planner, actions, recourses, bucket, fee, price):
    """T129 at the *same* branch law for benefit and fallback expenditure.

    The quota lower payoff f(m*j)/m is valid for any coupling of the m
    counts. Worst single-confirmation prices and separate fallback batches
    stay conservative. The marginal price is held fixed during the test.
    """
    m, k = len(actions), len(actions[0].members)
    values = planner.reference_values(m * k)
    lower = tuple(values[m * j] / m for j in range(k + 1))
    a = actions[0]
    stats = planner.b.cat.structure(a.kind, a.tier, a.k)
    terms = []
    for a, rec in zip(actions, recourses, strict=True):
        key = ("joint", a.kind, a.tier, a.k, k, lower, rec.single_max, rec.full_cost, price)
        if key not in planner.rate_cache:
            planner.rate_cache[key] = mixed_bounds(
                stats,
                k,
                lower,
                (0.0, rec.single_max, rec.full_cost),
                reference=planner.b.ref,
                price=price,
            ).net[0]
        value = planner.rate_cache[key]
        if planner.history is not None:
            empirical = planner.history.quote(bucket, a, rec, lower, lower)
            if empirical is not None:
                value = empirical.net(value, price)
        terms.append(value)
    return fsum((*terms, -price * fee))
