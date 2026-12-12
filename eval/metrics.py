"""Post-freeze reporting. All utility values are totals, including epsilon."""

from collections import Counter
from dataclasses import dataclass
from math import fsum, isfinite

from system.contracts import RunOutcome

from .loaders import EvalTruth

OBJECTIVES = {"U_bal": (1, 1, 1), "U_hp": (1, 5, 1), "U_hr": (1, 1, 5), "U_htp": (3, 1, 1)}
_CANONICAL_SHORT_TIERS = {
    "0.8b": "tdec_0p8b",
    "0p8b": "tdec_0p8b",
    "2b": "tdec_2b",
    "4b": "tdec_4b",
    "9b": "tdec_9b",
}


def _tier_name_matches(expected: str, tier: str) -> bool:
    if tier == expected:
        return True
    mapped = _CANONICAL_SHORT_TIERS.get(expected.lower())
    return mapped is not None and tier.lower() == mapped


def _expected_top_k(outcome: RunOutcome) -> tuple[str, ...]:
    q = outcome.contract
    order = []
    for d in outcome.decisions:
        if not d.eligible or d.probability is None or (d.source == "prior" and not q.allow_prior):
            continue
        if q.gain(d.probability) >= -1e-15:
            order.append((-d.probability, d.candidate_id))
    return tuple(cid for _, cid in sorted(order)[: q.limit])


def _is_complete_s0_reference(outcome: RunOutcome, expected_tier: str | None = None) -> bool:
    if outcome.stop_reason != "complete" or outcome.pending or not outcome.decisions:
        return False
    dispatched = [a for w in outcome.traces for a in w.dispatched]
    if not dispatched or any(a.kind != "S0" for a in dispatched):
        return False
    tiers = {a.tier for a in dispatched}
    if len(tiers) != 1:
        return False
    tier = next(iter(tiers))
    if expected_tier is not None and not _tier_name_matches(expected_tier, tier):
        return False
    by_cid = {}
    for a in dispatched:
        if len(a.members) != 1 or a.members[0] in by_cid:
            return False
        by_cid[a.members[0]] = a.key
    if by_cid.keys() != {d.candidate_id for d in outcome.decisions}:
        return False
    if not all(
        d.source == "S0"
        and d.probability is not None
        and d.eligible
        and d.dependencies == (by_cid[d.candidate_id],)
        for d in outcome.decisions
    ):
        return False
    return tuple(outcome.returned) == _expected_top_k(outcome)


def frozen_proxy(outcome: RunOutcome, tier="tdec_9b"):
    """Build the proxy from all pointwise decisions before the LIMIT cut."""
    if not _is_complete_s0_reference(outcome, expected_tier=tier):
        raise ValueError("expected a complete, single-tier S0 reference")
    return EvalTruth(
        {
            d.candidate_id: int(outcome.contract.gain(d.probability) >= -1e-15)
            for d in outcome.decisions
        },
        {d.candidate_id: d.candidate_id for d in outcome.decisions},
    )


def utility(tp, fp, positives, limit, weights):
    r, f, n = weights
    target = positives if limit is None else min(positives, limit)
    return r * tp - f * fp - n * (target - tp)


def paired_difference(returned, reference, labels, weights):
    a, b = set(returned), set(reference)
    r, f, n = weights
    return fsum((1 if i in a else -1) * (r + n if labels[i] else -f) for i in a ^ b)


@dataclass(frozen=True)
class Metrics:
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    quota_recall: float | None
    shortage: int
    utility: float
    objectives: dict[str, float]
    paired_delta: float | None
    proxy_delta: float | None
    cost: float
    overspend: float
    utility_gap: float | None
    feasible: bool | None
    predicted_feasible: bool | None
    stop_reason: str
    unknown: int
    unjudged: int


def _is_complete_reference(outcome: RunOutcome) -> bool:
    return (
        outcome.stop_reason == "complete"
        and not outcome.pending
        and bool(outcome.decisions)
        and all(
            d.source in ("S0", "rule") and d.probability is not None and d.eligible
            for d in outcome.decisions
        )
    )


def evaluate(
    outcome: RunOutcome,
    truth: EvalTruth,
    *,
    reference: RunOutcome | None = None,
    proxy: EvalTruth | None = None,
    proxy_reference: RunOutcome | None = None,
    require_complete_reference: bool = True,
):
    q = outcome.contract
    ids = {d.candidate_id for d in outcome.decisions}
    if ids != truth.labels.keys():
        raise ValueError("different candidate domains")
    for ref in (reference, proxy_reference):
        if ref and (
            ref.contract.limit != q.limit
            or ref.contract.weights != q.weights
            or ids != {d.candidate_id for d in ref.decisions}
        ):
            raise ValueError("incompatible reference contract")
    if (
        reference is not None
        and (require_complete_reference or q.epsilon is not None)
        and not _is_complete_reference(reference)
    ):
        raise ValueError("incomplete reference run")
    if proxy_reference is not None and not _is_complete_s0_reference(proxy_reference):
        raise ValueError("incomplete proxy_reference run")
    if q.epsilon is not None and reference is not None:
        if any(d.source != "S0" for d in reference.decisions):
            raise ValueError(
                "epsilon reference requires per-item S0 evidence without rule shortcuts"
            )
        if not _is_complete_s0_reference(reference, expected_tier=q.reference):
            raise ValueError(f"reference run does not match contract.reference={q.reference!r}")
    known = {k: y for k, y in truth.labels.items() if y is not None}
    unknown = len(ids) - len(known)
    positives = sum(known.values())
    target = positives if q.limit is None else min(q.limit, positives)
    r = set(outcome.returned)
    tp = sum(known[i] for i in r & known.keys())
    fp = len(r & known.keys()) - tp
    u = utility(tp, fp, positives, q.limit, q.weights)
    delta = None
    if reference and (r ^ set(reference.returned)) <= known.keys():
        delta = paired_difference(r, reference.returned, known, q.weights)
    proxy_delta = None
    if proxy is not None:
        if proxy.labels.keys() != ids or None in proxy.labels.values():
            raise ValueError("incomplete proxy")
        if proxy_reference is None:
            # Optimal reference under the frozen binary proxy, deterministic ties.
            chosen = sorted(i for i, y in proxy.labels.items() if y)[: q.limit]
        else:
            chosen = proxy_reference.returned
        proxy_delta = paired_difference(r, chosen, proxy.labels, q.weights)
    gap = 0.0
    if q.epsilon is not None:
        gap = None if delta is None else max(0.0, -q.epsilon - delta)
    if q.utility_floor is not None:
        gap = None if unknown else max(0.0, q.utility_floor - u)
    over = max(0.0, outcome.cost - q.budget)
    feasible = (
        False
        if over > 1e-12 or outcome.stop_reason == "bound violated"
        else (None if gap is None else gap == 0)
    )
    return Metrics(
        tp,
        fp,
        positives - tp,
        tp / (tp + fp) if tp + fp else None,
        tp / positives if positives else None,
        tp / target if target else None,
        target - tp,
        u,
        {name: utility(tp, fp, positives, q.limit, w) for name, w in OBJECTIVES.items()},
        delta,
        proxy_delta,
        outcome.cost,
        over,
        gap,
        feasible,
        outcome.predicted_feasible,
        outcome.stop_reason,
        unknown,
        sum(d.source == "prior" or d.probability is None for d in outcome.decisions),
    )


def summarize(rows):
    rows = list(rows)
    n = len(rows)
    if not n or any(not isfinite(r.cost) for r in rows):
        raise ValueError("invalid runs")
    return {
        "runs": n,
        "reasons": dict(Counter(r.stop_reason for r in rows)),
        "budget_violation_rate": sum(r.overspend > 1e-12 for r in rows) / n,
        "mean_overspend": fsum(r.overspend for r in rows) / n,
        "feasible_rate": sum(r.feasible is True for r in rows) / n,
        "unknown": sum(r.feasible is None for r in rows),
        "predicted_infeasible": sum(r.predicted_feasible is False for r in rows),
        "utility_violations": sum(r.utility_gap is not None and r.utility_gap > 0 for r in rows),
    }
