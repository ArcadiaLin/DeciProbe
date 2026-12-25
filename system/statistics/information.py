"""One optional measurement followed by a choice of complete continuations.

Inputs are conditional forecasts for one paid history. The caller supplies the
prior, a common hypothesis order and legal policies, including failure handling.
The result optimizes that finite Bayesian menu only. It provides no confidence,
quality or baseline-protection certificate. It does not read or pay for requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from system.physical.tuning import exact, nonnegative

Number = int | float | Fraction


@dataclass(frozen=True)
class Action:
    """Per-hypothesis net continuation values and maximum execution charge in ns.

    Include stop explicitly when legal. Values after a measurement must account
    for its evidence and the remaining execution opportunities, including slots.
    """

    name: str
    values: tuple[Number, ...]
    cost: int = 0


@dataclass(frozen=True)
class Outcome:
    """One visible symbol and its conditional probability under each hypothesis."""

    name: str
    likelihood: tuple[Number, ...]
    actions: tuple[Action, ...]


@dataclass(frozen=True)
class Probe:
    """Maximum tuning charge in ns, all outcomes and optional objective penalty.

    Only supply a penalty when the contract prices acquisition in the objective
    and that price has not already been included in the continuation values.
    """

    name: str
    cost: int
    outcomes: tuple[Outcome, ...]
    penalty: Number = 0


@dataclass(frozen=True)
class OutcomeValue:
    name: str
    probability: Fraction
    posterior: tuple[Fraction, ...] | None
    action: str | None
    value: Fraction | None


@dataclass(frozen=True)
class ProbeValue:
    name: str
    cost: int
    value: Fraction | None
    outcomes: tuple[OutcomeValue, ...]
    reason: str


@dataclass(frozen=True)
class Decision:
    """Compare the best immediate action with the best legal contingent policy."""

    action: str | None
    action_value: Fraction | None
    purchase: str | None
    value: Fraction | None
    gain: Fraction | None
    probes: tuple[ProbeValue, ...]
    reason: str


def _normalize(weights):
    if weights is None:
        return None
    w = tuple(map(nonnegative, weights))
    total = sum(w, Fraction())
    return tuple(x / total for x in w) if total else None


def _probabilities(values):
    p = tuple(map(nonnegative, values))
    if any(x > 1 for x in p):
        raise ValueError("invalid likelihood")
    return p


def posterior(weights, likelihood) -> tuple[Fraction, ...] | None:
    """Update once using the conditional likelihood of an already paid symbol.

    A missing prior or zero predictive support returns None. Repeated receipts
    need likelihoods conditional on earlier receipts and the acquisition design.
    """
    prior = _normalize(weights)
    if prior is None:
        return None
    p = _probabilities(likelihood)
    return _normalize(w * x for w, x in zip(prior, p, strict=True))


def _ns(x):
    if type(x) is not int or x < 0:
        raise ValueError("need nonnegative integer nanoseconds")
    return x


def _named(menu, cls):
    items = tuple(menu)
    names = set()
    for item in items:
        if not isinstance(item, cls) or not isinstance(item.name, str) or not item.name:
            raise ValueError(f"need named {cls.__name__} entries")
        if item.name in names:
            raise ValueError(f"duplicate {cls.__name__} name")
        names.add(item.name)
    return items


def _best(actions, n, weights, room):
    name = value = None
    for action in _named(actions, Action):
        values = tuple(map(exact, action.values))
        if len(values) != n:
            raise ValueError("action has wrong hypothesis count")
        if _ns(action.cost) > room:
            continue
        if weights is None:
            # A physically possible but unsupported branch takes its first
            # feasible fallback. No posterior or value is asserted there.
            if name is None:
                name = action.name
            continue
        score = sum((w * u for w, u in zip(weights, values, strict=True)), Fraction())
        if value is None or score > value:
            name, value = action.name, score
    return name, value


def _kernel(outcomes, n, tolerance):
    if not outcomes or any(len(z.likelihood) != n for z in outcomes):
        raise ValueError("need outcomes for every hypothesis")
    rows = []
    for row in zip(*(z.likelihood for z in outcomes), strict=True):
        probabilities = _probabilities(row)
        total = sum(probabilities, Fraction())
        allowed = tolerance if any(isinstance(x, float) for x in row) else 0
        if abs(total - 1) > allowed:
            raise ValueError("outcome probabilities must sum to one per hypothesis")
        rows.append(tuple(x / total for x in probabilities))
    return zip(*rows, strict=True)


def _evaluate(probe, prior, budget, exec_cap, tune_cap, tolerance):
    cost = _ns(probe.cost)
    value = -nonnegative(probe.penalty)
    outcomes = _named(probe.outcomes, Outcome)
    kernel = _kernel(outcomes, len(prior), tolerance)
    if cost > budget or cost > tune_cap:
        reason = "budget" if cost > budget else "tune_cap"
        return ProbeValue(probe.name, cost, None, (), reason)
    room = min(exec_cap, budget - cost)
    branches = []
    for z, likelihood in zip(outcomes, kernel, strict=True):
        joint = tuple(w * p for w, p in zip(prior, likelihood, strict=True))
        mass = sum(joint, Fraction())
        updated = _normalize(joint)
        action, score = _best(z.actions, len(prior), updated, room)
        branches.append(OutcomeValue(z.name, mass, updated, action, score))
        if score is not None:
            value += mass * score
    if any(b.action is None for b in branches):
        return ProbeValue(probe.name, cost, None, tuple(branches), "no_completion")
    return ProbeValue(probe.name, cost, value, tuple(branches), "ok")


def choose_information(
    weights,
    actions,
    probes=(),
    *,
    budget: int,
    exec_cap: int | None = None,
    tune_cap: int | None = None,
    likelihood_tolerance: Number = Fraction(1, 10**9),
) -> Decision:
    """Select a deterministic route under remaining same-unit caps in ns.

    The shared budget covers the probe plus each possible execution suffix.
    Independent caps, if supplied, also bind. With a refundable tuning reserve
    pass the combined residual as budget and the remaining reserve as tune_cap.
    Exclude prior charges, holds and mandatory work already set aside.

    For each hypothesis, floating outcome probabilities within the stated
    tolerance of unit mass are normalized exactly. Rational rows must sum to 1.
    Use the returned branch posterior when a normalized kernel was used.
    Ties keep the immediate action, then the first entry in menu order.
    No affordable completion means this menu alone cannot supply a plan.
    """
    budget = _ns(budget)
    execution = budget if exec_cap is None else _ns(exec_cap)
    tuning = budget if tune_cap is None else _ns(tune_cap)
    tolerance = nonnegative(likelihood_tolerance)
    if tolerance >= 1:
        raise ValueError("likelihood tolerance must be below one")
    prior = _normalize(weights)
    if prior is None:
        return Decision(None, None, None, None, None, (), "no_support")
    action, baseline = _best(actions, len(prior), prior, min(execution, budget))
    reports = tuple(
        _evaluate(p, prior, budget, execution, tuning, tolerance) for p in _named(probes, Probe)
    )
    purchase, value = None, baseline
    for report in reports:
        if report.value is not None and (value is None or report.value > value):
            purchase, value = report.name, report.value
    gain = None if baseline is None else value - baseline
    reason = "buy" if purchase else "act" if action else "no_completion"
    return Decision(action, baseline, purchase, value, gain, reports, reason)
