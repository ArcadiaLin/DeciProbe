"""Exact expectations for a small, explicit finite law of hypothetical DM responses."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from system.dm.gates import readout
from system.dm.records import Observation

from .model import History, Task, settle
from .programs import Order, Program, propose, quote


@dataclass(frozen=True)
class World:
    mass: int
    responses: tuple[Observation, ...]

    def __post_init__(self):
        if not isinstance(self.mass, int) or self.mass <= 0:
            raise ValueError("worlds require positive integer weights")
        if len({o.key for o in self.responses}) != len(self.responses):
            raise ValueError("duplicate hypothetical response")
        if any(o.card_seconds is not None for o in self.responses):
            raise ValueError("the model uses the public fixed replay prices")


@dataclass(frozen=True)
class Law:
    name: str
    worlds: tuple[World, ...]


@dataclass(frozen=True)
class Estimate:
    gain: Fraction
    cost_ns: Fraction
    reference_gap: Fraction | None

    def score(self, task: Task) -> Fraction:
        return task.problem.score(self.gain, self.cost_ns)


class Unsupported(Exception):
    """An event needed for valuation has no declared statistic."""


def select_programs(scores: list[tuple[Fraction | float | int | None, bool]]) -> tuple[int, int]:
    """Return nominal and protected indices, giving the incumbent priority on ties.

    A missing or inadmissible objective is represented by None. The second
    coordinate declares compliance with the caller's explicit protection test.
    """
    if not scores:
        raise ValueError("supply an incumbent")
    if scores[0][0] is None:
        return 0, 0
    nominal = protected = 0
    for i, (value, safe) in enumerate(scores):
        if value is None:
            continue
        if value > scores[nominal][0]:
            nominal = i
        if safe and value > scores[protected][0]:
            protected = i
    return nominal, protected


def _response(records: dict[str, Observation], key: str) -> Observation:
    if key not in records:
        raise Unsupported(f"missing response for {key}")
    return records[key]


def _rollout(task: Task, h: History, program: Program, records: dict[str, Observation]) -> Estimate:
    start = h.spent
    while True:
        order = quote(task, h, program)
        # Full programs also receive a diagnostic cost if unaffordable. The host still
        # rejects them before dispatch. Best-effort baselines stop at their actual cap.
        if order.stop and not (task.full and order.stop == "no_affordable_action"):
            break
        h = settle(task, h, _response(records, order.key), order.reserve_ns)
    if h.unfulfilled:
        raise Unsupported("model permits unfulfilled verification")
    returned = set(h.returned(task))
    q = task.query
    reward = Fraction(str(q.r_tp)) + Fraction(str(q.l_fn))
    gain = Fraction()
    reference_gain = Fraction()
    for cid in task.domain:
        if not task.full and cid not in returned:
            continue
        key = task.direct(cid)
        probs = readout(task.action(key), _response(records, key))
        if probs is None:
            raise Unsupported(f"unresolved model reference for {cid}")
        positive = q.reference.decide(probs[1])
        if positive:
            reference_gain += reward
        if cid in returned:
            gain += reward if positive else -Fraction(str(q.F))
    return Estimate(gain, Fraction(h.spent - start), gain - reference_gain if task.full else None)


def estimate(task: Task, h: History, program: Program, law: Law) -> Estimate:
    """Condition on paid readouts only. Hypothetical truth is used after simulated admission."""
    total = 0
    gain = cost = gap = Fraction()
    for world in law.worlds:
        records = {o.key: o for o in world.responses}
        for receipt in h.receipts:
            o = receipt.observation
            a = task.action(o.key)
            if readout(a, o) != readout(a, _response(records, o.key)):
                break
        else:
            result = _rollout(task, h, program, records)
            total += world.mass
            gain += world.mass * result.gain
            cost += world.mass * result.cost_ns
            if result.reference_gap is not None:
                gap += world.mass * result.reference_gap
    if not total:
        raise Unsupported("paid history outside model support")
    return Estimate(gain / total, cost / total, gap / total if task.full else None)


@dataclass(frozen=True)
class Assessment:
    program: Program
    order: Order
    values: tuple[Estimate | None, ...]
    issues: tuple[str, ...]
    protection: tuple[str, ...]


@dataclass(frozen=True)
class Review:
    version: int
    laws: tuple[str, ...]
    options: tuple[Assessment, ...]  # incumbent first
    omitted: int
    nominal: Program
    protected: Program
    selected: Program
    reason: str


def _assess(
    task: Task, h: History, program: Program, laws: tuple[Law, ...], base: Assessment | None
) -> Assessment:
    order = quote(task, h, program)
    issues, protection, values = [], [], []
    if order.stop == "no_affordable_action" and (task.full or base is not None):
        issues.append("reserve_exceeds_cap")
    for i, law in enumerate(laws):
        try:
            value = estimate(task, h, program, law)
        except Unsupported as exc:
            (issues if not i else protection).append(f"{law.name}: {exc}")
            values.append(None)
            continue
        values.append(value)
        if task.full and value.reference_gap != 0:
            (issues if not i else protection).append(f"{law.name}: below_reference")
        if base is not None:
            old = base.values[i]
            if old is None:
                protection.append(f"{law.name}: missing_incumbent_value")
            elif value.score(task) < old.score(task):
                protection.append(f"{law.name}: negative_delta")
    return Assessment(program, order, tuple(values), tuple(issues), tuple(protection))


def review(
    task: Task,
    h: History,
    current: Program,
    laws: tuple[Law, ...],
    version: int,
    allowance: int | None = None,
) -> Review:
    """Compare whole suffixes at a single paid prefix. The first law is nominal."""
    if h.stop:
        raise ValueError("already frozen")
    if allowance is not None and (not isinstance(allowance, int) or allowance < 0):
        raise ValueError("allowance is a nonnegative number of alternative programs")
    names = tuple(law.name for law in laws)
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("supply a named nominal law and distinct alternative laws")
    base = _assess(task, h, current, laws, None)
    options = [base]
    omitted = 0
    remaining = tuple(k for k in current.keys if k not in h.used)
    for plan in propose(task, h):
        if (
            plan.keys == remaining
            and current.band == plan.band
            and current.stop_when_full == plan.stop_when_full
        ):
            continue
        if allowance is not None and len(options) > allowance:
            omitted += 1
            continue
        plan.validate(task, h)
        alt = _assess(task, h, plan, laws, base)
        options.append(alt)
    i, j = select_programs(
        [(None if a.issues else a.values[0].score(task), not a.protection) for a in options]
    )
    nominal, protected = options[i], options[j]
    chosen = protected if task.risk == "protected" else nominal
    if h.pending or h.unfulfilled or (task.full and h.receipts):
        reason = "committed_completion"
    elif base.issues:
        reason = "incumbent_unpriced"
    elif chosen != nominal:
        reason = "protection"
    elif chosen != base:
        reason = "higher_model_value"
    elif omitted:
        reason = "search_limited"
    elif len(options) == 1:
        reason = "no_alternative"
    elif all("reserve_exceeds_cap" in a.issues for a in options[1:]):
        reason = "hard_cap"
    elif all(a.issues for a in options[1:]):
        reason = "no_admissible_alternative"
    else:
        reason = "incumbent_tied_or_better"
    return Review(
        version,
        names,
        tuple(options),
        omitted,
        nominal.program,
        protected.program,
        chosen.program,
        reason,
    )
