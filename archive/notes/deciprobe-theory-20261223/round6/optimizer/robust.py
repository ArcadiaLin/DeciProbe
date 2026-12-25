"""T127. Select one complete named plan from aligned finite, exogenous hypotheses.

No model access, rollout, fitted prior, randomized plan, or hidden selection utility.
The caller establishes row identities and the physical guarantees of each plan.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as F
from heapq import nlargest

MODES = ("common", "expected", "worst", "regret", "protect")
GOALS = ("utility", "cost")


def _number(value):
    if type(value) not in (F, int):
        raise TypeError("supply exact Fraction or int values")
    return F(value)


def _label(name):
    if type(name) is not str or not name or name != name.strip():
        raise ValueError("expected a nonempty plan name")
    return name


def _wire(obj):
    if isinstance(obj, F):
        return str(obj)
    if isinstance(obj, tuple):
        return [_wire(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _wire(v) for k, v in obj.items()}
    return obj


@dataclass(frozen=True, slots=True)
class Outcome:
    utility: F
    paired: F
    cost: F
    valid: bool = True

    def __post_init__(self):
        for field in ("utility", "paired", "cost"):
            object.__setattr__(self, field, _number(getattr(self, field)))
        if type(self.valid) is not bool or self.cost < 0:
            raise ValueError("expected a validity bit and a nonnegative GPU-second cost")


@dataclass(frozen=True, slots=True)
class Assessment:
    name: str
    rows: tuple[Outcome, ...]
    invalid: tuple[int, ...]
    quality_slacks: tuple[F, ...]
    quality_margin: F | None
    qualified: bool | None
    metric: F | None = None
    regret: tuple[F, ...] = ()
    improvement: tuple[F, ...] = ()

    def signed(self, goal):
        return tuple(x.utility if goal == "utility" else -x.cost for x in self.rows)

    def report(self):
        ranges = {}
        for key in ("utility", "paired", "cost"):
            values = [getattr(row, key) for row in self.rows]
            ranges[key] = min(values), max(values)
        return asdict(self) | {
            "ranges": ranges,
            "worse_than_baseline": tuple(i for i, d in enumerate(self.improvement) if d < 0),
            "protected": min(self.improvement) >= 0 if self.improvement else None,
        }


@dataclass(frozen=True, slots=True)
class Selection:
    name: str | None
    status: str
    mode: str
    goal: str
    plans: tuple[Assessment, ...]
    probabilities: tuple[F, ...] | None
    baseline: str | None
    utility_floor: F | None
    epsilon_ref: F | None
    value: F | None = None
    ties: tuple[str, ...] = ()
    gap: F | None = None
    world_best: tuple[F, ...] = ()
    winners: tuple[tuple[str, ...], ...] = ()
    conflict_rows: tuple[int, ...] = ()
    missing: str | None = None

    @property
    def basis(self):
        if self.name is not None:
            return {"expected": "A1", "common": "A2"}.get(self.mode, "A3")
        if self.status == "NEED_PREFERENCE_OR_SIGNAL":
            return "B1"
        return "B2" if self.missing else None

    @property
    def minimize(self):
        if self.mode in ("common", "regret"):
            return True
        return self.mode != "protect" and self.goal == "cost"

    @property
    def metric(self):
        if self.mode in ("common", "regret"):
            return "maximum_regret"
        if self.mode == "protect":
            return "minimum_improvement"
        return f"{self.mode}_{self.goal}"

    def to_dict(self):
        """JSON numbers for indices, exact rational strings for measured/model quantities."""
        regrets = [max(p.regret) for p in self.plans if p.regret]
        data = asdict(self)
        data["plans"] = {p.name: p.report() for p in self.plans}
        return _wire(
            data
            | {
                "scope": "given_pure_plans_and_worlds",
                "basis": self.basis,
                "metric": self.metric,
                "direction": "min" if self.minimize else "max",
                "cost_unit": "gpu_s",
                "strict": bool(self.name and len(self.ties) == 1),
                "tie_rule": "retain_baseline_then_name" if self.mode == "protect" else "name",
                "bounds": None if self.value is None else (self.value, self.value),
                "minimum_maximum_regret": min(regrets, default=None),
            }
        )


def _mean(values, weights):
    return sum((x * w for x, w in zip(values, weights, strict=True)), F())


def _rows(plans):
    if type(plans) is not dict or not plans:
        raise ValueError("supply a nonempty finite plan dictionary")
    data = {}
    size = None
    for name, rows in plans.items():
        _label(name)
        if type(rows) not in (tuple, list) or not rows or any(type(r) is not Outcome for r in rows):
            raise ValueError("each plan needs a nonempty ordered list of outcomes")
        if size is not None and size != len(rows):
            raise ValueError("unaligned hypotheses")
        size = len(rows)
        data[name] = tuple(rows)
    return dict(sorted(data.items()))


def _assess(name, rows, mode, weights, floor, eps):
    invalid = tuple(i for i, x in enumerate(rows) if not x.valid)
    slacks = ()
    if floor is not None:
        slacks = tuple(x.utility - floor for x in rows)
    if eps is not None:
        slacks = tuple(x.paired + eps for x in rows)
    margin = None
    qualified = True
    if slacks:
        if mode == "expected" and weights is None:
            qualified = True if min(slacks) >= 0 else False if max(slacks) < 0 else None
        else:
            margin = _mean(slacks, weights) if mode == "expected" else min(slacks)
            qualified = margin >= 0
    return Assessment(name, rows, invalid, slacks, margin, False if invalid else qualified)


def _conflict(menu, winners):
    """Inclusion-minimal obstruction, retaining earlier duplicate rows."""
    missed = Counter(n for row in winners for n in menu.keys() - set(row))
    keep = []
    for i in reversed(range(len(winners))):
        losers = menu.keys() - set(winners[i])
        if all(missed[n] >= 2 for n in losers):
            missed.subtract(losers)
        else:
            keep.append(i)
    return tuple(reversed(keep))


def select(
    plans: dict[str, tuple[Outcome, ...]],
    *,
    probabilities=None,
    mode="common",
    baseline=None,
    goal="utility",
    utility_floor=None,
    epsilon_ref=None,
) -> Selection:
    """Return one pure strategy or a scoped obstruction. Higher utility and lower cost are better.

    Physical and quality filters define one comparator menu shared by all hypotheses.
    Protection is on the stated primary objective, including savings for a cost request.
    """
    if type(mode) is not str or mode not in MODES or type(goal) is not str or goal not in GOALS:
        raise ValueError("unknown risk or objective")
    data = _rows(plans)
    h = len(next(iter(data.values())))
    if baseline is not None:
        _label(baseline)
        if mode != "protect":
            raise ValueError("unused baseline")
    if probabilities is not None:
        if mode != "expected" or type(probabilities) not in (tuple, list):
            raise ValueError("only expected mode takes an ordered probability vector")
        probabilities = tuple(map(_number, probabilities))
        if len(probabilities) != h or min(probabilities) < 0 or sum(probabilities) != 1:
            raise ValueError("probability vector must cover all rows and sum to one")
    if utility_floor is not None:
        utility_floor = _number(utility_floor)
    if epsilon_ref is not None:
        epsilon_ref = _number(epsilon_ref)
        if epsilon_ref < 0 or utility_floor is not None:
            raise ValueError("choose a single quality contract and nonnegative reference tolerance")
    checks = tuple(
        _assess(n, rows, mode, probabilities, utility_floor, epsilon_ref)
        for n, rows in data.items()
    )
    answer = Selection(
        None, "", mode, goal, checks, probabilities, baseline, utility_floor, epsilon_ref
    )
    if all(p.invalid for p in checks):
        return replace(answer, status="NO_PHYSICAL_PLAN_IN_MENU")
    if all(p.qualified is False for p in checks):
        return replace(answer, status="NO_QUALIFIED_PLAN_IN_MENU")
    if mode == "expected" and probabilities is None:
        return replace(answer, status="NEED_PROBABILITIES", missing="normalized_world_weights")
    menu = {p.name: p.signed(goal) for p in checks if p.qualified}
    if mode == "protect" and baseline not in menu:
        if baseline not in data:
            return replace(answer, status="NEED_BASELINE", missing="registered_baseline")
        return replace(answer, status="BASELINE_NOT_FEASIBLE", missing="qualified_baseline")

    best = tuple(map(max, zip(*menu.values(), strict=True)))
    winners = tuple(
        tuple(n for n, values in menu.items() if values[i] == opt) for i, opt in enumerate(best)
    )
    sign = 1 if goal == "utility" else -1

    def evaluate(row):
        if not row.qualified:
            return row
        scores = menu[row.name]
        regret = tuple(t - v for t, v in zip(best, scores, strict=True))
        improvement = ()
        if mode == "expected":
            metric = sign * _mean(scores, probabilities)
        elif mode == "worst":
            metric = sign * min(scores)
        elif mode == "protect":
            improvement = tuple(v - b for v, b in zip(scores, menu[baseline], strict=True))
            metric = min(improvement)
        else:
            metric = max(regret)
        return replace(row, metric=metric, regret=regret, improvement=improvement)

    evaluated = tuple(map(evaluate, checks))
    answer = replace(
        answer, plans=evaluated, world_best=tuple(sign * b for b in best), winners=winners
    )
    ranked = [p for p in evaluated if p.qualified]
    ranked.sort(key=lambda p: p.metric, reverse=not answer.minimize)
    opt = ranked[0].metric
    if mode == "common" and opt:
        return replace(
            answer,
            status="NEED_PREFERENCE_OR_SIGNAL",
            conflict_rows=_conflict(menu, winners),
            missing="distinguishing_signal_or_explicit_risk",
        )
    ties = tuple(p.name for p in ranked if p.metric == opt)
    return replace(
        answer,
        name=baseline if baseline in ties else ties[0],
        status="COMMON_OPTIMUM" if mode == "common" else "OPTIMAL",
        value=opt,
        ties=ties,
        gap=abs(opt - ranked[1].metric) if len(ranked) > 1 else None,
    )


def envelope(selection: Selection, error, *, quality_error=None) -> dict:
    """Uniform model-error certificate on the same fixed physical support.

    'error' bounds the absolute error in each cell's primary objective.
    If quality is constrained, quality_error bounds the cellwise slack error.
    No independence assumption or approximation of physical support is allowed.
    """
    error = _number(error)
    if (
        selection.utility_floor is not None or selection.epsilon_ref is not None
    ) and quality_error is None:
        raise ValueError("quality constraint needs its own slack-error bound")
    eta = F() if quality_error is None else _number(quality_error)
    if min(error, eta) < 0:
        raise ValueError("negative error radius")
    if selection.status not in (
        "COMMON_OPTIMUM",
        "OPTIMAL",
        "NEED_PREFERENCE_OR_SIGNAL",
        "NO_QUALIFIED_PLAN_IN_MENU",
    ):
        raise ValueError("selection lacks a prescribed comparison")
    if selection.mode == "expected" and selection.probabilities is None:
        raise ValueError("missing probability vector")
    rows = [r for r in selection.plans if not r.invalid]
    inner = tuple(p.name for p in rows if p.quality_margin is None or p.quality_margin >= eta)
    outer = tuple(p.name for p in rows if p.quality_margin is None or p.quality_margin >= -eta)
    result = {"inner": inner, "outer": outer, "metric": selection.metric}
    if not outer:
        return result | {"status": "NO_POSSIBLE_PLAN_IN_MENU"}
    if not inner:
        return result | {"status": "QUALITY_UNCERTAIN"}
    if selection.mode == "protect" and selection.baseline not in inner:
        return result | {"status": "BASELINE_UNCERTAIN"}

    scores = {p.name: p.signed(selection.goal) for p in rows}
    # Keep both the comparator and the candidate sensitive to the quality gate.
    regret_mode = selection.mode in ("common", "regret")
    low_target = tuple(map(max, zip(*(scores[n] for n in inner), strict=True)))
    # On a tied maximum the second entry is equal to the first. Exclude
    # the plan itself before paying an error radius for a competitor.
    high_target = tuple(nlargest(2, col) for col in zip(*(scores[n] for n in outer), strict=True))

    def interval(name):
        v = scores[name]
        if regret_mode:
            lo = max(t - x for t, x in zip(low_target, v, strict=True))
            hi = max(
                (
                    t[int(t[0] == x)] - x + 2 * error
                    for t, x in zip(high_target, v, strict=True)
                    if len(t) > 1
                ),
                default=F(),
            )
            return max(F(), lo - 2 * error), max(F(), hi)
        if selection.mode == "protect":
            if name == selection.baseline:
                return F(), F()
            b = scores[selection.baseline]
            gain = min(x - y for x, y in zip(v, b, strict=True))
            return gain - 2 * error, gain + 2 * error
        val = _mean(v, selection.probabilities) if selection.mode == "expected" else min(v)
        if selection.goal == "cost":
            val = -val
        lower = val - error
        if selection.goal == "cost":
            lower = max(F(), lower)
        return lower, val + error

    estimates = {n: interval(n) for n in outer}
    if selection.minimize:
        bounds = min(estimates[n][0] for n in outer), min(estimates[n][1] for n in inner)
    else:
        bounds = max(estimates[n][0] for n in inner), max(estimates[n][1] for n in outer)
    output = result | {"status": "BOUNDED", "bounds": bounds, "intervals": estimates}
    if selection.mode == "common":
        output["conflict_certified"] = bounds[0] > 0
    if selection.name not in inner:
        return output | {"safe": False}
    lo, hi = estimates[selection.name]
    excess = max(
        (
            hi - a if selection.minimize else b - lo
            for n, (a, b) in estimates.items()
            if n != selection.name
        ),
        default=F(),
    )
    safe = (selection.mode != "protect" or lo >= 0) and (selection.mode != "common" or hi == 0)
    return output | {"safe": safe, "excess": max(F(), excess)}


def advice(selection: Selection, *, expansions: int) -> dict:
    """Minimum deterministic message count, assuming a trusted signal available before execution.

    Search a cover of the per-world winner sets under an explicit expansion budget.
    The labels describe an information requirement. They are not free observations.
    """
    if selection.mode != "common" or not selection.winners:
        raise ValueError("requires a defined common-optimum problem")
    if type(expansions) is not int or expansions < 0:
        raise ValueError("invalid expansion bound")
    cells = tuple(dict.fromkeys(selection.winners))
    universe = (1 << len(cells)) - 1
    masks = {}
    disjoint = set()
    lower = 0
    for j, cell in enumerate(cells):
        if disjoint.isdisjoint(cell):
            lower += 1
            disjoint.update(cell)
        for n in cell:
            masks[n] = masks.get(n, 0) | (1 << j)
    if selection.name is None:
        lower = max(2, lower)
    covered = 0
    greedy = []
    while covered != universe:
        best = max(masks, key=lambda n: (masks[n] & ~covered).bit_count())
        covered |= masks[best]
        greedy.append(best)
    queue = deque([(0, ())])
    seen = {0}
    used = 0
    while queue and used < expansions and lower < len(greedy):
        used += 1
        covered, chosen = queue.popleft()
        remaining = universe ^ covered
        pivot = (remaining & -remaining).bit_length() - 1
        for n in cells[pivot]:
            joint = covered | masks[n]
            if joint == universe:
                greedy = [*chosen, n]
                lower = len(greedy)
                break
            if joint not in seen:
                queue.append((joint, (*chosen, n)))
                seen.add(joint)
        if queue:
            lower = max(lower, min(len(greedy), len(queue[0][1]) + 1))
    assignment = tuple(next(n for n in greedy if n in row) for row in selection.winners)
    return {
        "lower": lower,
        "upper": len(greedy),
        "exact": lower == len(greedy),
        "labels": tuple(greedy),
        "world_labels": assignment,
        "expanded": used,
    }
