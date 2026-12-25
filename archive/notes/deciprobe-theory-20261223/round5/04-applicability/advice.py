"""T120. Bound the number of perfect external messages from a completed finite decision.

No posterior, label or additional observation enters this calculation. An advice
cell preserves every hard row of the original graph, even for other profiles.
"""

from dataclasses import dataclass
from time import process_time_ns

from common import _attain, _feasibility
from physical import Missing, count

from .choice_gate import Advice
from .solve import Decision, _solve
from .workflow import _Expired, _planning_cpu


@dataclass(frozen=True)
class Bounds:
    lower: int
    groups: tuple[Advice, ...]
    attempts: int
    solves: int
    stop: str
    cpu_ns: int

    @property
    def upper(self):
        return len(self.groups)

    @property
    def exact(self):
        return self.lower == self.upper


def _ids(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask -= bit


def diagnose(report, *, steps, cpu_ms=None, purpose="optimal"):
    """Optional diagnostic work, charged separately from the original optimization.

    Each step tries one extension of a partial labeling. A step may need
    one full feasibility solve. A CPU limit also interrupts that solve.
    """
    count(steps)
    if cpu_ms is not None:
        count(cpu_ms)
    if purpose not in ("optimal", "feasible"):
        raise ValueError("diagnose optimal or feasible labels")
    optimal = purpose == "optimal"
    d = report.result
    if (
        not isinstance(d, Decision)
        or not d.graph.complete
        or report.demand is None
        or report.demand.risk != "common"
        or d.graph.model.catalog.source.kind == "envelope"
        or d.status not in ("NEED_PREFERENCE_OR_SIGNAL", "COMMON_OPTIMUM", "JOINT_CONFLICT")
    ):
        raise Missing("require a complete finite common-optimum verdict and fixed hard support")
    g = d.graph
    h = g.h
    optimum = d.proof[:h]
    if len(optimum) != h or any(z.status != "OPTIMAL" or z.plan is None for z in optimum):
        raise Missing("incomplete personal witnesses")
    coin = report.demand.randomize
    start = process_time_ns()
    attempts = solves = 0
    shared = d.plan if optimal else d.safe
    lower = 1 if shared else 2
    all_laws = (1 << h) - 1
    # A direct partition is already certified by the input proof. Keep it even
    # if the optional refinement has zero CPU. Each pair is (mask, Lottery).
    best = (
        ((all_laws, shared),) if shared else tuple((1 << i, p.plan) for i, p in enumerate(optimum))
    )
    rows = tuple(
        _attain(goal, x.fixed) if optimal else goal.promises
        for goal, x in zip(d.per_law, optimum, strict=True)
    )

    def intent(ids):
        return _feasibility(g, coin, (r for i in ids for r in rows[i]))

    def cell(mask, plan):
        ids = tuple(_ids(mask))
        result = Decision(
            g,
            "COMMON_OPTIMUM" if optimal else "FEASIBLE",
            "A2" if optimal else "UNSET",
            intent(ids),
            plan,
            plan,
            tuple(d.best_named[i] for i in ids),
            (),
            per_law=tuple(d.per_law[i] for i in ids) if optimal else (),
        )
        return Advice(ids, result)

    def search():
        nonlocal attempts, solves, best, lower
        known = {}
        impossible = {all_laws}

        def admit(plan):
            mask = 0
            for i in range(h):
                if all(plan.value(r) >= 0 for r in rows[i]):
                    mask |= 1 << i
            if not mask:
                raise ArithmeticError("a proven optimum serves no law")
            known.setdefault(mask, plan)
            return mask

        def query(mask):
            nonlocal solves
            for ok, plan in known.items():
                if mask & ok == mask:
                    return plan
            if any(mask & bad == bad for bad in impossible):
                return None
            solves += 1
            result = _solve(g, intent(_ids(mask)))
            if result.status == "PROMISE_CONFLICT":
                impossible.add(mask)
                return None
            if result.status != "OPTIMAL" or not result.plan or admit(result.plan) & mask != mask:
                raise ArithmeticError("inconsistent feasibility result")
            return result.plan

        # Reuse the profile optima before paying for a new solve. Order the
        # same way at every limit, so bounds improve monotonically.
        for i, p in enumerate(optimum):
            if not admit(p.plan) & (1 << i):
                raise ArithmeticError("incorrect personal witness")
        greedy = []
        left = all_laws
        while left:
            cover = max(known, key=lambda m: (left & m).bit_count())
            greedy.append((left & cover, known[cover]))
            left &= ~cover
        best = tuple(greedy)

        while lower < len(best):
            # Enumerate partitions in order of first occurrence. At depth i,
            # each old label and at most one new label can receive law i.
            stack = [(0, (), 0)]
            while stack:
                i, groups, index = stack.pop()
                if index >= min(len(groups) + 1, lower):
                    continue
                if attempts == steps:
                    return "STEP_LIMIT"
                attempts += 1
                stack.append((i, groups, index + 1))
                old = groups[index][0] if index < len(groups) else 0
                mask = old | (1 << i)
                plan = query(mask)
                if plan is None:
                    continue
                after = groups[:index] + ((mask, plan),) + groups[index + 1 :]
                if i + 1 == h:
                    best = after
                    return "EXACT"
                # Remaining laws can always retain their old labels. A group
                # whose last member has moved disappears from the witness.
                suffix = all_laws ^ ((1 << (i + 1)) - 1)
                tail = tuple((m & suffix, p) for m, p in greedy if m & suffix)
                if len(after) + len(tail) < len(best):
                    best = after + tail
                    if len(best) == lower:
                        return "EXACT"
                stack.append((i + 1, after, 0))
            lower += 1
        return "EXACT"

    stop = "EXACT"
    if lower < len(best):
        try:
            with _planning_cpu(cpu_ms):
                stop = search()
        except _Expired:
            stop = "CPU_LIMIT"
    groups = tuple(cell(m, p) for m, p in best)
    return Bounds(lower, groups, attempts, solves, stop, process_time_ns() - start)
