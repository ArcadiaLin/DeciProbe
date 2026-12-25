"""T112. Validate selected programs and execute one visible path with a shared result pool."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm

from certification import Frozen
from physical import Bill, Wave

from . import candidates
from .contract import Denied
from .linked import DP, _add, _baseline, _scores, _starter
from .stage_run import Result as Base
from .stage_run import _run


@dataclass(frozen=True)
class Result(Base):
    observations: tuple
    queue_log: tuple


def _require(test):
    if not test:
        raise Denied("LINKED_CERTIFICATE_CHANGED")


def _check_edge(p):
    if type(p.move) is Wave:
        _require(p.hold == max(z.bill.exec + child.hold for z, child in p.children.items()))
    elif p.children:
        _require(set(p.children) == {None} and p.hold == p.children[None].hold)
    else:
        _require(p.hold == 0)


def _fixed(c, route):
    # The same suffix must follow every feedback branch, so the product
    # reference distribution can be checked by convolution instead of unfolding.
    programs = []
    for j, g in enumerate(c.graphs):
        _require(type(route.move) is int and route.move == j)
        _check_edge(route)
        local = route.children[None]
        sections = [(g.start, local)]
        next_plan = None
        for state, plan in sections:
            _check_edge(plan)
            if type(plan.move) is Wave:
                kids = state.edges[plan.move]
                _require(plan.children.keys() == kids.keys())
                bid = g.board.quote(state.frame, plan.move)
                _require(all(z.bill == bid for z in kids))
                sections.extend((kids[z], p) for z, p in plan.children.items())
            else:
                _require(plan.move is None)
                if next_plan is None:
                    next_plan = plan.children[None]
                _require(plan.children[None] is next_plan)
        programs.append(_starter(c, j, local))
        route = next_plan
    _require(route.move == "reference" and not route.children)
    _check_edge(route)
    result = _baseline(c, programs)
    _require(result is not None)
    return result


def _dynamic(c, route, dp):
    """Re-evaluate by forward probability flow. Include every zero-mass history."""
    root = (dp.root, route)
    pending = [root]
    seen = {root}
    branches = {}
    for at in pending:
        key, p = at
        _check_edge(p)
        _require(p.hold <= key.cash)
        if not key.remaining:
            _require(not any(key.need) and not p.children and type(p.move) is tuple)
            _require(len(set(p.move)) == len(p.move) <= c.k)
            _require(all(type(i) is int and 0 <= i < len(key.pool) for i in p.move))
            continue
        arc = next(
            (a for a in dp.actions(key) if type(a.move) is type(p.move) and a.move == p.move), None
        )
        _require(arc is not None and p.children.keys() == {z for z, _ in arc.children})
        children = []
        for z, child in arc.children:
            if z is not None:
                _require(c.graphs[key.stage].board.quote(key.node.frame, arc.move) == z.bill)
            target = (child, p.children[z])
            if target not in seen:
                pending.append(target)
                seen.add(target)
            children.append((z, target))
        branches[at] = children

    def depth(at):
        x = at[0]
        return (-x.remaining.bit_count(), -1 if x.stage < 0 else len(x.node.frame.state.history))

    arrivals = {root: (F(1),) * c.h}
    gain = debit = covered = final = c.zero
    for at in sorted(pending, key=depth):
        key, p = at
        weight = arrivals[at]
        if not key.remaining:
            final = _add(final, weight)
            for i in p.move:
                gain = _add(gain, tuple(a * b for a, b in zip(weight, key.pool[i], strict=True)))
            continue
        if p.move is None:
            covered = _add(covered, tuple(v * len(key.node.frame.coverage[0]) for v in weight))
        for z, target in branches[at]:
            mass = weight
            if z is not None:
                pre = key.node.evidence.mass
                post = target[0].node.evidence.mass
                mass = tuple(
                    v * m / a if a else F() for v, m, a in zip(weight, post, pre, strict=True)
                )
                debit = _add(debit, tuple(-z.bill.exec * v for v in mass))
            arrivals[target] = _add(arrivals.get(target, c.zero), mass)
    _require(final == (F(1),) * c.h)
    return c.point(gain + debit + covered, route)


def validate(answer):
    c = answer.context
    plans = answer.plan
    _require(plans is not None and c.task.target.compile(c) == c.goal)
    _require(c.goal.randomize or len(plans.parts) == 1)
    _require(sum(w for w, _ in plans.parts) == 1 and all(w > 0 for w, _ in plans.parts))
    _require(_scores(plans, c.goal) == answer.scores)
    _require(all(plans.value(row) >= 0 for row in c.goal.promises))
    dp = None
    for _, point in plans.parts:
        root = point.policy
        p = root
        while p.children:
            p = next(iter(p.children.values()))
        if p.move == "reference":
            verified = _fixed(c, root)
        else:
            if dp is None:
                dp = DP(c)
            verified = _dynamic(c, root, dp)
        _require(
            (verified.value, verified.cost, verified.covered, verified.uses)
            == (point.value, point.cost, point.covered, point.uses)
        )
        _require(root.hold <= c.cap)


class Holds:
    def __getitem__(self, p):
        return p.hold


def execute(answer, observe, *, randbelow=None):
    validate(answer)
    c = answer.context
    draw = None
    if len(answer.plan.parts) == 1:
        p = answer.plan.parts[0][1].policy
    else:
        if not callable(randbelow):
            raise Denied("INDEPENDENT_RANDOMNESS_REQUIRED")
        den = lcm(*(w.denominator for w, x in answer.plan.parts))
        i = randbelow(den)
        if type(i) is not int or not 0 <= i < den:
            raise Denied("BAD_DRAW")
        p = answer.plan.draw(lambda _: i)
        draw = den, i

    records = []
    stages = []
    observations = []
    queue_log = []
    pool = ()
    known = []
    blocked = []
    confirmed = []
    eligible = set()
    covered = [set() for _ in range(3)]
    visited = set()
    spent = Bill()

    def result(status, reason, frozen=None):
        excess = None if spent is None else not c.q.budget.fits(spent)
        unresolved = tuple(i for i in range(c.n) if i not in covered[0])
        return Result(
            status,
            reason,
            spent,
            excess,
            frozen,
            unresolved,
            tuple(records),
            tuple(stages),
            draw,
            tuple(observations),
            tuple(queue_log),
        )

    while type(p.move) is int:
        j = p.move
        _require(j not in visited)
        visited.add(j)
        g = c.graphs[j]
        offset = c.offsets[j]
        cash = c.cap - spent.exec
        p = p.children[None]
        stages.append((j, offset, g.board.contract.domain.identity, cash, p.hold))
        out, steps = _run(
            g, p, Holds(), observe, c.task, j, offset, len(records), cash, "LINKED", defer=True
        )
        records.extend(steps)
        node = g.start
        for row in steps:
            observations.append((node, p))
            if row.settled_reads is not None:
                z = row.receipt.feedback
                node = node.edges[p.move][z]
                p = p.children[z]
        spent = None if out.spent is None else spent.add(out.spent)
        for level, ids in zip(covered, out.frame.coverage, strict=True):
            level.update(offset + i for i in ids)
        if out.final is None:
            return result(out.status, out.reason)
        if spent is None or not c.q.budget.fits(spent):
            return result("SUPPORT_FAILURE", "LINKED_BUDGET")
        _require(p.move is None)
        known.extend((offset + i, y) for i, y in out.final.known)
        blocked.extend(offset + i for i in out.final.blocked)
        eligible.update(offset + i for i in out.frame.eligible)
        confirmed.extend(
            offset + i
            for i in sorted(out.frame.eligible)
            if out.frame.top[i] == (out.frame.contract.ref, 1)
        )
        pool = candidates.retain(pool + candidates.entries(g, node, offset, c.task.bins), c.k)
        queue_log.append((j, spent.exec, tuple((i, v) for v, i in pool)))
        p = p.children[None]
    _require(len(visited) == len(c.graphs))
    answer_ids = (
        tuple(confirmed[: c.k]) if p.move == "reference" else tuple(pool[i][1] for i in p.move)
    )
    from physical import LEVELS

    for k in c.task.contract.needs:
        if len(covered[LEVELS.index(k.kind)].intersection(k.scope)) < k.need:
            return result("REFUSED", "INSUFFICIENT_COVERAGE")
    _require(len(set(answer_ids)) == len(answer_ids) <= c.k and set(answer_ids) <= eligible)
    frozen = Frozen(
        c.n,
        answer_ids,
        c.q.k,
        tuple(sorted(known)),
        tuple(sorted(blocked)),
        c.q.tp + c.q.fn,
        c.q.fp,
    )
    return result("FROZEN", "LINKED_COMPLETE", frozen)
