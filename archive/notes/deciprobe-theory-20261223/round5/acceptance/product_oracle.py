"""Tiny T112 reference by explicit Cartesian worlds and full policy-vector enumeration.

No graph, local profile, stage solver, quota selection or deployed policy is used.
The registry and the price/legality contract are T95's. The only optimization
shared with the planner is T74's rational LP for lotteries over completed points.
"""

import sys
from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
from math import prod
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.contract import Denied, State
from engine.running import _observation
from generate import Domain
from physical import Bill, Count, Evidence, Feedback, Missing, Wave, dist
from search import Interval, Point


def _pareto(points):
    # All coordinates maximize. Retain separate columns until the final risk test.
    front = []
    for v in sorted(set(points), reverse=True):
        if not any(all(a >= b for a, b in zip(x, v, strict=True)) for x in front):
            front.append(v)
    return tuple(front)


def _refine(f, wave, reads, amount):
    """Handwritten branch transition. Failed groups owe every original position."""
    paid = f.log.paid + tuple(zip(wave.keys, reads, strict=True))
    bill = f.log.spent.add(Bill(exec=amount))
    closed, owed, valid = set(f.log.closed), set(f.log.owed), set(f.valid)
    gates = iter(wave.gates)
    for k, raw in zip(wave.keys, reads, strict=True):
        r = f.spec[k]
        if r.kind == "S0" and raw:
            valid.add((r.tier, r.ids[0]))
        if not r.grouped:
            continue
        gate = next(gates)
        verify = r.ids
        if raw and r.kind == "S1":
            if raw[0] < gate.cut:
                verify = ()
        elif raw:
            winner = raw.index(max(raw))
            if winner == 0 and raw[0] > gate.cut:
                verify = ()
            elif 1 <= winner <= len(r.ids) and raw[0] + raw[winner] >= gate.witness:
                verify = (r.ids[winner - 1],)
        owed.update((r.tier, j) for j in verify)
        closed.update(set(r.ids) - set(verify))
    log = Evidence(paid, bill, frozenset(closed), frozenset(owed - valid))
    return State(log, f.state.history + ((wave, Feedback(reads, Bill(exec=amount))),))


def _local(contract, sections):
    start = 0
    if not sections[0].model.rows:
        raise Missing("absent local law")
    h = len(sections[0].model.rows[0].mass)
    for part in sections:
        if not start < part.end <= contract.n:
            raise ValueError("sections must be disjoint consecutive intervals")
        domain = Domain(part.identity, contract.domain.op, contract.domain.items[start : part.end])
        # Whole-scope obligations remain visible to local Language callbacks.
        # Partial counts, if present, are checked only on global identities.
        obligations = []
        for clause in contract.needs:
            ids = tuple(i - start for i in clause.scope if start <= i < part.end)
            if ids and clause.need == len(clause.scope):
                obligations.append(Count(clause.kind, len(ids), ids))
        q = replace(contract.query, coverage=obligations)
        local = replace(
            contract,
            domain=domain,
            query=q,
            tie_ids=contract.tie_ids[start : part.end],
            calibrate=lambda t, i, v, base=start: contract.calibrate(t, base + i, v),
        )
        b = part.device.bind(local)
        model = part.model
        if (
            model.complete is not True
            or model.exact_prices is not True
            or model.settle is not None
            or model.summaries is not None
            or not b.hard
            or b.probes
            or part.device.anchors
            or not model.rows
            or model.source.kind == "ranking"
            or model.source.scope != part.identity
            or model.protocol != contract.protocol
            or model.version != b.version
        ):
            raise Missing("oracle requires complete static local laws and exact execution prices")
        if not h or any(len(w.mass) != h or len(w.truth) != local.n for w in model.rows):
            raise ValueError("misaligned product laws")
        if any(type(x) is not int or x not in (0, 1) for w in model.rows for x in w.truth):
            raise ValueError("binary reference labels required")
        for j in range(h):
            dist(tuple(w.mass[j] for w in model.rows), len(model.rows))
        yield start, b
        start = part.end
    if start != contract.n:
        raise ValueError("partition incomplete")


def truth(contract, sections, target, order="fixed"):
    """Return (status, tuple of lexicographic optimum scores), negative cost.

    Inputs are well-formed tiny static Section fixtures. Their local menus are
    fully enumerable. Local programs are not a restriction on this comparator.
    Coverage is enforced globally, including any cross-section count clauses.
    Language callbacks see section-local state only. Exact prices can depend on
    that history, but no mixed waves, deferred payments or cross-section locks
    are supported. No search limits: the number of hard worlds and achievable
    policy vectors can both be exponential. This is an acceptance check only.
    """
    sections = tuple(sections)
    q = contract.query
    if not sections or order not in ("fixed", "free") or target.risk not in ("weighted", "worst"):
        raise ValueError("expected nonempty fixed/free sections and weighted/worst Demand")
    if len({part.identity for part in sections}) != len(sections):
        raise ValueError("each section needs a distinct scope")
    if q.monitor or q.budget.hold or q.budget.earmark or q.budget.minimize != ("exec",):
        raise ValueError("oracle assumes a single execution balance")
    cash = min(v for names, v in q.budget.rows() if "exec" in names)
    local = tuple(_local(contract, sections))
    layouts = tuple(product(*(p.model.rows for p in sections)))
    h = len(layouts[0][0].mass)
    weights = tuple(tuple(prod(w.mass[j] for w in row) for j in range(h)) for row in layouts)
    if target.risk == "weighted":
        # Average products, never multiply the prior-averaged section marginals.
        prior = dist(target.prior, h)
        weights = tuple((sum(a * b for a, b in zip(prior, line, strict=True)),) for line in weights)
        h = 1
        target = replace(target, prior=(1,))
    labels = tuple(tuple(y for w in row for y in w.truth) for row in layouts)
    reference = tuple(
        sum(w[j] * q.tp * min(contract.k, sum(y)) for w, y in zip(weights, labels, strict=True))
        for j in range(h)
    )
    use_u = "utility" in target.priorities or target.floor is not None or target.epsilon is not None
    use_c = "cost" in target.priorities
    use_n = "coverage" in target.priorities

    @cache
    def leaf(rows, spent, eligible, logical):
        answers = (
            ids
            for size in range(min(len(eligible), contract.k) + 1)
            for ids in combinations(sorted(eligible), size)
        )
        points = []
        for ids in answers:
            u = [F(0)] * h
            for r in rows:
                y = labels[r]
                tp = sum(y[i] for i in ids)
                utility = tp * q.tp - (len(ids) - tp) * q.fp - (min(contract.k, sum(y)) - tp) * q.fn
                for j, p in enumerate(weights[r]):
                    u[j] += p * utility
            mass = tuple(sum(weights[r][j] for r in rows) for j in range(h))
            points.append(
                tuple(u if use_u else [0] * h)
                + tuple(-spent * m if use_c else 0 for m in mass)
                + tuple(logical * m if use_n else 0 for m in mass)
            )
            if not use_u:
                break
        return _pareto(points)

    @cache
    def waves(i, state):
        board = local[i][1]
        frame = board.frame(state)
        language = sections[i].language
        if any(
            k not in language.disabled_keys and kind not in language.disabled
            for k, kind in frame.missing_kinds
        ):
            raise Missing("incomplete physical menu")
        if any(r.account != "exec" for r in frame.spec.values()):
            raise Missing("only execution requests supported")
        pick = permutations if language.ordered_batch else combinations
        actions = []
        for size in range(1, min(len(frame.ready), frame.width) + 1):
            for keys in pick(sorted(frame.ready), size):
                gates = [frame.spec[k].gates for k in keys if frame.spec[k].grouped]
                for picked in product(*gates):
                    w = Wave(keys, picked)
                    if not language.accepts(frame, w):
                        continue
                    try:
                        expense = board.quote(frame, w).exec
                    except Denied as e:
                        if e.code in ("NO_COST_GUARANTEE", "INCOMPLETE_QUOTE"):
                            raise Missing("no exact wave price") from e
                        continue
                    actions.append((w, expense))
        return frame, actions

    @cache
    def stage(i, left, state, rows, spent, eligible, logical, direct, ref):
        frame, actions = waves(i, state)
        options = []
        if not state.log.owed:
            base = local[i][0]
            # Reconstruct highest successful tier and direct eligibility on global IDs.
            top = {}
            high = set()
            for key, raw in state.log.paid:
                req = frame.spec[key]
                if req.kind == "S0" and raw:
                    j = base + req.ids[0]
                    if req.tier == contract.ref:
                        high.add(j)
                    if j not in top or req.tier > top[j][0]:
                        top[j] = (req.tier, raw[0])
            ok = {j for j, (t, s) in top.items() if t >= q.min_tier and s >= q.min_score}
            options.extend(
                enter(
                    left,
                    rows,
                    spent,
                    eligible.union(ok),
                    logical.union(top, (base + j for j in state.log.closed)),
                    direct.union(top),
                    ref.union(high),
                )
            )
        for wave, fee in actions:
            if fee + spent > cash:
                continue
            branches = {}
            for r in rows:
                w = layouts[r][i]
                if any(k not in w.reads for k in wave.keys):
                    raise Missing("unmodeled action in product oracle")
                for k in wave.keys:
                    req, raw = frame.spec[k], w.reads[k]
                    if not _observation(req, raw, k in frame.good, local[i][1].choice_error):
                        raise Missing("malformed observation or failure on guaranteed key")
                    if raw and req.kind == "S0" and req.tier == contract.ref:
                        hit = raw[0] > contract.threshold or (
                            raw[0] == contract.threshold and contract.tie_positive
                        )
                        if hit != w.truth[req.ids[0]]:
                            raise Missing("reference protocol conflict")
                z = tuple(tuple(map(F, w.reads[k])) for k in wave.keys)
                branches.setdefault(z, []).append(r)
            # Distinct observable reads, including failures and zero-mass cells,
            # permit independent contingent policies but all require a legal suffix.
            joint = ((0,) * (3 * h),)
            for z, subset in branches.items():
                child = _refine(frame, wave, z, fee)
                after = stage(
                    i, left, child, tuple(subset), spent + fee, eligible, logical, direct, ref
                )
                joint = _pareto(
                    tuple(a + b for a, b in zip(x, y, strict=True))
                    for x, y in product(joint, after)
                )
                if not joint:
                    break
            options.extend(joint)
        return _pareto(options)

    @cache
    def enter(left, rows, spent, eligible, logical, direct, ref):
        unseen = {k for i in left for k in range(local[i][0], sections[i].end)}
        coverage = {"logical": logical, "direct": direct, "reference": ref}
        if any(
            len(coverage[c.kind].union(unseen).intersection(c.scope)) < c.need
            for c in contract.needs
        ):
            return ()
        if not left:
            return leaf(rows, spent, eligible, len(logical))
        choices = []
        for i in left if order == "free" else left[:1]:
            rest = tuple(k for k in left if k != i)
            choices.extend(stage(i, rest, State(), rows, spent, eligible, logical, direct, ref))
        return _pareto(choices)

    empty = frozenset()
    root = enter(
        tuple(range(len(sections))), tuple(range(len(layouts))), 0, empty, empty, empty, empty
    )
    for table in (leaf, waves, stage, enter):
        table.cache_clear()
    if not root:
        return "HARD_INFEASIBLE", ()
    points = [
        Point(x[:h], tuple(-v for v in x[h : 2 * h]), x[2 * h :], None, (0,) * (2 * h))
        for x in root
    ]
    goal = target.compile(SimpleNamespace(h=h, reference_utility=lambda: reference))
    if not target.randomize:
        best = max(
            (
                tuple(min(r.value(p) for r in group) for group in goal.levels)
                for p in points
                if all(r.value(p) >= 0 for r in goal.promises)
            ),
            default=None,
        )
        return ("OPTIMAL", best) if best is not None else ("PROMISE_CONFLICT", ())

    from decide import _separate

    def resolve(rule, seed, remaining):
        point = max(points, key=rule.score)
        value = rule.score(point)
        return Interval(point, value, value), 0

    choice = _separate(goal.levels, goal.promises, True, {}, None, None, resolve)
    if choice.status not in ("OPTIMAL", "PROMISE_CONFLICT"):
        raise AssertionError("incomplete reference LP")
    return choice.status, choice.fixed if choice.status == "OPTIMAL" else ()


if __name__ == "__main__":
    from engine.serial_example import serial_sample
    from engine.wire import parse
    from optimizer import Demand

    sample, _ = parse(serial_sample())
    query = Demand(("cost",), "weighted", True, (1,), epsilon=F(1, 16))
    assert truth(sample.contract, sample.sections, query) == ("OPTIMAL", (-F(53, 8),))
    print("fixed serial reference -53/8")

    from engine.assembly import Section
    from engine.compile_query import Capabilities, Hypotheses
    from engine.contract import Contract
    from engine.stats import Source
    from engine.workflow import Library
    from physical import Budget, Query, Request, World

    def piece(i, bits, signal=False):
        source = Source("fixture", "v1", str(i), "law", "synthetic", "declared")
        key = "S4" if signal else "S0.0.0"
        device = Capabilities(
            "v1",
            () if signal else (0,),
            1,
            lambda r: "AVAILABLE",
            lambda s, b: (1,),
            True,
            extra=(Request(key, "S4", (0,)),) if signal else (),
        )
        rows = tuple(
            World(tuple(int(j == k) for j in range(2)), (bit,), {key: (k if signal else F(1, 2),)})
            for k, bit in enumerate(bits)
        )
        return Section(
            i + 1, str(i), device, Hypotheses(source, rows, "r", "v1", True, True), Library()
        )

    domain = Domain("two", "filter", (("left",), ("right",)))
    q = Query(Budget(Bill(exec=2)), 1, fn=0)
    c = Contract(domain, q, 1, "r")
    pair = (piece(0, (1, 0)), piece(1, (0, 0), True))
    weighted = Demand(("utility", "cost"), "weighted", True, (F(1, 2),) * 2)
    assert truth(c, pair, weighted) == ("OPTIMAL", (F(1, 2), -2))
    assert truth(c, pair, weighted, "free") == ("OPTIMAL", (F(1, 2), -F(3, 2)))
    print("later signal utility 1/2, fixed cost 2, free cost 3/2")

    q = replace(q, coverage=(Count("direct", 2),), tp=2)
    c = replace(c, query=q)
    pair = (piece(0, (1, 0)), piece(1, (0, 1)))
    worst = Demand(("utility", "cost"), "worst", True)
    assert truth(c, pair, worst) == ("OPTIMAL", (F(1, 2), -2))
    assert truth(c, pair, replace(worst, randomize=False)) == ("OPTIMAL", (0, -2))
    assert truth(c, pair, replace(worst, floor=1)) == ("PROMISE_CONFLICT", ())
    a = pair[0]
    ghost = World((0, 0), (0,), {"S0.0.0": ()})
    a = replace(a, model=replace(a.model, rows=(*a.model.rows, ghost)))
    assert truth(c, (a, pair[1]), worst) == ("HARD_INFEASIBLE", ())
    print("worst utility private 1/2 pure 0, quality and hard conflicts")

    # The cap permits the pair, yet neither single can be followed by the other.
    b = sample.sections[0]
    d = replace(b.device, width=2, price=lambda s, batch: (3 - len(batch),) * len(batch))
    b = replace(b, device=d, language=replace(b.language, disabled={"S1"}))
    c = replace(
        sample.contract,
        domain=replace(sample.contract.domain, items=sample.contract.domain.items[:2]),
        query=replace(q, k=0),
        tie_ids=sample.contract.tie_ids[:2],
    )
    assert truth(c, (b,), replace(query, epsilon=None)) == ("OPTIMAL", (-2,))
    one = replace(b, device=replace(d, width=1))
    assert truth(c, (one,), replace(query, epsilon=None)) == ("HARD_INFEASIBLE", ())
    print("K=0 full direct coverage batch 2, singles infeasible")
