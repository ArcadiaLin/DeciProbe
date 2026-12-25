"""T103. A paid but uninformative observation can be a public randomizer.

Graph certification checks all legal suffixes without enumerating policies.
The separate two-route test consumes an already verified physical menu.
"""

import sys
from dataclasses import dataclass, replace
from fractions import Fraction as F
from math import lcm
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "round4"))

from engine.graph import Graph, Language
from optimizer import Demand
from physical import Wave, count, dist, exact, ordered


@dataclass(frozen=True)
class Split:
    status: str
    value: F | None
    upper: F | None
    blind: F
    randomized_blind: F
    randomized_paid: F | None
    take_a: tuple | None
    units: int | None


def split(probabilities, allowed, before, after, *, max_units):
    """Symmetric opposed models. Masks 1, 2, 3 mean A, B, both. 0 blocks the whole wave.

    before=(a,b), after=(c,d) are full terminal scores of A in the two
    models. B has reversed scores. Both blind choices must be legal.
    """
    limit = count(max_units)
    masks = tuple(map(count, ordered(allowed)))
    if any(m > 3 for m in masks):
        raise ValueError("unknown continuation mask")
    p = dist(ordered(probabilities), len(masks))
    a, b = map(exact, ordered(before))
    c, d = map(exact, ordered(after))
    if not (a > b and c >= d):
        raise ValueError("need opposite rankings, labelled A on the first model")
    mixed = (a + b) / 2
    if 0 in masks:
        return Split("HARD_INFEASIBLE", None, None, b, mixed, None, None, None)
    fixed = sum((w for w, m in zip(p, masks, strict=True) if m == 1), F(0))
    free = tuple(i for i, m in enumerate(masks) if m == 3)
    right = fixed + sum(p[i] for i in free)

    def value(x):
        return d + (c - d) * min(x, 1 - x)

    ideal = value(min(right, max(fixed, F(1, 2))))
    forced = tuple(i for i, m in enumerate(masks) if m == 1)
    if right <= F(1, 2) or fixed >= F(1, 2) or c == d:
        pick = forced + free if right <= F(1, 2) else forced
        return Split("OPTIMAL", ideal, ideal, b, mixed, ideal, tuple(sorted(pick)), 0)
    den = 1
    for i in free:
        den = lcm(den, p[i].denominator)
        if den > limit:
            if value(fixed) >= value(right):
                bound, pick = value(fixed), forced
            else:
                bound, pick = value(right), forced + free
            return Split("BOUNDED", bound, ideal, b, mixed, ideal, tuple(sorted(pick)), None)
    # Keep one witness for each reachable probability sum in the flexible cells.
    back = {0: None}
    for i in free:
        step = int(p[i] * den)
        for prior in tuple(back):
            back.setdefault(prior + step, (prior, i))
    end = max(back, key=lambda m: value(fixed + F(m, den)))
    best = value(fixed + F(end, den))
    chosen = list(forced)
    while end:
        end, i = back[end]
        chosen.append(i)
    return Split("OPTIMAL", best, best, b, mixed, ideal, tuple(sorted(chosen)), den)


@dataclass(frozen=True)
class Test:
    history: tuple
    action: Wave
    reason: str
    weights: tuple = ()
    # Minimum unnormalized component improvements, individually over all paid suffixes.
    utility: tuple = ()
    savings: tuple = ()
    coverage: tuple = ()


@dataclass(frozen=True)
class Gate:
    status: str
    reason: str
    language: Language
    tests: tuple
    pairs: int


class _Keep(Exception):
    pass


def _live(g, key):
    live = {}
    without = {}
    for s in reversed(g.nodes):
        actions = {
            a
            for a, cells in s.edges.items()
            if cells and all(g.stop(t) or live[t] for t in cells.values())
        }
        live[s] = actions
        without[s] = g.stop(s) or any(
            key not in a.keys and all(without[t] for t in s.edges[a].values()) for a in actions
        )
    return live, without


def _weights(s, cells):
    act = s.evidence.active
    basis = act[0]
    mass = s.evidence.mass
    weights = []
    for z, child in cells.items():
        col = child.evidence.mass
        prob = col[basis] / mass[basis]
        if any(col[j] != prob * mass[j] for j in act):
            raise _Keep("MODEL_DEPENDENT_LAW")
        weights.append((z, prob))
    return tuple(weights)


def _terminal(g, source, target, alpha):
    """Component minima over the SAME frozen answer; no enumeration of all K-sets."""
    if not g.stop(target) or (g.k and not source.frame.eligible <= target.frame.eligible):
        raise _Keep("LOST_STOP_OR_ELIGIBILITY")
    q = g.q
    fees = q.budget
    paid = fees.cost(source.log.spent)
    replay = fees.cost(target.log.spent)
    sx = source.evidence.mass
    sy = target.evidence.mass
    answers = source.frame.eligible if g.k else ()
    u, c, v = [], [], []
    left, right = set(source.possible), set(target.possible)
    for j in range(g.h):

        def signed(i, j=j):
            w = g.worlds[i]
            return w.mass[j] * (alpha * int(i in right) - int(i in left))

        delta = tuple((signed(i), g.worlds[i].truth) for i in left | right)
        tax = -q.fn * sum(d * min(g.k, sum(truth)) for d, truth in delta)
        diff = sorted(
            sum(d * ((q.tp + q.fp + q.fn) * truth[i] - q.fp) for d, truth in delta) for i in answers
        )
        u.append(tax + sum(min(0, x) for x in diff[: g.k]))
        c.append(sx[j] * paid - alpha * sy[j] * replay)
        v.append(
            alpha * sy[j] * len(target.frame.coverage[0]) - sx[j] * len(source.frame.coverage[0])
        )
    return tuple(u + c + v)


def _minimum(g, source, target, alpha, live, tick):
    """Replay source waves at target, preserving each subsequent public feedback."""
    table = {}
    stack = [(source, target, None)]
    while stack:
        x, y, choices = stack.pop()
        if choices is None:
            tick()
            choices = []
            for a in x.edges:
                if a not in live[x]:
                    continue
                if a not in y.edges or any(x.frame.spec[k] != y.frame.spec[k] for k in a.keys):
                    raise _Keep("LOST_ACTION")
                children = x.edges[a]
                other = y.edges[a]
                if children.keys() != other.keys():
                    raise _Keep("FEEDBACK_SUPPORT")
                choices.append(tuple((child, other[z]) for z, child in children.items()))
            stack.append((x, y, choices))
            stack.extend((i, j, None) for group in choices for i, j in group)
            continue
        lines = [_terminal(g, x, y, alpha)] if g.stop(x) else []
        for group in choices:
            lines.append(tuple(map(sum, zip(*(table[pair] for pair in group), strict=True))))
        table[x, y] = tuple(map(min, zip(*lines, strict=True)))
    return table[source, target]


def screen(graph, key, demand, *, max_pairs=None, at=None):
    """Delete all uses of one key, or just one specified (node, wave) occurrence.

    On KEEP the original language is returned unchanged. DROP permits a new
    full-language solve with the same Demand and no external baseline restriction.
    """
    if type(graph) is not Graph or type(demand) is not Demand:
        raise TypeError("use a frozen Graph and Demand")
    if type(key) is not str or not key:
        raise ValueError("name one public key")
    if max_pairs is not None:
        count(max_pairs)
    g = graph
    g.compile_goal(demand)
    if at is not None:
        node, wave = at
        if (
            node not in g.nodes
            or type(wave) is not Wave
            or key not in wave.keys
            or wave not in node.edges
        ):
            raise ValueError("expected an installed occurrence of this key")
        parents = (node,)
        stack = list(node.edges[wave].values())
        while stack:
            child = stack.pop()
            if not child.expanded:
                return Gate("KEEP", "PARTIAL_GRAPH", g.language, (), 0)
            for cells in child.edges.values():
                stack.extend(cells.values())
    else:
        parents = g.nodes
    if (at is None and not g.complete) or g.missing:
        return Gate("KEEP", "PARTIAL_GRAPH", g.language, (), 0)
    live, without = _live(g, key)
    tests = []
    pairs = 0

    def tick():
        nonlocal pairs
        if max_pairs is not None and pairs >= max_pairs:
            raise _Keep("PAIR_LIMIT")
        pairs += 1

    def check(s, a):
        h = s.frame.state.history
        if a not in live[s]:
            return Test(h, a, "NO_HARD_SUFFIX")
        if not s.evidence.active:
            if not without[s]:
                raise _Keep("HARD_ONLY_NEEDED")
            return Test(h, a, "HARD_ONLY_BACKUP")
        weights = _weights(s, s.edges[a])
        linear = (
            (demand.risk == "weighted" or g.h == 1)
            and demand.floor is None
            and demand.epsilon is None
        )
        if not demand.randomize and not linear and sum(w > 0 for z, w in weights) > 1:
            raise _Keep("NEEDS_RANDOMIZATION")
        cells = [_minimum(g, s.edges[a][z], s, w, live, tick) for z, w in weights if w]
        delta = tuple(map(sum, zip(*cells, strict=True)))
        u, c, v = delta[: g.h], delta[g.h : 2 * g.h], delta[2 * g.h :]
        reason = "REPLAY"
        if min(u) < 0:
            reason = "UTILITY_LOSS"
        elif min(c) < 0:
            reason = "COST_INCREASE"
        elif "coverage" in demand.priorities and min(v) < 0:
            reason = "COVERAGE_LOSS"
        return Test(h, a, reason, weights, u, c, v)

    for s in parents:
        for a in s.edges:
            if key not in a.keys or (at is not None and a != wave):
                continue
            try:
                result = check(s, a)
            except _Keep as error:
                result = Test(s.frame.state.history, a, str(error))
            tests.append(result)
            if result.reason not in ("REPLAY", "HARD_ONLY_BACKUP", "NO_HARD_SUFFIX"):
                return Gate("KEEP", result.reason, g.language, tuple(tests), pairs)
    if not tests:
        return Gate("ABSENT", "NO_MATCH", g.language, (), pairs)
    if at is not None:
        history = node.frame.state.history
        previous = g.language.permit

        def permit(frame, a):
            if frame.state.history == history and a == wave:
                return False
            return previous(frame, a)

        tag = f"/omit/{key}/{g.nodes.index(node)}/{tuple(node.edges).index(wave)}"
        return Gate(
            "DROP",
            "ONE_OCCURRENCE",
            replace(g.language, name=g.language.name + tag, permit=permit),
            tuple(tests),
            pairs,
        )
    allowed = replace(
        g.language,
        name=g.language.name + "/omit/" + key,
        disabled_keys=g.language.disabled_keys | {key},
    )
    return Gate("DROP", "ALL_OCCURRENCES", allowed, tuple(tests), pairs)
