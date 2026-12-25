"""T115–116. Verify the bound and all eligible branches before the first dispatch."""

from collections import deque
from fractions import Fraction as F
from math import lcm

from physical import Bill

from .certified import Action, _direct, _domain, _group, _pair
from .contract import Denied
from .running import Send, Stop


def _require(ok):
    if not ok:
        raise Denied("CHANGED_GATE_CERTIFICATE")


def validate(answer):
    board, language, target = answer.board, answer.language, answer.target
    frame, keys, compulsory, cap = _domain(board, target, language)
    data = target.calibration
    hist = data.bind(board, frame) if data is not None else {}
    batches = _direct(board, frame, keys)
    direct = {s.edge.tag: s for batch in batches for s in batch}
    x = answer.choice
    _require(x.parts and (target.randomize or len(x.parts) == 1))
    _require(sum(w for w, _ in x.parts) == 1 and cap == answer.capacity)
    cost = loss = F()
    checked = set()

    def check(s):
        tag = s.edge.tag
        _require(answer.segments[tag] == s)
        if tag in checked:
            return
        if s.switch is not None:
            lead = s.switch.lead
            follow = s.switch.follow
            _require(target.feedback and lead.switch is None and follow.switch is None)
            check(lead)
            check(follow)
            _require(s in _pair(lead, follow, lambda _: tag))
        elif s.bound is None:
            _require(direct.get(tag) == s)
        else:
            wave = s.first.wave
            r = frame.spec[wave.keys[0]]
            _require(r.grouped and wave.gates[0] in r.gates)
            fresh = _group(
                board, frame, keys, compulsory, language, data, hist, batches, r, wave.gates[0], tag
            )
            _require(fresh == s)
        checked.add(tag)

    for weight, path in x.parts:
        _require(type(weight) is F and weight > 0)
        start = debit = 0
        for e in path:
            s = answer.segments[e.tag]
            _require(e == s.edge and e.start == start)
            check(s)
            debit += e.hold
            cost += weight * e.cost
            loss += weight * e.loss
            start = e.end
        _require(start == frame.contract.n and debit <= cap)
    _require((cost, loss) == (x.upper, x.loss) and answer.loss <= target.epsilon)
    return frame


def _full(item):
    return (item,) if type(item) is Action else item.full


def _hold(item):
    return item.price if type(item) is Action else item.edge.hold


def _advance(item, frame, z):
    if type(item) is Action:
        return ()
    if item.switch is None:
        if item.bound is None:
            return ()
        return tuple((a, "confirm/" + item.edge.tag) for a in item.branch(frame, z.reads[0]))
    pair = item.switch
    verify = pair.lead.branch(frame, z.reads[0])
    rest = tuple((a, "confirm/" + pair.lead.edge.tag) for a in verify)
    if sum(a.price for a in verify) <= pair.rule.cutoff:
        return rest + ((pair.follow, "trigger/" + pair.follow.edge.tag),)
    return rest + tuple((a, "bypass/" + pair.follow.edge.tag) for a in pair.follow.full)


def draw_route(answer, randbelow):
    initial = validate(answer)
    parts = answer.choice.parts
    den = lcm(*(w.denominator for w, _ in parts))
    if den > 1 and not callable(randbelow):
        raise Denied("INDEPENDENT_RANDOMNESS_REQUIRED")
    draw = randbelow(den) if den > 1 else 0
    if type(draw) is not int or not 0 <= draw < den:
        raise Denied("BAD_DRAW")
    for w, path in parts:
        draw -= int(w * den)
        if draw < 0:
            break
    items = tuple((answer.segments[e.tag], e.tag) for e in path)
    return initial, items


def choose(answer, randbelow):
    _, items = draw_route(answer, randbelow)

    def play(frame):
        pending = deque(items)
        for wave, z in frame.state.history:
            _require(bool(pending))
            item, _ = pending.popleft()
            first = item if type(item) is Action else item.first
            _require(wave == first.wave and z.bill == Bill(exec=first.price))
            pending.extendleft(reversed(_advance(item, frame, z)))
        if pending:
            item, reason = pending.popleft()
            first = item if type(item) is Action else item.first
            if answer.board.quote(frame, first.wave) != Bill(exec=first.price):
                raise Denied("CHANGED_GATE_PRICE")
            # The unconditional reference suffix proves coverage. The larger hold
            # covers every actual gate and the current feedback-dependent branch.
            witness = tuple(a.wave for a in _full(item)) if first.wave.gates else ()
            witness += tuple(a.wave for s, _ in pending for a in _full(s))
            reserve = _hold(item) + sum(_hold(s) for s, _ in pending)
            return Send(first.wave, reason, witness, retain=Bill(exec=reserve), at_quote=True)
        c = frame.contract
        hits = sorted(
            (i for i in frame.eligible if frame.top[i] == (c.ref, 1)), key=c.tie_ids.__getitem__
        )
        return Stop(tuple(hits[: c.k]), "CERTIFIED_PLACEMENT_COMPLETE")

    return play
