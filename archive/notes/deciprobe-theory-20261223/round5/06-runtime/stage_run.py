"""T109. Run a serial plan using T95 receipts and one shared worst-case reserve."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from math import lcm

from certification import Frozen
from physical import Bill, Wave

from .contract import Denied
from .running import _PROVIDER_ERRORS, Permit, Receipt, Send, Stop, Ticket, _play, _same_ticket


@dataclass(frozen=True, kw_only=True)
class SerialTicket(Ticket):
    stage: int
    offset: int
    local_scope: str
    local_turn: int
    due: Bill


@dataclass(frozen=True)
class Result:
    status: str
    reason: str
    spent: Bill | None
    overspent: bool | None
    final: Frozen | None
    unresolved: tuple
    records: tuple
    stages: tuple
    draw: tuple | None


def _draw(choice, task, randbelow):
    if not choice.parts:
        raise Denied("NO_DECISION")
    if (
        sum(w for w, p in choice.parts) != 1
        or any(type(w) is not F or w <= 0 for w, p in choice.parts)
        or sum(w * p.loss for w, p in choice.parts) > task.epsilon
        or sum(w * p.cost for w, p in choice.parts) != choice.upper
    ):
        raise Denied("STAGE_PROMISE_CHANGED")
    if len(choice.parts) == 1:
        return choice.parts[0][1], None
    if not task.randomize or not callable(randbelow):
        raise Denied("INDEPENDENT_RANDOMNESS_REQUIRED")
    n = lcm(*(w.denominator for w, p in choice.parts))
    k = coin = randbelow(n)
    if type(k) is not int or not 0 <= k < n:
        raise Denied("BAD_DRAW")
    for w, p in choice.parts:
        k -= int(w * n)
        if k < 0:
            return p, (n, coin)
    raise Denied("BAD_DRAW")


def _holds(plan, i, cash, policy):
    """A terminal only releases its own stage, not the rest of the query."""
    order = [(policy, 0)]
    for p, paid in order:
        order.extend((t, paid + z.bill.exec) for z, t in p.children.items())
    hold = {}
    for p, paid in reversed(order):
        if not p.children:
            v = plan.reserve(i + 1, cash - paid)
        else:
            v = max(z.bill.exec + hold[t] for z, t in p.children.items())
        if paid + v > cash:
            raise Denied("STAGE_BUDGET")
        hold[p] = v
    if hold[policy] != plan.reserve(i, cash):
        raise Denied("STAGE_RESERVE_CHANGED")
    return hold


def _run(g, policy, hold, observe, task, stage, offset, turn, remaining, name, *, defer=False):
    node = g.start
    due = None
    originals = []

    def decide(f):
        nonlocal node, policy, due
        if f.state.history:
            a, z = f.state.history[-1]
            node = node.edges[a][z]
            policy = policy.children[z]
        if node.frame != f:
            raise Denied("STALE_STAGE_FRAME")
        if type(policy.move) is not Wave:
            return Stop(() if defer else policy.move, "STAGE_COMPLETE"), None
        a = policy.move
        due = g.board.quote(f, a)
        if any(z.bill != due for z in policy.children):
            raise Denied("STAGE_PRICE_CHANGED")
        if f.log.spent.exec + hold[policy] > remaining:
            raise Denied("STAGE_BUDGET")
        rows = tuple(hold[policy] if "exec" in axes else 0 for axes, _ in g.q.budget.rows())
        return Send(a, name, at_quote=True), Permit(due, rows, False, frozenset(policy.children))

    def send(t):
        outer = SerialTicket(
            task.scope,
            t.protocol,
            t.version,
            turn + t.turn,
            t.wave,
            t.requests,
            stage=stage,
            offset=offset,
            local_scope=t.scope,
            local_turn=t.turn,
            due=due,
        )
        try:
            reply = observe(outer)
        except (Denied, *_PROVIDER_ERRORS) as exc:
            reply = ("TRANSPORT_ERROR", type(exc).__name__)
        originals.append((outer, reply))
        if type(reply) is not Receipt:
            return reply
        return Receipt(
            t if _same_ticket(outer, reply.ticket) else None,
            reply.feedback,
        )

    out = _play(g.board, decide, send, ())
    records = tuple(
        replace(
            r,
            ticket=t,
            receipt=z,
            returned=tuple(offset + j for j in r.returned),
            owed=tuple((a, offset + j) for a, j in r.owed),
        )
        for r, (t, z) in zip(out.records, originals, strict=True)
    )
    return out, records


def inspect_plan(answer, plan, *, details=False):
    """Forward occupancy on purchased fees, including hard histories of zero weight."""
    balances = {plan.balance_key(0, answer.task.capacity): F(1)}
    cost = loss = F()
    evidence = []
    policies = []
    for j, t in enumerate(answer.tables):
        nxt = {}
        checked = {}
        for cash, frequency in sorted(balances.items()):
            name = plan.pick(j, cash)
            choice = t.choices[name]
            if name not in checked:
                checked[name] = choice.verify(t.graph)
            profile = choice.profile
            loss += frequency * profile.loss
            reserve = plan.reserve(j, cash)
            if reserve > cash or reserve != max(
                d + plan.reserve(j + 1, cash - d) for d, _, _ in profile.rows
            ):
                raise Denied("STAGE_RESERVE_CHANGED")
            if details:
                evidence.append(
                    {
                        "stage": j,
                        "balance_key": cash,
                        "mass": frequency,
                        "program": name,
                        "reserve": reserve,
                    }
                )
            for d, mass, _ in profile.rows:
                key = plan.balance_key(j + 1, cash - d)
                cost += d * frequency * mass
                nxt[key] = nxt.get(key, F()) + frequency * mass
        balances = nxt
        policies.append(checked)
    if sum(balances.values()) != 1 or cost != plan.cost or loss != plan.loss:
        raise Denied("STAGE_VALUE_CHANGED")
    return policies, tuple(evidence)


def execute(answer, observe, *, randbelow=None):
    task = answer.task
    c = task.contract
    budget = c.query.budget
    verified = {p: inspect_plan(answer, p)[0] for _, p in answer.choice.parts}
    plan, coin = _draw(answer.choice, task, randbelow)
    records = []
    completion = []
    returned = []
    known = []
    blocked = []
    covered = set()
    offset = 0
    spent = Bill()

    def result(status, reason, frozen=None):
        extra = None if spent is None else not budget.fits(spent)
        return Result(
            status,
            reason,
            spent,
            extra,
            frozen,
            tuple(i for i in range(c.n) if i not in covered),
            tuple(records),
            tuple(completion),
            coin,
        )

    for i, table in enumerate(answer.tables):
        cash = task.capacity - spent.exec
        name = plan.pick(i, cash)
        g = table.graph
        policy = verified[plan][i][name]
        holds = _holds(plan, i, cash, policy)
        completion.append((i, offset, name, cash, holds[policy]))
        out, steps = _run(g, policy, holds, observe, task, i, offset, len(records), cash, name)
        records.extend(replace(r, returned=tuple(returned) + r.returned) for r in steps)
        spent = None if out.spent is None else spent.add(out.spent)
        covered.update(offset + j for j in out.frame.coverage[0])
        if out.final is None:
            return result(out.status, out.reason)
        if spent is None or not budget.fits(spent):
            return result("SUPPORT_FAILURE", "STAGE_BUDGET")
        returned.extend(offset + j for j in out.final.returned)
        known.extend((offset + j, x) for j, x in out.final.known)
        blocked.extend(offset + j for j in out.final.blocked)
        offset += g.n
    if offset != c.n or len(covered) != c.n:
        return result("REFUSED", "STAGE_COMPLETION")
    frozen = Frozen(
        c.n,
        tuple(returned),
        None,
        tuple(known),
        tuple(blocked),
        c.query.tp + c.query.fn,
        c.query.fp,
    )
    return result("FROZEN", "COVERED", frozen)
