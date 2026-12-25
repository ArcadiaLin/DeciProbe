"""T97. Validate ex ante promises and transfer their remaining slack to suffixes."""

from fractions import Fraction as F

from decide import Lottery
from physical import Wave
from runtime import _reserves
from search import Illegal, evaluate

from .contract import Denied
from .guards import release_for
from .running import Permit, Send, Stop, _play
from .solve import _score, _target


class ProposalLimit(Exception):
    """An optional proposer or its candidate ran out of planning resources."""


def _optional(call, frame):
    # Only callback timeouts are optional. Graph checks and actual dispatch
    # must report their own errors even when the exception type is identical.
    try:
        return call(frame)
    except TimeoutError as error:
        raise ProposalLimit from error


def _candidate(g, node, propose):
    if propose is None:
        return None, "CONTINUE"
    try:
        alt = _optional(propose, node.frame)
        if alt is None:
            return None, "CONTINUE"
        try:
            point = g.compile(lambda f: _optional(alt, f), start=node, extend=False)
        except (Illegal, Denied):
            return None, "REJECT_ILLEGAL"
    except ProposalLimit:
        return None, "REJECT_PROPOSAL_LIMIT"
    return point, "KEEP"


def _reject_random(n):
    raise Denied("INDEPENDENT_RANDOMNESS_REQUIRED")


def _revalidate(g, goal, plan):
    if goal is None or plan is None:
        raise Denied("NO_DECISION")
    if len(plan.parts) > 1 and not goal.randomize:
        raise Denied("RANDOMIZATION_FORBIDDEN")
    tickets = []
    for weight, entry in plan.parts:
        proof = evaluate(g, entry.policy)
        if (entry.value, entry.cost, entry.covered, entry.uses) != (
            proof.value,
            proof.cost,
            proof.covered,
            proof.uses,
        ):
            raise Denied("STALE_VALUATION")
        tickets.append((weight, proof))
    return Lottery(tuple(tickets))


def dispatch(decision, observe, *, randbelow=None, propose=None, auditable=()):
    """Each history can spend only the slack assigned before its feedback arrives.

    A proposer receives the visible frame and returns a pure suffix program
    within this graph, never an unknown new physical action or an actual row.
    Either callback may raise ProposalLimit or TimeoutError to decline this
    revision and continue the most recently verified suffix.
    """
    g, goal = decision.graph, decision.goal
    verified = _revalidate(g, goal, decision.plan)
    achieved = _score(verified, goal)
    if decision.lower is not None and achieved[0] < decision.lower:
        raise Denied("STALE_GUARANTEE")
    if decision.proof and decision.basis != "A2":
        fixed = decision.proof[0].fixed
        if achieved[: len(fixed)] != fixed:
            raise Denied("STALE_GUARANTEE")
    rows = _target(goal, achieved)
    credit = tuple(verified.value(r) for r in rows)
    if min(credit) < 0:
        raise Denied("BROKEN_PROMISE")
    # Each ticket receives its own probability times total slack. After
    # conditioning on that ticket, the normalized allowance is credit.
    policy = verified.draw(_reject_random if randbelow is None else randbelow)
    table = _reserves(policy, g.q.budget)
    node = g.start

    def decide(f):
        nonlocal credit, node, policy, table
        if f.state.history:
            wave, z = f.state.history[-1]
            if policy.move != wave or z not in policy.children:
                raise Denied("STALE_CONTINUATION")
            node = node.edges[wave][z]
            policy = policy.children[z]
        if f != node.frame:
            raise Denied("STALE_FRAME")
        new, revision = _candidate(g, node, propose)
        if new is not None:
            old = evaluate(g, policy, node)
            delta = tuple(r.price.score(new) - r.price.score(old) for r in rows)
            offered = tuple(x + y for x, y in zip(credit, delta, strict=True))
            if min(offered) >= 0 and max(delta) > 0:
                revision = "SWITCH"
                credit = offered
                policy = new.policy
                table = _reserves(policy, g.q.budget)
        if type(policy.move) is not Wave:
            return Stop(policy.move, "POLICY_STOP", revision), None
        a = policy.move
        first = g.board.quote(f, a)
        if node.edges[a].keys() != policy.children.keys():
            raise Denied("STALE_SUPPORT")
        cells = frozenset(policy.children)
        credit = tuple(F(x, len(cells)) for x in credit)
        permit = Permit(first, table[policy], release_for(f, first), cells)
        return Send(a, revision), permit

    return _play(g.board, decide, observe, auditable)
