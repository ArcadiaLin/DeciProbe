"""T101. Run a T97 plan on native T99 receipts, using only declared observation cells."""

from dataclasses import dataclass, replace

if __package__:
    from .portable import Session
else:
    from portable import Session

from engine.contract import Denied, rate
from engine.deploy import _reject_random, _revalidate
from engine.graph import Language, Model, unrestricted
from engine.guards import Board, WidthFees, isolated_views, release_for
from engine.running import (
    Permit,
    Receipt,
    Send,
    Stop,
    Ticket,
    _play,
    _same_ticket,
    canonical,
    transition,
)
from engine.solve import _score, _target
from physical import Feedback, Wave, exact, ordered
from runtime import _reserves


def _check(ok, code):
    if not ok:
        raise Denied(code)


@dataclass(frozen=True)
class Projection:
    """External *conditional* hypotheses. A provenance name cannot establish their truth.

    The hard support must include every native projected prefix, even zero-mass ones.
    Each statistical column describes the joint law of those prefixes and the reference.
    """

    model: Model
    support_basis: str
    joint_basis: str
    cuts: tuple = ()  # optional additional raw-score boundaries for every S0

    def __post_init__(self):
        for basis in (self.support_basis, self.joint_basis):
            _check(type(basis) is str and basis.strip(), "MISSING_PROJECTION_BASIS")
        cuts = tuple(map(exact, ordered(self.cuts)))
        if tuple(sorted(set(cuts))) != cuts or any(not 0 <= x <= 1 for x in cuts):
            raise ValueError("supply strictly increasing exact S0 thresholds")
        object.__setattr__(self, "cuts", cuts)

    def signature(self, f, wave, feedback):
        """Input is an already canonical, paid or hypothetical, ordered reply."""
        c = f.contract
        result = []
        for k, raw in zip(wave.keys, feedback.reads, strict=True):
            r = f.spec[k]
            if not raw:
                result.append(("failed",))
            elif r.kind == "S0":
                p = c.mapped(r.tier, r.ids[0], raw[0])
                result.append(
                    (
                        raw[0] >= c.query.min_score,
                        p if r.tier == c.ref else None,
                        p >= c.tau,
                        tuple(raw[0] >= cut for cut in self.cuts),
                    )
                )
            else:
                _check(r.grouped, "UNSUPPORTED_PRIMITIVE")
                result.append(tuple(g.expand(r.kind, r.ids, raw) for g in r.gates))
        return tuple(result), feedback.bill


def _index(session, g, projection):
    """Check every registered action, including all hard rows outside the chosen path."""
    board = session.board
    _check(
        type(projection) is Projection
        and g.model is projection.model
        and g.board is board
        and g._sealed
        and g.model.bind(board) == g.worlds,
        "PROJECTION_SCOPE",
    )
    _check(
        type(board) is Board
        and board is session._bound_board
        and board.closed_menu
        and board.shape is isolated_views
        and type(board.price) is WidthFees
        and board.price.by_tier
        and board.price.rate == session._static_fee
        and board.offers == session._offers
        and board.contract.calibrate is rate
        and session._bge is None
        and type(g.language) is Language
        and g.language.permit is unrestricted,
        "NONSTATIC_PROFILE",
    )
    root = board.frame()
    _check(root == g.start.frame, "STALE_FRAME")
    _check(
        all(
            r.kind in ("S0", "S1", "S2") and not r.needs and not r.when and r.anchor_for is None
            for r in root.spec.values()
        ),
        "NONSTATIC_PROFILE",
    )
    tables = {}
    for node in g.nodes:
        f = node.frame
        _check(f.spec == root.spec and f.good == root.good, "CHANGED_REGISTRY")
        for a, edges in node.edges.items():
            _check(g.language.accepts(f, a), "OUTSIDE_LANGUAGE")
            first = board.quote(f, a)
            branch = {}
            # Recreate the exact T97 feedback partition, not just its positive-mass part.
            groups = {}
            for i in node.possible:
                z = canonical(board, f, a, g.model.predict(i, f, a))
                groups.setdefault(z, []).append(i)
            _check(edges.keys() == groups.keys(), "STALE_SUPPORT")
            for z, child in edges.items():
                _check(z.bill == first, "NONDETERMINISTIC_PRICE")
                _check(
                    tuple(groups[z]) == child.possible
                    and transition(board, f, a, z, release_for(f, first)) == child.frame,
                    "STALE_TRANSITION",
                )
                cell = projection.signature(f, a, z)
                _check(cell not in branch, "AMBIGUOUS_CELL")
                branch[cell] = (z, child)
            tables[node, a] = branch
    return tables


def _same_state(f, shadow):
    """Only scores and the derived diagnostic ranking can differ, never return rights."""

    def physical(x):
        return (
            x.contract,
            x.width,
            x.spec,
            x.good,
            x.declined,
            x.singles,
            x.ready,
            x.valid,
            x.coverage,
            x.missing,
            x.eligible,
            x.log.closed,
            x.log.owed,
            x.log.released,
            x.log.activation,
            x.log.spent,
            x.state.probe_spent,
            tuple((k, bool(raw)) for k, raw in x.log.paid),
            {i: (t, p if t == x.contract.ref else None) for i, (t, p) in x.top.items()},
        )

    return physical(f) == physical(shadow)


def _verify(decision):
    """As in T97, re-evaluate every ticket before drawing an independent coin."""
    goal = decision.goal
    plan = _revalidate(decision.graph, goal, decision.plan)
    score = _score(plan, goal)
    _check(decision.lower is None or score[0] >= decision.lower, "STALE_GUARANTEE")
    if decision.proof and decision.basis != "A2":
        fixed = decision.proof[0].fixed
        _check(score[: len(fixed)] == fixed, "STALE_GUARANTEE")
    _check(all(plan.value(r) >= 0 for r in _target(goal, score)), "BROKEN_PROMISE")
    return plan


def dispatch(session, decision, projection, *, randbelow=None):
    """T95 owns the only ledger. No online suffix replacement or new audit purchase."""
    _check(type(session) is Session and not session._used, "SESSION_REQUIRED")
    g = decision.graph
    tables = _index(session, g, projection)
    plan = _verify(decision)
    policy = plan.draw(_reject_random if randbelow is None else randbelow)
    reserves = _reserves(policy, g.q.budget)
    board, node = g.board, g.start
    current = None

    def decide(f):
        nonlocal node, policy, current
        if f.state.history:
            a, z = f.state.history[-1]
            _check(policy.move == a, "STALE_CONTINUATION")
            cell = projection.signature(current, a, z)
            table = tables[node, a]
            _check(cell in table, "UNMODELED_CELL")
            representative, node = table[cell]
            policy = policy.children[representative]
        _check(_same_state(f, node.frame), "PROJECTION_DRIFT")
        current = f
        a = policy.move
        if type(a) is not Wave:
            return Stop(a, "PROJECTED"), None
        _check(policy.children.keys() == node.edges[a].keys(), "STALE_SUPPORT")
        first = board.quote(f, a)
        _check(first == board.quote(node.frame, a), "PRICE_CHANGED")
        # A finite set of exact Feedback values cannot represent the native support.
        # Check cell membership at the start of the next turn, before *any* decision.
        return Send(a, "PROJECTED"), Permit(first, reserves[policy], release_for(f, first))

    def observe(ticket):
        c = current.contract
        batch = tuple(current.spec[k] for k in policy.move.keys)
        expected = Ticket(
            c.domain.identity,
            c.protocol,
            board.version,
            len(current.state.history),
            policy.move,
            batch,
        )
        if session.board is not board or not _same_ticket(expected, ticket):
            raise RuntimeError("wrong dispatch")
        bill = board.quote(current, policy.move)
        try:
            reads = session._wave_read(batch, current.state.paid)
        except (KeyError, OSError, ValueError, TypeError, EOFError, StopIteration) as error:
            session.incident = (ticket.turn, getattr(error, "code", "READER_FAILURE"))
            reads = ()
        return Receipt(ticket, Feedback(reads, bill))

    session._used = True
    outcome = _play(board, decide, observe, ())
    if outcome.status == "REFUSED" and outcome.records:
        return replace(outcome, status="SUPPORT_FAILURE")
    return outcome
