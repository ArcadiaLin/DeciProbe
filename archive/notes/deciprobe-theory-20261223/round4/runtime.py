"""T81. Reserve executable suffixes, settle paid receipts and freeze before audit."""

from dataclasses import dataclass, field
from fractions import Fraction as F

from certification import Frozen, certify
from decide import Lottery, decide
from physical import Bill, Evidence, Feedback, Missing, Space, Wave, count, dist, exact
from search import Illegal, Policy, evaluate, terminal
from transfer import compare


@dataclass(frozen=True)
class Intent:
    levels: tuple
    promises: tuple
    randomize: bool

    def __post_init__(self):
        object.__setattr__(self, "levels", tuple(tuple(group) for group in self.levels))
        object.__setattr__(self, "promises", tuple(self.promises))
        if not self.levels or not all(self.levels) or type(self.randomize) is not bool:
            raise ValueError("supply goals and a randomization rule")

    def plan(self, p, **options):
        from mosaic import Mosaic

        if type(p) is Mosaic:
            return p.optimize(self, **options)
        return decide(p, self.levels, promises=self.promises, randomize=self.randomize, **options)

    def rows(self, p):
        return tuple(r.check(p.h) for group in (*self.levels, self.promises) for r in group)


@dataclass(frozen=True)
class Guard:
    """Fixed before the query. Only for the separate utility-protection run."""

    alpha: F
    tv: F
    weights: tuple

    def __post_init__(self):
        if not (0 <= exact(self.alpha) < 1 and 0 <= exact(self.tv) <= 1):
            raise ValueError("invalid uncertainty declaration")
        object.__setattr__(self, "weights", dist(self.weights, len(self.weights)))


@dataclass(frozen=True)
class Record:
    action: Wave
    # For every independent and pooled row, in Budget.rows() order.
    continuation: tuple[int, ...]
    receipt: object
    revision: str
    released: bool


@dataclass
class _AuditAccount:
    limit: int
    opened: bool = False
    charges: list = field(default_factory=list)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # Duplicating a frozen receipt must not manufacture new audit rights.
        return self

    def __reduce_ex__(self, protocol):
        raise TypeError("export the frozen result, not a live audit account")


@dataclass(frozen=True)
class Run:
    status: str
    records: tuple[Record, ...]
    final: Frozen | None
    spent: Bill | None
    evidence: Evidence
    revision: str
    risk_loss: F | None
    audit_account: _AuditAccount | None = None


def _reserves(policy, budget):
    """Exact maxima along compatible paths. Never sum maxima of different receipts."""
    table = {}
    stack = [(policy, False)]
    rows = budget.rows()
    while stack:
        plan, ready = stack.pop()
        if plan in table:
            continue
        if not isinstance(plan.move, Wave):
            table[plan] = (0,) * len(rows)
        elif not ready:
            stack.append((plan, True))
            stack.extend((child, False) for child in plan.children.values())
        else:
            table[plan] = tuple(
                max(budget.charge(z.bill, axes) + table[ch][i] for z, ch in plan.children.items())
                for i, (axes, cap) in enumerate(rows)
            )
    return table


def _start(p, goal, lottery, randbelow):
    if lottery is None:
        raise Illegal("no complete plan")
    if not goal.randomize and len(lottery.parts) != 1:
        raise Illegal("contract forbids a lottery")
    checked = Lottery(tuple((a, evaluate(p, x.policy)) for a, x in lottery.parts))
    if any(checked.value(r.check(p.h)) < 0 for r in goal.promises):
        raise Illegal("the supplied plan violates an ex ante promise")
    return checked.draw(randbelow)


def _amend(p, rows, guard, s, history, plan, propose):
    if propose is None or (candidate := propose(history)) is None:
        return plan, "CONTINUE"
    if not isinstance(candidate, Policy):
        raise TypeError("offer a new continuation policy")
    try:
        new = evaluate(p, candidate, start=s)
    except Illegal:
        return plan, "REJECT_ILLEGAL"
    if guard is None:
        old = evaluate(p, plan, start=s)
        differences = [r.price.score(new) - r.price.score(old) for r in rows]
        if min(differences) >= 0 and max(differences) > 0:
            return new.policy, "SWITCH"
        return plan, "KEEP"
    decision = compare(
        p, history, plan, new.policy, alpha=guard.alpha, tv=guard.tv, weights=guard.weights
    )
    return decision.selected, decision.status


def _snapshot(p, s, answer, auditable):
    terminal(p, s, answer)
    allowed = set(auditable)
    if any(count(i) >= p.n for i in allowed):
        raise ValueError("audit identity outside the domain")
    known = {}
    paid = dict(s.log.paid)
    for (tier, i), k in p.singles.items():
        if tier == p.device.ref and k in paid:
            allowed.discard(i)  # even an invalid attempted key must not be retried
            if paid[k]:
                known[i] = int(paid[k][0] >= p.device.threshold)
    blocked = set(range(p.n)) - allowed - known.keys()
    return Frozen(
        p.n,
        answer,
        p.q.k,
        tuple(sorted(known.items())),
        tuple(sorted(blocked)),
        p.q.tp + p.q.fn,
        p.q.fp,
    )


def _check_receipt(z):
    if type(z) is not Feedback or type(z.bill) is not Bill or type(z.reads) is not tuple:
        return False
    return all(type(x) is int and x >= 0 for x in z.bill) and all(
        type(v) is tuple and all(type(x) in (int, F) for x in v) for v in z.reads
    )


def run(p, goal, lottery, *, observe, randbelow, propose=None, guard=None, auditable=()):
    """Ordinary mode preserves every declared row. Guard mode is utility-only.

    No actual scenario identifier is passed to this routine. The backend sees
    the issued wave only. Optional new plans see public paid history only.
    """
    if type(p) is not Space:
        raise Illegal("only the audited physical language can be deployed by this runtime")
    rows = goal.rows(p)
    auditable = tuple(auditable)
    if any(count(i) >= p.n for i in auditable):
        raise ValueError("unknown audit identity")
    risk = None
    if guard is not None:
        if type(guard) is not Guard or len(guard.weights) != p.h:
            raise ValueError("expected one fixed test weight per model")
        guard = Guard(guard.alpha, guard.tv, guard.weights)
        if (
            goal.promises
            or len(goal.levels) != 1
            or any(any((*r.price.spend, *r.price.coverage, *r.price.uses)) for r in rows)
        ):
            raise ValueError("statistical revisions only certify raw utility relative to seed")
        if any(sum(r.price.gain) != 1 for r in rows):
            raise ValueError("expected utility rows only")
        risk = min(F(1), guard.alpha + guard.tv) * p.k * (p.q.tp + p.q.fn + p.q.fp)
    policy = _start(p, goal, lottery, randbelow)
    budget = p.q.budget
    table = _reserves(policy, budget)
    s = p.start
    records = []
    history = ()
    while True:
        plan, revision = _amend(p, rows, guard, s, history, policy, propose)
        if plan is not policy:
            table = _reserves(plan, budget)
        action = plan.move
        if not isinstance(action, Wave):
            snapshot = _snapshot(p, s, action, auditable)
            remaining = min(
                cap - budget.charge(s.log.spent, names)
                for names, cap in budget.rows()
                if "audit" in names
            )
            return Run(
                "FROZEN",
                tuple(records),
                snapshot,
                s.log.spent,
                s.log,
                revision,
                risk,
                _AuditAccount(remaining),
            )
        protected = s.log.spent.add(Bill(audit=budget.hold))
        for (names, cap), cost in zip(budget.rows(), table[plan], strict=True):
            if budget.charge(protected, names) + cost > cap:
                raise Illegal("commitment cannot be funded")
        children = p.children(s, action)
        if not children or children.keys() != plan.children.keys():
            raise Missing("physical contract changed before dispatch")
        released = next(iter(children.values())).log.released
        if not all(t.log.released == released for t in children.values()):
            raise Illegal("tuning release must precede feedback")
        z = observe(action)
        records.append(Record(action, table[plan], z, revision, released))
        if not _check_receipt(z) or z not in children:
            b = getattr(z, "bill", None)
            charged = (
                s.log.spent.add(b)
                if type(b) is Bill and all(type(x) is int and x >= 0 for x in b)
                else None
            )
            return Run("SUPPORT_FAILURE", tuple(records), None, charged, s.log, revision, None)
        # Proposers may only observe the same numeric equivalence classes used
        # by planning. Keep the original backend representation in records.
        representative = next(key for key in children if key == z)
        history += ((action, representative),)
        policy = plan.children[z]
        s = children[z]


def audit(receipt, looks, *, epsilon, delta, reserve, observe, randbelow):
    """No planning or revision callback. Uses only the post-freeze audit account."""
    if receipt.status != "FROZEN" or receipt.final is None:
        raise Illegal("freeze before auditing")
    account = receipt.audit_account
    if account is None or account.opened:
        raise Illegal("audit account missing or already opened")
    account.opened = True
    remaining = account.limit

    def quote(i):
        fee = reserve(i)
        return None if fee is None else (count(fee),)

    def read(i):
        bit, fee = observe(i)
        account.charges.append((i, fee))
        return bit, (count(fee),)

    return certify(
        receipt.final,
        looks,
        epsilon=epsilon,
        delta=delta,
        budget=(remaining,),
        reserve=quote,
        observe=read,
        randbelow=randbelow,
    )
