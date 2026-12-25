"""06. Synchronous execution. No simulator table, private row or gold label here."""

from dataclasses import dataclass, fields, is_dataclass, replace
from fractions import Fraction as F

from certification import Frozen
from physical import Bill, Evidence, Feedback, Missing, Request, Wave, count
from runtime import Run as AuditRun
from runtime import _AuditAccount
from runtime import audit as inspect_frozen

from .contract import Denied, Frame, State, describe, typed_bill
from .guards import Board, protect

# External availability, price and feedback providers can break a declared
# guarantee. Never erase a previously settled prefix when that happens.
_PROVIDER_ERRORS = (
    ValueError,
    TypeError,
    LookupError,
    AttributeError,
    OSError,
    EOFError,
    StopIteration,
    RuntimeError,
    Missing,
)


@dataclass(frozen=True)
class Stop:
    answer: tuple[int, ...] | None = None
    reason: str = "END"
    revision: str | None = None


@dataclass(frozen=True)
class Send:
    wave: Wave
    reason: str
    # Optional unconditional backup. It is verified, never trusted by the executor.
    witness: tuple[Wave, ...] | None = None
    # Optional larger retention, including the current wave. Never waives verification.
    retain: Bill | None = None
    at_quote: bool = False


@dataclass(frozen=True)
class Ticket:
    scope: str
    protocol: str
    version: str
    turn: int
    wave: Wave
    requests: tuple[Request, ...] = ()


@dataclass(frozen=True)
class Receipt:
    ticket: Ticket
    feedback: Feedback


@dataclass(frozen=True)
class Record:
    ticket: Ticket
    reason: str
    reserve: tuple[int, ...]  # remaining path maxima per individual and pooled row
    first: Bill
    receipt: object
    owed: tuple[tuple[int, int], ...] | None
    returned: tuple[int, ...] | None
    released: bool
    settled_reads: tuple | None = None  # Only accepted receipts are part of the history.
    remaining_checks: int | None = None  # T119 compact trace only, snapshots omitted.


@dataclass(frozen=True)
class Outcome:
    status: str
    reason: str
    frame: Frame
    records: tuple[Record, ...]
    spent: Bill | None
    final: Frozen | None = None
    _audit: AuditRun | None = None
    failed_probe: int = 0
    probe_excess: bool = False
    revision: str | None = None

    @property
    def probe_spent(self):
        return None if self.spent is None else self.frame.state.probe_spent + self.failed_probe

    @property
    def unresolved(self):
        return tuple(i for i in range(self.frame.contract.n) if i not in self.frame.coverage[0])

    @property
    def overspent(self):
        if self.spent is None:
            return None
        b = self.frame.contract.query.budget
        return self.probe_excess or any(b.charge(self.spent, axes) > cap for axes, cap in b.rows())

    @property
    def audit_spent(self):
        if self._audit is None:
            return 0
        return sum(charge for _, charge in self._audit.audit_account.charges)

    def audit(self, looks, **options):
        if self._audit is None:
            raise Denied("FREEZE_REQUIRED")
        return inspect_frozen(self._audit, looks, **options)


def _freeze(f, records, stop, auditable):
    c = f.contract
    returned = f.finish(f.admission() if stop.answer is None else stop.answer)
    q = c.query
    allowed = set(auditable)
    if any(count(i) >= c.n for i in allowed):
        raise ValueError("unknown audit item")
    known = tuple(sorted((i, int(p)) for i, (t, p) in f.top.items() if t == c.ref))
    paid = f.state.paid
    attempted = {i for (t, i), k in f.singles.items() if t == c.ref and k in paid}
    blocked = tuple(sorted((set(range(c.n)) - (allowed - attempted)) - dict(known).keys()))
    final = Frozen(c.n, returned, q.k, known, blocked, q.tp + q.fn, q.fp)
    budget = q.budget
    remaining = min(
        cap - budget.charge(f.log.spent, names) for names, cap in budget.rows() if "audit" in names
    )
    # T81 owns one audit account for this frozen result, including shallow/deep copies.
    run = AuditRun("FROZEN", (), final, f.log.spent, f.log, "NONE", None, _AuditAccount(remaining))
    return Outcome(
        "FROZEN", stop.reason, f, tuple(records), f.log.spent, final, run, revision=stop.revision
    )


def _observation(r, raw, good, error):
    if type(raw) is not tuple or any(type(x) not in (int, F) for x in raw):
        return False
    if not raw:
        return not good
    if r.kind in ("S0", "S1"):
        return len(raw) == 1 and 0 <= raw[0] <= 1
    if r.kind == "S2":
        return (
            len(raw) == len(r.ids) + 2
            and min(raw) >= 0
            and max(raw) <= 1
            and abs(sum(raw) - 1) <= error
        )
    return True  # scored or materialized values have adapter-specific domains


def canonical(board, f, wave, z):
    """Validate each prediction before merging equivalent feedback cells."""
    if (
        type(z) is not Feedback
        or not typed_bill(z.bill)
        or type(z.reads) is not tuple
        or len(z.reads) != len(wave.keys)
    ):
        raise Denied("BAD_RECEIPT")
    for k, raw in zip(wave.keys, z.reads, strict=True):
        if not _observation(f.spec[k], raw, k in f.good, board.choice_error):
            raise Denied("UNSUPPORTED_READ", k)
    return Feedback(tuple(tuple(map(F, v)) for v in z.reads), z.bill)


def transition(board, f, wave, z, released):
    """Pure history update, shared by planning simulations and actual settlement."""
    # Preserve the original representation in Record alone.
    z = canonical(board, f, wave, z)
    gates = iter(wave.gates)
    closed, owed, valid = set(f.log.closed), set(f.log.owed), set(f.valid)
    for k, raw in zip(wave.keys, z.reads, strict=True):
        r = f.spec[k]
        if r.kind == "S0" and raw:
            valid.add((r.tier, r.ids[0]))
        if r.grouped:
            expand = next(gates).expand(r.kind, r.ids, raw)
            owed.update((r.tier, i) for i in expand)
            closed.update(set(r.ids) - set(expand))
    active = f.log.activation
    if not active and set(f.contract.query.monitor).intersection(wave.keys):
        active = 2 if f.log.paid else 1
    paid = f.log.paid + tuple(zip(wave.keys, z.reads, strict=True))
    log = Evidence(
        paid, f.log.spent.add(z.bill), frozenset(closed), frozenset(owed - valid), active, released
    )
    extra = z.bill.exec if board.probes.intersection(wave.keys) else 0
    state = State(log, f.state.history + ((wave, z),), f.state.probe_spent + extra)
    try:
        out = board.frame(state)
    except _PROVIDER_ERRORS as e:
        raise Denied("BAD_REGISTRY", str(e)) from e
    if not f.spec.items() <= out.spec.items() or not f.good <= out.good:
        raise Denied("CHANGED_REGISTRY")
    return out


def _resolve(board, f, proposal):
    if type(proposal) is Stop:
        f.finish(f.admission() if proposal.answer is None else proposal.answer)
        return proposal, None
    if type(proposal) is Wave:
        proposal = Send(proposal, "PLAN")
    if type(proposal) is not Send or type(proposal.wave) is not Wave:
        raise Denied("BAD_PROPOSAL")
    cover = protect(board, f, proposal.wave, witness=proposal.witness)
    if (total := proposal.retain) is not None:
        if not typed_bill(total) or any(x < y for x, y in zip(total, cover.total, strict=True)):
            raise Denied("INVALID_RETENTION")
        if not f.contract.query.budget.fits(f.log.spent.add(total)):
            raise Denied("COMPLETION_CAP", total)
        cover = replace(cover, total=total)
    return proposal, cover


@dataclass(frozen=True)
class Permit:
    first: Bill
    reserve: tuple[int, ...]
    released: bool
    cells: frozenset[Feedback] | None = None


def run(board: Board, plan, observe, *, repair=False, auditable=()):
    """Physical execution only. An expected-value promise requires model validation.

    The strict mode reports a baseline's failure. With repair=True a refuted
    proposal can fall back to the last verified route.
    """
    saved = None

    def decide(f):
        nonlocal saved
        try:
            action, cover = _resolve(board, f, plan(f))
        except Denied as e:
            if not repair:
                raise
            why = "FALLBACK/" + e.code
            if f.can_stop:
                return Stop(reason=why), None
            if saved is None:
                saved = tuple(w for w, _ in protect(board, f).rest)
            if not saved:
                raise Denied("LOST_WITNESS") from e
            action, cover = _resolve(board, f, Send(saved[0], why, saved[1:]))
        if type(action) is Stop:
            return action, None
        saved = tuple(w for w, _ in cover.rest)
        return action, Permit(cover.first, cover.rows(f.contract.query.budget), cover.released)

    return _play(board, decide, observe, auditable)


def _request(ticket, observe):
    try:
        receipt = observe(ticket)
    except (Denied, *_PROVIDER_ERRORS) as error:
        # A lost receipt does not imply a free dispatch.
        receipt = ("TRANSPORT_ERROR", type(error).__name__)
    bill = getattr(getattr(receipt, "feedback", None), "bill", None)
    return receipt, bill if typed_bill(bill) else None


def _same_ticket(expected, reply):
    """A copied ticket must preserve types even where Python compares 1 == True."""
    if expected is reply:
        return True
    if type(expected) is not type(reply):
        return False
    if isinstance(expected, tuple):
        return len(expected) == len(reply) and all(
            _same_ticket(a, b) for a, b in zip(expected, reply, strict=True)
        )
    if is_dataclass(expected):
        return all(
            _same_ticket(getattr(expected, f.name), getattr(reply, f.name))
            for f in fields(expected)
        )
    return expected == reply


def _check_receipt(receipt, ticket, bill, first, at_quote):
    if type(receipt) is not Receipt:
        raise Denied("NO_RECEIPT")
    if not _same_ticket(ticket, receipt.ticket):
        raise Denied("FOREIGN_RECEIPT")
    if bill is None or any(x > cap for x, cap in zip(bill, first, strict=True)):
        raise Denied("PRICE_VIOLATION")
    if at_quote and bill != first:
        raise Denied("SETTLEMENT_MISMATCH")
    return receipt.feedback


def _play(board, decide, observe, auditable):
    """General dispatch loop for both unconditional and contingent reserves."""
    auditable = tuple(auditable)
    if any(count(i) >= board.contract.n for i in auditable):
        raise ValueError("unknown audit item")
    c = board.contract
    records = []
    try:
        f = board.frame()
    except (Denied, *_PROVIDER_ERRORS) as error:
        # No ticket of this invocation has been sent. Return an empty local
        # frame, so the caller can still report bills from earlier sections.
        empty = describe(c, State(), board.width, (), (), ())
        return Outcome("SUPPORT_FAILURE", "BAD_REGISTRY " + type(error).__name__, empty, (), Bill())
    budget = c.query.budget
    while True:
        try:
            action, permit = decide(f)
            if type(action) is Stop:
                return _freeze(f, records, action, auditable)
            if type(action) is not Send or type(action.wave) is not Wave:
                raise Denied("BAD_PROPOSAL")
            if board.quote(f, action.wave) != permit.first:
                raise Denied("PRICE_CHANGED")
            hold = f.log.spent.add(Bill(audit=budget.hold))
            if any(
                budget.charge(hold, axes) + count(cost) > cap
                for (axes, cap), cost in zip(budget.rows(), permit.reserve, strict=True)
            ):
                raise Denied("COMPLETION_CAP")
        except Denied as e:
            return Outcome("REFUSED", str(e), f, tuple(records), f.log.spent)
        except _PROVIDER_ERRORS as error:
            reason = "UNAVAILABLE_PLAN " + type(error).__name__
            return Outcome("SUPPORT_FAILURE", reason, f, tuple(records), f.log.spent)
        specs = tuple(f.spec[k] for k in action.wave.keys)
        ticket = Ticket(
            c.domain.identity, c.protocol, board.version, len(records), action.wave, specs
        )
        receipt, bill = _request(ticket, observe)
        actual = f.log.spent.add(bill) if bill is not None else None
        why = None
        try:
            z = _check_receipt(receipt, ticket, bill, permit.first, action.at_quote)
            child = transition(board, f, action.wave, z, permit.released)
            if permit.cells is not None and child.state.history[-1][1] not in permit.cells:
                raise Denied("UNMODELED_RECEIPT")
            f = child
        except Denied as e:
            why = str(e)
        records.append(
            Record(
                ticket,
                action.reason,
                permit.reserve,
                permit.first,
                receipt,
                tuple(sorted(f.log.owed)),
                f.admission(),
                permit.released,
                f.state.history[-1][1].reads if why is None else None,
            )
        )
        if why is not None:
            probe = (
                bill.exec
                if actual is not None and board.probes.intersection(action.wave.keys)
                else 0
            )
            excess = board.probe_cap is not None and f.state.probe_spent + probe > board.probe_cap
            return Outcome(
                "SUPPORT_FAILURE",
                why,
                f,
                tuple(records),
                actual,
                failed_probe=probe,
                probe_excess=excess,
            )
