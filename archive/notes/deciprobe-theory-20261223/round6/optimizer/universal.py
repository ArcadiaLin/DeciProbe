"""T132. Prior-free universal utility and a converse without signal restrictions."""

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from math import isfinite

from ..applicability.cover import Completion
from ..applicability.issuance import guard
from ..contracts.quality import beyond_ceiling
from ..contracts.query import Controls, Job
from ..operators.board import Board
from ..runtime.ledger import Ledger, debit

REFERENCE_PROGRAMS = ("reference_early", "reference_full")


def _reference(job, tiers, *, full):
    """Compile a deterministic completion. Preserve the request's caps and audit."""
    q = job.q
    # Zero paired loss implies any nonpositive absolute floor. A positive hard
    # floor still needs its own proof and must survive this transformation.
    if q.utility_floor is None or q.utility_floor <= 0:
        q = replace(q, utility_floor=None, epsilon_ref=0.0)
    rule = replace(job.contract, query=q, eligibility="reference")
    if full:
        rule = replace(rule, coverage="reference", minimum=None)
    cfg = Controls(
        tiers=tiers,
        widths=job.controls.widths,
        groups=(),
        upgrades=False,
        seed=job.controls.seed,
        max_quotes=job.controls.max_quotes,
        cpu_ms=job.controls.cpu_ms,
        completion_only=True,
        detail=job.controls.detail,
    )
    return Job(rule, cfg, job.guarantees)


def reference_program(job, mode):
    """Only these two templates may strengthen a native portfolio program.

    The host checks the physical S0 domain and requested count before use.
    model-scope quality is assessed by the caller on the original contract.
    """
    if type(mode) is not str or mode not in REFERENCE_PROGRAMS:
        raise ValueError("unknown reference compilation")
    ref = job.q.reference.tier
    if ref not in job.guarantees.success or (job.controls.tiers and ref not in job.controls.tiers):
        raise ValueError("reference compilation requires an authorized, guaranteed tier")
    return _reference(job, (ref,), full=mode == "reference_full")


@dataclass(frozen=True)
class Decision:
    status: str
    request: Job
    compiled: Job | None = None
    reason: str = ""
    witness_ns: int | None = None
    obstruction: dict | None = None

    def to_dict(self):
        return asdict(self)


def _obstruction(job, b):
    """All-negative and one-positive reference worlds can share all other answers."""
    q = job.q
    n = len(b.ids)
    if (
        not n
        or job.guarantees.scope != "tariff-replay"
        or q.budgets.tune
        or job.contract.need(n)
        or q.has_floor
        or q.K == 0
        or q.reference.decide(0) == q.reference.decide(1)
        or q.F <= 0
    ):
        return None
    row = [b.point.get((b.ref, i)) for i in b.ids]
    # Compare to a feasible single-reference policy under the *original*
    # contract, not the stronger full-frame program. A required certificate
    # must remain funded for each competitor. Do not subtract this sufficient
    # reserve when bounding the number of calls by an arbitrary rival.
    book = Ledger(job)
    room = book.room("exec")
    if not isfinite(room) or not all(row):
        return None
    escrow = guard(b, book)
    if escrow["status"] not in {"OPTIONAL", "GUARDED"}:
        return None
    comparison_room = book.room("exec")
    if any(debit(b.quote(a, 1)) > comparison_room for a in row):
        return None
    # Give each reference S0 its cheapest possible co-batch and ignore
    # every other charge. This relaxes even the admissible packet widths.
    minima = sorted(
        min(debit(b.quote(a, w)) for w in range(1, b.job.controls.widths[-1] + 1)) for a in row
    )
    m = spent = 0
    for fee in minima:
        if spent + fee > room:
            break
        spent += fee
        m += 1
    if m >= n:
        return None
    A = Fraction(str(q.r_tp)) + Fraction(str(q.l_fn))
    F = Fraction(str(q.F))
    strict = job.contract.eligibility == "reference"
    return {
        "scope": "unrestricted reference bits, all other responses can be constant",
        "reference_calls_at_most": m,
        "candidates": n,
        "world_count": n + 1,
        "pure_regret_at_least": str(A if strict else min(F, A)),
        "randomized_regret_at_least": str(
            A * (n - m) / n if strict else A * F * (n - m) / (n * F + A)
        ),
        "full_reference_lower_ns": sum(minima),
        "exec_room_ns": room,
        "competitor_audit_reserve_ns": escrow["reserve_ns"],
    }


def certify(job, bundle, cat, costs, *, unrestricted=False):
    """Attempt a utility certificate. A failed attempt makes no implicit prior choice.

    Pass unrestricted=True only to ask for a statement over all possible
    reference vectors and all untrusted alternatives, with no calibration law.
    """
    if type(unrestricted) is not bool:
        raise ValueError("specify the response class")
    if job.contract.goal != "utility":
        return Decision("OUT_OF_SCOPE", job, reason="primary objective is cost")
    board = Board(job, bundle, cat, costs)
    n = len(board.ids)
    q = job.q
    if job.contract.need(n) > n:
        return Decision("INFEASIBLE_COUNT", job)
    if q.utility_floor is not None and q.utility_floor > 0:
        status = (
            "INFEASIBLE_UTILITY_CEILING" if beyond_ceiling(q, n) else "POSITIVE_FLOOR_NEEDS_LAW"
        )
        return Decision(status, job)
    if n and q.K and (board.ref not in board.tiers or board.ref not in job.guarantees.success):
        return Decision(
            "NO_CERTIFICATE", job, reason="reference tier unavailable or success unpromised"
        )
    # At K=0 ordinary direct tiers may suffice for the requested coverage.
    # Otherwise share the same deterministic compiler as the portfolio.
    tiers = (board.ref,) if q.K and board.ref in board.tiers else board.tiers
    for full in (False, True) if job.contract.require_audit else (False,):
        inner = _reference(job, tiers, full=full)
        b = Board(inner, bundle, cat, costs)
        book = Ledger(inner)
        escrow = guard(b, book)
        if escrow["status"] not in {"GUARDED", "OPTIONAL"}:
            reason = escrow["status"]
            continue
        cert = Completion(b, book, reference_count=n if q.K else 0)
        if not cert.issue:
            return Decision("A2_COMMON_UTILITY_MAXIMUM", job, inner, witness_ns=cert.total)
        reason = cert.issue
    obstruction = _obstruction(job, board) if unrestricted else None
    status = "B1_NO_COMMON_POLICY" if obstruction else "NO_CERTIFICATE"
    return Decision(status, job, reason=reason, obstruction=obstruction)
