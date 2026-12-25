"""T139. Price a post-freeze audit without consulting the certification draw.

The expectation is conditional on the policy's frozen sampling frame. All
earlier payments remain in the input result, with no extra charge applied here.
"""

from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction
from math import inf

from ..runtime.ledger import Ledger, debit


def _without_audit(job):
    contract = replace(
        job.contract, audit_n=0, audit_seed=None, audit_delta=None, require_audit=False
    )
    return replace(job, contract=contract)


def _preconditions(job, board, result):
    if not job.contract.audit_n:
        raise ValueError("a positive audit request is required")
    if job.guarantees.scope != "tariff-replay" or job.guarantees.max_charge_ratio != 1:
        raise ValueError("menu audit pricing requires tariff-replay")
    if job.q.reference.tier not in job.guarantees.success:
        raise ValueError("menu audit pricing requires reference S0 success")
    # The seed and confidence level never enter pricing. The control menu,
    # pre-audit contract, all caps, pools and physical scope must still match.
    quiet = _without_audit(job)
    stats = result.stats
    deferred = job.contract.require_audit
    expected = job if deferred else quiet
    state = "DEFERRED" if deferred else "DISABLED"
    if (
        _without_audit(board.job) != quiet
        or board.job.contract.audit_n != job.contract.audit_n
        or stats["query"] != asdict(expected)
        or board.job.contract.require_audit != deferred
        or stats["n"] != len(board.ids)
        or stats["scope"] != board.provenance
        or stats["catalog"] != board.cat.version
        or stats["pricing"] != board.costs.version
    ):
        raise ValueError("the frozen policy, board or pre-audit program differs")
    book = Ledger(job)
    spent = result.spent_ns
    if (
        spent.keys() != book.used.keys()
        or any(type(x) is not int or x < 0 for x in spent.values())
        or spent["audit"]
        or result.audit["status"] != (state if result.valid else "NOT_RUN")
        or stats["frozen_after_wave"] != len(result.waves)
        or stats["unsettled"] is not None
        or any(w.get("account") == "audit" or w.get("phase") == "audit" for w in result.waves)
    ):
        raise ValueError("a settled pre-audit result is required")
    # Releasing a tuning reserve only changes tune/exec caps. Audit room
    # depends on its own unchanged cap and actual spending in shared pools.
    book.used.update(spent)
    return book


def estimate(job, board, result):
    """Return the extra audit price in exact GPU nanoseconds and its admission status.

    job and board retain the audit contract. result must come from the same
    native model program. Disable an optional audit or defer a mandatory draw
    while retaining the funding guard. Only expected_ns is a Fraction. All other
    entries are JSON-safe, with None for infinite room.
    FUNDED promises the execution gate will admit the sample under the stated
    guarantees. It does not assert an observed confidence bound.
    """
    book = _preconditions(job, board, result)
    room = book.room("audit")
    info = {
        "account": "audit",
        "expected_ns": Fraction(),
        "requested_n": job.contract.audit_n,
        "frame_n": None,
        "n": 0,
        "room_ns": None if room == inf else room,
        "required_ns": 0,
        "reserve_ns": 0,
        "width_counts": (),
    }
    if not result.valid:
        return info | {"status": "NOT_RUN"}
    if room < 0 or result.stats["pending"] or result.stats["held_ns"]:
        raise ValueError("inconsistent frozen obligations")

    known = {i for i, _ in result.frozen.known}
    if len(known) != len(result.frozen.known) or not known.issubset(board.ids):
        raise ValueError("invalid frozen reference domain")
    seen = {key for wave in result.waves for key in wave.get("keys", ())}
    # Every dispatched reference S0 succeeded under the required guarantee.
    # Recover eligibility from paid keys alone. No label or future score is read.
    if not seen.issubset(board.by_key) or known != {
        board.by_key[k].members[0]
        for k in seen
        if board.by_key[k].kind == "S0" and board.by_key[k].tier == board.ref
    }:
        raise ValueError("frozen reference frame disagrees with the dispatched keys")
    refs = [board.point.get((board.ref, i)) for i in board.ids if i not in known]
    info["frame_n"] = len(refs)
    if not refs:
        return info | {"status": "EXACT"}
    if any(a is None or a.key in seen for a in refs):
        return info | {"status": "NO_SAMPLING_FRAME"}

    n = min(len(refs), job.contract.audit_n)
    widths = Counter(len(p.actions) for p in board.packets(refs[:n], "audit", "audit"))
    info["width_counts"] = tuple(sorted(widths.items()))
    threshold = numerator = 0
    for width, batches in widths.items():
        fees = [debit(book.ratio * board.quote(a, width)) for a in refs]
        slots = width * batches
        # Match runtime.finish.audit exactly, including its conservative
        # allowance to put the priciest member in every slot of the same width.
        threshold += slots * max(fees)
        numerator += slots * sum(fees)
    info["required_ns"] = threshold
    if threshold > room:
        return info | {"status": "UNFUNDED"}
    return info | {
        "status": "FUNDED",
        "n": n,
        "reserve_ns": threshold,
        "expected_ns": Fraction(numerator, len(refs)),
    }
