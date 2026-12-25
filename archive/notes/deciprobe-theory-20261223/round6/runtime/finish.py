"""Freeze once and only then allow independently designed reference purchases."""

from dataclasses import dataclass
from random import Random

from ..contracts.quality import Counts, audit_bound, bounds, counts, meets
from .ledger import debit


@dataclass(frozen=True)
class Frozen:
    returned: tuple
    covered: int
    quality: dict
    met: bool
    known: tuple


def reference_need(q, n):
    """A sufficient number of successful arbitrary reference calls, not a lower bound."""
    if not q.has_floor:
        return 0

    # Keeping known positives only, the worst remaining loss is L_FN or A
    # times min(K, unknown). Additional known positives cannot hurt.
    def enough(m):
        return meets(q, bounds(q, Counts(n, 0, 0, 0, 0, m)))

    if enough(0):
        return 0
    if not enough(n):
        return None
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


def freeze(board, feedback):
    r, q, known = board.job.contract, board.job.q, feedback.known
    returned = feedback.store.returned()
    n = len(board.ids)
    if q.has_floor:
        # Qualified known positives are always optimal. For each possible number
        # of optional admissions use the best scores. Check *all* prefix lengths:
        # the robust floor need not be monotone in that length.
        positive = tuple(sorted(i for i in known if known[i]))[: q.limit]
        tp = len(positive)
        extra = [i for i in returned if i not in known][: None if q.limit is None else q.limit - tp]
        best = None
        total = sum(known.values())
        for j in range(len(extra) + 1):
            c = Counts(n, tp + j, tp, 0, total - tp, len(known) - total)
            if meets(q, bounds(q, c)):
                best = j
        if best is not None:
            returned = (*positive, *extra[:best])
    if any(not feedback.qualifies(i) for i in returned):
        raise ValueError("unqualified item in the frozen set")
    cert = bounds(q, counts(board.ids, returned, known))
    met = len(feedback.covered) >= r.need(n) and meets(q, cert)
    return Frozen(returned, len(feedback.covered), cert, met, tuple(sorted(known.items())))


def audit(session, frozen):
    b, book = session.board, session.book
    r = b.job.contract
    known = dict(frozen.known)
    before = counts(b.ids, frozen.returned, known)
    remaining = [i for i in b.ids if i not in known]
    if not r.audit_n:
        return {"status": "DISABLED"}
    if not remaining:
        return {"status": "EXACT", "quality": frozen.quality, "n": 0}
    refs = [b.point.get((b.ref, i)) for i in remaining]
    if any(a is None or a.key in session.planner.seen for a in refs):
        return {"status": "NO_SAMPLING_FRAME"}
    n = min(len(refs), r.audit_n)
    # Require funding for every possible ordered draw before using the seed.
    # Sum maxima by actual width. A large fixed-width price cannot cover a short tail.
    worst = 0
    for packet in b.packets(refs[:n], "audit", "audit"):
        width = len(packet.actions)
        worst += width * max(debit(book.ratio * b.quote(a, width)) for a in refs)
    if worst > book.room("audit"):
        return {"status": "UNFUNDED", "required_ns": worst}
    draw = Random(r.audit_seed).sample(refs, n)
    result = set(frozen.returned)
    inside, outside = [], []
    invalid = False
    for packet in b.packets(draw, "audit", "audit"):
        for a, row in session.ask(packet):
            if row.invalid or row.overflow:
                invalid = True
            else:
                y = b.job.q.reference.decide(row.probabilities[1])
                (inside if a.members[0] in result else outside).append(y)
    if invalid:
        return {"status": "SAMPLE_FAILURE", "n": n}
    cert = audit_bound(b.job.q, before, inside, outside, r.audit_delta)
    return {"status": "BOUND", "n": n, "inside": len(inside), **cert}
