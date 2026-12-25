"""T141. Reserve for an audit promised on every admitted pre-freeze path."""

from ..runtime.ledger import debit


def required_peak(board):
    """Maximize the runtime audit admission test over all possible frozen frames.

    With q full waves and one tail of size r, the separate maxima require
    at most two distinct IDs. They can coexist whenever both widths occur.
    """
    rule = board.job.contract
    size = len(board.ids)
    guaranteed = rule.need(size) if rule.coverage == "reference" else 0
    n = min(rule.audit_n, max(size - guaranteed, 0))
    if n == 0:
        return 0
    width = board.job.controls.widths[-1]
    refs = tuple(board.point[board.ref, i] for i in board.ids)
    unit = {0: 0}
    for w in range(1, min(n, width) + 1):
        unit[w] = w * max(
            debit(board.job.guarantees.max_charge_ratio * board.quote(a, w)) for a in refs
        )
    return max(((n - r) // width) * unit.get(width, 0) + unit[r] for r in range(min(n + 1, width)))


def guard(board, ledger):
    """Before any optional spend, protect the audit share of every common pool."""
    rule = board.job.contract
    if not rule.require_audit:
        return {"status": "OPTIONAL", "reserve_ns": 0}
    if board.ids and (
        board.ref not in board.job.guarantees.success
        or any((board.ref, i) not in board.point for i in board.ids)
    ):
        return {"status": "NEED_AUDIT_FRAME", "reserve_ns": None}
    hold = required_peak(board)
    if hold > ledger.room("audit"):
        return {"status": "NO_FUNDED_AUDIT_WITNESS", "reserve_ns": hold}
    for members, limit in tuple(ledger.pools):
        if "audit" in members and len(members) > 1:
            others = tuple(a for a in members if a != "audit")
            ledger.pools.append((others, limit - hold))
    return {"status": "GUARDED", "reserve_ns": hold}
