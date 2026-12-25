"""T121. Synthetic cal-shaped tables, full and short reference budgets. No file I/O."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product

from engine import portable as p
from engine.contract import Denied
from engine.explain import describe
from engine.portable_check import CIDS, HIGH, S1, S2, UNIT, Mock, fixture
from engine.workflow import MenuRegret, Task, Work, optimize
from physical import Bill, Budget, Query

GROUPS = tuple(replace(g, members=CIDS, tier=HIGH) for g in (S1, S2))
TARGET = MenuRegret(randomize=True, fixed_outcomes=True, binary_family=True)


class Rows(Mock):
    """A fixed outcome for each reference key, plus constant auxiliary readouts."""

    def __init__(self, layout):
        super().__init__(members=list(CIDS), size=4, choice_probs=[1.0] + [0.0] * 5)
        self.values = dict(zip(CIDS, layout, strict=True))
        self.enabled = False

    def __call__(self, table, task, ids, fields, tier, **opts):
        if set(fields).intersection((*p.READ.values(), "bge_bucket", "bge_m3_cos")):
            assert self.enabled
            assert (table, fields, tier) == ("s0", ("prob_true",), HIGH)
        for row in super().__call__(table, task, ids, fields, tier, **opts):
            if "prob_true" in row:
                row["prob_true"] = self.values[row["cid"]]
            yield row


def prepare(mode, cap, layout=(None,) * 4, *, bge=None):
    reader = Rows(layout)
    q = Query(Budget(Bill(exec=cap), units=p.UNITS), k=1, min_tier=3, min_score=F(1, 2), fn=0)
    s = fixture(reader, mode=mode, width=2, groups=GROUPS, query=q, certified_s0=False, bge=bge)
    frame = s.board.frame()
    assert frame.contract.ref == 3 and not frame.good
    assert all(frame.spec[g.key].ids == tuple(range(4)) for g in GROUPS)
    report = optimize(Task(s.board, TARGET), work=Work(None))
    assert not any(reader.hits(field) for field in p.READ.values())
    if bge is None:
        assert report.ready and report.method == "menu-regret" and report.status == "OPTIMAL"
        assert report.result.screen.auxiliaries == 6  # four low-tier S0 and both groups
    return reader, s, report


def play(mode, cap, layout, pick):
    reader, s, report = prepare(mode, cap, layout)
    draws = []

    def toss(n):
        assert not reader.hits("prob_true")
        draws.append(n)
        return pick

    reader.enabled = True
    out = report.execute_session(s, randbelow=toss)
    full = pick is None
    assert draws == ([] if full else [2])
    assert report.result.screen.method == ("AFFORDABLE_SCAN" if full else "PROJECTION")
    assert report.lower == report.upper == (0 if full else F(1, 2))
    assert out.status == "FROZEN" and not s.incident
    paid = 0
    checked = set()
    for rec, ids in zip(out.records, reader.hits("prob_true"), strict=True):
        assert all(r.kind == "S0" and r.tier == 3 for r in rec.ticket.requests)
        idx = tuple(r.ids[0] for r in rec.ticket.requests)
        assert ids == tuple(CIDS[i] for i in idx) and not checked.intersection(idx)
        checked.update(idx)
        expected = tuple(() if layout[i] is None else (F(layout[i]),) for i in idx)
        assert rec.settled_reads == expected and not rec.owed
        # Surface charges 3/256 seconds per reference at static width 32,
        # or 3/64 seconds per nonempty reference wave at actual widths 1 and 2.
        fee = 3 * UNIT * len(idx) // 4 if mode == "static" else 3 * UNIT
        assert rec.first == rec.receipt.feedback.bill == Bill(exec=fee)
        paid += fee
    assert out.spent == Bill(exec=paid) and paid <= cap
    hits = {i for i in checked if layout[i] is not None and layout[i] >= 0.5}
    assert len(out.final.returned) == bool(hits) and hits.issuperset(out.final.returned)
    if not hits:
        assert len(checked) == (4 if full else 2)
    return int(bool(hits))


def compare(mode, cap):
    worst = F()
    assert play(mode, cap, (0.5,) * 4, None) == 1  # threshold tie
    for layout in product((None, 0.0, 1.0), repeat=4):
        # Even the short budget buys a singleton. With K=1 the informed
        # comparator attains one TP iff any valid reference is positive.
        informed = int(1.0 in layout)
        assert play(mode, cap, layout, None) == informed
        hits = sum(play(mode, cap // 2, layout, pick) for pick in range(2))
        worst = max(worst, informed - F(hits, 2))
    assert worst == F(1, 2)
    reader, s, report = prepare(mode, cap // 2 - 1)
    # One ns below half the static bill still buys one row. At wave pricing
    # it buys no row for either party, so zero regret need not imply a scan.
    assert report.upper == (F(3, 4) if mode == "static" else 0)
    search = describe(report)["search"]
    if mode == "wave":
        assert search["zero_scope"] == "NO_REFERENCE_FITS"
        assert search["screen"]["maximum_count"] == 0
    else:
        assert search["zero_scope"] is None
    reader.enabled = True
    out = report.execute_session(s, randbelow=lambda _: 0)
    assert out.status == "FROZEN" and out.final.returned == ()
    assert len(out.records) == int(mode == "static")
    print(mode, "layouts=81 full-cap", cap, "regret", 0, "half", worst, "half-1ns", report.upper)


def boundaries():
    cap = 6 * UNIT
    reader, s, report = prepare("wave", cap)
    other, foreign, _ = prepare("wave", cap)
    try:
        report.execute_session(foreign)
    except Denied as exc:
        assert exc.code == "FOREIGN_OR_UNAPPROVED_SESSION"
    else:
        raise AssertionError("foreign session accepted")
    assert not other.hits("prob_true")

    # An authorized null settles normally. A missing key breaks the projection.
    reader.enabled = True
    reader.changes["missing"] = "prob_true"
    out = report.execute_session(s)
    assert out.status == "SUPPORT_FAILURE" and out.reason == "BAD_RECEIPT"
    assert out.final is None and not out.frame.state.paid and s.incident == (0, "UNOBSERVED")
    assert out.spent == Bill(exec=3 * UNIT) and len(reader.hits("prob_true")) == 1
    try:
        report.execute_session(s)
    except p.ProjectionError as exc:
        assert str(exc) == "single-use session"
    else:
        raise AssertionError("session reused")
    reader, s, report = prepare("wave", cap, bge=p.BGE(len(CIDS)))
    assert report.status == "MISSING" and not report.ready and not s.board.closed_menu
    try:
        report.execute_session(s)
    except Denied as exc:
        assert exc.code == "FOREIGN_OR_UNAPPROVED_SESSION"
    else:
        raise AssertionError("unapproved BGE session dispatched")
    assert reader.hits("full_fee_gpu_s") and not reader.hits("bge_m3_cos")
    print("foreign/reused sessions refused, missing key charged, BGE ineligible")


if __name__ == "__main__":
    compare("static", 3 * UNIT)
    compare("wave", 6 * UNIT)
    boundaries()
