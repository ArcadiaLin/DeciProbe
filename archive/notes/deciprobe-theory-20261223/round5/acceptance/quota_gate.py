"""One synthetic decision across the six design modules, using the round 4 reference."""

import sys
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "round4"))

from activation import homogeneous
from decide import expected
from optimizer import Demand, choose
from physical import Missing, Space
from portfolio import mechanism
from runtime import Intent


def problem(budget, quota, rates):
    """T79, with possible false opening on an empty group. No false closures."""
    base = homogeneous(budget, quota)
    rows = []
    for w in base.worlds:
        mass = w.mass[0]
        if w.reads["g"] == (1,):
            rows.append(replace(w, mass=(mass,) * len(rates)))
        else:
            # Both receipts are in the hard support even at a zero nominal rate.
            rows.append(replace(w, mass=tuple(mass * (1 - x) for x in rates)))
            rows.append(
                replace(w, mass=tuple(mass * x for x in rates), reads={**w.reads, "g": (1,)})
            )
    return Space(base.q, base.device, base.spec.values(), rows)


def replay(p, decision):
    """Only the backend receives the row index. Check every path after planning."""
    tp = cost = F(0)
    next_step = {}
    for index, row in enumerate(p.worlds):
        run = decision.execute(
            observe=lambda wave, i=index: p.predict(wave.keys, i), randbelow=None
        )
        assert run.status == "FROZEN" and not run.evidence.owed
        assert run.spent.exec == len(run.records) <= p.q.budget.caps.exec
        paid = dict(run.evidence.paid)
        assert len(run.final.returned) <= p.k
        assert all(paid[str(i)] == (1,) for i in run.final.returned)
        if paid.get("g") == (1,):
            assert "0" in paid and "1" in paid
        history = ()
        for record in run.records:
            assert next_step.setdefault(history, record.action) == record.action
            history += ((record.action, record.receipt),)
        assert next_step.setdefault(history, run.final.returned) == run.final.returned
        tp += row.mass[0] * len(run.final.returned)
        cost += row.mass[0] * run.spent.exec
    assert (tp, -cost) == decision.proof.fixed
    return len(p.worlds)


def main():
    known = Demand(("utility", "cost"), "weighted", False, prior=(1,))
    runs = 0
    for budget, quota in ((3, 1), (4, 2), (3, 2), (2, 1)):
        for alpha in (0, F(1, 8), F(2, 7), F(1, 2), 1):
            p = problem(budget, quota, (alpha,))
            decision = choose(p, known)
            assert decision.status == "OPTIMAL"
            direct = mechanism(p, Intent(((expected(p, (1,)),),), (), False), forbid=("g",))
            assert direct.status == "OPTIMAL" and direct.lower == direct.upper
            gain = decision.proof.fixed[0] - direct.upper
            # Probability of reaching the last feasible window with exactly one slot.
            window = {(3, 1): 1, (4, 2): F(3, 5)}.get((budget, quota), 0)
            assert gain == window * max(0, (24 - 84 * alpha) * F(1, 625))
            _, point = decision.plan.parts[0]
            now, late = point.uses
            assert (now, late) == (
                (int(budget == 3), F(3, 5) if budget == 4 else 0) if gain else (0, 0)
            )
            if alpha == 0:
                print("B", budget, "K", quota, "TP gain", gain, "now", now, "late", late)
            if budget == 4 and gain:
                first = point.policy
                assert first.move.keys[0] in ("2", "3", "4")
                for receipt, child in first.children.items():
                    assert (child.move.keys == ("g",)) == (receipt.reads == ((1,),))
            runs += replay(p, decision)
    print("20 comparisons, hard paths replayed", runs)
    common = Demand(("utility", "cost"), "hull", False)
    narrow = choose(problem(4, 2, (0, F(1, 8))), common)
    uncertain = problem(4, 2, (0, F(1, 2)))
    wide = choose(uncertain, common)
    assert narrow.status == "COMMON_OPTIMUM" and narrow.plan is not None
    assert wide.status == "NEED_PREFERENCE_OR_SIGNAL" and wide.plan is None
    # This new criterion is explicit. It must never be selected silently.
    worst = choose(uncertain, Demand(("utility",), "worst", False))
    assert worst.status == "OPTIMAL" and worst.proof.fixed == (F(1122, 625),)
    print("narrow", narrow.status, "wide", wide.status, "worst TP", worst.proof.fixed[0])
    # An uncertified adapter supplies too little information to judge physical feasibility.
    try:
        Space(
            uncertain.q,
            replace(uncertain.device, complete=False),
            uncertain.spec.values(),
            uncertain.worlds,
        )
    except Missing:
        print("hard support not certified: Missing")
    else:
        raise AssertionError("a certified scope was required")


if __name__ == "__main__":
    main()
