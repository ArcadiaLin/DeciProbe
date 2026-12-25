"""Integrated synthetic acceptance tests and independent trace checks."""

from fractions import Fraction as F
from itertools import product
from math import prod

from control import (
    Atom,
    Controller,
    Infeasible,
    Missing,
    Query,
    Seen,
    Wave,
    cheapest,
    choose,
    frontier,
    menu,
    minimax,
    replay,
)

ONE = (F(1),)
HALF = F(1, 2)
Q = F(1, 4)


def bits(probs):
    for truth in product((0, 1), repeat=len(probs)):
        mass = prod(p if y else 1 - p for y, p in zip(truth, probs))
        if mass:
            yield truth, mass


def verify(ctrl, r):
    """Stream every backend trace into a policy with no hidden inputs."""
    q = ctrl.q
    u = [F(0)] * ctrl.h
    c = [F(0)] * ctrl.h

    def check_trace(atom):
        visited, admit, facts, debt, covered = set(), set(), set(), set(), set()
        spent = [0] * len(q.caps)

        def observe(key):
            wave = next(a for a in ctrl.waves if a.key == key)
            assert key not in visited and facts.issuperset(wave.needs)
            assert facts.isdisjoint(wave.bans)
            visited.add(key)
            z = atom.outcomes[key]
            for i, b in enumerate(z.bill):
                spent[i] += b
                assert spent[i] <= q.caps[i]
            admit.update(z.admit)
            covered.update(z.cover)
            facts.update(z.facts)
            debt.update(z.owe)
            return z

        answer = replay(r.policy, observe)
        assert len(set(answer)) == len(answer) <= q.k and admit.issuperset(answer)
        assert debt <= facts and covered.issuperset(q.required)
        # Start with the cost of an empty result, then add the signed gains.
        empty = -q.fn * min(q.k, sum(atom.truth))
        gain = sum(q.tp + q.fn if atom.truth[i] else -q.fp for i in answer)
        for j, m in enumerate(atom.mass):
            u[j] += m * (empty + gain)
            c[j] += m * spent[q.cost_axis]

    for atom in ctrl.atoms:
        check_trace(atom)
    assert r.value == tuple(u) and r.cost == tuple(c)
    return r


def rejected(exc, call):
    try:
        call()
    except exc:
        return
    raise AssertionError("unexpected success")


def directs(y, c=1):
    return {
        f"s{i}": Seen(str(v), (c,), (i,) if v else (), (i,), (f"d{i}",)) for i, v in enumerate(y)
    }


def frozen(y, group, opened, c=1):
    return Seen(
        str(tuple(y[i] for i in group)) if opened else "closed",
        (1 + c * len(group) * int(opened),),
        tuple(i for i in group if y[i]) if opened else (),
        group if opened else (),
        tuple(f"skip{i}" for i in group),
    )


def scan_waves(n, groups=()):
    waves = [Wave(f"s{i}", bans=(f"d{i}", f"skip{i}")) for i in range(n)]
    for name, G in groups:
        waves.append(Wave(name, bans=tuple(f"{key}{i}" for i in G for key in ("d", "skip"))))
    return waves


def coverage_check():
    """Only change which evidence counts as coverage. Both arms may recheck."""
    group = tuple(range(4))
    waves = scan_waves(4, [("gate", group)])
    costs = []
    for budget in (4, 5):
        for logical in (False, True):
            table = []
            for y, mass in bits((Q,) * 4):
                z = directs(y)
                z["gate"] = Seen(
                    str(any(y)),
                    (1,),
                    cover=group if logical and not any(y) else (),
                    owe=tuple(f"d{i}" for i in group) if any(y) else (),
                )
                table.append(Atom((mass,), y, z))
            q = Query(4, (budget,), fn=1, required=group)
            ctrl = Controller(q, waves, table, complete_support=True)
            # E[U_ref] = 4 * 1/4 = 1. Impose zero relative loss.
            result = choose(ctrl, prior=ONE, floor=1).plan
            for _, route in result.parts:
                verify(ctrl, route)
                assert (route.policy.move == "gate") == (logical and budget == 5)
            utility, negative_cost = result.point(ONE)
            assert utility == 1
            costs.append(-negative_cost)
    assert costs == [4, 4, 4, F(239, 64)]
    print("full coverage direct/logical B=4,5", *costs)


def multiple():
    gs = [("A", (0, 1)), ("B", (2, 3))]
    table = []
    for y, p in bits((Q,) * 7):
        z = directs(y)
        for name, G in gs:
            z[name] = frozen(y, G, any(y[i] for i in G))
        table.append(Atom((p,), y, z))
    vals = []
    for j in range(3):
        ctrl = Controller(Query(2, (6,)), scan_waves(7, gs[:j]), table, complete_support=True)
        r = verify(ctrl, ctrl.solve(ONE))
        vals.append(r.value[0])
    assert vals == [F(1319, 1024), F(22157, 16384), F(22805, 16384)]
    assert r.policy.move == "A"
    assert all(
        t.move == "B" for z, t in r.policy.children.items() if z.signal in ("(0, 1)", "(1, 0)")
    )
    assert all(t.move != "B" for z, t in r.policy.children.items() if z.signal == "closed")
    print("T56 direct/one/both", *vals)


def conflict():
    gs = [("group", (4, 5))]
    table = []
    for e, rates in enumerate(((1 - Q, Q / 2, Q / 2, Q / 2), (Q / 2, HALF, HALF, HALF))):
        for y, p in bits((*rates, Q / 4, Q / 4)):
            b = 1 if e == 0 or any(y[4:]) else Q / 4
            for opened, prob in [(True, b), (False, 1 - b)]:
                if prob:
                    z = directs(y, 2)
                    z["group"] = frozen(y, (4, 5), opened, 2)
                    table.append(Atom((p * prob, 0) if not e else (0, p * prob), y, z))
    ctrl = Controller(Query(1, (7,)), scan_waves(6, gs), table, complete_support=True)
    ideal, common = ctrl.diagnose()
    assert common is None and ideal == (F(207, 256), F(7, 8))
    r = verify(ctrl, ctrl.solve((HALF, HALF)))
    assert r.policy.move == "group" and sum(r.value) / 2 == F(26693, 32768)
    mix = minimax(ctrl)
    for _, plan in mix.parts:
        verify(ctrl, plan)
    regret = max(a - b for a, b in zip(ideal, mix.point()))
    assert regret == F(87, 3146)

    def fixed(order):
        def callback(path):
            for key, z in path:
                if z.signal == "1":
                    return (int(key[1]),)
            return f"s{order[len(path)]}" if len(path) < len(order) else ()

        return callback

    xyy, yyy = fixed((0, 1, 2)), fixed((1, 2, 3))
    assert choose(ctrl).status == "NEED_OBJECTIVE_OR_INFORMATION"
    assert choose(ctrl, prior=(HALF, HALF)).plan.point() == r.value
    assert choose(ctrl, regret=True).shortfall == regret
    assert choose(ctrl, protect=(xyy,)).status == "PROTECTED"
    lost = choose(ctrl, protect=(xyy, yyy))
    assert lost.status == "PROTECTION_CONFLICT" and lost.plan is None and lost.shortfall == regret
    regions = list(menu(ctrl))
    assert [right for _, right, _ in regions] == [F(427, 7803), F(1109, 1573), 1]
    assert sorted(w for w, _ in mix.parts) == [F(37, 1573), F(1536, 1573)]
    # Check both sides of the exact rational lottery, with independent paid responses.
    for ticket in (0, 1572):
        idx = 0 if ticket == 0 else 1
        for atom in table:
            observe = atom.outcomes.__getitem__
            assert mix.execute(lambda _, ticket=ticket: ticket, observe) == replay(
                mix.parts[idx][1].policy, observe
            )
    for left, right, plan in regions:
        for a in (left, (left + right) / 2, right):
            weights = (a, 1 - a)
            expected = ctrl.solve(weights)
            assert expected.point(weights)[0] == plan.point(weights)[0]
    print("T62 prior cuts", *(row[1] for row in regions[:-1]))
    print("T52 prior/robust shortfall", sum(r.value) / 2, regret)


def learn(k, t):
    t = F(t)
    table = []
    for e, rates in enumerate(((HALF, 1 - Q, Q), (HALF, Q, 1 - Q))):
        for y, p in bits(rates):
            a = 0 if y[0] else t
            for tag, prob in [("?", 1 - a), (str(e), a)]:
                if prob:
                    z = directs(y)
                    z["s0"] = Seen(str(y[0]) + tag, (1,), (0,) if y[0] else (), (0,), ("d0",))
                    table.append(Atom((p * prob, 0) if not e else (0, p * prob), y, z))
    ctrl = Controller(Query(k, (2,)), scan_waves(3), table, complete_support=True)
    ideal, common = ctrl.diagnose()
    assert (common is not None) == (t == 1 and k == 1)
    assert (choose(ctrl).status == "COMMON") == (common is not None)
    mix = minimax(ctrl)
    for _, plan in mix.parts:
        verify(ctrl, plan)
    target = max(F(13, 16), 3 * Q + t / 8) if k == 1 else max(F(17, 16), 1 + t / 8)
    assert mix.point() == (target, target)
    assert ideal == ((F(7, 8),) * 2 if k == 1 else (F(5, 4),) * 2)
    return str(target)


def resource_check():
    # Joint two-group gate. Separate bills for individual and batched confirmation.
    waves = [Wave("gate")]
    for letter in "AB":
        waves.append(Wave(letter, (letter,), tuple(letter + i for i in "12")))
        for i in "12":
            waves.append(Wave(letter + i, (letter,), (letter + i,)))

    def build(b, hard):
        table = []
        for opened, p in [("A", HALF), ("B", HALF)] + ([("AB", 0)] if hard else []):
            tasks = tuple(a + i for a in opened for i in "12")
            z = {"gate": Seen(opened, (1, 1), facts=tuple(opened), owe=tasks)}
            for a in "AB":
                z[a] = Seen("batch", (5, 1), facts=(a + "1", a + "2"))
                for i in "12":
                    z[a + i] = Seen("single", (2, 1), facts=(a + i,))
            table.append(Atom((p,), (0,) * 4, z))
        return Controller(Query(1, b), waves, table, complete_support=True)

    for b, h, ok in [
        ((6, 2), False, True),
        ((5, 2), False, False),
        ((6, 2), True, False),
        ((11, 3), True, True),
    ]:
        ctrl = build(b, h)
        if ok:
            verify(ctrl, ctrl.solve(ONE, first="gate"))
        else:
            rejected(Infeasible, lambda ctrl=ctrl: ctrl.solve(ONE, first="gate"))
    print("T59 joint bills and hard-only branch OK")


def physical(caps=(6, 1, 2, 7), k=1, fp=1, required=()):
    # Caps: execution, feature purchase, extra tuning, shared local total.
    # A direct call plus any paid observation is charged once, including pool use.
    waves = [
        Wave("view"),
        Wave("low"),
        Wave("S1", bans=("d0", "d1", "group")),
        Wave("S2", bans=("d0", "d1", "group")),
        Wave("tune", ("low",), ("d2",)),
    ]
    waves.extend(scan_waves(3))
    table = []
    for d, probs in enumerate(((Q, HALF, Q / 2), (Q / 2, Q, 1 - Q))):
        for y, m in bits(probs):
            # The low tier directly judges item 2, error rate 1/4.
            for flip, p in [(0, 1 - Q), (1, Q)]:
                z = {
                    "view": Seen(str(d), (0, 1, 0, 1), facts=("view",)),
                    "low": Seen(str(y[2] ^ flip), (1, 0, 0, 1), (2,), facts=("low",)),
                    "tune": Seen(str(y[2]), (0, 0, 2, 2), (2,), (2,), ("d2",)),
                }
                for i, v in enumerate(y):
                    z[f"s{i}"] = Seen(str(v), (2, 0, 0, 2), (i,), (i,), (f"d{i}",))
                pos = tuple(i for i in (0, 1) if y[i])
                both = ("d0", "d1")
                z["S1"] = Seen(
                    str(bool(pos)),
                    (1, 0, 0, 1),
                    facts=("group",) if pos else ("group", "skip0", "skip1"),
                    owe=both if pos else (),
                )
                owed = tuple(f"d{i}" for i in pos)
                z["S2"] = Seen(
                    str(pos),
                    (2, 0, 0, 2),
                    facts=("group",) + tuple("skip" + f[1] for f in both if f not in owed),
                    owe=owed,
                )
                table.append(Atom((m * p / 2,), y, z))
    return Controller(
        Query(k, caps, fp=fp, required=required, cost_axis=3), waves, table, complete_support=True
    )


def static(path):
    # Fixed order and stopping rule. Cost, responses and eligibility come from replay.
    for key, z in path:
        if z.signal == "1":
            return (int(key[1]),)
    return ("s2", "s1", "s0")[len(path)] if len(path) < 3 else ()


def integrated():
    ctrl = physical()
    base = verify(ctrl, ctrl.solve(ONE, baseline=static))
    optimum = verify(ctrl, ctrl.solve(ONE))
    assert optimum.value == base.value
    assert base.value == (
        1 - sum(prod(1 - p for p in probs) / 2 for probs in [(Q, HALF, Q / 2), (Q / 2, Q, 1 - Q)]),
    )
    # Frozen baseline cannot afford its last call with the reduced cap.
    rejected(Infeasible, lambda: physical((5, 1, 2, 7)).solve(ONE, baseline=static))
    print("physical baseline/optimum", base.value[0], optimum.value[0])
    for caps in [(4, 0, 0, 4), (4, 1, 2, 4), (4, 1, 2, 5), (4, 1, 2, 6), (6, 1, 2, 7)]:
        ctl = physical(caps)
        r = verify(ctl, ctl.solve(ONE, secondary="cost"))
        if caps[-1] == 5:
            assert r.value == (F(23, 32),) and r.cost == (F(15, 4),)
            assert {z.signal: t.move for z, t in r.policy.children.items()} == {
                "0": "s1",
                "1": "s2",
            }
            tied = ctl.solve(ONE, first="s1", secondary="cost")
            assert tied.value == r.value and tied.cost == (F(31, 8),)
        print("caps", caps, "first", r.policy.move, "utility", r.value[0], "total", r.cost[0])
    # S2 at 4 is unsafe although the unique-witness path would fit.
    rejected(Infeasible, lambda: physical((4, 1, 2, 6)).solve(ONE, first="S2"))
    for key in ["S1", "S2", "low", "view"]:
        verify(ctrl, ctrl.solve(ONE, first=key))
    # Require all reference checks. An unconfirmed group closure is not one.
    full = physical((6, 0, 0, 6), k=3, required=(0, 1, 2))
    verify(full, full.solve(ONE))
    rejected(Infeasible, lambda: full.solve(ONE, first="S1"))
    rejected(Infeasible, lambda: physical((1, 0, 0, 1), required=(0,)).solve(ONE))
    # Unknown support is different from known infeasibility.
    rejected(Missing, lambda: Controller(ctrl.q, ctrl.waves, ctrl.atoms, complete_support=False))
    rejected(Missing, lambda: replay(base.policy, lambda _: Seen("unexpected", (0, 0, 0, 0))))
    rejected(Infeasible, lambda: ctrl.solve(ONE, baseline=lambda _: (0,)))

    # Paid evidence can be reused by the tune request, but low alone gives no reference.
    def cascade(path):
        return (
            ["low", "tune"][len(path)]
            if len(path) < 2
            else ((2,) if path[-1][1].signal == "1" else ())
        )

    r = verify(ctrl, ctrl.solve(ONE, baseline=cascade))
    assert r.cost == (3,) and r.value == (F(7, 16),)
    print("physical eligibility, obligations, infeasibility and calibration reuse OK")


def floor_check():
    # Cost hull for two independent calls. Early stop costs 3/2 to get 5/8.
    table = [Atom((p,), y, directs(y)) for y, p in bits((HALF, Q))]
    ctrl = Controller(Query(1, (2,)), scan_waves(2), table, complete_support=True)
    hull = frontier(ctrl, ONE)
    assert [r.point(ONE) for r in hull] == [(0, 0), (HALF, -1), (F(5, 8), -F(3, 2))]
    for i in range(21):
        u = F(i, 32)
        lot = cheapest(ctrl, ONE, u)
        for _, r in lot.parts:
            verify(ctrl, r)
        assert lot.point(ONE) == (u, -max(2 * u, 4 * u - 1))
    rejected(Infeasible, lambda: cheapest(ctrl, ONE, F(21, 32)))
    assert choose(ctrl, prior=ONE, floor=F(9, 16)).plan.point(ONE) == (F(9, 16), -F(5, 4))
    assert choose(ctrl).plan.values() == (F(5, 8),)
    # The reference supply is capped by K, including an empty result.
    for k, empty, optimal in [(0, 0, 0), (1, -F(5, 4), Q), (2, -F(3, 2), 0)]:
        case = Controller(Query(k, (1,), fn=2), scan_waves(2), table, complete_support=True)
        assert verify(case, case.solve(ONE, first=())).value == (empty,)
        assert verify(case, case.solve(ONE)).value == (optimal,)
    # Same budget, quota and floor. Only the priority changes.
    joint = Controller(Query(1, (2,), fn=2), scan_waves(2), table, complete_support=True)
    cost_first = choose(joint, prior=ONE, floor=Q).plan
    utility_first = verify(joint, joint.solve(ONE, secondary="cost"))
    assert cost_first.point(ONE) == (Q, -1)
    assert utility_first.point(ONE) == (F(5, 8), -F(3, 2))
    for _, plan in cost_first.parts:
        verify(joint, plan)
    ctrl = Controller(Query(1, (1,), fn=2), scan_waves(2), table, complete_support=True)
    assert choose(ctrl, prior=ONE, floor=Q).plan.point(ONE) == (Q, -1)
    rejected(Infeasible, lambda: choose(ctrl, prior=ONE, floor=Q + F(1, 64)))
    rejected(Infeasible, lambda: ctrl.solve(ONE, baseline=lambda path: (0,) if path else "s0"))
    rejected(
        ValueError,
        lambda: Controller(
            Query(1, (1,)), scan_waves(1), [Atom(ONE, (1.0,), directs((1,)))], complete_support=True
        ),
    )
    print("expected floor 21 points, capped shortfall K=0/1/2 and objective priority OK")


def witness():
    # A hard proof of exactly one match allows one witness confirmation.
    table = []
    for i in range(3):
        truth = tuple(int(i == j) for j in range(3))
        z = directs(truth)
        z["choice"] = Seen(str(i), (1,), owe=(f"d{i}",))
        table.append(Atom((F(1, 3),), truth, z))
    waves = scan_waves(3)
    plain = Controller(Query(1, (2,)), waves, table, complete_support=True)
    assert plain.solve(ONE).value == (F(2, 3),)
    waves.append(Wave("choice", bans=("d0", "d1", "d2")))
    ctrl = Controller(plain.q, waves, table, complete_support=True)
    r = verify(ctrl, choose(ctrl).plan.parts[0][1])
    assert r.value == (1,) and r.policy.move == "choice"
    assert all(t.move == "s" + z.signal for z, t in r.policy.children.items())
    rejected(
        Infeasible,
        lambda: ctrl.solve(
            ONE, baseline=lambda path: (int(path[0][1].signal),) if path else "choice"
        ),
    )
    y = (1, 1, 0)
    z = directs(y)
    z["choice"] = Seen("multiple", (1,), owe=("d0", "d1", "d2"))
    ctrl = Controller(plain.q, waves, [*table, Atom((0,), y, z)], complete_support=True)
    rejected(Infeasible, lambda: ctrl.solve(ONE, first="choice"))
    assert ctrl.solve(ONE).value == (F(2, 3),)
    print("witness direct/unique/add hard multiple", F(2, 3), 1, F(2, 3))


if __name__ == "__main__":
    witness()
    coverage_check()
    conflict()
    multiple()
    for k in (1, 2):
        print("T58", k, *(learn(k, t) for t in (0, HALF, 3 * Q, 1)))
    resource_check()
    floor_check()
    integrated()
