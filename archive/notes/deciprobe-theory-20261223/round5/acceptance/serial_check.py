"""Independent flat decision recursion for the serial-v1 example, plus T95 path checks."""

import json
import sys
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod
from random import Random
from time import process_time

from engine.contract import Denied
from engine.dialogue import run as dialogue
from engine.explain import describe, plain, trace
from engine.running import Receipt
from engine.serial_example import Example, serial_sample
from engine.wire import parse
from engine.workflow import Work, compare, optimize
from physical import Feedback


def nondominated(values):
    best = None
    result = []
    for loss, fee in sorted(set(values)):
        if best is None or fee < best:
            result.append((loss, fee))
            best = fee
    return tuple(result)


def brute(data):
    """Enumerate the actual product rows and every response-contingent choice.

    For this fixture: width one, TP, FP equal, FN=0, fresh gates, reference
    threshold 1/2, all rows attempted at most once, invalid S0 stays unresolved.
    No assembly, stages, graph, gate or terminal implementation is used here.
    """
    sections = data["sections"]
    rows = list(product(*(part["hypotheses"]["rows"] for part in sections)))
    masses = [prod(F(w["mass"][0]) for w in world) for world in rows]
    assert sum(masses) == 1
    mandatory = data["query"]["coverage"][0]["kind"]
    menus = []
    for j, p in enumerate(sections):
        d = p["device"]
        assert d["width"] == 1
        actions = {}
        excluded = p.get("restrict", {}).get("disabled", [])
        n = len(rows[0][j]["truth"])
        for t, i in product(d["tiers"], range(n)):
            if "S0" not in excluded:
                actions[f"S0.{t}.{i}"] = d["rates"][f"S0.{t}"][0]
        for group in d.get("layouts", []):
            assert group["fresh"] and group["tier"] == 1
            k = group["kind"]
            if k not in excluded:
                actions[k + ".1.L.0.1"] = d["rates"][k + ".1"][0]
        menus.append(actions)

    @cache
    def tree(j, cash, support, seen, closed, owed):
        if j == len(sections):
            return ((F(), F()),)
        n = len(rows[0][j]["truth"])
        keys = dict(seen)
        paid = {}
        for k, raw in seen:
            if k.startswith("S0") and raw:
                _, tier, i = k.split(".")
                if int(i) not in paid or int(tier) > paid[int(i)][0]:
                    paid[int(i)] = (int(tier), raw[0])
        ans = []
        if not owed and len(set(paid) | closed) == n:
            eligible = [i for i, (t, s) in paid.items() if s >= F(1, 2)]

            def error(ids):
                return sum(
                    masses[r] * sum(int(i in ids) != v for i, v in enumerate(rows[r][j]["truth"]))
                    for r in support
                )

            loss = min(
                error({i for i, f in zip(eligible, flags, strict=True) if f})
                for flags in product((0, 1), repeat=len(eligible))
            )
            ans.extend(
                (loss + x, y) for x, y in tree(j + 1, cash, support, (), frozenset(), frozenset())
            )
        for key, fee in menus[j].items():
            if fee > cash or key in keys or (not key.startswith("S0") and seen):
                continue
            groups = {}
            for r in support:
                obs = tuple(map(F, rows[r][j]["reads"][key]))
                groups.setdefault(obs, []).append(r)
            children = []
            for z, ids in groups.items():
                must = set(owed)
                done = set(closed)
                if key.startswith("S0"):
                    if z and key.startswith("S0.1."):
                        must.discard(int(key.split(".")[2]))
                else:
                    verify = set(range(n))
                    if z:
                        if key.startswith("S1"):
                            if z[0] < F(1, 2):
                                verify.clear()
                        else:
                            # First tied maximum wins, with separate none and witness tests.
                            winner = max(range(len(z)), key=z.__getitem__)
                            if winner == 0 and z[0] > F(1, 2):
                                verify.clear()
                            elif 1 <= winner <= n and z[0] + z[winner] >= F(1, 2):
                                verify = {winner - 1}
                    must.update(verify)
                    if mandatory == "logical":
                        done.update(set(range(n)) - verify)
                nxt = tree(
                    j,
                    cash - fee,
                    tuple(ids),
                    tuple(sorted((*seen, (key, z)))),
                    frozenset(done),
                    frozenset(must),
                )
                children.append(nxt)
            debit = fee * sum(masses[i] for i in support)
            for picks in product(*children):
                ans.append((sum(x for x, y in picks), debit + sum(y for x, y in picks)))
        return nondominated(ans)

    def at(b):
        return tree(0, b, tuple(range(len(rows))), (), frozenset(), frozenset())

    return at


def value(points, eps, randomize):
    fees = [y for x, y in points if x <= eps]
    if randomize:
        for (x, y), (a, b) in product(points, repeat=2):
            if x < eps < a:
                fees.append(((a - eps) * y + (eps - x) * b) / (a - x))
    return min(fees, default=None)


def optimize_doc(data):
    task, work = parse(data)
    return optimize(task, work=work)


def replay(d):
    data = d.result
    task = data.task
    rows = tuple(product(*(p.model.rows for p in task.sections)))
    e = Example(task, rows)
    cost = loss = 0
    total = 0
    intervals = 0
    for i, (p, policy) in enumerate(data.choice.parts):
        maximum = 0
        branch_cost = branch_loss = 0
        for k, world in enumerate(rows):
            # Beginning and end of a two-part lottery have the correct laws.
            out = e.play(d, k, randbelow=lambda n, i=i: 0 if i == 0 else n - 1)
            assert out.status == "FROZEN" and not out.overspent and not out.unresolved
            mass = prod(w.mass[0] for w in world)
            truth = tuple(bit for r in world for bit in r.truth)
            branch_cost += mass * out.spent.exec
            branch_loss += mass * (
                sum(truth) - task.contract.query.utility(truth, out.final.returned)
            )
            maximum = max(maximum, out.spent.exec)
            spent = 0
            for turn, r in enumerate(out.records):
                assert r.ticket.turn == turn and r.first == r.ticket.due
                assert r.first.exec <= r.reserve[1] <= task.capacity - spent
                assert spent + r.reserve[1] >= out.spent.exec
                assert r.receipt.ticket == r.ticket
                intervals += 1
                spent += r.receipt.feedback.bill.exec
            assert spent == out.spent.exec
            total += 1
        assert (branch_cost, branch_loss) == (policy.cost, policy.loss)
        assert maximum == policy.reserve(0, task.capacity)
        cost += p * branch_cost
        loss += p * branch_loss
    assert cost == d.upper and loss == data.choice.loss and loss <= task.epsilon
    return total, intervals


def parity():
    data = serial_sample()
    ref = brute(data)
    tries = paths = holds = closed = 0
    for cap in range(8, 15):
        points = ref(cap)
        data["query"]["budget"]["caps"]["exec"] = cap
        for eps, coin in product(
            (0, F(1, 32), F(1, 16), F(1, 8), F(3, 16), F(1, 4)), (True, False)
        ):
            data["target"].update(epsilon=str(eps), randomize=coin)
            d = optimize_doc(data)
            ideal = value(points, eps, coin)
            if not points:
                assert d.status == "HARD_INFEASIBLE"
            elif ideal is None:
                assert d.status == "PROMISE_CONFLICT"
            else:
                assert d.ready and d.lower <= ideal <= d.upper
                if d.status == "OPTIMAL":
                    assert d.lower == d.upper
                    closed += 1
                else:
                    assert not coin and d.status == "FEASIBLE"
                if (cap, eps) in ((10, F(1, 16)), (11, F(1, 16)), (13, 0)):
                    m, n = replay(d)
                    paths += m
                    holds += n
            tries += 1
    print(
        "flat product comparisons",
        tries,
        "certified optima",
        closed,
        "physical paths",
        paths,
        "reservations",
        holds,
    )


def boundaries():
    for mode in ("full", "no S1", "no S2", "no band", "direct", "failed group", "zero mass"):
        z = serial_sample()
        if mode in ("no S1", "no S2"):
            z["sections"][int(mode == "no S2")]["restrict"] = {"disabled": [mode[-2:]]}
        if mode == "no band":
            z["sections"][2]["library"] = {}
        if mode == "direct":
            z["query"]["coverage"][0]["kind"] = "direct"
        if mode == "failed group":
            z["sections"][1]["hypotheses"]["rows"][0]["reads"]["S2.1.L.0.1"] = []
        if mode == "zero mass":
            z["sections"][0]["hypotheses"]["rows"][0]["mass"] = [1]
            z["sections"][0]["hypotheses"]["rows"][1]["mass"] = [0]
            z["query"]["budget"]["caps"]["exec"] = 8
        d = optimize_doc(z)
        points = brute(z)(z["query"]["budget"]["caps"]["exec"])
        assert value(points, F(1, 16), True) == d.upper
        if not points:
            assert d.status == "HARD_INFEASIBLE"
        elif d.upper is None:
            assert d.status == "PROMISE_CONFLICT"
        else:
            assert d.lower == d.upper
            replay(d)
        print(mode, d.status, d.upper, "named", d.baseline)


def declarations():
    task, _ = parse(serial_sample())

    def global_id(t, i, p):
        return p if i == 4 else F(0)

    t = replace(
        task, contract=replace(task.contract, calibrate=global_id, mapping_id="global-id-v1")
    )
    d = optimize(t, work=Work(0))
    assert d.ready and d.baseline == F(53, 8)
    ex = Example(t, tuple(product(*(p.model.rows for p in t.sections))))
    path = ex.play(d, 9)
    assert path.records[-1].returned == path.final.returned == (0, 1)
    mutated = serial_sample()
    group = mutated["sections"][0]
    group["device"]["availability"]["keys"] = {"S1.1.L.0.1": "UNOBSERVED"}
    for forbidden in ({"disabled": ["S1"]}, {"disabled_keys": ["S1.1.L.0.1"]}):
        group["restrict"] = forbidden
        m = optimize_doc(mutated)
        assert m.status == "OPTIMAL" and m.lower == F(131, 16)
    v = serial_sample()
    v["sections"][2]["library"] = {}
    v["target"]["epsilon"] = "1/4"
    result = optimize_doc(v).result
    assert any(
        len(c.profile.rows) == 2 and c.profile.loss == 0 for c in result.tables[2].choices.values()
    )
    for vector in (
        ["1/4", "1/2", "1/4", 0],
        ["1/2", "1/2", 0, 0],
        [0, "1/2", "1/2", 0],
        ["1/4", "1/4", "1/4", "1/4"],
        [0, "1/3", "1/3", "1/3"],
    ):
        v = serial_sample()
        v["sections"][1]["hypotheses"]["rows"][1]["reads"]["S2.1.L.0.1"] = vector
        d = optimize_doc(v)
        assert d.lower == d.upper == value(brute(v)(10), F(1, 16), True)
    print(
        "global ID mapping, previous returns, complete menus, disabled omissions and five S2 ties"
    )


def perturbed():
    rng = Random(109)
    trials = 0
    for _ in range(48):
        v = serial_sample()
        for s in v["sections"]:
            for k in s["device"]["rates"]:
                s["device"]["rates"][k] = [rng.randint(1, 4)]
            rows = s["hypotheses"]["rows"]
            counts = [rng.randint(0, 4) for _ in rows]
            if not sum(counts):
                counts[0] = 1
            for row, m in zip(rows, counts, strict=True):
                row["mass"] = [str(F(m, sum(counts)))]
        b = rng.randint(5, 22)
        v["query"]["budget"]["caps"]["exec"] = b
        eps = F(rng.randint(0, 6), 16)
        ref = brute(v)(b)
        for coin in (False, True):
            v["target"].update(epsilon=str(eps), randomize=coin)
            d = optimize_doc(v)
            ideal = value(ref, eps, coin)
            if ideal is None:
                assert d.status == ("PROMISE_CONFLICT" if ref else "HARD_INFEASIBLE")
            else:
                assert d.ready and d.lower <= ideal <= d.upper
                if coin:
                    assert d.lower == d.upper
            trials += 1
    print("perturbed laws, integer prices, hard zeros and lottery decisions", trials)


def limits():
    z = serial_sample()
    z["sections"][2]["library"] = {}
    task, w = parse(z)
    for kind, extra in (("S1", F(25, 16)), ("S2", F(3, 2))):
        full = compare(task, work=w, kinds=(kind,))
        assert full.gain == (extra, extra) and full.selected_gain == extra
        partial = compare(task, work=Work(0), kinds=(kind,))
        assert partial.gain[0] <= extra <= partial.gain[1]
    limits = 0
    for steps, profiles, maxcalls in product((0, 2, None), (0, 1, None), (0, None)):
        d = optimize(task, work=Work(steps, profiles=profiles, calls=maxcalls))
        assert d.ready and d.lower <= F(53, 8) <= d.upper <= d.baseline == (
            F(58, 7) if maxcalls == 0 else 7
        )
        assert (d.status == "OPTIMAL") == (d.lower == d.upper)
        replay(d)
        limits += 1
    d = optimize(task, work=Work(0, templates=0))
    assert d.status == "UNRESOLVED" and not d.ready
    d = optimize(task, work=Work(None, cpu_ms=0))
    assert d.interrupted and not d.ready
    for key in ("quota", "law", "scope", "coverage", "hold", "prefix"):
        v = deepcopy(z)
        if key == "quota":
            v["query"]["k"] = 3
        elif key == "law":
            v["independence"] = ""
        elif key == "scope":
            v["sections"][0]["hypotheses"]["source"]["scope"] = "other"
        elif key == "coverage":
            v["query"]["coverage"][0]["need"] = 3
        elif key == "hold":
            v["query"]["budget"].update(hold=1)
            v["query"]["budget"]["caps"]["audit"] = 1
        else:
            v["sections"][0]["device"]["probes"] = ["S1.1.L.0.1"]
        d = optimize_doc(v)
        assert not d.ready and d.basis == "B2"
    v = deepcopy(z)
    del v["sections"][0]["hypotheses"]["rows"][0]["reads"]["S1.1.L.0.1"]
    d = optimize_doc(v)
    assert d.status == "FEASIBLE" and d.lower <= F(53, 8) <= d.upper
    assert d.upper == F(131, 16)
    replay(d)
    v = deepcopy(z)
    v["query"]["budget"].update(pools=[[["exec", "part"], 9]])
    d = optimize_doc(v)
    assert d.status == "PROMISE_CONFLICT"
    v["query"]["budget"]["pools"][0][1] = 10
    d = optimize_doc(v)
    replay(d)
    print(
        "serial cuts", limits, "six B2 conditions, incomplete menu, shared cap and empty fallback"
    )


def billing():
    z = serial_sample()
    d = optimize_doc(z)
    assert d.status == "OPTIMAL"
    samples = []
    for fault in ("none", "branch", "prior ticket", "price", "unknown", "lost", "over"):
        sent = []

        def receive(sent=sent, fault=fault):
            t = json.loads(sent[-1])["dispatch"]
            first = t["turn"] == 0
            if not first and fault == "lost":
                raise OSError("lost settlement")
            raw = [0] if first else [1, 0, 0, 0] if t["stage"] == 1 else [0]
            if not first and fault == "branch":
                raw = [0, 0, 1, 0]
            bill = t["bill"].copy()
            if not first and fault in ("price", "over", "unknown"):
                bill["exec"] = {"price": 0, "over": 11, "unknown": None}[fault]
            if not first and fault == "prior ticket":
                t = json.loads(sent[0])["dispatch"]
            return json.dumps({"ticket": t, "reads": [raw], "bill": bill})

        result = dialogue(d, receive, sent.append)
        x = json.loads(sent[-1])["execution"]
        samples.append(x)
        assert x["status"] == result.status
        assert json.loads(sent[0])["dispatch"]["members"] == [[0, 1]]
        assert json.loads(sent[1])["dispatch"]["members"] == [[2, 3]]
        if fault == "none":
            assert x["status"] == "FROZEN" and x["spent"]["exec"] == 3
        else:
            assert x["status"] == "SUPPORT_FAILURE" and len(sent) == 3 and x["frozen"] is None
            if fault in ("unknown", "lost"):
                assert x["spent"] is None
            else:
                assert x["spent"]["exec"] == {"price": 1, "over": 12}.get(fault, 2)
                assert x["overspent"] == (fault == "over")
    json.dumps(plain(describe(d, details=True)))
    z["query"]["budget"]["caps"]["exec"] = 11
    d = optimize_doc(z)
    assert len(d.result.choice.parts) == 2
    for rng in (None, lambda n: n, lambda n: -1):
        try:
            d.execute(lambda t: 1 / 0, randbelow=rng)
        except Denied:
            pass
        else:
            raise AssertionError("unexpected private random choice")
    print(
        "JSON",
        len(samples),
        "paid traces, original identities, foreign ticket and three randomization refusals",
    )


def scale(n):
    z = serial_sample()
    v = z["sections"][2]
    z["domain"]["items"] = [[str(i), "right"] for i in range(n)]
    z["query"]["coverage"] = [{"kind": "direct", "need": n}]
    z["target"]["epsilon"] = 0
    z["query"]["budget"]["caps"]["exec"] = 3 * n + 1
    z["sections"] = []
    for i in range(n):
        s = deepcopy(v)
        s["end"] = i + 1
        s["identity"] = s["hypotheses"]["source"]["scope"] = "single/" + str(i)
        z["sections"].append(s)
    task, work = parse(z)
    started = process_time()
    d = optimize(task, work=work)
    cpu = process_time() - started
    assert d.status == "OPTIMAL" and d.result.choice.loss == 0

    @cache
    def ref(k, slack):
        if k == 0:
            return 0
        high = 3 + ref(k - 1, slack)
        if slack == 0:
            return high
        return min(high, F(5, 2) + F(ref(k - 1, min(k - 1, slack + 2)) + ref(k - 1, slack - 1), 2))

    assert d.lower == ref(n, 1) < 3 * n
    waves = 0
    for hard in (True, False):

        def run(t, hard=hard):
            stage = task.sections[t.stage]
            w = stage.model.rows[2 if hard else 0]
            return Receipt(t, Feedback(tuple(w.reads[k] for k in t.wave.keys), t.due))

        ans = d.execute(run)
        assert ans.status == "FROZEN" and ans.spent.exec <= 3 * n + 1
        assert ans.final.returned == (tuple(range(n)) if hard else ())
        stages = trace(d, ans)["stages"]
        assert len(stages) == n
        assert ans.spent.exec == (3 * n + 1 if hard else n)
        waves += len(ans.records)
    print(
        "N",
        n,
        "states",
        d.result.choice.states,
        "local nodes",
        sum(len(t.graph.nodes) for t in d.result.tables),
        "optimal",
        d.upper,
        "waves",
        waves,
    )
    if "--time" in sys.argv:
        print("planner CPU", f"{cpu:.3f}")


if __name__ == "__main__":
    parity()
    boundaries()
    declarations()
    perturbed()
    limits()
    billing()
    scale(72)
