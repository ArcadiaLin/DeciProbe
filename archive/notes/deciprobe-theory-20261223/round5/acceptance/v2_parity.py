"""T95. Synthetic cross-check against the main checkout's actual V2 Engine.run."""

import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[2])]

from engine.contract import Contract
from engine.guards import Board, Stock
from engine.plans import cascade, fixed, reduction, v2_queue
from engine.running import Receipt, run
from generate import Domain, Registry, direct
from physical import Bill, Budget, Feedback, Gate, Query, Request

from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.v2.catalog import Catalog
from system.v2.config import Mechanisms, Params
from system.v2.contract import Budgets, QueryContract, ReferenceProtocol
from system.v2.controller import Engine
from system.v2.policies import BandCascadePolicy, FixedTierPolicy, StaticReductionPolicy

IDS = ("z", "2", "10", "d", "e", "a")
BM25 = (0, 2, 1, 2, 0, 1)
SEED = 31
TIERS = ("L", "H")
BAND = (F(1, 4), F(3, 4))
GATE = Gate(F(1, 2), F(3, 4))
LOW = (4, 2, 6, 5, None, 4)
HIGH = (0, 8, 8, None, 0, 4)


def candidates(ids, order):
    if order == "input":
        return tuple(range(len(ids)))
    perm = sorted(range(len(ids)), key=ids.__getitem__)
    Random(SEED).shuffle(perm)
    if order == "lexical":
        perm.sort(key=lambda i: -BM25[i])
    return tuple(perm)


def fixture(mode, order, w, k, *, raw=(), cap=24, adapt=True):
    grouped = mode in ("S1", "S2")
    ids = IDS[:2] if grouped else IDS
    seq = candidates(ids, order)
    domain = Domain("synthetic", "filter", tuple((i,) for i in ids))
    c = Contract(domain, Query(Budget(Bill(exec=cap)), k, fn=0), 1, "test", tie_ids=ids)
    spec = [Request(direct(i, t), "S0", (i,), t) for t in (0, 1) for i in range(c.n)]
    if grouped:
        spec.append(Request(mode, mode, (1, 0), 0, gates=(GATE,)))
        new = reduction(seq, 0, ((mode, GATE),), width=w)
        old = StaticReductionPolicy("L", mode, 2, order=order, w=w)
    elif mode in TIERS:
        new = fixed(TIERS.index(mode), seq, width=w)
        old = FixedTierPolicy(mode, order=order, w=w)
    else:
        mix = mode == "mix"
        new = cascade(0, 1, seq, BAND, width=w, interleave=mix)
        old = BandCascadePolicy(*TIERS, tuple(map(float, BAND)), order=order, w=w, interleave=mix)

    # Only these two backend callbacks retrieve the requested synthetic native readings.
    def read(key):
        if key == mode:
            return raw
        _, tier, i = key.split(".")
        value = (LOW, HIGH)[int(tier)][int(i)]
        return () if value is None else (F(value, 8),)

    def observe(ticket):
        keys = ticket.wave.keys
        bill = Bill(exec=sum(2 if key.startswith("S0.1.") else 1 for key in keys))
        return Receipt(ticket, Feedback(tuple(map(read, keys)), bill))

    class Backend:
        def execute(self, actions):
            out = []
            for a in actions:
                p = tuple(map(float, read(a.key)))
                if len(p) == 1:
                    p = (1 - p[0], p[0])
                out.append(Observation(a.key, p, invalid=not p, card_seconds=a.cost))
            return tuple(out)

    guaranteed = frozenset(direct(i, 0) for i in range(c.n)) if grouped else frozenset()
    stock = Stock(Registry(domain, tuple(spec), ()), guaranteed)
    board = Board(c, "unit", w, lambda _: stock, lambda _, rs: [1 + r.tier for r in rs], hard=True)
    result = run(board, v2_queue(board, new) if adapt and not grouped else new, observe)

    cs = tuple(Candidate(cid, features=(("bm25", BM25[i]),)) for i, cid in enumerate(ids))
    acts = tuple(
        ActionSpec(
            r.key,
            r.kind,
            TIERS[r.tier],
            tuple(ids[i] for i in r.ids),
            8,
            1 + r.tier,
            k=2 if r.grouped else 0,
        )
        for r in spec
    )
    catalog = Catalog(
        "synthetic",
        {"tier": "H"},
        TIERS,
        {"L": (1.0, 0.0)},
        {},
        {},
        0.5,
        0,
        {},
        {},
        gates={"theta_open": 0.5, "theta0": 0.5, "theta1": 0.75},
    )
    query = QueryContract(
        limit=k,
        l_fn=0,
        budgets=Budgets(exec=cap),
        reference=ReferenceProtocol("H", protocol="test"),
    )
    legacy = Engine(
        query,
        catalog,
        ReplayBundle(cs, acts, ()),
        Backend(),
        policy=old,
        mechanisms=Mechanisms(calibration=False, groups=(("S1", 2), ("S2", 2))),
        params=Params(seed=SEED, tail_guard=False),
    ).run()
    return result, legacy


def check(mode, order, w, k, **options):
    new, old = fixture(mode, order, w, k, **options)
    assert new.status == "FROZEN" and new.reason == old.stop_reason.upper()
    assert not old.unfulfilled and not old.overruns and not new.frame.log.owed
    assert new.spent == Bill(exec=old.ledger["exec"]["settled"])
    assert tuple(IDS[i] for i in new.final.returned) == old.returned
    last, branches, spent = set(), [], 0
    waves = [z for z in old.waves if z.get("requests")]
    for r, z in zip(new.records, waves, strict=True):
        keys = r.ticket.wave.keys
        assert keys == tuple(a["key"] for a in z["requests"])
        feedback = r.receipt.feedback
        assert feedback.bill == r.first == Bill(exec=z["actual_cost"])
        spent += feedback.bill.exec
        assert spent == z["ledger"]["exec"]["settled"]
        now = {IDS[i] for i in r.returned}
        assert sorted(now - last) == z["returned_added"]
        assert sorted(last - now) == z["returned_removed"]
        last = now
        for key, read, y in zip(keys, feedback.reads, z["results"], strict=True):
            assert key == y["key"] and bool(read) == y["valid"]
            native = (y["q"],) if y["q"] is not None else tuple(y["probs"] or ())
            assert read == native
            req = new.frame.spec[key]
            if req.grouped:  # Fresh group only. Infer the branch from actual debt, not raw.
                verify = [j for j, i in enumerate(req.ids) if (req.tier, i) in r.owed]
                branch = (
                    ("closed", "unused", "open") if mode == "S1" else ("close", "one", "expand")
                )[len(verify)]
                assert verify == y["gate"]["verify"] and branch == y["gate"]["branch"]
                assert set(z["closed"]) == {IDS[i] for i in new.frame.log.closed}
                branches.append(branch)
    return len(waves), branches


def main():
    runs = waves = 0
    for args in product(
        (*TIERS, "serial", "mix"), ("input", "random", "lexical"), (1, 2, 3), (1, 2, None)
    ):
        count, branches = check(*args)
        assert not branches
        runs += 1
        waves += count
    print("pointwise", runs, "runs", waves, "waves")
    for kind, reads in (
        ("S1", ((F(1, 4),), (F(1, 2),), ())),
        ("S2", ((1, 0, 0, 0), (2, 2, 0, 0), (1, 2, 0, 1), (1, 0, 2, 1), (0, 0, 0, 1), ())),
    ):
        path = []
        for raw in reads:
            p = tuple(F(x, sum(raw)) for x in raw) if kind == "S2" else raw
            count, branches = check(kind, "input", 2, None, raw=p)
            assert len(branches) == 1
            path.extend(branches)
        print(kind, *path)

    # Outside the matched subset. Show why V2's dispatch controller matters.
    edge = 0
    for mode, w, k, cap in product(
        (*TIERS, "serial", "mix"), (1, 2, 3), (0, 1, None), (0, 1, 3, 6, 9, 13)
    ):
        check(mode, "input", w, k, cap=cap)
        edge += 1
    print("zero quota and tail prices", edge)
    new, old = fixture("L", "input", 2, None, cap=1, adapt=False)
    assert new.reason == "WAVE_CAP" and not new.records
    assert old.ledger["exec"]["settled"] == 1
    print("cap=1 fixed: V2 trimmed to one, strict refused entire wave")

    new, old = fixture("S1", "input", 1, None, cap=3)
    widths = [len(z["requests"]) for z in old.waves if z.get("requests")]
    assert widths == [1, 2] and [len(r.ticket.wave.keys) for r in new.records] == [1, 1, 1]
    print("w=1 failed gate: V2 waves 1+2, strict waves 1+1+1")

    new, old = fixture("S1", "input", 2, None, cap=2)
    assert new.reason.startswith("COMPLETION_CAP") and not new.records
    assert old.ledger["exec"]["settled"] == 2 and len(old.unfulfilled) == 1
    print("cap=2 failed gate: V2 unfulfilled=1, strict refused before dispatch")


if __name__ == "__main__":
    main()
