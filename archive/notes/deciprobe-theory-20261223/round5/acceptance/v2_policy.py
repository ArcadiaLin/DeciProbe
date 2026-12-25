"""T95 supplement. Public, stateless prefix replay of a frozen pointwise V2 engine."""

import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[2])]

from engine.contract import Contract, Denied
from engine.graph import Graph, Model
from engine.guards import Board, Stock
from engine.plans import Program
from engine.running import Receipt, Send, Stop, run
from engine.solve import Demand, choose
from engine.stats import Catalog, Source
from generate import Domain, Registry
from physical import Bill, Budget, Count, Feedback, Query, Request, Wave
from search import evaluate

from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.v2.api import make_policy
from system.v2.batching import BatchParams
from system.v2.catalog import Catalog as V2Catalog
from system.v2.config import Mechanisms, Params
from system.v2.contract import Budgets, QueryContract, ReferenceProtocol
from system.v2.controller import Engine
from system.v2.costs import CostModel
from system.v2.utility import platt


class _Pending(Exception):
    """Stop the private engine at its first unpaid batch, before any read."""


def _require(ok, code):
    if not ok:
        raise Denied(code)


def _observation(action, raw, price):
    if not raw:
        return Observation(action.key, (), invalid=True, card_seconds=price)
    (q,) = raw
    _require(F.from_float(float(q)) == q, "V2_NON_BINARY64")
    return Observation(action.key, (1.0 - float(q), float(q)), card_seconds=price)


def _validate(board, engine):
    c, v = board.contract, engine.contract
    q, m = c.query, engine.m
    _require(
        engine.vault is None
        and not (m.groups or m.paid_view or m.calibration or m.probe_alpha)
        and not board.probes
        and not v.has_floor
        and not q.budget.pools
        and v.budgets == Budgets(exec=q.budget.caps.exec)
        and q.budget.caps == Bill(exec=v.budgets.exec)
        and engine.costs.version == board.version
        and engine.cands == c.tie_ids
        and (v.op, v.limit, v.r_tp, v.l_fp, v.l_fn) == (c.domain.op, q.k, q.tp, q.fp, q.fn)
        and engine.store.tiers[-1] == v.reference.tier
        and len(engine.store.tiers) == c.ref + 1
        and v.reference.protocol == c.protocol
        and v.reference.threshold == c.threshold
        and v.reference.tie_rule == ("ge" if c.tie_positive else "gt"),
        "V2_CONTRACT",
    )


def as_program(name, board, factory):
    """factory(backend) builds a fresh deterministic V2 Engine from public inputs.

    This slice has S0 only, no side purchases, fixed binary64 decoding and a
    known integer price per request given the batch. A prior wave may not be
    replaced by a different one, even if the two leave equal posterior scores.
    """
    start = board.frame()

    def step(f):
        _require(f.contract == start.contract and f.spec == start.spec, "V2_SCOPE")
        history = f.state.history
        index = 0

        class Prefix:
            def execute(self, actions):
                nonlocal index
                wave = Wave(tuple(a.key for a in actions))
                for a in actions:
                    r = f.spec.get(a.key)
                    _require(
                        r is not None
                        and r.kind == a.kind == "S0"
                        and r.account == "exec"
                        and a.members == (f.contract.tie_ids[r.ids[0]],)
                        and a.tier == engine.store.tiers[r.tier],
                        "V2_ACTION",
                    )
                prices = engine.costs.wave(actions)
                fees = tuple(prices[a.key] for a in actions)
                _require(all(x == int(x) >= 0 for x in fees), "V2_PRICE")
                bill = Bill(exec=sum(map(int, fees)))
                if index == len(history):
                    _require(board.quote(f, wave) == bill, "V2_QUOTE")
                    batch = tuple(f.spec[k] for k in wave.keys)
                    _require(tuple(board.price(f.state, batch)) == fees, "V2_SPLIT")
                    raise _Pending(wave)
                paid, z = history[index]
                _require(paid == wave and z.bill == bill, "V2_PREFIX")
                index += 1
                return tuple(
                    _observation(a, raw, fee)
                    for a, raw, fee in zip(actions, z.reads, fees, strict=True)
                )

        engine = factory(Prefix())
        _validate(board, engine)
        try:
            result = engine.run()
        except _Pending as pending:
            reply = Send(pending.args[0], name)
        else:
            _require(not result.unfulfilled and not result.overruns, "V2_UNFULFILLED")
            reply = Stop(
                tuple(f.contract.tie_ids.index(i) for i in result.returned), result.stop_reason
            )
        _require(index == len(history), "V2_EXTRA_PREFIX")
        _require(f.log.spent == Bill(exec=engine.ledger.settled("exec")), "V2_ACCOUNT")
        _require(
            engine.store.returned() == tuple(f.contract.tie_ids[i] for i in f.admission()),
            "V2_ADMISSION",
        )
        return reply

    return Program(name, step)


IDS = ("z", "2", "10", "d", "e", "a")
BM25 = (0, 2, 1, 2, 0, 1)
TIERS = ("L", "H")
STRATEGIES = {
    "adaptive": ("optimizer", {}),
    "freeze": ("probe_then_freeze", {"freeze_after_waves": 1}),
    "fixed": ("fixed_tier", {"tier": "L"}),
    "lexical": ("fixed_lexical", {"tier": "L"}),
    "reference": ("fixed_tier", {"tier": "H", "stop_when_full": False}),
    "serial": ("band_cascade", {"low": "L", "high": "H", "band": (0.25, 0.75)}),
    "interleaved": ("interleaved_cascade", {"low": "L", "high": "H", "band": (0.25, 0.75)}),
}


class Surface:
    version = "synthetic-v2"

    @staticmethod
    def call_cost(tier, kind, tokens, wave_size):
        assert kind == "S0" and tokens == 12
        return (1 if tier == "L" else 2) * (3 if wave_size == 1 else 2)


def make_engine(name, backend):
    cs = tuple(Candidate(c, features=(("bm25", BM25[i]),)) for i, c in enumerate(IDS))
    acts = tuple(
        ActionSpec(f"{t}{i}", "S0", t, (c,), 12, 3) for i, c in enumerate(IDS) for t in TIERS
    )
    cat = V2Catalog(
        "synthetic",
        {"tier": "H"},
        TIERS,
        {"L": (1.0, 0.0)},
        {"L": {0: np.array([0.125, 0.25, 0.25, 0.5]), 1: np.array([0.25, 0.5, 0.75, 0.875])}},
        {},
        0.5,
        8,
        {},
        {},
        bucket_specs={"split": {"feature": "bm25", "zero": False, "edges": [1.5]}},
    )
    q = QueryContract(
        limit=3, l_fn=0, budgets=Budgets(exec=24), reference=ReferenceProtocol("H", protocol="test")
    )
    m = Mechanisms(schemes=("single", "split"), groups=(), probe_alpha=0.0, calibration=False)
    params = Params(
        seed=1, m0_cap=2, m0_floor=2, kappa=1.0, batch=BatchParams(sizes=(1, 2)), tail_guard=False
    )
    policy, args = STRATEGIES[name]
    op, m, params = make_policy(policy, {"w": 2, **args}, cat, q, m, params)
    return Engine(
        q,
        cat,
        ReplayBundle(cs, acts, ()),
        backend,
        policy=op,
        mechanisms=m,
        params=params,
        cost_model=CostModel(surface=Surface()),
    )


def setup(coverage=False):
    def mapped(t, i, q):
        return F.from_float(platt(float(q), 1.0, 0.0))

    def quote(state, batch):
        widths = Counter(r.tier for r in batch)
        return tuple((1 + r.tier) * (2 if widths[r.tier] == 2 else 3) for r in batch)

    d = Domain("prefix-v2", "filter", tuple((i,) for i in IDS))
    q = Query(Budget(Bill(exec=24)), 3, (Count("reference", 6),) if coverage else (), fn=0)
    c = Contract(d, q, 1, "test", tie_ids=IDS, calibrate=mapped, mapping_id="v2-platt-1-0")
    specs = tuple(Request(f"{t}{i}", "S0", (i,), j) for i in range(6) for j, t in enumerate(TIERS))
    stock = Stock(Registry(d, specs, ()), frozenset(r.key for r in specs if r.tier == 1))
    b = Board(c, Surface.version, 2, lambda _: stock, quote, True)
    entries = {
        name: as_program(name, b, lambda backend, name=name: make_engine(name, backend))
        for name in STRATEGIES
    }
    return b, entries


# Hypotheses and realized test responders only. No factory argument carries these rows.
LOW = (4, 2, 6, 5, None, 4)
HIGH = ((0, 8, 8, 8, 0, 4), (8, 8, 0, 0, 8, 8), (0, 0, 8, 8, 0, 4))


def raw(row, key):
    n = (LOW if key[0] == "L" else HIGH[row])[int(key[1:])]
    return () if n is None else (F(n, 8),)


def feedback(row, wave):
    widths = Counter(k[0] for k in wave.keys)
    fee = sum((3 if widths[k[0]] == 1 else 2) * (1 if k[0] == "L" else 2) for k in wave.keys)
    return Feedback(tuple(raw(row, k) for k in wave.keys), Bill(exec=fee))


def backend(row):
    return lambda ticket: Receipt(ticket, feedback(row, ticket.wave))


def native(name, row):
    class Original:
        def execute(self, actions):
            return tuple(
                _observation(
                    a,
                    raw(row, a.key),
                    Surface.call_cost(
                        a.tier, a.kind, a.tokens, sum(x.tier == a.tier for x in actions)
                    ),
                )
                for a in actions
            )

    return make_engine(name, Original()).run()


def graph(board, entries):
    src = Source("prefix", "v1", board.contract.domain.identity, "query", "synthetic", "declared")
    a = F(9, 10)
    columns = Catalog(src, ((a, 1 - a), (1 - a, a), (0, 0)))
    truth = tuple(tuple(int(x >= 4) for x in row) for row in HIGH)
    model = Model(
        columns, truth, lambda i, f, w: feedback(i, w), board.contract.protocol, board.version, True
    )
    return Graph(board, model).seed(entries.items()).grow()


def main():
    b, ops = setup()
    g = graph(b, ops)
    assert not g.rejected and set(g.programs) == set(ops)
    count = 0
    foreign = None
    for name, op in ops.items():
        utility = [F(0), F(0)]
        cost = [F(0), F(0)]
        for row, w in enumerate(g.worlds):
            ref = native(name, row)
            actual = run(b, op, backend(row))
            if name == "fixed" and row == 0:
                foreign = actual.frame
            assert actual.status == "FROZEN" and actual.reason == ref.stop_reason
            assert tuple(IDS[i] for i in actual.final.returned) == ref.returned
            assert actual.spent.exec == ref.ledger["exec"]["settled"] <= 24
            saved = g.programs[name].policy
            waves = [z for z in ref.waves if z.get("requests")]
            path = []
            previous = set()
            for r, z in zip(actual.records, waves, strict=True):
                a = r.ticket.wave
                path.append("+".join(a.keys))
                assert a == saved.move and a.keys == tuple(x["key"] for x in z["requests"])
                got = r.receipt.feedback
                assert r.first == got.bill == Bill(exec=z["actual_cost"])
                assert z["predicted_cost"] == z["ledger_reserved"]["exec"]["new"] == got.bill.exec
                assert all(x["account"] == "exec" for x in z["requests"])
                assert got.reads == tuple((F(x["q"]),) if x["valid"] else () for x in z["results"])
                changed = {IDS[i] for i in r.returned}
                assert sorted(changed - previous) == z["returned_added"]
                assert sorted(previous - changed) == z["returned_removed"]
                previous = changed
                saved = saved.children[got]
                count += 1
            assert saved.move == actual.final.returned
            for j, mass in enumerate(w.mass):
                utility[j] += mass * g.q.utility(w.truth, actual.final.returned)
                cost[j] += mass * actual.spent.exec
            if name in ("adaptive", "freeze"):
                print(name, row, ref.stats["scheme"], *path, "cost", actual.spent.exec)
        x = g.programs[name]
        assert evaluate(g, x.policy).value == x.value == tuple(utility) and x.cost == tuple(cost)
    print(len(ops), "policies", len(g.worlds), "rows", count, "waves")
    try:
        ops["adaptive"](foreign)
    except Denied as e:
        assert e.code == "V2_PREFIX"
    else:
        raise AssertionError("borrowed a foreign prefix")
    print("fixed U", *g.programs["fixed"].value, "adaptive U", *g.programs["adaptive"].value)
    for risk, prior in (("weighted", (1, 0)), ("worst", ())):
        d = choose(g, Demand(("cost",), risk, False, prior, floor=F(5, 2)))
        assert d.plan and d.lower >= d.best_named[0][1][0]
        assert (d.lower, d.best_named[0][1][0]) == ((-8, -8) if prior else (-20, -F(107, 5)))
        values = []
        for row, atom in enumerate(g.worlds):
            trial = d.execute(backend(row))
            assert trial.status == "FROZEN"
            values.append(g.q.utility(atom.truth, trial.final.returned))
        print(risk, d.status, "cost", -d.lower, "best named", d.best_named[0][0])
        if not prior:
            assert values == [3, 3, 1]
            print("worst selected row utilities", *values)
    strict, ops = setup(coverage=True)
    h = graph(strict, ops)
    assert set(h.programs) == {"reference"}
    refusal = run(strict, ops["adaptive"], backend(0))
    assert (refusal.status, refusal.reason) == ("REFUSED", "INSUFFICIENT_COVERAGE")
    later = run(strict, ops["adaptive"], backend(1))
    assert later.reason.startswith("COMPLETION_CAP") and later.spent.exec == 16
    assert len(later.records) == 2 and later.status == "REFUSED"
    print("full reference retained", *h.programs, "adaptive", refusal.reason)
    print("before single H4", later.reason)


if __name__ == "__main__":
    main()
