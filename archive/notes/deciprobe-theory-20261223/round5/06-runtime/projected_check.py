"""T101. Synthetic T99 wave reads. No runs, files, model or service calls."""

from dataclasses import replace
from fractions import Fraction as F
from math import nextafter

if __package__:
    from . import portable as p
    from .portable_check import HIGH, LOW, S1, S2, UNIT, Mock, Surface
    from .projected import Projection, dispatch
else:
    import portable as p
    from portable_check import HIGH, LOW, S1, S2, UNIT, Mock, Surface
    from projected import Projection, dispatch

from decide import Row
from engine.contract import Denied
from engine.graph import Graph, Model
from engine.plans import reduction
from engine.running import run
from engine.solve import Demand, choose
from engine.stats import Catalog, Source
from physical import Bill, Budget, Count, Feedback, Gate, Query, Wave
from search import Price

CIDS = (17, 22)
Y = ((0, 0), (0, 1), (1, 0))
MASS = ((F(1, 3),),) * 3
G1, G2 = (replace(g, tier=HIGH) for g in (S1, S2))
S2_REPS = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0))


class Tariff(Surface):
    @staticmethod
    def call_cost(tier, kind, tokens, wave_size):
        return 1 / (32 if kind == "S0" else 64)


class Native(Mock):
    """Only the backend knows the realized native scores."""

    def __init__(self, points, **kw):
        super().__init__(**kw)
        self.points = dict(zip(CIDS, points, strict=True))

    def __call__(self, *args, **kw):
        for row in super().__call__(*args, **kw):
            if "prob_true" in row:
                row["prob_true"] = self.points[row["cid"]]
            yield row


def rejected(code, callback):
    try:
        callback()
    except Denied as err:
        assert err.code == code, (code, err.code)
        return
    raise AssertionError(code)


def setup(reader, truth, mass, emit, *, group=None, cap=4, cuts=(), discount=False, bge=None):
    q = Query(
        Budget(Bill(exec=cap * UNIT), units=p.UNITS),
        k=1,
        fn=0,
        fp=0,
        coverage=(Count("logical" if group else "direct", 2),),
        min_score=F(1, 2),
        monitor=(group.key,) if group else (),
    )
    session = p.Session(
        reader,
        Tariff(),
        task="synthetic",
        split="cal",
        snapshot="v1",
        cids=CIDS,
        op="filter",
        tiers=(HIGH if group else LOW,),
        groups=(group,) if group else (),
        query=q,
        width=2,
        certified_s0=True,
        bge=bge,
    )
    board = session.board
    c = board.contract
    src = Source("class law", "v1", c.domain.identity, "query", "enumerated", "declared")

    def predict(i, f, wave):
        values = tuple(emit(i, f.spec[k]) for k in wave.keys)
        return Feedback(values, Bill(exec=1) if discount else board.quote(f, wave))

    m = Model(Catalog(src, mass), truth, predict, c.protocol, board.version, True)
    link = Projection(m, "synthetic finite fibers", "explicit joint weights", cuts)
    return session, Graph(board, m), link


def group_law(native, group, *, failure=False):
    truth = Y + (((0, 0),) if failure else ())
    mass = MASS + (((0,),) if failure else ())
    reps = S2_REPS if group == G2 else ((0,), (1,), (1,))

    def emit(i, r):
        if r.grouped:
            return reps[i] if i < 3 else ()
        return (truth[i][r.ids[0]],)

    s, g, link = setup(native, truth, mass, emit, group=group, cap=3 if group == G2 else 5)
    (gate,) = g.start.frame.spec[group.key].gates
    plan = reduction((0, 1), 3, ((group.key, gate),))
    g.seed([("group", plan)]).grow(states=None if group == G2 else 0)
    d = choose(g, Demand(("utility",), "weighted", False, (1,), floor=F(2, 3)))
    return s, d, link, plan


def group_check():
    cases = (
        [0.9375, 0.03125, 0.015625, 0.015625],
        [0.2, nextafter(0.75, 0.0), 0.0, 0.05],
        [0.125, 0.0, 0.875, 0.0],
    )
    for i, raw in enumerate(cases):
        native = Native(tuple(0.5 if bit else 0.03 for bit in Y[i]), choice_probs=raw)
        s, d, link, plan = group_law(native, G2)
        assert d.lower == d.upper == F(2, 3) and d.graph.complete
        # The universal reserve would require 5. Exact branches need at most 3.
        assert run(s.board, plan, None).reason.startswith("COMPLETION_CAP")
        assert not native.hits("choice_probs")
        out = dispatch(s, d, link)
        assert out.status == "FROZEN" and out.records[0].reserve[1] == 3 * UNIT
        assert out.final.returned == ((2 - i,) if i else ())
        assert out.frame.state.paid[G2.key] == tuple(map(F, raw))
        assert out.frame.log.activation == 1 and not out.frame.log.owed and not out.frame.missing
        assert out.spent.exec == (3 if i else 1) * UNIT
        assert native.hits("prob_true") == ([(CIDS[2 - i],)] if i else [])
        assert not native.hits("p_group_positive")
        assert out.records[0].owed == (((3, 2 - i),) if i else ())
        assert all(
            r.ticket.requests == tuple(out.frame.spec[k] for k in r.ticket.wave.keys)
            for r in out.records
        )
    print("S2 close / witness 22 / witness 17: U=2/3, reserve 3 vs 5, spent 1 3 3")
    for i, score in enumerate((nextafter(0.5, 0.0), 0.5, 0.9, None)):
        y = Y[i] if i != 3 else (0, 0)
        native = Native(tuple(0.91 if bit else 0.12 for bit in y), p_group_positive=score)
        s, d, link, _ = group_law(native, G1, failure=True)
        assert d.lower == d.upper == F(2, 3)
        out = dispatch(s, d, link)
        assert out.status == "FROZEN" and out.spent.exec == (5 if i else 1) * UNIT
        assert out.frame.state.paid[G1.key] == (() if score is None else (F(score),))
        assert native.hits("prob_true") == ([(22, 17)] if i else [])
        assert not native.hits("choice_probs")
    print("S1 below / equal / above / null: spent 1 5 5 5, zero-mass failure covered")


def unsupported():
    native = Native((0.8, 0.8), choice_probs=[0.0, 0.1, 0.1, 0.8])
    s, d, link, _ = group_law(native, G2)
    out = dispatch(s, d, link)
    assert out.status == "SUPPORT_FAILURE" and out.reason == "UNMODELED_CELL"
    assert out.spent.exec == UNIT and out.frame.log.owed == {(3, 0), (3, 1)} and not out.final
    assert len(out.records) == 1 and not native.hits("prob_true")
    # Make the very same hard expansion a declared zero-probability possibility.
    s, d, link, _ = group_law(Native((0.8, 0.8)), G2, failure=True)
    assert d.status == "HARD_INFEASIBLE" and not d.plan
    native = Native((0.4, nextafter(0.5, 0.0)), choice_probs=[0.0, 1.0, 0.0, 0.0])
    s, d, link, _ = group_law(native, G2)
    out = dispatch(s, d, link)
    assert out.status == "SUPPORT_FAILURE" and not out.final and out.spent.exec == 3 * UNIT
    assert out.frame.state.paid["S0.3.1"] == (F(nextafter(0.5, 0.0)),)
    # Matching an approximate raw vector to a representative would hide the error.
    print("unmodeled gate / reference: halt after 1 / 3; hard expansion added: infeasible")


def pair(actual, *, fine, cuts=(), coin=False, **kw):
    def emit(i, r):
        if not fine:
            return (F(3, 4),)
        return (F(7 if i == r.ids[0] else 5, 8),)

    mass = ((1, 0), (0, 1)) if coin else ((F(1, 2),),) * 2
    s, g, link = setup(actual, ((1, 0), (0, 1)), mass, emit, cuts=cuts, **kw)
    g.grow(states=None)
    goal = (
        Demand(("utility",), "worst", True)
        if coin
        else Demand(("utility",), "weighted", False, (1,))
    )
    return s, choose(g, goal), link


def scores():
    for i in (0, 1):
        points = (0.9, 0.7) if i == 0 else (0.7, 0.9)
        s, d, link = pair(Native(points), fine=False)
        out = dispatch(s, d, link)
        assert d.lower == d.upper == F(1, 2)
        assert out.final.returned == (0,) and out.frame.admission() == (i,)
        s, d, link = pair(Native(points), fine=True, cuts=(F(4, 5),))
        assert d.lower == d.upper == 1 and dispatch(s, d, link).final.returned == (i,)
    print("same S0 cell: projected 1/2 vs raw ranking 1; declared 4/5 cut: 1")

    for code, options in (
        ("AMBIGUOUS_CELL", {"fine": True}),
        ("NONDETERMINISTIC_PRICE", {"fine": False, "discount": True}),
        ("NONSTATIC_PROFILE", {"fine": False, "bge": p.BGE(2)}),
    ):
        reader = Native((0.7, 0.9))
        s, d, link = pair(reader, **options)
        rejected(code, lambda s=s, d=d, link=link: dispatch(s, d, link))
        assert not reader.hits("prob_true") and not reader.hits("bge_m3_cos")
    reader = Native((0.7, 0.9))
    s, d, link = pair(reader, fine=False)
    goal = replace(d.goal, promises=(Row(Price((1,)), 1),))
    rejected("BROKEN_PROMISE", lambda: dispatch(s, replace(d, goal=goal), link))
    rejected("STALE_GUARANTEE", lambda: dispatch(s, replace(d, lower=1), link))
    assert not reader.hits("prob_true")
    print("collision / price / view / promise / stale bound: rejected before reading")


def binding():
    reader = Native((0.7, 0.9))
    s, d, link = pair(reader, fine=False)
    old = s.board
    assert old.closed_menu and old.price.by_tier
    for altered in (
        replace(old.price, by_tier=False),
        s._price,
        replace(old.price, rate=lambda r, w: 0),
    ):
        s.board = replace(old, price=altered)
        rejected("PROJECTION_SCOPE", lambda: dispatch(s, d, link))
        try:
            s.run(lambda _: 1 / 0)
        except p.ProjectionError as exc:
            assert str(exc) == "changed execution board"
        else:
            raise AssertionError("another tariff replaced the registered one")
    assert not reader.hits("prob_true") and not s._used
    s.board = old
    assert dispatch(s, d, link).status == "FROZEN"


def same_marginals():
    # signal = high-score identity, label = positive identity
    rows = ((0, 0), (0, 1), (1, 0), (1, 1))
    y = tuple((int(i == 0), int(i == 1)) for _, i in rows)

    def emit(j, r):
        return (F(7 if rows[j][0] == r.ids[0] else 5, 8),)

    for expected, match in enumerate((F(9, 10), F(1, 10))):
        mass = tuple(((match if signal == label else 1 - match) / 2,) for signal, label in rows)
        for pos in (0, 1):
            assert sum(w[0] for w, key in zip(mass, rows, strict=True) if key[pos]) == F(1, 2)
        s, g, link = setup(Native((0.9, 0.7)), y, mass, emit, cuts=(F(4, 5),))
        d = choose(g.grow(states=None), Demand(("utility",), "weighted", False, (1,)))
        assert d.lower == d.upper == F(9, 10)
        assert dispatch(s, d, link).final.returned == (expected,)
    print("same marginals: optimal returned index 0 vs 1, each U=9/10")


def all_gates():
    # Unit check on a hypothetical multi-gate registry only. No extra native gate is registered.
    s, _, link, _ = group_law(Native((0.0, 0.0)), G1)
    f = s.board.frame()
    g = f.spec[G1.key]
    wave = Wave((G1.key,), g.gates)
    z = Feedback(((F(1, 2),),), Bill(exec=UNIT))
    t = Feedback(((F(3, 4),),), Bill(exec=UNIT))
    assert link.signature(f, wave, z) == link.signature(f, wave, t)
    both = replace(g, gates=(*g.gates, Gate(F(3, 4))))
    f = replace(f, spec={**f.spec, G1.key: both})
    assert link.signature(f, wave, z) != link.signature(f, wave, t)


def randomization():
    returns = []
    for draw in (lambda n: 0, lambda n: n - 1):
        s, d, link = pair(Native((0.7, 0.9)), fine=False, coin=True)
        assert len(d.plan.parts) == 2 and d.lower == d.upper == F(1, 2)
        rejected(
            "INDEPENDENT_RANDOMNESS_REQUIRED", lambda s=s, d=d, link=link: dispatch(s, d, link)
        )
        out = dispatch(s, d, link, randbelow=draw)
        assert out.status == "FROZEN"
        returns.append(out.final.returned)
    assert set(returns) == {(0,), (1,)}
    print("independent root lottery: worst 1/2, both tickets replayed")


if __name__ == "__main__":
    group_check()
    unsupported()
    scores()
    binding()
    same_marginals()
    all_gates()
    randomization()
