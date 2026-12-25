"""Synthetic execution tests for the registered S4 candidate. No asset reads."""

from dataclasses import replace
from itertools import product
from math import ceil, nextafter

import numpy as np
import pytest

from system.contract.compiler import Contract, UnsupportedContract
from system.contract.query import Budgets, Pool, QueryContract, ReferenceProtocol
from system.dm.records import ActionSpec, Observation
from system.execution.score import ScoreExecutionError, ScoreReader, register_score
from system.execution.score_primitive import Pair, ScoreClause, ScoreMap, ScoreTerms
from system.physical.hardware_cost import HardwareCostSurface, TierCostTable
from system.physical.menu import Menu, compile_query

TIER = "test-low"
CLAUSE = ScoreClause(
    "unequal polarity",
    "synthetic-1",
    ("left", "right"),
    ("-", "+"),
    "opposite",
    accept_composed=True,
)
MODEL = ScoreMap(CLAUSE, TIER, ReferenceProtocol(), "paired/cal", 20, (1.0, 0.0), (1.0, 0.0), 0.1)
TERMS = ScoreTerms(0.1, 0.2, 0.1, width=2)
KEYS = ("bc", "ab", "ca")
SURFACE = HardwareCostSurface(
    "fake-1",
    {TIER: TierCostTable((10,), (1, 2, 3, 64), ((7.1e-9,), (3.1e-9,), (2.1e-9,), (2.1e-9,)))},
)


def problem(
    cap=100,
    *,
    coverage="best_effort",
    evidence="any_direct",
    risk="expected",
    epsilon_ref=None,
    op="join",
    limit=1,
    pool=None,
):
    budgets = Budgets(
        exec=cap / 1e9, pools=(Pool("local", ("exec", "tune"), pool / 1e9),) if pool else ()
    )
    q = QueryContract(op=op, budgets=budgets, epsilon_ref=epsilon_ref, limit=limit)
    objective = "min_cost_under_quality" if epsilon_ref is not None else "max_utility_under_budget"
    return compile_query(
        Contract(q, coverage=coverage, evidence=evidence, risk=risk, objective=objective)
    )


def environment(surface=SURFACE):
    fees = np.array(
        [[ceil(surface.call_cost(TIER, "S0", 10, w) * 1e9) for w in range(1, 65)]] * 3,
        dtype=np.int64,
    )
    return Menu(
        KEYS,
        np.zeros(3),
        {1: np.arange(3)},
        (TIER, "tdec_9b"),
        {0: fees, 1: fees * 2},
        entities=tuple(tuple(k) for k in KEYS),
    )


class Replay:
    def __init__(self, missing="", failed=()):
        self.missing = missing
        self.failed = failed
        self.batches = []

    def __call__(self, batch):
        self.batches.append(tuple(a.key for a in batch))
        out = []
        for a in batch:
            if a.kind == "S4":
                positive = a.entity_key == "b"
                invalid = a.entity_key in self.missing
            else:
                positive = a.members[0] in ("bc", "ab")
                invalid = a.members[0] in self.failed
            out.append(Observation(a.key, (0.0, 1.0) if positive else (1.0, 0.0), invalid=invalid))
        return tuple(out)


def spec():
    pairs = {
        k: Pair(k[0], k[1], ActionSpec(k, "S0", TIER, (k,), 10, 999, fingerprint="p/" + k))
        for k in reversed(KEYS)
    }
    scores = {
        e: ActionSpec("s/" + e, "S4", TIER, (), 10, 999, entity_key=e, fingerprint="e/" + e)
        for e in "cba"
    }
    return {
        "name": "paired",
        "clause": CLAUSE,
        "score_map": MODEL,
        "terms": TERMS,
        "pairs": pairs,
        "scores": scores,
        "repair_limit": 3,
        "surface": SURFACE,
        "read": Replay(),
    }


def bind(p, m, **kw):
    return register_score(p, m, **(spec() | kw))


def test_public_quote_does_not_read_and_paid_entities_are_shared_and_projected_once():
    p, m = problem(), environment()
    config = spec()
    option, reader = register_score(p, m, **config)
    config["pairs"].clear()
    config["scores"].clear()
    assert (option.name, option.tiers, option.entities) == ("S4/paired", (0,), ("a", "b", "c"))
    assert not hasattr(option, "read")
    restricted = m.restrict((0,))
    option.validate(p, restricted)
    assert option.reserve(p, restricted) == 32
    assert config["read"].batches == []
    out = option.execute(p, restricted, read=reader, forecast=None)
    assert config["read"].batches == [("s/a", "s/b"), ("s/c",)]
    assert out.result == (1,)  # ab beats bc on original key, despite the input order
    assert (out.spent, out.tune, out.closed, out.judged) == (16, 0, 3, 0)
    assert [(w.kind, w.ids, w.fee, w.hold) for w in out.waves] == [
        ("S4", (0, 1), 8, 24),
        ("S4", (2,), 8, 16),
    ]
    assert out.events[-1]["released"] == 16
    assert out.stop == "score_complete"


def test_failed_entities_repair_in_menu_order_and_never_use_unpaid_pairs():
    p, m = problem(limit=None), environment()
    host = Replay("b")
    option, reader = bind(p, m, read=host, repair_limit=1)
    out = option.execute(p, m, read=reader, forecast=None)
    assert host.batches == [("s/a", "s/b"), ("s/c",), ("bc",)]
    assert (out.spent, out.closed, out.judged, out.result) == (24, 1, 1, (0,))
    assert out.events[-1]["unresolved"] == {1: "missing"}
    assert out.stop == "score_partial"
    assert out.waves[-1].ids == (0,) and out.waves[-1].tier == 0


def test_reserve_tightening_and_single_ns_shared_budget_boundary():
    m = environment()
    for cap in (24, 25):
        p = problem(pool=cap, coverage="logical_full")
        host = Replay("abc")
        option, reader = bind(p, m, read=host)
        assert option.reserve(p, m) == 25 and not host.batches
        if cap == 24:
            with pytest.raises(ValueError, match="unfunded"):
                option.execute(p, m, read=reader, forecast=0)
            assert not host.batches
        else:
            out = option.execute(p, m, read=reader, forecast=0)
            assert out.spent == 25 and out.judged == 3 and not out.closed
            assert host.batches[-1] == KEYS
            assert out.waves[-1].fee == 9 and out.waves[-1].hold == 0


def test_full_repair_is_not_a_guarantee_of_success_and_invalid_backends_are_billed():
    p, m = problem(coverage="logical_full"), environment()
    with pytest.raises(UnsupportedContract, match="full repair"):
        bind(p, m, repair_limit=2)
    host = Replay("a", failed=("ca",))
    option, reader = bind(p, m, read=host)
    with pytest.raises(ScoreExecutionError, match="incomplete mandatory") as err:
        option.execute(p, m, read=reader, forecast=0)
    assert err.value.spent == 24 and err.value.waves[-1].ids == (1, 2)
    for read in (
        lambda batch: (),
        lambda batch: tuple(Observation(a.key, (0.0, 1.0), card_seconds=1.0) for a in batch),
        lambda batch: tuple(Observation(a.key, (0.0, 1.0)) for a in reversed(batch)),
    ):
        option, reader = bind(p, m, read=read)
        with pytest.raises(ScoreExecutionError) as err:
            option.execute(p, m, read=reader, forecast=0)
        assert err.value.spent == 8 and len(err.value.waves) == 1


def test_registration_cannot_override_coverage_eligibility_or_mapping_scope():
    m = environment()
    for kw in (
        {"op": "filter"},
        {"risk": "protected"},
        {"coverage": "direct_full"},
        {"coverage": "reference_full"},
        {"evidence": "reference_only"},
    ):
        with pytest.raises(UnsupportedContract):
            bind(problem(**kw), m)
    with pytest.raises(UnsupportedContract):
        bind(problem(), m, clause=replace(CLAUSE, accept_composed=False))
    for key in ("clause", "score_map", "terms", "surface"):
        with pytest.raises(TypeError):
            bind(problem(), m, **{key: None})
    with pytest.raises(ValueError, match="backend"):
        bind(problem(), m, read=None)
    for stale in (
        replace(MODEL, clause=replace(CLAUSE, protocol="other")),
        replace(MODEL, reference=replace(MODEL.reference, tie_rule="gt")),
        replace(MODEL, disagreement=nextafter(TERMS.maximum_disagreement, 1.0)),
        replace(MODEL, tier="other"),
    ):
        with pytest.raises(ValueError):
            bind(problem(), m, score_map=stale)


def test_no_mixed_endpoints_missing_request_fingerprint_alias_or_wrong_price():
    p, m = problem(), environment()
    for error in ("pair", "entity", "direct", "reverse", "tier", "alias", "duplicate", "tokens"):
        d = spec()
        a = d["scores"]["a"]
        pair = d["pairs"]["ab"]
        if error == "pair":
            d["pairs"].pop("bc")
        elif error == "entity":
            d["scores"].pop("c")
        elif error == "direct":
            d["pairs"]["ab"] = replace(pair, direct=replace(pair.direct, members=("bc",)))
        elif error == "reverse":
            d["pairs"]["ab"] = replace(pair, left="b", right="a")
        elif error == "tier":
            d["scores"]["a"] = replace(a, tier="tdec_9b")
        elif error == "alias":
            d["scores"]["a"] = replace(a, key=pair.direct.key)
        elif error == "duplicate":
            d["scores"]["a"] = replace(a, fingerprint=pair.direct.fingerprint)
        else:
            d["scores"]["a"] = replace(a, tokens=32768)
        with pytest.raises(ValueError):
            register_score(p, m, **d)
        assert not d["read"].batches
    wrong = replace(m, costs={0: m.costs[0] + 1})
    with pytest.raises(ValueError, match="tariff"):
        bind(p, wrong)


def test_unregistered_changed_or_disabled_program_denied_before_any_read():
    p, m = problem(), environment()
    backend = Replay()
    option, reader = bind(p, m, read=backend)
    _, foreign = bind(p, m, read=backend)
    for invalid in (foreign, backend, ScoreReader(backend), None):
        with pytest.raises(ValueError, match="reader"):
            option.execute(p, m, read=invalid, forecast=None)
    for wrong in (problem(101), problem(limit=2), problem(coverage="logical_full")):
        with pytest.raises(ValueError, match="contract"):
            option.execute(wrong, m, read=reader, forecast=0)
    for bad in (
        m.restrict((1,)),
        environment(),
        replace(m, keys=KEYS[::-1]),
        replace(m, entities=m.entities[::-1]),
    ):
        with pytest.raises(ValueError):
            option.execute(p, bad, read=reader, forecast=0)
    assert not backend.batches


def test_policy_quality_is_screened_before_dispatch_and_calibration_is_a_separate_domain():
    p, m = problem(coverage="logical_full", epsilon_ref=1), environment()
    host = Replay()
    option, reader = bind(p, m, read=host)
    for forecast in (None, False, -1, float("inf"), float("nan"), nextafter(1.0, 2.0)):
        with pytest.raises(ValueError):
            option.execute(p, m, read=reader, forecast=forecast)
    with pytest.raises(ValueError, match="role"):
        option.execute(p, m, read=reader, forecast=None, calibration=True)
    assert not host.batches
    out = option.execute(p, m, read=reader, forecast=1)
    assert out.forecast == 1 and out.spent == 16
    cal, evaluator = bind(p, m, calibration=True)
    with pytest.raises(ValueError, match="role"):
        cal.execute(p, m, read=evaluator, forecast=0)
    assert cal.execute(p, m, read=evaluator, forecast=None, calibration=True).spent == 16


def test_same_named_calibration_registration_cannot_smuggle_a_different_policy():
    p, m = problem(), environment()
    option, reader = bind(p, m)
    cal, evaluator = bind(problem(cap=200), environment(), calibration=True)
    assert option.policy_key == cal.policy_key
    alternate = replace(CLAUSE, comparison="same")
    for changes in (
        {"clause": alternate, "score_map": replace(MODEL, clause=alternate)},
        {"terms": replace(TERMS, uncertainty=0.8)},
        {"repair_limit": 1},
        {"score_map": replace(MODEL, pair_ab=(0.0, 0.0))},
    ):
        other, _ = bind(p, m, calibration=True, **changes)
        assert option.name == other.name and option.policy_key != other.policy_key
    with pytest.raises(ValueError, match="reader"):
        option.execute(p, m, read=evaluator, forecast=None)
    with pytest.raises(ValueError, match="reader"):
        replace(option, repair_limit=1).execute(p, m, read=reader, forecast=None)


def test_all_missing_endpoint_patterns_limits_and_repair_caps():
    m = environment()
    for mask, limit, k in product(range(8), range(4), (0, 1, None)):
        lost = {e for i, e in enumerate("abc") if mask & (1 << i)}
        p = problem(limit=k)
        host = Replay(lost)
        option, reader = bind(p, m, read=host, repair_limit=limit)
        quote = option.reserve(p, m)
        result = option.execute(p, m, read=reader, forecast=None)
        wanted = [key for key in KEYS if lost.intersection(key)]
        repaired = wanted[:limit]
        eligible = [key for key in ("ab", "bc") if key not in wanted or key in repaired]
        assert result.result == tuple(KEYS.index(key) for key in eligible[:k])
        assert (result.judged, result.closed) == (len(repaired), 3 - len(wanted))
        assert [x for batch in host.batches[2:] for x in batch] == repaired
        # Enumeration of minimum bills over up to three direct calls.
        assert result.spent == 16 + (0, 8, 8, 9)[len(repaired)] <= quote
        assert all(
            sum(z.fee for z in result.waves[: i + 1]) + w.hold == quote
            for i, w in enumerate(result.waves)
        )


def test_six_entity_calls_can_cover_nine_positive_pairs_only_with_composed_evidence():
    # In this synthetic world every cross-side pair is positive. A single
    # direct call costs 1 ns at every width, so any pure S0 plan returns <= 6.
    keys = tuple(a + b for a, b in product("abc", "xyz"))
    menu = Menu(
        keys,
        np.zeros(9),
        {1: np.arange(9)},
        (TIER,),
        {0: np.ones((9, 64), dtype=np.int64)},
        entities=tuple(tuple(k) for k in keys),
    )
    surface = HardwareCostSurface("unit", {TIER: TierCostTable((10,), (1,), ((1e-9,),))})
    pairs = {
        k: Pair(k[0], k[1], ActionSpec(k, "S0", TIER, (k,), 10, 0, fingerprint="p/" + k))
        for k in keys
    }
    scores = {
        k: ActionSpec(k, "S4", TIER, (), 10, 0, entity_key=k, fingerprint="e/" + k)
        for k in "abcxyz"
    }
    calls = []

    def read(batch):
        calls.extend(a.key for a in batch)
        return tuple(Observation(a.key, (1, 0) if a.key in "abc" else (0, 1)) for a in batch)

    def register(p):
        return bind(p, menu, pairs=pairs, scores=scores, surface=surface, read=read, repair_limit=0)

    with pytest.raises(UnsupportedContract):
        register(problem(cap=6, coverage="direct_full", limit=None))
    with pytest.raises(UnsupportedContract):
        register(problem(cap=6, coverage="logical_full", limit=None))
    p = problem(cap=6, limit=None)
    option, reader = register(p)
    assert option.reserve(p, menu) == 6 and not calls
    out = option.execute(p, menu, read=reader, forecast=None)
    assert out.result == tuple(range(9)) and out.spent == 6
    assert calls == list("abcxyz")
