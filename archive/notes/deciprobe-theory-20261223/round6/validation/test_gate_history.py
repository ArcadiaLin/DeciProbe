"""T133. Use only invented menus, gate receipts and direct confirmations."""

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import inf, nan
from types import SimpleNamespace

import pytest

from round6.adapters.synthetic import TIERS, make_domain
from round6.applicability.gates import gate_terms
from round6.contracts.query import Controls, Job, Requirements
from round6.operators.board import Board
from round6.operators.verify import followup
from round6.runtime.ledger import Ledger
from round6.statistics.behavior import MissingEvidence
from round6.statistics.gate_history import GateHistory
from system.contracts import ActionSpec, Observation
from system.v2.catalog import StructureStats
from system.v2.contract import QueryContract, ReferenceProtocol
from system.v2.costs import CostModel

REF = TIERS[-1]


class Tariff:
    version = "invented"

    @staticmethod
    def call_cost(tier, kind, tokens, wave_size):
        return tokens * (5.0 if wave_size == 1 else 3.0)


def _domain(tie_rule="ge", tails=False):
    public, cat, _ = make_domain(28, groups=False)
    actions = [replace(a, tokens=i // 4 + 1) for i, a in enumerate(public.actions)]
    group = {}
    for i in range(7):
        size = 3 if tails and i != 2 else 4
        k = 3 if tails and i == 3 else 4
        members = tuple(c.candidate_id for c in public.candidates[4 * i : 4 * i + size])
        for kind, tier in product(("S1", "S2"), (REF, TIERS[0])):
            key = f"{kind}/{tier}/{i}"
            a = ActionSpec(key, kind, tier, members, 1, 3.0, f"g{i}", k, "synthetic::single::all")
            group[kind, tier, i] = a
            actions.append(a)
    if tails:
        for k, n, size in ((4, 2, 7), (3, 1, 3)):
            cat.structures["S1", REF, k] = StructureStats(
                "S1",
                REF,
                k,
                (n, 0, 0),
                {0: {"closed": 1.0, "open": 0.0}},
                {(0, 0): size},
                {},
                {(0, 0): size},
                source_groups=n,
            )
    cat.reference["tie_rule"] = tie_rule
    cat.version = cat.digest()
    q = QueryContract(reference=ReferenceProtocol(tie_rule=tie_rule))
    job = Job(Requirements(q))
    board = Board(job, replace(public, actions=tuple(actions)), cat, CostModel(surface=Tariff()))
    return board, Ledger(job), group


def _receipt(a, p, **kw):
    if isinstance(p, (int, float)):
        p = (1.0 - p, p)
    return a, Observation(a.key, p or (), invalid=p is None, card_seconds=kw.pop("fee", 1.0), **kw)


def _direct(b, a, scores):
    return tuple(_receipt(d, p) for d, p in zip(b.fallback(a), scores, strict=True))


def _prior(b, a, rec, lo, hi):
    return gate_terms(
        SimpleNamespace(b=b, e=None, gate_stats={}, history=None), a, rec, "all", lo, hi
    )


def test_witness_position_and_quota_revaluation():
    b, book, g = _domain()
    hist = GateHistory(b, kappa=3)
    gates = [g["S2", REF, i] for i in range(7)]
    rows = [
        _receipt(a, p)
        for a, p in zip(
            gates[:5],
            ((1, 0, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0), (0, 1, 0, 0, 0, 0), (0, 0, 0, 0, 0, 1), None),
            strict=True,
        )
    ]
    verified = [
        _receipt(b.fallback(gates[1])[2], 0.49),
        _receipt(b.fallback(gates[2])[0], 0.5),
        *_direct(b, gates[3], (0, 0.6, 1, 1)),
        *_direct(b, gates[4], (1, 1, 1, 1)),
    ]
    events = hist.observe("all", rows, verified)
    assert [v["hits"] for v in events] == [0, 0, 1, 3, 4]
    assert [v["position"] for v in events] == [None, 2, 0, None, None]
    assert events[-1]["invalid_gate"] and events[-1]["branch"] == "expand"
    assert json.loads(json.dumps(hist.snapshot(), allow_nan=False))["n"] == 5
    lower, upper = (0, 2, 3, 3, 3), (0, 2, 4, 6, 6)
    target = gates[5]
    rec = followup(b, book, target)
    assert hist.quote("other", target, rec, lower, upper) is None
    other = g["S1", REF, 5]
    assert hist.quote("all", other, followup(b, book, other), lower, upper) is None
    estimate = hist.quote("all", target, rec, lower, upper)
    # The original charges were all 1. Recompute each observed position under
    # target prices, including the false witness and both full expansions.
    fee = F(23 * 5 + 21 * 5 + 2 * 3 * (21 + 22 + 23 + 24), 5)
    assert (estimate.n, estimate.lo, estimate.hi, estimate.cost) == (5, F(8, 5), F(14, 5), fee)
    prior = (1, 3, 20, 40, {"law": "counts"})
    blended = estimate.blend(prior)
    assert blended[:4] == (F(11, 8), F(23, 8), (60 + 5 * fee) / 8, (120 + 5 * fee) / 8)
    assert blended[-1]["law"] == "counts" and blended[-1]["history"]["n"] == 5
    assert "history" not in prior[-1]
    with pytest.raises(MissingEvidence):
        estimate.blend(blended)
    again = hist.quote("all", gates[6], followup(b, book, gates[6]), upper, upper)
    assert again.lo == estimate.hi and again.cost != fee
    with pytest.raises(MissingEvidence, match="fallback"):
        hist.quote("all", gates[6], rec, upper, upper)


def test_gate_failure_expands_and_verification_failure_is_atomic():
    b, book, g = _domain(tie_rule="gt")
    first, second, third = (g["S1", REF, i] for i in range(3))
    h = GateHistory(b, kappa=1)
    rows = [_receipt(first, 0.01), _receipt(second, None)]
    ver = _direct(b, second, (0.5, 1, 0, 0.9))
    wrong = _receipt(b.point[TIERS[0], second.members[0]], 1)
    for bad in (
        ver[:-1],
        ver[::-1],
        (wrong, *ver[1:]),
        (*ver, ver[0]),
        (*ver[:-1], _receipt(ver[-1][0], None)),
        (*ver[:-1], _receipt(ver[-1][0], 1, fee=None)),
        (*ver[:-1], _receipt(ver[-1][0], 1, overflow=True)),
    ):
        with pytest.raises(MissingEvidence):
            h.observe("all", rows, bad)
        assert h.snapshot()["n"] == 0
    got = h.observe("all", rows, ver)
    assert [x["branch"] for x in got] == ["closed", "open"]
    assert got[1]["invalid_gate"] and got[1]["hits"] == 2
    f = tuple(range(5))
    quote = h.quote("all", third, followup(b, book, third), f, f)
    assert quote.n == 2 and quote.lo == 1 and quote.cost == 3 * (9 + 10 + 11 + 12) / 2
    with pytest.raises(ValueError, match="overlap"):
        h.observe("all", rows, ver)
    assert h.snapshot()["n"] == 2


def test_mixed_lengths_and_requested_widths_stay_separate():
    b, book, g = _domain(tails=True)
    hist = GateHistory(b, kappa=1)
    a, nxt, longer, other_width = (g["S1", REF, i] for i in range(4))
    hist.observe("all", [_receipt(a, 0.5)], _direct(b, a, (1, 0, 0)))
    for x in (longer, other_width):
        f = tuple(range(len(x.members) + 1))
        assert hist.quote("all", x, followup(b, book, x), f, f) is None
    rec = followup(b, book, nxt)
    # f(j)=min(j,1) for two groups, prior always closes.
    lo, hi = (0, 0.5, 0.5, 0.5), (0, 1, 1, 1)
    prior = _prior(b, nxt, rec, lo, hi)
    assert prior[:4] == (0, 0, 0, 0)
    e = hist.quote("all", nxt, rec, lo, hi)
    blend = e.blend(prior)
    assert blend[-1]["law"] == "length_margins"
    assert blend[:4] == (0.25, 0.5, rec.full_cost / 2, rec.full_cost / 2)
    # Two arbitrary marginal couplings. Clipping each model's wave before
    # mixing would give an incorrect upper bound of 1/2 in the second case.
    for worlds in [((0, 0), (1, 1)), ((1, 0), (0, 1))]:
        actual = F(sum(min(1, x + y) for x, y in worlds), 2)
        assert 2 * blend[0] <= actual <= min(1, 2 * blend[1])
    assert e.net(0, F(1, 4)) == (F(1, 2) - F(rec.full_cost) / 4) / 2
    # A joint prior lower bound can strictly improve the separate bound.
    v0, _, _, c1, _ = e.blend((0, 1, 0, 4, {"law": "length_margins"}))
    assert e.net(0, F(1, 4)) > v0 - F(1, 4) * c1


def test_exact_quota_enumeration_and_rescoring():
    b, book, g = _domain()
    h = GateHistory(b, kappa=F(3, 2))
    selected = [g["S1", REF, i] for i in range(5)]
    ver = [
        pair for j, a in enumerate(selected) for pair in _direct(b, a, (1,) * j + (0,) * (4 - j))
    ]
    h.observe("all", [_receipt(a, 1) for a in selected], ver)
    nxt = g["S1", REF, 5]
    rec = followup(b, book, nxt)
    # The k=4 reference prior has 81 closures, 108 single positives,
    # and 67 expansions containing 148 positives in the multi class.
    # All feasible high-count histograms are enumerated independently.
    priors = [(81, 108, 53 + j, 14 - 2 * j, j) for j in range(8)]
    for m in range(1, 4):
        for slots in range(1, 4 * m + 1):

            def f(x, k=slots):
                return min(x, k)

            lo = tuple(F(f(m * j), m) for j in range(5))
            hi = tuple(f(j) for j in range(5))
            for counts in product(range(5), repeat=m):
                assert sum(lo[j] for j in counts) <= f(sum(counts)) <= sum(hi[j] for j in counts)
            blend = h.quote("all", nxt, rec, lo, hi).blend(_prior(b, nxt, rec, lo, hi))

            def values(pay):
                return [
                    (F(3, 2) * sum(F(n, 256) * pay[j] for j, n in enumerate(prior)) + sum(pay))
                    / F(13, 2)
                    for prior in priors
                ]

            assert blend[0] == pytest.approx(float(min(values(lo))), abs=1e-14, rel=0)
            assert blend[1] == pytest.approx(float(max(values(hi))), abs=1e-14, rel=0)
            fee = (F(3, 2) * F(175, 256) + 5) * F(rec.full_cost) / F(13, 2)
            assert blend[2] <= fee <= blend[3]


def test_missing_support_and_unpaid_or_ambiguous_evidence():
    b, _, g = _domain()
    for bad in (None, 0, -1, True, inf, nan):
        with pytest.raises(ValueError):
            GateHistory(b, kappa=bad)
    with pytest.raises(TypeError):
        GateHistory(b)
    h = GateHistory(b, kappa=1)
    ref, low = (g["S1", t, 0] for t in (REF, TIERS[0]))
    with pytest.raises(MissingEvidence, match="reference-tier"):
        h.observe("all", [_receipt(low, 0)], [])
    for invalid in (_receipt(ref, 0, fee=None), _receipt(ref, 0, error="SUPPORT_FAILURE: missing")):
        with pytest.raises(MissingEvidence):
            h.observe("all", [invalid], [])
    with pytest.raises(ValueError, match="malformed"):
        h.observe("all", [_receipt(ref, (0.1, 0.4))], [])
    with pytest.raises(ValueError, match="disjoint"):
        h.observe("all", [_receipt(ref, 0), _receipt(ref, 0)], [])
    assert h.snapshot()["n"] == 0
    b.cat.gates["theta_open"] = 0.75
    with pytest.raises(MissingEvidence, match="frozen"):
        h.observe("all", [_receipt(ref, 0)], [])
    b, _, g = _domain()
    del b.cat.structures["S1", REF, 4]
    h = GateHistory(b, kappa=1)
    with pytest.raises(MissingEvidence, match="prior"):
        h.observe("all", [_receipt(g["S1", REF, 0], 0)], [])
    # Two groups of total length 6 may have lengths (2,4) or (3,3). A local
    # observation does not identify the requested historical length support.
    b, _, g = _domain(tails=True)
    stats = b.cat.structures["S1", REF, 4]
    stats.n_members[0, 0] = stats.n_skip[0, 0] = 6
    with pytest.raises(MissingEvidence, match="guaranteed"):
        GateHistory(b, kappa=1).observe("all", [_receipt(g["S1", REF, 0], 0)], [])


@pytest.mark.parametrize("readout", [1, None])
def test_single_group_switch_with_paid_empty_fallback(readout):
    public, cat, costs = make_domain(8)
    cfg = Controls(widths=(1,), tiers=(REF,), groups=("S1",), upgrades=False, price=0.06)
    job = Job(Requirements(QueryContract()), cfg)
    b = Board(job, public, cat, costs)
    h = GateHistory(b, kappa=1)
    prev, nxt = b.groups
    f = (0, 2, 4, 6, 8)
    rec = followup(b, Ledger(job), nxt)
    prior = _prior(b, nxt, rec, f, f)
    assert h.quote("all", nxt, rec, f, f) is None
    h.observe(
        "all", [_receipt(prev, readout, fee=9.4)], [_receipt(d, 0, fee=8) for d in b.fallback(prev)]
    )
    estimate = h.quote("all", nxt, rec, f, f)
    new = estimate.blend(prior)
    # The direct competitor also updates its prevalence from four paid negatives.
    old_net = prior[0] - 0.06 * (9.4 + prior[3])
    new_net = new[0] - 0.06 * (9.4 + new[3])
    direct = 2 * F(100, 404) - 0.06 * 8
    assert old_net == pytest.approx(0.1235)
    assert new_net == pytest.approx(-1.18025)
    assert old_net > direct > 0 > new_net


def test_opposite_selection_and_hidden_recall_witnesses():
    # Fixed reference answers. The gate trace alone contains one recovered
    # positive and nothing at all about the four closed members.
    b, _, g = _domain()
    h = GateHistory(b, kappa=1)
    first, second = [g["S1", REF, i] for i in (0, 1)]
    x = h.observe("all", [_receipt(first, 1), _receipt(second, 0)], _direct(b, first, (1, 0, 0, 0)))
    recovered = sum(row["hits"] for row in x)
    assert recovered == 1
    recalls = {F(recovered, 1 + sum(hidden)) for hidden in product((0, 1), repeat=4)}
    assert min(recalls) == F(1, 5) and max(recalls) == 1
    # Unequal inclusion probabilities on a fixed, two-group pool.
    p, u = (F(3, 4), F(1, 4)), (1, 0)
    selected = sum(w * z for w, z in zip(p, u, strict=True))
    corrected = sum(w * z / (2 * w) for w, z in zip(p, u, strict=True))
    assert selected == F(3, 4) and corrected == F(1, 2)
    assert selected > F(5, 8) > corrected
