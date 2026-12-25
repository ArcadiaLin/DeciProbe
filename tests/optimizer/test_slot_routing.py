"""Production wave choices with exact, inspectable toy prices."""

from dataclasses import replace

import pytest

from system.contract.compiler import UnsupportedContract, compile_contract
from system.dm.records import ActionSpec
from system.execution.slot_routing import Inventory, Mode, Router, widths
from system.physical.waves import Prices
from system.statistics.entities import Features, Noise, Response, Stratum, Target

from .test_contract_slice import problem

P = problem("best_effort", None, cap=6, limit=1)
REF = P.query.reference.tier


def menu(ids, prices, low=False, lengths=None, chance=0.5):
    responses = {REF: Response(0, 1, 0, 2)}
    if low:
        responses["lo"] = Response(1, 1, 0.8, 0.8)
    targets, calls = {}, []
    for i, c in enumerate(ids):
        cell = Stratum(10, chance, dict.fromkeys(responses, 0.5), responses)
        noise = dict.fromkeys(responses, Noise(1, 0.25, 0))
        targets[c] = Target(Features(c, ("left",), 0), cell, noise)
        for t in responses:
            length = lengths[i] if lengths and t == REF else 1
            calls.append(ActionSpec(t + c, "S0", t, (c,), length, 1))
    return Inventory.build(targets, calls, prices), {c: i for i, c in enumerate(ids)}


def test_near_full_wide_batch_is_too_expensive_at_actual_shared_slot_value():
    prices = Prices(lambda t, k, n, w: 1 if w == 1 else 0.8)
    inventory, rank = menu("abcd", prices)
    r = Router(P, inventory, prices, rank, Mode())
    stage, _ = r.propose(6)
    assert len(stage.calls) == 1 and stage.delta == stage.charge == 1
    r.settle([(stage.calls[0].key, 1, 1)])
    assert r.propose(5) == (None, "reference_saturated")
    # Same inventory, tariff and chance. Only cardinality changes.
    r = Router(problem("best_effort", None, cap=6), inventory, prices, rank, Mode())
    stage, _ = r.propose(6)
    assert len(stage.calls) == 4 and stage.delta == 4 and stage.charge == 3.2
    # With even cheaper co-batching, fill a single seat via a wide wave.
    cheap = Prices(lambda t, k, n, w: 1.0 if w < 4 else 0.2)
    inventory, rank = menu("abcd", cheap)
    stage, _ = Router(P, inventory, cheap, rank, Mode()).propose(6)
    assert stage.summed == 4 and stage.delta == 15 / 8 and stage.charge == 0.8


@pytest.mark.parametrize(("lengths", "expected"), [((1, 2), "seat"), ((2, 1), "bench")])
def test_one_price_swap_reverses_which_paid_item_to_check(lengths, expected):
    prices = Prices(lambda t, k, n, w: float(n) if t == REF else (0.02 if w == 2 else 0.1))
    inventory, rank = menu("ab", prices, low=True, lengths=lengths)
    r = Router(P, inventory, prices, rank, Mode())
    first, _ = r.propose(6)
    assert first.source == "scan" and first.tier == "lo" and len(first.calls) == 2
    r.settle([("loa", 0.6, 0.6), ("lob", 0.5, 0.5)])
    assert r.slots.leaders() == ("a",)
    job, _ = r.propose(5.96)
    assert job.source == expected and job.delta == pytest.approx(0.6) and job.charge == 1
    success = int(expected == "bench")
    r.settle([(job.calls[0].key, success, success)])
    assert r.slots.leaders() == ("b",)
    if success:
        assert r.propose(4.96) == (None, "reference_saturated")
    else:
        assert r.propose(4.96)[0].source == "seat"


def test_no_quote_is_not_a_structural_stop_and_nonmonotone_tails_are_priced():
    prices = Prices(lambda t, k, n, w: 0.5 if w == 3 else 20.0)
    inventory, rank = menu("abcde", prices, chance=0.0)
    calls = list(inventory.calls[REF].values())
    assert list(widths(calls, prices, 2)) == [(3, 1.5)]
    r = Router(P, inventory, prices, rank, Mode())
    assert r.propose(1) == (None, "no_funded_prefix")
    assert r.propose(2) == (None, "no_positive_quote")
    assert not r.slots.safe_to_stop()
    with pytest.raises(ValueError, match="balance"):
        r.propose(7)
    with pytest.raises(ValueError, match="ambiguous"):
        Inventory.build(inventory.targets, calls + [calls[0]], prices)
    with pytest.raises(ValueError, match="unaligned"):
        Inventory.build(inventory.targets, calls[:-1], prices)
    with pytest.raises(ValueError, match="ordering"):
        Router(P, inventory, prices, {"x": 0}, Mode())


def test_best_effort_solver_does_not_discard_other_obligations():
    prices = Prices(lambda *args: 1)
    inventory, rank = menu("ab", prices)
    for contract in (
        replace(P.contract, coverage="direct_full"),
        replace(P.contract, risk="protected"),
        replace(P.contract, query=replace(P.query, epsilon_ref=1)),
    ):
        with pytest.raises(UnsupportedContract):
            Router(compile_contract(contract), inventory, prices, rank, Mode())
