"""Exhaust all joint outcomes and compute terminal utility without the slot index."""

from dataclasses import replace
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod

import pytest

from system.contract.compiler import Contract, compile_contract
from system.physical.quota import Slots, Trial, wave_gain

from .test_contract_slice import problem


def expected(incumbents, trials, k):
    value = 0
    for hits in product((0, 1), repeat=len(trials)):
        prob = prod(
            x.probability if b else 1 - x.probability for x, b in zip(trials, hits, strict=True)
        )
        world = incumbents.copy()
        for b, x in zip(hits, trials, strict=True):
            world[x.cid] = b * x.gain
        value += prob * sum(sorted(world.values(), reverse=True)[:k])
    return value - sum(sorted(incumbents.values(), reverse=True)[:k])


def test_joint_heterogeneous_truncated_offers_are_exact():
    for k in (0, 1, 2, 3, 6, None):
        for initial in ([], [Q(2), Q(1, 3)], [Q(3, 2), Q(1), Q(1), Q(0)]):
            ids = {f"x{i}": v for i, v in enumerate(initial)}
            for w in range(7):
                xs = [Trial(str(j), Q((j + 2) % 5, 4), Q(1 + (j * 3) % 4, 2)) for j in range(w)]
                target = expected(ids, xs, k)
                assert wave_gain(initial[:k], k, xs) == target
                assert wave_gain(initial[:k], k, list(reversed(xs))) == target
    with pytest.raises(ValueError, match="descending"):
        wave_gain([1, 2], 2, [Trial("a", 0.4, 1)])


@pytest.mark.parametrize("rule", ["any_direct", "reference_only"])
@pytest.mark.parametrize("fp", [1, 5])
def test_every_joint_review_set_and_new_scan_against_terminal_enumeration(rule, fp):
    for k in (0, 1, 2, 3, 4, None):
        q = problem("best_effort", None, limit=k, r_tp=1, l_fp=fp, l_fn=1).query
        p = compile_contract(Contract(q, evidence=rule))
        s = Slots(p)
        values = {"a": Q(1, 4), "b": Q(1, 3), "c": Q(4, 5), "d": Q(4, 5), "e": Q(9, 10)}
        for c, v in values.items():
            s.record(c, "lo", v)
        old = {
            c: max(0, (2 + fp) * v - fp) if rule == "any_direct" else 0 for c, v in values.items()
        }
        assert s.leaders() == p.admit(s.paid)
        assert s.mu == (sorted(old.values(), reverse=True)[k - 1] if k else 0)
        for b in range(1, len(values) + 1):
            for ids in combinations(values, b):
                wave = [Trial(c, values[c], 2) for c in ids]
                want = expected(old, wave, k)
                assert s.delta(wave) == want
                if b == 1:
                    assert s.review(ids[0]) == want
                wave.append(Trial("fresh", Q(2, 5), 2))
                assert s.delta(wave) == expected(old, wave, k)
        assert not s.safe_to_stop() or k == 0
        with pytest.raises(ValueError, match="distinct"):
            s.delta([Trial("a", Q(1, 4), 2)] * 2)


def test_first_full_is_not_a_certificate_and_bench_is_not_free():
    p = problem("best_effort", None, limit=1, r_tp=1, l_fp=1, l_fn=1)
    s = Slots(p)
    s.record("a", "lo", Q(2, 3))
    assert s.full and s.mu == 1 and s.review("a") == Q(1, 3)
    s.record("b", "lo", Q(1, 2))
    assert s.price_without("a") == Q(1, 2)
    assert s.review("a") == Q(1, 2) and s.review("b") == Q(1, 2)
    assert not s.safe_to_stop()
    s.record("a", s.ref, 0)
    assert s.leaders() == ("b",) and s.mu == Q(1, 2)
    s.record("c", s.ref, 1)
    assert s.leaders() == ("c",) and s.mu == 2 and s.review("b") == 0
    assert s.safe_to_stop() and not s.safe_to_stop(pending=True)
    with pytest.raises(ValueError):
        s.record("c", s.ref, 0)
    with pytest.raises(ValueError):
        s.review("c")
    with pytest.raises(ValueError):
        s.delta([Trial("b", Q(1, 3), 2)])
    assert Slots(p).delta([Trial("i", Q(1, 2), 2), Trial("j", Q(1, 2), 2)]) == Q(3, 2) < 2
    covered = Slots(replace(p, contract=replace(p.contract, coverage="direct_full")))
    covered.record("c", s.ref, 1)
    assert not covered.safe_to_stop()


def test_one_open_slot_in_a_large_index_and_top_k_plus_b_promotions():
    p = problem("best_effort", None, limit=3, r_tp=1, l_fp=1, l_fn=1)
    s = Slots(p)
    s.record("a", s.ref, 1)
    s.record("b", s.ref, 1)
    assert s.mu == 0 and s.delta([Trial(c, Q(1, 2), 2) for c in "xy"]) == Q(3, 2)
    for c in "xyz":
        s.record(c, "low", Q(1, 2))
    assert s.leaders() == ("a", "b", "x")
    assert s.window(["x", "y"]) == ((2, 2, Q(1, 2)), 0)
    s.record("x", s.ref, 0)
    s.record("y", s.ref, 0)
    assert s.leaders() == ("a", "b", "z")
    s.record("z", s.ref, 1)
    assert s.safe_to_stop()
