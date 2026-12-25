"""T137. Check exact separable costs, actual pricing and protected credit independently."""

from dataclasses import replace
from itertools import combinations, product
from random import Random

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.applicability.assignment import assign
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.operators.board import Packet
from round6.runtime.check import check
from round6.runtime.ledger import NS
from round6.runtime.session import Session
from system.v2.contract import Budgets, QueryContract


def test_all_separable_assignments():
    rand = Random(123)
    for n in range(8):
        for _ in range(30):
            low = {i: rand.randrange(9) for i in range(n) if rand.randrange(4)}
            ref = {i: rand.randrange(9) for i in range(n) if rand.randrange(4)}
            d = {i: min(low.get(i, 10), ref.get(i, 10)) for i in set(low) | set(ref)}
            for c in range(n + 1):
                for r in range(c + 1):
                    cost = min(
                        (
                            sum(ref[i] for i in a) + sum(d[i] for i in b)
                            for a in combinations(ref, r)
                            for b in combinations(set(d) - set(a), c - r)
                        ),
                        default=None,
                    )
                    out = assign(d, ref, c, r)
                    if cost is None:
                        assert out is None
                        continue
                    fee, first, second = out
                    assert len(first) == r and len(set(first + second)) == c
                    assert fee == cost == sum(ref[i] for i in first) + sum(d[i] for i in second)
    with pytest.raises(ValueError):
        assign({1: 3}, {1: 2}, 1, 1)


def fixture(level="direct", *, cap=15.6, cfg=None):
    q = QueryContract(budgets=Budgets(exec=cap), epsilon_ref=4)
    return Job(
        Requirements(q, level, goal="cost"),
        cfg or Controls(completion_only=True),
        Guarantees((TIERS[0], TIERS[-1])),
    )


def test_two_of_four_reference_items_restore_a_funded_path_and_detect_tampering():
    b, cat, costs = make_domain(4)
    job = fixture()
    for ys in product((0, 1), repeat=4):
        # Vary every reference bit, including unpaid ones. The reference
        # decisions enter the executor only for the two requested ids.
        def answer(a, bits=ys):
            y = bits[int(a.members[0][1:])] if a.tier == TIERS[-1] else 1
            return y

        session = Session(job, b, cat, costs, Endpoint(costs, answer))
        result = session.run()
        assert result.valid and result.status == "FLOOR_MET"
        assert result.frozen.covered == 4 and len(result.frozen.known) == 2
        assert result.spent_ns["exec"] == 15_600_000_000
        assert result.frozen.quality["paired"][0] >= -4
        check(job, b, cat, costs, result)
    # Remove a required reference while preserving direct coverage.
    row, tail = result.stats["backup"]["initial"]
    result.stats["backup"]["initial"] = (
        (row[0], row[1].replace(TIERS[-1], TIERS[0])),
        tail,
    )
    with pytest.raises(ValueError, match="reference commitment"):
        check(job, b, cat, costs, result)
    for other in (fixture("reference"), fixture(cap=15.599999999)):
        r = Session(other, b, cat, costs, Endpoint(costs, response(1))).run()
        assert not r.valid and not r.waves
        check(other, b, cat, costs, r)


def test_credit_is_local_to_each_item_and_fallback_key():
    b, cat, costs = make_domain(4)
    job = fixture("logical", cap=64)
    session = Session(job, b, cat, costs, Endpoint(costs, response(2)))
    board, cert = session.board, session.backup
    strict = set(board.ids[:2])
    assert cert.protected == strict and cert.total == 15_600_000_000
    ref, low = (next(a for a in board.groups if a.tier == t) for t in (TIERS[-1], TIERS[0]))
    assert not cert.compatible(ref, board.fallback(ref))
    assert cert.compatible(low, board.fallback(low))
    low_packet = Packet((low,), "group")
    assert cert.credit(low_packet) == set(board.ids) - strict
    assert cert.reserve_after(low_packet) == 13 * NS
    assert cert.credit(Packet((board.point[TIERS[0], board.ids[0]],), "scan")) == set()


def test_mixed_controller_with_pilot_groups_and_early_stop():
    b, cat, costs = make_domain(8)
    for level, k, probe, seed in product(("direct", "logical"), (3, None), (0, 1), range(5)):
        job = fixture(level, cap=64, cfg=Controls(probe=probe, groups=("S1", "S2")))
        job = replace(job, contract=replace(job.contract, query=replace(job.q, limit=k)))
        result = Session(job, b, cat, costs, Endpoint(costs, response(seed))).run()
        assert result.valid and result.frozen.covered == 8
        assert result.frozen.quality["paired"][0] >= -4
        check(job, b, cat, costs, result)
