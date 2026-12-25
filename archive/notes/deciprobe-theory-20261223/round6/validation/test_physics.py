"""Independent witnesses for recourse, mixed-length net gains and repricing."""

from dataclasses import replace
from itertools import pairwise, product
from random import Random

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.applicability.cover import Completion, funded
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.operators.board import Board
from round6.operators.verify import coalesce, followup
from round6.optimizer.frontier import choose
from round6.runtime.ledger import NS, Ledger, debit
from round6.runtime.session import Session
from round6.validation.test_mixed_groups import _margins, _stats
from system.v2.contract import Budgets, QueryContract


class Odd:
    """Neither individual nor total price is monotone in width."""

    version = "odd-v1"

    def __init__(self, seed):
        rnd = Random(seed)
        self.costs = [rnd.randint(1, 20) for _ in range(65)]

    def call_cost(self, tier, kind, tokens, wave_size=32):
        return self.costs[wave_size] * ((tokens % 5) + 1) / 2


def test_ordered_coalescing_against_all_cuts():
    cfg = Controls(tiers=TIERS[-1:], groups=("S2",), widths=(1, 2, 3, 8))
    job = Job(Requirements(QueryContract()), cfg)
    for seed in range(8):
        b, cat, c = make_domain(12, prices=Odd(seed))
        b = replace(
            b, actions=tuple(replace(a, tokens=a.tokens + i // 4) for i, a in enumerate(b.actions))
        )
        board = Board(job, b, cat, c)
        book = Ledger(job)
        legs = [followup(board, book, a) for a in board.groups]
        book.hold = sum(x.reserve for x in legs)
        for pattern in product((0, 1, 2), repeat=3):
            rows = [
                ((), x.direct[i : i + 1], x.direct)[way]
                for i, (x, way) in enumerate(zip(legs, pattern, strict=True))
            ]
            chunks = coalesce(board, book, rows)
            seq = tuple(a for row in rows for a in row)
            assert seq == tuple(a for row in chunks for a in row)
            boundaries = set()
            n = 0
            for row in rows:
                if row:
                    boundaries.add((n, n + len(row)))
                n += len(row)

            def price(i, j, c=c, seq=seq):
                return sum(debit(c.call(a, j - i)) for a in seq[i:j])

            # Enumerate all cut sets, including the special original cuts.
            fees = []
            for marks in product((0, 1), repeat=max(0, n - 1)):
                cuts = [0, *[i + 1 for i, bit in enumerate(marks) if bit], n] if n else [0]
                edges = list(pairwise(cuts))
                if all(j - i in cfg.widths or (i, j) in boundaries for i, j in edges):
                    fees.append((sum(price(i, j) for i, j in edges), len(edges)))
            assert (sum(book.reserve(board.prices(row)) for row in chunks), len(chunks)) == min(
                fees
            )
            assert min(fees)[0] <= book.hold


def test_singleton_can_be_dearer_than_full_and_credit_negative():
    s = Odd(1)
    s.costs = [20] * 65
    s.costs[4] = 2
    b, cat, c = make_domain(4, prices=s)
    cfg = Controls(tiers=TIERS[-1:], groups=("S2",), widths=(1, 4))
    q = QueryContract(budgets=Budgets(exec=5, tune=99))
    job = Job(Requirements(q, "reference"), cfg, Guarantees(TIERS))
    board = Board(job, b, cat, c)
    book = Ledger(job)
    rec = followup(board, book, board.groups[0])
    assert rec.reserve == 10 * NS and rec.full_cost == 4
    backup = Completion(board, book)
    delta, _ = backup.preview(board.ids[:1])
    assert delta == -26 * NS and backup.total == 4 * NS
    assert not funded(book, "tune", 10 * NS, backup.total - delta)


def test_joint_net_is_used_in_the_router():
    # Same aggregate evidence. Every compatible length-four law buys one
    # positive for every 4 s of fallback. Independent extrema lose this fact.
    b, cat, costs = make_domain(4)
    ref = TIERS[-1]
    stats = _stats(_margins([(4, 1, 2, 1), (4, 1, 2, 1), (2, 1, 0, 0), (4, 1, 0, 0)]), 4, "S1")
    cat.structures["S1", ref, 4] = stats
    cat.version = cat.digest()
    b = replace(
        b,
        actions=tuple(
            replace(a, cost=1.0) if a.kind == "S0" else replace(a, cost=0.1) for a in b.actions
        ),
    )
    costs = replace(costs, mode="static")
    cfg = Controls(tiers=(ref,), groups=("S1",), price=0.2)
    job = Job(Requirements(QueryContract(l_fn=0)), cfg)
    s = Session(job, b, cat, costs, Endpoint(costs, response(2)))
    pl = s.planner
    pl.bind()
    gate = s.board.groups[0]
    offer = pl._gate((gate,), [followup(s.board, s.book, gate)], "all")
    assert offer.gain - cfg.price * offer.cost < 0
    assert offer.net(cfg.price) == pytest.approx(2 / 15 - 0.02)
    assert choose([offer], job, 100 * NS, 0)[0] is offer
    assert choose([replace(offer, joint=None)], job, 100 * NS, 0)[0] is None


def test_completion_can_mix_batch_widths_even_when_no_constant_width_fits():
    # Nominal widths 1,2,3 with N=7. 3+2+2 wins over 3+3+1 and 2+2+2+1.
    s = Odd(2)
    s.costs[1:4] = [16, 2, 2]
    b, cat, c = make_domain(7, prices=s)
    cfg = Controls(tiers=TIERS[-1:], groups=(), widths=(1, 2, 3), completion_only=True)
    q = QueryContract(budgets=Budgets(exec=7))
    j = Job(Requirements(q, "reference"), cfg, Guarantees(TIERS))
    s = Session(j, b, cat, c, Endpoint(c, response(11)))
    assert s.backup.total == 7 * NS and s.issue is None
    d = s.run()
    assert d.valid and sorted(len(w["keys"]) for w in d.waves) == [2, 2, 3]
