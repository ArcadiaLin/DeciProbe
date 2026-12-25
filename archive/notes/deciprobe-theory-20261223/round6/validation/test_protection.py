from fractions import Fraction as F
from itertools import product
from math import comb

import pytest

from round6.contracts.quality import bounds, counts, hyper_upper
from round6.contracts.query import Job, Requirements
from round6.runtime.ledger import NS, Ledger
from system.v2.contract import Budgets, Pool, QueryContract


def test_all_completions():
    ids = tuple("abcd")
    for state in product((0, 1, None), repeat=4):
        known = {c: v for c, v in zip(ids, state) if v is not None}
        laws = [
            dict(zip(ids, row))
            for row in product((0, 1), repeat=4)
            if all(row[ids.index(i)] == y for i, y in known.items())
        ]
        for k in (0, 1, 3, None):
            q = QueryContract(limit=k, r_tp=2, l_fp=5, l_fn=3)
            for size in range(int(min(q.K, 4)) + 1):
                r = ids[:size]
                cert = bounds(q, counts(ids, r, known))
                scores = []
                for law in laws:
                    m = min(q.K, sum(law.values()))
                    hits = sum(law[i] for i in r)
                    u = 2 * hits - 5 * (size - hits) - 3 * (m - hits)
                    scores.append((u, u - 2 * m))
                for key, values in zip(("utility", "paired"), zip(*scores)):
                    assert cert[key] == (min(values), max(values))


def test_finite_population_coverage():
    for n in range(14):
        for draws in range(n + 1):
            for delta in (F(1, 20), F(1, 3)):
                limits = [hyper_upper(n, draws, h, delta) for h in range(draws + 1)]
                for k in range(n + 1):
                    failures = sum(
                        comb(k, h) * comb(n - k, draws - h)
                        for h in range(draws + 1)
                        if limits[h] < k
                    )
                    assert failures <= delta * comb(n, draws)


def test_hold_and_pool():
    budgets = Budgets(exec=5, audit=3, pools=(Pool("local", ("exec", "audit"), 6),))
    ledger = Ledger(Job(Requirements(QueryContract(budgets=budgets))))
    ledger.start("exec", NS, 4 * NS)
    assert ledger.settle(NS)
    with pytest.raises(ValueError):
        ledger.start("audit", NS)
    ledger.start("exec", 3 * NS, draw=True)
    assert ledger.settle(3 * NS)
    ledger.clear()
    assert ledger.room("audit") == 2 * NS
    with pytest.raises(ValueError):
        ledger.start("audit", 2 * NS + 1)
    ledger.start("audit", 2 * NS)
    assert not ledger.settle(2 * NS + 1)
    assert ledger.room("exec") == -1


def test_decimal_floor_tie_is_a_real_tie():
    # Exact decimal user weights. Binary 0.1+0.2 is slightly larger than 0.3.
    from round6.contracts.quality import Counts, meets
    from round6.runtime.finish import reference_need

    q = QueryContract(r_tp=0.1, l_fn=0.2, epsilon_ref=0.3)
    cert = bounds(q, Counts(1, 0, 0, 0, 0, 0))
    assert cert["paired"] == (-0.3, 0) and meets(q, cert)
    assert reference_need(q, 1) == 0
    assert (
        reference_need(QueryContract(r_tp=0.1, l_fn=0.2, epsilon_ref=0.29999999999999993), 1) == 1
    )
