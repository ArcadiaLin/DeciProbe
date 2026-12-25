"""Prior-independent routes and sharp deterministic obstruction examples."""

from dataclasses import asdict, replace
from fractions import Fraction
from itertools import product

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.optimizer.universal import certify
from round6.runtime.check import check
from round6.runtime.session import run
from system.v2.catalog import Catalog
from system.v2.contract import Budgets, QueryContract


def test_common_maximizer_without_a_trained_catalog():
    b, _, costs = make_domain(4)
    for k, level in product((0, 1, 2, None), ("best", "direct", "reference")):
        q = QueryContract(limit=k, budgets=Budgets(exec=32))
        j = Job(Requirements(q, level), Controls(widths=(1,)), Guarantees(TIERS[-1:]))
        cat = Catalog.cold_start(TIERS, asdict(q.reference), task="synthetic")
        # A placeholder in the upstream format must never price a decision.
        cat.selectivity_prior = None
        cat.version = cat.digest()
        c = certify(j, b, cat, costs)
        assert c.status == "A2_COMMON_UTILITY_MAXIMUM"
        for bits in product((0, 1), repeat=4):
            y = dict(zip([x.candidate_id for x in b.candidates], bits, strict=True))

            def answer(a, y=y):
                assert a.kind == "S0" and a.tier == TIERS[-1]
                return y[a.members[0]]

            endpoint = Endpoint(costs, answer)
            d = run(c.compiled, b, cat, costs, endpoint)
            check(c.compiled, b, cat, costs, d)
            assert d.valid and d.frozen.quality["paired"] == (0, 0)
            assert len(d.returned) == min(sum(bits), q.K)
            assert all(y[i] for i in d.returned)
            assert not d.routes and d.stats["quotes"] == 0
            if k == 1 and level == "best" and bits[0]:
                assert len(endpoint.used) == 1
        with pytest.raises(ValueError, match="cold start"):
            run(j, b, cat, costs, Endpoint(costs, lambda a: 1))


def test_absence_of_a_witness_and_nonidentification_are_distinct():
    b, cat, cost = make_domain(4)
    q = QueryContract(limit=1, budgets=Budgets(exec=16))
    j = Job(Requirements(q), Controls(widths=(1,)), Guarantees(TIERS[-1:]))
    assert certify(j, b, cat, cost).status == "NO_CERTIFICATE"
    d = certify(j, b, cat, cost, unrestricted=True)
    assert d.status == "B1_NO_COMMON_POLICY" and d.compiled is None
    assert d.obstruction["reference_calls_at_most"] == 2
    assert Fraction(d.obstruction["randomized_regret_at_least"]) == Fraction(2, 3)
    j = replace(j, contract=replace(j.contract, eligibility="reference"))
    d = certify(j, b, cat, cost, unrestricted=True)
    assert d.obstruction["pure_regret_at_least"] == "2"
    assert d.obstruction["randomized_regret_at_least"] == "1"
    # Among zero and single-positive worlds, a random pair attains the bound.
    from itertools import combinations

    pairs = list(combinations(range(4), 2))
    losses = [sum(2 for p in pairs if i not in p) / len(pairs) for i in range(4)]
    assert max(losses) == 1
    assert (
        certify(replace(j, guarantees=Guarantees()), b, cat, cost, unrestricted=True).status
        == "NO_CERTIFICATE"
    )
    q = replace(q, utility_floor=1)
    assert (
        certify(replace(j, contract=Requirements(q)), b, cat, cost).status
        == "POSITIVE_FLOOR_NEEDS_LAW"
    )
    assert (
        certify(replace(j, contract=Requirements(q, goal="cost")), b, cat, cost).status
        == "OUT_OF_SCOPE"
    )
