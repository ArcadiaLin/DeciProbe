"""Small synthetic dispatch regressions for priced coverage, hard floors and quote caps."""

from copy import deepcopy
from itertools import product

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.optimizer.floor_value import barred_unknowns
from round6.runtime.check import check
from round6.runtime.session import run
from system.v2.contract import Budgets, QueryContract

LOW, _, MID, REF = TIERS


def _execute(n, job, y=1):
    public, cat, costs = make_domain(n, groups=False)

    def answer(a):
        if a.tier == REF:
            return float(y)
        return float(cat.signal[a.tier][y][-1 if y else 0])

    backend = Endpoint(costs, answer)
    result = run(job, public, cat, costs, backend)
    check(job, public, cat, costs, result)
    assert result.valid
    requests = {a.key: a for a in public.actions}
    calls = tuple(requests[key] for wave in backend.log for key in wave)
    return result, calls


@pytest.mark.parametrize("y", [0, 1])
@pytest.mark.parametrize(
    ("coverage", "price", "expected"),
    [("direct", 0.07, REF), ("direct", 0.08, LOW), ("best", 0.07, None)],
)
def test_price_compares_against_the_mandatory_completion(coverage, price, expected, y):
    # Reference eligibility. The only legal full-coverage choices have values
    # 0.5 - 8*price and 0 - 1.6*price. They cross at 0.078125.
    q = QueryContract(limit=1, utility_floor=-1, budgets=Budgets(exec=8))
    rule = Requirements(q, coverage=coverage, eligibility="reference")
    cfg = Controls(tiers=(LOW, REF), widths=(1,), groups=(), price=price, detail=True)
    result, calls = _execute(1, Job(rule, cfg, Guarantees((LOW, REF))), y)
    assert tuple(a.tier for a in calls) == (() if expected is None else (expected,))
    assert result.cost == {None: 0, LOW: 1.6, REF: 8}[expected]
    assert result.returned == (("i000000",) if y and expected == REF else ())


@pytest.mark.parametrize("n,price", [(2, 0.03), (3, None)])
@pytest.mark.parametrize("y", [0, 1])
def test_one_extra_nanosecond_cannot_make_a_dead_end_profitable(n, price, y):
    # With K=1 and at least two unknowns, the worst utility of any one
    # optional admission is -2. A 4B call consumes the only chance to buy 9B.
    cfg = Controls(tiers=(MID, REF), widths=(1,), groups=(), price=price, detail=True)
    for budget in (8.959999999, 8.96):
        q = QueryContract(limit=1, utility_floor=-1, budgets=Budgets(exec=budget))
        result, calls = _execute(n, Job(Requirements(q), cfg), y)
        assert tuple(a.tier for a in calls) == (REF,)
        assert result.cost == 8
        assert result.returned == (calls[0].members if y else ())


def test_no_reference_can_be_bought_and_every_nonempty_prefix_fails():
    # There is room for two 0.8B waves. No future reference can change the
    # known counts, and a false positive would breach the zero floor.
    q = QueryContract(limit=1, l_fn=0, utility_floor=0, budgets=Budgets(exec=3.2))
    cfg = Controls(tiers=(LOW,), widths=(1,), groups=(), price=0.01)
    result, calls = _execute(2, Job(Requirements(q), cfg))
    assert not calls and not result.returned and result.cost == 0


def test_a_failed_first_prefix_does_not_exclude_a_longer_feasible_prefix():
    # h(0), h(1), h(2) = -6, -7, -5. Two simultaneous admissions pass.
    q = QueryContract(limit=2, l_fn=3, utility_floor=-6, budgets=Budgets(exec=3.2))
    cfg = Controls(tiers=(LOW,), widths=(1, 2), groups=(), price=0.01)
    result, calls = _execute(3, Job(Requirements(q), cfg))
    assert len(calls) == 2 and len(result.returned) == 2
    assert result.cost == 2.6


@pytest.mark.parametrize("upgrades", [True, False])
def test_empty_upgrade_queue_costs_no_quote_at_exact_cap(upgrades):
    q = QueryContract(limit=1, utility_floor=-1, budgets=Budgets(exec=8))
    cfg = Controls(
        tiers=(REF,), groups=(), widths=(1,), price=0.01, max_quotes=1, upgrades=upgrades
    )
    rule = Requirements(q, eligibility="reference")
    result, calls = _execute(1, Job(rule, cfg))
    assert tuple(a.tier for a in calls) == (REF,)
    assert result.returned == ("i000000",) and result.cost == 8


def test_incomplete_search_still_falls_back_when_another_quote_is_needed():
    q = QueryContract(limit=1, budgets=Budgets(exec=8))
    cfg = Controls(tiers=(MID, REF), groups=(), widths=(1,), price=0.01, max_quotes=1)
    result, calls = _execute(1, Job(Requirements(q), cfg))
    assert result.status == "PLANNING_QUOTES"
    assert not calls and not result.returned and result.cost == 0


def test_barred_unknowns_matches_all_completions_and_lengths():
    checked = 0
    for n in range(1, 6):
        for p in range(n + 1):
            for u in range(n - p + 1):
                for k, h, f, paired, tolerance in product(
                    (0, 1, 2, None), (0, 1, 3), (0, 1, 5), (False, True), (0, 1, 3)
                ):
                    q = QueryContract(
                        limit=k,
                        l_fn=h,
                        l_fp=f,
                        epsilon_ref=tolerance if paired else None,
                        utility_floor=None if paired else -tolerance,
                    )
                    quota = n if k is None else min(k, n)
                    keep = min(quota, p)
                    ok = []
                    for length in range(min(quota - keep, u) + 1):

                        def realized(
                            bits,
                            length=length,
                            h=h,
                            f=f,
                            paired=paired,
                            keep=keep,
                            p=p,
                            quota=quota,
                        ):
                            tp = keep + sum(bits[:length])
                            fp = length - sum(bits[:length])
                            total = min(quota, p + sum(bits))
                            utility = tp - f * fp - h * (total - tp)
                            return utility - (total if paired else 0)

                        ok.append(min(map(realized, product((0, 1), repeat=u))) >= -tolerance)
                    assert barred_unknowns(q, n, p, u) == (ok[0] and not any(ok[1:]))
                    checked += 1
    assert checked == 55 * 4 * 3 * 3 * 2 * 3


def test_nominal_credit_intervals_include_the_funded_completion():
    q = QueryContract(limit=1, utility_floor=-1, budgets=Budgets(exec=8))
    cfg = Controls(tiers=(LOW, REF), widths=(1,), groups=(), price=0.07, detail=True)
    d, _ = _execute(
        1, Job(Requirements(q, "direct", eligibility="reference"), cfg, Guarantees((LOW, REF)))
    )
    route = d.routes[0]
    w = route["winner"]
    assert w["net"] == pytest.approx(-0.06)
    assert w["objective"] == "priced_completion"
    assert w["objective_value"] == pytest.approx(0.052)
    intervals = route["affine_price_intervals"]
    assert intervals["complete"][0] == intervals[w["name"]][1]
    assert intervals["complete"][1] is None
    assert "stop" not in intervals


def test_declared_diagnostics_and_second_place_must_be_consistent():
    b, cat, costs = make_domain(4, groups=False)
    cfg = Controls(widths=(1,), groups=(), detail=True, price=0)
    j = Job(Requirements(QueryContract(budgets=Budgets(exec=8))), cfg)
    r = run(j, b, cat, costs, Endpoint(costs, lambda a: 1))
    check(j, b, cat, costs, r)
    for role, field, value in (
        ("winner", "capacity", 1000000),
        ("winner", "pi", 1.5),
        ("runner_up", "expected_s", -1),
        ("runner_up", "net", -200),
        ("menu", "per_second", -1000),
    ):
        bad = deepcopy(r)
        target = bad.routes[0][role]
        if role == "menu":
            target = target[-1]
        if field == "pi":
            target = target["facts"]
        target[field] = value
        with pytest.raises(ValueError):
            check(j, b, cat, costs, bad)
