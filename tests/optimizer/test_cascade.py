"""Independent integer / fractional optima and pathwise funding for conditional offers."""

import random
from dataclasses import replace
from fractions import Fraction
from itertools import combinations, product

import pytest

from system.physical.allocation import Offer, allocate
from system.physical.cascade import Band, Choice, Frontier, benefit, reserve_reviews, risk_band
from system.physical.stages import Stages, complete
from system.physical.waves import Prices

from .test_allocation import fractional_oracle, group, point
from .test_contract_slice import problem

REF = "tdec_9b"
WIDE = Band("wide", 0.1, 0.9)
NARROW = Band("narrow", 0.25, 0.6)


def option(a, gain, cost, loss, band=None):
    check = tuple((point(c), 0.5) for c in a.members) if a.kind != "S0" else ()
    if not band:
        return Choice(Offer(a, gain, cost, check, loss))
    refs = tuple(point(c, REF) for c in a.members)
    return Choice(Offer(a, gain, cost - 0.5, check, loss), band, refs, (0.25,) * len(refs), 0.5)


def test_four_results_are_specific_to_the_uncapped_menu():
    fees = Prices(lambda t, *_: 2 if t == "lo" else 4)
    menu = [option(point("x"), 1, 2, 3), option(point("x"), 3, 3, 1, WIDE)]
    frontier = Frontier(problem(eps=1), "x", menu, fees)
    q = frontier.quote()
    assert q.bound == 3 and q.hold == 6
    assert q.status(2.99) == "budget_infeasible_in_menu"
    assert q.status(3) == "reserve_unresolved"
    assert q.status(5.99) == "reserve_unresolved"
    assert q.status(6) == "estimated_feasible"
    assert frontier.quote(guard=0.01).status(100) == "loss_infeasible_in_menu"
    with pytest.raises(ValueError, match="duplicate"):
        Frontier(problem(), "x", menu + menu[:1], fees)
    with pytest.raises(ValueError, match="matching"):
        replace(menu[1], high=(point("other", REF),))
    with pytest.raises(ValueError, match="matching"):
        replace(option(group(), 1, 2, 1, WIDE), trigger=(0.75, 0.0))


def test_cascade_and_whole_group_hulls_vs_all_assignments():
    rng = random.Random(551242)
    tariffs = Prices(lambda *_: 12.0)
    for _ in range(12):
        opts, whole, optional = [], {(0, 0)}, []
        for ids in (("x", "y"), ("a", "b")):
            rows = []
            for c in ids:
                opts_c = [
                    option(point(c), rng.randint(0, 8), rng.randint(1, 9), rng.randint(0, 8), band)
                    for band in (None, NARROW, WIDE)
                ]
                rows.append(opts_c)
                opts.extend(opts_c)
            grouped = [
                option(group(ids), rng.randint(0, 14), rng.randint(1, 10), rng.randint(0, 12), b)
                for b in (None, WIDE)
            ]
            opts.extend(grouped)
            mandatory = {(x.cost + y.cost, x.loss + y.loss) for x, y in product(*rows)}
            mandatory.update((x.cost, x.loss) for x in grouped)
            whole = {(a + b, c + d) for a, c in whole for b, d in mandatory}
            partial = [[(0, 0)] + [(o.cost, o.gain) for o in row] for row in rows]
            optional.append(
                [(int(x + y), a + b) for (x, a), (y, b) in product(*partial)]
                + [(int(o.cost), o.gain) for o in grouped]
            )
        whole = sorted({(int(c), l) for c, l in whole}, key=lambda a: a[1])
        for eps in (0, 4, 10, 18, 32):
            pt = Frontier(problem(eps=eps), "xyab", opts, tariffs).quote()
            valid = [c for c, l in whole if l <= eps]
            if not valid:
                assert pt.status(500) == "loss_infeasible_in_menu"
                continue
            optimum = min(valid)
            fractional = min(
                [Fraction(optimum)]
                + [
                    Fraction(c * (v - eps) + d * (eps - u), v - u)
                    for (c, u), (d, v) in combinations(whole, 2)
                    if u < eps < v
                ]
            )
            assert Fraction(pt.bound) <= fractional
            assert pt.bound == pytest.approx(float(fractional))
            assert (pt.estimate, pt.loss) in whole and pt.estimate >= optimum
            assert sorted(c for x in pt.roster for c in x.action.members) == sorted("xyab")
            for cap in (0, 4, 12, 20, 50, 150):
                result = pt.status(cap)
                if result == "budget_infeasible_in_menu":
                    assert cap < optimum
                if result == "estimated_feasible":
                    assert pt.hold <= cap and pt.loss <= eps
        for cap in (1, 5, 13, 22):
            assert allocate(opts, cap).relaxed_gain == pytest.approx(
                float(fractional_oracle(optional, cap))
            )


def test_top_m_envelope_covers_every_trigger_subset_and_every_batch_cut():
    prices = Prices(lambda t, k, n, w: (n + 5 if w == 3 else n) if t == REF else 1)
    for n in range(1, 7):
        refs = [replace(point(str(i), REF), tokens=i + 1) for i in range(n)]
        for m in range(n + 1):
            biggest = sum(range(n - m + 6, n + 6))
            budget = n + biggest
            pool = reserve_reviews(budget, [1] * n, refs, prices)
            assert (pool.limit, pool.total) == (m, budget)
            assert reserve_reviews(budget + 100, [1] * n, refs, prices, maximum=m) == pool
            for k in range(m + 1):
                for subset in combinations(refs, k):
                    for bits in product((False, True), repeat=max(0, k - 1)):
                        start = 0
                        cost = n
                        for end, cut in enumerate((*bits, True), 1):
                            if cut:
                                cost += sum(prices(a, end - start) for a in subset[start:end])
                                start = end
                        assert cost <= budget
    assert reserve_reviews(0, [1], refs, prices) is None
    with pytest.raises(ValueError):
        reserve_reviews(5, [1], refs[:1] * 2, prices)


def test_multiple_groups_share_one_cap_and_closed_members_cannot_trigger():
    fees = Prices(lambda *_: 1)
    offers = [option(group(ids), 1, 2, 0, WIDE) for ids in (("x", "y"), ("a", "b"))]
    p = problem(eps=0, cap=7)
    assert complete(p, offers, fees, capped=False) is None
    plan = complete(p, offers, fees, capped=True)
    assert (plan.funding.head, plan.funding.high, plan.funding.limit) == (6, 1, 1)
    assert not offers[0].legal(problem(coverage="direct_full"))
    for flags in product((None, 0.05, 0.32, 0.6), repeat=4):
        seen = dict(zip("xyab", flags, strict=True))
        rank = {c: i for i, c in enumerate(seen)}
        queue = Stages(p, plan, fees, rank)
        first = queue.next(7, lambda *_: pytest.fail("unpaid lookup"))
        assert first.hold == 7 and first.reserve == 6
        left = 7 - 2 - sum(x is not None for x in flags)
        review = queue.next(left, lambda c, t, scores=seen: scores[c])
        eligible = [c for c, x in seen.items() if x is not None and 0.1 <= x < 0.9]
        if eligible:
            best = min(eligible, key=lambda c: (-min(2 * seen[c], 1 - seen[c]), c))
            assert review.purpose == "upgrade" and review.calls == (point(best, REF),)
            assert queue.dropped == len(eligible) - 1
        else:
            assert review is None
        assert (
            queue.next(left, lambda *_: pytest.fail("review cannot generate evidence for itself"))
            is None
        )
    with pytest.raises(ValueError, match="funding"):
        Stages(p, replace(plan, funding=replace(plan.funding, high=0)), fees, rank)


def test_evidence_rule_changes_review_threshold_and_avoids_zero_fp_trap():
    any_direct = problem("best_effort", None)
    strict = replace(any_direct, contract=replace(any_direct.contract, evidence="reference_only"))
    assert risk_band(any_direct, 0.5).accepts(0.3)
    assert not risk_band(strict, 0.5).accepts(0.3)
    assert risk_band(strict, 0.5).accepts(1.0)
    assert benefit(any_direct, 0.99) < benefit(strict, 0.99)
    assert not risk_band(problem(l_fp=0), 0.25).accepts(0)
    with pytest.raises(ValueError):
        risk_band(any_direct, 1.01)
