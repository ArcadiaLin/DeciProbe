"""Independent finite checks for MODEL_CHOICE.md. Integer or exact rational only."""

from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import comb, prod

from experiments.v3_unified.model_report import aggregate, compare


def test_two_endpoint_test_for_strict_mixing_including_floor_and_leftover():
    # Utilities are in equal integer units. Exhaustive S0/skip actions by identity.
    def monotone(n):
        return [tuple(reversed(x)) for x in combinations_with_replacement(range(3), n)]

    cases = 0
    for n in range(1, 5):
        menus = list(product(range(3), repeat=n))
        for u, v in product(monotone(n), repeat=2):
            for d in (1, 2):
                # Compute each assignment just once, then maximize with each cap.
                plans = [
                    (
                        sum(t > 0 for t in ts),
                        sum(t == 2 for t in ts),
                        sum((u[i] if t else 0) + (v[i] if t == 2 else 0) for i, t in enumerate(ts)),
                    )
                    for ts in menus
                ]
                for b in range(n * (1 + d) + 1):
                    affordable = [(a, x, z) for a, x, z in plans if a + d * x <= b]
                    for m in range(min(b, n) + 1):
                        pure = max(z for a, x, z in affordable if a >= m and x in (0, a))
                        best = max(z for a, x, z in affordable if a >= m)
                        h = min(n, b // (1 + d))
                        x_max = min(h, (b - m) // d)

                        def low_count(x, b=b, n=n, d=d):
                            return min(n, b - d * x)

                        def step(x, u=u, v=v, low_count=low_count):
                            return v[x] - sum(u[low_count(x + 1) : low_count(x)])

                        deltas = [step(x) for x in range(x_max)]
                        assert deltas == sorted(deltas, reverse=True)
                        mixed = (
                            x_max > 0
                            and step(0) > 0
                            and (h < m or sum(u[h : low_count(h)]) > 0 or step(h - 1) < 0)
                        )
                        assert (best > pure) == mixed
                        assert best == sum(u[: min(n, b)]) + sum(max(d, 0) for d in deltas)
                        cases += 1
    # Two nonincreasing sequences over three values and two surcharge choices.
    # Summing min(b,n)+1 legal floors over b and both d gives 2(n+1)(2n+1).
    assert (
        cases == sum(comb(n + 2, 2) ** 2 * 2 * (n + 1) * (2 * n + 1) for n in range(1, 5)) == 27038
    )


def test_all_six_item_assignments_and_the_two_closed_breakpoints():
    rates = [Q(i, 100) for i in (90, 80, 40, 20, 15, 5)]
    left, right = Q(11, 18), Q(7, 8)
    choices = []
    for levels in product((0, 1, 3), repeat=len(rates)):
        if sum(levels) <= 6:
            choices.append(
                (
                    levels.count(3),
                    [p for p, t in zip(rates, levels, strict=True) if t == 1],
                    [p for p, t in zip(rates, levels, strict=True) if t == 3],
                )
            )
    for h in [left, right, Q(3, 4), Q(1, 2), Q(1), (left + Q(1, 2)) / 2, (Q(1) + right) / 2]:
        by_count = [Q(-1)] * 3
        for x, lows, highs in choices:
            by_count[x] = max(by_count[x], sum(lows) * Q(1, 2) + sum(highs) * h)
        assert by_count == [Q(5, 4), Q(7, 10) + Q(9, 10) * h, Q(17, 10) * h]
        assert (by_count[1] > max(by_count[0], by_count[2])) == (left < h < right)
        for c, m in product((2, 3, 4), (0, 3, 4, 6)):
            all_valid = []
            for levels in product((0, 1, c), repeat=len(rates)):
                if sum(levels) <= 6 and len(rates) - levels.count(0) >= m:
                    all_valid.append(
                        1
                        - prod(
                            1 - p * (h if t == c else Q(t, 2))
                            for p, t in zip(rates, levels, strict=True)
                        )
                    )
            by_head = [
                1
                - prod(
                    1 - p * (h if i < x else Q(1, 2))
                    for i, p in enumerate(rates[: 6 - (c - 1) * x])
                )
                for x in range(6 // c + 1)
                if 6 - (c - 1) * x >= m
            ]
            assert max(all_valid) == max(by_head)


def test_paid_signal_two_choices_and_outside_option():
    for z, law in product(
        product((-2, 0, 1), repeat=3), ((Q(1, 3),) * 3, (Q(0), Q(1, 4), Q(3, 4)))
    ):
        pos = sum(w * max(x, 0) for w, x in zip(law, z, strict=True))
        neg = sum(w * max(-x, 0) for w, x in zip(law, z, strict=True))
        freeze = max(Q(0), sum(w * x for w, x in zip(law, z, strict=True)))
        best = max(
            sum(w * t * x for w, t, x in zip(law, use, z, strict=True))
            for use in product((0, 1), repeat=3)
        )
        assert best - freeze == min(pos, neg)
        for outside in (Q(0), Q(1, 5), Q(1)):
            assert (best > outside) == (min(pos, neg) > outside - freeze)


def test_within_scope_loss_and_saving_do_not_turn_failures_into_savings():
    doc = {
        "status": "frozen",
        "ref_u": "2",
        "gold_u": "0",
        "ref_loss": "2",
        "ref_slots": "4",
        "count": "5",
        "supply": "3",
        "spent_ns": "500000000",
        "two": "True",
        "ref_norm": "0.5",
        "gold_norm": "0",
        "epsilon": "1",
    }
    a = aggregate([doc | {"seed": i} for i in range(20261211, 20261216)])
    assert a["within_loss"] == 0 and not a["met"]
    assert compare(a, None, True) == "sole_fail"
    b = a | {"cost": 1.0, "met": True}
    assert compare(a, b, True) == "base_only"
    assert compare(a | {"met": True}, b, True) == "win"
