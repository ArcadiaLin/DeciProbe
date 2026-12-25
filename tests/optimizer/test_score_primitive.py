"""S4 counterexamples and exhaustive tail holds. No model or dataset dependency."""

from dataclasses import replace
from itertools import combinations, product

import pytest

from system.contract.compiler import Contract, UnsupportedContract, compile_contract
from system.contract.query import Budgets, QueryContract, ReferenceProtocol
from system.dm.records import ActionSpec, Observation
from system.execution.score_primitive import (
    CalibrationPair,
    Pair,
    ScoreClause,
    ScoreMap,
    ScoreSession,
    ScoreTerms,
    chunks,
    fit_score_map,
    pair_score,
    repair_curve,
    residual_hold,
    wave_bill,
)
from system.physical.batching import ordered_batches
from system.physical.waves import Prices
from system.statistics.fitting import fit_logistic

T = "tdec_0p8b"
Q = ScoreClause(
    "sentiment", "v1", ("left", "right"), ("negative", "positive"), "opposite", accept_composed=True
)
M = ScoreMap(Q, T, ReferenceProtocol(), "authorized-cal", 4, (1.0, 0.0), (1.0, 0.0), 0.1)
TERMS = ScoreTerms(0.1, 0.2, 0.2, width=2)


def s0(c, tokens=10):
    return ActionSpec(c, "S0", T, (c,), tokens, 1, fingerprint="direct/" + c)


def score(e):
    return ActionSpec("score/" + e, "S4", T, (), 10, 1, entity_key=e, fingerprint="entity/" + e)


def problem(budget=20, **kw):
    return compile_contract(
        Contract(QueryContract(op="join", budgets=Budgets(exec=budget), limit=1), **kw)
    )


def session(*, fail=(), bad=(), p=None, calibration=M):
    called = []

    def reader(batch):
        for a in batch:
            assert a.key not in called
            called.append(a.key)
        return tuple(
            Observation(
                a.key,
                (float("nan"), 0) if a.key in bad else ((1, 0) if a.entity_key == "a" else (0, 1)),
                error="lost" if a.key in fail else "",
            )
            for a in batch
        )

    return ScoreSession(p or problem(), Q, calibration, TERMS, Prices(lambda *_: 1), reader), called


def pairs(*names):
    return {n: Pair(n[0], n[1], s0(n)) for n in names}


SCORES = {e: score(e) for e in "abcd"}


def test_gt_same_opposite_and_unresolved_mass():
    a, b = (0.1, 0.2, 0.7), (0.3, 0.4, 0.3)
    assert pair_score(a, b) == pytest.approx(ordered(a, b))
    assert pair_score(a, b, "same") == pytest.approx(0.32)
    assert pair_score((0.2, 0.8), (0.8, 0.2), "opposite") == pytest.approx(0.68)
    assert pair_score(a, b, "opposite", polarity=(-1, 0, 1)) == pytest.approx(0.24)
    assert pair_score(a, b, "same", polarity=(-1, 0, 1)) == pytest.approx(0.24)
    assert pair_score((1, 0, 0), (0, 1, 0), "opposite", polarity=(-1, -1, 1)) == 0
    with pytest.raises(ValueError, match="polarity"):
        pair_score(a, b, "opposite")
    with pytest.raises(ValueError):
        pair_score((0.2, 0.3), (0.8, 0.2))
    with pytest.raises(ValueError):
        replace(Q, ordinal_scale=("x", "x"))


def test_same_tier_alignment_then_reference_calibration_is_scoped():
    rows = [
        CalibrationPair(f"{i}/{j}", (1 - i, i), (1 - j, j), 0.95 if i != j else 0.05, float(i != j))
        for i, j in product(range(2), repeat=2)
    ]

    def fit(subset, split="cal"):
        return fit_score_map(
            Q, T, M.reference, subset, split=split, provenance="A", fit_logistic=fit_logistic
        )

    cal = fit(rows)
    assert cal.count == 4 and cal.disagreement == 0
    assert cal.recover((1, 0), (0, 1)) > 0.95 and cal.recover((0, 1), (0, 1)) < 0.05
    with pytest.raises(PermissionError):
        fit(rows, "test")
    with pytest.raises(ValueError):
        fit(rows[:1])
    with pytest.raises(ValueError, match="stale"):
        session(calibration=replace(M, clause=replace(Q, protocol="other")))


def test_pay_each_entity_once_across_blocks_and_repair_failures_without_mutating_levels():
    book, calls = session(fail=("score/b",))
    hold = book.extend(pairs("ab", "ac"), SCORES, 1)
    assert hold.total == 4 and book.entities["a"] == (1, 0) and book.entities["b"] is None
    assert book.evidence["ac"][0] == "composed" and book.evidence["ab"][0] == "direct"
    assert book.quote(pairs("bc"), {}, 1).entity == 0
    book.extend(pairs("bc"), SCORES, 1)
    assert calls == ["score/a", "score/b", "score/c", "ab", "bc"]
    out = book.freeze({"ab", "bc", "ac"})
    assert out["complete"] and out["gpu_s"] == 5 and len(out["returned"]) == 1
    with pytest.raises(ValueError):
        book.extend(pairs("cd"), SCORES, 0)


def test_missing_invalid_and_bad_calibration_go_to_the_original_predicate():
    book, calls = session(bad=("score/a",), fail=("ad",))
    book.extend(pairs("ab", "ad", "bd"), {k: SCORES[k] for k in "ab"}, 2)
    assert book.unresolved == {"ad": "failed_s0", "bd": "missing"}
    assert calls == ["score/a", "score/b", "ab", "ad"]
    assert book.freeze({"ab", "ad", "bd"})["returned"] == ("ab",)
    book, calls = session(calibration=replace(M, disagreement=0.21))
    book.extend(pairs("ab", "cd"), SCORES, 1)
    assert calls == ["ab"] and book.unresolved == {"cd": "misaligned"}


def test_full_and_direct_obligations_and_atomic_preflight():
    book, calls = session(p=problem(budget=2))
    with pytest.raises(ValueError, match="hard cap"):
        book.extend(pairs("ab"), SCORES, 1)
    assert not calls and not book.book.holds
    book, calls = session(p=problem(coverage="logical_full"), fail=("score/a", "ab"))
    with pytest.raises(UnsupportedContract):
        book.extend(pairs("ab"), SCORES, 0)
    book.extend(pairs("ab"), SCORES, 1)
    assert not book.freeze(["ab"])["complete"]
    for p in (
        problem(evidence="reference_only"),
        problem(coverage="direct_full"),
        problem(risk="protected"),
    ):
        with pytest.raises(UnsupportedContract):
            session(p=p)
    with pytest.raises(UnsupportedContract):
        ScoreSession(problem(), replace(Q, accept_composed=False), M, TERMS, None, None)


def test_changed_entity_and_repeated_pairs_are_rejected():
    book, calls = session()
    book.extend(pairs("ab"), SCORES, 0)
    with pytest.raises(ValueError, match="repeated"):
        book.extend(pairs("ab"), SCORES, 0)
    with pytest.raises(ValueError, match="changed"):
        book.extend(pairs("ac"), dict(SCORES, a=replace(score("a"), fingerprint="new")), 0)
    assert calls == ["score/a", "score/b"]


def test_every_residual_subset_is_covered_under_nonmonotone_tariffs():
    direct = [s0(str(i), i) for i in range(1, 8)]
    prices = Prices(lambda _t, _k, t, w: (7 * t + 13 * w) % 19 + 1)
    for width in (1, 2, 3, 4, 6):
        for r in range(len(direct) + 1):
            bound = residual_hold(direct, r, prices, width)
            for k in range(r + 1):
                for chosen in combinations(direct, k):
                    cost = sum(wave_bill(b, prices) for b in chunks(chosen, width))
                    assert cost <= bound
                    assert ordered_batches(chosen, prices, float(bound)).count == k


def test_score_identity_is_immutable_and_not_a_pair_request():
    with pytest.raises(ValueError):
        replace(Q, ordinal_scale=["a", "b"])
    with pytest.raises(ValueError):
        replace(M, pair_ab=[1, 0])
    book, calls = session()
    aliased = dict(SCORES, a=replace(score("a"), members=("ab",)))
    with pytest.raises(ValueError, match="request"):
        book.extend(pairs("ab"), aliased, 1)
    assert not calls and not book.book.holds


def test_malformed_score_is_billed_once_and_repaired_as_unresolved():
    def reader(batch):
        return tuple(Observation(a.key, ("bad", 1) if a.kind == "S4" else (0, 1)) for a in batch)

    s = ScoreSession(problem(), Q, M, TERMS, Prices(lambda *_: 1), reader)
    s.extend(pairs("ab", "ac"), SCORES, 1)
    assert s.entities == dict.fromkeys("abc")
    result = s.freeze(("ab", "ac"))
    assert result["unresolved"] == {"ac": "missing"}
    assert result["returned"] == ("ab",) and result["gpu_s"] == 4


def test_repair_curve_bounds_all_subsets_and_exhibits_the_expensive_one():
    direct = [s0(str(i), i) for i in range(1, 8)]
    prices = Prices(lambda _t, _k, n, w: (3 * n + 5 * w) % 13 + 1)
    curve = repair_curve(direct, prices)
    for k in range(len(direct) + 1):
        costs = {
            frozenset(a.key for a in block): ordered_batches(block, prices, 1e6).cost
            for block in combinations(direct, k)
        }
        witness = frozenset(curve.expensive_first[:k])
        assert curve.best_lower[k] <= min(costs.values())
        assert curve.worst_lower[k] <= costs[witness] <= max(costs.values())
        assert max(costs.values()) <= curve.upper[k] <= curve.hold(k)
    with pytest.raises(ValueError):
        curve.hold(len(direct) + 1)
    with pytest.raises(ValueError):
        repair_curve(direct + direct, prices)
    linear = repair_curve(direct, Prices(lambda *_: 1))
    assert linear.compare(3, 7) == {
        "guaranteed_through": 3,
        "counterexample_count": 4,
        "no_saving_from": 4,
    }
    assert linear.compare(3, 3)["guaranteed_through"] is None
    assert linear.compare(0, 8)["counterexample_count"] is None
    assert linear.compare(0, 8)["no_saving_from"] is None


def test_before_rejection_tighten_for_every_count_including_the_costlier_shorter_wave():
    block = pairs("ab", "ac", "bc")
    direct = [p.direct for p in block.values()]
    prices = Prices(lambda t, k, n, w: 1 if k == "S4" or w >= 3 else 2)
    assert residual_hold(direct, 3, prices, TERMS.width) == 6
    curve = repair_curve(direct, prices)
    assert curve.upper == (0, 2, 4, 3) and curve.hold(3) == 4
    calls = []

    def read(batch):
        calls.extend(a.key for a in batch)
        return tuple(Observation(a.key, (0, 1), invalid=a.kind == "S4") for a in batch)

    def deploy(limit):
        return ScoreSession(problem(limit, coverage="logical_full"), Q, M, TERMS, prices, read)

    with pytest.raises(ValueError, match="hard cap"):
        deploy(6).extend(block, SCORES, 3)
    assert not calls
    s = deploy(7)
    assert s.extend(block, SCORES, 3).total == 7
    result = s.freeze(block)
    assert result["gpu_s"] == 6 and result["complete"] and len(calls) == 6


def ordered(left, right):
    """Independent ordered-pair oracle."""
    return sum(p * q for a, p in enumerate(left) for b, q in enumerate(right) if a > b)
