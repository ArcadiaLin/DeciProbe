"""Synthetic T139 tests. The model run never receives the certification seed."""

import json
from dataclasses import replace
from fractions import Fraction
from itertools import combinations, permutations
from random import Random

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain
from round6.contracts.quality import audit_bound, counts
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.operators.board import Board
from round6.optimizer.audit_price import estimate
from round6.optimizer.portfolio import Strategy, World, compare, dispatch
from round6.runtime.check import check
from round6.runtime.ledger import NS
from round6.runtime.session import run
from system.v2.contract import Budgets, Pool, QueryContract


def _job(budgets, *, draws=9, limit=None, widths=(1,), tiers=TIERS[-1:], minimum=None):
    q = QueryContract(budgets=budgets, limit=limit)
    requirements = Requirements(
        q,
        audit_n=draws,
        audit_delta=0.05,
        audit_seed=3,
        coverage="direct" if minimum else "best",
        minimum=minimum,
    )
    controls = Controls(tiers=tiers, widths=widths, groups=(), upgrades=False)
    return Job(requirements, controls, Guarantees(success=TIERS[-1:]))


def _quiet(job):
    return replace(
        job, contract=replace(job.contract, audit_n=0, audit_seed=None, audit_delta=None)
    )


def _native(job, source, answer=lambda a: 1):
    result = run(job, *source, Endpoint(source[-1], answer))
    check(job, *source, result)
    return result


def _plan(job, source, answer=lambda a: 1):
    quiet = _quiet(job)
    result = _native(quiet, source, answer)
    assert not result.spent_ns["audit"]
    quote = estimate(job, Board(job, *source), result)
    assert type(quote["expected_ns"]) is Fraction
    json.dumps(quote | {"expected_ns": str(quote["expected_ns"])}, allow_nan=False)
    return result, quote


class _Tariff:
    version = "audit-test-nonintegral-ns"

    @staticmethod
    def call_cost(tier, kind, tokens, wave_size=32):
        # The physical debit is 101 + tokens * width ns, per request.
        return (100 + tokens * wave_size + 0.1) / NS


def _tiny():
    b, cat, c = make_domain(4, groups=False, prices=_Tariff())
    lengths = dict(zip((x.candidate_id for x in b.candidates), (1, 2, 3, 5), strict=True))
    actions = tuple(replace(a, tokens=lengths[a.members[0]]) for a in b.actions)
    return replace(b, actions=actions), cat, c


def test_uniform_ordered_sample_with_tail_and_fractional_average(monkeypatch):
    source = _tiny()
    job = _job(Budgets(exec=0, audit=328 / NS), draws=3, limit=0, widths=(1, 2))

    def forbid_rng(*args, **kwargs):
        raise AssertionError("the model must not draw a certification sample")

    with monkeypatch.context() as m:
        m.setattr("round6.runtime.finish.Random", forbid_rng)
        frozen, price = _plan(job, source)
    assert price["status"] == "FUNDED"
    assert price["width_counts"] == ((1, 1), (2, 1))
    assert price["frame_n"] == 4 and price["n"] == 3
    assert price["reserve_ns"] == price["required_ns"] == 328
    # Select one reproducible seed for each distinct ordered assignment.
    # Each assignment contributes once regardless of seed multiplicity.
    representative = {}
    for seed in range(500):
        representative.setdefault(tuple(Random(seed).sample(range(4), 3)), seed)
    assert set(representative) == set(permutations(range(4), 3))
    realized = []
    for order, seed in representative.items():
        actual = replace(job, contract=replace(job.contract, audit_seed=seed))
        result = _native(actual, source)
        assert result.frozen == frozen.frozen and result.audit["status"] == "BOUND"
        assert estimate(actual, Board(actual, *source), frozen) == price
        charged = result.spent_ns["audit"]
        lengths = (1, 2, 3, 5)
        assert charged == 303 + sum(w * lengths[i] for w, i in zip((2, 2, 1), order, strict=True))
        realized.append(charged)
    assert price["expected_ns"] == Fraction(sum(realized), 24) == Fraction(1267, 4)
    assert max(realized) == 321 < price["required_ns"]
    # Runtime applies a conservative gate, even if every actual draw costs less.
    cut = _job(Budgets(exec=0, audit=327 / NS), draws=3, limit=0, widths=(1, 2))
    _, denied = _plan(cut, source)
    assert _native(cut, source).audit == {"status": "UNFUNDED", "required_ns": 328}
    assert denied["status"] == "UNFUNDED" and denied["required_ns"] == 328
    assert denied["expected_ns"] == denied["reserve_ns"] == denied["n"] == 0


@pytest.mark.parametrize("pool,admit", ((24, True), (23.999999999, False)))
def test_shared_pool_and_tuning_release(pool, admit):
    source = make_domain(3, groups=False)
    job = _job(
        Budgets(
            exec=6,
            tune=2,
            audit=16,
            pools=(Pool("all", ("tune", "exec", "audit"), pool),),
            release_unused_tune=True,
        )
    )
    frozen, price = _plan(job, source)
    actual = _native(job, source)
    assert frozen.frozen == actual.frozen and frozen.spent_ns["exec"] == 8 * NS
    assert price["frame_n"] == 2 and price["requested_n"] == 9
    assert price["room_ns"] == 16 * NS - int(not admit)
    assert price["required_ns"] == 16 * NS
    assert price["n"] == (2 if admit else 0)
    assert price["status"] == ("FUNDED" if admit else "UNFUNDED")
    assert actual.audit["status"] == ("BOUND" if admit else "UNFUNDED")
    assert price["expected_ns"] == actual.spent_ns["audit"] == (16 * NS if admit else 0)


@pytest.mark.parametrize(
    "job,status",
    (
        (_job(Budgets(exec=32, audit=16)), "EXACT"),
        (_job(Budgets(exec=0, audit=16), tiers=TIERS[:1], limit=0), "NO_SAMPLING_FRAME"),
        (_job(Budgets(exec=32, audit=16), minimum=4), "NOT_RUN"),
    ),
)
def test_no_charge_outcomes(job, status):
    source = make_domain(3, groups=False)
    frozen, price = _plan(job, source)
    actual = _native(job, source)
    assert frozen.frozen == actual.frozen
    assert price["status"] == actual.audit["status"] == status
    assert price["expected_ns"] == price["reserve_ns"] == actual.spent_ns["audit"] == 0
    assert actual.valid == (status != "NOT_RUN")


def test_reject_unidentified_fee_or_success_and_mismatched_runs():
    source = make_domain(3, groups=False)
    job = _job(Budgets(exec=8, audit=16))
    result, _ = _plan(job, source)
    for bad, message in (
        (_quiet(job), "positive audit"),
        (replace(job, guarantees=Guarantees()), "reference S0 success"),
        (replace(job, guarantees=Guarantees(TIERS[-1:], 1.1, "shock")), "tariff-replay"),
        (replace(job, controls=replace(job.controls, seed=99)), "differs"),
    ):
        with pytest.raises(ValueError, match=message):
            estimate(bad, Board(bad, *source), result)
    board = Board(job, *source)
    for forged in (
        _native(job, source),
        replace(result, spent_ns=result.spent_ns | {"audit": 1}),
        replace(result, frozen=replace(result.frozen, known=())),
        replace(result, stats=result.stats | {"pending": {"a": "b"}}),
        replace(result, stats=result.stats | {"unsettled": ("exec", 1, 0, False)}),
    ):
        with pytest.raises(ValueError):
            estimate(job, board, forged)


def test_pricing_by_the_certification_draw_breaks_confidence(monkeypatch):
    # Three equally useful policies, three different remaining frames. Shorter
    # requests happen to be negatives in this constructed physical population.
    b, cat, c = make_domain(11, groups=False)
    ids = tuple(x.candidate_id for x in b.candidates)
    truth = {i: int(j in (0, 5, 10)) for j, i in enumerate(ids)}
    cat.bucket_specs["keyword_overlap__synthetic"] = {
        "feature": "keyword_overlap",
        "variant": "quantile",
        "zero": False,
        "edges": [1.5, 2.5],
    }
    cat.version = cat.digest()
    b = replace(
        b,
        candidates=tuple(
            replace(
                x,
                features=(
                    ("bm25", 1.4 if j == 5 else 1.0),
                    ("keyword_overlap", 1.4 if j == 10 else 1.0),
                ),
            )
            for j, x in enumerate(b.candidates)
        ),
        actions=tuple(replace(a, tokens=100 if truth[a.members[0]] else 70) for a in b.actions),
    )
    source = (b, cat, c)
    # This is the compiled utility-seeking program under a root cost objective
    # with model utility floor -1. The reference optimum returns three positives.
    base = _job(Budgets(exec=8, audit=64), draws=8)
    records = {}

    def answer(a):
        return truth[a.members[0]]

    for name, target in (("single", 0), ("bm25", 5), ("keyword_overlap", 10)):
        job = replace(base, controls=replace(base.controls, seed=11, access=name))
        result, price = _plan(job, source, answer)
        assert result.returned == (ids[target],)
        assert price["frame_n"] == 10 and price["n"] == 8
        assert price["expected_ns"] == 54_400_000_000
        assert price["required_ns"] == 64 * NS
        before = counts(ids, result.returned, dict(result.frozen.known))
        unknown = tuple(i for i in ids if i not in dict(result.frozen.known))
        records[name] = (job, before, unknown, result.spent_ns["exec"] + price["expected_ns"])
    # New selector freezes before learning any drawn positions. Old selector
    # knows the common position subset during comparison via the sampled fee.
    fixed = min(records, key=lambda name: (records[name][-1], name))
    old_errors = []
    new_errors = []
    for positions in combinations(range(10), 8):
        fee, lower = {}, {}
        for name, (job, before, unknown, _) in records.items():
            sampled = [truth[unknown[pos]] for pos in positions]
            fee[name] = 8 * NS + sum(8 * NS if y else 6_500_000_000 for y in sampled)
            lower[name] = audit_bound(job.q, before, [], sampled, 0.05)["utility_lower"]
        old = min(fee, key=lambda name: (fee[name], name))
        if lower[old] > -1:
            old_errors.append((positions, old))
        if lower[fixed] > -1:
            new_errors.append((positions, fixed))
    assert Fraction(len(old_errors), 45) == Fraction(1, 15) > Fraction(1, 20)
    assert Fraction(len(new_errors), 45) == Fraction(1, 45) < Fraction(1, 20)
    # The actual sample routine reaches all three problematic subsets. Check
    # the previously affected trajectories, including their physical ledgers.
    for seed in (14, 62, 138):
        positions = tuple(sorted(Random(seed).sample(range(10), 8)))
        old = dict(old_errors)[positions]
        job = records[old][0]
        realized = _native(
            replace(job, contract=replace(job.contract, audit_seed=seed)), source, answer
        )
        assert realized.audit["utility_lower"] == 0 and realized.cost == 60

    # Full host comparison must return the same plan and objective for every
    # certification seed, without entering the actual sample routine.
    world = World(
        "fixed", tuple(truth.items()), tuple((a.key, answer(a)) for a in b.actions), "trap"
    )
    plans = tuple(Strategy(n, r[0].controls) for n, r in records.items())

    def forbid_rng(*args, **kwargs):
        raise AssertionError("model comparison attempted an actual audit draw")

    for seed in (14, 62, 138):
        root = replace(
            base,
            contract=replace(
                base.contract, audit_seed=seed, query=replace(base.q, utility_floor=-1), goal="cost"
            ),
            controls=replace(base.controls, seed=11),
        )
        with monkeypatch.context() as m:
            m.setattr("round6.runtime.finish.Random", forbid_rng)
            decision = compare(
                root,
                *source,
                plans,
                (world,),
                mode="expected",
                probabilities=(1,),
                quality_scope="model",
            )
        assert decision.result.name == fixed and decision.result.value == Fraction(312, 5)
        assert {row["audit"]["expected_ns"] for row in decision.rows} == {"54400000000"}
        end = Endpoint(c, answer)
        actual = dispatch(decision, *source, end)
        assert actual.valid and actual.frozen.known == ((ids[5], 1),)
        assert actual.audit["status"] == "BOUND" and len(end.used) == 9
