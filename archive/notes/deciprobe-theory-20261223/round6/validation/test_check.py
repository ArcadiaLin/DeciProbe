"""Check the trace after detaching the endpoint, with deliberate corruptions."""

from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import combinations

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.optimizer.routes import Planner
from round6.runtime.check import _upper, check
from round6.runtime.session import Session, run
from system.v2.contract import Budgets, Pool, QueryContract


def trace(job, *, n=16, prices=None, answer=None, ratio=1.0, view=None, endpoint=Endpoint):
    b, c, t = make_domain(n, prices=prices)
    backend = endpoint(t, answer or response(3), ratio=ratio)
    result = run(job, b, c, t, backend, view=view)
    case = job, b, c, t
    assert check(*case, result) is None
    return case, result


def reject(case, result):
    with pytest.raises(ValueError):
        check(*case, result)


def gate_job(kind="S2"):
    q = QueryContract(budgets=Budgets(exec=100))
    cfg = Controls(tiers=(TIERS[0],), groups=(kind,), widths=(1, 4, 8, 16))
    return Job(Requirements(q, "logical", goal="cost"), cfg, Guarantees(TIERS))


def mixed(a):
    if a.kind == "S2":
        choice = (0, 2, 5, 3)[int(a.group_key[1:])]
        return tuple(float(j == choice) for j in range(6))
    return 0.9


class ExpensiveSingleton:
    version = "test-verification-window"

    @staticmethod
    def call_cost(tier, kind, tokens, wave_size=32):
        if kind == "S0":
            return 5.0 if wave_size == 1 else 1.0
        return 0.1


def test_uses_only_public_menu_and_receipts(monkeypatch):
    case, result = trace(gate_job(), answer=mixed)
    saved = deepcopy(result)

    def forbidden(*args, **kwargs):
        raise AssertionError("checker may not perform another dispatch or route search")

    monkeypatch.setattr(Endpoint, "execute", forbidden)
    monkeypatch.setattr(Planner, "propose", forbidden)
    assert check(*case, result) is None
    assert result == saved

    j, b, c, t = case
    reject((j, replace(b, observations=(object(),)), c, t), result)
    reject((j, replace(b, actions=b.actions + b.actions[:1]), c, t), result)
    reject((j, replace(b, provenance=b.provenance + b.provenance[:1]), c, t), result)
    reject((j, replace(b, provenance=(("split", "test"),)), c, t), result)
    reject((j, b, c, replace(t, batch_key=lambda _: "mixed")), result)
    reject((replace(j, controls=replace(j.controls, groups=())), b, c, t), result)
    bad = deepcopy(result)
    bad.stats["scope"]["task"] = "another-task"
    reject(case, bad)


def test_joint_s2_order_hold_and_same_tier_confirmation():
    case, result = trace(gate_job(), answer=mixed, prices=ExpensiveSingleton())
    group, *verification = result.waves
    assert group["branch"] == ("close", "one", "expand", "one")
    assert group["follow_ns"] == 4 * 5 * 10**9
    assert group["verify"] == tuple(k for w in verification for k in w["keys"])
    assert result.returned == tuple(f"i{j:06}" for j in (5, 8, 9, 10, 11, 14))
    for k, value in (
        ("branch", ("close",) * 4),
        ("verify", group["verify"][1:]),
        ("follow_ns", 4 * 4 * 10**9),
        ("reserve_ns", group["reserve_ns"] - 1),
        ("price", (0.2,) * 4),
    ):
        bad = deepcopy(result)
        bad.waves[0][k] = value
        reject(case, bad)
    for key in (group["verify"][1], "i000005/" + TIERS[1], "i000000/" + TIERS[0]):
        bad = deepcopy(result)
        bad.waves[1]["keys"] = (key,)
        bad.waves[1]["receipts"][0]["key"] = key
        reject(case, bad)
    bad = deepcopy(result)
    bad.routes[0]["winner"]["remaining_witness_ns"] = 100 * 10**9
    reject(case, bad)
    bad = deepcopy(result)
    bad.waves[1]["draw"] = False
    reject(case, bad)
    reject(case, replace(result, events=result.events[:-1]))
    reject(case, replace(result, frozen=replace(result.frozen, returned=("i000000",))))


def test_s1_threshold_invalid_fallback_and_no_witness_charge():
    def answer(a):
        if a.kind == "S1":
            return (0.5, None, 0.49, 0.0)[int(a.group_key[1:])]
        return 0.9

    case, result = trace(gate_job("S1"), answer=answer, prices=ExpensiveSingleton())
    group = result.waves[0]
    assert group["branch"] == ("open", "open", "closed", "closed")
    assert group["follow_ns"] == 4 * 4 * 10**9
    assert len(group["verify"]) == len(result.returned) == 8
    assert result.frozen.covered == 16 and len(result.stats["failures"]) == 1
    bad = deepcopy(result)
    bad.waves[0]["receipts"][0]["probabilities"] = (0.51, 0.49)
    reject(case, bad)
    bad = deepcopy(result)
    bad.stats["failures"].clear()
    reject(case, bad)


def test_single_group_and_outstanding_liabilities():
    j = gate_job()
    _, closed = trace(j, n=4, answer=mixed)
    assert closed.waves[0]["branch"] == "close" and not closed.returned
    assert closed.events[-1][0] == "release"
    for guaranteed, status in ((True, "SUCCESS_BREACH"), (False, "UNFULFILLED_VERIFICATION")):
        job = j if guaranteed else Job(Requirements(j.q), j.controls)
        case, result = trace(job, answer=lambda a: mixed(a) if a.kind == "S2" else None)
        assert not result.valid and result.status == status
        assert result.stats["pending"] and result.cost > 0
        bad = deepcopy(result)
        bad.stats["pending"].clear()
        reject(case, bad)
        reject(case, replace(result, status="STOP"))

    def lost(a):
        if a.kind == "S0":
            raise RuntimeError("receipt unavailable")
        return mixed(a)

    case, result = trace(j, answer=lost)
    assert result.status == "SETTLEMENT_UNKNOWN" and result.cost is None
    assert result.stats["unsettled"][-1] and result.stats["held_ns"] > 0
    for k, v in [("unsettled", None), ("held_ns", 0)]:
        bad = deepcopy(result)
        bad.stats[k] = v
        reject(case, bad)


def test_bounded_prices_charged_faults_and_unavailable_support():
    class BadReceipt(Endpoint):
        def execute(self, actions):
            rows = super().execute(actions)
            return (replace(rows[0], probabilities=(1.0, 1.0)), *rows[1:])

    class Missing(Endpoint):
        def execute(self, actions):
            rows = super().execute(actions)
            first = replace(rows[0], invalid=True, error="SUPPORT_FAILURE: absent")
            return (first, *rows[1:])

    j = Job(Requirements(QueryContract(limit=1, budgets=Budgets(exec=20))), Controls(groups=()))
    for endpoint, ratio, status in (
        (BadReceipt, 1.0, "INVALID_RECEIPT"),
        (Missing, 1.0, "SUPPORT_FAILURE"),
        (Endpoint, 1.15, "PRICE_BREACH"),
        (Endpoint, 0.9, "TARIFF_MISMATCH"),
    ):
        case, result = trace(j, endpoint=endpoint, ratio=ratio)
        assert not result.valid and result.status == status and result.cost > 0
        bad = deepcopy(result)
        bad.waves[0]["receipts"][0]["card_seconds"] = 0
        reject(case, bad)
    promise = Guarantees((), 1.25, "bounded")
    case, good = trace(replace(j, guarantees=promise), ratio=1.15)
    assert good.valid
    bad = deepcopy(good)
    bad.spent_ns["exec"] -= 1
    reject(case, bad)


def test_map_pairs_access_and_shared_tune_release():
    q = QueryContract(budgets=Budgets.from_total(100, tune_share=0.25))
    cfg = Controls(probe=4, access="bm25", probe_tier=TIERS[0], anchors=4, local_map=True)
    case, result = trace(Job(Requirements(q, "direct"), cfg, Guarantees(TIERS)))
    assert result.stats["map"] and result.stats["anchors"] == 4
    assert result.spent_ns["tune"] == result.stats["purpose_ns"]["anchor"]
    release = next(e for e in result.events if e[0] == "release_tune")
    assert release[1] == 25 * 10**9 - result.spent_ns["tune"]
    reject(case, replace(result, events=tuple(e for e in result.events if e != release)))
    bad = deepcopy(result)
    bad.stats["map"][-1]["theta"] = (0.0, 0.0)
    reject(case, bad)
    bad = deepcopy(result)
    next(w for w in bad.waves if w["phase"] == "anchor")["account"] = "exec"
    reject(case, bad)
    cfg = Controls(widths=(1, 4), probe=8, probe_tier=TIERS[0], local_map=True, reuse_min_pairs=2)
    case, reused = trace(Job(Requirements(q, "reference"), cfg, Guarantees(TIERS)), n=8)
    assert not reused.spent_ns["tune"] and reused.stats["map"][-1]["exec"] == 8
    bad = deepcopy(reused)
    bad.stats["map"][-1]["exec"] -= 1
    reject(case, bad)


def test_quality_limit_eligibility_and_partial_coverage():
    q = QueryContract(limit=2, epsilon_ref=0.0, budgets=Budgets(exec=100))
    j = Job(Requirements(q, eligibility="reference", goal="cost"), guarantees=Guarantees(TIERS))
    case, result = trace(j, n=8, answer=lambda a: 0.5)
    assert result.status == "FLOOR_MET" and result.valid
    assert result.returned == ("i000000", "i000001")
    assert result.frozen.quality == {"utility": (2, 2), "paired": (0, 0)}
    for order in ((), tuple(reversed(result.returned)), (*result.returned, "i000002")):
        reject(case, replace(result, frozen=replace(result.frozen, returned=order)))
    bad = deepcopy(result)
    bad.frozen.quality["paired"] = (-1, 0)
    reject(case, bad)
    for level in ("logical", "direct", "reference"):
        r = Requirements(replace(q, epsilon_ref=None), level, minimum=3, goal="cost")
        for limit in (Controls(max_quotes=0), Controls(cpu_ms=0)):
            case, result = trace(Job(r, limit, Guarantees(TIERS)), n=8)
            assert result.valid and result.frozen.covered >= 3
            reject(case, replace(result, frozen=replace(result.frozen, covered=0)))


def test_audit_bound_freeze_and_account_pool():
    q = QueryContract(limit=2, budgets=Budgets(exec=10, audit=100))
    r = Requirements(q, audit_n=5, audit_delta=0.05, audit_seed=17)
    j = Job(r, Controls(groups=(), widths=(1, 4)))
    case, result = trace(j)
    boundary = result.stats["frozen_after_wave"]
    assert result.audit["status"] == "BOUND" and len(result.waves) == boundary + 2
    assert not result.frozen.known and result.spent_ns["audit"] > 0
    bad = deepcopy(result)
    bad.stats["frozen_after_wave"] += 1
    reject(case, bad)
    bad = deepcopy(result)
    bad.audit["missed_upper"] += 1
    reject(case, bad)
    bad = deepcopy(result)
    bad.waves[boundary]["keys"] = tuple(reversed(bad.waves[boundary]["keys"]))
    bad.waves[boundary]["receipts"] = tuple(reversed(bad.waves[boundary]["receipts"]))
    reject(case, bad)
    reject(case, replace(result, frozen=replace(result.frozen, known=(("i000013", 1),))))
    tight = replace(q.budgets, pools=(Pool("shared", ("exec", "audit"), 11.0),))
    tight_j = replace(j, contract=replace(r, query=replace(q, budgets=tight)))
    _, denied = trace(tight_j)
    assert denied.audit["status"] == "UNFUNDED" and denied.frozen == result.frozen
    # Even when a trace carries a matching contract copy, recompute the loss of room.
    altered = deepcopy(result)
    altered.stats["query"] = denied.stats["query"]
    reject((tight_j, *case[1:]), altered)


def test_audit_failure_modes_and_no_sampling_frame():
    q = QueryContract(budgets=Budgets(exec=0, audit=50))
    r = Requirements(q, audit_n=4, audit_delta=0.1, audit_seed=23)
    for promised, expected in (((), "SAMPLE_FAILURE"), (TIERS, "ABORTED")):
        case, d = trace(Job(r, guarantees=Guarantees(promised)), answer=lambda a: None, n=8)
        assert d.audit["status"] == expected and d.frozen.known == ()
        assert d.valid == (expected == "SAMPLE_FAILURE")
        reject(case, replace(d, audit={"status": "DISABLED"}))
    _, d = trace(Job(r, Controls(tiers=TIERS[:1])), n=8)
    assert d.audit["status"] == "NO_SAMPLING_FRAME"
    r = replace(r, coverage="reference", query=replace(q, budgets=Budgets(exec=100)))
    _, d = trace(Job(r, guarantees=Guarantees(TIERS)), n=8)
    assert d.audit["status"] == "EXACT"


def test_infeasible_and_unproven_completions():
    for n, exec_cap, minimum, guarantee, expected in (
        (8, 0, 8, (), "INFEASIBLE_COVERAGE_IN_MENU"),
        (8, 50, 9, TIERS, "INFEASIBLE_COUNT"),
        (8, 50, 8, (), "NEED_DIRECT_GUARANTEE"),
        (8, 10, 8, TIERS[-1:], "NO_FUNDED_WITNESS"),
    ):
        q = QueryContract(budgets=Budgets(exec=exec_cap))
        r = Requirements(q, "direct", minimum=minimum)
        case, d = trace(Job(r, guarantees=Guarantees(guarantee)), n=n)
        assert d.status == expected and not d.valid and not d.waves
        reject(case, replace(d, status="STOP"))
    _, d = trace(Job(Requirements(QueryContract(utility_floor=1.0))), n=4)
    assert d.status == "POSITIVE_FLOOR_NEEDS_LAW"


def test_initial_exec_limit_cannot_prove_impossibility_when_tune_is_releasable():
    q = QueryContract(budgets=Budgets(exec=4))
    j = Job(Requirements(q, "direct", goal="cost"), Controls(max_quotes=0), Guarantees(TIERS))
    (_, b, c, t), result = trace(j, n=4)
    assert result.status == "INFEASIBLE_COVERAGE_IN_MENU"
    # Four direct calls at width 4 cost 4.6. Initial 4 plus releasable 1 pays this.
    pooled = replace(q, budgets=Budgets.from_total(5, tune_share=0.2))
    pooled_j = replace(j, contract=replace(j.contract, query=pooled))
    result.stats["query"] = asdict(pooled_j)
    reject((pooled_j, b, c, t), result)


def test_paid_view_account_and_charged_failure():
    class View:
        identity = "synthetic-view-v1"
        cost = 3.0

        def purchase(self, ids):
            return dict.fromkeys(ids, 0.2)

    class FailedView(View):
        def purchase(self, ids):
            raise RuntimeError("charged without output")

    q = QueryContract(budgets=Budgets(part=4, exec=10))
    j = Job(Requirements(q), Controls(access="paid"))
    for view, status in ((View(), "STOP"), (FailedView(), "MATERIALIZATION_FAILED")):
        case, result = trace(j, view=view)
        assert result.status == status and result.spent_ns["part"] == 3 * 10**9
        bad = deepcopy(result)
        bad.waves[0]["account"] = "exec"
        reject(case, bad)


def test_audit_integer_cutoffs_against_explicit_draws():
    for n in range(8):
        for draws in range(n + 1):
            subsets = list(combinations(range(n), draws))
            for hits in range(draws + 1):
                for d in (Fraction(1, 3), Fraction(1, 8)):
                    possible = [
                        m
                        for m in range(hits, n - draws + hits + 1)
                        if sum(sum(i < m for i in sample) <= hits for sample in subsets)
                        >= d * len(subsets)
                    ]
                    assert _upper(n, draws, hits, d) == max(possible)


def test_paid_pilot_conditioning_and_off_support_fallback():
    cfg = Controls(
        widths=(1, 4),
        probe=2,
        probe_tier=TIERS[0],
        groups=(),
        route_tiers=TIERS[1:2],
        reactions=(((1, 1), TIERS[-1:]),),
    )
    j = Job(Requirements(QueryContract(budgets=Budgets(exec=50))), cfg)
    for pilot, tier, off_support in ((0.9, TIERS[-1], False), (None, TIERS[1], True)):
        case, result = trace(
            j, n=8, answer=lambda a, pilot=pilot: pilot if a.tier == TIERS[0] else 0.7
        )
        assert result.stats["access"]["off_support"] is off_support
        assert result.stats["access"]["tiers"] == (tier,)
        assert result.waves[1]["keys"][0].endswith(tier)
        bad = deepcopy(result)
        bad.stats["access"]["signal"] = (0, 0)
        reject(case, bad)


def test_private_map_requires_paid_bucket_membership_not_raw_feature():
    class View:
        identity = "paid-quantile-test"
        cost = 1.0

        def purchase(self, ids):
            return {i: ((j % 4) - 1.5) / 2 for j, i in enumerate(ids)}

    b, c, t = make_domain(16)
    q = QueryContract(budgets=Budgets(part=3, exec=100, tune=25))
    cfg = Controls(probe=4, access="paid", probe_tier=TIERS[0], anchors=4, local_map=True)
    j = Job(Requirements(q, "direct"), cfg, Guarantees(TIERS))
    d = run(j, b, c, t, Endpoint(t, response(3)), view=View())
    assert d.stats["map"]
    access = d.stats["access"]
    assert access.pop("paid_buckets") == {f"i{i:06}": f"b{i % 4}" for i in range(16)}
    with pytest.raises(ValueError, match="paid bucket ids"):
        check(j, b, c, t, d)
    # Minimal extra receipt from the materializer. No similarity values are needed.
    access["paid_buckets"] = {f"i{i:06}": f"b{i % 4}" for i in range(16)}
    assert check(j, b, c, t, d) is None
    access["paid_buckets"]["i000000"] = "b1"
    reject((j, b, c, t), d)


def test_anchor_provenance_survives_cheaper_fallback():
    q = QueryContract(budgets=Budgets(exec=20, tune=10))
    cfg = Controls(
        probe=1,
        probe_tier=TIERS[1],
        groups=(),
        widths=(1, 4),
        local_map=True,
        anchors=1,
        price=2000,
    )
    job = Job(Requirements(q, "direct"), cfg, Guarantees(TIERS[:1]))
    b, c, t = make_domain(4)
    s = Session(job, b, c, t, Endpoint(t, response(3)))
    d = s.run()
    assert check(job, b, c, t, d) is None
    assert [w["phase"] for w in d.waves] == ["explore", "anchor", "cover"]
    # 2B+9B incurred the anchor purchase. A later 0.8B completion on the
    # same item cannot erase this origin, nor fit the original pair twice.
    assert s.e.pairs["all", TIERS[1]]["i000001"][2] is True
    assert len(d.stats["map"]) == 1 and d.stats["map"][0]["exec"] == 0
    d.stats["map"].append(dict(d.stats["map"][0]))
    reject((job, b, c, t), d)


def test_existing_commitment_can_grow_when_one_member_is_removed():
    class Nonmonotone:
        version = "three-dearer-than-four"

        @staticmethod
        def call_cost(tier, kind, tokens, wave_size=32):
            return {1: 1.2, 3: 3.0, 4: 1.0}.get(wave_size, 1.1)

    cfg = Controls(
        probe=1, probe_tier=TIERS[0], groups=(), widths=(1, 4), tiers=TIERS[:1], price=2000
    )
    j = Job(Requirements(QueryContract(budgets=Budgets(exec=20)), "direct"), cfg, Guarantees(TIERS))
    case, d = trace(j, n=4, prices=Nonmonotone())
    initial = d.stats["backup"]["initial"]
    assert len(initial) == 1 and len(initial[0]) == 4
    # The first deletion still raises the protected fee from 4 to 9.
    # With the true repriced suffix, the next 1.2 call leaves a 2.2 pair:
    # it now beats paying 9 for the remaining three in one wave.
    assert [w["remaining_witness_ns"] for w in d.waves] == [9 * 10**9, 2_200_000_000, 0]
    assert d.spent_ns["exec"] == 4_600_000_000
    assert d.frozen.covered == 4
    assert d.routes[1]["winner"]["objective"] == "priced_completion"
    bad = deepcopy(d)
    bad.waves[0]["remaining_witness_ns"] = 3 * 10**9
    bad.routes[0]["winner"]["remaining_witness_ns"] = 3 * 10**9
    reject(case, bad)
    # Force the original three-item fallback too. Order becomes observable
    # precisely when the protected queue is actually dispatched.
    case, d = trace(replace(j, controls=replace(cfg, max_quotes=1)), n=4, prices=Nonmonotone())
    assert d.stats["backup"]["initial"] == initial
    assert [w["remaining_witness_ns"] for w in d.waves] == [9 * 10**9, 0]
    assert d.waves[-1]["phase"] == "cover"
    for row in (initial[0][1:], (*initial[0][1:], initial[0][-1]), tuple(reversed(initial[0]))):
        bad = deepcopy(d)
        bad.stats["backup"]["initial"] = (row,)
        reject(case, bad)


def test_release_at_achieved_minimum_and_failure_preserves_commitment():
    cfg = Controls(
        probe=2, probe_tier=TIERS[0], groups=(), widths=(1, 4), tiers=TIERS[:2], price=2000
    )
    q = QueryContract(budgets=Budgets(exec=20))
    j = Job(Requirements(q, "direct", minimum=2), cfg, Guarantees(TIERS[1:2]))
    case, d = trace(j, n=8)
    assert d.frozen.covered == 2 and d.stats["backup"]["released_at"] == len(d.waves)
    assert d.waves[-1]["remaining_witness_ns"] > 0 and d.stats["backup"]["final_ns"] == 0
    d.stats["backup"]["released_at"] = None
    reject(case, d)
    case, d = trace(gate_job(), answer=lambda a: mixed(a) if a.kind == "S2" else None)
    assert d.status == "SUCCESS_BREACH" and d.stats["backup"]["final_ns"] > 0
    assert d.waves[0]["remaining_witness_ns"] == 0
    d.stats["backup"]["final_ns"] = 0
    reject(case, d)


def test_transfer_before_preflight_and_utility_ceiling():
    q = QueryContract(budgets=Budgets.from_total(5, tune_share=0.2))
    j = Job(Requirements(q, "direct", goal="cost"), Controls(max_quotes=0), Guarantees(TIERS))
    case, d = trace(j, n=4)
    assert d.valid and d.cost == 4.6 and d.events[0] == ("release_tune", 10**9)
    reject(case, replace(d, events=d.events[1:]))
    q = QueryContract(utility_floor=3.0, limit=2)
    case, d = trace(Job(Requirements(q)), n=4)
    assert d.status == "INFEASIBLE_UTILITY_CEILING"
    reject(case, replace(d, status="POSITIVE_FLOOR_NEEDS_LAW"))
    _, d = trace(Job(Requirements(replace(q, utility_floor=2.0))), n=4)
    assert d.status == "POSITIVE_FLOOR_NEEDS_LAW"


def test_materialization_must_fund_the_backup_even_if_real_charge_is_lower():
    class View:
        identity = "public-tariff-view"
        cost = 3.0

        def purchase(self, ids):
            return dict.fromkeys(ids, 0.2)

    q = QueryContract(budgets=Budgets(exec=10, part=3))
    j = Job(
        Requirements(q, "direct"),
        Controls(access="paid", max_quotes=0),
        Guarantees(TIERS, 1.0, "bounded"),
    )
    (_, b, c, t), d = trace(j, n=4, view=View(), ratio=0.5)
    assert d.valid and d.cost < 7.5 and d.waves[0]["remaining_witness_ns"] == 4600000000
    # 3 + 4.6 > 7.5. A small retrospective bill does not fund a past decision.
    budget = replace(q.budgets, pools=(Pool("together", ("exec", "part"), 7.5),))
    smaller = replace(j, contract=replace(j.contract, query=replace(q, budgets=budget)))
    d.stats["query"] = asdict(smaller)
    reject((smaller, b, c, t), d)


def test_access_choice_public_scan_order_and_private_derived_ids():
    cfg = Controls(groups=(), access="bm25", widths=(1, 4), tiers=TIERS[:1])
    case, d = trace(Job(Requirements(QueryContract()), cfg))
    assert len(d.waves[0]["keys"]) == 4
    bad = deepcopy(d)
    for key in ("keys", "receipts"):
        orig = bad.waves[0][key]
        bad.waves[0][key] = (orig[0], orig[2], orig[1], orig[3])
    reject(case, bad)
    bad = deepcopy(d)
    access = bad.stats["access"]
    access["loo_sse"][access["chosen"]] += 1
    reject(case, bad)
    bad = deepcopy(d)
    bad.stats["access"]["paid_buckets"] = {"i000001": "b0"}
    reject(case, bad)
    bad = deepcopy(d)
    next(iter(bad.stats["access"]["directions"].values()))["rho"] = 0.1
    reject(case, bad)


def test_audit_lost_receipt_leaves_audit_liability_only():
    q = QueryContract(budgets=Budgets(exec=0, audit=50))
    j = Job(Requirements(q, audit_n=4, audit_delta=0.1, audit_seed=23))

    def missing(_):
        raise RuntimeError("no receipt")

    case, d = trace(j, n=8, answer=missing)
    assert not d.valid and d.cost is None and d.status == "SETTLEMENT_UNKNOWN"
    assert d.audit == {"status": "ABORTED"} and d.stats["unsettled"][0] == "audit"
    assert not d.frozen.known and not d.returned
    bad = deepcopy(d)
    bad.stats["unsettled"] = None
    reject(case, bad)


def test_cold_start_reference_completion_needs_no_prior():
    b, c, t = make_domain(4)
    c.notes["cold_start"] = True
    c.sources = ("cold_start",)
    c.selectivity_prior = None
    c.version = c.digest()
    q = QueryContract(budgets=Budgets(exec=100))
    cfg = Controls(completion_only=True, tiers=TIERS[-1:])
    j = Job(Requirements(q, "reference"), cfg, Guarantees(TIERS))
    result = run(j, b, c, t, Endpoint(t, response(2)))
    assert check(j, b, c, t, result) is None
    assert result.valid and len(result.frozen.known) == 4 and not result.routes
    bad = deepcopy(result)
    bad.stats["quotes"] = 1
    reject((j, b, c, t), bad)
    c.notes["changed"] = True
    reject((j, b, c, t), result)


def stress(*, verify=check):
    """Reproduce 400 small synthetic traces. Sequence numbers are stable at seed 203."""
    from collections import Counter
    from random import Random

    failed = []
    rng = Random(203)
    pick = rng.choice
    counts = Counter()
    audits = Counter()
    for seed in range(400):
        n = pick([4, 8, 12, 16])
        level = pick(["best", "logical", "direct", "reference"])
        floors = pick(
            [
                {},
                {},
                {},
                {},
                {"epsilon_ref": pick([0, 1, 5, 20])},
                {"utility_floor": pick([-2, -4, 1, 0])},
            ]
        )
        budget = pick(
            [
                Budgets(exec=pick([2, 10, 20, 50, 100]), tune=20, audit=20),
                Budgets.from_total(90, tune_share=0.15, audit_share=0.2),
                Budgets.from_total(100, tune_share=0.2, audit_share=0.25),
            ]
        )
        query = QueryContract(
            limit=pick([0, 1, 4, None, None]),
            l_fp=pick([0, 1, 5]),
            l_fn=pick([0, 1, 5]),
            budgets=budget,
            **floors,
        )
        audit = pick([{"audit_n": pick([1, 2, 4]), "audit_seed": seed, "audit_delta": 0.1}, {}])
        rule = Requirements(
            query,
            level,
            minimum=None if level == "best" else pick([n // 2, n, n + 1, None]),
            eligibility=pick(["direct", "reference"]),
            goal=pick(["cost", "utility", "utility"]),
            **audit,
        )
        use_map = pick([True, False])
        tiers = pick([(), (), (TIERS[0],), TIERS[1:]])
        config = Controls(
            widths=pick([(1,), (1, 2, 3), (1, 4, 8, 16), (1, 4, 16, 32)]),
            tiers=tiers,
            groups=pick([("S1",), ("S2",), (), ("S1", "S2")]),
            access=pick(["auto", "bm25", "single", "paid"]),
            probe=pick([0, 0, 2, 4]),
            local_map=use_map,
            anchors=pick([0, 2]) if use_map else 0,
            max_quotes=pick([0, 1, 3, None, None, None, None, None]),
            cpu_ms=pick([0, None, None, None, None, None, None]),
            detail=pick([True, False]),
        )
        guarantees = Guarantees(pick([(), TIERS, TIERS, (TIERS[0],), TIERS[2:]]))
        answer = pick(
            [
                response(seed),
                response(seed, drift=True),
                response(seed, drift=True, reverse=True),
                lambda a: None,
            ]
        )
        job = Job(rule, config, guarantees)
        bundle, catalog, costs = make_domain(n)
        result = run(job, bundle, catalog, costs, Endpoint(costs, answer))
        try:
            verify(job, bundle, catalog, costs, result)
        except ValueError as e:
            print(seed, n, result.status, str(e), job)
            failed.append(seed)
            continue
        counts[result.status] += 1
        audits[result.audit["status"]] += 1
    print("checked", sum(counts.values()), "failed", failed)
    print(dict(counts), dict(audits))
    return failed


if __name__ == "__main__":
    raise SystemExit(int(bool(stress())))
