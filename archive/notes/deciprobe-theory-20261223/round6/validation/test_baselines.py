"""Synthetic checks only, plus frozen configuration and optional cal selector metadata."""

from __future__ import annotations

import ast
import inspect
from dataclasses import asdict, replace
from decimal import Decimal
from hashlib import sha256
from math import ceil

import numpy as np
import pytest
import yaml

from round6.adapters import baselines as b
from round6.adapters.synthetic import Endpoint, make_domain, response
from round6.contracts.query import Controls, Job, Requirements
from round6.runtime.session import run as native_run
from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.v2.batching import BatchParams
from system.v2.catalog import Catalog
from system.v2.contract import Budgets, Pool, QueryContract, ReferenceProtocol
from system.v2.costs import CostModel

TIERS = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")


class Surface:
    version = "test-width-price"

    @staticmethod
    def call_cost(tier, kind, tokens, wave_size):
        return (1 + TIERS.index(tier)) * (1 + 8 / wave_size)


def inputs(n=12, cap=210, limit=None):
    items = tuple(Candidate(f"c{i}", features=(("bm25", i % 5),)) for i in range(n))
    actions = tuple(
        ActionSpec(f"{t}_{i}", "S0", t, (f"c{i}",), 64 + i, 2) for i in range(n) for t in TIERS
    )
    scores = {0: np.array([0.01, 0.25, 0.40, 0.51]), 1: np.array([0.25, 0.4, 0.58, 0.99])}
    catalog = Catalog(
        "synthetic",
        asdict(ReferenceProtocol()),
        TIERS,
        {t: (1.0, 0.0) for t in TIERS},
        {t: scores for t in TIERS[:-1]},
        {},
        0.4,
        12,
        {t: (np.zeros(2), np.eye(2)) for t in TIERS[:-1]},
        {},
    )
    q = QueryContract(limit=limit, budgets=Budgets(exec=cap))
    return ReplayBundle(items, actions, ()), catalog, q, CostModel(surface=Surface())


class Backend:
    def __init__(self, costs, *, fail=False):
        self.costs = costs
        self.surface = costs.surface
        self.fail = fail
        self.claimed = False
        self.batches = []
        self.raw_cost = 0

    def claim(self):
        if self.claimed:
            raise ValueError("already bound")
        self.claimed = True

    def execute(self, actions):
        assert self.claimed
        self.batches.append(actions)
        out = []
        for a in actions:
            # Independent per-tier accounting. No model score until dispatch.
            w = sum(1 for r in actions if r.tier == a.tier)
            price = self.surface.call_cost(a.tier, a.kind, a.tokens, w)
            self.raw_cost += price
            cid = int(a.members[0][1:])
            raw = (0.12, 0.39, 0.61, 0.25)[cid % 4]
            if a.tier == TIERS[-1]:
                raw = (0.8, 0.2, 0.5)[cid % 3]
            invalid = self.fail and cid == 0
            probs = () if invalid else (1 - raw, raw)
            out.append(Observation(a.key, probs, invalid=invalid, card_seconds=price))
        return tuple(out)


def test_frozen_pool_and_wrapper():
    # Only the static grid/configuration module, which never imports eval.
    from experiments.main4.grid import ARMS, MAIN, SEEDS, SPECS, TEMPLATE

    pool = tuple(ARMS["cal_selected_primary_baseline"]["candidate_pool"])
    assert b.names() == (*pool, *(f"adaptive_{x}" for x in pool), MAIN, b.PROBE)
    for arm in (*pool, MAIN, b.PROBE):
        spec = b._registry()[arm]
        for key in ("strategy", "mechanisms", "params"):
            assert spec[key] == SPECS[arm].get(key, TEMPLATE[key])
    assert b.DEFAULT_SEED == SEEDS[0]
    impl = (b.MAIN4 / "adaptive_pointwise.py").read_bytes()
    assert (
        sha256(impl).hexdigest()
        == "523303af04688aa0ae80a0fbe9ccb227f090da9f650a3de04e08830cd62286f8"
    )
    official = next(
        n
        for n in ast.parse(impl).body
        if isinstance(n, ast.ClassDef) and n.name == "AdaptivePointwise"
    )
    actual = ast.parse(inspect.getsource(b.AdaptivePointwise)).body[0]
    assert ast.dump(official) == ast.dump(actual)
    plan = yaml.safe_load((b.MAIN4 / "supplements/adaptive_pointwise.yaml").read_text())
    batch = asdict(BatchParams())
    batch["sizes"] = list(batch["sizes"])
    assert batch == plan["batch"]


@pytest.mark.parametrize("limit", [None, 3])
def test_openings_match_all_policies(limit):
    bundle, cat, q, costs = inputs(limit=limit)
    assert b.eligible(bundle, cat, q, costs) == b.names()
    n_batches = n_calls = 0
    for arm in b.names():
        desc = b.describe(arm)
        assert desc["adaptive_batch"] == (arm not in b.names()[:13])
        first = b.opening(arm, bundle, cat, q, costs)
        be = Backend(costs)
        res = b.run(arm, bundle, cat, q, be, costs)
        assert first == be.batches[0]
        assert res.exec_cost == pytest.approx(be.raw_cost)
        assert not res.overruns and res.exec_cost <= q.budgets.exec
        assert res.stats["round6_audit"]["ok"]
        assert res.provenance["round6_baseline"] == arm
        assert len(res.returned) <= q.K
        all_keys = [a.key for batch in be.batches for a in batch]
        bill = res.stats["round6_ns"]
        expected = sum(
            ceil(
                Decimal(
                    str(
                        costs.surface.call_cost(
                            a.tier, a.kind, a.tokens, sum(x.tier == a.tier for x in batch)
                        )
                    )
                )
                * 10**9
            )
            for batch in be.batches
            for a in batch
        )
        assert bill["spent_ns"] == expected and bill["calls"] == len(all_keys)
        assert bill["ok"] == (expected <= 210 * 10**9)
        assert not bill["enforced"]
        n_batches += len(be.batches)
        n_calls += len(all_keys)
        assert len(set(all_keys)) == len(all_keys)
        assert {a.tier for batch in be.batches for a in batch} <= set(desc["tiers"])
        if arm.startswith("adaptive_"):
            assert all(
                w["policy"]["batch"]["mode"] == "adaptive" for w in res.waves if w.get("requests")
            )
        if desc["target"] and limit is None:
            assert res.by_purpose.get("upgrade", 0) > 0
    assert (n_batches, n_calls) == ((61, 426) if limit is None else (56, 405))


def test_adaptive_width_does_not_change_order():
    bundle, cat, q, costs = inputs(n=21)
    out = []
    for arm in ("lexical_2b", "adaptive_lexical_2b"):
        be = Backend(costs)
        b.run(arm, bundle, cat, q, be, costs)
        out.append(be.batches)
    assert [len(batch) for batch in out[0]] == [21]
    assert [len(batch) for batch in out[1]] == [16, 4, 1]
    assert [a for batch in out[0] for a in batch] == [a for batch in out[1] for a in batch]


def test_single_use_and_paid_failure():
    bundle, cat, q, costs = inputs()
    be = Backend(costs, fail=True)
    result = b.run("fixed_9b", bundle, cat, q, be, costs)
    assert "c0" not in result.returned
    assert result.stats["round6_invalid"] == {"tdec_9b_0": "invalid"}
    assert result.exec_cost == pytest.approx(be.raw_cost)
    assert result.stats["round6_ns"]["calls"] == 12
    assert result.stats["round6_ns"]["spent_ns"] == 12 * 6_666_666_667
    assert any(not r["valid"] for w in result.waves for r in w.get("results", ()))
    with pytest.raises(ValueError, match="already bound"):
        b.run("fixed_2b", bundle, cat, q, be, costs)
    for cap, limit in ((0, None), (100, 0)):
        q = QueryContract(limit=limit, budgets=Budgets(exec=cap))
        be = Backend(costs)
        assert not b.opening(b.MAIN, bundle, cat, q, costs)
        assert b.run(b.MAIN, bundle, cat, q, be, costs).exec_cost == 0
        assert be.claimed and not be.batches


def test_exclude_illegal_inputs_before_dispatch():
    bundle, cat, q, costs = inputs()
    be = Backend(costs)
    group = ActionSpec("gate", "S2", TIERS[0], ("c0", "c1"), 12, 4, k=4, bucket="a::alias::all")
    private = replace(bundle.candidates[0], features=(("bge_m3_cos", 0.0),))
    for bad in (
        replace(bundle, observations=(Observation("raw", (0.25, 0.75)),)),
        replace(bundle, provenance=(("split", "test"),)),
        replace(bundle, provenance=(("protocol", "other"),)),
        replace(bundle, provenance=(("split", "cal"),)),
        replace(bundle, actions=(*bundle.actions, bundle.actions[0])),
        replace(bundle, candidates=(private, *bundle.candidates[1:])),
        replace(bundle, actions=(*bundle.actions, group)),
        replace(bundle, feature_costs=(("bm25", 1),)),
    ):
        with pytest.raises(ValueError):
            b.run(
                "fixed_2b",
                bad,
                cat,
                q,
                be,
                costs,
                bucket_specs={"alias": {"feature": "bge_m3_cos"}},
            )
        assert not be.claimed and not be.batches
    restricted = replace(bundle, actions=bundle.actions[1:])
    assert "fixed_0p8b" not in b.eligible(restricted, cat, q, costs)
    assert "fixed_2b" in b.eligible(restricted, cat, q, costs)
    with pytest.raises(ValueError):
        b.run("fixed_0p8b", restricted, cat, q, be, costs)
    assert not be.claimed


def test_cal_selector_is_metadata_only():
    for args in (
        ("B", "biodex_reaction", 0.15, None, "U_hp"),
        ("B", "biodex_reaction", 0.15, 15),
        ("A", "biodex_reaction", True, None),
        ("A", "not_a_task", 0.15, None),
    ):
        with pytest.raises(ValueError):
            b.cal_choice(*args)
    if not all(
        (b.ROOT / f"runs/main4/portable-a-v1/bundle/metadata/selection-{arm}.json").exists()
        for arm in ("A", "B")
    ):
        pytest.skip("optional frozen selector metadata not installed")
    a = b.cal_choice("A", "biodex_reaction", 0.15, None)
    strong = b.cal_choice("B", "biodex_reaction", 0.15, None)
    assert a.scope == strong.scope == "whole_main4_cal_cell_only"
    assert (a.name, strong.name) == ("lexical_2b", "adaptive_band_cascade_0p8b_9b_lex_t95")
    bundle, cat, q, costs = inputs()
    with pytest.raises(ValueError, match="unavailable strategy"):
        b.opening(a, bundle, cat, q, costs)


def test_tail_quoted_after_reservation_and_changed_backend():
    # W=4 costs 12, W=3 costs 11, so these two budgets distinguish
    # the reserved prefix from the original 12-item queue.
    for cap in (11, 12):
        bundle, cat, q, costs = inputs(cap=cap)
        be = Backend(costs)
        first = b.opening("fixed_0p8b", bundle, cat, q, costs)
        res = b.run("fixed_0p8b", bundle, cat, q, be, costs)
        assert be.batches == [first]
        assert len(first) == cap - 8
        assert res.exec_cost == pytest.approx(cap)
    with pytest.raises(ValueError, match="different surfaces"):
        b.run("fixed_0p8b", bundle, cat, q, Backend(CostModel(surface=Surface())), costs)


@pytest.mark.parametrize("damage", ["wrong_order", "missing_price", "bad_readout"])
def test_backend_errors_do_not_reopen_the_query(damage):
    class Broken(Backend):
        def execute(self, actions):
            reads = list(super().execute(actions))
            if damage == "wrong_order":
                reads.reverse()
            elif damage == "missing_price":
                reads[0] = replace(reads[0], card_seconds=None)
            else:
                reads[0] = replace(reads[0], probabilities=(0.01, 0.01))
            return tuple(reads)

    bundle, cat, q, costs = inputs()
    be = Broken(costs)
    with pytest.raises(ValueError):
        b.run("fixed_9b", bundle, cat, q, be, costs)
    assert len(be.batches) == 1 and be.raw_cost > 0
    with pytest.raises(ValueError, match="already bound"):
        b.run("fixed_9b", bundle, cat, q, be, costs)


@pytest.mark.parametrize("pooled", [False, True])
def test_ns_rejects_float_feasible_wave_before_dispatch(pooled):
    public, cat, q, costs = inputs(cap=11)
    if pooled:
        q = replace(q, budgets=Budgets(exec=100, pools=(Pool("joint", ("exec", "audit"), 11),)))
    legacy = b.run("fixed_0p8b", public, cat, q, Backend(costs), costs)
    assert legacy.exec_cost == 11 and not legacy.overruns and legacy.stats["round6_audit"]["ok"]
    bill = legacy.stats["round6_ns"]
    assert not bill["ok"] and bill["reason"] == "NS_CAP_EXCEEDED"
    assert bill["spent_ns"] == bill["limit_ns"] + 1 == 11_000_000_001
    backend = Backend(costs)
    assert not b.opening("fixed_0p8b", public, cat, q, costs, enforce_ns=True)
    run = b.run("fixed_0p8b", public, cat, q, backend, costs, enforce_ns=True)
    assert backend.claimed and not backend.batches
    assert run.stop_reason == "NS_CAP_REJECTED"
    assert run.stats["round6_audit"]["ok"] and not run.stats["round6_ns"]["ok"]
    assert run.stats["round6_ns"]["spent_ns"] == 0 and run.exec_cost == 0
    assert run.stats["round6_ns"]["reason"] == run.stop_reason
    refused = run.waves[-1]["refused_ns"]
    assert len(refused["keys"]) == 3 and refused["room_ns"] == 11_000_000_000
    assert refused["required_ns"] == 11_000_000_001


def test_ns_cap_keeps_exactly_the_paid_prefix():
    # 32 calls at 1.25 followed by three at 1 + 8/3. Round every call
    # up and the cap down, including a non-integer number of nanoseconds.
    public, cat, q, costs = inputs(n=35, cap=51.0000000009)
    backend = Backend(costs)
    result = b.run("fixed_0p8b", public, cat, q, backend, costs, enforce_ns=True)
    bill = result.stats["round6_ns"]
    assert not bill["ok"] and bill["enforced"] and bill["calls"] == 32
    assert bill["spent_ns"] == 40_000_000_000 and bill["limit_ns"] == 51_000_000_000
    assert result.waves[0]["charged_ns"] == result.waves[0]["reserve_ns"] == bill["spent_ns"]
    assert len(backend.batches) == 1
    assert result.waves[1]["refused_ns"]["room_ns"] == 11_000_000_000
    assert all(abs(row["new"]) < 1e-12 and not row["inflight"] for row in result.ledger.values())


def test_native_and_v2_same_endpoint_tariff_and_boundary():
    public, cat, costs = make_domain(3, groups=False, prices=Surface())
    q = QueryContract(budgets=Budgets(exec=11.000000001))
    cfg = Controls(groups=(), tiers=TIERS[:1], widths=(1, 3), upgrades=False)
    native_backend = Endpoint(costs, response(5))
    v2_backend = Endpoint(costs, response(5))
    native = native_run(Job(Requirements(q), cfg), public, cat, costs, native_backend)
    v2 = b.run("fixed_0p8b", public, cat, q, v2_backend, costs, enforce_ns=True)
    assert native.valid and native_backend.used == v2_backend.used and len(v2_backend.used) == 3
    bill = v2.stats["round6_ns"]
    assert bill["ok"] and bill["enforced"] and bill["accounts_ns"] == native.spent_ns
    assert bill["spent_ns"] == bill["limit_ns"] == 11_000_000_001
    assert v2.returned == native.returned


@pytest.mark.parametrize("discount,reason", [(False, "PRICE_BREACH"), (True, "TARIFF_MISMATCH")])
def test_ns_uses_each_receipt_even_when_total_fits(discount, reason):
    class Mispriced(Backend):
        def execute(self, actions):
            reads = list(super().execute(actions))
            # A surcharge on one member cannot hide in a discount on another.
            if not discount:
                reads[0] = replace(reads[0], card_seconds=reads[0].card_seconds + 1e-9)
            reads[1] = replace(reads[1], card_seconds=reads[1].card_seconds - 1e-9)
            return tuple(reads)

    public, cat, q, costs = inputs(n=35, cap=100)
    backend = Mispriced(costs)
    result = b.run("fixed_0p8b", public, cat, q, backend, costs, enforce_ns=True)
    assert len(backend.batches) == 1 and result.stop_reason == reason
    bill = result.stats["round6_ns"]
    assert not bill["ok"] and bill["reason"] == reason and bill["calls"] == 32
    assert bill["spent_ns"] == 40_000_000_000 - int(discount)


def test_comparison_scope_does_not_relabel_other_contracts():
    public, cat, q, costs = inputs()
    for budget in (
        Budgets(exec=210, tune=10),
        Budgets(exec=210, pools=(Pool("invalid", ("exec", "exec"), 210),)),
        Budgets(
            exec=210, units=tuple((k, "count" if k == "tune" else v) for k, v in q.budgets.units)
        ),
    ):
        backend = Backend(costs)
        contract = replace(q, budgets=budget)
        with pytest.raises(ValueError, match="execution-only"):
            b.run("fixed_0p8b", public, cat, contract, backend, costs, enforce_ns=True)
        assert not backend.claimed
    legacy = b.run("fixed_0p8b", public, cat, contract, backend, costs)
    bill = legacy.stats["round6_ns"]
    assert bill["reason"] == "OUTSIDE_NS_SCOPE" and not bill["ok"] and bill["spent_ns"] is None


def test_best_effort_unresolved_scan_differs_from_verification_debt():
    public, cat, costs = make_domain(1, groups=False, prices=Surface())
    q = QueryContract(budgets=Budgets(exec=10))
    cfg = Controls(groups=(), tiers=TIERS[:1], widths=(1, 32), upgrades=False)
    job = Job(Requirements(q), cfg)
    native = native_run(job, public, cat, costs, Endpoint(costs, lambda a: None))
    v2 = b.run(
        "fixed_0p8b", public, cat, q, Endpoint(costs, lambda a: None), costs, enforce_ns=True
    )
    assert not v2.unfulfilled and v2.unverified and v2.returned == native.returned == ()
    assert native.valid and b.valid_for_portfolio(v2)
    assert v2.stats["round6_ns"]["accounts_ns"] == native.spent_ns
    assert not b.valid_for_portfolio(v2, TIERS[:1])
    assert not b.valid_for_portfolio(replace(v2, unfulfilled=[{"reason": "invalid_readout"}]))
    assert not b.valid_for_portfolio(replace(v2, unverified={"x": "verification_unavailable:g"}))
    assert not b.valid_for_portfolio(
        b.run("fixed_0p8b", public, cat, q, Endpoint(costs, lambda a: None), costs)
    )


@pytest.mark.parametrize("guaranteed", [False, True])
def test_support_failure_or_guarantee_breach_stops_before_next_wave(guaranteed):
    class Failed(Backend):
        def execute(self, actions):
            reads = list(super().execute(actions))
            failure = "condition failed" if guaranteed else "SUPPORT_FAILURE: absent"
            reads[0] = replace(reads[0], probabilities=(), overflow=True, error=failure)
            return tuple(reads)

    public, cat, q, costs = inputs(n=35, cap=100)
    be = Failed(costs)
    result = b.run(
        "fixed_0p8b",
        public,
        cat,
        q,
        be,
        costs,
        enforce_ns=True,
        success=TIERS[:1] if guaranteed else (),
    )
    assert len(be.batches) == 1 and result.stats["round6_ns"]["spent_ns"] == 40_000_000_000
    assert result.stop_reason == ("SUCCESS_BREACH" if guaranteed else "SUPPORT_FAILURE")
    assert not b.valid_for_portfolio(result)
