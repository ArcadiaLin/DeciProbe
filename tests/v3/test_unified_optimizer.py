"""End-to-end synthetic checks with no portable snapshot or model service."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.v3_unified.check_path import verify
from experiments.v3_unified.data import Receipts
from experiments.v3_unified.metrics import score
from experiments.v3_unified.settings import Dispatch
from system.v2.contract import Budgets, QueryContract
from system.v3.contract import Contract, UnsupportedContract
from system.v3.unified.domain import Groups, Mapping, Menu, compile_query
from system.v3.unified.estimation import Training, train
from system.v3.unified.planner import Knowledge, Optimizer
from system.v3.unified.selection import Estimate, calibration
from system.v3.unified.session import Session

from . import test_unified_score as s4

NAMES = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")


def instance(coverage="logical_full", *, cap=124, kind="S2", k=None, mask=(0, 2, 3)):
    n = 12
    q = QueryContract(budgets=Budgets(exec=cap / 1e9), limit=k, epsilon_ref=0)
    contract = Contract(q, coverage, objective="min_cost_under_quality")
    mapping = Mapping(3, {t: (1.0, 0.0) for t in range(3)})
    members = tuple(tuple(range(i, i + 4)) for i in range(0, n, 4))
    ids = (11, 22, 33)
    costs = {t: np.full((n, 64), 10 * (t + 1), np.int64) for t in range(4)}
    prices = {
        (t, name): np.full((3, 64), 1 + t if name == kind else 100, np.int64)
        for t in costs
        for name in ("S1", "S2")
    }
    menu = Menu(
        tuple(f"i{i:03}" for i in range(n)),
        np.zeros(n),
        {1: np.arange(n), 2: np.arange(n)[::-1]},
        NAMES,
        costs,
        Groups(members, ids, prices),
    )
    y = (np.arange(n) % 4 == 0) & (kind == "S2")
    s0 = {t: np.where(y, 0.9, 0.05) for t in costs}
    answers = {
        (t, name): ((0.0,) * 3 if name == "S1" else ((0.0, 1.0, 0.0, 0.0, 0.0, 0.0),) * 3)
        for t, name in prices
    }
    raw = Receipts(s0, answers)
    tr = Training("cal", menu, mapping, s0, answers)
    fitted = train(compile_query(contract), tr)
    host = Optimizer(
        contract, menu.restrict(mask), Knowledge(mapping, model=fitted), layout=np.full(3, 4)
    )
    return host, raw


def fit_programs(host, raw):
    rows = []
    for name in host.programs:
        for seed in host.menu.ranks:
            doc = {"split": "cal", "program": name, "seed": seed, "cap": host.cap, "n": host.menu.n}
            if host.reserve(name, seed) > host.cap:
                doc.update(status="unfunded")
            else:
                proxy = Dispatch(raw, host.menu.tiers)
                out = host.run(name, seed, proxy, calibration=True)
                proxy.audit(out)
                verify(host.problem, host.menu, host.knowledge.mapping, raw, out)
                ref = score(host.problem.query, np.asarray(out.result, dtype=int), raw.s0[3] >= 0.5)
                doc.update(verified=True, spent=out.spent, ref=ref, status="frozen")
            rows.append(doc)
    return calibration(rows, tuple(host.menu.ranks))


@pytest.mark.parametrize("kind", ["S1", "S2"])
def test_entire_calibrate_select_dispatch_and_verify_for_native_reductions(kind):
    host, raw = instance(kind=kind)
    estimates = fit_programs(host, raw)
    proxy = Dispatch(raw, host.menu.tiers)
    d, out = host.optimize(1, proxy, seeds=(1, 2), estimates=estimates)
    assert d.selected.startswith("Mixed/group") and d.baseline is not None
    assert d.forecasts[d.selected] == 0
    proxy.audit(out)
    verify(host.problem, host.menu, host.knowledge.mapping, raw, out)
    assert out.waves[0].kind == kind and out.waves[0].tier == 0
    assert out.waves[0].hold == 120 and out.waves[0].fee == 3
    if kind == "S2":
        assert out.result == (0, 4, 8) and out.closed == 9 and out.judged == 3
        assert out.waves[1].purpose == "verify" and out.spent == 33
    else:
        assert out.result == () and out.closed == 12 and out.spent == 3


def test_mandatory_reserve_outranks_mean_and_coverage_controls_menu():
    cheap, raw = instance()
    estimates = fit_programs(cheap, raw)
    smaller, _ = instance(cap=122)
    d, out = smaller.optimize(1, raw, estimates=estimates, seeds=(1, 2))
    assert d.blocked["Mixed/group/1"] == "insufficient completion reserve"
    assert out.spent == 120 and out.judged == 12 and out.closed == 0
    direct, _ = instance("direct_full")
    assert not any("group" in a for a in direct.programs)
    assert all(set(p.tiers) <= set(direct.menu.tiers) for p in direct.programs.values())
    assert any(k.startswith("Capped/0>2") for k in direct.programs)
    assert not any(k.startswith("Capped/0>1") for k in direct.programs)
    # No learned cost or semantic assumption is needed for these two failures.
    for host in (instance("direct_full", cap=119)[0], instance("reference_full", mask=(0, 2))[0]):
        proxy = Dispatch(raw, host.menu.tiers)
        d, out = host.optimize(1, proxy, estimates={})
        assert d.status == "infeasible_direct_cost" and out is None and not proxy.reads


def test_full_with_limit_competes_under_one_quota_and_never_uses_first_fill_as_coverage():
    host, raw = instance(k=1)
    assert "queue" in host.limits
    d, out = host.optimize(2, raw, seeds=(1, 2), estimates=fit_programs(host, raw))
    assert d.selected.startswith("Mixed/group")
    assert out.result == (0,) and out.closed + out.judged == 12
    verify(host.problem, host.menu, host.knowledge.mapping, raw, out)


def test_forecast_not_an_oracle_and_calibration_cannot_be_used_as_an_online_result():
    host, raw = instance()
    name = "Mixed/group/1"
    proxy = Dispatch(raw, host.menu.tiers)
    with pytest.raises(ValueError, match="quality"):
        host.run(name, 1, proxy)
    for bad in (
        Estimate((0.0,), (0.0,), (1.0,), "cal"),
        Estimate((0.0,), (0.0,), (0.0,), "prior_increment_only"),
    ):
        d, out = host.optimize(1, proxy, estimates={name: bad})
        assert out is None and d.status == "unresolved" and name in d.blocked
    assert not proxy.reads
    d = host.select(fit_programs(host, raw), seeds=(1,))
    with pytest.raises(ValueError, match="seed"):
        host.execute(d, 2, proxy)
    d.forecasts[d.selected] = 10.0
    with pytest.raises(ValueError, match="stale"):
        host.execute(d, 1, proxy)
    assert not proxy.reads
    # A shifted test law can break the promised average without giving
    # the execution engine access to those missed positives.
    raw.groups[0, "S2"] = ((1.0, 0.0, 0.0, 0.0, 0.0, 0.0),) * 3
    estimates = {name: Estimate((1.0,), (1.0,), (0.0,), "cal")}
    d, out = host.optimize(1, proxy, estimates=estimates)
    assert out.forecast == 0 and out.result == ()
    assert score(host.problem.query, np.array([], int), raw.s0[3] >= 0.5)["loss"] > 0


def test_calibration_requires_complete_reference_only_panel():
    r = {
        "split": "cal",
        "seed": 1,
        "program": "p",
        "verified": True,
        "status": "frozen",
        "cap": 10,
        "spent": 1,
        "n": 1,
        "ref": {"u": 0, "loss": 0},
    }
    for bad in (
        {**r, "gold": {}},
        {**r, "split": "test"},
        {**r, "spent": 11},
        {**r, "verified": False},
    ):
        with pytest.raises(ValueError):
            calibration([bad], (1,))
    with pytest.raises(ValueError, match="missing"):
        calibration([r], (1, 2))
    with pytest.raises(ValueError, match="duplicate"):
        calibration([r, r], (1,))
    assert not calibration([r, {**r, "seed": 2, "status": "failed"}], (1, 2))


def test_binding_and_changing_admission_are_orthogonal_to_mask():
    host, raw = instance("direct_full")
    for t in (0, 3):
        raw.s0[t][:] = 0.5
    for fp, count in ((1, 12), (5, 0)):
        c = replace(
            host.problem.contract,
            query=replace(host.problem.query, l_fp=fp, epsilon_ref=None),
            coverage="best_effort",
            objective="max_utility_under_budget",
        )
        op = Optimizer(c, host.menu, Knowledge(host.knowledge.mapping))
        name = "B_opt_batch/lexical_0p8b"
        est = Estimate((3.0,), (10.0,), (0.0,), "cal")
        d, out = op.optimize(1, raw, estimates={name: est, "Stripe/lexical/02": est})
        assert d.selected == d.baseline == name and len(out.result) == count
        assert out.spent == 120


@pytest.mark.parametrize("value", [float("nan"), -1.0, 2.0])
def test_invalid_gate_cannot_close_rows_or_freeze_and_failed_attempt_is_billed(value):
    host, raw = instance(kind="S1")
    raw.groups[0, "S1"] = (value,) * 3
    session = Session(host.problem, host.menu, host.knowledge.mapping, 1, raw)
    with pytest.raises(ValueError, match="invalid existence"):
        session.check_groups("S1", 0, [0])
    assert session.spent == 1
    with pytest.raises(ValueError, match="unfinished"):
        session.finish("failed", 0)


def test_score_registration_competes_only_with_matching_calibration_and_authorized_tier():
    p, m = s4.problem(), s4.environment()
    option, reader = s4.bind(p, m)
    cal, _ = s4.bind(p, m, calibration=True)
    knowledge = Knowledge(Mapping(1, {0: (1.0, 0.0)}))
    host = Optimizer(p.contract, m, knowledge, score_options=(option,))
    estimates = {
        "S4/paired": Estimate((4.0,), (6.0,), (0.0,), "cal"),
        "Stop": Estimate((0.0,), (0.0,), (0.0,), "cal"),
    }
    assert host.select(estimates, seeds=[1]).selected == "Stop"
    assert (
        host.select(estimates, seeds=[1], score_keys={"S4/paired": ("other",)}).selected == "Stop"
    )
    d, out = host.optimize(
        1,
        None,
        estimates=estimates,
        score_keys={"S4/paired": cal.policy_key},
        score_readers={"S4/paired": reader},
    )
    assert d.selected == "S4/paired" and d.baseline == "Stop" and len(out.result) == 1
    assert any(w.kind == "S4" for w in out.waves)
    limited = Optimizer(p.contract, m.restrict((1,)), knowledge, score_options=(option,))
    assert "S4/paired" not in limited.programs and "S4/paired" in limited.limits
    with pytest.raises(UnsupportedContract):
        host.execute(host.select({}, seeds=[1]), 1, None)
