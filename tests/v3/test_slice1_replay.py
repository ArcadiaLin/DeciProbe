"""Small public-menu replays, requiring neither Main4 data nor external labels."""

from dataclasses import replace
from pathlib import Path

import pytest

from experiments import v3_slice1 as replay
from experiments.main4.traces import trace_write
from system.hardware_cost import HardwareCostSurface
from system.v2.audit import audit_result
from system.v2.contract import Budgets, QueryContract, ReferenceProtocol
from system.v2.utility import platt
from system.v3.contract import Contract, compile_contract
from system.v3.estimates import paired_samples
from system.v3.physical import freeze
from system.v3.selection import Baseline, baseline_pool, select
from system.v3.waves import Prices
from tests.v2.v2_synth import LO, REF

from .test_pilot import fixture


def setup():
    data, cat, surface = fixture()
    ends = {c.candidate_id: (str(i // 8), str(i)) for i, c in enumerate(data.bundle.candidates)}
    data = replace(data, op="join", endpoints=ends)
    q = QueryContract(
        op="join", budgets=Budgets(exec=95), reference=ReferenceProtocol(**cat.reference)
    )
    return data, cat, surface, q


@pytest.mark.parametrize("coverage", ("logical_full", "direct_full", "reference_full"))
def test_full_host_audit_and_frozen_evidence(monkeypatch, coverage):
    data, cat, surface, q = setup()
    public = replay.public_data(data)
    prices = Prices(surface.call_cost)
    p = compile_contract(
        Contract(replace(q, epsilon_ref=0), coverage, objective="min_cost_under_quality")
    )
    compiled, diag = replay.prepare(p, data, public, cat, prices)
    assert compiled and ("direct+groups" in compiled) == p.may_close
    saved = replay.pilot.config
    monkeypatch.setattr(replay.pilot, "config", lambda _, *args: saved(replay.A.task, *args))
    monkeypatch.setattr(HardwareCostSurface, "load", lambda _: surface)
    for name in compiled:
        forecast = diag["plans"][name]["forecast"]
        doc = replay.execute(
            data, public, p, cat, prices, compiled, name, replay.SEEDS[0], forecast, None
        )
        assert audit_result(doc, data.bundle).ok
        assert not doc["unfulfilled"] and not doc["overruns"]
        assert doc["v3"]["returned"] == doc["returned"]
        assert all(d["status"] in ("judged", "closed") for d in doc["decisions"].values())
        assert doc["ledger"]["exec"]["settled"] <= p.cap
        if coverage == "reference_full":
            assert all(d["best"] == REF for d in doc["decisions"].values())


def test_singleton_group_is_never_dispatched_or_counted_as_paid_verification():
    data, cat, _, _ = setup()
    g = next(a for a in data.bundle.actions if a.kind == "S1")
    singleton = replace(g, members=g.members[:1], tokens=0)
    actions = tuple(a for a in data.bundle.actions if a.kind == "S0") + (singleton,)
    public = replay.public_data(replace(data, bundle=replace(data.bundle, actions=actions)))
    rows = replay.inputs(public, cat)
    assert all(r.action.kind == "S0" for r in rows)
    assert {r.action.members[0] for r in rows} == set(data.endpoints)


def test_hold_out_whole_entities_and_relearn_gains_and_measured_false_closures():
    data, cat, surface, q = setup()
    p = compile_contract(Contract(q))
    higher = compile_contract(Contract(replace(q, l_fp=5)))
    strict = compile_contract(Contract(replace(q, l_fp=5), evidence="reference_only"))
    with pytest.raises(ValueError, match="public"):
        replay.inputs(data, cat)
    public = replay.public_data(data)
    rows = replay.inputs(public, cat)
    folds = replay.folds_for(data)
    assert all(len({folds[c] for c in r.action.members}) == 1 for r in rows)
    with pytest.raises(ValueError, match="calibration"):
        paired_samples(p, replace(data, split="test"), rows, folds, cat, calibrate=platt)
    with pytest.raises(ValueError, match="crosses"):
        paired_samples(p, data, rows, folds | {"c000": -1}, cat, calibrate=platt)
    low, truth = paired_samples(p, data, rows, folds, cat, calibrate=platt)
    high, _ = paired_samples(higher, data, rows, folds, cat, calibrate=platt)
    ref, _ = paired_samples(strict, data, rows, folds, cat, calibrate=platt)
    assert any(a.gain != b.gain for a, b in zip(low, high, strict=True))
    assert all(s.gain == 0 for s in ref if s.inputs.action.tier != REF)
    for s in low:
        a = s.inputs.action
        if a.kind == "S2" and a.tier == REF:
            assert s.verified == (1,) + (0,) * 7
            assert s.loss == 2 * sum(truth[c] for c in a.members[1:])
    programs, _ = replay.prepare(strict, data, public, cat, Prices(surface.call_cost))
    assert all(o.action.tier == REF for opt in programs.values() for o in opt["offers"])


def test_contractual_freeze_can_retain_information_without_qualifying_low_tier():
    _, _, _, q = setup()
    p = compile_contract(Contract(q, evidence="reference_only"))
    decisions = {
        "l": {"status": "judged", "best": LO, "p": 1},
        "r": {"status": "judged", "best": REF, "p": 1},
        "c": {"status": "closed"},
    }
    assert freeze(p, decisions) == ("r",)
    with pytest.raises(ValueError, match="finish"):
        freeze(p, decisions, pending=True)
    with pytest.raises(ValueError, match="finish"):
        freeze(p, decisions, failed=True)


def test_fixed_queue_families_and_incompatible_baselines_are_explicit():
    _, _, _, q = setup()
    p = compile_contract(Contract(q))
    pool, exclusions = baseline_pool(p, replay.STRATEGIES)
    assert len(pool) == 13 + 13 + 11 and len(exclusions) == 2
    assert {b.source for b in pool if b.batching == "B"} == set(replay.STRATEGIES)
    strict = compile_contract(Contract(q, evidence="reference_only"))
    pool, exclusions = baseline_pool(strict, replay.STRATEGIES)
    assert len(pool) == 19 and "B/fixed_0p8b" in exclusions
    assert any(b.source.startswith("interleaved") for b in pool)
    full = compile_contract(
        Contract(replace(q, epsilon_ref=0), "reference_full", objective="min_cost_under_quality")
    )
    pool, _ = baseline_pool(full, replay.STRATEGIES)
    assert len(pool) == 6 and all(b.source.endswith("9b") for b in pool)


def test_selection_applies_the_contract_first_and_refuses_test_or_missing_seeds():
    _, _, _, q = setup()
    p = compile_contract(Contract(q))
    arms = (Baseline("scan", "B"), Baseline("scan", "B_opt_batch"))
    rows = [
        {
            "program": arm,
            "seed": 0,
            "split": "cal",
            "utility": u,
            "loss": 6 - u,
            "exec_cost": c,
            "fold_gain": g,
            "audit_ok": True,
        }
        for arm, u, c, g in (
            ("B/scan", 2, 6, [2, 0]),
            ("B_opt_batch/scan", 3, 8, [3, 0]),
            ("mix", 4, 5, [2, 2]),
        )
    ]

    def pick(problem, records=rows):
        return select(problem, records, (0,), arms, ("mix",))

    assert pick(p)["selected"] == "mix"
    assert pick(compile_contract(Contract(q, risk="protected")))["selected"] == "B_opt_batch/scan"
    with pytest.raises(ValueError, match="calibration"):
        pick(p, [rows[0] | {"split": "test"}, *rows[1:]])
    with pytest.raises(ValueError, match="incomplete"):
        pick(p, rows[:-1])
    full = compile_contract(
        Contract(replace(q, epsilon_ref=3), "direct_full", objective="min_cost_under_quality")
    )
    assert pick(full)["baseline"] == "B_opt_batch/scan"
    assert "B/scan" in pick(full)["blocked"]


def test_cache_is_bound_to_calibration_trace_bytes(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(replay, "SEEDS", (1,))
    out, cache, target = [tmp_path / n for n in ("out", "cache", "target")]
    out.mkdir()
    target.mkdir()
    arm = "B/scan"
    trace = replay.trace_path(out, arm, 1)
    sha = trace_write(trace, {"ok": True})
    rows = [{"split": "cal", "seed": 1, "trace": sha, "program": arm}]
    replay.write_cache(cache, rows, out, {"baseline": arm})
    assert replay.read_cache(cache, [arm], target) == rows
    (cache / trace.name).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="cached"):
        replay.read_cache(cache, [arm], target)


def test_calibrated_fixed_band_meets_reference_loss_on_cal_and_repays_both_stages(monkeypatch):
    data, cat, surface, q = setup()
    public = replay.public_data(data)
    # Force a low-tier mistake for every positive, so the fitted band cannot be empty.
    raw = {a.key for a in data.bundle.actions if a.tier == LO and a.kind == "S0"}
    observations = tuple(
        replace(o, probabilities=(0.99, 0.01)) if o.key in raw else o
        for o in data.bundle.observations
    )
    data = replace(data, bundle=replace(data.bundle, observations=observations))
    p = compile_contract(
        Contract(replace(q, epsilon_ref=0), "direct_full", objective="min_cost_under_quality")
    )
    bands = replay.fixed_bands(p, data, cat)
    with pytest.raises(ValueError, match="calibration"):
        replay.fixed_bands(p, replace(data, split="test"), cat)
    source = f"loss_band_{LO}_lexical"
    prices = Prices(surface.call_cost)
    hold = replay.worst_scan(p, public, prices, bands[source])
    saved = replay.pilot.config
    monkeypatch.setattr(replay.pilot, "config", lambda _, *args: saved(replay.A.task, *args))
    monkeypatch.setattr(HardwareCostSurface, "load", lambda _: surface)
    doc = replay.execute(
        data,
        public,
        p,
        cat,
        prices,
        {},
        f"B_opt_batch/{source}",
        replay.SEEDS[0],
        None,
        hold,
        bands,
    )
    assert audit_result(doc, data.bundle).ok
    assert [s["count"] for s in doc["v3"]["diagnostics"]["stages"]] == [40, 40]
    assert doc["ledger"]["exec"]["settled"] == hold == 80
    assert all(d["best"] == REF for d in doc["decisions"].values())
