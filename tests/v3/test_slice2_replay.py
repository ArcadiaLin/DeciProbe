"""Host and isolation tests. All model receipts and fees here are synthetic."""

from dataclasses import replace
from math import inf, nextafter

import pytest

from experiments import v3_slice2 as replay
from experiments.v3_slice2_audit import audit_path
from experiments.v3_slice2_plans import bind, build_menus, fit_platt
from system.hardware_cost import HardwareCostSurface
from system.v2.audit import audit_result
from system.v2.contract import Budgets
from system.v2.utility import platt
from system.v3.cascade import Band, Choice, Funding
from system.v3.conditional_estimates import Calibration, compile_options, fit_table, fitted_band
from system.v3.contract import Contract, compile_contract
from system.v3.stages import complete, rolling
from system.v3.waves import Prices
from tests.v2.v2_synth import LO, REF

from .test_slice1_replay import setup

s1 = replay.s1
SEED = replay.SEEDS[0]
ALL = Band("all", 0.0, nextafter(1.0, inf))


def host_env(monkeypatch, coverage="logical_full", cap=48, evidence="any_direct"):
    data, cat, surface, q = setup()
    q = replace(q, budgets=Budgets(exec=cap))
    if coverage == "best_effort":
        p = compile_contract(Contract(q, coverage, evidence))
    else:
        p = compile_contract(
            Contract(replace(q, epsilon_ref=10), coverage, evidence, "min_cost_under_quality")
        )
    saved = s1.pilot.config
    monkeypatch.setattr(s1.pilot, "config", lambda _, *args: saved(s1.A.task, *args))
    monkeypatch.setattr(HardwareCostSurface, "load", lambda _: surface)
    return data, cat, Prices(surface.call_cost), p


def roster(data, prices, kind):
    singles = {(a.tier, a.members[0]): a for a in data.bundle.actions if a.kind == "S0"}
    items = []
    for a in data.bundle.actions:
        if a.kind != kind or a.tier != LO:
            continue
        checks = tuple((singles[LO, c], 1.0) for c in a.members) if kind != "S0" else ()
        refs = tuple(singles[REF, c] for c in a.members)
        primary = prices.offer(a, 3, checks, loss=0)
        items.append(Choice(primary, ALL, refs, (1.0,) * len(refs), len(refs)))
    return tuple(items)


def review(p, program, doc, data, cat, prices):
    spec = {a.key: a for a in data.bundle.actions}
    direct = {(a.tier, a.members[0]): a for a in spec.values() if a.kind == "S0"}
    raw = {o.key: o for o in data.bundle.observations}
    return audit_path(p, program, doc, data, cat, prices, raw, spec, direct, SEED)


@pytest.mark.parametrize(
    ("kind", "cap", "primary", "checks", "high"),
    [
        ("S0", 40, 40, 0, 0),
        ("S0", 48, 40, 0, 8),
        ("S1", 48, 5, 40, 3),
        ("S2", 48, 5, 5, 3),
        ("S1", 85, 5, 40, 40),
        ("S2", 85, 5, 5, 5),
    ],
)
def test_full_paid_chain_through_host_and_independent_trace(
    monkeypatch, tmp_path, kind, cap, primary, checks, high
):
    data, cat, fees, p = host_env(monkeypatch, cap=cap)
    opts = roster(data, fees, kind)
    plan = complete(p, opts, fees, capped=cap < 85)
    doc = replay.host.execute(data, s1.public_data(data), p, cat, fees, "mix", plan, SEED, None)
    path = tmp_path / "x.trace"
    s1.trace_write(path, doc)
    doc = s1.trace_read(path)
    assert audit_result(doc, data.bundle).ok
    stats, closed, initial, eligible, done = review(p, plan, doc, data, cat, fees)
    assert stats["exec_cost"] == primary + checks + high <= cap
    assert stats["purposes"].get("verify", 0) == checks
    assert len(eligible) == len(initial) == (checks or primary)
    assert done == high
    assert set(eligible).isdisjoint(closed)
    assert set(doc["v3"]["returned"]).isdisjoint(closed)
    assert doc["v3"]["diagnostics"]["dropped"] == len(eligible) - high
    if kind == "S2":
        assert len(closed) == 35
        assert stats["review_source"] == {"S2": high}
    if cap == 48 and kind == "S2":
        assert complete(p, opts, fees, capped=False) is None
        assert plan.funding == Funding(45, 3, 48, 3, 40)
    wave = next(w for w in doc["waves"] if w.get("requests"))
    wave["policy"]["completion_hold"] -= 1
    with pytest.raises(ValueError, match="suffix"):
        review(p, plan, doc, data, cat, fees)


def test_reject_early_upgrades_wrong_band_and_excess_limit(monkeypatch):
    data, cat, fees, p = host_env(monkeypatch)
    plan = complete(p, roster(data, fees, "S2"), fees, capped=True)
    doc = replay.host.execute(data, s1.public_data(data), p, cat, fees, "mix", plan, SEED, None)
    waves = [w for w in doc["waves"] if w.get("requests")]
    assert [w["requests"][0]["purpose"] for w in waves] == ["group", "verify", "upgrade"]
    for corrupt in ([waves[0], waves[2], waves[1]], waves[:2]):
        with pytest.raises(ValueError):
            review(p, plan, doc | {"waves": corrupt}, data, cat, fees)
    waves[-1]["requests"].reverse()
    waves[-1]["results"].reverse()
    with pytest.raises(ValueError, match="reordered"):
        review(p, plan, doc, data, cat, fees)
    waves[-1]["requests"].reverse()
    waves[-1]["results"].reverse()
    waves[0]["policy"]["bands"][0] = "fake"
    with pytest.raises(ValueError, match="unknown"):
        review(p, plan, doc, data, cat, fees)
    waves[0]["policy"]["bands"][0] = "all"
    doc["v3"]["diagnostics"]["funding"]["limit"] += 1
    with pytest.raises(ValueError, match="limit"):
        review(p, plan, doc, data, cat, fees)


def test_fold_cannot_influence_its_own_platt_bins_joint_counts_or_bands(monkeypatch):
    data, cat, fees, p = host_env(monkeypatch)
    public = s1.public_data(data)
    rows = s1.inputs(public, cat)
    folds = s1.folds_for(data)
    held = {r.action.key for r in rows if folds[r.action.members[0]] == 1}
    observations = tuple(
        replace(o, probabilities=o.probabilities[::-1]) if o.key in held else o
        for o in data.bundle.observations
    )
    other = replace(data, bundle=replace(data.bundle, observations=observations))
    cal = Calibration(data, rows, folds, cat, p)
    changed = Calibration(other, rows, folds, cat, p)
    assert cal.y != changed.y
    original = fit_table(cal, 1, fit_platt, platt)
    assert fit_table(changed, 1, fit_platt, platt) == original
    assert fit_table(changed, 0, fit_platt, platt) != fit_table(cal, 0, fit_platt, platt)
    g = next(r for r in rows if r.action.kind == "S2" and r.action.tier == LO)
    group = replace(g, action=replace(g.action, members=g.action.members[:-1]))
    opts, support = compile_options(p, [group], lambda _: original, fees)
    assert not opts and support["missing_shape"] >= 1
    with pytest.raises(ValueError, match="calibration protocol"):
        Calibration(replace(data, split="test"), rows, folds, cat, p)
    with pytest.raises(ValueError, match="crossing"):
        Calibration(data, rows, {**folds, g.action.members[1]: 5}, cat, p)
    with pytest.raises(ValueError, match="public"):
        build_menus(p, data, data, cat, fees)
    with pytest.raises(ValueError, match="locked"):
        build_menus(p, data, replace(public, split="test"), cat, fees)


def test_closed_positives_enter_joint_loss_and_only_one_witness_can_trigger(monkeypatch):
    data, cat, _, p = host_env(monkeypatch)
    rows, folds = s1.inputs(s1.public_data(data), cat), s1.folds_for(data)
    corpus = Calibration(data, rows, folds, cat, p)
    row = next(r for r in rows if r.action.kind == "S2" and r.action.tier == LO)
    members = row.action.members
    corpus.y.update(dict.fromkeys(members, 1))
    # Supplying the first member's score is sufficient. Any inspection of
    # an unverified score on this path would raise KeyError.
    outcome = corpus.measurements(row, ALL, {LO: {members[0]: 0.0}})
    assert outcome == (2, 14, 1, *([0] * 7), 1, *([0] * 7))
    corpus.verified[row.action.key] = ()
    assert corpus.measurements(row, ALL, {}) == (0, 16, *([0] * 16))
    assert fitted_band(p, [(1.0, 0)], 0).accepts(1)


def test_verification_and_band_membership_can_be_mutually_exclusive(monkeypatch):
    data, cat, fees, p = host_env(monkeypatch)
    rows = s1.inputs(s1.public_data(data), cat)
    corpus = Calibration(data, rows, s1.folds_for(data), cat, p)
    groups = [r for r in rows if r.action.kind == "S1" and r.action.tier == LO]
    for i, r in enumerate(groups):
        opened = i % 2 == 0
        corpus.verified[r.action.key] = tuple(range(8)) if opened else ()
        for c in r.action.members:
            corpus.points[LO][c] = 0.01 if opened else 0.5
    table = fit_table(corpus, None, fit_platt, lambda x, *_: x)
    value = table.values["risk0.5", groups[0].shape]
    assert value[2:10] == (0.6,) * 8
    # P(open)=3/5 and P(in band)=2/5, yet P(open AND in band)=0.
    assert value[10:] == (0,) * 8
    opts, _ = compile_options(p, rows, lambda _: table, fees)
    plans = [
        x
        for x in opts
        if x.first.action.kind == "S1"
        and x.first.action.tier == LO
        and x.band
        and x.band.name == "risk0.5"
    ]
    assert len(plans) == 5
    assert all(x.upgrade_cost == 0 and max(x.trigger) == 0 for x in plans)
    # A learned zero never releases the hard reserve.
    assert complete(p, plans, fees, capped=False) is None
    assert complete(p, plans, fees, capped=True).funding.limit == 3


@pytest.mark.parametrize("evidence", ["any_direct", "reference_only"])
def test_rolling_paid_eligibility_and_cal_fitted_prefix(monkeypatch, evidence):
    data, cat, prices, p = host_env(monkeypatch, "best_effort", 17, evidence)
    public = s1.public_data(data)
    offers = roster(data, prices, "S0")
    plan = rolling(p, offers)
    menus = build_menus(p, data, public, cat, prices)
    variants, _, _ = bind(menus, p, prices)
    assert set(menus.rolling) == {"mix_group", "mix_direct"}
    if evidence == "reference_only":
        assert all(x.band or x.first.action.tier == REF for x in menus.rolling["mix_direct"].direct)
    for program in [plan, variants[f"Capped/{LO}_risk0.5_half"], *menus.rolling.values()]:
        doc = replay.host.execute(data, public, p, cat, prices, "mix", program, SEED, None)
        stats, _, _, fired, done = review(p, program, doc, data, cat, prices)
        assert audit_result(doc, data.bundle).ok and stats["exec_cost"] <= p.cap
        if program is plan:
            assert done == len(fired) == 8
            assert stats["purposes"] == {"scan": 8, "upgrade": 8}
        if evidence == "reference_only":
            assert all(doc["decisions"][c]["best"] == REF for c in doc["v3"]["returned"])


def test_preclearance_transfers_truncation_and_can_fall_back(monkeypatch):
    data, cat, prices, p = host_env(monkeypatch)
    choices = roster(data, prices, "S0")
    name, alt = "Capped/a", "B_opt_batch/reference"
    profile = {"loss_without_cap": 8, "curve": [1, 2, 0, 1, 2]}
    locked = {
        "n": 40,
        "profiles": {name: profile},
        "scores": {alt: {"mean_loss": 0}},
        "selected": name,
        "baseline": alt,
        "requested": [name],
        "backups": [alt],
    }

    def deploy(m):
        prog = complete(p, choices, prices, capped=True, maximum=m)
        return replay.deploy(p, 40, locked, {alt: 0}, {name: prog}, {})

    assert deploy(4)["selected"] == name
    assert deploy(4)["forecasts"][name] == 10
    assert deploy(3)["estimates"][name]["extra_loss_if_clipped"] == 3
    assert deploy(3)["selected"] == alt and name in deploy(3)["rejected"]
    assert replay.deploy(p, 40, locked, {}, {}, {})["selected"] is None
    with pytest.raises(ValueError, match="prior|ex ante"):
        replay.host.execute(
            replace(data, split="test"),
            replace(s1.public_data(data), split="test"),
            p,
            cat,
            prices,
            "mix",
            complete(p, choices, prices, capped=True),
            SEED,
            11,
        )


def test_budget_comparator_is_cal_winner_even_if_not_registered_first(monkeypatch):
    _, _, _, p = host_env(monkeypatch, "best_effort")
    first, winner, selected = "B/fixed_low", "B_opt_batch/lexical", "mix_direct"
    frozen = {
        "n": 40,
        "selected": selected,
        "baseline": winner,
        "requested": [selected, winner],
        "backups": [first, winner],
    }
    pool = {first: None, winner: None}
    route = replay.deploy(p, 40, frozen, pool, {selected: object()}, {})
    assert route["selected"] == selected
    assert route["baseline"] == winner
    assert route["names"] == [selected, winner]
    assert replay.deploy(p, 40, frozen, pool, {}, {})["selected"] == winner
    assert replay.deploy(p, 40, frozen, {first: None}, {}, {})["selected"] == first


def test_no_cal_incumbent_is_explicit_not_a_zero_cost_policy(monkeypatch):
    _, _, _, p = host_env(monkeypatch)
    assert replay.select_programs(p, [], (), ())["selected"] is None
    rows = [
        {
            "program": "mix",
            "seed": seed,
            "split": "cal",
            "utility": 8,
            "exec_cost": 10,
            "loss": 1,
            "audit_ok": True,
        }
        for seed in replay.SEEDS
    ]
    chosen = replay.select_programs(p, rows, (), ("mix",))
    assert chosen["selected"] == "mix" and chosen["baseline"] is None
    with pytest.raises(ValueError, match="calibration"):
        replay.select_programs(p, rows[:-1], (), ("mix",))
    with pytest.raises(ValueError, match="calibration"):
        replay.select_programs(p, [dict(r, split="test") for r in rows], (), ("mix",))


def test_selection_binds_all_contracts_caps_inputs_and_calibration_artifacts(tmp_path):
    keys = (*replay.CASES, *replay.CUTS)
    inputs = {"frozen_sources": "synthetic"}
    replay.write(tmp_path / "manifest.json", {"inputs": inputs})
    checks = {}
    for k in keys:
        folder = tmp_path / "cal" / k
        folder.mkdir(parents=True)
        checks[k] = {
            "records": replay.store_or_verify(folder, "records.json", [], False),
            "plans": replay.store_or_verify(folder, "planning.json", {"k": k}, False),
        }
    lock = {
        "inputs": replay.digest(inputs),
        "choices": dict.fromkeys(keys),
        "caps": {"A_low": 1, "A_mid": 3},
        "checks": checks,
        "external_labels_sha256": {},
    }
    replay.write(tmp_path / "selection.json", lock)
    (tmp_path / "selection.sha256").write_text(replay.file_hash(tmp_path / "selection.json"))
    assert replay.check_lock(tmp_path, inputs) == lock
    with pytest.raises(ValueError, match="changed"):
        replay.check_lock(tmp_path, {})
    (tmp_path / "cal" / "A_mid" / "planning.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        replay.check_lock(tmp_path, inputs)
