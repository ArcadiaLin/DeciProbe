"""The exploratory replay adapter must also be testable without a local snapshot."""

from dataclasses import replace

import pytest

from experiments import v3_pilot as pilot
from experiments.v3_pilot_check import overlap
from system.hardware_cost import HardwareCostSurface, TierCostTable
from system.v2.audit import audit_result
from system.v2.data import TaskData
from system.v3.waves import WIDTHS, Prices, WaveProgram
from tests.v2.v2_synth import LO, TIERS, make_bundle, make_catalog


def fixture():
    groups = []
    for offset in range(0, 40, 8):
        members = tuple(f"c{i:03d}" for i in range(offset, offset + 8))
        for tier in TIERS:
            groups.extend(
                [("S1", tier, members, (0.2, 0.8)), ("S2", tier, members, (0.0, 1.0, *([0.0] * 8)))]
            )
    bundle, _ = make_bundle(groups=groups)
    acts = tuple(
        replace(a, bucket="synth::single::all") if a.kind != "S0" else a for a in bundle.actions
    )
    table = TierCostTable((1000,), WIDTHS, tuple((1.0,) for _ in WIDTHS))
    return (
        TaskData("synth", "cal", "filter", replace(bundle, actions=acts), None, {}, {}, ()),
        make_catalog(),
        HardwareCostSurface("synth", dict.fromkeys(TIERS, table)),
    )


def test_train_on_whole_units_and_no_hidden_test_answers():
    data, cat, surface = fixture()
    with pytest.raises(ValueError, match="remove test observations"):
        pilot.prepare(data, replace(data, split="test"), cat, surface)
    test = replace(data, split="test", bundle=replace(data.bundle, observations=()))
    menus, _, folds, _, _ = pilot.prepare(data, test, cat, surface)
    assert len(menus["wave_direct"]) == 120
    assert len(menus["wave_groups"]) == 150
    for a in menus["wave_groups"]:
        assert len({folds[c] for c in a.action.members}) == 1
        if a.action.kind == "S2":
            assert [p for _, p in a.verify] == [1] + [0] * 7
    with pytest.raises(ValueError, match="calibration"):
        pilot.prepare(test, test, cat, surface)
    ends = {c: (str(i // 8), c) for i, c in enumerate(sorted(folds))}
    join = replace(data, op="join", endpoints=ends)
    rows = pilot.request_inputs("synth", data.bundle.candidates, data.bundle.actions, cat.tiers)
    assert len(set(pilot.fold_map(join, rows).values())) == 5
    ends["c007"] = ("1", "c007")
    with pytest.raises(ValueError, match="crosses"):
        pilot.fold_map(join, rows)
    with pytest.raises(ValueError, match="missing"):
        pilot.request_inputs("synth", data.bundle.candidates, data.bundle.actions[:-1], cat.tiers)


@pytest.mark.parametrize(("kind", "checks"), [("S1", 8), ("S2", 1)])
def test_batch_binding_reserves_then_confirms_the_declared_members(monkeypatch, kind, checks):
    data, cat, surface = fixture()
    monkeypatch.setattr(HardwareCostSurface, "load", lambda _: surface)
    cfg = pilot.config(pilot.TASKS[0], "cal", "wave_groups", pilot.grid.SEEDS[0])
    cfg["query"]["reference"] = cat.reference
    prices = Prices(surface.call_cost)
    singles = {a.members[0]: a for a in data.bundle.actions if a.tier == LO and a.kind == "S0"}
    g = next(a for a in data.bundle.actions if a.kind == kind and a.tier == LO)
    offers = [prices.offer(a, 0) for a in singles.values()]
    offers.append(prices.offer(g, 2, tuple((singles[c], 0.0) for c in g.members)))
    doc = pilot.run_challenger(cfg, data, cat, "wave_groups", tuple(offers), prices).to_json()
    assert audit_result(doc, data.bundle).ok
    review = pilot.Review(data, surface)
    assert review.physical(doc, "wave_groups")["direct"] == checks
    assert doc["waves"][0]["policy"]["reserve"] == 9
    assert doc["ledger"]["exec"]["settled"] == 1 + checks
    doc["waves"][0]["policy"]["reserve"] = 8
    with pytest.raises(ValueError, match="reserve"):
        review.physical(doc, "wave_groups")


def test_wave_tail_replaces_block_that_is_unaffordable_on_an_open_path():
    data, _cat, surface = fixture()
    prices = Prices(surface.call_cost)
    points = {a.members[0]: a for a in data.bundle.actions if a.tier == LO and a.kind == "S0"}
    g = next(a for a in data.bundle.actions if a.kind == "S1" and a.tier == LO)
    rank = {c: i for i, c in enumerate(points)}
    menu = tuple(prices.offer(points[c], 0.2) for c in g.members) + (
        prices.offer(g, 2, tuple((points[c], 0.0) for c in g.members)),
    )
    router = WaveProgram(menu, prices, rank, 4)
    assert router.initial.plan.offers == menu[-1:]
    wave = router.next(4)
    assert router.tail and len(wave.offers) == 4
    assert all(a.action.kind == "S0" for a in wave.offers)
    assert router.next(0) is None


def test_selection_cannot_see_test_or_maximize_each_test_seed():
    b, direct, groups = pilot.adaptive.POOL[0], *pilot.PROGRAMS
    folds = {direct: [2, 2, 2, 2, -1], groups: [1, 1, 1, 1, 1]}
    records = []
    for name in pilot.adaptive.POOL + pilot.PROGRAMS:
        for seed in pilot.grid.SEEDS:
            g = folds.get(name, [0] * 5)
            records.append(
                {
                    "split": "cal",
                    "seed": seed,
                    "program": name,
                    "exec_cost": 1,
                    "realized_utility": sum(g),
                    "fold_gain": g,
                }
            )
    choice = pilot.program_selection(records)
    assert choice["baseline"] == b
    assert choice["expected"] == direct
    assert choice["protected"] == groups
    with pytest.raises(ValueError, match="test"):
        pilot.program_selection([records[0] | {"split": "test"}, *records[1:]])
    test = []
    scores = {b: [0] * 5, direct: [1] * 5, groups: [6, 0, 0, 0, 0]}
    for name, values in scores.items():
        for seed, value in zip(pilot.grid.SEEDS, values, strict=True):
            test.append(
                {
                    "split": "test",
                    "program": name,
                    "seed": seed,
                    "realized_utility": value,
                    "reference": {"utility": value},
                    "gold": {"utility": -value},
                }
            )
    report = pilot.diagnostics(test, choice)
    assert report["programs"]["O"] == groups
    assert report["paired_deltas"]["O-P"]["reference"] == [5, -1, -1, -1, -1]
    with pytest.raises(ValueError, match="incomplete"):
        pilot.diagnostics(test[:-1], choice)


def test_overlap_uses_paid_direct_sets_and_rejects_incompatible_results():
    def record(calls, returned):
        requests = [{"kind": "S0", "tier": t, "members": [c]} for c, t in calls]
        return {"waves": [{"requests": requests}], "returned": returned}

    left = record([("a", "high"), ("b", "low")], ["a", "b"])
    right = record([("a", "low"), ("c", "low")], ["c"])
    labels = {"a": 1, "b": 0, "c": 1}
    assert overlap(left, right, labels) == {
        "shared": 1,
        "changed_tier": 1,
        "shared_delta": 2,
        "other_delta": -3,
    }
    with pytest.raises(ValueError, match="incompatible"):
        overlap(left, record([("a", "high")], []), labels)
    with pytest.raises(ValueError, match="one direct"):
        overlap(left, record([("c", "low"), ("c", "high")], ["c"]), labels)
