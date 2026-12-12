"""Optional CPU-only checks against local, previously examined development artifacts."""

from statistics import mean

import pytest

from eval import load_e16_e17_bundle
from eval.loaders import ROOT
from eval.metrics import OBJECTIVES, evaluate
from system.contracts import QueryContract
from system.layer3.gates import ExistenceGate
from system.layer3.policies import (
    AdaptiveWaveJoint,
    Option,
    ProbeThenFreeze,
    StaticGroups,
    StaticS0,
    StaticScore,
)
from system.runner import run

pytestmark = pytest.mark.skipif(
    not (ROOT / "e17-operator-structure/protocol.json").exists(),
    reason="local E16/E17 development outputs not installed",
)


def test_q068_4b_4():
    tier = "tdec_4b"
    b, y = load_e16_e17_bundle("semceb_Q068", tiers=[tier])
    for w in OBJECTIVES.values():
        contract = QueryContract(wave_size=512, weights=w)
        baseline = run(contract, StaticS0(tier), b)
        replay = run(contract, StaticGroups(tier, "S2", 4), b)
        assert set(replay.returned) == set(baseline.returned)
        assert replay.cost == pytest.approx(57.36959110647956)
        assert baseline.cost == pytest.approx(76.57246067071453)
        assert sum(a.kind == "S0" for w in replay.traces for a in w.dispatched) == 820
        if w == OBJECTIVES["U_bal"]:
            m = evaluate(replay, y, reference=baseline)
            assert (m.tp, m.fp, m.fn, m.paired_delta) == (191, 2, 1, 0)
    existence = run(QueryContract(), StaticGroups(tier, "S1", 4), b, s1_gate=ExistenceGate(0.3))
    assert existence.cost == pytest.approx(59.55467306639425)
    assert sum(a.kind == "S0" for w in existence.traces for a in w.dispatched) == 1095


def test_q083_pilot_120():
    forced = []
    pilot = []
    contract = QueryContract(wave_size=4096)
    for tier in ("tdec_0p8b", "tdec_2b", "tdec_9b"):
        b, _ = load_e16_e17_bundle("semceb_Q083", tiers=[tier])
        base = run(contract, StaticS0(tier), b)
        if tier == "tdec_9b":
            adaptive = run(
                QueryContract(), AdaptiveWaveJoint((Option(tier), Option(tier, "S2", 4))), b
            )
            assert adaptive.traces[0].dispatched[0].kind == "S2"
            assert adaptive.traces[-1].dispatched[0].kind == "S0"
            assert adaptive.cost < 1.05 * base.cost
        for k in (4, 8):
            forced.append(run(contract, StaticGroups(tier, "S2", k), b).cost / base.cost)
            for seed in range(20261211, 20261231):
                replay = run(contract, ProbeThenFreeze(tier, "S2", k, seed=seed), b)
                assert replay.returned == base.returned
                assert any(t.reason == "pilot exit to S0" for t in replay.traces)
                assert sum(a.kind == "S0" for w in replay.traces for a in w.dispatched) == 3540
                pilot.append(replay.cost / base.cost)
    assert mean(forced) == pytest.approx(1.4736532471418002)
    assert mean(pilot) == pytest.approx(1.0209284161497973)


def test_q064_entity_atoms():
    tier = "tdec_2b"
    b, y = load_e16_e17_bundle("semceb_Q064", tiers=[tier])
    q = QueryContract()
    r = run(q, StaticScore(tier), b, admissions={"S4": "given ordinal rubric"})
    assert len(r.decisions) == 870
    assert evaluate(r, y).utility == 260
    assert sum(a.kind == "S4" for t in r.traces for a in t.dispatched) == 30
    assert sum(a.kind == "S0" for t in r.traces for a in t.dispatched) == 350
    assert r.cost / run(q, StaticS0(tier), b).cost == pytest.approx(0.409, abs=0.0005)


def test_biodex_development_prefix():
    b, y = load_e16_e17_bundle("biodex_reaction", tiers=["tdec_2b"])
    assert len(b.candidates) == len(y.labels) == 12500
    assert len(set(y.clusters.values())) == 125


def test_frozen_partition_group_preservation():
    from system.layer1.partitions import (
        ActionBucketPartition,
        QuantilePartition,
        ZeroBucketPartition,
    )

    cases = (
        ("semceb_Q068", ZeroBucketPartition("bm25", 4)),
        ("fever_supports", QuantilePartition("bge_m3_cos", 4)),
        ("enron_entity", QuantilePartition("bm25", 4, merge=(("0", "1", "2"),))),
        ("enron_entity", ActionBucketPartition()),
    )
    q = QueryContract(wave_size=4096)
    for task, part in cases:
        b, _ = load_e16_e17_bundle(task, tiers=["tdec_2b"])
        single = run(q, StaticGroups("tdec_2b", "S2", 4), b)
        split = run(q, StaticGroups("tdec_2b", "S2", 4), b, partitioner=part)
        n_single = sum(a.kind == "S2" for w in single.traces for a in w.dispatched)
        n_split = sum(a.kind == "S2" for w in split.traces for a in w.dispatched)
        assert n_single == n_split > 0


def test_join_metadata_only_covers_frozen_ids():
    from eval import load_pair_map

    for task in ("semceb_Q068", "semceb_Q064"):
        bundle, _ = load_e16_e17_bundle(task, tiers=["tdec_4b"])
        pairs = load_pair_map(bundle)
        assert set(pairs) == {c.candidate_id for c in bundle.candidates}
        assert len(set(pairs.values())) == len(pairs)


@pytest.mark.parametrize("tier", ["tdec_2b", "tdec_4b"])
def test_q064_study_cal_only_forecast_and_audited_arms(tmp_path, tier):
    import json

    from eval.study import execute

    data = {"task_id": "semceb_Q064", "tiers": [tier, "tdec_9b"]}
    plan = {
        "data": data,
        "forecast": {"training": [data], "samples": 8},
        "query": {"budget": 1, "limit": 10, "wave_size": 32},
        "arms": {
            "base": {"policy": {"name": "StaticS0", "tier": tier}},
            "joint": {
                "policy": {
                    "name": "GlobalWaveJoint",
                    "options": [
                        {"tier": tier},
                        {"tier": tier, "structure": "S4"},
                        {"tier": "tdec_9b"},
                    ],
                    "forecaster": "$forecast",
                },
                "admissions": {"S4": "development regression"},
            },
            "probe": {
                "policy": {"name": "StaticScore", "tier": tier},
                "controls": {
                    "admissions": [
                        {"target": "S4", "mode": "probe", "probe_tier": tier, "sample_size": 2}
                    ]
                },
            },
            "quota": {
                "policy": {"name": "QuotaScan", "tier": tier, "order": "proxy"},
                "audit": {"target": "soft", "seed": 42},
                "audit_reserve": 0.25,
            },
        },
        "comparisons": [
            {
                "trial": "probe",
                "baseline": "base",
                "target": "S4",
                "endpoints": "manifest",
                "seed": 1,
                "n_boot": 20,
            }
        ],
    }
    root = tmp_path / "study"
    execute(plan, root)
    rows = json.loads((root / "cell-0" / "results.json").read_text())
    assert all(0 < r["cost"] <= 1 and r["budget_mode"] == "replay_estimate" for r in rows)
    info = rows[2]["comparisons"]["base"]["admission"]
    if tier == "tdec_2b":
        assert info["probe_cost"] > 0
    else:
        assert info["probe_cost"] == 0 and info["reason"] == "insufficient S4 probe pairs"
        assert rows[2]["cost"] == rows[0]["cost"]
    assert rows[3]["audit"]["covered"]
    assert (root / "forecast.json").is_file()
