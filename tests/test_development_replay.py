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
