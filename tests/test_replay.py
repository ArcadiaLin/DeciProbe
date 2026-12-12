import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from eval import load_custom_bundle
from eval.metrics import evaluate, summarize
from system.catalog import BudgetLedger
from system.contracts import Plan, Proposal, QueryContract
from system.layer1.partitions import (
    LengthComplexityPartition,
    QuantilePartition,
    SparseClusterPartition,
    ZeroBucketPartition,
)
from system.layer1.views import ResolvedRuleView
from system.layer2.backends.replay import ReplayBackend
from system.layer3.admission import QueryConstraints
from system.layer3.gates import SelectiveVerifyGate
from system.layer3.policies import (
    AdaptiveWaveJoint,
    Option,
    ProbeThenFreeze,
    StaticGroups,
    StaticS0,
    StaticScore,
)
from system.runner import export_trace, registry, run, verify_trace


def data(
    probs=(0.95, 0.1, 0.7, 0.1), choices=(0.01, 0.97, 0.01, 0.01), tokens=(2, 2, 2, 2), kind="S2"
):
    rows = [
        {
            "candidate_id": str(i),
            "label": i % 2,
            "prior": 0.99,
            "feature": i,
            "total_char_len": i,
            "constraint_cnt": i,
        }
        for i in range(len(probs))
    ]
    s0 = [
        {"candidate_id": str(i), "tier": "t", "prob_true": p, "prompt_tokens": tokens[i]}
        for i, p in enumerate(probs)
    ]
    groups = [
        {
            "tier": "t",
            "structure": kind,
            "member_item_ids": [str(i), str(i + 1)],
            "group_key": str(i),
            "choice_probs": choices,
            "p_group_positive": 0.01,
            "prompt_tokens": 1,
        }
        for i in range(0, len(rows), 2)
    ]
    return rows, s0, groups


def load(*args, **kwargs):
    return load_custom_bundle(
        *data(*args, **kwargs),
        rates={"t": 1e6},
        feature_columns=("feature", "total_char_len", "constraint_cnt"),
    )


def actions(r):
    return [a for w in r.traces for a in w.dispatched]


def test_s0_utility_and_both_recall_denominators():
    bundle, truth = load()
    q = QueryContract(limit=1)
    result = run(q, StaticS0("t"), bundle)
    assert result.returned == ("0",)
    assert result.cost == 8
    assert [d.probability for d in result.decisions] == [0.95, 0.1, 0.7, 0.1]
    measured = evaluate(result, truth)
    assert measured.utility == -2 and measured.fp == 1 and measured.shortage == 1
    assert measured.recall == measured.quota_recall == 0
    assert measured.objectives["U_hp"] == -6
    good = run(q, StaticS0("t"), load(probs=(0.2, 0.9, 0.2, 0.2))[0])
    m = evaluate(good, truth, proxy=truth)
    assert m.recall == 0.5 and m.quota_recall == 1 and m.proxy_delta == 0


def test_hidden_fields_and_undispatched_scores():
    rows, point, groups = data()
    b, _ = load_custom_bundle(rows, point, groups, rates={"t": 1e6})
    for r in rows:
        r.update(label=1 - r["label"], witness_true_index=4)
    point[-1]["prob_true"] = 1
    groups[1]["choice_probs"] = [1, 0, 0, 0]
    changed, _ = load_custom_bundle(rows, point, groups, rates={"t": 1e6})
    q = QueryContract(budget=2, wave_size=1)
    assert run(q, StaticS0("t"), b) == run(q, StaticS0("t"), changed)
    assert "label" not in repr(changed)
    with pytest.raises(ValueError):
        load_custom_bundle(rows, point, rates={"t": 1}, feature_columns=["label"])
    backend = ReplayBackend(b)
    a = b.actions[-1]
    with pytest.raises(PermissionError):
        backend.read(a.key)
    with pytest.raises(PermissionError):
        backend.execute((replace(a, members=a.members[::-1]),))
    assert backend.execute((a,))[0] == backend.read(a.key)
    with pytest.raises(PermissionError):
        backend.execute((a,))
    with pytest.raises(ValueError):
        ReplayBackend(replace(b, observations=b.observations[:-1]))


def test_pilot_exit_reuses_s0():
    b, _ = load(choices=(0, 0, 0, 1))
    out = run(QueryContract(), ProbeThenFreeze("t", "S2", 2, cap=1), b)
    assert out.returned == ("0", "2")
    assert out.cost == 9
    assert len(actions(out)) == len({a.key for a in actions(out)}) == 5
    assert [w.reason for w in out.traces] == ["pilot", "pointwise verification", "pilot exit to S0"]


def test_witness_never_bypasses_verification():
    b, _ = load(probs=(0.1, 0.95, 0.2, 0.9))
    out = run(QueryContract(allow_prior=True), StaticGroups("t", "S2", 2), b)
    assert not out.returned
    assert out.cost == 6
    assert all(d.source in ("S0", "S2:closed") for d in out.decisions)
    gate = SelectiveVerifyGate()
    assert gate.decide(0.90, (0.05, 0.03), 0.02) == (0, 1)
    assert gate.decide(0.91, (0.04, 0.03), 0.02) == ()
    assert gate.decide(0.4, (0.55, 0.03), 0.02) == (0,)
    assert gate.decide(0.1, (0.5, 0.2), 0.2) == (0, 1)


def test_score_partial_billing_and_dependencies():
    rows, points, _ = data()
    for item, keys in zip(rows, ("ab", "ac", "ad", "aa")):
        item["entity_keys"] = list(keys)
    atoms = [
        {
            "tier": "t",
            "entity_key": x,
            "probs": [0, 0, 0, 0, 1] if x == "a" else [1, 0, 0, 0, 0],
            "prompt_tokens": 2,
        }
        for x in "abcd"
    ]
    b, _ = load_custom_bundle(rows, points, entities_df=atoms, rates={"t": 1e6})
    assert run(QueryContract(), StaticScore("t"), b).cost == 0
    out = run(QueryContract(budget=4), StaticScore("t"), b, admissions={"S4": "declared"})
    assert out.cost == 4 and out.returned == ("0",)
    assert [a.entity_key for a in actions(out)] == ["a", "b"]
    assert len(out.decisions[0].dependencies) == 2
    assert out.decisions[1].source == "prior"
    assert len(out.pending) == 1
    full = run(QueryContract(), StaticScore("t"), b, admissions={"S4": "declared"})
    assert full.cost == 10  # 4 atoms and one tie fallback


def test_budget_tail_and_actual_branch():
    b, y = load(tokens=(5, 2, 5, 2))
    policy = StaticGroups("t", "S2", 2)
    empty = run(QueryContract(budget=2), policy, b)
    assert empty.cost == 0 and not empty.returned
    out = run(QueryContract(budget=3), policy, b)
    assert out.cost == 1 and not out.returned and out.pending
    assert out.traces[0].reserved.committed == 2
    assert out.traces[0].reserved.new == 1
    assert out.traces[0].settled.committed == 0
    assert evaluate(out, y).unjudged == 3


def test_overlap_evidence_and_s1_bypass():
    class Overlap:
        def __init__(self, kind):
            self.kind = kind

        def propose_wave(self, s, c, q):
            if s.wave == 0:
                return Proposal((c.point["t", "0"],), "probe")
            return StaticGroups("t", self.kind, 2).propose_wave(s, c, q)

    for kind in ("S1", "S2"):
        b, _ = load(kind=kind, choices=(1, 0, 0, 0))
        out = run(QueryContract(), Overlap(kind), b)
        assert out.returned == ("0",)
        assert [a.kind for a in actions(out)].count("S0") == (2 if kind == "S1" else 1)
        assert not any(a.kind == "S1" and "0" in a.members for a in actions(out))


def test_all_constraints_and_no_feasible_plan():
    state = SimpleNamespace(available=100)
    plans = [Plan("a", 20, 92, -8), Plan("b", 35, 96, -4), Plan("c", 50, 99, -1)]
    checker = QueryConstraints()
    assert checker.select(plans, state, QueryContract(25)).name == "a"
    assert checker.select(plans, state, QueryContract(utility_floor=96)).name == "b"
    assert checker.select(plans, state, QueryContract(55, epsilon=4)).name == "c"
    assert checker.select(plans, state, QueryContract(25, epsilon=4)) is None
    assert checker.select([Plan("ref", 1, paired_delta=0)], state, QueryContract(epsilon=0))
    b, y = load()
    q = QueryContract(2, epsilon=0, reference="t")
    infeasible = run(q, AdaptiveWaveJoint((Option("t", paired_delta=0),)), b)
    assert infeasible.stop_reason == "infeasible"
    assert infeasible.predicted_feasible is False
    unknown = run(q, StaticS0("t"), b)
    assert unknown.stop_reason == "unknown utility"
    base = run(QueryContract(), StaticS0("t"), b)
    report = summarize([evaluate(infeasible, y, reference=base), evaluate(unknown, y)])
    assert report["runs"] == 2 and report["predicted_infeasible"] == 1 and report["unknown"] == 1


def test_ledger():
    ledger = BudgetLedger(6)
    assert ledger.reserve("x", 2, 3)
    assert not ledger.reserve("y", 2)
    ledger.dispatch()
    assert ledger.balance.inflight == 2 and ledger.balance.new == 0
    ledger.settle("x", 2)
    ledger.release("x")
    assert ledger.available == 4
    with pytest.raises(ValueError):
        ledger.reserve("x", 0.1)


def test_data_formats_registry_and_export(tmp_path):
    rows, point, groups = data()
    path = tmp_path / "points.parquet"
    pd.DataFrame(point).to_parquet(path)
    file = tmp_path / "groups.jsonl"
    file.write_text("".join(json.dumps(g) + "\n" for g in groups))
    b, y = load_custom_bundle(pd.DataFrame(rows), path, file, rates={"t": 1e6})
    assert (b, y) == load_custom_bundle(
        {r["candidate_id"]: r for r in rows}, point, groups, rates={"t": 1e6}
    )
    config = tmp_path / "run.yml"
    config.write_text("policy: {name: StaticGroups, tier: t, k: 2}\ns2_gate: SelectiveVerifyGate\n")
    out = run(QueryContract(), bundle=b, **registry.from_yaml(config))
    export_trace(out, tmp_path / "result.json")
    doc = json.loads((tmp_path / "result.json").read_text())
    assert doc["cost"] == 6 and len(doc["traces"]) == 2
    assert verify_trace(tmp_path / "result.json", bundle=b, **registry.from_yaml(config)) == out
    with pytest.raises(ValueError, match="diverged"):
        verify_trace(tmp_path / "result.json", StaticS0("t"), b)


def test_rules_partitions_and_adaptive_exit():
    b, _ = load(choices=(0, 0, 0, 1))
    for partitioner in (
        QuantilePartition("feature"),
        ZeroBucketPartition("feature"),
        LengthComplexityPartition(),
        SparseClusterPartition("feature"),
    ):
        r = run(
            QueryContract(),
            StaticS0("t"),
            b,
            partitioner=partitioner,
            rule_view=ResolvedRuleView(
                lambda c: False if c.candidate_id == "0" else None, "rule-v1"
            ),
        )
        assert r.cost == 6 and r.returned == ("2",)
    out = run(QueryContract(wave_size=1), AdaptiveWaveJoint(), b)
    assert [a.kind for a in actions(out)] == ["S2", "S0", "S0", "S0", "S0"]
    assert out.cost == 9


def test_joint_selection_switches_tier_by_contract():
    rows, points, groups = data()
    # Higher expected utility and higher cost on tier u.
    b, _ = load_custom_bundle(
        rows, points + [dict(r, tier="u") for r in points], groups, rates={"t": 1e6, "u": 2e6}
    )
    policy = AdaptiveWaveJoint(
        (Option("t", utility=4, paired_delta=-1), Option("u", utility=5, paired_delta=0))
    )
    cases = [
        (QueryContract(budget=10), "t"),
        (QueryContract(utility_floor=4), "t"),
        (QueryContract(20, epsilon=1), "u"),
        (QueryContract(20, utility_floor=4), "u"),
    ]
    for query, tier in cases:
        r = run(query, policy, b)
        assert {a.tier for a in actions(r)} == {tier}
        assert r.predicted_feasible is True
        assert len(r.traces[0].alternatives) == 2


def test_inflight_and_invalid_output_billing():
    rows, point, groups = data()
    groups[0]["invalid"] = True
    groups[1]["overflow"] = True
    b, _ = load_custom_bundle(rows, point, groups, rates={"t": 1e6})
    r = run(QueryContract(), StaticGroups("t", "S2", 2), b)
    assert r.cost == 9 and r.returned == ("0", "2")
    assert len(r.traces[0].observations) == 2


def test_replace_combiner_and_s4_adaptive():
    rows, point, _ = data()
    for r in rows:
        r["entity_keys"] = ["left", "right"]
    atoms = [
        {"tier": "t", "entity_key": e, "probs": [1, 0, 0, 0, 0], "prompt_tokens": 1}
        for e in ("left", "right")
    ]
    b, _ = load_custom_bundle(rows, point, entities_df=atoms, rates={"t": 1e6})

    class Always:
        def combine(self, left, right):
            return 0.9, False

    policy = AdaptiveWaveJoint((Option("t"), Option("t", "S4")))
    out = run(QueryContract(), policy, b, combiner=Always(), admissions={"S4": "declared"})
    assert out.cost == 2 and len(out.returned) == 4


def test_uncharged_prior_and_budget_zero():
    b, _ = load()
    for allow in [True, False]:
        result = run(QueryContract(budget=0, limit=1, allow_prior=allow), StaticS0("t"), b)
        assert result.returned == (("0",) if allow else ())
        assert result.cost == 0


def test_missing_coverage_is_not_an_implicit_pointwise_run():
    b, _ = load()
    for policy in (StaticGroups("t", "S2", 8), StaticScore("t"), StaticS0("unavailable")):
        out = run(QueryContract(), policy, b, admissions={"S4": "given"})
        assert out.stop_reason == "no coverage"
        assert not actions(out) and out.predicted_feasible is False


def test_proxy_preserves_all_decisions_before_limit():
    from eval.metrics import frozen_proxy

    b, y = load()
    q = QueryContract(limit=1)
    base = run(q, StaticS0("t"), b)
    proxy = frozen_proxy(base, "t")
    assert sum(proxy.labels.values()) == 2
    assert evaluate(base, y, proxy=proxy).proxy_delta == 0
    with pytest.raises(ValueError):
        frozen_proxy(base, "other")
    overspent = replace(base, contract=replace(q, budget=6))
    stats = summarize([evaluate(base, y), evaluate(overspent, y)])
    assert stats["mean_overspend"] == 1 and stats["budget_violation_rate"] == 0.5


def test_curves_reservation_and_committed_lifecycle():
    b, y = load(tokens=(2, 2, 2, 2))
    under = run(
        QueryContract(budget=4),
        StaticS0("t"),
        b,
        curves={("t", "S0"): lambda tok: 0.5 * tok},
    )
    m = evaluate(under, y)
    assert under.cost == 8 and m.overspend == 4 and m.feasible is False
    over = run(
        QueryContract(budget=5),
        StaticS0("t"),
        b,
        curves={("t", "S0"): lambda tok: 3.0 * tok},
    )
    assert over.cost == 0 and over.stop_reason == "budget exhausted"
    staged = run(QueryContract(budget=10, wave_size=1), StaticGroups("t", "S2", 2), b)
    assert staged.traces[0].settled.committed == 2
    assert staged.traces[1].reserved.new == 2 and staged.traces[1].settled.committed == 0
    assert staged.cost == 6


def test_adaptive_partition_isolation_tight_budget_and_thresholds():
    rows, pts, groups = data(choices=(0.80, 0.16, 0.02, 0.02))
    both = pts + [dict(r, tier="u") for r in pts]
    b, _ = load_custom_bundle(
        rows,
        both,
        groups,
        rates={"t": 1e6, "u": 1.1e6},
        feature_columns=("feature",),
    )
    tight = run(
        QueryContract(budget=3, wave_size=1),
        AdaptiveWaveJoint((Option("t", utility=1.0), Option("u", utility=50.0))),
        b,
    )
    assert [a.tier for a in actions(tight)] == ["u"]
    part = SparseClusterPartition("feature", threshold=1.0)
    multi = run(
        QueryContract(wave_size=10),
        AdaptiveWaveJoint((Option("t", "S2", 2, thresholds=(0.75, 0.90)), Option("u"))),
        b,
        partitioner=part,
    )
    assert multi.traces[0].dispatched[0].kind == "S2"
    assert len(multi.traces[0].dispatched) == 1
    assert multi.traces[0].estimate.cost < 4
    s1_b, _ = load(kind="S1")
    s1_open = run(
        QueryContract(),
        AdaptiveWaveJoint((Option("t", "S1", 2, thresholds=0.005),)),
        s1_b,
    )
    assert sum(a.kind == "S0" for a in actions(s1_open)) == 4


def test_dependency_cleanup_triggered_by_and_reference_check():
    from system.catalog import Catalog
    from system.layer1.partitions import SinglePartition
    from system.layer3.state import ControllerState

    b, _ = load()
    out = run(QueryContract(), StaticGroups("t", "S2", 2), b)
    s2_key = out.traces[0].dispatched[0].key
    d0, d1 = out.decisions[0], out.decisions[1]
    assert d0.source == "S0" and s2_key not in d0.dependencies and d0.triggered_by == (s2_key,)
    assert d1.source == "S2:closed" and d1.dependencies == (s2_key,)
    cat = Catalog(b.actions)
    items = {c.candidate_id: c for c in b.candidates}
    st = ControllerState(items, SinglePartition().partition(b.candidates, {}, cat))
    st.update(d1)
    assert st.affected(s2_key) == {"1"}
    st.update(replace(d1, source="S0", dependencies=(cat.point["t", "1"].key,)))
    assert st.affected(s2_key) == set()
    both = [
        {"candidate_id": str(i), "tier": t, "prob_true": 0.5, "prompt_tokens": 1}
        for t in ("t", "u")
        for i in range(4)
    ]
    b2, y2 = load_custom_bundle(data()[0], both, rates={"t": 1e6, "u": 1e6})
    trial = run(
        QueryContract(epsilon=1.0, reference="u"),
        AdaptiveWaveJoint((Option("t", paired_delta=0.0),)),
        b2,
    )
    wrong_ref = run(
        QueryContract(epsilon=1.0, reference="u"),
        StaticS0("t"),
        b2,
        forecast=Plan("t", 4, paired_delta=0.0),
    )
    with pytest.raises(ValueError, match="contract.reference"):
        evaluate(trial, y2, reference=wrong_ref)
