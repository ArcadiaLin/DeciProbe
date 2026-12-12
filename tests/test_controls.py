import pytest

from eval import load_custom_bundle
from eval.report import admission_summary, mechanism_comparison
from system.contracts import QueryContract
from system.layer3.controls import extract_control_report
from system.layer3.policies import StaticGroups, StaticS0, StaticScore
from system.runner import audit_trace, run


def fixture(probs, groups=False, entities=False):
    rows = [{"candidate_id": i, "label": int(p > 0.5)} for i, p in probs.items()]
    actions = [
        {"candidate_id": i, "tier": "t", "prob_true": p, "prompt_tokens": 1}
        for i, p in probs.items()
    ]
    if entities:
        for r in rows:
            r["entity_keys"] = list(r["candidate_id"])
    return load_custom_bundle(
        rows,
        actions,
        rates={"t": 1e6},
        groups_df=[
            {
                "tier": "t",
                "structure": "S2",
                "group_key": str(j),
                "member_item_ids": list(probs)[j : j + 2],
                "prompt_tokens": 1,
                "choice_probs": [1, 0, 0, 0],
            }
            for j in range(0, len(rows), 2)
        ]
        if groups
        else None,
        entities_df=[
            {
                "tier": "t",
                "entity_key": e,
                "probs": [int(k == n) for k in range(5)],
                "prompt_tokens": 1,
            }
            for n, e in enumerate("cba")
        ]
        if entities
        else None,
    )


@pytest.mark.parametrize(
    ("kind", "p", "positive"),
    [("equivalence", 0.99, True), ("equivalence", 0.01, False), ("strict_order", 0.99, True)],
)
def test_transitivity_and_negative_bridge(kind, p, positive):
    b, y = fixture({"ab": 0.99, "bc": p, "ac": p, "ca": p})
    q = QueryContract(wave_size=2)
    controls = {
        "closure": {"kind": kind, "pair_map": {i: tuple(i) for i in y.labels}, "basis": "fixture"}
    }
    out = run(q, StaticS0("t"), b, controls=controls)
    audit_trace(out, b)
    assert out.cost == 2 and ("ac" in out.returned) == positive
    assert ("ca" in out.returned) == (positive and kind == "equivalence")
    assert len(out.decisions[2].dependencies) == 2
    comparison = mechanism_comparison(
        out, run(q, StaticS0("t"), b), y, target="closure", property_holds=True, seed=42, n_boot=50
    )
    assert (
        comparison["cost_ratio"] == 0.5
        and admission_summary([comparison])["false_reject_rate"] == 0
    )
    controls["closure"].pop("basis")
    assert run(q, StaticS0("t"), b, controls=controls).cost == 4


def test_probe_and_fuse_repair_do_not_lose_direct_observations():
    b, y = fixture(dict.fromkeys("abcd", 0.99), groups=True)
    policy = StaticGroups("t", "S2", 2)
    q = QueryContract(wave_size=2, budget=6)
    probe = run(
        q, policy, b, controls={"admissions": [{"target": "S2", "mode": "probe", "sample_size": 1}]}
    )
    audit_trace(probe, b)
    stats = extract_control_report(probe)["admissions"]["S2:t:2"]
    assert stats["violations"] == stats["valid_cases"] == 1 and not stats["admitted"]
    assert probe.cost == 5 and set(probe.returned) == y.labels.keys()
    repair = run(q, policy, b, controls={"spot_audit": {"mechanisms": ["S2"], "sample_size": 1}})
    audit_trace(repair, b)
    stats = extract_control_report(repair)["spot_audit"]["S2"]
    assert stats["tripped"] and stats["repair_cost"] == 3 and repair.cost == 6
    assert set(repair.returned) == y.labels.keys()


def test_paid_closure_and_score_admission():
    b, y = fixture({"ab": 0.99, "bc": 0.99, "ac": 0.99}, entities=True)
    for target, policy in [("closure", StaticS0("t")), ("S4", StaticScore("t"))]:
        controls = {"admissions": [{"target": target, "mode": "probe", "sample_size": 1}]}
        if target == "closure":
            controls["closure"] = {
                "kind": "strict_order",
                "pair_map": {i: tuple(i) for i in y.labels},
            }
        r = run(QueryContract(wave_size=1), policy, b, controls=controls)
        audit_trace(r, b)
        stats = extract_control_report(r)["admissions"][target]
        assert stats["probe_cost"] > 0 and stats["admitted"]
        assert set(r.returned) == y.labels.keys()
