import json

import pytest

from eval import load_custom_bundle
from eval.report import certificate_summary, reliability
from eval.study import execute, paired_family, run_cell
from system.contracts import QueryContract
from system.layer3.policies import StaticGroups, StaticS0


def inputs():
    return {
        "candidates_df": [{"candidate_id": str(i), "label": int(i == 1)} for i in range(4)],
        "s0_df": [
            {
                "tier": t,
                "candidate_id": str(i),
                "prompt_tokens": c,
                "prob_true": 0.95 if i == 1 else 0.05,
            }
            for t, c in [("t", 1), ("tdec_9b", 2)]
            for i in range(4)
        ],
        "groups_df": [
            {
                "tier": "t",
                "group_key": str(i),
                "member_item_ids": [str(i), str(i + 1)],
                "structure": "S2",
                "choice_probs": [0, 1, 0, 0],
                "prompt_tokens": 1,
            }
            for i in (0, 2)
        ],
        "rates": {"t": 1e6, "tdec_9b": 1e6},
    }


def test_paired_arms_audit_cost_and_group_failures(tmp_path):
    b, y = load_custom_bundle(**inputs())
    arms = {
        "base": {
            "policy": StaticS0("t"),
            "setup_cost": 1.0,
            "audit_reserve": 2,
            "audit": {"seed": 1},
        },
        "s2": {"policy": StaticGroups("t", "S2", 2)},
    }
    results = run_cell(
        b,
        y,
        QueryContract(budget=8, limit=1),
        arms,
        static=["base"],
        penalty=1,
        directory=tmp_path / "study",
    )
    base, trial = results
    assert base["cost"] == sum(base["costs"].values()) == 7
    assert base["audit"]["status"] == "certified"
    assert certificate_summary([base["audit"]])["false_rate"] == 0
    assert trial["counts"]["witness_missed_items"] == 1 and trial["counts"]["empty_open"] == 1
    assert trial["penalized_regret"] == 2 and trial["unfilled"] == 1
    family = paired_family(
        results + [r | {"task": "second"} for r in results], "base", ["s2"], seed=10, n_boot=30
    )
    assert family["s2"][0].difference == -2


def test_matrix_premise_and_ablation_records(tmp_path):
    ext = tmp_path / "llm.json"
    ext.write_text(json.dumps({"0": 0.2, "1": 0.8, "2": 0.2, "3": 0.2}))
    plan = {
        "data": inputs(),
        "arms": {
            "s": {"policy": {"name": "StaticS0", "tier": "t"}},
            "adaptive": {"policy": {"name": "GlobalWaveJoint"}},
        },
        "grid": [{"budget": 2}, {"budget": 6, "limit": 1, "weights": "U_hp"}],
        "premise": [
            {"model": "external", "protocol": "one-step", "scores": str(ext), "card_seconds": 1.5}
        ],
    }
    root = tmp_path / "outputs"
    meta = execute(plan, root)
    assert len(meta) == 4
    assert json.loads((root / "premise-1.json").read_text())[0]["auc"] == 1
    assert "external" not in (root / "cell-0/0.json").read_text()
    assert (root / "cell-1/reference.json").exists()
    with pytest.raises(FileExistsError):
        execute(plan, root)
    assert reliability({"x": 0.5, "y": 0.5}, {"x": 0, "y": 1})["auc"] == 0.5
    with pytest.raises(ValueError):
        reliability({"x": 0.5}, {"y": 0})


def test_blocked_setup_not_dropped():
    b, y = load_custom_bundle(**inputs())
    (row,) = run_cell(
        b, y, QueryContract(budget=1), {"blocked": {"policy": StaticS0("t"), "setup_cost": 2}}
    )
    assert not row["predicted_feasible"] and row["stop_reason"] == "infeasible" and row["cost"] == 0


def test_same_history_alternatives_charge_only_increment_and_detect_bad_prefix():
    from dataclasses import replace

    from eval.branches import Alternative, compare_actions
    from system.runner import run

    b, y = load_custom_bundle(**inputs())
    q = QueryContract(budget=4, wave_size=1)
    history = run(q, StaticS0("t"), b)
    candidates = {
        "pay": Alternative((b.actions[1].key,)),
        "prior": Alternative((b.actions[0].key,)),
        "group": Alternative((b.actions[-1].key,)),
    }
    rows = compare_actions(history, 1, candidates, b, y)
    assert rows["pay"]["cost"] == 1 and rows["pay"]["delta"] == 2
    assert rows["prior"]["delta"] is None and not rows["prior"]["executed"]
    assert rows["group"]["calls"] == 2 and rows["group"]["cost"] == 2
    bad = replace(history, traces=(replace(history.traces[0], returned=("1",)),))
    with pytest.raises(ValueError, match="history changed"):
        compare_actions(bad, 1, candidates, b, y)


def test_offline_premise_and_zero_quota(tmp_path):
    data = inputs() | {"calibration": [("S0", "t", "", 0.0, 0.0)]}
    plan = {
        "data": data,
        "arms": {"test": {"policy": {"name": "StaticS0", "tier": "t"}}},
        "query": {"limit": 0},
        "premise": [{"tier": "t"}],
    }
    path = tmp_path / "results"
    (result,) = execute(plan, path)
    assert result["stop_reason"] == "zero limit" and result["cost"] == 0
    raw, calibrated = json.loads((path / "premise-0.json").read_text())
    assert raw["auc"] == 1 and calibrated["auc"] == 0.5
    assert raw["cost_per_item"] == calibrated["cost_per_item"] == 1
    assert calibrated["returned"] == raw["returned"] == []
