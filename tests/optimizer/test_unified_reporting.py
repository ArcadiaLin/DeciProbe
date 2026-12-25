"""Official utility, common-denominator comparisons and operational telemetry."""

from itertools import combinations, product

import numpy as np
import pytest

from experiments.unified.metrics import score
from experiments.unified.results import (
    check_evaluation,
    compare,
    matching,
    pool_differences,
    signal,
    summarize,
)
from system.contract.query import QueryContract


def test_all_frozen_sets_against_offline_scorer():
    for k, fp in product((None, 0, 2, 5), (1, 5)):
        q = QueryContract(limit=k, l_fp=fp)
        for values in product((0, 1), repeat=4):
            for size in range(5 if k is None else min(4, k) + 1):
                for subset in combinations(range(4), size):
                    ids = np.asarray(subset, dtype=int)
                    answers = np.array(values)
                    ref = score(q, ids, answers)
                    gold = score(q, ids, 1 - answers)
                    check_evaluation(
                        {"n": 4, "limit": k, "result": subset, "ref": ref, "gold": gold},
                        {"ref": dict(enumerate(values)), "gold": dict(enumerate(1 - answers))},
                        fp,
                    )


def arm(name, cost, u, gold, met=True):
    result = dict.fromkeys(
        (
            "kind",
            "family",
            "paths_met",
            "spent_s",
            "tune_s",
            "cpu_ms",
            "wall_ms",
            "predicted_loss",
            "predicted_s",
            "loss_error",
            "ref_loss",
            "ref_u",
            "ref_norm",
            "gold_u",
            "gold_norm",
            "ref_precision",
            "gold_precision",
            "ref_recall",
            "gold_recall",
            "ref_f1",
            "gold_f1",
            "returned",
            "judged",
            "closed",
            "stops",
            "has_scan_change",
            "has_primary_change",
            "has_map",
            "has_anchor",
            "has_direction_change",
            "displaced",
            "saturated",
            "first_fill",
            "verify",
            "S1",
            "S2",
            "upgrade",
            "group_review",
        ),
        0,
    )
    return result | {
        "program": name,
        "paths_met": 5 if met else 0,
        "spent_s": cost,
        "ref_u": u,
        "ref_norm": u / 10,
        "gold_u": gold,
        "gold_norm": gold / 10,
        "met": met,
    }


def test_same_pair_has_opposite_objectives_and_unmet_quality_never_counts_as_winning():
    a, b = arm("e", 1, -1, 4), arm("b", 2, 2, 2)
    ctx = {"n": 10, "source": "A", "plan_ms": 1, "case": "direct"}
    cheap = compare(ctx, a, b)
    assert cheap["outcome"] == "win" and cheap["saving"] == 0.5 and cheap["opposite"]
    better = compare(ctx | {"case": "bal"}, a, b)
    assert better["outcome"] == "loss" and better["gold_outcome"] == "win"
    failed = arm("bad", 0.1, 10, 10, False)
    rows = [
        cheap,
        compare(ctx, b, b),
        compare(ctx, failed, b),
        compare(ctx, a, failed),
        compare(ctx, failed, failed),
        compare(ctx, None, None),
        compare(ctx, a, None),
    ]
    s = summarize(rows, "task")
    assert s["tasks"] == 7 and s["paired"] == 5 and s["comparable"] == 2
    assert s["win"] == s["tie"] == s["baseline_only"] == s["selected_only"] == 1
    assert s["both_failed"] == s["unresolved"] == s["no_baseline"] == 1
    assert s["reuse"] == 2 and s["selected_total_paths"] == 30
    assert s["paired_selected_spent_s"] == 1.5 and s["ref_gold_reversals"] == 1


def test_macro_is_first_by_source_and_missing_normalizations_are_explicit():
    b = arm("baseline", 1, 0, 0)

    def row(name, u):
        a = arm("trial", 1, u, u)
        if u == 3:
            a["gold_norm"] = None
        return compare({"n": 10, "source": name, "plan_ms": 1, "case": "bal"}, a, b)

    group = [row("A", 3), row("A", 5), row("B", 2)]
    assert summarize(group, "task")["delta_ref_norm"] == pytest.approx(1 / 3)
    s = summarize(group, "source")
    assert s["delta_ref_norm"] == pytest.approx(0.3)
    assert s["delta_gold_norm"] == pytest.approx(0.35) and s["delta_gold_norm_n"] == 2


def test_count_true_fresh_changes_separately_from_review_or_recommendation():
    waves = [
        ["S0", 1, "scan", [1], 1, 0],
        ["S0", 3, "anchor", [1], 4, 0],
        ["S0", 1, "scan", [2], 1, 0],
        ["S2", 2, "reduce", [0], 2, 5],
        ["S0", 2, "verify", [3, 4], 4, 0],
        ["S0", 3, "upgrade", [4], 4, 0],
    ]
    proposal = {
        "kind": "information",
        "tier": 0,
        "direction": "lexical",
        "anchor": 1,
        "gain": 0.25,
        "map_ready": False,
        "information_gain": 0.3,
        "probes": [["anchor/1", 0.75, 4, "selected"]],
    }
    doc = {
        "waves": waves,
        "events": [proposal, proposal | {"anchor": None, "tier": 2, "direction": "reverse"}],
        "stop": "cap",
    }
    x = signal(doc)
    assert x["group_review"] == 1
    assert x["scan_changes"] == 0 and x["primary_changes"] == 1
    assert x["direction_changes"] == 1 and x["proposed_tier_changes"] == 1
    assert x["S2"] == 1 and x["verify"] == 2 and x["has_anchor"]
    proposal["gain"] = 0
    with pytest.raises(ValueError, match="positive"):
        signal(doc)


def test_same_program_behavior_ignores_purpose_but_preserves_physical_batch_changes():
    a = {
        "seed": 3,
        "waves": [["S0", 1, "scan", [4, 8], 6, 0]],
        "spent": 6,
        "tune": 0,
        "result": [4, 8],
    }
    b = a | {
        "waves": [["S0", 1, "probe", [8], 5, 0], ["S0", 1, "scan", [4], 5, 0]],
        "spent": 10,
        "result": [8, 4],
    }
    m = matching([a], [b])
    assert m == {
        "same_requests": 1,
        "same_waves": 0,
        "same_return": 1,
        "same_charge": 0,
        "same_return_charge": 0,
    }
    assert matching([a], [a])["same_return_charge"] == 1
    assert not matching([a], [b | {"waves": [["S0", 3, "scan", [4, 8], 6, 0]]}])["same_requests"]
    with pytest.raises(ValueError, match="unpaired"):
        matching([a], [b | {"seed": 4}])


def test_mask_comparison_distinguishes_feasibility_from_savings():
    a, b = arm("e", 1, -1, 4), arm("b", 2, 2, 2)
    ctx = {
        "n": 10,
        "source": "x",
        "task": "abc",
        "plan_ms": 1,
        "case": "direct",
        "k": None,
        "cap_s": 3,
        "tune_cap_s": 0,
        "epsilon": 2,
        "prior": "source",
    }
    left = compare(ctx | {"pool": "all"}, a, b)
    right = compare(ctx | {"pool": "08_9"}, b, None)
    row = next(pool_differences([left, right]))
    assert row["selected_outcome"] == "win" and row["baseline_outcome"] == "only_all"
    assert row["selected_spent_s"] == -1 and row["selected_ref_u"] == -3
    with pytest.raises(ValueError, match="not comparable"):
        next(pool_differences([left, right | {"epsilon": 1}]))
