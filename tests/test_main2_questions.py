"""Development study controls. No local frozen data required."""

from dataclasses import replace

import pandas as pd
import pytest

from eval.loaders import load_custom_bundle
from experiments.main2.density import assign, compare_predicates
from experiments.main2.routing import PaidChoice, aligned, oracle
from system.contracts import QueryContract
from system.runner import audit_trace, run


def test_direction_follows_source_identity_and_keeps_original_buckets():
    a = pd.DataFrame(
        {"label": [0, 1], "bucket": [0, 3], "bge_m3_cos": [0.1, 0.8]}, index=["x", "y"]
    )
    b = a.assign(label=1 - a.label, bucket=3 - a.bucket).iloc[::-1]
    paired = compare_predicates(a, b)
    assert paired.bucket.tolist() == [0, 3]
    assert paired.other_label.tolist() == [1, 0]
    assert paired.other_bucket.tolist() == [3, 0]
    with pytest.raises(ValueError, match="sources"):
        compare_predicates(a, b.iloc[:1])
    with pytest.raises(ValueError, match="complementary"):
        compare_predicates(a, a)


def test_zero_bucket_does_not_take_a_slot_when_all_scores_positive():
    data = pd.DataFrame({"bm25": range(1, 9)})
    assert assign(data, "bm25", None).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    data.loc[:1, "bm25"] = 0
    assert assign(data, "bm25", None).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def bundle(positive=False):
    ids = [str(i) for i in range(12)]
    data = [{"candidate_id": x} for x in ids]
    pts = [
        {
            "candidate_id": x,
            "tier": "m",
            "prompt_tokens": 10,
            "prob_true": 0.9 if positive and int(x) < 6 else 0.01,
        }
        for x in ids
    ]
    groups = []
    for kind in ["S1", "S2"]:
        for j in range(6):
            # Cheap S1 only in the first bucket. S2 is always expensive.
            groups.append(
                {
                    "structure": kind,
                    "requested_k": 2,
                    "group_key": str(j),
                    "member_item_ids": ids[j * 2 : j * 2 + 2],
                    "bucket_id": "unit::b" + str(j // 3),
                    "tier": "m",
                    "prompt_tokens": 2 if kind == "S1" and j < 3 else 40,
                    "p_group_positive": 0.01,
                    "choice_probs": [0.99, 0.003, 0.003, 0.004],
                }
            )
    return load_custom_bundle(data, pts, groups_df=groups, rates={"m": 1e6})[0]


def test_pairing_rejects_partial_and_permuted_groups():
    b = bundle()
    left, right = ([a for a in b.actions if a.kind == kind] for kind in ["S1", "S2"])
    ids = [c.candidate_id for c in b.candidates]
    assert len(aligned(left, right, ids)) == 6
    with pytest.raises(ValueError, match="coverage"):
        aligned(left[:-1], right[:-1], ids)
    right[0] = replace(right[0], members=right[0].members[::-1])
    with pytest.raises(ValueError, match="coverage"):
        aligned(left, right, ids)


def test_paid_choice_only_changes_the_decision_after_identical_pilots():
    b = bundle()
    contract = QueryContract(wave_size=2)
    pooled, local = (
        run(contract, PaidChoice("m", 2, 7, local, 1, 0.95), b) for local in [False, True]
    )
    for result in [pooled, local]:
        audit_trace(result, b)
        calls = [a.key for w in result.traces for a in w.dispatched]
        assert len(calls) == len(set(calls))

    def pilots(result):
        return [a.key for w in result.traces if w.reason.startswith("pilot") for a in w.dispatched]

    assert len(pilots(local)) == 12 and pilots(local) == pilots(pooled)
    assert pooled.cost == 242
    assert local.cost == 224
    # An S0-positive member in the audited closed groups vetoes the cheap option.
    failed = run(contract, PaidChoice("m", 2, 7, True, 1, 0.95), bundle(True))
    assert failed.cost == 242 and len(failed.returned) == 6


def test_offline_bound_uses_total_delta_and_charges_setup_once():
    opts = {
        "b0": {"S0": (10, 0), "S1": (1, -2), "S2": (16, 0)},
        "b1": {"S0": (10, 0), "S1": (13, 0), "S2": (5, 1)},
    }
    assert oracle(opts, 3, 1, True)[:2] == (20, 0)
    assert oracle(opts, 3, 1, False) == (9, -1, {"b0": "S1", "b1": "S2"})
    assert oracle(opts, 3, 0, False)[:2] == (18, 1)
