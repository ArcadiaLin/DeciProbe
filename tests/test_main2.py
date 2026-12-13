"""Main2 regression checks use synthetic observations only."""

import numpy as np
import pytest

from eval.loaders import load_custom_bundle
from eval.metrics import OBJECTIVES
from experiments.main2.analyze import admit, stats, sweep
from experiments.main2.diagnose import fanout
from experiments.main2.run import cells, compact
from system.contracts import QueryContract
from system.layer3.policies import StaticGroups, StaticS0
from system.runner import run


def test_main2_partial_truth_and_weights():
    for weights in OBJECTIVES.values():
        pred = admit([None, 1, 1, 0], weights)
        assert pred.tolist() == [False, True, True, False]
        metrics = stats(np.array([1, 1, -1, 0]), pred, weights)
        assert metrics["utility"] == weights[0] - weights[2] and metrics["fp"] == 0


def test_main2_threshold_sweep_matches_runner_including_tail():
    ids = ["a", "b", "c", "d", "e"]
    data = [{"candidate_id": x} for x in ids]
    pts = [
        {"candidate_id": x, "tier": "m", "prompt_tokens": 10, "prob_true": p}
        for x, p in zip(ids, [0.9, 0.1, 0.9, 0.9, 0.9])
    ]
    groups = []
    for kind in ("S1", "S2"):
        for j, xs in enumerate([ids[:2], ids[2:4], ids[4:]]):
            groups.append(
                {
                    "structure": kind,
                    "requested_k": 2,
                    "group_key": str(j),
                    "member_item_ids": xs,
                    "bucket_id": "unit::b0",
                    "tier": "m",
                    "prompt_tokens": 3,
                    "p_group_positive": 0.5,
                    "choice_probs": [[0.04, 0.93, 0.01, 0.02], [0.99, 0.003, 0.003, 0.004], []][j],
                }
            )
    bundle, _ = load_custom_bundle(data, pts, groups_df=groups, rates={"m": 1e6})
    cfg = {
        "S4": {},
        "equivalence": {},
        "strict_order": {},
        "groups": {"unit": {"b0": True}},
        "k": [2],
        "s2_thresholds": [0.9, 0.95],
        "sensitivity": {"theta0": [0.9], "theta1": [0.95]},
    }
    _, _, _, _, b = list(cells(cfg, "unit", bundle))[1]
    trial = run(QueryContract(), StaticGroups("m", "S2", 2), b)
    baseline = run(QueryContract(), StaticS0("m"), b)
    record = {
        "cost": trial.cost,
        "waves": compact(trial, b, {a.key: i for i, a in enumerate(b.actions)}),
        "returned": [ids.index(x) for x in trial.returned],
        "group_obs": [
            o.probabilities
            for w in trial.traces
            for a, o in zip(w.dispatched, w.observations)
            if a.kind == "S2"
        ],
    }
    cell = {"specs": [(a.tokens, a.cost, [ids.index(x) for x in a.members]) for a in b.actions]}
    curves = sweep(
        cfg,
        {},
        cell,
        record,
        {"kind": "S2"},
        np.isin(ids, baseline.returned),
        np.array([1, 1, 0, 0, 1]),
        np.full(5, 10.0),
        None,
    )
    assert curves[0]["cr"] == pytest.approx(26 / 50)
    assert curves[0]["witness_missed"] == 1
    assert curves[1]["cr"] == pytest.approx(36 / 50)
    assert curves[1]["witness_missed"] == 0


def test_main2_reuse_subgraphs_are_nested():
    entities = list("abcd")
    data = [
        {"candidate_id": a + b, "entity_keys": [a, b]} for a in entities for b in entities if a != b
    ]
    pts = [
        {"candidate_id": r["candidate_id"], "tier": "m", "prompt_tokens": 1, "prob_true": 0.4}
        for r in data
    ]
    vectors = [
        {"entity_key": x, "tier": "m", "prompt_tokens": 1, "probs": [0, 1, 0, 0, 0]}
        for x in entities
    ]
    b, _ = load_custom_bundle(data, pts, entities_df=vectors, rates={"m": 1.0})
    one, two = [fanout(b, i, 2) for i in (1, 2)]
    assert len(one.candidates) == 4 and set(one.candidates) < set(two.candidates)
    assert all(len(a.members) == 2 for a in one.actions if a.kind == "S4")
