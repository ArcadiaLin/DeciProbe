"""Tests for offline candidate-domain context-window admission and overflow checks in eval/."""

from __future__ import annotations

from dataclasses import replace

import pytest

from eval import (
    DEFAULT_CONTEXT_ADMISSION,
    ContextAdmissionRule,
    check_bundle_context_clean,
    filter_bundle_tables_by_context,
    filter_workload_candidates,
    load_custom_bundle,
)
from eval.v2_eval import evaluate_result

from .test_v2_engine import run
from .v2_synth import contract, make_bundle, make_catalog


def test_context_rule_matches_instructions_yaml_and_validates_budget():
    from_yaml = ContextAdmissionRule.from_instructions_yaml()
    assert from_yaml == DEFAULT_CONTEXT_ADMISSION
    assert from_yaml.context_limit == 32768
    assert from_yaml.max_group_size == 8
    assert from_yaml.max_filter_member_tokens == 3800
    assert from_yaml.max_join_shared_tokens == 30000
    assert from_yaml.max_content_tokens == 30400

    with pytest.raises(ValueError, match="exceeds available content budget"):
        ContextAdmissionRule(max_filter_member_tokens=4000, max_group_size=8, template_reserve=2368)
    with pytest.raises(ValueError, match="exceeds available content budget"):
        ContextAdmissionRule(max_join_shared_tokens=31000, template_reserve=2368)


def test_filter_admission_is_label_blind_and_never_truncates_text():
    raw_short = "tok " * 600
    raw_edge = "tok " * 3800
    raw_over = "tok " * 3801
    candidates_a = [
        {"candidate_id": "c1", "inputs": {"a": {"law": raw_short}}, "label": 1, "prob_true": 0.99},
        {"candidate_id": "c2", "inputs": {"a": {"law": raw_edge}}, "label": 0, "prob_true": 0.01},
        {"candidate_id": "c3", "inputs": {"a": {"law": raw_over}}, "label": 1, "prob_true": 0.99},
    ]
    candidates_b = [
        {**r, "label": 1 - r["label"], "prob_true": 1.0 - r["prob_true"]}
        for r in candidates_a
    ]
    counter = lambda s: len(s.split())
    res_a = filter_workload_candidates(candidates_a, op="filter", token_counter=counter)
    res_b = filter_workload_candidates(candidates_b, op="filter", token_counter=counter)

    assert [r["candidate_id"] for r in res_a.admitted] == ["c1", "c2"]
    assert [r["candidate_id"] for r in res_b.admitted] == ["c1", "c2"]
    # Admitted text must remain verbatim (no silent truncation).
    assert res_a.admitted[1]["inputs"]["a"]["law"] == raw_edge
    assert len(res_a.excluded) == 1
    assert res_a.excluded[0]["candidate_id"] == "c3"
    assert res_a.excluded[0]["reason"] == "filter_member_exceeds_cap"
    assert res_a.summary["estimated_group_tokens"] == 32768

    # Anti-leakage guards reject label/prediction fields as admission inputs or unit keys.
    with pytest.raises(ValueError, match="forbidden"):
        filter_workload_candidates(candidates_a, op="filter", token_counter=counter, member_fields=("label",))
    with pytest.raises(ValueError, match="forbidden"):
        filter_workload_candidates(candidates_a, op="filter", token_counter=counter, unit_key="verdict")


def test_join_unit_atomic_exclusion_preserves_complete_fanout():
    # Three left laws x 2 topics:
    # - law_ok: shared=1500, members=10, 20 -> worst group 1500 + 8*20 = 1660 <= 30400 (admitted)
    # - law_long_shared: shared=30100, members=2, 2 -> exceeds shared cap 30000 (entire unit excluded)
    # - law_combo_over: shared=29000, member_0=2 (ok alone), member_1=200 (29000 + 8*200 = 30600 > 30400)
    #   Under unit_atomic=True, BOTH pairs of law_combo_over are excluded so fanout is not partially truncated.
    rows = [
        {"candidate_id": "p1", "celex_id": "law_ok", "shared_tokens": 1500, "member_tokens": 10, "label": 0},
        {"candidate_id": "p2", "celex_id": "law_ok", "shared_tokens": 1500, "member_tokens": 20, "label": 1},
        {"candidate_id": "p3", "celex_id": "law_long_shared", "shared_tokens": 30100, "member_tokens": 2, "label": 1},
        {"candidate_id": "p4", "celex_id": "law_long_shared", "shared_tokens": 30100, "member_tokens": 2, "label": 0},
        {"candidate_id": "p5", "celex_id": "law_combo_over", "shared_tokens": 29000, "member_tokens": 2, "label": 1},
        {"candidate_id": "p6", "celex_id": "law_combo_over", "shared_tokens": 29000, "member_tokens": 200, "label": 0},
    ]
    res = filter_workload_candidates(rows, op="join", unit_key="celex_id")
    assert [r["candidate_id"] for r in res.admitted] == ["p1", "p2"]
    assert res.summary["n_units_total"] == 3
    assert res.summary["n_units_admitted"] == 1
    assert res.summary["n_units_excluded"] == 2
    reasons = {e["candidate_id"]: e["reason"] for e in res.excluded}
    assert reasons["p5"].startswith("unit_excluded:")


def test_load_custom_bundle_context_filtering_and_complete_group_preservation():
    cands = [
        {"candidate_id": "c1", "text": "w " * 500, "label": 1},
        {"candidate_id": "c2", "text": "w " * 600, "label": 0},
        {"candidate_id": "c3", "text": "w " * 700, "label": 0},
        {"candidate_id": "c4", "text": "w " * 5000, "label": 1},  # > 3800 cap
    ]
    s0 = [
        {"candidate_id": "c1", "tier": "tdec_9b", "prob_true": 0.9, "prompt_tokens": 600},
        {"candidate_id": "c2", "tier": "tdec_9b", "prob_true": 0.1, "prompt_tokens": 700},
        {"candidate_id": "c3", "tier": "tdec_9b", "prob_true": 0.1, "prompt_tokens": 800},
        {"candidate_id": "c4", "tier": "tdec_9b", "prob_true": 0.9, "prompt_tokens": 33000},
    ]
    groups = [
        {
            "tier": "tdec_9b",
            "structure": "S1",
            "group_key": "g_clean",
            "member_item_ids": ["c1", "c2"],
            "prompt_tokens": 1400,
            "p_group_positive": 0.9,
        },
        {
            "tier": "tdec_9b",
            "structure": "S1",
            "group_key": "g_tainted",
            "member_item_ids": ["c3", "c4"],
            "prompt_tokens": 34000,
            "p_group_positive": 0.9,
        },
    ]
    counter = lambda s: len(s.split())

    # Without context_rule, require_clean_context catches the overflowing S0/S1 actions.
    with pytest.raises(ValueError, match="fails clean-context check"):
        load_custom_bundle(cands, s0, groups_df=groups, rates={"tdec_9b": 1.0}, require_clean_context=True)

    # With context_rule, c4 is excluded a priori and g_tainted is dropped whole (never spliced to [c3]).
    c_f, s0_f, g_f, _ = filter_bundle_tables_by_context(cands, s0, groups, op="filter", token_counter=counter)
    assert [r["candidate_id"] for r in c_f] == ["c1", "c2", "c3"]
    assert [r["candidate_id"] for r in s0_f] == ["c1", "c2", "c3"]
    assert [g["group_key"] for g in g_f] == ["g_clean"]

    bundle, truth = load_custom_bundle(
        cands,
        s0,
        groups_df=groups,
        rates={"tdec_9b": 1.0},
        context_rule=DEFAULT_CONTEXT_ADMISSION,
        token_counter=counter,
        require_clean_context=True,
    )
    assert set(truth.labels) == {"c1", "c2", "c3"}
    assert check_bundle_context_clean(bundle)["clean"] is True


def test_v2_eval_require_clean_context_gate():
    b, _ = make_bundle(4, pos_rate=0.5)
    _, res = run(b, make_catalog(), contract(exec=50))
    obs = {o.key: o for o in b.observations}
    ref = {a.members[0]: int(obs[a.key].probabilities[1] >= 0.5) for a in b.actions if a.tier == "tdec_9b"}

    ev_ok = evaluate_result(res, "synth", ref_labels=ref, gold=ref, bundle=b, require_clean_context=True)
    assert ev_ok["context_overflow_clean"] is True
    assert ev_ok["reference_coverage"] == 1.0

    # Missing reference coverage (e.g. an unfiltrated overflowing item) fails require_clean_context.
    partial_ref = {c: y for c, y in ref.items() if c != "c003"}
    with pytest.raises(ValueError, match="matching frozen reference"):
        evaluate_result(res, "synth", ref_labels={c: 1-y for c, y in ref.items()},
                        gold=ref, bundle=b, require_clean_context=True)
    with pytest.raises(ValueError, match="formal clean-context workload"):
        evaluate_result(res, "synth", ref_labels=partial_ref, gold=ref, bundle=b, require_clean_context=True)

    # An overflowing action in the bundle also fails require_clean_context.
    bad_actions = list(b.actions)
    bad_actions[0] = replace(bad_actions[0], tokens=32768)
    b_over = replace(b, actions=tuple(bad_actions))
    with pytest.raises(ValueError, match="formal clean-context workload"):
        evaluate_result(res, "synth", ref_labels=ref, gold=ref, bundle=b_over, require_clean_context=True)


def test_task_fields_and_atomic_unit_are_mandatory():
    inputs = {"a": {"law": "abc", "gold": "x" * 50000}, "b": {"topic": "abc", "score": "x" * 50000}}
    row = {"candidate_id": "a", "inputs": inputs, "celex_id": "u", "member_tokens": 50000}
    assert filter_workload_candidates([row], task_id="eurlex_topic", token_counter=len).admitted == [row]
    sibling = dict(row, candidate_id="b", inputs={**inputs, "b": {"topic": "x" * 4000}})
    assert not filter_workload_candidates([row, sibling], task_id="eurlex_topic", token_counter=len).admitted
    with pytest.raises(ValueError, match="split_unit"):
        filter_workload_candidates([dict(row, celex_id=None)], task_id="eurlex_topic", token_counter=len)
    with pytest.raises(ValueError, match="token counts"):
        filter_workload_candidates([row], op="join", unit_key="celex_id")
    with pytest.raises(ValueError, match="duplicate"):
        filter_workload_candidates([row, row])
    with pytest.raises(ValueError, match="bound input"):
        filter_workload_candidates([dict(row, inputs={"a": {"prediction": "abc"}, "b": inputs["b"]})],
                                   task_id="eurlex_topic", token_counter=len)


def test_strict_evaluation_binds_undispatched_actions_and_overflows():
    from eval.workload import action_inventory_hash

    b, _ = make_bundle(4)
    b = replace(b, provenance=(("action_inventory", action_inventory_hash(b.actions)),))
    _, r = run(b, make_catalog(), contract(exec=1))
    labels = dict.fromkeys(r.decisions, 0)
    assert evaluate_result(r, "synth", gold=labels, bundle=b, require_clean_context=True)["reference_coverage"] == 1
    a, *rest = b.actions
    obs, *others = b.observations
    for bad in (
        None,
        replace(b, actions=(), observations=()),
        replace(b, observations=(replace(obs, overflow=True), *others)),
        replace(b, observations=tuple(others)),
        replace(b, actions=(replace(a, fingerprint="changed"), *rest)),
        replace(b, actions=(a, a, *rest)),
        replace(b, provenance=(("task", "another"),)),
    ):
        with pytest.raises(ValueError, match="formal clean-context"):
            evaluate_result(r, "synth", gold=labels, bundle=bad, require_clean_context=True)


def test_dataset_limits_cover_json_escaping_and_actual_template(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from eval import validate_workload_context
    from system.layer2.acquisition.common import file_hash

    row = {"candidate_id": "a", "text": '"' * 2000}
    assert not filter_workload_candidates([row], token_counter=len).admitted
    path = tmp_path / "inputs.jsonl"
    path.write_text("".join(json.dumps({"id": str(i), "split": "test", "inputs": {"a": {"text": "ok"}}})
                            + "\n" for i in range(2)))
    cfg = {
        "dataset": {
            "name": "custom", "task_id": "demo", "dataset": "demo", "path": str(path),
            "sha256": file_hash(path), "op": "filter", "predicate": "{a.text} is positive",
            "bindings": {"a": {"fields": ["text"]}},
        },
        "structures": {"S0": True, "S1": [2], "S2": [2]},
        "models": ["tdec_0p8b"],
    }
    seen = []

    def encode(job):
        r = job[0]
        assert r.prompt
        seen.append(r.kind)
        return SimpleNamespace(input_ids=range(32768 if r.kind == "S2" else 128))

    monkeypatch.setattr("eval.workload.Encoder", lambda _: SimpleNamespace(encode=encode))
    with pytest.raises(ValueError, match="S2.*overflow"):
        validate_workload_context(cfg)
    assert seen == ["S0", "S0", "S1", "S2"]
    del cfg["structures"]["S2"]
    assert validate_workload_context(cfg)["checked"] == 3
    cfg["dataset"]["task_id"] = "movie_positive"
    with pytest.raises(ValueError, match="task input bindings"):
        validate_workload_context(cfg)
