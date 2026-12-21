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


def test_multitask_scoped_custom_and_v2_leave_source_out_loader(tmp_path):
    import json
    from contextlib import contextmanager

    import pyarrow as pa
    import pyarrow.parquet as pq

    from system.layer2.acquisition.common import file_hash
    from system.layer2.acquisition.engine import run as acq_run
    from system.layer2.acquisition.live import Live
    from system.v2 import api
    from system.v2.config import Mechanisms
    from system.v2.contract import QueryContract, ReferenceProtocol
    from system.v2.controller import Engine
    from system.v2.data import load_task
    from system.v2.layer1 import schemes_from_specs
    from system.v2.optimizer import OptimizerPolicy
    from tests.test_acquisition import Simulated

    class MultiTierSimulated(Simulated):
        tier = "tdec_4b"

        @contextmanager
        def __call__(self, tier, meta, runtime):
            self.tier = tier
            yield self

        def prepare(self, jobs):
            actions, dm = Live(self.tier, self, 30012, 1).prepare(jobs)
            dm.post = self.post
            dm.clock = iter([1.0, 2.0]).__next__
            self.keys.extend(a.key for a in actions)
            return actions, dm

    # Build two ESCI tasks + one AG News task to verify:
    # (1) multi-scheme buckets yield S0 once and isolate scheme groups in Engine._index_groups,
    # (2) shared_id keeps distinct entities with identical query text separate,
    # (3) witness_version="scoped" versions S2 template hash and renders scoped prompt,
    # (4) load_task(..., features_dir=...) loads CPU-only free features (no bge_m3_cos),
    # (5) catalog_for(..., leave_source_out=True) excludes all same-source sibling predicates.
    esci_rows = []
    for split in ("cal", "test"):
        for idx in range(4):
            cid = f"{split}_{idx}"
            # Entities qA and qB have identical query text ("charger"); shared_id must keep them apart!
            qid = "qA" if idx < 2 else "qB"
            b_bm25 = "b0" if idx % 2 == 0 else "b1"
            bks = (
                ["esci_exact::single::all"]
                if split == "cal"
                else ["esci_exact::single::all", f"esci_exact::bm25__quantile__k2::{b_bm25}"]
            )
            esci_rows.append({
                "id": cid,
                "split": split,
                "shared_id": qid,
                "buckets": bks,
                "inputs": {
                    "a": {"query": "charger"},
                    "b": {
                        "product_title": f"item {idx}",
                        "product_brand": "brand",
                        "product_color": "black",
                        "product_bullet_point": "fast",
                        "product_description": "usb-c",
                    },
                },
            })
    ag_rows = [
        {
            "id": f"{split}_{i}",
            "split": split,
            "buckets": ["ag_business::single::all"],
            "inputs": {"a": {"title": f"news {i}", "body": f"market report {i}"}},
        }
        for split in ("cal", "test")
        for i in range(4)
    ]

    p_esci_e = tmp_path / "esci_exact.jsonl"
    p_esci_s = tmp_path / "esci_substitute.jsonl"
    p_ag = tmp_path / "ag_business.jsonl"
    p_esci_e.write_text("".join(json.dumps(r) + "\n" for r in esci_rows))
    p_esci_s.write_text(
        "".join(
            json.dumps({**r, "buckets": [b.replace("esci_exact::", "esci_substitute::") for b in r["buckets"]]}) + "\n"
            for r in esci_rows
        )
    )
    p_ag.write_text("".join(json.dumps(r) + "\n" for r in ag_rows))

    esci_bindings = {
        "a": {"fields": ["query"]},
        "b": {"fields": ["product_title", "product_brand", "product_color", "product_bullet_point", "product_description"]},
    }
    cfg = {
        "dataset": {
            "name": "custom",
            "witness_version": "scoped",
            "tasks": [
                {
                    "task_id": "esci_exact",
                    "dataset": "esci",
                    "path": str(p_esci_e),
                    "sha256": file_hash(p_esci_e),
                    "op": "join",
                    "shared_alias": "a",
                    "predicate": "Exact match for {a.query} and {b.product_title}.",
                    "bindings": esci_bindings,
                },
                {
                    "task_id": "esci_substitute",
                    "dataset": "esci",
                    "path": str(p_esci_s),
                    "sha256": file_hash(p_esci_s),
                    "op": "join",
                    "shared_alias": "a",
                    "predicate": "Substitute for {a.query} and {b.product_title}.",
                    "bindings": esci_bindings,
                },
                {
                    "task_id": "ag_business",
                    "dataset": "ag_news",
                    "path": str(p_ag),
                    "sha256": file_hash(p_ag),
                    "op": "filter",
                    "predicate": "Business news {a.title} {a.body}.",
                    "bindings": {"a": {"fields": ["title", "body"]}},
                },
            ],
        },
        "models": ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"],
        "structures": {"S0": True, "S1": [2], "S2": [2]},
        "store": tmp_path / "store.sqlite",
        "snapshot": tmp_path / "fdir" / "snapshot",
    }

    gpu = MultiTierSimulated()
    acq_run(cfg, "collect", executor=gpu)
    acq_run(cfg, "freeze")

    # Write CPU-only feature parquets (without paid bge_m3_cos) & bucket_definitions.json in fdir.
    fdir = tmp_path / "fdir"
    (fdir / "features").mkdir(parents=True, exist_ok=True)
    for tid in ("esci_exact", "esci_substitute", "ag_business"):
        feat_rows = [
            {
                "candidate_id": f"{sp}_{i}",
                "split": sp,
                "source_candidate_key": f"q{i}::p{i}",
                "bm25": 0.1 if i % 2 == 0 else 0.9,
                "keyword_overlap": 0.2 * i,
                "total_char_len": 100.0,
                "constraint_cnt": 1.0,
                "tfidf_cos": 0.3,
            }
            for sp in ("cal", "test")
            for i in range(4)
        ]
        pq.write_table(pa.Table.from_pylist(feat_rows), fdir / "features" / f"{tid}.parquet")
    (fdir / "bucket_definitions.json").write_text(
        json.dumps({
            "esci_exact": {
                "bm25__quantile__k2": {
                    "kind": "1d",
                    "feat_name": "bm25",
                    "variant": "quantile",
                    "has_zero_bucket": False,
                    "edges": [0.5],
                }
            }
        })
    )

    td = load_task("esci_exact", "test", snapshot_dir=cfg["snapshot"])
    assert td.op == "join"
    assert len(td.endpoints) == 4
    # Under single::all on test, qA=(test_0,test_1) and qB=(test_2,test_3) form 2 non-singleton groups
    # despite identical query text, while under bm25__quantile__k2 each (qid, bucket) is a singleton!
    ref = ReferenceProtocol()
    cat_in = api.catalog_for("esci_exact", reference=ref, snapshot=cfg["snapshot"], cache_dir=tmp_path / "cats")
    assert len(cat_in.sources) == 1 and cat_in.sources[0].endswith(":esci_exact:cal")

    # Leave-source-out for esci_exact must exclude BOTH esci_exact AND esci_substitute, leaving only ag_business!
    cat_lso = api.catalog_for(
        "esci_exact",
        reference=ref,
        snapshot=cfg["snapshot"],
        leave_source_out=True,
        cache_dir=tmp_path / "cats",
    )
    assert len(cat_lso.sources) == 1 and cat_lso.sources[0].endswith(":ag_business:cal")
    assert cat_lso.notes["transfer"] is True

    # Verify multi-scheme isolation in Engine._index_groups:
    be, cm = api.make_backend({"kind": "replay"}, td)
    eng = Engine(
        QueryContract(op="join"),
        cat_in,
        td.bundle,
        be,
        policy=OptimizerPolicy(),
        mechanisms=Mechanisms(groups=(("S1", 2), ("S2", 2))),
        cost_model=cm,
        vault=td.vault,
        bucket_specs=td.bucket_specs,
    )
    assert len(eng.group_index.get(("all", "S1", "tdec_0p8b", 2), [])) == 2
    sch_bm25 = next(
        s for s in schemes_from_specs(td.bucket_specs, ("single", "bm25__quantile__k2")) if s.name == "bm25__quantile__k2"
    )
    eng.set_partition(sch_bm25, sch_bm25.assign([c.candidate_id for c in td.bundle.candidates], eng.proxy_values("bm25")))
    # Singletons in bm25 must NOT borrow single::all groups!
    assert sum(len(v) for v in eng.group_index.values()) == 0


def test_main4_cpu_lexical_features_and_cal_only_bucketing():
    import importlib.util
    from pathlib import Path

    feat_path = Path(__file__).resolve().parents[2] / "experiments/main4/dataset-construction/features.py"
    spec = importlib.util.spec_from_file_location("main4_features_test", feat_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = []
    for sp in ("cal", "test"):
        for i in range(120):
            txt = f"business market stock profit {i % 5}" if i % 2 == 0 else f"sports soccer match {i}"
            rows.append({
                "candidate_id": f"{sp}_{i}",
                "split": sp,
                "source_candidate_key": f"{sp}_{i}",
                "inputs": {"a": {"title": f"headline {i}", "body": txt}},
            })
    feats = mod.compute_free_features("ag_business", rows)
    assert len(feats) == 240
    assert feats[0]["bm25"] > feats[1]["bm25"]
    assert 0.0 <= feats[0]["tfidf_cos"] <= 1.0 + 1e-9
    specs = mod.fit_task_bucket_specs(feats, {r["candidate_id"]: r["candidate_id"] for r in rows})
    assert "bm25__zero_bucket_then_quantile__k4" in specs
    assert specs["bm25__zero_bucket_then_quantile__k4"]["has_zero_bucket"] is True

    # Split-isolation invariant: replacing the entire `test` corpus must not alter `cal` features or cutpoints!
    cal_only = [r for r in rows if r["split"] == "cal"]
    altered_test = [
        {
            "candidate_id": f"test_{i}",
            "split": "test",
            "source_candidate_key": f"test_{i}",
            "inputs": {"a": {"title": "business market", "body": "business stock profit financial trade"}},
        }
        for i in range(500)
    ]
    feats_alt = mod.compute_free_features("ag_business", cal_only + altered_test)
    cal_feats_orig = [r for r in feats if r["split"] == "cal"]
    cal_feats_alt = [r for r in feats_alt if r["split"] == "cal"]
    assert cal_feats_orig == cal_feats_alt
    specs_alt = mod.fit_task_bucket_specs(
        feats_alt,
        {r["candidate_id"]: r["candidate_id"] for r in (cal_only + altered_test)},
    )
    assert specs == specs_alt

    # Verify normalized PMID overlap check handles 'biodex_pmid_' prefixes and rejects non-numeric IDs.
    build_path = Path(__file__).resolve().parents[2] / "experiments/main4/dataset-construction/build_workload_a.py"
    bspec = importlib.util.spec_from_file_location("main4_builder_test", build_path)
    bmod = importlib.util.module_from_spec(bspec)
    bspec.loader.exec_module(bmod)
    assert bmod._normalize_pmid("biodex_pmid_33776015") == "33776015"
    assert bmod._normalize_pmid("33776015") == "33776015"
    with pytest.raises(ValueError, match="numeric PMID"):
        bmod._normalize_pmid("not_a_pmid")


def test_main4_frozen_configs_and_isolated_eval_labels(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from eval.v2_eval import gold_labels
    from experiments.main4.validate_configs import validate_all

    summary = validate_all(check_local_manifest=False)
    assert summary["status"] == "frozen"
    assert summary["n_tasks"] == 27 and summary["n_sources"] == 12
    assert summary["arm_counts"]["deployable_baselines"] == 14
    assert summary["arm_counts"]["static_reduction_diagnostics"] == 32
    assert summary["arm_counts"]["regime_studies"] == 9
    assert summary["arm_counts"]["total_distinct_arms"] == 76

    # Verify eval.v2_eval.gold_labels discovers eval_labels/{task}.parquet next to a Main 4 snapshot
    wdir = tmp_path / "workload-a-v1"
    (wdir / "snapshot").mkdir(parents=True)
    (wdir / "eval_labels").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([
            {"candidate_id": "ag_0", "split": "test", "label": 1},
            {"candidate_id": "ag_1", "split": "test", "label": 0},
            {"candidate_id": "ag_cal", "split": "cal", "label": 1},
        ]),
        wdir / "eval_labels" / "ag_business.parquet",
    )
    assert gold_labels("ag_business", "test", snapshot=wdir / "snapshot") == {"ag_0": 1, "ag_1": 0}


def test_static_reduction_policy_s1_and_s2_audit_clean():
    from system.v2 import api
    from system.v2.audit import audit_result
    from system.v2.data import FeatureVault, TaskData

    from .v2_synth import LO, contract, make_bundle, make_catalog

    # 10 items: two 4-member groups (one closed/empty, one opened/witness) + 2 ungrouped tail singletons!
    groups = [
        ("S1", LO, ("c000", "c001", "c002", "c003"), (0.95, 0.05)),  # closes
        ("S1", LO, ("c004", "c005", "c006", "c007"), (0.10, 0.90)),  # opens -> S0 verify obligations
        ("S2", LO, ("c000", "c001", "c002", "c003"), (0.96, 0.01, 0.01, 0.01, 0.005, 0.005)),  # closes
        ("S2", LO, ("c004", "c005", "c006", "c007"), (0.01, 0.96, 0.01, 0.005, 0.005, 0.01)),  # witness c004
    ]
    b, _ = make_bundle(10, seed=7, groups=groups)
    td = TaskData("synth", "test", "filter", b, FeatureVault({}, {}), {}, {}, ())
    cat = make_catalog()

    for kind in ("S1", "S2"):
        for order in ("random", "lexical"):
            for lim in (None, 2):
                res = api.run_query(
                    contract(exec=200.0, limit=lim),
                    cat,
                    td,
                    strategy="static_reduction",
                    strategy_args={"tier": LO, "kind": kind, "k": 4, "order": order, "w": 4},
                    backend={"kind": "replay"},
                )
                rep = audit_result(res.to_json(), b)
                assert rep.ok, rep.failures
                assert not res.unfulfilled
                assert not res.unverified
                if lim is None:
                    # Group 1 closed (4 items) + Group 2 verified + 2 ungrouped singletons scanned via fallback S0
                    assert any(w.get("requests") and any(r["purpose"] == "group" for r in w["requests"]) for w in res.waves)
                    assert any(w.get("requests") and any(r["purpose"] == "verify" for r in w["requests"]) for w in res.waves)
                    assert any(w.get("requests") and any(r["purpose"] == "scan" for r in w["requests"]) for w in res.waves)
