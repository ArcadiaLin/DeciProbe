"""Synthetic unit tests for Stage 1 (§2.1) persistent 1D/2D bucketing store and exact E17 group summaries.

Requires zero local frozen datasets or GPUs.
"""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.main2.partition_store import (
    SCHEMA_VERSION,
    PartitionStore,
    PrecomputedSplitGrouping,
    apply_spec,
    fit_1d_spec,
    fit_2d_spec,
    sha256_file,
)
from experiments.main2.partition_study import (
    between_bucket_v_share,
    classify_direction,
    random_v_share_control,
)


def test_1d_quantile_and_zero_bucket_preserve_cal_edges_on_test():
    rng = np.random.default_rng(7)
    # 30% zeros + positive exponential on cal
    cal_vals = np.concatenate([np.zeros(60), rng.exponential(scale=2.0, size=140) + 0.1])
    cal_groups = np.array([f"g{i // 4}" for i in range(len(cal_vals))])

    spec_z = fit_1d_spec(
        cal_vals,
        cal_groups,
        feature="bm25",
        n_buckets=4,
        variant="zero_bucket_then_quantile",
        min_items=20,
        min_groups=5,
    )
    assert spec_z["status"] == "ok"
    assert spec_z["has_zero_bucket"] is True
    assert spec_z["n_actual_buckets"] == 4
    assert spec_z["edges"][0] == 0.0

    # Shifted test distribution must strictly use cal edges without refitting
    tst_df = pd.DataFrame({"bm25": [0.0, -0.0, 0.05, 100.0]})
    assigned = apply_spec(tst_df, spec_z)
    assert assigned[0] == 0 and assigned[1] == 0
    assert assigned[2] == 1
    assert assigned[3] == 3


def test_1d_discrete_tie_collapses_cleanly_under_min_support():
    # Mirrors Enron keyword_overlap under min_items=100 on N=500
    vals = np.array([0.0] * 13 + [1.0 / 11.0] * 413 + [2.0 / 11.0] * 74)
    groups = np.array([f"e{i}" for i in range(500)])
    spec = fit_1d_spec(
        vals,
        groups,
        feature="keyword_overlap",
        n_buckets=4,
        variant="zero_bucket_then_quantile",
        min_items=100,
        min_groups=20,
    )
    assert spec["status"] == "degenerate"
    assert "collapsed" in str(spec["degenerate_reason"])
    assert (apply_spec(pd.DataFrame({"keyword_overlap": vals}), spec) == -1).all()


def test_2d_cartesian_merges_sparse_corner_cells_deterministically():
    # Correlated features where (high f1, low f2) corner has only 3 items (< cell_min_items=15)
    f1 = np.array([1.0] * 50 + [1.0] * 50 + [10.0] * 3 + [10.0] * 97)
    f2 = np.array([0.1] * 50 + [0.9] * 50 + [0.1] * 3 + [0.9] * 97)
    df = pd.DataFrame({"len": f1, "sim": f2})
    g = np.array([f"g{i}" for i in range(len(df))])

    s1 = fit_1d_spec(
        f1, g, feature="len", n_buckets=2, variant="quantile", min_items=10, min_groups=5
    )
    s2 = fit_1d_spec(
        f2, g, feature="sim", n_buckets=2, variant="quantile", min_items=10, min_groups=5
    )
    s2d = fit_2d_spec(df, s1, s2, grid_shape=(2, 2), cell_min_items=15)

    assert s2d["status"] == "ok"
    assert s2d["n_requested_buckets"] == 4
    assert s2d["n_actual_buckets"] == 3
    assert s2d["merges"] == 1

    b = apply_spec(df, s2d)
    assert sorted(np.unique(b).tolist()) == [0, 1, 2]
    # The 3 sparse items in row 1 col 0 merged with row 1 col 1
    assert (b[100:] == 2).all()


def test_precomputed_grouping_matches_e17_form_groups_exactly():
    sl = import_module("experiments.e17-operator-structure.src.slices")
    tmeta = {
        "id": "synthetic_join",
        "dataset": "synthetic",
        "op": "join",
        "predicate": "Entity {a.text} matches {b.name}.",
        "bindings": {"a": {"fields": ["text"]}, "b": {"fields": ["name"]}},
    }
    rows = []
    idx = 0
    # Include long shared/member texts to trigger k-degradation, odd counts for tail singletons, and unknown labels
    for g_i in range(4):
        sh_text = ("shared_" + str(g_i) + " ") * (2000 if g_i == 3 else 10)
        n_members = 7 if g_i < 3 else 5
        for m_i in range(n_members):
            mem_text = ("member_" + str(m_i) + " ") * (6000 if (g_i == 3 and m_i < 4) else 5)
            lbl = np.nan if (g_i == 2 and m_i == 0) else int((g_i + m_i) % 3 == 0)
            rows.append(
                {
                    "candidate_id": f"c{idx:03d}",
                    "source_candidate_key": f"a{g_i}::b{m_i}",
                    "group_id": f"a{g_i}",
                    "split": "test",
                    "label": lbl,
                    "inputs_json": json.dumps({"a": {"text": sh_text}, "b": {"name": mem_text}}),
                }
            )
            idx += 1
    df = pd.DataFrame(rows)
    sides = sl.resolve_group_sides(
        tmeta, df, sl.measure_sides(tmeta, df), allow_long_member_side=True
    )
    buckets = np.array([i % 2 for i in range(len(df))], dtype=np.int16)

    pre = PrecomputedSplitGrouping.build(
        tmeta, df, sides=sides, seed=20261211, max_prefill_tokens=16384
    )
    for k in (4, 8):
        agg, _per_b = pre.summarize_buckets(buckets, k=k)
        ref_multi, ref_tail, ref_deg, ref_empty, ref_single, ref_skip_e, ref_skip_s = (
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        for b_id in (0, 1):
            cell = df[buckets == b_id]
            gs = sl.form_groups(
                tmeta,
                cell,
                bucket_id=str(b_id),
                k=k,
                seed=20261211,
                sides=sides,
                max_prefill_tokens=16384,
            )
            for g in gs:
                if g["degraded_from_k"] is not None:
                    ref_deg += 1
                if g["group_size"] == 1:
                    ref_tail += 1
                else:
                    ref_multi += 1
                    truth = sl.group_truth(g["member_labels"])
                    if not truth["has_unknown"]:
                        if truth["n_positive"] == 0:
                            ref_empty += 1
                            ref_skip_e += g["group_size"]
                        elif truth["n_positive"] == 1:
                            ref_single += 1
                            ref_skip_s += g["group_size"] - 1
        assert agg["groups_multi"] == ref_multi
        assert agg["tail_singletons"] == ref_tail
        assert agg["degraded_groups"] == ref_deg
        assert agg["empty_groups"] == ref_empty
        assert agg["single_pos_groups"] == ref_single
        assert agg["skip_empty_items"] == ref_skip_e
        assert agg["skip_single_items"] == ref_skip_s
        assert agg["ideal_s2_call_ratio"] <= agg["ideal_s1_call_ratio"] + 1e-12


def test_partition_store_roundtrip_integrity_and_zero_label_guard(tmp_path: Path):
    assign_dir = tmp_path / "assignments"
    assign_dir.mkdir(parents=True)
    specs = {
        "task_a": {
            "shared": {
                "single__all__b1": {
                    "kind": "single",
                    "status": "ok",
                    "n_requested_buckets": 1,
                    "n_actual_buckets": 1,
                },
                "bm25__quantile__b2": {
                    "kind": "1d",
                    "feature": "bm25",
                    "variant": "quantile",
                    "status": "ok",
                    "has_zero_bucket": False,
                    "edges": [1.5],
                    "slot_map": [0, 1],
                    "n_requested_buckets": 2,
                    "n_actual_buckets": 2,
                },
            }
        }
    }
    (tmp_path / "specs.json").write_text(json.dumps(specs), encoding="utf-8")
    df_asgn = pd.DataFrame(
        {
            "candidate_id": ["c0", "c1"],
            "source_candidate_key": ["k0", "k1"],
            "split": ["cal", "test"],
            "group_id": ["g0", "g1"],
            "single__all__b1": np.array([0, 0], dtype=np.int16),
            "bm25__quantile__b2": np.array([0, 1], dtype=np.int16),
        }
    )
    df_asgn.to_parquet(assign_dir / "task_a.parquet", index=False)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"schema_version": SCHEMA_VERSION}), encoding="utf-8"
    )

    files = sorted(p for p in tmp_path.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (tmp_path / "SHA256SUMS").write_text(
        "\n".join(f"{sha256_file(p)}  {p.relative_to(tmp_path).as_posix()}" for p in files) + "\n",
        encoding="utf-8",
    )

    store = PartitionStore.load(tmp_path)
    assert store.tasks() == ["task_a"]
    assert store.schemes("task_a") == ["bm25__quantile__b2", "single__all__b1"]
    assert store.assignments("task_a", split="test")["bm25__quantile__b2"].tolist() == [1]
    assert store.apply(
        "task_a", "bm25__quantile__b2", pd.DataFrame({"bm25": [0.2, 3.4]})
    ).tolist() == [0, 1]

    # Injecting a forbidden label column into assignments must fail verification
    leaked = df_asgn.assign(label=[0, 1])
    leaked.to_parquet(assign_dir / "task_a.parquet", index=False)
    (tmp_path / "SHA256SUMS").write_text(
        "\n".join(f"{sha256_file(p)}  {p.relative_to(tmp_path).as_posix()}" for p in files) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Label leakage"):
        PartitionStore.load(tmp_path)


def test_v_share_random_control_and_direction_classification():
    y = np.array([0] * 100 + [1] * 100)
    b_perf = np.array([0] * 100 + [1] * 100)
    assert between_bucket_v_share(y, b_perf) == pytest.approx(1.0)
    _, q975 = random_v_share_control(y, (100, 100), n_rep=200, seed=42)
    assert q975 < 0.05
    assert classify_direction([0.1, 0.3, 0.6, 0.9], 0.3, 0.02)[0] == "monotone_inc"
    assert classify_direction([0.8, 0.5, 0.2, 0.05], 0.3, 0.02)[0] == "monotone_dec"
    assert classify_direction([0.48, 0.74, 0.48, 0.22], 0.13, 0.02)[0] == "non_monotone"
