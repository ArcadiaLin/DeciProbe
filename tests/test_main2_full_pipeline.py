"""Unit and artifact tests for §2.3 controlled R1–R4b, selectivity sweep, and §2.2/§2.4 full routing."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.main2.eval_controlled_sparse import evaluate_group_structure
from experiments.main2.eval_natural_routing import _eval_group_action, _run_paid_routing_query
from experiments.main2.selectivity_sweep import (
    WORKLOAD_N,
    _sample_coupled_filter_workloads,
    _sample_coupled_join_workloads,
)


def test_coupled_filter_workloads_exact_counts_and_nested_thinning():
    rows = [{"candidate_id": f"c{i}", "label": 1 if i < 300 else 0, "group_id": f"c{i}"} for i in range(900)]
    df = pd.DataFrame(rows)
    rates = [0.0, 0.01, 0.05, 0.20, 0.50]
    w = _sample_coupled_filter_workloads(df, rates, seed=1234)
    y_map = dict(zip(df["candidate_id"], df["label"], strict=True))
    prev_pos: set[str] = set()
    for r in rates:
        cids = w[r]
        assert len(cids) == WORKLOAD_N
        assert len(set(cids)) == WORKLOAD_N
        pos_set = {c for c in cids if y_map[c] == 1}
        assert len(pos_set) == round(r * WORKLOAD_N)
        assert prev_pos <= pos_set
        prev_pos = pos_set


def test_coupled_join_workloads_preserves_shared_entities_and_counts():
    rows = []
    for e in range(60):
        for j in range(16):
            rows.append(
                {
                    "candidate_id": f"e{e}_c{j}",
                    "label": 1 if j < 6 else 0,
                    "group_id": f"ent_{e}",
                }
            )
    df = pd.DataFrame(rows)
    rates = [0.0, 0.02, 0.10, 0.30, 0.50]
    w = _sample_coupled_join_workloads(df, rates, n_entities=50, per_entity=8, seed=99)
    y_map = dict(zip(df["candidate_id"], df["label"], strict=True))
    g_map = dict(zip(df["candidate_id"], df["group_id"], strict=True))
    base_ents = None
    for r in rates:
        cids = w[r]
        assert len(cids) == WORKLOAD_N
        assert len(set(cids)) == WORKLOAD_N
        assert sum(y_map[c] for c in cids) == round(r * WORKLOAD_N)
        ents = pd.Series([g_map[c] for c in cids]).value_counts()
        assert len(ents) == 50
        assert (ents == 8).all()
        if base_ents is None:
            base_ents = set(ents.index)
        else:
            assert set(ents.index) == base_ents


def test_evaluate_group_structure_s2_single_witness_math():
    # 2 groups of k=4: group 0 empty & closed, group 1 has 1 pos at idx 2 & single-verified hit!
    gdf = pd.DataFrame(
        [
            {"member_ids": "a0|a1|a2|a3"},
            {"member_ids": "b0|b1|b2|b3"},
        ]
    )
    y_map = {"a0": 0, "a1": 0, "a2": 0, "a3": 0, "b0": 0, "b1": 0, "b2": 1, "b3": 0}
    cl_map = {k: k for k in y_map}
    s0_map = {
        k: {"prob_true": 0.9 if y_map[k] == 1 else 0.05, "prompt_tokens": 1000, "rate": 50.0}
        for k in y_map
    }
    grp_obs = {
        ("a0", "a1", "a2", "a3"): {
            "prompt_tokens": 1200,
            "rate": 50.0,
            "choice_probs": [0.95, 0.01, 0.01, 0.01, 0.01, 0.01],
        },
        ("b0", "b1", "b2", "b3"): {
            "prompt_tokens": 1200,
            "rate": 50.0,
            "choice_probs": [0.10, 0.01, 0.01, 0.87, 0.005, 0.005],
        },
    }
    res = evaluate_group_structure(
        kind="S2",
        groups_df=gdf,
        s0_map=s0_map,
        grp_obs_map=grp_obs,
        y_map=y_map,
        cluster_map=cl_map,
        op="filter",
        tier_rate_steady=50.0,
        s0_platt=(1.0, 0.0),
        n_boot=100,
    )
    # Group cost = 2400 tok; fallback = 1 item (1000 tok); S0 full = 8000 tok -> cr = 3400/8000 = 0.425
    assert res["cr_steady"] == pytest.approx(0.425)
    assert res["recall"] == pytest.approx(1.0)
    assert res["s2_single_verify_rate"] == pytest.approx(0.5)
    assert res["s2_witness_hit_rate"] == pytest.approx(1.0)
    assert res["fallback_item_rate"] == pytest.approx(1.0 / 8.0)


def test_paid_routing_identifies_sparse_vs_dense_bucket_and_beats_uniform():
    # Bucket b0: 20 empty groups (S1 closes all at 0.25 tok ratio -> 0.25x!)
    # Bucket b1: 20 dense groups (S1 opens all at 0.80 tok ratio -> 1.80x!)
    s0_map, base_pred, y_map, cl_map = {}, {}, {}, {}
    b_s1 = {"b0": [], "b1": []}
    b_s2 = {"b0": [], "b1": []}
    for b_idx, b_name in enumerate(("b0", "b1")):
        for g in range(20):
            mems = [f"{b_name}_g{g}_m{j}" for j in range(4)]
            for m in mems:
                s0_map[m] = {"prompt_tokens": 1000, "rate": 50.0, "prob_true": 0.9 if b_idx == 1 else 0.01}
                base_pred[m] = bool(b_idx == 1)
                y_map[m] = int(b_idx == 1)
                cl_map[m] = m
            b_s1[b_name].append(
                {
                    "group_key": f"{b_name}_g{g}",
                    "member_item_ids": mems,
                    "prompt_tokens": 1000 if b_idx == 0 else 3200,
                    "rate": 50.0,
                    "p_group_positive": 0.02 if b_idx == 0 else 0.98,
                }
            )
            b_s2[b_name].append(
                {
                    "group_key": f"{b_name}_g{g}",
                    "member_item_ids": mems,
                    "prompt_tokens": 1100 if b_idx == 0 else 3400,
                    "rate": 50.0,
                    "choice_probs": [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
                    if b_idx == 0
                    else [0.01, 0.01, 0.01, 0.01, 0.01, 0.95],
                }
            )

    rows = _run_paid_routing_query(
        task="synthetic_test",
        op="filter",
        tier="tdec_4b",
        k=4,
        bucket_s1=b_s1,
        bucket_s2=b_s2,
        s0_map=s0_map,
        base_pred=base_pred,
        y_map=y_map,
        cluster_map=cl_map,
        tier_rate_steady=50.0,
        feature_fee=0.0,
        seeds=(20261213,),
    )
    by_mode = {r["mode"]: r for r in rows}
    assert by_mode["Direct_S0"]["cr"] == pytest.approx(1.0)
    # Paid_PerBucket should choose S1 on b0 and S0 on b1 -> strictly cheaper than Direct_S0 & Paid_Uniform!
    assert json.loads(by_mode["Paid_PerBucket"]["route"]) == {"b0": "S1", "b1": "S0"}
    assert by_mode["Paid_PerBucket"]["cr"] < by_mode["Paid_Uniform"]["cr"]
    assert by_mode["Paid_PerBucket"]["cr"] < 0.85
    assert by_mode["Oracle_PerBucket"]["cr"] <= by_mode["Paid_PerBucket"]["cr"] + 1e-12
    # Singleton check
    assert _eval_group_action("S1", {"member_item_ids": ["x"]}) == (0,)


@pytest.mark.skipif(
    not Path("runs/main2/controlled-sparse-eval/manifest.json").exists(),
    reason="controlled-sparse-eval not generated yet",
)
def test_s23_controlled_sparse_eval_artifacts():
    out = Path("runs/main2/controlled-sparse-eval")
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["total_cells"] == 160
    cells = pd.read_csv(out / "s23_r1_r4_cells.csv")
    assert len(cells) == 160
    assert not cells["task"].str.startswith("semceb_").any()
    assert Path("docs/experiments/main2/external-gold/figures/s23-r1-r4-regimes.png").exists()


@pytest.mark.skipif(
    not Path("runs/main2/selectivity-sweep/eval_manifest.json").exists(),
    reason="selectivity sweep eval not generated yet",
)
def test_selectivity_sweep_manifest_and_eval_integrity():
    sdir = Path("runs/main2/selectivity-sweep")
    proto = json.loads((sdir / "protocol.json").read_text(encoding="utf-8"))
    assert proto["workload_size_n"] == 400
    assert proto["max_prompt_tokens_verified"] == 16384
    u = pd.read_csv(sdir / "unique_groups_manifest.csv")
    assert (u["actual_s1_prompt_tokens"] <= 16384).all()
    assert (u["actual_s2_prompt_tokens"] <= 16384).all()
    assert not u["task"].str.startswith("semceb_").any()

    ev = json.loads((sdir / "eval_manifest.json").read_text(encoding="utf-8"))
    assert ev["total_seed_runs"] == 1872
    assert ev["total_grid_cells"] == 312
    opt = pd.read_csv(sdir / "sweep_optimal_regions.csv")
    assert len(opt) == 312
    assert not opt["task"].str.startswith("semceb_").any()
    for fn in (
        "s23-sweep-cost-curves.png",
        "s23-sweep-utility-recall.png",
        "s23-sweep-optimal-heatmap.png",
    ):
        p = Path("docs/experiments/main2/external-gold/figures") / fn
        assert p.exists() and p.stat().st_size > 20_000


@pytest.mark.skipif(
    not Path("runs/main2/natural-routing-eval/manifest.json").exists(),
    reason="natural-routing-eval not generated yet",
)
def test_natural_full_coverage_and_paid_routing_artifacts():
    ndir = Path("runs/main2/natural-routing-eval")
    man = json.loads((ndir / "manifest.json").read_text(encoding="utf-8"))
    assert man["s22_bucket_cells"] == 224
    assert man["s22_full_query_cells"] == 64
    assert man["s24_natural_rows"] == 896
    assert man["s24_synthetic_rows"] == 448

    b = pd.read_csv(ndir / "s22_full_ext8_per_bucket.csv")
    q = pd.read_csv(ndir / "s22_full_ext8_queries.csv")
    r = pd.read_csv(ndir / "s24_paid_routing_ext8.csv")
    syn = pd.read_csv(ndir / "s24_paid_routing_synthetic_4b.csv")
    for df in (b, q, r, syn):
        assert not df["task"].str.startswith("semceb_").any()
    # Natural 8 tasks 100% coverage sum = 61,835
    q4 = q[(q["tier"] == "tdec_4b") & (q["k"] == 4)]
    assert int(q4["n_items"].sum()) == 61835
    # Verify Oracle_PerBucket <= Direct_S0 on every cell
    orc = r[r["mode"] == "Oracle_PerBucket"]
    assert (orc["cr"] <= 1.0 + 1e-9).all()
    # Verify synthetic tasks are strictly isolated (prefixed synthetic_4b_)
    assert syn["task"].str.startswith("synthetic_4b_").all()
    for fn in ("s22-full-ext8-buckets.png", "s24-paid-routing-ext8.png"):
        p = Path("docs/experiments/main2/external-gold/figures") / fn
        assert p.exists() and p.stat().st_size > 20_000


def test_eval_s2_direct_vs_verify_exact_cost_and_fp_math():
    from experiments.main2.eval_s2_direct_cal import eval_s2_group_list

    # 2 groups of k=4: g0 closed (all neg); g1 single-witness at idx 1 (true pos -> saves 1 S0 call when direct!)
    mems = [("a0", "a1", "a2", "a3"), ("b0", "b1", "b2", "b3")]
    y_map = {"a0": 0, "a1": 0, "a2": 0, "a3": 0, "b0": 0, "b1": 1, "b2": 0, "b3": 0}
    cl_map = {k: k for k in y_map}
    s0_map = {k: {"prompt_tokens": 1000, "prob_true": 0.9 if y_map[k] else 0.05} for k in y_map}
    s2_map = {
        mems[0]: {"prompt_tokens": 1200, "choice_probs": [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]},
        mems[1]: {"prompt_tokens": 1200, "choice_probs": [0.10, 0.01, 0.87, 0.005, 0.005, 0.01]},
    }
    r_ver = eval_s2_group_list(
        member_lists=mems,
        s0_map=s0_map,
        s2_map=s2_map,
        y_map=y_map,
        cl_map=cl_map,
        op="filter",
        rate=50.0,
        s0_ab=(1.0, 0.0),
        theta0=0.90,
        theta1=0.95,
        direct=False,
        n_boot=50,
    )
    r_dir = eval_s2_group_list(
        member_lists=mems,
        s0_map=s0_map,
        s2_map=s2_map,
        y_map=y_map,
        cl_map=cl_map,
        op="filter",
        rate=50.0,
        s0_ab=(1.0, 0.0),
        theta0=0.90,
        theta1=0.95,
        direct=True,
        witness_ab=(1.0, 0.0),
        n_boot=50,
    )
    # Verify: (2400 + 1000) / 8000 = 0.425; Direct: 2400 / 8000 = 0.300 (saves exactly 1/8 = 0.125!)
    assert r_ver["cr"] == pytest.approx(0.425)
    assert r_ver["sv_s0_share"] == pytest.approx(0.125)
    assert r_dir["cr"] == pytest.approx(0.300)
    assert r_dir["sv_s0_share"] == pytest.approx(0.0)
    assert r_dir["recall"] == pytest.approx(1.0)
    assert r_dir["sv_direct_fp_rate"] == pytest.approx(0.0)


@pytest.mark.skipif(
    not Path("runs/main2/s2-direct-cal-eval/manifest.json").exists(),
    reason="s2-direct-cal-eval not generated yet",
)
def test_s2_direct_cal_artifacts_and_zero_leakage():
    odir = Path("runs/main2/s2-direct-cal-eval")
    man = json.loads((odir / "manifest.json").read_text(encoding="utf-8"))
    assert man["zero_overlap_verified"] is True
    assert man["prevalence_agnostic_threshold_selection"] is True
    assert man["sweep_grid_cells"] == 312
    assert sum(man["sweep_winner_counts_with_s2_auto"].values()) == 312

    for fn in ("s2_cal_params.csv", "s2_sweep_oos_summary.csv", "s2_natural_oos_summary.csv"):
        df = pd.read_csv(odir / fn)
        assert not df["task"].str.startswith("semceb_").any(), f"SemCEB leaked in {fn}"
    # BioDEX auto-cal must achieve 0 OOS violations across all 72 sweep cells
    agg = pd.read_csv(odir / "s2_sweep_oos_summary.csv")
    bio_auto = agg[(agg["task"] == "biodex_reaction") & (agg["arm"] == "S2_Auto_Cal")]
    assert int((bio_auto["ci_lo_min"] < -0.01).sum()) == 0
    for fn in ("s23-s2-direct-factorial.png", "s23-s2-direct-heatmap.png"):
        p = Path("docs/experiments/main2/external-gold/figures") / fn
        assert p.exists() and p.stat().st_size > 20_000
