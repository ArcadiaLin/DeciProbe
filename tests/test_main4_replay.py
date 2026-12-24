"""Exercise the Main4 runner using a temporary synthetic snapshot only."""

import json
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.main4 import (
    adaptive_pointwise,
    adaptive_pointwise_report,
    analyze,
    certificates,
    cost_diagnostics,
    diagnostics,
    grid,
    group_usage,
    partition,
    primary_report,
    replay,
    tier_usage,
)
from system.layer2.acquisition.common import Request, digest
from system.layer2.acquisition.snapshot import Snapshot, publish
from system.v2.api import run_config
from system.v2.audit import audit_result


def test_grid_and_cal_preselection():
    assert (
        sum(len(list(grid.cells(task))) for task in grid.TASKS)
        * len(grid.SEEDS)
        * (1 + len(grid.BASELINES))
        == 36450
    )
    cell = grid.Cell("esci_exact", 0.60, 10)
    for arm in ("reg_paid_view_bge_shared_pool", "reg_total_pool_tune_5pct"):
        cfg = grid.config(cell, "test", arm, grid.SEEDS[0])
        b = cfg["query"]["budgets"]
        assert b["total"]["mult"] == 0.60
        if arm == "reg_paid_view_bge_shared_pool":
            assert b["part"] == b["exec"] == b["total"]
        else:
            assert "exec" not in b and "tune" not in b and b["tune_share"] == 0.05
    assert len(list(grid.certificate_specs(cell))) == 120
    with pytest.raises(ValueError):
        grid.config(cell, "cal", grid.MAIN, grid.SEEDS[0])
    scores = {
        a: {s: {"realized_utility": 1, "exec_cost": 1} for s in grid.SEEDS} for a in ("a", "b", "c")
    }
    assert replay.pick(scores, ["c", "b", "a"]) == "c"
    scores["a"][grid.SEEDS[0]]["exec_cost"] = 0
    assert replay.pick(scores, ["c", "b", "a"]) == "a"
    scores["b"][grid.SEEDS[-1]]["realized_utility"] = 2
    assert replay.pick(scores, ["c", "b", "a"]) == "b"
    scores["a"].pop(grid.SEEDS[0])
    with pytest.raises(ValueError):
        replay.pick(scores, ["a", "b"])


def synthetic(root, task, *, grouped=False, size=16):
    models = {tier: digest(tier) for tier in grid.PROTOCOL["model_pool"]["tiers"]}
    scheme = "bm25__zero_bucket_then_quantile__k4"
    features = []
    gold = []
    with (
        publish(
            root / "snapshot",
            {
                "source": "custom",
                "executor": "injected",
                "models": models,
                "protocol": "D2_famB_g5",
            },
        ) as writer,
        writer.task(task) as save,
    ):
        for split in ("cal", "test"):
            for i in range(size):
                cid = f"{split}_{i}"
                features.append(
                    {
                        "candidate_id": cid,
                        "split": split,
                        "source_candidate_key": cid,
                        "bm25": float(i + 1),
                        "keyword_overlap": 0.5,
                        "total_char_len": 100.0,
                        "constraint_cnt": 1.0,
                        "tfidf_cos": 0.1,
                    }
                )
                gold.append({"candidate_id": cid, "split": split, "label": i % 2})
                r = Request(task, split, "S0", cid, (cid,), ())
                for t in models:
                    p = 0.8 if i % 2 else 0.1
                    save(
                        r,
                        t,
                        digest([t, cid]),
                        digest(cid),
                        {
                            "tokens": 200,
                            "rate": 3.5,
                            "source": "measured",
                            "mass": 1.0,
                            "probs": [1 - p, p],
                        },
                    )
            if grouped:
                for b in range(4):
                    members = tuple(f"{split}_{i}" for i in range(b * 4, b * 4 + 4))
                    for kind, probs in (
                        ("S1", [0.1, 0.9]),
                        ("S2", [0.01, 0.01, 0.96, 0.01, 0.005, 0.005]),
                    ):
                        gid = f"group_{split}_{b}"
                        r = Request(
                            task,
                            split,
                            kind,
                            gid,
                            members,
                            (),
                            k=4,
                            bucket=f"{task}::{scheme}::b{b}",
                        )
                        for t in models:
                            save(
                                r,
                                t,
                                digest([t, gid, kind]),
                                digest([gid, kind]),
                                {
                                    "tokens": 240,
                                    "rate": 3.5,
                                    "source": "measured",
                                    "mass": 1.0,
                                    "probs": probs,
                                },
                            )
    specs = (
        {
            task: {
                scheme: {
                    "feat_name": "bm25",
                    "kind": "1d",
                    "variant": "zero_bucket_then_quantile",
                    "has_zero_bucket": True,
                    "edges": [4.5, 8.5, 12.5],
                }
            }
        }
        if grouped
        else {}
    )
    (root / "bucket_definitions.json").write_text(json.dumps(specs))
    for name, rows in (("features", features), ("eval_labels", gold)):
        (root / name).mkdir()
        pq.write_table(pa.Table.from_pylist(rows), root / name / f"{task}.parquet")


def test_replay_resume_and_audit(tmp_path, monkeypatch):
    task = "ag_business"
    synthetic(tmp_path, task)
    for d in (grid.WA, grid.TEMPLATE["data"], grid.TEMPLATE["catalog"]):
        monkeypatch.setitem(d, "snapshot", str(tmp_path / "snapshot"))
        monkeypatch.setitem(d, "features_dir", str(tmp_path))
    cell = grid.Cell(task, 1.0, 10)
    root = tmp_path / "results"
    root.mkdir()
    args = (root, cell, "cal", grid.BASELINES, "synthetic")
    totals = replay.run_cell(args, report=True)
    assert totals["trajectories"] == totals["audited"] == 70
    assert totals["resumed"] == 0 and totals["trace_bytes"] > 0
    resumed = replay.run_cell(args, report=True)
    assert resumed["resumed"] == 70 and resumed["trace_bytes"] == totals["trace_bytes"]
    selected = replay.selection(root, cell, "synthetic")
    assert selected["candidate_pool"] in replay.CHOICE["candidate_pool"]
    assert replay.run_cell((root, cell, "test", (grid.MAIN, *grid.BASELINES), "synthetic")) == 75
    observed = analyze.records(root, cell, "synthetic")
    pairs = analyze.paired(cell, observed, selected["candidate_pool"], "reference")
    assert pairs["supply"] == 8
    row = cost_diagnostics.compare(cell, observed, selected["candidate_pool"])
    assert row["delta_reference"] == pairs["difference"]
    assert row["reference_supply"] == pairs["supply"]
    assert row["main_cpu_s"] >= 0 and row["main_offline_wall_s"] >= 0
    assert cost_diagnostics.summarize([row])["median_delta_gpu_s"] == row["delta_gpu_s"]
    with pytest.raises(ValueError, match="primary comparator"):
        cost_diagnostics.compare(cell, observed, "probe_then_freeze_w3")
    assert len(analyze.describe(cell, observed)) == 15
    path = replay.result_path(root, cell, "test", grid.MAIN, grid.SEEDS[0])
    data, _, check = replay.inputs_for(root, task, "test")
    doc = replay.trace_read(path.with_suffix(".trace"))
    assert audit_result(doc, data.bundle).ok
    snapshot = Snapshot(tmp_path / "snapshot")
    projected = tier_usage.actions_used(
        path.with_suffix(".trace"), data.bundle.actions, snapshot.version
    )
    assert list(projected) == [
        (rq["purpose"], rq["tier"], rq["members"][0])
        for wave in doc["waves"]
        for rq in wave.get("requests", [])
    ]
    with pytest.raises(ValueError, match="inventory mismatch"):
        check.verify(snapshot, task, "test", replace(data.bundle, actions=data.bundle.actions[:-1]))
    path.with_suffix(".trace").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint"):
        replay.load_record(path, "synthetic")


def test_cost_dominance_keeps_axes_separate():
    assert cost_diagnostics.dominates(0, 0, -1)
    assert cost_diagnostics.dominates(1, 0, 0)
    assert not cost_diagnostics.dominates(0, 0, 0)
    assert not cost_diagnostics.dominates(-1, -1, -1)
    assert not cost_diagnostics.dominates(1, 0.01, -100)
    assert not cost_diagnostics.dominates(1, -100, 0.01)


def test_group_usage_excludes_probes_and_counts_obligations_separately():
    group = {
        "kind": "S1",
        "purpose": "group",
        "fresh": [0, 1],
        "members": ["a", "b", "c"],
        "extra": False,
    }
    waves = [
        {
            "requests": [
                group | {"extra": True, "purpose": "probe_group"},
                {"kind": "S0", "purpose": "probe_pair"},
                group,
                {"kind": "S0", "purpose": "verify"},
            ],
            "results": [{}, {}, {"gate": {"branch": "open", "verify": [0, 1]}}, {}],
        },
        {
            "requests": [group | {"kind": "S2", "fresh": [1, 2]}],
            "results": [{"gate": {"branch": "one", "verify": [1]}}],
        },
        {"stop": "no_affordable_action"},
    ]
    c = group_usage.request_counts(waves)
    assert c["dispatched"] == 5 and c["group"] == 2
    assert c["group_S1"] == c["group_S2"] == c["probe_group_S1"] == 1
    assert c["fresh"] == 4 and c["distinct_members"] == 3
    assert c["verify"] == c["probe_pair"] == 1 and c["required"] == 3


def test_tier_usage_separates_exploration_scan_upgrade_and_probes():
    req = [
        ("explore", "tdec_2b", "a"),
        ("scan", "tdec_2b", "b"),
        ("probe_group", "tdec_0p8b", "c"),
    ]
    c = tier_usage.summarize(req)
    assert c["first_tdec_2b"] == c["scan_only_tdec_2b"] == c["mixed_all"] == 1
    assert c["mixed_nonprobe"] == c["mixed_scan"] == c["with_upgrade"] == 0
    req.extend([("upgrade", "tdec_4b", "b"), ("upgrade", "tdec_9b", "b")])
    c = tier_usage.summarize(req)
    assert c["mixed_nonprobe"] == c["with_upgrade"] == c["upgraded_candidates"] == 1
    assert c["mixed_primary"] == c["mixed_scan"] == 0
    req.append(("scan", "tdec_9b", "d"))
    c = tier_usage.summarize(req)
    assert c["mixed_primary"] == c["mixed_scan"] == c["scan_new_tier"] == 1


def test_report_keeps_all_limits_and_both_targets():
    stats = {
        "n_tasks": len(grid.TASKS),
        "n_candidates": grid.WA["total_test_candidates"],
        "n_sources": 1,
        "sources": {"a": 0.1},
        "D_macro": 0.1,
        "task_macro": 0.1,
        "candidate_weighted": 0.1,
        "without_biodex": 0.1,
        "merged_deepmatcher": 0.1,
        "per_candidate": 0.1,
        "subtables": {
            "operator": {},
            "cohort": {},
            "design_profile": {"nine_cell_macro": 0.1},
            "actual_target": {"nine_cell_macro": 0.1},
        },
    }
    estimates = {
        f"{target}_{arm}": stats | {"D_macro": score, "sources": {"a": score}}
        for target, score in (("reference", 0.1), ("gold", -0.2))
        for arm in (*grid.BASELINES, "candidate_pool", "secondary_all_deployable_pool")
    }
    blocks = [
        {
            "limit": c.limit,
            "mult": c.mult,
            "estimates": estimates,
            "reference_primary_interval": {"low": -0.05, "high": 0.25, "p": 0.18},
            "bh_and_ci": False,
        }
        for c in grid.cells("ag_business")
    ]
    rows, sources = primary_report.primary_rows({"grid": blocks})
    assert len(rows) == 18 and len(sources) == 36
    assert {r["limit"] for r in rows} == {None, 10, 100}
    assert all(r["reference"] == 0.1 and r["gold"] == -0.2 for r in rows)
    for wrong in (blocks[:-1], blocks + [blocks[0]]):
        with pytest.raises(ValueError, match="budget / limit"):
            primary_report.primary_rows({"grid": wrong})


def test_paired_stats():
    rows = [
        {"task": "a1", "source": "a", "supply": 10, "difference": 10, "n": 100},
        {"task": "a2", "source": "a", "supply": 2, "difference": 0, "n": 50},
        {"task": "b1", "source": "b", "supply": 5, "difference": -5, "n": 25},
        {"task": "c1", "source": "c", "supply": 0, "difference": -2, "n": 25},
    ]
    result = analyze.aggregate(rows)
    assert result["sources"] == {"a": 0.5, "b": -1}
    assert result["D_macro"] == -0.25
    assert result["task_macro"] == 0
    assert result["zero_supply"] == ["c1"]
    assert result["per_candidate"] == 3 / 200
    assert analyze.interval(result["sources"]).clusters == 2
    gold = {"n_returned": 10, "satisfiable_quota": 10, "M": 100, "tp": 9}
    assert analyze.f1(gold, official=True) == 0.9
    assert analyze.f1(gold) == 18 / 110


@pytest.fixture
def grouped_data(tmp_path, monkeypatch):
    task = "esci_exact"
    synthetic(tmp_path, task, grouped=True)
    for d in (grid.WA, grid.TEMPLATE["data"], grid.TEMPLATE["catalog"]):
        monkeypatch.setitem(d, "snapshot", str(tmp_path / "snapshot"))
        monkeypatch.setitem(d, "features_dir", str(tmp_path))
    root = tmp_path / "results"
    root.mkdir()
    data, cat, checks = replay.inputs_for(root, task, "test")
    return task, root, data, cat, checks


def test_partition_one_query_and_lossless_trace(grouped_data):
    task, root, data, cat, checks = grouped_data
    cell = grid.Cell(task, 3.50, 10)
    seed = grid.SEEDS[0]
    choices = partition.eligible_plans(task)
    assert len(choices) == 28 and len(partition.PLANS) == 56
    assert set(partition.STATIC) == {a for p in partition.PLANS.values() for a in p.arms}
    groups = set()
    for arm in ("up_bm25_group_0_uniform", "up_bm25_group_1_tilted", "up_bm25_band_lex_uniform"):
        assert arm in choices
        cfg = partition.plan_config(cell, arm, seed)
        doc = partition.run_plan(cfg, data, cat).to_json()
        assert audit_result(doc, data.bundle).ok
        assert len(doc["returned"]) <= 10
        assert len({d["bucket"] for d in doc["decisions"].values()}) == 4
        reqs = [r for w in doc["waves"] for r in w.get("requests", [])]
        assert len({r["key"] for r in reqs}) == len(reqs)
        for r in reqs:
            assert len({doc["decisions"][c]["bucket"] for c in r["members"]}) == 1
            if r["kind"] != "S0":
                groups.add(r["kind"])
        path = root / f"{arm}.trace"
        replay.trace_write(path, doc, checks.index)
        assert replay.trace_read(path) == doc
        bad = checks.index.encode(doc)
        bad["original"] = "changed"
        with pytest.raises(ValueError, match="lossless"):
            checks.index.decode(json.loads(json.dumps(bad)))
    assert groups == {"S1", "S2"}


def test_post_freeze_certificates(grouped_data):
    task, root, data, cat, checks = grouped_data
    cell = grid.Cell(task, 1.0, 10)
    seed = grid.SEEDS[0]
    cfg = grid.config(cell, "test", grid.MAIN, seed)
    path = replay.result_path(root, cell, "test", grid.MAIN, seed)
    path.parent.mkdir(parents=True)
    replay.execute(
        cfg,
        data,
        cat,
        checks,
        path,
        identity="test",
        cell=cell,
        arm=grid.MAIN,
        seed=seed,
        split="test",
    )
    doc = replay.trace_read(path.with_suffix(".trace"))
    original = digest(doc)
    frozen = certificates.FrozenExecution(data, doc, cell, seed)
    for label, mult, spec in list(grid.certificate_specs(cell))[::30]:
        row = frozen.run(label, mult, spec)
        cfg["query"]["budgets"]["audit"] = {"tier": "tdec_0p8b", "mult": mult}
        cfg["certification"] = spec
        direct = run_config(cfg, data=data, catalog=cat).to_json()
        joined = certificates.attach(doc, row)
        for k in ("certificate", "ledger", "returned", "decisions", "overruns", "by_purpose"):
            assert joined[k] == direct[k]
        assert digest(doc) == original
        assert audit_result(joined, data.bundle).ok
    trials = list(certificates.checkpoint(root, "test", cell, seed))
    assert len(trials) == 120
    assert trials == list(certificates.checkpoint(root, "test", cell, seed))
    assert not list(grid.certificate_specs(replace(cell, limit=None)))
    assert digest(doc) == original


def test_hindsight_picks_mean_and_preserves_static_space():
    cell = grid.Cell("esci_exact", 1.0, 10)
    plan = next(iter(partition.PLANS))

    def runs(scores):
        return {
            s: {
                "budgets": {"exec": 1.0},
                "n_candidates": 100,
                "median_s0_tokens": 600,
                "metrics": {
                    "realized_utility": u,
                    "reference": {"M": 25, "n_labeled": 100, "utility": u, "satisfiable_quota": 10},
                },
            }
            for s, u in zip(grid.SEEDS, scores, strict=True)
        }

    observed = {a: runs([0] * 5) for a in partition.STATIC}
    observed[grid.MAIN] = runs([8] * 5)
    observed["lexical_4b"] = runs([6] * 5)
    observed["fixed_4b"] = runs([10, 2, 2, 2, 2])
    observed[plan] = runs([0] * 5)
    result = diagnostics.hindsight_cell(cell, observed, [plan])
    assert result["means"] == {"U_0": 0, "U_S": 6, "U_P": 6, "U_A": 8}
    assert result["selected"]["U_P"] == "lexical_4b"
    assert result["contrasts"]["D_online"]["difference"] == 2
    observed[plan] = runs([9] * 5)
    result = diagnostics.hindsight_cell(cell, observed, [plan])
    assert result["contrasts"]["H_part"]["difference"] == 3
    observed[plan].pop(grid.SEEDS[-1])
    with pytest.raises(ValueError, match="unpaired"):
        diagnostics.hindsight_cell(cell, observed, [plan])


def test_subtables_and_frozen_stages():
    rows = [
        {
            "task": t,
            "source": meta["source"],
            "supply": 10,
            "M": 30,
            "n": 100,
            "difference": 1,
            "median_s0_tokens": 600,
        }
        for t, meta in grid.TASKS.items()
    ]
    summary = analyze.stratify(rows)
    assert {k: len(v["tasks"]) for k, v in summary["operator"].items()} == {
        "filter": 15,
        "two_table_join": 10,
        "self_join": 2,
    }
    assert {k: len(v["tasks"]) for k, v in summary["cohort"].items()} == {
        "reuse": 8,
        "new_source": 14,
        "new_predicate": 5,
    }
    assert len(summary["design_profile"]["cells"]) == 9
    assert summary["actual_target"]["cells"]["long_dense"]["positive"] == 27
    assert {
        stage: sum(len(arms) * len(grid.SEEDS) for c, arms in diagnostics.comparisons(stage))
        for stage in diagnostics.AUXILIARY
    } == {
        "core": 31590,
        "extensions": 17010,
        "transfer": 2430,
        "regimes": 11145,
        "stress": 4860,
        "fixed_cost": 2430,
    }
    assert (
        len({c.key() for c in grid.cells("go_grief", arm="reg_joint_budget_and_epsilon_ref")}) == 18
    )


def test_transfer_rejects_complementary_predicates(grouped_data, monkeypatch):
    from types import SimpleNamespace

    task, root, data, _, _ = grouped_data
    allowed = [t for t, v in grid.TASKS.items() if v["source"] != "esci"]
    monkeypatch.setattr(replay, "load_task", lambda *args, **kw: data)

    def fake(*args, **kw):
        assert kw["split"] == "cal" and kw["leave_source_out"]
        return SimpleNamespace(sources=[f"v:{t}:cal" for t in allowed])

    monkeypatch.setattr(replay, "catalog_for", fake)
    replay.inputs_for(root, task, "test", True)
    allowed.append("esci_complement")
    replay._load_inputs.cache_clear()
    with pytest.raises(ValueError, match="unexpected calibration sources"):
        replay.inputs_for(root, task, "test", True)


def test_probe_totals_follow_reservation_transitions():
    from math import fsum

    from system.v2.budget import Ledger
    from system.v2.contract import Budgets

    ledger = Ledger(Budgets(exec=10.0))

    def exact():
        assert ledger.extra_used() == fsum(e.amount for e in ledger.entries.values() if e.extra)

    assert ledger.reserve("regular", "exec", 0.7, purpose="scan")
    assert ledger.reserve(
        "probe", "exec", 0.2, purpose="probe_group", extra=True, followup=("c", 0.9)
    )
    exact()
    assert ledger.adjust_commitment("c", 0.75)
    assert ledger.draw_commitment("c", "pair", 0.55, purpose="probe_pair")
    exact()
    ledger.launch(["pair", "probe"])
    ledger.settle("probe", 0.23)
    ledger.settle("pair", 0.38)
    exact()
    ledger.release("c")
    assert ledger.commit("cancel", "exec", 0.17, extra=True)
    exact()
    ledger.release("cancel")
    exact()


def test_adaptive_pointwise_reduces_to_a_at_width_32(tmp_path, monkeypatch):
    """Each underlying policy must emit A's own queue under the original width."""
    task = "ag_business"
    synthetic(tmp_path, task, size=119)
    for d in (grid.WA, grid.TEMPLATE["data"], grid.TEMPLATE["catalog"]):
        monkeypatch.setitem(d, "snapshot", str(tmp_path / "snapshot"))
        monkeypatch.setitem(d, "features_dir", str(tmp_path))
    data, cat, _ = replay.inputs_for(tmp_path, task, "test")
    adaptive_pointwise.check_plan()
    assert adaptive_pointwise.EXPECTED == 31590
    assert tuple(adaptive_pointwise.ARMS.values()) == tuple(grid.BASELINES[:-1])
    assert "probe_then_freeze_w3" not in adaptive_pointwise.POOL
    monkeypatch.setattr(
        adaptive_pointwise,
        "choose_wave_size",
        lambda *args: (32, {"mode": "fixed", "w": 32}),
    )
    for limit in (None, 10):
        cell = grid.Cell(task, 3.5, limit)
        for arm in adaptive_pointwise.POOL:
            cfg = grid.config(cell, "test", arm, grid.SEEDS[0])
            if "cascade" in arm:
                # Exercise the upgrade branch even on a highly separable fixture.
                cfg["strategy"]["args"]["band"] = [0.0, 1.0]
            fixed = run_config(cfg, data=data, catalog=cat).to_json()
            adaptive = adaptive_pointwise.run_query(cfg, data, cat).to_json()
            assert audit_result(adaptive, data.bundle).ok
            assert adaptive["config"]["params"]["batch"]["adaptive"]
            assert not fixed["config"]["params"]["batch"]["adaptive"]
            assert fixed["config"]["mechanisms"] == adaptive["config"]["mechanisms"]
            assert (
                fixed["config"]["params"] | {"batch": adaptive["config"]["params"]["batch"]}
                == adaptive["config"]["params"]
            )
            for key in ("returned", "decisions", "ledger", "stop_reason", "by_purpose"):
                assert fixed[key] == adaptive[key], (arm, limit, key)
            assert len(fixed["waves"]) == len(adaptive["waves"])
            for fa, fb in zip(fixed["waves"], adaptive["waves"], strict=True):
                assert fa.get("requests") == fb.get("requests")
                assert fa.get("results") == fb.get("results")


def test_adaptive_pointwise_calibration_and_resume(tmp_path, monkeypatch):
    """The supplement has its own selections and cannot open test labels during cal."""
    task = "ag_business"
    synthetic(tmp_path, task, size=90)
    for d in (grid.WA, grid.TEMPLATE["data"], grid.TEMPLATE["catalog"]):
        monkeypatch.setitem(d, "snapshot", str(tmp_path / "snapshot"))
        monkeypatch.setitem(d, "features_dir", str(tmp_path))
    root = tmp_path / "b"
    root.mkdir()
    cell = grid.Cell(task, 3.5, 10)
    identity = "test_b"
    with monkeypatch.context() as m:
        m.setattr(replay, "_external_labels", lambda *a: pytest.fail("cal opened external labels"))
        cat = replay.inputs_for(root, task, "cal")[1]
        args = root, cell, "cal", identity, cat.version
        totals, widths, actual = adaptive_pointwise.run_cell(*args)
        assert totals["audited"] == 65 and not totals["runs_with_overruns"]
        assert set(widths) <= {"1", "4", "8", "16", "32", "64"}
        assert any(w != "32" for w in widths)
        assert widths.total() == actual.total()
        assert adaptive_pointwise.run_cell(*args)[0]["resumed"] == 65
        selected = adaptive_pointwise.selection(root, cell, identity)
    assert selected in adaptive_pointwise.ARMS
    totals, widths, actual = adaptive_pointwise.run_cell(root, cell, "test", identity, cat.version)
    assert totals["audited"] == 65
    assert totals["dispatched"] == sum(int(k) * n for k, n in actual.items())
    test_path = replay.result_path(root, cell, "test", selected, grid.SEEDS[0])
    row = replay.load_record(test_path, identity)
    assert row["metrics"]["gold"]["n_labeled"] == 90
    assert row["catalog"] == cat.version
    assert row["stats"]["scheme"] == "single"
    assert set(row["by_purpose"]) <= {"scan", "upgrade"}
    with pytest.raises(ValueError, match="checkpoint"):
        adaptive_pointwise.selection(root, cell, "different_identity")
    wrong = replace(cell, mult=1.0)
    with pytest.raises(ValueError, match="bad adaptive trajectory"):
        adaptive_pointwise.checked(test_path, identity, wrong, "test", selected, grid.SEEDS[0])
    # One complete factorial comparison. B is selected on cal, and B_A
    # keeps the fixed arm's identity across the change in batch policy.
    a = "lexical_2b"
    c = "abl_fixed_batch_w32"
    primaries = (a, c, grid.MAIN)
    replay.run_cell((root, cell, "test", primaries, "test_primary"))
    primary = analyze.records(root, cell, "test_primary", primaries)
    variants = analyze.records(root, cell, identity, tuple(adaptive_pointwise.ARMS))
    arms = {
        "A": primary[a],
        "B_A": variants[f"adaptive_{a}"],
        "B": variants[selected],
        "D": primary[grid.MAIN],
    }
    partial, partial_info = adaptive_pointwise_report.compare(cell, arms)
    assert "C-A" not in partial["reference"] and partial_info["A_arm"] == a
    complete, info = adaptive_pointwise_report.compare(cell, arms | {"C": primary[c]})
    assert info["B_arm"] == selected
    for target in ("gold", "reference"):
        scores = complete[target]
        assert scores["D-B"] == partial[target]["D-B"]
        assert scores["D-B"]["difference"] == pytest.approx(
            info[f"D_{target}"] - info[f"B_{target}"]
        )
        assert scores["(D-B)-(C-A)"]["difference"] == pytest.approx(
            scores["D-C"]["difference"] - scores["B-A"]["difference"]
        )
    with pytest.raises(ValueError, match="unpaired treatment"):
        adaptive_pointwise_report.compare(cell, arms | {"B": {}})
    with pytest.raises(ValueError, match="unpaired catalog"):
        adaptive_pointwise_report.compare(
            cell, arms | {"D": {s: obs | {"catalog": "bad"} for s, obs in arms["D"].items()}}
        )
    replay.result_path(root, cell, "cal", selected, grid.SEEDS[0]).unlink()
    with pytest.raises(FileNotFoundError):
        adaptive_pointwise.selection(root, cell, identity)


def test_adaptive_pointwise_inference_uses_one_complete_family():
    groups = {}
    for cell in grid.cells("ag_business"):
        rows = [
            {
                "task": t,
                "source": meta["source"],
                "supply": 10,
                "n": 100,
                "difference": 1 if cell.limit is None else 0,
            }
            for t, meta in grid.TASKS.items()
        ]
        groups[cell.mult, cell.limit] = {"reference_D-B": rows}
    rows, blocks = adaptive_pointwise_report.aggregate_grid(groups)
    assert len(rows) == len(blocks) == 18
    assert sum(r["bh_ci"] for r in rows) == 6
    assert all(
        r["reference_D-B"] == pytest.approx(0.1 if r["limit"] is None else 0.0) for r in rows
    )
    groups[1.0, None]["reference_D-B"].pop()
    with pytest.raises(ValueError, match="missing task"):
        adaptive_pointwise_report.aggregate_grid(groups)
