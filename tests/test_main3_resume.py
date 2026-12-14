"""Exercise Main 3 resume paths without live services or frozen data."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd
import pytest

from experiments.main3 import run_cpu as cpu
from experiments.main3.priors import load_config
from experiments.main3.provenance import fingerprint
from experiments.main3.validation import validate_certification


def test_shard_override_only_reads_and_never_adopts_old_certificates(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu, "SHARDS_DIR", tmp_path)
    monkeypatch.setattr(cpu, "_INPUTS", {"source_sha256": "current"})
    monkeypatch.setattr(cpu, "_STAMP_OVERRIDES", {})
    old = tmp_path / "3_2b__0123456789ab" / "task.parquet"
    cpu._save_shard(old, [{"task_id": "old"}])
    with pytest.raises(ValueError, match="3_4b"):
        cpu._configure_reuse(["3_4b=0123456789ab"])
    cpu._configure_reuse(["3_2b=0123456789ab"])
    assert cpu._read_path("3_2b", "task") == old
    with pytest.raises(ValueError, match="incompatible shard"):
        cpu._load_shard(old, ("task", "U_bal", 1, None, load_config()))
    current = cpu._shard_path("3_2b", "task")
    cpu._save_shard(current, [{"task_id": "new"}])
    assert cpu._read_path("3_2b", "task") == current
    assert pd.read_parquet(old).task_id.tolist() == ["old"]
    assert cpu._shard_path("3_2b", "missing").parent == current.parent


def test_runtime_fingerprint_tracks_snapshot_and_config(tmp_path):
    cfg = load_config()
    cfg["inputs"]["snapshot"] = str(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("a")
    a = fingerprint(cfg, "run_cpu")
    manifest.write_text("b")
    b = fingerprint(cfg, "run_cpu")
    assert a["snapshot_sha256"] != b["snapshot_sha256"]
    cfg["certificate"]["audit_budget_share"] = 0.5
    assert b["settings_sha256"] != fingerprint(cfg, "run_cpu")["settings_sha256"]


def test_reject_legacy_mixed_certificate_rows_wrong_targets_and_overruns():
    cfg = load_config()
    cc = cfg["certificate"]
    cc["tasks"] = ["test"]
    cfg["budget_multipliers"][cc["budgets"]] = [1]
    cfg["seeds"]["audit_seeds"] = [1, 2]
    cc["epsilon_rules"]["offline_m_target_sensitivity"] = []
    cc["legal_matrix"] = {
        "finite_quota": {"ks": [25], "cells": [{"id": "return_set_soft", "target_mode": "soft"}]}
    }
    df = pd.DataFrame(
        {
            "task_id": "test",
            "budget_mult": 1,
            "query_type": "finite_quota",
            "limit_k": 25,
            "cell_id": "return_set_soft",
            "epsilon_regime": "online_m_star_free",
            "audit_seed": [1, 2],
            "exec_cost": 4,
            "exec_budget": 8,
            "total_budget": 10,
            "total_cost": 6,
            "audit_cost": 2,
            "audit_budget": 2.0,
            "eval_target": "soft",
            "target_mode": "soft",
            "covered": 1,
            "false_certification": 0,
            "true_hard_proxy_delta": -3,
            "true_soft_proxy_delta": -1,
            "true_proxy_delta": -1,
            "true_proxy_regret": 1,
            "status": "certified",
            "epsilon": 1.25,
            "cert_lower": -1,
            "cert_upper": 1,
        }
    )
    validate_certification(df, cfg)
    for bad in (
        df.drop(columns=["eval_target"]),
        df.assign(audit_budget=[2.0, float("nan")]),
        df.assign(true_proxy_delta=-3),
        df.assign(eval_target="hard"),
        df.iloc[:1],
        df.assign(audit_seed=[1, 1]),
        df.assign(audit_cost=3, total_cost=7),
        df.assign(audit_budget=3, audit_cost=3, total_cost=7),
    ):
        with pytest.raises(ValueError):
            validate_certification(bad, cfg)


def test_gpu_resume_after_interruption_skips_completed_runs(tmp_path, monkeypatch):
    live = pytest.importorskip("experiments.main3.run_live_gpu")
    cfg = load_config()
    lv = cfg["live_gpu_verification"]
    jobs = list(live._live_jobs(cfg))
    assert len(jobs) == 32
    monkeypatch.setattr(sys, "argv", ["run_live_gpu"])
    monkeypatch.setattr(live, "OUT_DIR", tmp_path)
    monkeypatch.setattr(live, "fingerprint", lambda *args: {"source_sha256": "v1"})
    monkeypatch.setattr(
        live, "Snapshot", lambda _: SimpleNamespace(meta={"models": {}, "inventory": {}})
    )
    monkeypatch.setattr(live, "Development", lambda *args: None)
    monkeypatch.setattr(live, "Encoder", lambda *args: None)
    monkeypatch.setattr(
        live, "build_all_cal_loto_priors", lambda cfg, tasks, **kw: dict.fromkeys(tasks)
    )
    monkeypatch.setattr(live, "load_task_bundle", lambda *args, **kw: (None, None))
    monkeypatch.setattr(live, "compute_task_meta", lambda *args, **kw: None)
    monkeypatch.setattr(live, "_build_encoded_requests_for_task", lambda *args: {"mock": 1})
    monkeypatch.setattr(live, "check_gpu_exclusive", lambda gpu: None)
    monkeypatch.setattr(live, "local_executor", lambda *args: nullcontext())
    monkeypatch.setattr(live, "_verify_gpu_released", lambda gpus: [])
    monkeypatch.setattr(live.time, "sleep", lambda _: None)
    completed = []
    pilots = []

    def simulate(**job):
        if job["group_label"] == "pilot_timing":
            pilots.append(job)
        elif len(completed) == 25 and len(pilots) == 1:
            raise RuntimeError("interrupt")
        else:
            completed.append({k: job[k] for k in jobs[0]})
        return {
            "run_group": job["group_label"],
            "strategy": job["strategy_name"],
            "base_arm": job["base_arm"],
            "max_actions_per_wave": job["max_w"],
            "task_id": job["task_id"],
            "budget_mult": job["b_mult"],
            "limit_k": job["limit_k"] or -1,
            "limit_label": str(job["limit_k"]),
            "objective": job["obj_name"],
            "seed": job["seed"],
            "audit_ok": True,
            "scheduler_cpu_sec": 1,
            "scheduler_wall_sec": 1,
            "wall_clock_sec": 2,
            "predicted_cost": 1,
            "measured_cost": 1,
            "utility_per_target_positive": 0.3,
        }

    monkeypatch.setattr(live, "_run_one_trajectory", simulate)
    with pytest.raises(RuntimeError, match="interrupt"):
        live.main()
    live.main()
    live.main()
    assert len(pilots) == 2
    assert completed == jobs
    manifest = json.loads((tmp_path / "live_gpu_manifest.json").read_text())
    assert manifest["resumed_trajectories"] == 25
    assert manifest["primary_trajectories"] == 24 and manifest["wave_ablation_trajectories"] == 8
    path = next(tmp_path.rglob("*.partial.csv"))
    df = pd.read_csv(path)
    df.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="out-of-order"):
        live._resume_live(path, jobs, lv)
