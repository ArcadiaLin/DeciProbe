"""Exercise both sides of source locks and report writing without any run directory."""

import json
from pathlib import Path

import pytest

from eval import scoring
from experiments.unified import (
    audit_competition,
    audit_surfaces,
    competition,
    model_choice,
    results,
    surfaces,
)
from experiments.unified.common import save
from experiments.unified.data import sha
from experiments.unified.protocol import PRICING, SEEDS


@pytest.mark.parametrize(
    ("producer", "auditor"), [(surfaces, audit_surfaces), (competition, audit_competition)]
)
def test_auditor_checks_exact_source_set_and_contents(producer, auditor):
    files = producer.code()
    assert len(files) == len(set(files))
    good = {str(p): sha(p) for p in files}
    auditor.verify_code(good)
    runtime = "system/optimizer/planner.py"
    missing = {k: v for k, v in good.items() if k != runtime}
    for changed in (missing, missing | {"other.py": good[runtime]}, good | {runtime: "0" * 64}):
        with pytest.raises(ValueError, match="frozen source"):
            auditor.verify_code(changed)


def test_added_comparison_inherits_the_surface_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(model_choice, "verify_inputs", lambda: {"snapshot": "example", "tasks": []})
    inputs = {
        "step": "A",
        "seeds": list(SEEDS),
        "surface": PRICING,
        "tasks": [],
        "snapshot": "example",
        "code": {str(p): sha(p) for p in surfaces.code()},
    }
    save(tmp_path / "manifest.json", inputs)
    assert model_choice.cal_meta(tmp_path)["code"]["eval/scoring.py"] == sha(Path(scoring.__file__))
    inputs["code"].pop("uv.lock")
    monkeypatch.setattr(model_choice, "read", lambda _: inputs)
    with pytest.raises(ValueError, match="changed source"):
        model_choice.cal_meta(tmp_path)


def test_reporting_binds_the_offline_scorer_and_refuses_stale_sources(tmp_path, monkeypatch):
    source = Path(scoring.__file__)
    lock = {str(p): sha(p) for p in competition.code()}
    assert lock["eval/scoring.py"] == sha(source)
    inputs = {"step": "C", "seeds": list(SEEDS), "code": lock}
    save(tmp_path / "manifest.json", inputs)
    for phase in ("cal", "plan", "test"):
        save(tmp_path / f"{phase}.lock.json", {"digest": phase})
    monkeypatch.setattr(results, "stage_digest", lambda root, phase, identity: phase)
    monkeypatch.setattr(results, "inventory", list)
    monkeypatch.setattr(results, "cells", lambda root, phase: [])
    out = tmp_path / "aggregate"
    results.run(tmp_path, out, 1)
    report = json.loads((out / "report.json").read_bytes())
    assert report["official_scorer"] == sha(source)
    assert report["test_lock"] == "test"
    assert all(sha(out / f) == digest for f, digest in report["files"].items())
    lock["eval/scoring.py"] = "0" * 64
    monkeypatch.setattr(results, "read", lambda _: inputs)
    with pytest.raises(ValueError, match="missing C sources"):
        results.run(tmp_path, tmp_path / "wrong", 1)
    assert not (tmp_path / "wrong").exists()
