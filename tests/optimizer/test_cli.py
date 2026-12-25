"""Run the public entry point without site packages, local datasets or Python path settings."""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def invoke(cwd, *args, check=True):
    return subprocess.run(
        [sys.executable, "-E", "-B", "-S", "-m", "system", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=check,
        timeout=15,
    )


def test_checkout_with_only_the_public_runtime(tmp_path):
    # Explicit manifest so an accidental dependency on a local snapshot breaks this test.
    root = Path(__file__).resolve().parents[2]
    for source in (
        "__init__.py",
        "__main__.py",
        "contract/__init__.py",
        "contract/compiler.py",
        "contract/query.py",
        "dm/__init__.py",
        "dm/records.py",
        "dm/gates.py",
        "dm/backends/__init__.py",
        "dm/backends/replay.py",
    ):
        dst = tmp_path / "system" / source
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "system" / source, dst)
    shutil.copytree(
        root / "system/reference",
        tmp_path / "system/reference",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    raw = invoke(tmp_path, "--json").stdout
    assert raw == invoke(tmp_path, "--json").stdout
    report = json.loads(raw)
    assert report["source"] == "synthetic-v1"
    rows = {row["case"]: row for row in report["cases"]}
    assert len(rows) == 12
    for row in rows.values():
        assert row["trace_verified"]
        assert row["spent_ns"] == sum(step["charged_ns"] for step in row["trace"])
        assert row["spent_ns"] <= row["cap_ns"]
        assert not row["unfulfilled"]
    assert rows["balanced"]["selected"] == "ref:y"
    assert rows["high FP loss"]["selected"] == "ref:x"
    assert rows["protected hit"]["nominal"] == "ref:z"
    assert rows["protected hit"]["selected"] == "ref:y"
    proposal = next(v for v in rows["protected hit"]["options"] if v["nominal"])
    assert proposal["estimates"]["nominal"]["objective_delta"] == 0.60
    assert proposal["estimates"]["adverse"]["objective_delta"] == -0.60
    assert rows["cap 8"]["options"][1]["issues"] == ["reserve_exceeds_cap"]
    page = invoke(tmp_path, "--html").stdout
    assert "<script" not in page and "https://" not in page
    assert page.count('<input type="radio"') == page.count("<article ") == len(rows)
    assert page.count('class="selected"') == len(rows)
    assert "Protection blocks this switch" in page
    assert "+0.15 (independent model)" in page
    assert "reserve exceeds cap" in page
    assert "remaining cost 4.000" in invoke(tmp_path, "coverage", "--budget", "8").stdout
    assert "ref:x" in invoke(tmp_path, "choice", "--loss", "5").stdout
    assert "search_limited" in invoke(tmp_path, "--allowance", "0", "feedback").stdout
    bad = invoke(tmp_path, "coverage", "--budget", "7", check=False)
    assert bad.returncode == 2 and "affordable" in bad.stderr and "Traceback" not in bad.stderr


def test_public_unified_demo():
    result = subprocess.run(
        [sys.executable, "-m", "system", "unified"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    report = json.loads(result.stdout)
    assert report["source"] == "synthetic"
    assert report["selected"] == report["baseline"] == "B_opt_batch/lexical_2b"
    assert report["returned"] == ["a"]
    assert report["spent_ns"] == sum(w["fee_ns"] for w in report["batches"]) == 4
