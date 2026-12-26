"""Small, synthetic archive round trips; no private runs or model access."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from archive.main4_store import RUNS, load, restore_one

SCRIPT = Path(__file__).resolve().parents[1] / "archive" / "main4_store.py"


def run(*args, success=True):
    proc = subprocess.run(
        [sys.executable, SCRIPT, *args, "--jobs", "1"], check=False, capture_output=True
    )
    assert (proc.returncode == 0) == success, proc.stderr.decode()


def files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def archived(tmp_path):
    source, cold = tmp_path / "source", tmp_path / "cold"
    for name in RUNS:
        base = source / name
        base.mkdir(parents=True)
        (base / "manifest.json").write_bytes(b"{}\n")
        for task in ["task_a", "task_b"]:
            d = base / "cal" / "objective" / "backend" / task / "cell" / "arm"
            d.mkdir(parents=True)
            (d / "seed.trace").write_bytes(bytes(range(256)))
            (d / "seed.json").write_bytes(b'{"cost": 1.0}\n')
            (d / "old.error-0.json").write_bytes(b"{}")
    run("pack", cold, "--source", source)
    return source, cold


def test_rebuild_and_refuse_overwrite(archived, tmp_path):
    src, cold = archived
    out = tmp_path / "new"
    run("verify", cold, "--source", src)
    run("restore", cold, "--out", out)
    assert files(out) == files(src)
    run("restore", cold, "--out", out, success=False)
    run("pack", cold, "--source", src, success=False)
    partial = tmp_path / "partial"
    run("restore", cold, "--out", partial, "--task", "task_a")
    assert files(partial) == {k: v for k, v in files(src).items() if "task_b" not in k.parts}
    (src / RUNS[0] / "manifest.json").write_bytes(b"changed")
    run("verify", cold, "--source", src, success=False)


def test_reject_bad_shard_before_extraction(archived, tmp_path):
    _, cold = archived
    shard = load(cold)[0]
    archive = cold / shard["name"]
    archive.write_bytes(archive.read_bytes()[:-1])
    with pytest.raises(ValueError):
        restore_one((cold, shard, tmp_path / "out", None, None))
    assert not (tmp_path / "out").exists()


def test_compact_projection_and_exceptions(tmp_path):
    pytest.importorskip("msgspec", reason="optional PEP 723 archive builder")
    import pyarrow as pa
    import pyarrow.parquet as pq

    source, cold, hot = (tmp_path / p for p in ("src", "cold", "hot"))
    for run_name in RUNS:
        (source / run_name).mkdir(parents=True)
    cell = source / RUNS[0] / "cal" / "objective" / "backend" / "task_a" / "cell" / "arm"
    cell.mkdir(parents=True)
    doc = {
        "ledger": {"cost": 0.3},
        "returned": [7],
        "stop_reason": "done",
        "waves": [{"requests": 2, "policy": {"unused": 42}, "ledger_reserved": 0.4}],
        "decisions": {"p": [0.1], "deps": ["="], "closed_by": [[]]},
    }
    data = {
        "format": "main4-trace-v1",
        "original": "digest",
        "doc": doc,
        "updates": {"p_after": [0.1]},
        "requests": {"key": [4, 2], "gain": [1, 2]},
        "results": {"charge": [0.1, 0.2]},
    }
    raw = json.dumps(data).encode()
    trace = len(raw).to_bytes(8, "big") + pa.Codec("zstd").compress(raw, asbytes=True)
    for seed in (0, 1):
        summary = {
            "trace_sha256": sha256(trace).hexdigest(),
            "trace_bytes": len(trace),
            "audit": {
                "ok": True,
                "warnings": [],
                "failures": [],
                "checks": {"n_failures": 0, "dispatched": 2},
            },
            "metrics": {
                "n_returned": 1,
                "gold": None,
                "reference": {"utility": 1},
                "total_cost": 0.3,
            },
            "cell": {"task": "task_a"},
            "n_waves": 1,
            "seed": seed,
            "ledger": doc["ledger"],
            "stop_reason": "done",
            "overruns": [],
            "unfulfilled": [],
            "n_unverified": seed,
            "arm": "arm",
            "split": "cal",
        }
        (cell / f"{seed}.trace").write_bytes(trace)
        (cell / f"{seed}.json").write_text(json.dumps(summary))
    run("pack", cold, "--source", source)
    cmd = [sys.executable, SCRIPT.with_name("main4_compact.py"), cold, hot, "--jobs", "1"]
    subprocess.run(cmd, check=True)
    subprocess.run([*cmd, "--check-existing"], check=True)
    rows = pq.read_table(hot / "runs").to_pylist()
    assert [r["full"] for r in rows] == [False, True]
    assert rows[1]["summary"] == (cell / "1.json").read_bytes()
    assert pq.read_table(hot / "diagnostics").to_pylist() == [
        {"path": rows[1]["path"], "trace": trace}
    ]
    projected = json.loads(rows[0]["execution"])
    assert projected["doc"]["waves"] == [{"requests": 2, "ledger_reserved": 0.4}]
    assert projected["requests"] == {"key": [4, 2]}
    assert projected["results"] == data["results"]
    assert projected["doc"]["returned"] == [7]
