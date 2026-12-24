"""No model or real workload needed for the acquisition scheduler tests."""

import sqlite3

import pytest

from experiments.main4 import collect, dispatch, freeze
from system.contracts import ActionSpec, Observation
from system.layer2.acquisition.common import Request, digest
from system.layer2.acquisition.store import store

META = {"structures": {"S0": True}, "models": {"tdec_9b": "model"}, "inventory": "i"}
TIER = "tdec_9b"
EXPECTED = {"S0": 5, "S1": 0, "S2": 0, "prompt_tokens_per_tier": 100}


class FakeSource:
    def requests(self, task, *_):
        for i in range(5):
            yield Request(
                task, "cal", "S0", str(i), (str(i),), ("state", "question", {"a": "no", "b": "yes"})
            )
        yield Request(task, "cal", "S1", "group", ("0",), (), k=4)


class FakeLive:
    def __init__(self):
        self.calls = []

    def prepare(self, jobs):
        return [ActionSpec(k, r.kind, TIER, r.members, 20, 0) for r, k, _ in jobs], self

    def execute(self, actions):
        self.calls.extend(a.key for a in actions)
        return [Observation(a.key, (0.2, 0.8), card_seconds=1) for a in actions]


def build(path, task):
    live = FakeLive()
    runtime = {"identity": digest(META), "batch_size": 2}
    with store(path, True) as cache:
        cache.mode("local_dm")
        assert dispatch.locked(path)
        with pytest.raises(BlockingIOError), store(path, True):
            pytest.fail("double claim")
        for _ in range(2):
            collect.collect_task(
                FakeSource(), META, [4], TIER, task, cache, live, runtime, EXPECTED, path
            )
    assert not dispatch.locked(path)
    assert len(live.calls) == len(set(live.calls)) == 5


def test_worker_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "BASE", tmp_path)
    with store(tmp_path / "merged.sqlite", True) as merged:
        for task in ("a", "b"):
            path = tmp_path / f"{task}.sqlite"
            build(path, task)
            freeze.append_shard(merged.db, path, TIER, task, digest(META), EXPECTED)
        assert merged.db.execute("SELECT count(*) FROM observations").fetchone() == (10,)
        assert merged.db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert merged.accounting() == {"batches": 6, "card_seconds": 10, "unsettled_batches": 0}
        with pytest.raises(sqlite3.IntegrityError):
            freeze.append_shard(merged.db, path, TIER, task, digest(META), EXPECTED)
        assert merged.accounting()["batches"] == 6
        with pytest.raises(ValueError, match="mismatch"):
            freeze.append_shard(merged.db, path, TIER, "wrong", digest(META), EXPECTED)
        with path.open("ab") as f:
            f.write(b"damage")
        with pytest.raises(ValueError, match="mismatch"):
            freeze.append_shard(merged.db, path, TIER, task, digest(META), EXPECTED)


def test_schedule():
    card = {"containers": [], "processes": [], "used_mib": 4, "utilization": 0}
    assert dispatch.idle(card)
    for key, value in (
        ("containers", ["/other"]),
        ("processes", [1]),
        ("used_mib", 600),
        ("utilization", 9),
    ):
        assert not dispatch.idle(card | {key: value})
    free = {"complete": False, "claimed": False, "hours_left": 5}
    rows = {
        "large": {"busy": free | {"claimed": True}, "free": free},
        "small": {"free": free | {"hours_left": 6}},
    }
    assert dispatch.next_shard(rows, {}) == ("large", "free")
    assert dispatch.next_shard(rows, {0: "large"}) == ("small", "free")
    rows["small"]["free"]["complete"] = True
    rows["large"]["free"]["claimed"] = True
    assert dispatch.next_shard(rows, {}) is None


def test_charged_failures_and_interrupted_batches(tmp_path):
    from experiments.main4.resources import summarize_attempts

    details = {
        "task": "t",
        "tokens": 20,
        "runtime": {"gpu": 1, "concurrency": 32, "worker_sha256": "sha"},
    }
    with store(tmp_path / "retry.sqlite", True) as cache:
        action = ActionSpec("k", "S0", TIER, ("c",), 20, 0)
        cache.start(TIER, ["k"], details)
        i = cache.start(TIER, ["k"], details)
        cache.finish(
            i, [action], [Observation("k", (), invalid=True, card_seconds=4, error="failed")]
        )
        i = cache.start(TIER, ["k"], details)
        cache.finish(i, [action], [Observation("k", (0.1, 0.9), card_seconds=6)])
        report = summarize_attempts(cache.db)
        assert report["totals"] == {
            "unsettled_batches": 1,
            "requests_in_unsettled_batches": 1,
            "failed_requests": 1,
            "successes": 1,
            "planned_in_attempts": 3,
            "batches": 3,
            "measured_gpu_s": 10,
            "tokens_in_attempts": 60,
            "settled_tokens": 40,
            "settled_tokens_per_s": 4,
        }
        assert report["failed_readouts"] == {"failed": 1}
        assert report["by_device"]["1"]["successes"] == 1


def test_one_run_gpu_baseline(tmp_path, monkeypatch):
    from system.layer2.acquisition import live
    from system.layer2.acquisition.common import file_hash

    monkeypatch.setattr(collect, "BASE", tmp_path)
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    grant = {
        "uuid": "test-id",
        "gpu": 5,
        "mib": 1899,
        "plan_ctime_ns": plan.stat().st_ctime_ns,
        "plan_sha256": file_hash(plan),
    }
    card = {"gpu": 5, "used_mib": 1899, "processes": [], "containers": [], "utilization": 0}
    xml = """<nvidia_smi_log><gpu><uuid>test-id</uuid>
    <fb_memory_usage><used>1899 MiB</used></fb_memory_usage>
    <bar1_memory_usage><used>1899 MiB</used></bar1_memory_usage>
    <utilization><gpu_util>0 %</gpu_util><memory_util>0 %</memory_util></utilization>
    <processes></processes></gpu></nvidia_smi_log>"""

    def output(args, **kw):
        if "-x" in args:
            return xml
        return "" if "--query-compute-apps=pid" in args else "1899, 81920, 0"

    monkeypatch.setattr(live.subprocess, "check_output", output)
    assert not dispatch.idle(card)
    collect.write_json(tmp_path / "exclusive-gpu5.json", grant)
    assert dispatch.idle(card)
    with pytest.raises(RuntimeError):
        live.check_gpu_exclusive(5)
    for field, value in (
        ("gpu", 4),
        ("used_mib", 1900),
        ("utilization", 1),
        ("containers", ["other"]),
        ("processes", [42]),
    ):
        assert not dispatch.idle(card | {field: value})
    original = xml
    for a, b in (
        ("test-id", "wrong"),
        ("1899", "1900"),
        ("<processes>", "<processes><process_info/>"),
        ("0 %", "1 %"),
    ):
        xml = original.replace(a, b)
        assert not dispatch.idle(card)
    xml = original
    assert dispatch.idle(card)
    plan.write_text('{"another":"run"}')
    assert not dispatch.idle(card)
