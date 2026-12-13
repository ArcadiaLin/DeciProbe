"""No GPU dependencies. Never connect a unit test to an actual model service."""

import json
import sqlite3
from contextlib import contextmanager

import pytest
import yaml

from eval.loaders import load_custom_bundle, load_e16_e17_bundle
from system.contracts import QueryContract
from system.layer2.acquisition.common import ROOT, file_hash
from system.layer2.acquisition.engine import run
from system.layer2.acquisition.live import Live
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.measured import EncodedRequest
from system.layer3.policies import StaticS0
from system.runner import run as replay


class Simulated:
    def __init__(self):
        self.keys = []
        self.failure = False
        self.interrupt = False

    def encode(self, job):
        r, key, _ = job
        return EncodedRequest((1, 2, 3), tuple(range(len(r.prompt[2]))), key)

    def post(self, port, body):
        if self.failure:
            self.failure = False
            raise OSError("simulated failure")
        return {
            "meta_info": {
                "prompt_tokens": 3,
                "cached_tokens": 0,
                "output_token_ids_logprobs": [[[-4, i] for i in body["token_ids_logprob"][0]]],
            }
        }

    @contextmanager
    def __call__(self, tier, meta, runtime):
        yield self

    def prepare(self, jobs):
        actions, dm = Live("tdec_4b", self, 30012, 1).prepare(jobs)
        dm.post = self.post
        dm.clock = iter([1.0, 2.0]).__next__
        self.keys.extend(a.key for a in actions)
        if self.interrupt:
            dm.execute = lambda a: (_ for _ in ()).throw(KeyboardInterrupt())
        return actions, dm


@pytest.fixture
def config(tmp_path):
    f = tmp_path / "inputs.jsonl"
    rows = [
        {"id": str(i), "split": "test", "inputs": {"a": {"text": str(i)}}, "scores": [str(i % 2)]}
        for i in range(3)
    ]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {
        "dataset": {
            "name": "custom",
            "task_id": "foo",
            "dataset": "example",
            "path": str(f),
            "sha256": file_hash(f),
            "op": "filter",
            "predicate": "{a.text} is positive",
            "bindings": {"a": {"fields": ["text"]}},
            "rubric": "rate",
            "levels": list("abcde"),
        },
        "models": ["tdec_4b"],
        "structures": {"S0": True, "S1": [2], "S2": [2], "S4": True},
        "runtime": {"batch_size": 2},
        "store": tmp_path / "obs.sqlite",
        "snapshot": tmp_path / "v1",
    }


def test_resume_ledger_and_freeze(config):
    gpu = Simulated()
    report = run(config, "plan")
    assert report["missing"]["tdec_4b"] == {"S0": 3, "S1": 1, "S2": 1, "S4": 2}
    assert not config["store"].exists()
    with pytest.raises(ValueError, match="incomplete"):
        run(config, "freeze")
    assert not config["snapshot"].exists()
    gpu.failure = True
    with pytest.raises(RuntimeError, match="unsuccessful"):
        run(config, "collect", executor=gpu)
    assert run(config, "plan")["forward_passes"] == 6
    assert run(config, "collect", executor=gpu)["collected"] == 6
    assert len(set(gpu.keys)) == 7 and len(gpu.keys) == 8
    with sqlite3.connect(config["store"]) as db:
        assert db.execute("SELECT sum(seconds) FROM attempts").fetchone() == (5.0,)
    with pytest.raises(ValueError, match="do not mix"):
        run(config, "collect")
    assert run(config, "collect", executor=gpu)["forward_passes"] == 0
    assert run(config, "verify")["existing"]["singleton"] == 2
    version = run(config, "freeze")["snapshot_version"]
    assert run(config, "verify")["snapshot_version"] == version
    with pytest.raises(FileExistsError):
        run(config, "freeze")
    snapshot = Snapshot(config["snapshot"])
    bundle = snapshot.bundle("foo")
    labels = [{"candidate_id": str(i), "label": i % 2} for i in range(3)]
    frozen, truth = load_custom_bundle(labels, snapshot=config["snapshot"])
    assert frozen.observations == bundle.observations and truth.labels["1"] == 1
    with pytest.raises(ValueError, match="requested split"):
        load_custom_bundle(labels, snapshot=config["snapshot"], split="cal")
    assert len(bundle.actions) == 9
    first = replay(QueryContract(), StaticS0("tdec_4b"), bundle)
    second = replay(QueryContract(), StaticS0("tdec_4b"), bundle)
    assert first.cost == second.cost == 1.5
    f = config["snapshot"] / "foo.jsonl"
    f.write_text(f.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        snapshot.bundle("foo")
    with pytest.raises(ValueError, match="checksum"):
        run(config, "verify")


def test_interrupt_and_changed_prompt(config):
    gpu = Simulated()
    gpu.interrupt = True
    with pytest.raises(KeyboardInterrupt):
        run(config, "collect", executor=gpu)
    with sqlite3.connect(config["store"]) as db:
        assert db.execute("SELECT seconds FROM attempts").fetchall() == [(None,)]
    gpu.interrupt = False
    assert run(config, "collect", executor=gpu)["collected"] == 7
    config["dataset"]["rubric"] = "adjusted rubric"
    assert run(config, "plan")["forward_passes"] == 2
    config["dataset"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="digest"):
        run(config, "plan")


def test_corrupt_cache_rejected(config):
    run(config, "collect", executor=Simulated())
    with sqlite3.connect(config["store"]) as db:
        db.execute("UPDATE observations SET payload='{}'")
    with pytest.raises(ValueError, match="damaged"):
        run(config, "verify")


@pytest.mark.skipif(
    not (ROOT / "runs/e17-operator-structure/protocol.json").exists(),
    reason="local development files",
)
def test_development_overlay(tmp_path):
    cfg = yaml.safe_load((ROOT / "system/development.yaml").read_text())
    cfg.update(
        tasks=["semceb_Q064", "semceb_Q047", "semceb_Q068"],
        models=["tdec_4b", "tdec_9b"],
        store=tmp_path / "db",
        snapshot=tmp_path / "snap",
    )
    gpu = Simulated()
    # A fake 4B S4 endpoint is the only service that should be required.
    assert run(cfg, "collect", executor=gpu)["collected"] == 59
    run(cfg, "freeze")
    old, _ = load_e16_e17_bundle("semceb_Q068", tiers=cfg["models"])
    new, _ = load_e16_e17_bundle("semceb_Q068", tiers=cfg["models"], snapshot=cfg["snapshot"])
    assert {o.key: o.probabilities for o in old.observations} == {
        o.key: o.probabilities for o in new.observations
    }
    assert sorted(old.calibration) == sorted(new.calibration)
    assert {a.key: a.cost for a in old.actions} == {a.key: a.cost for a in new.actions}
    b, y = load_e16_e17_bundle("semceb_Q064", tiers=cfg["models"], snapshot=cfg["snapshot"])
    assert len(Snapshot(cfg["snapshot"]).bundle("semceb_Q064").candidates) == 870
    assert len(y.labels) == 870
    assert sum(a.kind == "S4" and a.tier == "tdec_4b" for a in b.actions) == 30


def test_custom_expansion_reuses_score_and_rejects_label_fields(config):
    from pathlib import Path

    run(config, "collect", executor=Simulated())
    spec = config["dataset"]
    path = Path(spec["path"])
    with path.open("a") as f:
        f.write(
            json.dumps(
                {"id": "3", "split": "test", "inputs": {"a": {"text": "more"}}, "scores": ["0"]}
            )
            + "\n"
        )
    spec["sha256"] = file_hash(path)
    # The previous one-member tail becomes a new group, neither entity changes.
    assert run(config, "plan")["missing"]["tdec_4b"] == {"S0": 1, "S1": 1, "S2": 1, "S4": 0}
    spec["bindings"]["a"]["fields"].append("label")
    with pytest.raises(ValueError, match="forbidden"):
        run(config, "plan")


def test_owned_server_cleanup_and_wrong_endpoint(monkeypatch, config):
    import io
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from system.layer2.acquisition import live
    from system.layer2.acquisition.engine import settings

    meta = settings(config)[1]
    monkeypatch.setattr(live, "checkpoint_hash", lambda model: meta["checkpoints"]["tdec_4b"])
    monkeypatch.setattr(live, "Encoder", lambda model: None)
    monkeypatch.setattr(live, "check_gpu_exclusive", lambda gpu: None)
    monkeypatch.setattr(live.socket, "socket", lambda: nullcontext(MagicMock()))
    client = MagicMock()
    client.open.return_value = io.BytesIO(b'{"model_path":"wrong"}')
    monkeypatch.setattr(live, "build_opener", lambda *_: client)
    launched = []
    calls = []

    def fake_check_output(cmd, **kwargs):
        launched.append(cmd)
        return "owned-id\n"

    monkeypatch.setattr(live.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(live.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    with (
        pytest.raises(ValueError, match="endpoint mismatch"),
        live.local_executor("tdec_4b", meta, {"gpu": 2}),
    ):
        pytest.fail("unverified service was used")
    assert "--rm" not in launched[0]
    assert "project=textual-view-acquisition" in launched[0]
    assert "device=2" in launched[0]
    assert calls == [["docker", "stop", "owned-id"], ["docker", "rm", "-f", "owned-id"]]


def test_server_crash_captures_logs_without_masking_error(monkeypatch, config):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from system.layer2.acquisition import live
    from system.layer2.acquisition.engine import settings

    meta = settings(config)[1]
    monkeypatch.setattr(live, "checkpoint_hash", lambda model: meta["checkpoints"]["tdec_4b"])
    monkeypatch.setattr(live, "Encoder", lambda model: None)
    monkeypatch.setattr(live, "check_gpu_exclusive", lambda gpu: None)
    monkeypatch.setattr(live.socket, "socket", lambda: nullcontext(MagicMock()))
    client = MagicMock()
    client.open.side_effect = OSError("connection refused")
    monkeypatch.setattr(live, "build_opener", lambda *_: client)
    monkeypatch.setattr(live.subprocess, "check_output", lambda cmd, **kwargs: "crashed-id\n")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        assert not kwargs.get("check", False)
        if cmd[:2] == ["docker", "inspect"]:
            return SimpleNamespace(returncode=0, stdout="false\n", stderr="")
        if cmd[:2] == ["docker", "logs"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="CUDA out of memory\n")
        return SimpleNamespace(returncode=1, stdout="", stderr="No such container")

    monkeypatch.setattr(live.subprocess, "run", fake_run)
    with (
        pytest.raises(RuntimeError, match="CUDA out of memory"),
        live.local_executor("tdec_4b", meta, {"gpu": 2}),
    ):
        pytest.fail("crashed server should not yield")
    assert calls[-2:] == [["docker", "stop", "crashed-id"], ["docker", "rm", "-f", "crashed-id"]]


def test_gpu_exclusivity_rejects_busy_cards_before_hashing(monkeypatch, config):
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from system.layer2.acquisition import live
    from system.layer2.acquisition.engine import settings

    meta = settings(config)[1]
    monkeypatch.setattr(live.socket, "socket", lambda: nullcontext(MagicMock()))
    hashed = False

    def fail_if_hashed(_model):
        nonlocal hashed
        hashed = True
        return ""

    monkeypatch.setattr(live, "checkpoint_hash", fail_if_hashed)
    for busy in ("79367, 81920, 100\n", "1899, 81920, 0\n", "4, 81920, 25\n"):
        monkeypatch.setattr(live.subprocess, "check_output", lambda cmd, out=busy, **kw: out)
        with (
            pytest.raises(RuntimeError, match="not exclusive/idle"),
            live.local_executor("tdec_4b", meta, {"gpu": 0}),
        ):
            pytest.fail("busy GPU should be rejected")
    assert not hashed
    monkeypatch.setattr(live.subprocess, "check_output", lambda cmd, **kw: "4, 81920, 0\n")
    live.check_gpu_exclusive(2)


def test_port_check_and_proxy_bypass(monkeypatch):
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from system.layer2.acquisition.live import _check_port_free
    from system.layer2.backends.measured import _post

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        busy_port = listener.getsockname()[1]
        with pytest.raises(OSError):
            _check_port_free(busy_port)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, *args):
            pass

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        t = threading.Thread(target=server.handle_request, daemon=True)
        t.start()
        assert _post(server.server_port, {"ping": 1}) == {"ok": True}
        t.join(timeout=2)


def test_cli_overrides_and_custom_join_validation(monkeypatch, tmp_path, config):
    from system import acquisition

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {**config, "store": str(config["store"]), "snapshot": str(config["snapshot"])}
        )
    )
    captured = {}

    def fake_run(cfg, cmd):
        captured["cfg"] = cfg
        captured["cmd"] = cmd
        return {"ok": True}

    monkeypatch.setattr(acquisition, "run", fake_run)
    acquisition.main(["collect", str(cfg_path), "--gpu", "2", "--port", "30022"])
    assert captured["cmd"] == "collect"
    assert captured["cfg"]["runtime"]["gpu"] == 2 and captured["cfg"]["runtime"]["port"] == 30022

    bad_join = dict(config)
    bad_join["dataset"] = dict(
        config["dataset"],
        op="join",
        bindings={"a": {"fields": ["text"]}, "b": {"fields": ["text"]}},
    )
    with pytest.raises(ValueError, match="shared_alias"):
        run(bad_join, "plan")

    bad_score = tmp_path / "bad_score.jsonl"
    bad_score.write_text(
        json.dumps({"id": "0", "split": "test", "inputs": {"a": {"text": "x"}}, "scores": [123]})
        + "\n"
    )
    bad_cfg = dict(config)
    bad_cfg["dataset"] = dict(config["dataset"], path=str(bad_score), sha256=file_hash(bad_score))
    with pytest.raises(TypeError, match="string"):
        run(bad_cfg, "plan")
