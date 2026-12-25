"""Exclusive, pinned single-card SGLang executor for acquisition."""

import json
import os
import signal
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from xml.etree import ElementTree

from system.dm.backends.measured import EncodedRequest, LocalDM
from system.dm.records import ActionSpec

from .common import MODELS, PROFILE, P, checkpoint_hash


class Encoder:
    def __init__(self, model):
        from transformers import AutoTokenizer

        profile = json.loads((model / "new256-profile.json").read_text())
        if profile["contract_id"] != PROFILE or profile["status"] != "verified":
            raise ValueError("unverified New256 checkpoint")
        self.ids = profile["token_ids"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
        self.checked = set()

    def encode(self, job):
        r, key, expected = job
        n = len(r.prompt[2])
        _, inputs, labels = P.encode_new256_prompt(
            self.tokenizer,
            *r.prompt,
            profile_token_ids=self.ids[:n],
            verify_single_token=n not in self.checked,
        )
        self.checked.add(n)
        if expected is not None and len(inputs) != expected:
            raise ValueError(f"token length mismatch for {r.identity}: {len(inputs)} vs {expected}")
        if len(inputs) >= 32768:
            raise ValueError(f"input overflow for {r.identity}")
        return EncodedRequest(tuple(inputs), tuple(labels), key)


class Live:
    def __init__(self, tier, encoder, port, concurrency):
        self.tier = tier
        self.encoder = encoder
        self.port = port
        self.concurrency = concurrency

    def prepare(self, jobs):
        requests = {}
        actions = []
        for job in jobs:
            r, key, _ = job
            req = self.encoder.encode(job)
            requests[key] = req
            actions.append(
                ActionSpec(
                    key,
                    r.kind,
                    self.tier,
                    r.members,
                    len(req.input_ids),
                    0.0,
                    k=r.k,
                    fingerprint=key,
                )
            )
        return tuple(actions), LocalDM(
            requests, {self.tier: self.port}, concurrency=self.concurrency
        )


def _stop(*_):
    raise KeyboardInterrupt


def _check_port_free(port):
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise OSError(f"port {port} is already listening")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def _pinned_idle(gpu, used, baseline):
    """Validate an explicitly authorized device baseline, including graphics clients."""
    if not baseline or used != baseline.get("mib") or gpu != baseline.get("gpu"):
        return False
    raw = subprocess.check_output(["nvidia-smi", "-q", "-x", f"--id={gpu}"], text=True)
    card = ElementTree.fromstring(raw).find("gpu")
    if card is None or not baseline.get("uuid"):
        return False
    processes = card.find("processes")
    return (
        card.findtext("uuid") == baseline["uuid"]
        and card.findtext("fb_memory_usage/used") == f"{used} MiB"
        and card.findtext("bar1_memory_usage/used") == f"{used} MiB"
        and processes is not None
        and not len(processes)
        and not (processes.text or "").strip()
        and card.findtext("utilization/gpu_util") == "0 %"
        and card.findtext("utilization/memory_util") == "0 %"
    )


def check_gpu_exclusive(gpu, *, max_used_mib=512, max_util_pct=5, idle_baseline=None):
    out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    lines = [line for line in out.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"unexpected nvidia-smi output for GPU {gpu}: {out!r}")
    used, total, util = (int(x.strip()) for x in lines[0].split(","))
    if used > max_used_mib and util == 0 and _pinned_idle(gpu, used, idle_baseline):
        return
    if used > max_used_mib or util > max_util_pct:
        raise RuntimeError(
            f"GPU {gpu} is not exclusive/idle ({used}/{total} MiB used, {util}% util)"
        )


@contextmanager
def local_executor(tier, meta, runtime, *, idle_baseline=None):
    port = int(runtime.get("port", 30012))
    gpu = int(runtime.get("gpu", 0))
    concurrency = int(runtime.get("concurrency", 32))
    if gpu < 0 or not 0 < port < 65536 or concurrency < 1:
        raise ValueError("invalid service parameters")
    _check_port_free(port)
    idle_options = {"idle_baseline": idle_baseline} if idle_baseline else {}
    check_gpu_exclusive(gpu, **idle_options)
    name = "T-Decision-1-" + MODELS[tier]
    model = (Path(runtime.get("model_root", "/srv/models/t-tech")) / name).resolve()
    if checkpoint_hash(model) != meta["checkpoints"][tier]:
        raise ValueError(f"changed model or tokenizer {model}")
    encoder = Encoder(model)
    _check_port_free(port)
    check_gpu_exclusive(gpu, **idle_options)
    serving = meta["serving"]
    client = build_opener(ProxyHandler({}))
    signals = [signal.SIGTERM] + ([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in signals:
            previous[sig] = signal.signal(sig, _stop)
    container = None
    try:
        container = subprocess.check_output(
            [
                "docker",
                "run",
                "-d",
                "--name",
                f"textual-view-acq-{tier}-{port}-{os.getpid()}",
                "--label",
                "project=textual-view-acquisition",
                "--gpus",
                f"device={gpu}",
                "--network",
                "host",
                "--ipc",
                "host",
                "--shm-size",
                "16g",
                "-v",
                f"{model}:{model}:ro",
                serving["image_digest"],
                "python3",
                "-m",
                "sglang.launch_server",
                "--model-path",
                str(model),
                "--served-model-name",
                name,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--tp-size",
                "1",
                *serving["common_args"],
            ],
            text=True,
        ).strip()
        deadline = time.monotonic() + 600
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("model startup timed out")
            try:
                with client.open(f"http://127.0.0.1:{port}/model_info", timeout=3) as response:
                    if json.load(response)["model_path"] != str(model):
                        raise ValueError("model endpoint mismatch")
                break
            except OSError:
                state = subprocess.run(
                    ["docker", "inspect", "-f", "{{.State.Running}}", container],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if state.returncode or state.stdout.strip() != "true":
                    logs = subprocess.run(
                        ["docker", "logs", "--tail", "40", container],
                        check=False,
                        capture_output=True,
                        text=True,
                    )
                    detail = ((logs.stderr or "") + "\n" + (logs.stdout or "")).strip()
                    msg = f"model server exited: {detail}" if detail else "model server exited"
                    raise RuntimeError(msg) from None
                time.sleep(2)
        yield Live(tier, encoder, port, concurrency)
    finally:
        for sig, prev in previous.items():
            signal.signal(sig, prev)
        if container:
            subprocess.run(["docker", "stop", container], check=False, capture_output=True)
            subprocess.run(["docker", "rm", "-f", container], check=False, capture_output=True)
