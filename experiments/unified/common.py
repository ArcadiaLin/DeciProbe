"""Artifact identity and independent, resumable development stages."""

import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from multiprocessing import get_context

from . import protocol
from .data import sha, verify_inputs


def encode(doc):
    return json.dumps(
        doc, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def digest(doc):
    return sha256(encode(doc).encode()).hexdigest()


def save(path, doc):
    with path.open("x") as out:
        out.write(
            json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )


def read(path):
    return json.loads(path.read_text())


@contextmanager
def compressed(path):
    with (
        path.open("xb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=3, mtime=0) as out,
    ):
        yield lambda doc: out.write((encode(doc) + "\n").encode())


def records(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def manifest(step, code):
    v = verify_inputs()
    return {
        "schema": "deciprobe-unified-v1",
        "evidence": "CPU replay on viewed development data, simulated v2 GPU ns",
        "step": step,
        "snapshot": v["snapshot"],
        "surface": protocol.PRICING,
        "inventory": protocol.INVENTORY,
        "tiers": v["tiers"],
        "reference": v["reference"],
        "tasks": v["tasks"],
        "seeds": v["execution_seeds"],
        "pools": {
            k: list(protocol.POOLS[k])
            for k in (protocol.POOLS if step == "A" else protocol.COMPARE)
        },
        "contracts": [asdict(x) for x in (protocol.SURFACES if step == "A" else protocol.MAIN)],
        "code": {str(p): sha(p) for p in sorted(code)},
        "base": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def freeze(root, doc, resume):
    p = root / "manifest.json"
    if resume:
        old = read(p)
        if old != doc:
            raise ValueError("the code or protocol changed. Use a fresh output path")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(p, doc)
    return digest(doc)


def parallel(jobs, items, worker):
    if jobs < 1:
        raise ValueError("need a positive worker count")
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        tasks = [pool.submit(worker, *args) for args in items]
        for job in as_completed(tasks):
            print(job.result(), flush=True)
