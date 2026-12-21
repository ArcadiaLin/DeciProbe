"""Acquisition is independent of the query controller and its paid observations."""

import logging
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import yaml

from .common import KINDS, MODELS, PROTOCOL, ROOT, ST, P, digest
from .custom import Custom, scoped_s2_template_hash
from .development import Development
from .snapshot import Snapshot, publish
from .store import store

CHECKPOINTS = {
    "tdec_0p8b": "c5a35804915d1d47df6d2d417a7f9d5487e18bf44c91b5d3ad791544623ca836",
    "tdec_2b": "4d3dbfbe8b56a02321b6cb4b22844c47df508e7756f35990882fcf760ccff0db",
    "tdec_4b": "0e8c3f94f2231d623838fb99a1bcac6493379c33edded46e523d7ee628a1972c",
    "tdec_9b": "c63a9ba87c298436dc27e097244343d860afb4d375ef4534d03340388bf22d9b",
}


def unique(values, allowed):
    if not values or len(set(values)) != len(values) or not set(values) <= set(allowed):
        raise ValueError(f"invalid selection {values}")
    return list(values)


def settings(cfg):
    if cfg.keys() - {"dataset", "models", "structures", "store", "snapshot", "runtime", "tasks"}:
        raise ValueError("unknown acquisition setting")
    spec = cfg["dataset"]
    if spec["name"] == "e16_e17_development":
        if spec.keys() - {"name", "root", "sha256"}:
            raise ValueError("unexpected development data selector")
        source = Development(Path(spec.get("root", ROOT / "runs")), spec["sha256"])
    elif spec["name"] == "custom":
        source = Custom(spec)
    else:
        raise ValueError("unknown dataset")
    tiers = unique(cfg["models"], MODELS)
    kinds = unique(cfg["structures"], KINDS)
    if "S0" not in kinds:
        raise ValueError("S0 required for same-tier fallback")
    sizes = unique(cfg["structures"].get("S1", cfg["structures"].get("S2", [4, 8])), range(2, 255))
    if isinstance(source, Development) and not set(sizes) <= {4, 8}:
        raise ValueError("E17 has only k=4 and k=8")
    for k in kinds:
        if cfg["structures"][k] != (sizes if k in ("S1", "S2") else True):
            raise ValueError("use true for S0/S4 and common group sizes for S1/S2")
    tasks = unique(cfg.get("tasks", list(source.tasks)), source.tasks)
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", t) for t in tasks):
        raise ValueError("invalid task name")
    runtime = cfg.get("runtime", {})
    if runtime.keys() - {"batch_size", "concurrency", "gpu", "port", "model_root"}:
        raise ValueError("unknown execution setting")
    batch_size = runtime.get("batch_size", 128)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("invalid batch size")
    profile = yaml.safe_load(
        (ROOT / "experiments/e17-operator-structure/config/default.yaml").read_text()
    )["serving"]
    models = {
        t: digest(
            [
                t,
                CHECKPOINTS[t],
                profile,
                P.protocol_hash(PROTOCOL),
                P.build_sglang_generate_payload([], []),
            ]
        )
        for t in tiers
    }
    templates = {k: ST.structure_template_hash(KINDS[k]) for k in kinds}
    wver = getattr(source, "witness_version", "original")
    if wver == "scoped" and "S2" in templates:
        templates["S2"] = scoped_s2_template_hash()
    meta = {
        "source": spec["name"],
        "inventory": source.identity,
        "models": models,
        "structures": cfg["structures"],
        "checkpoints": {t: CHECKPOINTS[t] for t in tiers},
        "protocol": PROTOCOL,
        "serving": profile,
        "templates": templates,
    }
    if wver != "original":
        meta["witness_version"] = wver
    return source, meta, tasks, sizes, runtime, batch_size


def scan(source, meta, tasks, sizes, cache, writer=None, *, queue=False):
    missing = defaultdict(Counter)
    pending = defaultdict(list)
    totals = Counter()
    tokens = Counter()
    unknown = 0
    kinds = meta["structures"]
    tiers = meta["models"]
    for task in tasks:
        history = {}
        seen = set()
        domain = {}
        with writer.task(task) if writer else nullcontext() as save:
            for r in source.requests(task, kinds, sizes):
                identity = (r.kind, r.k, r.identity)
                if (
                    r.split not in ("cal", "test")
                    or not isinstance(r.identity, str)
                    or not r.identity
                    or identity in seen
                    or not r.members
                    or len(set(r.members)) != len(r.members)
                ):
                    raise ValueError(f"duplicate or invalid action {identity}")
                seen.add(identity)
                if r.kind == "S0":
                    domain[r.identity] = r.split
                if any(
                    i not in domain or (r.kind != "S4" and domain[i] != r.split) for i in r.members
                ):
                    raise ValueError("invalid split or missing fallback")
                rendered = r.input_hash()
                estimate = None
                absent = []
                for tier, model in tiers.items():
                    segment = tier, r.kind, r.k
                    if segment not in history:
                        history[segment] = source.history(task, *segment)
                    old = history[segment].pop(r.identity, None)
                    result = source.reuse(r, tier, old, rendered) if old is not None else None
                    key = r.fingerprint(model, rendered) if save or not result else None
                    if r.singleton:
                        result = {
                            "source": "singleton",
                            "tokens": 0,
                            "rate": 0,
                            "probs": [],
                            "mass": 0,
                        }
                    if result is None:
                        result = cache.get(key, len(r.prompt[2]))
                    if result is None:
                        absent.append((tier, key))
                        continue
                    totals[result["source"]] += 1
                    estimate = result["tokens"]
                    if save:
                        save(r, tier, key, rendered, result)
                for tier, key in absent:
                    missing[tier][r.kind] += 1
                    if estimate is None:
                        unknown += 1
                    else:
                        tokens[tier] += estimate
                    if queue:
                        pending[tier].append((r, key, estimate))
        if not domain or any(history.values()):
            raise ValueError(f"empty domain or orphaned history for {task}")
    report = {
        "inventory": source.identity,
        "existing": dict(totals),
        "missing": {t: {k: missing[t][k] for k in kinds} for t in tiers},
        "forward_passes": sum(sum(v.values()) for v in missing.values()),
        "estimated_tokens": dict(tokens),
        "unknown_lengths": unknown,
    }
    if isinstance(source, Development) and not unknown:
        report["estimated_card_hours"] = sum(source.rates[t] * n for t, n in tokens.items()) / 3.6e9
    return report, pending


def run(cfg, command, *, executor=None):
    if command not in ("plan", "collect", "verify", "freeze"):
        raise ValueError("unknown command")
    source, meta, tasks, sizes, runtime, batch_size = settings(cfg)
    writing = command == "collect"
    with store(cfg["store"], writing) as cache:
        mode = "injected" if executor is not None else "local_dm"
        meta["executor"] = cache.mode(mode if writing else None)
        target = publish(cfg["snapshot"], meta) if command == "freeze" else nullcontext()
        with target as writer:
            report, pending = scan(source, meta, tasks, sizes, cache, writer, queue=writing)
            if report["forward_passes"] and command in {"verify", "freeze"}:
                raise ValueError(f"incomplete inventory: {report['forward_passes']} missing calls")
        if command in ("verify", "freeze") and Path(cfg["snapshot"]).exists():
            frozen = Snapshot(cfg["snapshot"])
            if any(frozen.meta[k] != v for k, v in meta.items()) or set(tasks) != set(
                frozen.meta["files"]
            ):
                raise ValueError("snapshot belongs to another plan")
            frozen.verify()
            report["snapshot_version"] = frozen.version
        report.update(executor=meta["executor"], store_totals=cache.accounting())
        if not writing or not pending:
            return report
        if executor is None:
            from .live import local_executor

            executor = local_executor
        costs = 0.0
        for tier, jobs in pending.items():

            def segment(job):
                r = job[0]
                return r.task, r.kind, r.k

            with executor(tier, meta, runtime) as live:
                for group, batch in groupby(sorted(jobs, key=segment), segment):
                    work = list(batch)
                    logging.getLogger(__name__).info("%s %s missing=%d", tier, group, len(work))
                    for i in range(0, len(work), batch_size):
                        actions, backend = live.prepare(work[i : i + batch_size])
                        keys = list(map(itemgetter(1), work[i : i + batch_size]))
                        if [a.key for a in actions] != keys or any(a.tier != tier for a in actions):
                            raise ValueError("unmatched request keys")
                        attempt = cache.start(
                            tier,
                            keys,
                            {
                                "model": meta["models"][tier],
                                "segment": group,
                                "inventory": meta["inventory"],
                                "runtime": runtime,
                            },
                        )
                        obs = backend.execute(actions)
                        failures, seconds = cache.finish(attempt, actions, obs)
                        costs += seconds
                        if failures:
                            raise RuntimeError(
                                f"batch {attempt}: {len(failures)} unsuccessful calls, retry with collect"
                            )
        final, _ = scan(source, meta, tasks, sizes, cache)
        if final["forward_passes"]:
            raise RuntimeError("collection incomplete")
        return final | {
            "collected": report["forward_passes"],
            "card_seconds": costs,
            "executor": meta["executor"],
            "store_totals": cache.accounting(),
        }
