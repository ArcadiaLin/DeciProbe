"""Main2. Run from the repository root with python -m experiments.main2.run OUTPUT."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path

import yaml

from eval.loaders import load_e16_e17_bundle, load_pair_map
from eval.metrics import OBJECTIVES
from system.contracts import QueryContract
from system.layer2.acquisition.snapshot import Snapshot
from system.layer3.closure import ClosureSpec
from system.layer3.controls import AdmissionSpec, RuntimeControls, extract_control_report
from system.layer3.gates import ExistenceGate, SelectiveVerifyGate
from system.layer3.policies import StaticGroups, StaticS0, StaticScore
from system.runner import audit_trace, run

HERE = Path(__file__).parent
RELATIONS = ("equivalence", "strict_order")


def cells(cfg, task, bundle):
    """One observed slice per cell. Never regroup or truncate a frozen group."""
    obs = {o.key: o for o in bundle.observations}
    points = {a.members[0]: a for a in bundle.actions if a.kind == "S0"}
    if task in cfg["groups"]:
        buckets = cfg["groups"][task]
        assert set(buckets) == {a.bucket.split("::")[-1] for a in bundle.actions if a.kind == "S1"}
        for bucket, prop in buckets.items():
            domain = None
            for k in cfg["k"]:
                for kind in ("S1", "S2"):
                    groups = [
                        a
                        for a in bundle.actions
                        if a.kind == kind and a.k == k and a.bucket.split("::")[-1] == bucket
                    ]
                    ids = [x for a in groups for x in a.members]
                    assert groups and len(set(ids)) == len(ids)
                    if domain is None:
                        domain = set(ids)
                    assert domain == set(ids)
                    actions = tuple([p for x, p in points.items() if x in domain] + groups)
                    yield (
                        kind,
                        bucket,
                        k,
                        prop,
                        replace(
                            bundle,
                            candidates=tuple(
                                c for c in bundle.candidates if c.candidate_id in domain
                            ),
                            actions=actions,
                            observations=tuple(obs[a.key] for a in actions),
                        ),
                    )
    for kind in ("S4", *RELATIONS):
        if task in cfg[kind]:
            actions = tuple(a for a in bundle.actions if a.kind in ("S0", kind))
            yield (
                kind,
                "all",
                0,
                cfg[kind][task],
                replace(bundle, actions=actions, observations=tuple(obs[a.key] for a in actions)),
            )


def paths(cfg, kind):
    wave, edge = cfg["wave_size"], cfg["edge_threshold"]
    for mode in ("forced", "deny"):
        yield mode, 0, 0, wave, edge
    for size in cfg["probes"]["sizes"]:
        for seed in cfg["probes"]["seeds"]:
            yield "probe", size, seed, wave, edge
    if kind in RELATIONS:
        for w in cfg["sensitivity"]["closure_waves"]:
            yield "wave", 0, 0, w, edge
        for e in cfg["sensitivity"]["closure_thresholds"]:
            yield "edge", 0, 0, wave, e


def compact(out, bundle, index):
    """Lossless action order into the frozen slice, sufficient to replay and audit charges."""
    waves = []
    seen = set()
    for w in out.traces:
        calls = [index[a.key] for a in w.dispatched]
        if seen.intersection(calls) or len(set(calls)) != len(calls):
            raise ValueError("duplicate charge")
        seen.update(calls)
        waves.append(
            {
                "calls": calls,
                "purpose": w.purpose,
                "reason": w.reason,
                "ledger": asdict(w.settled),
                "log": w.control_log,
                "rejected": w.rejected,
            }
        )
    assert isclose(out.cost, fsum(bundle.actions[j].cost for j in seen), abs_tol=1e-9)
    assert out.stop_reason == "complete" and not out.pending and out.predicted_feasible
    assert all(d.source != "prior" for d in out.decisions)
    return waves


def worker(output, task, tier, cfg):
    bundle, truth = load_e16_e17_bundle(task, tiers=[tier], snapshot=cfg["snapshot"])
    pairs = (
        load_pair_map(bundle)
        if task in ("semceb_Q068", "semceb_Q083", "semceb_Q064", "semceb_Q063")
        else {}
    )
    target = output / f"{task}.{tier}.jsonl.gz"
    tmp = target.with_suffix(".partial")
    with gzip.GzipFile(tmp, "wb", compresslevel=2, mtime=0) as f:

        def emit(record):
            f.write((json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode())

        emit(
            {
                "task": task,
                "tier": tier,
                "labels": truth.labels,
                "clusters": truth.clusters,
                "pairs": pairs,
                "calibration": bundle.calibration,
                "provenance": bundle.provenance,
                "actions": sha256(repr(bundle.actions).encode()).hexdigest(),
            }
        )
        for kind, bucket, k, prop, b in cells(cfg, task, bundle):
            target_key = f"{kind}:{tier}:{k}" if k else "S4" if kind == "S4" else "closure"
            policy = (
                StaticGroups(tier, kind, k)
                if k
                else StaticScore(tier)
                if kind == "S4"
                else StaticS0(tier)
            )
            # Pre-execution cap covers every S0 plus every structure call, even on full fallback.
            budget = 1.001 * fsum(a.cost for a in b.actions)
            contract = QueryContract(
                budget=budget, wave_size=cfg["wave_size"], weights=OBJECTIVES[cfg["objective"]]
            )
            idx = {a.key: i for i, a in enumerate(b.actions)}
            base = run(contract, StaticS0(tier), b)
            ids = [c.candidate_id for c in b.candidates]
            pos = {x: i for i, x in enumerate(ids)}
            assert [a.members[0] for a in b.actions if a.kind == "S0"] == ids
            assert [d.candidate_id for d in base.decisions] == ids
            emit(
                {
                    "cell": kind,
                    "bucket": bucket,
                    "k": k,
                    "prop": prop,
                    "budget": budget,
                    "ids": ids,
                    "specs": [(a.tokens, a.cost, [pos[x] for x in a.members]) for a in b.actions],
                    "base": [d.probability for d in base.decisions],
                    "waves": compact(base, b, idx),
                }
            )
            for mode, size, seed, wave, edge in paths(cfg, kind):
                closure = (
                    ClosureSpec(kind, pairs, edge, round(1 - edge, 8), allowed_tiers=(tier,))
                    if kind in RELATIONS
                    else None
                )
                rule = AdmissionSpec(
                    target_key,
                    mode=mode if mode in ("deny", "probe") else "declared",
                    basis="forced sensitivity control" if not size and mode != "deny" else "",
                    sample_size=size or 1,
                    seed=seed,
                    probe_tier=tier,
                    reference_tier=tier,
                    **cfg["probes"]["rules"],
                )
                out = run(
                    replace(contract, wave_size=wave),
                    policy,
                    b,
                    s1_gate=ExistenceGate(cfg["s1_threshold"]),
                    s2_gate=SelectiveVerifyGate(*cfg["s2_thresholds"]),
                    controls=RuntimeControls(
                        closure=closure, admissions=(rule,), fallback_tier=tier
                    ),
                )
                stats = extract_control_report(out)
                adm = stats["admissions"][target_key]
                if mode == "deny":
                    assert out.returned == base.returned and isclose(out.cost, base.cost)
                if k:
                    assert all(d.source == "S0" or not d.eligible for d in out.decisions)
                rec = {
                    "mode": mode,
                    "size": size,
                    "seed": seed,
                    "wave": wave,
                    "edge": edge,
                    "admission": adm,
                    "closure": stats["closure"],
                    "cost": out.cost,
                    "waves": compact(out, b, idx),
                    "returned": [pos[x] for x in out.returned],
                }
                if mode == "forced":
                    audit_trace(out, b)
                    assert [d.candidate_id for d in out.decisions] == ids
                    rec["chain_inferred"] = sum(
                        d.source.startswith("closure:") and len(d.dependencies) > 1
                        for d in out.decisions
                    )
                    # Fixed full paths have no weight-dependent routing; re-apply admission per objective.
                    rec["prob"] = [d.probability if d.eligible else None for d in out.decisions]
                    rec["sources"] = [d.source for d in out.decisions]
                    if k:
                        rec["group_obs"] = [
                            o.probabilities
                            for w in out.traces
                            for a, o in zip(w.dispatched, w.observations)
                            if a.kind == kind
                        ]
                emit(rec)
    tmp.rename(target)
    return target.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    dest = args.output
    cfg = yaml.safe_load((HERE / "development.yaml").read_text())
    frozen = Snapshot(cfg["snapshot"])
    assert frozen.version == cfg["version"] and frozen.meta["executor"] == "local_dm"
    frozen.verify()
    jobs = {
        (task, t)
        for kind in ("groups", "S4", *RELATIONS)
        for task in cfg[kind]
        for t in cfg["tiers"]
    }
    dest.mkdir(parents=True, exist_ok=args.resume)

    def git(*a):
        return subprocess.check_output(["git", *a], text=True).strip()

    manifest = {
        "plan": cfg,
        "head": git("rev-parse", "HEAD"),
        "files": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in [
                *Path("system").rglob("*.py"),
                *Path("eval").rglob("*.py"),
                Path(__file__).relative_to(Path.cwd()),
                Path("uv.lock"),
            ]
        },
    }
    meta = dest / "manifest.json"
    if args.resume:
        if (
            json.loads(meta.read_text())["files"] != manifest["files"]
            or json.loads(meta.read_text())["plan"] != cfg
        ):
            raise ValueError("cannot mix revisions")
    else:
        meta.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(worker, dest, t, m, cfg)
            for t, m in sorted(jobs)
            if not (dest / f"{t}.{m}.jsonl.gz").exists()
        ]
        for i, future in enumerate(as_completed(futures)):
            print(i + 1, len(futures), future.result(), flush=True)


if __name__ == "__main__":
    main()
