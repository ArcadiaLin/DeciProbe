"""Unified Python API and YAML entry point of System V2.

    from system.v2 import api
    result = api.run_config("system/v2/configs/example_optimizer.yaml")

Everything a paper experiment needs is configured here: task data, catalog source, query
contract (op, K, weights, four budgets, floors, reference protocol), strategy, mechanism
switches, estimator parameters and backend. Evaluation against labels lives outside system/.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace
from math import inf
from pathlib import Path

import yaml

from ..hardware_cost import HardwareCostSurface
from ..layer2.backends.measured import BoundedDM, LocalDM
from ..layer2.backends.replay import ReplayBackend
from ..layer2.backends.wave_replay import (
    DEFAULT_BATCHES_CSV,
    WaveSurfaceReplayBackend,
    load_empirical_residual_multipliers,
)
from .batching import BatchParams
from .catalog import Catalog
from .catalog_build import build_catalog, calibration_snapshot
from .config import Mechanisms, Params, mechanisms_from, params_from, static_pointwise, to_dict
from .contract import ACCOUNTS, DEFAULT_TUNE_SHARE, Budgets, Pool, QueryContract, ReferenceProtocol
from .controller import Engine
from .costs import CostModel
from .data import (
    E16_DIR,
    EXT8,
    TaskData,
    guard_sealed,
    load_bucket_specs,
    load_features,
    load_task,
    resolve_features_dir,
    task_source,
)
from .optimizer import OptimizerPolicy
from .policies import BandCascadePolicy, FixedTierPolicy, StaticReductionPolicy, fit_band
from .trace import RunResult, export

DEFAULT_SURFACE = Path("runs/calibration/hardware-cost-surface-v1")
CATALOG_CACHE = Path("runs/v2/catalogs")


# ----------------------------------------------------------------------------- catalog
def catalog_for(
    task: str,
    *,
    reference: ReferenceProtocol,
    snapshot="runs/acquisition/development-v1",
    split: str = "cal",
    sources: list[str] | None = None,
    leave_task_out: bool = False,
    leave_source_out: bool = False,
    features_dir=None,
    cache_dir=CATALOG_CACHE,
    gates: dict | None = None,
) -> Catalog:
    """Build (or load from cache) the frozen Catalog for a task from the calibration split."""
    if leave_task_out and leave_source_out:
        raise ValueError("choose at most one of leave_task_out and leave_source_out")
    snap = calibration_snapshot(snapshot, split, reference)
    fdir = resolve_features_dir(task, snapshot_dir=snapshot, features_dir=features_dir, e16_dir=E16_DIR)
    snap_tasks = [t for t in snap.meta["files"] if not t.startswith("semceb_")]
    if leave_source_out:
        target_src = task_source(task, fdir)
        pool = list(sources) if sources is not None else snap_tasks
        srcs = [t for t in pool if task_source(t, fdir) != target_src]
        if not srcs:
            raise ValueError(f"leave_source_out left no calibration sources for {task!r} (source={target_src!r})")
    elif leave_task_out:
        if sources is not None:
            srcs = [t for t in sources if t != task]
        elif snap.meta.get("source") == "e16_e17_development" and task in EXT8:
            srcs = [t for t in EXT8 if t != task]
        else:
            srcs = [t for t in snap_tasks if t != task]
        if not srcs:
            raise ValueError(f"leave_task_out left no calibration sources for {task!r}")
    else:
        srcs = sources or [task]
    is_transfer = leave_task_out or leave_source_out or (task not in srcs)
    if not task.startswith("semceb_") and any(t.startswith("semceb_") for t in srcs):
        raise ValueError("internal priors are excluded from external tasks")
    key_payload = [task, srcs, split, str(snapshot), snap.version, to_dict(reference), gates or {}, "hard_ref_groups_v2"]
    if is_transfer or len(srcs) > 1:
        key_payload.append("multi_v2")
    if fdir != E16_DIR:
        key_payload.append(f"features_dir:{fdir}")
    if leave_source_out:
        key_payload.append("leave_source_out")
    key = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"{task}-{key}.json"
    if path.exists():
        for t in srcs:
            snap._verified_path(t)
        cat = Catalog.load(path)
        cat.validate_sources(task=task, snapshot_version=snap.version, models=snap.meta["models"], require_sources=True)
        if cat.sources != tuple(f"{snap.version[:12]}:{t}:cal" for t in srcs) or cat.reference != to_dict(reference):
            raise ValueError("catalog cache identity mismatch")
        return cat
    feats = {}
    src_specs = {}
    for t in srcs:
        t_fdir = resolve_features_dir(t, snapshot_dir=snapshot, features_dir=features_dir, e16_dir=E16_DIR)
        f, _ = load_features(t, split, t_fdir)
        for cid, fv in f.items():
            feats[f"{t}::{cid}"] = fv
        src_specs[t] = load_bucket_specs(t, t_fdir)
    target_specs = None if is_transfer else src_specs.get(task) or load_bucket_specs(task, fdir)
    cat = build_catalog(
        snapshot,
        srcs,
        split=split,
        reference=reference,
        target_task=task,
        bucket_specs=target_specs,
        source_bucket_specs=src_specs if (is_transfer or len(srcs) > 1) else None,
        features=feats,
        gates=gates,
    )
    cat.validate_sources(task=task, snapshot_version=snap.version, models=snap.meta["models"], require_sources=True)
    cat.save(path)
    return Catalog.load(path)


# ----------------------------------------------------------------------------- contract
def full_scan_cost(data: TaskData, tier: str, cost_model: CostModel) -> float:
    return sum(cost_model.call(a) for a in data.bundle.actions if a.kind == "S0" and a.tier == tier)


def contract_from(q: dict, data: TaskData, cost_model: CostModel) -> QueryContract:
    w = q.get("weights", {})
    ref = ReferenceProtocol(**q.get("reference", {}))
    b = dict(q.get("budgets", {}))
    bases = {}

    def resolve(v):
        if v is None:
            return inf
        if isinstance(v, dict):
            tier = v.get("tier", "tdec_0p8b")
            if tier not in bases:
                bases[tier] = full_scan_cost(data, tier, cost_model)
            return float(v["mult"]) * bases[tier]
        return float(v)

    total = b.pop("total", None)
    units = dict.fromkeys(ACCOUNTS, "gpu_s") | b.get("units", {})
    auto = total is not None and not {"exec", "tune", "total_accounts"}.intersection(b)
    if "tune_share" in b and not auto:
        raise ValueError("tune_share requires total without exec, tune or total_accounts")
    if auto:
        cap = resolve(total)
        if set(units) != set(ACCOUNTS) or set(units.values()) != {"gpu_s"}:
            raise ValueError("automatic tune_share requires a local gpu_s total")
        part, audit = resolve(b.get("part", 0.0)), resolve(b.get("audit", 0.0))
        if not (0 <= part <= cap and 0 <= audit <= cap):
            raise ValueError("part and audit must fit the total")
        budgets = Budgets.from_total(
            cap,
            tune_share=float(b.get("tune_share", DEFAULT_TUNE_SHARE)),
            part_share=part / cap if cap else 0.0,
            audit_share=audit / cap if cap else 0.0,
        )
    else:
        pools = ()
        if total is not None:
            pools = (Pool("total", tuple(b.get("total_accounts", ACCOUNTS)), resolve(total)),)
        exec_cap = resolve(b.get("exec"))
        if pools and "exec" in pools[0].accounts:
            # Keep the probe limit and dual-constraint mode finite with total + tune.
            exec_cap = min(exec_cap, pools[0].cap)
        budgets = Budgets(
            part=resolve(b.get("part", 0.0)),
            exec=exec_cap,
            tune=resolve(b.get("tune", 0.0)),
            audit=resolve(b.get("audit", 0.0)),
            units=tuple(units.items()),
            pools=pools,
        )
    return QueryContract(
        op=q.get("op", data.op),
        limit=q.get("limit"),
        r_tp=float(w.get("r_tp", 1.0)),
        l_fp=float(w.get("l_fp", 1.0)),
        l_fn=float(w.get("l_fn", 1.0)),
        budgets=budgets,
        utility_floor=q.get("utility_floor"),
        epsilon_ref=q.get("epsilon_ref"),
        reference=ref,
    )


# ----------------------------------------------------------------------------- backend
def make_backend(spec: dict, data: TaskData):
    kind = spec.get("kind", "wave_surface")
    ref_w = int(spec.get("reference_w", 32))
    if "instance" in spec or kind == "instance":
        be = spec["instance"]
        mode = spec.get(
            "cost_mode",
            "static" if spec.get("surface") is None and getattr(be, "budget_mode", "") == "measured_bounded" else "surface",
        )
        surf = HardwareCostSurface.load(spec.get("surface", DEFAULT_SURFACE)) if mode == "surface" else None
        return be, CostModel(surface=surf, mode=mode, reference_w=ref_w)
    if kind == "replay":
        return ReplayBackend(data.bundle), CostModel(mode="static")
    if kind == "bounded_dm":
        be = BoundedDM(spec["execute_bounded"], spec["bound_source"])
        mode = spec.get("cost_mode", "static" if "surface" not in spec else "surface")
        surf = HardwareCostSurface.load(spec["surface"]) if mode == "surface" else None
        return be, CostModel(surface=surf, mode=mode, reference_w=ref_w)
    surface = HardwareCostSurface.load(spec.get("surface", DEFAULT_SURFACE))
    if kind == "wave_surface":
        res_mults = spec.get("residual_multipliers")
        if res_mults is None and spec.get("empirical_residuals"):
            csv_path = DEFAULT_BATCHES_CSV if spec["empirical_residuals"] is True else spec["empirical_residuals"]
            res_mults = load_empirical_residual_multipliers(surface, csv_path)
        default_label = "emp_resid" if res_mults is not None else "det_surface"
        be = WaveSurfaceReplayBackend(
            data.bundle,
            surface,
            residual_multipliers=res_mults,
            drift_factor=float(spec.get("drift", 1.0)),
            seed=int(spec.get("noise_seed", 0)),
            noise_label=spec.get("noise_label", default_label),
        )
        return be, CostModel(surface=surface, mode="surface", reference_w=ref_w)
    if kind == "local_dm":
        kw = {"concurrency": int(spec.get("concurrency", 32))}
        if "clock" in spec:
            kw["clock"] = spec["clock"]
        if "post" in spec:
            kw["post"] = spec["post"]
        be = LocalDM(spec["requests"], spec["ports"], **kw)
        return be, CostModel(surface=surface, mode="surface", reference_w=ref_w)
    raise ValueError(f"unsupported backend kind {kind!r}")


# ----------------------------------------------------------------------------- strategies
def make_policy(name: str, args: dict, catalog: Catalog, contract: QueryContract, mech: Mechanisms, params: Params):
    args = dict(args or {})
    if name == "optimizer":
        return OptimizerPolicy(), mech, params
    if name == "probe_then_freeze":
        n = int(args.pop("freeze_after_waves", 3))
        return OptimizerPolicy(freeze_after_waves=n), replace(mech, rewave=False), params
    if name in ("fixed_tier", "fixed_lexical"):
        order = "lexical" if name == "fixed_lexical" else args.get("order", "random")
        tier = args["tier"]
        m, p = static_pointwise(tier, w=int(args.get("w", 32)))
        m = replace(m, calibration=mech.calibration and args.get("calibration", False))
        return FixedTierPolicy(tier, order=order, feature=args.get("feature", "bm25"), w=int(args.get("w", 32)), stop_when_full=args.get("stop_when_full", True)), m, replace(p, seed=params.seed)
    if name in ("band_cascade", "interleaved_cascade"):
        low, high = args.get("low", "tdec_0p8b"), args.get("high", contract.reference.tier)
        band = args.get("band") or fit_band(catalog, low, target=float(args.get("target", 0.95)), A=contract.A, F=contract.F)
        m = replace(Mechanisms(), partition=False, schemes=("single",), groups=(), direction=False, probe_alpha=0.0, calibration=False, tiers=(low, high))
        p = replace(params, batch=BatchParams(adaptive=False, fixed=int(args.get("w", 32))), tail_guard=False)
        return BandCascadePolicy(low, high, tuple(band), order=args.get("order", "random"), w=int(args.get("w", 32)), interleave=name == "interleaved_cascade"), m, p
    if name == "static_reduction":
        tier, kind, k = args["tier"], str(args["kind"]), int(args["k"])
        order = args.get("order", "random")
        feat = args.get("feature", "bm25")
        w = int(args.get("w", 32))
        m, p = static_pointwise(tier, w=w)
        m = replace(
            m,
            groups=((kind, k),),
            rewave=False,
            direction=(order == "lexical"),
            exploration=False,
            calibration=mech.calibration and args.get("calibration", False),
        )
        p = replace(p, seed=params.seed, single_proxy=feat)
        return (
            StaticReductionPolicy(
                tier,
                kind,
                k,
                order=order,
                feature=feat,
                w=w,
                stop_when_full=args.get("stop_when_full", True),
            ),
            m,
            p,
        )
    raise ValueError(f"unknown strategy {name!r}")


# ----------------------------------------------------------------------------- run
def run_query(
    contract: QueryContract,
    catalog: Catalog,
    data: TaskData,
    *,
    strategy: str = "optimizer",
    strategy_args: dict | None = None,
    mechanisms: Mechanisms | None = None,
    params: Params | None = None,
    backend: dict | None = None,
    provenance: dict | None = None,
    certification: dict | None = None,
) -> RunResult:
    catalog.validate_sources(task=data.task, require_sources="snapshot" in dict(data.provenance))
    proto = dict(data.provenance).get("protocol")
    if proto and proto != contract.reference.protocol:
        raise ValueError(f"reference protocol {contract.reference.protocol!r} != snapshot protocol {proto!r}")
    be, cm = make_backend(backend or {"kind": "wave_surface"}, data)
    mech = mechanisms or Mechanisms()
    par = params or Params()
    policy, mech, par = make_policy(strategy, strategy_args or {}, catalog, contract, mech, par)
    prov = (provenance or {}) | dict(data.provenance) | {"backend": (backend or {}).get("kind", "wave_surface"), "strategy": strategy}
    eng = Engine(
        contract,
        catalog,
        data.bundle,
        be,
        policy=policy,
        mechanisms=mech,
        params=par,
        cost_model=cm,
        vault=data.vault,
        bucket_specs=data.bucket_specs,
        provenance=prov,
    )
    res = eng.run()
    res.config["strategy_args"] = strategy_args or {}
    if certification:
        from dataclasses import asdict

        from .certify import CertSpec, certify

        spec = CertSpec(**certification)
        cert = certify(eng, res, spec)
        res.certificate = asdict(cert) | {"spec": asdict(spec)}
        res.ledger = eng.ledger.snapshot()
        res.by_purpose = eng.ledger.by_purpose()
        res.overruns = list(eng.ledger.overruns)
    if hasattr(be, "provenance"):
        res.provenance["backend_provenance"] = dict(be.provenance())
    return res


def git_state() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"git_commit": "unknown", "git_dirty": None}


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _source_config(cfg: dict) -> dict:
    """Snapshot runtime bindings without serializing backend state or request payloads."""
    source = dict(cfg)
    if "backend" in source:
        backend = source["backend"] = dict(source["backend"])
        for key in ("instance", "execute_bounded", "post", "clock"):
            if key in backend:
                obj = backend[key]
                target = obj if hasattr(obj, "__qualname__") else type(obj)
                backend[key] = {"runtime": f"{target.__module__}.{target.__qualname__}"}
        if "requests" in backend:
            requests = backend["requests"]
            digest = hashlib.sha256()
            for key in sorted(requests):
                digest.update(json.dumps([key, to_dict(requests[key])], sort_keys=True).encode())
            backend["requests"] = {"count": len(requests), "sha256": digest.hexdigest()}
    return json.loads(json.dumps(to_dict(source), default=str))


def run_config(cfg, *, out_dir=None, data: TaskData | None = None, catalog: Catalog | None = None) -> RunResult:
    """Run one configured query. ``cfg`` is a dict or a YAML path."""
    if not isinstance(cfg, dict):
        cfg = load_yaml(cfg)
    task = cfg["task"]
    split = cfg.get("split", "test")
    ref = ReferenceProtocol(**cfg.get("query", {}).get("reference", {}))
    dcfg = cfg.get("data", {})
    backend = cfg.get("backend", {"kind": "wave_surface"})
    no_surface = backend.get("kind", "wave_surface") in ("replay", "bounded_dm", "instance") and "surface" not in backend
    surface = None if no_surface else HardwareCostSurface.load(backend.get("surface", DEFAULT_SURFACE))
    if data is None:
        data = load_task(
            task,
            split,
            snapshot_dir=dcfg.get("snapshot"),
            features_dir=dcfg.get("features_dir"),
            surface=surface,
            pricing_w=int(backend.get("reference_w", 32)),
            paid_feature_fees=dcfg.get("paid_feature_fees"),
            include_groups=dcfg.get("include_groups", True),
        )
    if catalog is None:
        ccfg = cfg.get("catalog", {})
        if ccfg.get("split", "cal") != "cal":
            raise ValueError("catalog requires the cal split")
        if ccfg.get("path"):
            guard_sealed(ccfg["path"])
        catalog = Catalog.load(ccfg["path"]) if ccfg.get("path") else catalog_for(
            task,
            reference=ref,
            snapshot=ccfg.get("snapshot", "runs/acquisition/development-v1"),
            split=ccfg.get("split", "cal"),
            sources=ccfg.get("sources"),
            leave_task_out=ccfg.get("leave_task_out", False),
            leave_source_out=ccfg.get("leave_source_out", False),
            features_dir=ccfg.get("features_dir", dcfg.get("features_dir")),
            gates=ccfg.get("gates"),
        )
        if ccfg.get("path"):
            catalog.validate_sources(task=task, require_sources=True)
            if ccfg.get("snapshot"):
                snap = calibration_snapshot(ccfg["snapshot"], "cal", ref)
                catalog.validate_sources(snapshot_version=snap.version, models=snap.meta["models"])
                for src in catalog.sources:
                    if src != "cold_start":
                        snap._verified_path(src.split(":")[1])
    if backend.get("kind", "wave_surface") == "wave_surface" and "instance" not in backend:
        # The contract needs only pricing. Construct the actual replay index
        # once in run_query, avoiding a second copy of every action and score.
        cm = CostModel(surface=surface, mode="surface", reference_w=int(backend.get("reference_w", 32)))
    else:
        _, cm = make_backend(backend, data)
    contract = contract_from(cfg.get("query", {}), data, cm)
    strat = cfg.get("strategy", {"name": "optimizer"})
    if isinstance(strat, str):
        strat = {"name": strat}
    source = _source_config(cfg)
    res = run_query(
        contract,
        catalog,
        data,
        strategy=strat["name"],
        strategy_args=strat.get("args"),
        mechanisms=mechanisms_from(cfg.get("mechanisms")),
        params=params_from(cfg.get("params")),
        backend=backend,
        certification=cfg.get("certification"),
        provenance=git_state() | {"config_sha256": hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()},
    )
    res.config["source_config"] = source
    if out_dir:
        export(res, Path(out_dir) / "result.json.gz")
    return res


__all__ = ["catalog_for", "contract_from", "make_backend", "run_config", "run_query", "to_dict"]
