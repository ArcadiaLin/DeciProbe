"""Sub-experiment 3.5: Dual-GPU (GPU 0 + GPU 1) live execution verification via LocalDM.

Serves `tdec_0p8b` on GPU 0 (port 30021) and `tdec_4b` on GPU 1 (port 30022) with prefix
caching disabled (`cached_tokens == 0`), executes the 1-trajectory pilot timing check on
`enron_entity`, runs all 24 primary live trajectories + 8 wave-granularity (W=1 vs W=32)
ablation trajectories, compares against paired replay trajectories, audits every trace,
stops/removes all project containers in `finally`, and verifies GPU 0/1 memory release.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import subprocess
import time
from contextlib import ExitStack
from math import fsum
from pathlib import Path
from typing import Any

import pandas as pd

from system.contracts import QueryContract
from system.layer2.acquisition.common import MODELS
from system.layer2.acquisition.development import Development
from system.layer2.acquisition.live import Encoder, check_gpu_exclusive, local_executor
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.measured import EncodedRequest, LocalDM, captured_bundle
from system.runner import audit_trace, run

from .assembly import build_arm_33, extract_run_row
from .priors import (
    build_all_cal_loto_priors,
    compute_task_meta,
    load_config,
    load_task_bundle,
)
from .provenance import digest, fingerprint, git_commit

OUT_DIR = Path("runs/main3")


def _build_encoded_requests_for_task(
    dev: Development,
    task_id: str,
    bundle,
    encoders: dict[str, Encoder],
    model_keys: dict[str, str],
) -> dict[str, EncodedRequest]:
    """Encode every action in `bundle.actions` with exact `fingerprint` and `tokens` parity."""
    actions_by_key = {a.key: a for a in bundle.actions}
    tiers = sorted({a.tier for a in bundle.actions})
    kinds = sorted({a.kind for a in bundle.actions})
    sizes = sorted({a.k for a in bundle.actions if a.kind in ("S1", "S2") and a.k > 0})

    requests: dict[str, EncodedRequest] = {}
    for req in dev.requests(task_id, kinds, sizes):
        if req.singleton or not req.prompt:
            continue
        rendered = req.input_hash()
        for tier in tiers:
            key = json.dumps(
                [tier, req.kind, req.k, req.identity],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            act = actions_by_key.get(key)
            if act is None or act.tokens == 0:
                continue
            fp = req.fingerprint(model_keys[tier], rendered)
            enc = encoders[tier]
            encoded = enc.encode((req, fp, act.tokens))
            if act.fingerprint and encoded.fingerprint != act.fingerprint:
                raise ValueError(
                    f"fingerprint mismatch for {key}: {encoded.fingerprint} vs {act.fingerprint}"
                )
            requests[key] = encoded
    return requests


def _compute_live_budget_diagnostics(outcome, bundle) -> dict[str, Any]:
    """Separate audit_trace validity from measured_predictive budget adherence and overspend."""
    action_map = {a.key: a for a in bundle.actions}
    budget = float(outcome.contract.budget)
    pred_cost = 0.0
    meas_cost = 0.0
    last_wave_cost = 0.0
    for w in outcome.traces:
        w_meas = 0.0
        for a, o in zip(w.dispatched, w.observations, strict=True):
            pred_cost += float(action_map[a.key].cost)
            c_obs = float(action_map[a.key].cost if o.card_seconds is None else o.card_seconds)
            w_meas += c_obs
        for _aux_k, aux_c in w.auxiliary_charges:
            pred_cost += float(aux_c)
            w_meas += float(aux_c)
        meas_cost += w_meas
        if w.dispatched or w.auxiliary_charges:
            last_wave_cost = w_meas

    overspend = max(0.0, meas_cost - budget)
    pre_last_cost = max(0.0, meas_cost - last_wave_cost)
    if overspend > 1e-12:
        final_wave_contrib = max(0.0, meas_cost - max(budget, pre_last_cost))
        final_wave_share = min(1.0, final_wave_contrib / overspend)
    else:
        final_wave_share = 0.0
    return {
        "predicted_cost": pred_cost,
        "measured_cost": meas_cost,
        "predicted_budget_adherent": int(pred_cost <= budget + 1e-9),
        "actual_wallclock_overspend": int(overspend > 1e-9),
        "actual_overspend_card_sec": overspend,
        "final_wave_overspend_share": final_wave_share,
        "pred_vs_meas_bias_pct": (
            ((pred_cost - meas_cost) / meas_cost * 100.0) if meas_cost > 1e-12 else 0.0
        ),
        "unfulfilled_commitments_count": len(outcome.unfulfilled),
    }


def _verify_gpu_released(gpus: list[int]) -> list[dict[str, Any]]:
    status = []
    for gpu in gpus:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu}",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        idx, used, total, util = (int(x.strip()) for x in out.split(","))
        status.append(
            {"gpu": idx, "memory_used_mib": used, "memory_total_mib": total, "util_pct": util}
        )
        if used > 1024:
            raise RuntimeError(f"GPU {gpu} still occupies {used} MiB after container teardown")
    return status


class _SchedulerTimer:
    """Accumulates Layer 3 scheduling/valuation time of one policy instance.

    `wall_sec` is elapsed time (`time.perf_counter`): the query latency the scheduler occupies,
    including any wait for the interpreter while DM client threads are still winding down.
    `cpu_sec` is CPU time of the calling thread (`time.thread_time`): the scheduler's own compute.
    """

    def __init__(self) -> None:
        self.wall_sec: float = 0.0
        self.cpu_sec: float = 0.0
        self.propose_calls: int = 0
        self._depth: int = 0

    def timed(self, fn, *, count: bool = False):
        timer = self

        @functools.wraps(fn)
        def wrapper(policy, *args, **kwargs):
            if timer._depth:  # self-recursive hook: the outermost call already covers it
                return fn(policy, *args, **kwargs)
            timer._depth += 1
            w0 = time.perf_counter()
            c0 = time.thread_time()
            try:
                return fn(policy, *args, **kwargs)
            finally:
                timer.cpu_sec += time.thread_time() - c0
                timer.wall_sec += time.perf_counter() - w0
                timer._depth -= 1
                timer.propose_calls += int(count)

        return wrapper


_SCHEDULER_HOOKS = ("prepare", "propose_wave", "after_wave")


def _instrument_policy(policy: Any) -> _SchedulerTimer:
    """Time the scheduler hooks of `policy` in place without changing what the runner sees.

    The instance is re-classed to a same-named subclass whose hooks are timed, so `isinstance`
    dispatch in the runner/controls and the recorded component description stay identical to
    the uninstrumented policy (a delegating wrapper object would change both).
    """
    base = type(policy)
    timer = _SchedulerTimer()
    namespace: dict[str, Any] = {"__slots__": ()}
    for name in _SCHEDULER_HOOKS:
        fn = getattr(base, name, None)
        if fn is not None:
            namespace[name] = timer.timed(fn, count=name == "propose_wave")
    timed_cls = type(base.__name__, (base,), namespace)
    timed_cls.__qualname__ = base.__qualname__
    timed_cls.__module__ = base.__module__
    object.__setattr__(policy, "__class__", timed_cls)
    return timer


def _live_jobs(cfg):
    lv = cfg["live_gpu_verification"]
    tasks = {w["task"]: w for w in lv["workload_slice"]}
    for tid, w in tasks.items():
        for k in w["limits"]:
            for name in lv["strategies"]:
                arm = cfg["arms"][name]
                yield {
                    "group_label": "primary_24",
                    "strategy_name": name,
                    "base_arm": arm["base_arm"],
                    "active_tiers": tuple(arm["active_tiers"]),
                    "max_w": int(arm.get("max_actions_per_wave", 32)),
                    "task_id": tid,
                    "b_mult": float(w["budget_mult"]),
                    "limit_k": k,
                }
    ablation = lv["wave_granularity_ablation"]
    for tid in ablation["tasks"]:
        for k in tasks[tid]["limits"]:
            for mw in ablation["max_actions_per_wave"]:
                yield {
                    "group_label": "wave_granularity_8",
                    "strategy_name": f"live_joint_w{mw}",
                    "base_arm": "joint_full",
                    "active_tiers": tuple(lv["endpoints"]),
                    "max_w": int(mw),
                    "task_id": tid,
                    "b_mult": float(tasks[tid]["budget_mult"]),
                    "limit_k": k,
                }


def _checkpoint_rows(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)


def _resume_live(path, jobs, lv):
    """Only a fully validated prefix of this frozen execution order can be resumed."""
    if not path.exists():
        return []
    rows = pd.read_csv(path).to_dict("records")
    if not rows or len(rows) > len(jobs):
        raise ValueError(f"Unexpected live checkpoint length: {path}")
    for row, job in zip(rows, jobs):
        expected = {
            "run_group": job["group_label"],
            "strategy": job["strategy_name"],
            "task_id": job["task_id"],
            "base_arm": job["base_arm"],
            "max_actions_per_wave": job["max_w"],
            "budget_mult": job["b_mult"],
            "limit_k": -1 if job["limit_k"] is None else job["limit_k"],
            "objective": lv["objective"],
            "seed": lv["execution_seed"],
            "audit_ok": True,
        }
        if any(row.get(k) != v for k, v in expected.items()) or any(
            pd.isna(row.get(k))
            for k in (
                "scheduler_cpu_sec",
                "scheduler_wall_sec",
                "measured_cost",
                "predicted_cost",
                "wall_clock_sec",
                "utility_per_target_positive",
            )
        ):
            raise ValueError(f"Invalid or out-of-order live checkpoint: {path}")
    return rows


def _run_one_trajectory(
    *,
    group_label: str,
    strategy_name: str,
    base_arm: str,
    active_tiers: tuple[str, ...],
    max_w: int,
    task_id: str,
    b_mult: float,
    limit_k: int | None,
    bundle,
    truth,
    meta,
    priors,
    cfg: dict[str, Any],
    requests: dict[str, EncodedRequest],
    ports: dict[str, int],
    concurrency: int,
    seed: int,
    obj_name: str,
) -> dict[str, Any]:
    weights = tuple(map(float, cfg["objectives"][obj_name]))
    budget = b_mult * meta.c08
    contract = QueryContract(
        budget=budget,
        limit=limit_k,
        weights=weights,
        wave_size=int(cfg["live_gpu_verification"]["wave_size"]),
        allow_prior=False,
    )

    # 1. Paired CPU replay reference
    pol_r, kw_r = build_arm_33(
        base_arm,
        meta,
        priors,
        obj_name,
        cfg,
        seed=seed,
        prior_mode="cal_loto",
        active_tiers=active_tiers,
        max_actions_per_wave_override=max_w,
    )
    out_r = run(contract, pol_r, bundle, **kw_r)
    audit_trace(out_r, bundle)
    row_r = extract_run_row(out_r, truth, meta, contract, audit_ok=True)

    # 2. Live dual-GPU execution via LocalDM (measured_predictive)
    pol_l, kw_l = build_arm_33(
        base_arm,
        meta,
        priors,
        obj_name,
        cfg,
        seed=seed,
        prior_mode="cal_loto",
        active_tiers=active_tiers,
        max_actions_per_wave_override=max_w,
    )
    live_ports = {t: ports[t] for t in active_tiers}
    backend = LocalDM(requests, live_ports, concurrency=concurrency)
    timer = _instrument_policy(pol_l)
    t0 = time.perf_counter()
    out_l = run(contract, pol_l, bundle, backend=backend, **kw_l)
    wall_s = time.perf_counter() - t0
    audit_trace(out_l, captured_bundle(bundle, out_l))

    row_l = extract_run_row(out_l, truth, meta, contract, audit_ok=True)
    diag = _compute_live_budget_diagnostics(out_l, bundle)
    # Wall-clock decomposition: wall = DM execution + scheduler + remaining runner bookkeeping.
    dm_wall_s = float(fsum(seg[3] for seg in backend.segments))
    sched_wall_s = float(timer.wall_sec)
    sched_cpu_s = float(timer.cpu_sec)
    runner_wall_s = max(0.0, wall_s - dm_wall_s - sched_wall_s)

    row_l.update(diag)
    row_l.update(
        subexperiment="3.5",
        run_group=group_label,
        task_id=task_id,
        task_group=meta.group,
        budget_mult=b_mult,
        limit_k=-1 if limit_k is None else int(limit_k),
        limit_label="exhaustive" if limit_k is None else f"K={limit_k}",
        objective=obj_name,
        strategy=strategy_name,
        base_arm=base_arm,
        max_actions_per_wave=max_w,
        seed=seed,
        wall_clock_sec=wall_s,
        dm_exclusive_wall_sec=dm_wall_s,
        scheduler_wall_sec=sched_wall_s,
        scheduler_cpu_sec=sched_cpu_s,
        scheduler_wall_share=sched_wall_s / wall_s if wall_s > 0 else 0.0,
        runner_overhead_wall_sec=runner_wall_s,
        propose_calls=timer.propose_calls,
        segments_count=len(backend.segments),
        replay_cost=float(row_r["cost"]),
        replay_utility=float(row_r["utility"]),
        replay_utility_per_target=float(row_r["utility_per_target_positive"]),
        replay_returned_count=int(row_r["optimizer_returned_count"]),
        replay_stop_reason=str(row_r["stop_reason"]),
        live_minus_replay_utility=float(row_l["utility"] - row_r["utility"]),
        live_minus_replay_u_per_target=float(
            row_l["utility_per_target_positive"] - row_r["utility_per_target_positive"]
        ),
    )
    return row_l


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Main 3.5 dual-GPU live verification.")
    parser.add_argument(
        "--dry-encode-only", action="store_true", help="Verify encoding without GPUs."
    )
    args = parser.parse_args()

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cfg = load_config()
    lv = cfg["live_gpu_verification"]
    inputs = fingerprint(cfg, "assembly", "run_live_gpu")
    jobs = list(_live_jobs(cfg))
    checkpoint = OUT_DIR / "checkpoints" / digest(inputs) / "part3_5_live_gpu.partial.csv"
    rows = [] if args.dry_encode_only else _resume_live(checkpoint, jobs, lv)
    resumed = len(rows)
    gpus_used = [int(ep["gpu"]) for ep in lv["endpoints"].values()]
    pilot_path = checkpoint.with_name("pilot.json")
    if resumed == len(jobs):
        final = OUT_DIR / "part3_5_live_gpu.csv"
        manifest_path = OUT_DIR / "live_gpu_manifest.json"
        if final.exists() and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if (
                all(manifest.get(k) == v for k, v in inputs.items())
                and manifest["csv_sha256"] == hashlib.sha256(final.read_bytes()).hexdigest()
                and final.read_bytes() == checkpoint.read_bytes()
            ):
                print(f"[3.5] all {resumed} trajectories already complete")
                return
        _finish_live(
            rows,
            inputs,
            resumed,
            json.loads(pilot_path.read_text()),
            _verify_gpu_released(gpus_used),
            0.0,
        )
        return
    snap_path = Path(cfg["inputs"]["snapshot"])
    snap = Snapshot(snap_path)
    dev = Development(Path("runs"), snap.meta["inventory"])

    all_19 = list(
        cfg["feature_access"]["explicit_feature_costs_injection"][
            "paid_bge_m3_cos_test_slice_card_sec"
        ]
    )
    priors_map = build_all_cal_loto_priors(cfg, all_19, cache_path=OUT_DIR / "cal_loto_priors.pkl")

    active_tiers_all = tuple(lv["endpoints"])
    model_root = Path(lv["model_root"])
    encoders = {
        t: Encoder((model_root / f"T-Decision-1-{MODELS[t]}").resolve()) for t in active_tiers_all
    }

    workload = list(lv["workload_slice"])
    bundles: dict[str, Any] = {}
    truths: dict[str, Any] = {}
    metas: dict[str, Any] = {}
    encoded_by_task: dict[str, dict[str, EncodedRequest]] = {}

    t_enc0 = time.perf_counter()
    enc_cache_path = OUT_DIR / "encoded_live_requests.pkl"
    import pickle

    cached_enc: dict[str, dict[str, EncodedRequest]] = {}
    if enc_cache_path.exists():
        with enc_cache_path.open("rb") as f:
            cached = pickle.load(f)
            if cached.get("inputs") == inputs:
                cached_enc = cached["requests"]
    cache_dirty = False
    for w_item in workload:
        tid = str(w_item["task"])
        b, tr = load_task_bundle(
            tid, cfg, split="test", tiers=active_tiers_all, inject_feature_costs=True
        )
        # Note: meta.c08 matches full 4-tier bundle c08 (0.8B S0 actions are identical).
        b_meta, tr_meta = load_task_bundle(tid, cfg, split="test", inject_feature_costs=True)
        meta = compute_task_meta(tid, cfg, bundle=b_meta, truth=tr_meta)
        bundles[tid] = b
        truths[tid] = tr
        metas[tid] = meta
        if tid in cached_enc and len(cached_enc[tid]) > 0:
            encoded_by_task[tid] = cached_enc[tid]
        else:
            encoded_by_task[tid] = _build_encoded_requests_for_task(
                dev, tid, b, encoders, snap.meta["models"]
            )
            cached_enc[tid] = encoded_by_task[tid]
            cache_dirty = True
        print(
            f"[3.5-encode] {tid}: {len(encoded_by_task[tid])} requests verified",
            flush=True,
        )
    if cache_dirty:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        temp = enc_cache_path.with_suffix(".tmp.pkl")
        with temp.open("wb") as f:
            pickle.dump({"inputs": inputs, "requests": cached_enc}, f)
        temp.replace(enc_cache_path)
    print(f"[3.5-encode] all 4 tasks encoded in {time.perf_counter() - t_enc0:.1f}s", flush=True)

    if args.dry_encode_only:
        return

    endpoints = lv["endpoints"]
    ports = {t: int(endpoints[t]["port"]) for t in active_tiers_all}
    concurrency = int(lv["concurrency"])
    seed = int(lv["execution_seed"])
    obj_name = str(lv["objective"])

    for g in gpus_used:
        check_gpu_exclusive(g)

    print(f"[3.5] resuming {resumed}/{len(jobs)} trajectories", flush=True)
    t_live0 = time.perf_counter()

    try:
        with ExitStack() as stack:
            for tier in active_tiers_all:
                ep = endpoints[tier]
                print(
                    f"[3.5-serve] launching {tier} on GPU {ep['gpu']} port {ep['port']}...",
                    flush=True,
                )
                stack.enter_context(
                    local_executor(
                        tier,
                        snap.meta,
                        {
                            "gpu": int(ep["gpu"]),
                            "port": int(ep["port"]),
                            "concurrency": concurrency,
                            "model_root": str(model_root),
                        },
                    )
                )
            print(
                "[3.5-serve] both SGLang endpoints healthy (cached_tokens=0 enforced).", flush=True
            )

            # 1. Pilot timing verification on enron_entity (exhaustive, live_joint_batched_w32)
            pilot_tid = str(lv["pilot_timing_task"])
            pilot_w = next(w for w in workload if w["task"] == pilot_tid)
            pilot_row = _run_one_trajectory(
                group_label="pilot_timing",
                strategy_name="live_joint_batched_w32",
                base_arm="joint_full",
                active_tiers=active_tiers_all,
                max_w=32,
                task_id=pilot_tid,
                b_mult=float(pilot_w["budget_mult"]),
                limit_k=None,
                bundle=bundles[pilot_tid],
                truth=truths[pilot_tid],
                meta=metas[pilot_tid],
                priors=priors_map[pilot_tid],
                cfg=cfg,
                requests=encoded_by_task[pilot_tid],
                ports=ports,
                concurrency=concurrency,
                seed=seed,
                obj_name=obj_name,
            )
            pilot_info = {
                "task_id": pilot_tid,
                "wall_clock_sec": round(float(pilot_row["wall_clock_sec"]), 3),
                "measured_cost": round(float(pilot_row["measured_cost"]), 3),
                "predicted_cost": round(float(pilot_row["predicted_cost"]), 3),
                "audit_ok": bool(pilot_row["audit_ok"]),
            }
            print(f"[3.5-pilot] {pilot_info}", flush=True)

            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            pilot_path.write_text(json.dumps(pilot_info), encoding="utf-8")
            for job in jobs[resumed:]:
                tid = job["task_id"]
                row = _run_one_trajectory(
                    **job,
                    bundle=bundles[tid],
                    truth=truths[tid],
                    meta=metas[tid],
                    priors=priors_map[tid],
                    cfg=cfg,
                    requests=encoded_by_task[tid],
                    ports=ports,
                    concurrency=concurrency,
                    seed=seed,
                    obj_name=obj_name,
                )
                rows.append(row)
                _checkpoint_rows(rows, checkpoint)
                print(
                    f"[3.5] {len(rows)}/{len(jobs)} {tid} {row['limit_label']} {row['strategy']} "
                    f"meas={row['measured_cost']:.2f}s pred={row['predicted_cost']:.2f}s "
                    f"wall={row['wall_clock_sec']:.2f}s U/Mt={row['utility_per_target_positive']:+.3f}",
                    flush=True,
                )
    finally:
        # Give NVIDIA driver a moment to release VRAM after container stop/rm in ExitStack
        time.sleep(3.0)
        gpu_post = _verify_gpu_released(gpus_used)
        print(f"[3.5-cleanup] GPU post-teardown verified: {gpu_post}", flush=True)

    _finish_live(rows, inputs, resumed, pilot_info, gpu_post, time.perf_counter() - t_live0)


def _finish_live(rows, inputs, resumed, pilot_info, gpu_post, elapsed):
    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "part3_5_live_gpu.csv"
    _checkpoint_rows(rows, out_csv)
    live_manifest = {
        "schema_version": load_config()["schema_version"],
        "git_commit": git_commit(),
        **inputs,
        "resumed_trajectories": resumed,
        "elapsed_sec": round(elapsed, 2),
        "pilot_timing": pilot_info,
        "primary_trajectories": int((df["run_group"] == "primary_24").sum()),
        "wave_ablation_trajectories": int((df["run_group"] == "wave_granularity_8").sum()),
        "gpu_post_teardown": gpu_post,
        "csv_sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
    }
    tmp_manifest = OUT_DIR / "live_gpu_manifest.tmp.json"
    tmp_manifest.write_text(
        json.dumps(live_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp_manifest.replace(OUT_DIR / "live_gpu_manifest.json")
    print(f"[3.5] complete! Saved {len(df)} trajectories to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
