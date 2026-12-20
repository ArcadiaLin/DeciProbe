"""Small-scale CPU end-to-end smoke validation of System V2 on the eight external development tasks.

Every run is audited with system.v2.audit (independent trace audit). Utility against the unified
9B reference and against human gold is computed offline after freezing (eval.v2_eval) and is
reported for information only; development-set gains are NOT an acceptance criterion.

    PYTHONPATH=. uv run --locked python experiments/v2-smoke/run_smoke.py --out runs/v2-smoke/<tag>

Never touches sealed confirmation material; reads external-natural-v1 (test) and
development-v1 (cal, catalog only).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

from eval.v2_eval import evaluate_result, gold_labels, reference_labels
from system.hardware_cost import HardwareCostSurface
from system.v2 import api
from system.v2.audit import audit_result
from system.v2.data import DEFAULT_PAID_FEES, EXT8, guard_sealed, load_task
from system.v2.trace import export

SEED = 20261211
STRATS = {
    "optimizer": {"name": "optimizer"},
    "fixed_0p8b": {"name": "fixed_tier", "args": {"tier": "tdec_0p8b"}},
    "fixed_lexical_0p8b": {"name": "fixed_lexical", "args": {"tier": "tdec_0p8b"}},
    "band_cascade": {"name": "band_cascade", "args": {"low": "tdec_0p8b", "target": 0.95}},
    "interleaved_cascade": {"name": "interleaved_cascade", "args": {"low": "tdec_0p8b", "target": 0.95}},
    "probe_then_freeze": {"name": "probe_then_freeze", "args": {"freeze_after_waves": 3}},
}
ABLATIONS = {
    "abl_no_groups": {"mechanisms": {"groups": []}},
    "abl_no_upgrades": {"mechanisms": {"upgrades": False}},
    "abl_single_bucket": {"mechanisms": {"partition": False}},
    "abl_no_rewave": {"mechanisms": {"rewave": False}},
    "abl_fixed_batch": {"params": {"batch": {"adaptive": False, "fixed": 32}}},
    "abl_no_tail_guard": {"params": {"tail_guard": False}},
    "abl_fixed_init_0p8b": {"mechanisms": {"adaptive_init_tier": False, "init_tier": "tdec_0p8b"}},
    "abl_no_direction": {"mechanisms": {"direction": False}},
    "abl_no_probes": {"mechanisms": {"probe_alpha": 0.0}},
}


def cells(task: str):
    out = []
    for mult in (0.3, 1.0):
        for limit in (None, 20):
            for name, st in STRATS.items():
                out.append((f"{name}", {"strategy": st}, mult, limit))
    for name, extra in ABLATIONS.items():
        out.append((name, {"strategy": STRATS["optimizer"], **extra}, 1.0, None))
    out.append(("abl_no_mu", {"strategy": STRATS["optimizer"], "mechanisms": {"mu": False}}, 1.0, 20))
    out.append(("ext_tune_map", {"strategy": STRATS["optimizer"], "budgets_extra": {"tune": {"mult": 0.05}}}, 1.0, None))
    out.append(("ext_bge_view", {"strategy": STRATS["optimizer"], "mechanisms": {"paid_view": "bge_m3_cos__quantile__k4"}, "budgets_extra": {"part": DEFAULT_PAID_FEES[task] * 1.01}}, 1.0, None))
    out.append(("ext_epsilon_ref", {"strategy": STRATS["optimizer"], "query_extra": {"epsilon_ref": 5.0}}, 1.0, 20))
    out.append(("ext_utility_only", {"strategy": STRATS["optimizer"], "query_extra": {"utility_floor": 0.0}, "budgets_override": {"exec": None}}, None, 20))
    out.append(("ext_total_pool", {"strategy": STRATS["optimizer"], "budgets_extra": {"tune": {"mult": 0.05}, "total": {"mult": 0.8}}}, 1.0, None))
    out.append(("ext_drift_1p3", {"strategy": STRATS["optimizer"], "backend": {"kind": "wave_surface", "drift": 1.3}}, 0.3, None))
    out.append(("ext_static_replay", {"strategy": STRATS["optimizer"], "backend": {"kind": "replay"}}, 0.3, 20))
    out.append(("ext_weights_hp", {"strategy": STRATS["optimizer"], "weights": {"r_tp": 1.0, "l_fp": 5.0, "l_fn": 1.0}}, 1.0, None))
    out.append(("ext_certify", {"strategy": STRATS["optimizer"], "budgets_extra": {"audit": {"mult": 0.2}}, "certification": {"epsilon": 10.0, "delta": 0.05, "seed": 7}}, 0.3, 20))
    return out


def run_task(task: str, out_dir: str) -> list[dict]:
    out = Path(out_dir)
    surf = HardwareCostSurface.load()
    data = load_task(task, "test", surface=surf)
    data_static = None
    ref = reference_labels(task)
    gold = gold_labels(task)
    rows = []
    for name, spec, mult, limit in cells(task):
        cid = f"{task}__{name}__b{mult}__k{limit}"
        q = {"limit": limit, "weights": spec.get("weights", {"r_tp": 1.0, "l_fp": 1.0, "l_fn": 1.0}), "budgets": {"exec": None if mult is None else {"mult": mult}}}
        q["budgets"].update(spec.get("budgets_extra", {}))
        q["budgets"].update(spec.get("budgets_override", {}))
        q.update(spec.get("query_extra", {}))
        backend = spec.get("backend", {"kind": "wave_surface"})
        cfg = {
            "task": task,
            "query": q,
            "strategy": spec["strategy"],
            "mechanisms": spec.get("mechanisms", {}),
            "params": {"seed": SEED, **spec.get("params", {})},
            "backend": backend,
        }
        if "certification" in spec:
            cfg["certification"] = spec["certification"]
        row = {"cell": cid, "task": task, "variant": name, "budget_mult": mult, "limit": limit}
        t0 = time.time()
        try:
            d = data
            if backend.get("kind") == "replay":
                data_static = data_static or load_task(task, "test", surface=surf)
                d = data_static
            r = api.run_config(cfg, data=d)
            rep = audit_result(r.to_json(), d.bundle)
            ev = evaluate_result(r, task, ref_labels=ref, gold=gold)
            export(r, out / "traces" / f"{cid}.json.gz")
            waves = r.stats["waves"]
            row.update(
                status="ok",
                audit_ok=rep.ok,
                audit_failures=";".join(rep.failures[:5]),
                audit_warnings=";".join(rep.warnings[:3]),
                stop_reason=r.stop_reason,
                scheme=r.stats.get("scheme"),
                waves=waves,
                cpu_s=round(r.cpu_seconds, 3),
                cpu_ms_per_wave=round(1000 * r.cpu_seconds / max(1, waves), 2),
                wall_s=round(time.time() - t0, 2),
                n_returned=len(r.returned),
                exec_cap=r.ledger["exec"]["cap"],
                exec_settled=r.ledger["exec"]["settled"],
                part_settled=r.ledger["part"]["settled"],
                tune_settled=r.ledger["tune"]["settled"],
                audit_settled=r.ledger["audit"]["settled"],
                overruns=len(r.overruns),
                extra_probe=round(r.extra_used, 6),
                by_purpose=json.dumps({k: round(v, 4) for k, v in r.by_purpose.items()}),
                u_ref=ev["realized_utility"],
                u_ref_norm=ev["reference"]["u_norm"],
                m_ref=ev["reference"]["M"],
                prec_ref=ev["reference"]["precision"],
                rec_ref=ev["reference"]["recall"],
                u_gold=ev["gold"]["utility"] if ev["gold"] else None,
                u_gold_norm=ev["gold"]["u_norm"] if ev["gold"] else None,
                n_gold=ev["gold"]["n_labeled"] if ev["gold"] else 0,
                reference_coverage=ev["reference_coverage"],
                reference_missing=ev["reference_missing"],
                predicted_floor_met=ev["predicted_floor_met"],
                predicted_floor_gap=ev["predicted_floor_gap"],
                realized_paired_vs_reference=ev["realized_paired_vs_reference"],
                realized_floor_met=ev["realized_floor_met"],
                realized_floor_gap=ev["realized_floor_gap"],
                certificate=(r.certificate or {}).get("status"),
                unfulfilled=len(r.unfulfilled),
            )
        except Exception as exc:  # noqa: BLE001  # failures are kept, never dropped
            row.update(status="error", error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc()[-1500:])
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("cell", "status", "audit_ok", "stop_reason", "u_ref", "cpu_s", "waves", "error")}), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(EXT8))
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    guard_sealed(out)
    out.mkdir(parents=True, exist_ok=False)
    tasks = args.tasks.split(",")
    # build catalogs once (cached) before forking
    from system.v2.contract import ReferenceProtocol

    for t in tasks:
        api.catalog_for(t, reference=ReferenceProtocol())
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tasks": tasks, "seed": SEED, **api.git_state(), "cells_per_task": len(cells(tasks[0]))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with mp.get_context("fork").Pool(min(args.procs, len(tasks))) as pool:
        results = pool.starmap(run_task, [(t, str(out)) for t in tasks])
    rows = [r for rs in results for r in rs]
    keys = sorted({k for r in rows for k in r})
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(1 for r in rows if r.get("status") == "ok")
    n_audit = sum(1 for r in rows if r.get("audit_ok"))
    print(json.dumps({"runs": len(rows), "ok": n_ok, "audit_ok": n_audit}, indent=2))


if __name__ == "__main__":
    main()
