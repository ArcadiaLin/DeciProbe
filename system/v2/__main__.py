"""Command line entry of System V2.

    uv run --locked python -m system.v2 run system/v2/configs/optimizer.yaml --out runs/v2/demo
    uv run --locked python -m system.v2 build-catalog biodex_reaction
    uv run --locked python -m system.v2 audit runs/v2/demo/result.json.gz --task biodex_reaction

``run`` also accepts ``--set key=value`` overrides with dotted keys (YAML values), e.g.
``--set query.limit=10 --set mechanisms.groups=[]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from . import api
from .audit import audit_result
from .contract import ReferenceProtocol
from .data import load_task
from .trace import load


def _apply_overrides(cfg: dict, sets: list[str]) -> dict:
    for s in sets or ():
        key, _, raw = s.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m system.v2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--out")
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--no-audit", action="store_true")
    b = sub.add_parser("build-catalog")
    b.add_argument("task")
    b.add_argument("--leave-task-out", action="store_true")
    b.add_argument("--threshold", type=float, default=0.5)
    a = sub.add_parser("audit")
    a.add_argument("result")
    a.add_argument("--task", required=True)
    a.add_argument("--split", default="test")
    args = ap.parse_args(argv)

    if args.cmd == "run":
        cfg = _apply_overrides(api.load_yaml(args.config), args.set)
        res = api.run_config(cfg, out_dir=args.out)
        summary = {
            "task": cfg["task"],
            "strategy": res.config["policy"],
            "stop_reason": res.stop_reason,
            "returned": len(res.returned),
            "ledger": {k: v["settled"] for k, v in res.ledger.items()},
            "cost_by_unit": res.cost_by_unit,
            "tune_released": res.stats.get("tune_released", 0.0),
            "map_fits": len(res.stats["map_fits"]),
            "by_purpose": res.by_purpose,
            "waves": res.stats["waves"],
            "scheme": res.stats["scheme"],
            "predicted": res.predicted,
            "cpu_seconds": res.cpu_seconds,
        }
        if not args.no_audit:
            data = load_task(cfg["task"], cfg.get("split", "test"), snapshot_dir=cfg.get("data", {}).get("snapshot"))
            rep = audit_result(res.to_json(), data.bundle)
            summary["audit"] = {"ok": rep.ok, "failures": rep.failures, "warnings": rep.warnings}
        if args.out:
            Path(args.out, "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        print(json.dumps(summary, indent=2, default=str))
        return 0 if summary.get("audit", {"ok": True})["ok"] else 1
    if args.cmd == "build-catalog":
        cat = api.catalog_for(args.task, reference=ReferenceProtocol(threshold=args.threshold), leave_task_out=args.leave_task_out)
        print(json.dumps({"version": cat.version, "sources": cat.sources, "notes": cat.notes}, indent=2))
        return 0
    if args.cmd == "audit":
        doc = load(args.result)
        data = load_task(args.task, args.split)
        rep = audit_result(doc, data.bundle)
        print(json.dumps({"ok": rep.ok, "failures": rep.failures, "warnings": rep.warnings, "checks": rep.checks}, indent=2, default=str))
        return 0 if rep.ok else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
