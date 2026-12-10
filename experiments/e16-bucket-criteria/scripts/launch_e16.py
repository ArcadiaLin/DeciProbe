#!/usr/bin/env python3
"""E16 launch helper: config loader, preflight check, DM prompt inspector, and SGLang serve commands."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src.inventory_and_manifest import build_inventory_and_manifest  # noqa: E402
from src.prompts import (  # noqa: E402
    DM_PROTOCOL_VARIANTS,
    build_sglang_generate_payload,
    build_tdecision_item,
    protocol_hash,
    render_new256_user_content,
    rendered_input_hash,
)

DEFAULT_LAUNCH_CONFIG = EXP_DIR / "config/active_e02_semceb.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_effective_config(config_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_rel = raw.get("base_config")
    if base_rel:
        base_path = (config_path.parent / base_rel).resolve()
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        merged = deep_merge(base, raw)
    else:
        merged = raw
    merged["_resolved_config_path"] = str(config_path.resolve())
    return merged


def _resolve_path(raw_p: str) -> Path:
    p = Path(raw_p)
    return p if p.is_absolute() else (REPO_ROOT / p)


def run_preflight(cfg: dict[str, Any], write_report: bool = False) -> dict[str, Any]:
    paths = cfg["paths"]
    semceb_cfg = cfg["sources"]["semceb"]
    serving_cfg = cfg.get("serving", {})
    expected_contract = serving_cfg.get("new256_contract_id", "oss-new256-ascii-v1")

    required_paths = {
        "e14_dataset_dir": _resolve_path(paths["e14_dataset_dir"]),
        "e14_predictions_dir": _resolve_path(paths["e14_predictions_dir"]),
        "e15_features": _resolve_path(paths["e15_features"]),
        "e11_validation_root": _resolve_path(paths["e11_validation_root"]),
        "e12_scaled_tdecision_dir": _resolve_path(paths["e12_scaled_tdecision_dir"]),
        "semceb_labels_dir": _resolve_path(paths["semceb_labels_dir"]),
        "semceb_labels_filter_parquet": _resolve_path(paths["semceb_labels_filter_parquet"]),
        "semceb_labels_join_parquet": _resolve_path(paths["semceb_labels_join_parquet"]),
    }
    if paths.get("bge_m3_dir"):
        required_paths["bge_m3_dir"] = _resolve_path(paths["bge_m3_dir"])

    path_checks: dict[str, dict[str, Any]] = {}
    blockers: list[str] = []
    for name, p in required_paths.items():
        exists = p.exists()
        path_checks[name] = {"path": str(p), "exists": exists}
        if not exists:
            blockers.append(f"Missing required path [{name}]: {p}")

    model_checks: dict[str, dict[str, Any]] = {}
    for tier, mcfg in cfg["models"].items():
        mdir = Path(mcfg["model_dir"]) if mcfg.get("model_dir") else None
        prof_path = (mdir / "new256-profile.json") if mdir else None
        ok_dir = bool(mdir and mdir.exists())
        ok_prof = False
        contract_id = None
        prof_status = None
        if prof_path and prof_path.exists():
            prof = json.loads(prof_path.read_text(encoding="utf-8"))
            contract_id = prof.get("contract_id")
            prof_status = prof.get("status")
            ok_prof = (contract_id == expected_contract and prof_status == "verified")
        model_checks[tier] = {
            "model_id": mcfg["model_id"],
            "model_dir": str(mdir) if mdir else None,
            "exists": ok_dir,
            "new256_verified": ok_prof,
            "contract_id": contract_id,
            "protocol": mcfg.get("protocol"),
            "protocol_candidates": mcfg.get("protocol_candidates"),
            "port": mcfg.get("port"),
            "tp": mcfg.get("tp"),
        }
        if not ok_dir:
            blockers.append(f"Missing model_dir for {tier}: {mdir}")
        elif not ok_prof:
            blockers.append(f"Unverified new256-profile.json for {tier}: {prof_path}")

    report = {
        "profile": cfg.get("profile", "default"),
        "status": cfg.get("status"),
        "config_path": cfg["_resolved_config_path"],
        "run_dir": str(REPO_ROOT / paths["run_dir"]),
        "semceb_reference_label": semceb_cfg["reference_label"],
        "ready": len(blockers) == 0,
        "blockers": blockers,
        "paths": path_checks,
        "models": model_checks,
        "pending_protocol_freeze_tiers": [
            t for t, m in model_checks.items() if m["protocol"] is None
        ],
    }

    if write_report:
        out_dir = REPO_ROOT / paths["run_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "preflight_report.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report["written_to"] = str(out_path)
    return report


def cmd_show_prompts(variant: str) -> None:
    examples = [
        (
            "FILTER example (fever_supports)",
            {
                "id": "fever_supports",
                "dataset": "fever",
                "op": "filter",
                "predicate": "The evidence {a.evidence_text} supports the claim {a.claim_text}.",
                "bindings": {"a": {"fields": ["claim_text", "evidence_text"]}},
            },
            {
                "a": {
                    "claim_text": "The Eiffel Tower is located in Paris.",
                    "evidence_text": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
                }
            },
        ),
        (
            "JOIN example (biodex_reaction)",
            {
                "id": "biodex_reaction",
                "dataset": "biodex",
                "op": "join",
                "predicate": "The article {a.title} and {a.fulltext_processed} reports an adverse reaction corresponding to {b.name}.",
                "bindings": {
                    "a": {"fields": ["title", "fulltext_processed"]},
                    "b": {"fields": ["name"]},
                },
            },
            {
                "a": {
                    "title": "Case report of drug-induced rash",
                    "fulltext_processed": "A 54-year-old patient developed generalized pruritic rash 3 days after starting therapy.",
                },
                "b": {"name": "Rash"},
            },
        ),
        (
            "SEMCEB JOIN example (p1/p2 structured JSON fields)",
            {
                "id": "Q064",
                "dataset": "semceb",
                "op": "join",
                "predicate": "Product {p1.product_title} ({p1.details_json}) has higher storage capacity than {p2.product_title} ({p2.details_json}).",
                "left_alias": "p1",
                "right_alias": "p2",
                "bindings": {
                    "p1": {"fields": ["product_title", "details_json"]},
                    "p2": {"fields": ["product_title", "details_json"]},
                },
            },
            {
                "p1": {"product_title": "Portable SSD 2TB", "details_json": '{"Capacity": "2 TB", "Interface": "USB-C"}'},
                "p2": {"product_title": "Portable SSD 1TB", "details_json": '{"Capacity": "1 TB", "Interface": "USB-C"}'},
            },
        ),
    ]

    variants = list(DM_PROTOCOL_VARIANTS) if variant == "all" else [variant]
    for v in variants:
        print(f"==================== {v} (protocol_hash={protocol_hash(v)[:12]}) ====================")
        for title, task_meta, inputs in examples:
            state, question, options = build_tdecision_item(v, task_meta, inputs)
            user_content = render_new256_user_content(state, question, options)
            ihash = rendered_input_hash(v, state, question, options)
            print(f"\n--- {title} | rendered_input_hash={ihash[:12]} ---")
            print(user_content)
        print()

    print("--- SGLang v0.5.22 /generate payload template (New256 1-step logprob) ---")
    print(json.dumps(build_sglang_generate_payload([1, 2, 3], [32, 33]), indent=2))


def cmd_print_serve(cfg: dict[str, Any], tier: str) -> None:
    mcfg = cfg["models"][tier]
    serving = cfg["serving"]
    gpu_str = ",".join(str(g) for g in mcfg["gpu_ids"])
    common = " ".join(serving["common_args"])
    image_ref = serving.get("image_digest") or serving["image"]
    cmd = (
        f"docker run -d --name e16-{tier} --gpus '\"device={gpu_str}\"' "
        f"--network host --ipc host --shm-size 16g "
        f"-v /srv/models:/srv/models:ro "
        f"{image_ref} "
        f"python3 -m sglang.launch_server "
        f"--model-path {mcfg['model_dir']} "
        f"--served-model-name {mcfg['model_id']} "
        f"--host 127.0.0.1 --port {mcfg['port']} "
        f"--tp-size {mcfg['tp']} "
        f"{common}"
    )
    print(cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 launch config, preflight, and DM prompt inspector.")
    ap.add_argument("--config", type=Path, default=DEFAULT_LAUNCH_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Validate paths, models, and SemCEB label readiness.")
    p_pre.add_argument("--write", action="store_true", help="Write preflight_report.json to run_dir.")

    p_pr = sub.add_parser("show-prompts", help="Print rendered T-Decision-1 prompts and SGLang payload.")
    p_pr.add_argument(
        "--variant",
        default="all",
        choices=["all", *DM_PROTOCOL_VARIANTS],
    )

    p_srv = sub.add_parser("print-serve-cmd", help="Print validated SGLang v0.5.22 launch command.")
    p_srv.add_argument(
        "--tier",
        required=True,
        choices=["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b", "tdec_27b"],
    )

    p_inv = sub.add_parser("build-inventory", help="Step 1: Build sample_manifest and inventory.json (zero model calls).")
    p_inv.add_argument("--force", action="store_true")

    sub.add_parser("freeze-protocol", help="Write frozen protocol.json from inventory and locked 5-tier protocols.")

    args = ap.parse_args()
    cfg = load_effective_config(args.config)

    if args.cmd == "preflight":
        rep = run_preflight(cfg, write_report=args.write)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        if not rep["ready"]:
            raise SystemExit(1)
    elif args.cmd == "show-prompts":
        cmd_show_prompts(args.variant)
    elif args.cmd == "print-serve-cmd":
        cmd_print_serve(cfg, args.tier)
    elif args.cmd == "build-inventory":
        rep = run_preflight(cfg, write_report=True)
        if not rep["ready"]:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
            raise SystemExit(1)
        inv = build_inventory_and_manifest(cfg, force=args.force)
        summary = {
            "profile": inv["profile"],
            "semceb_reference_label": inv["semceb_reference_label"],
            "pending_protocol_freeze_tiers": inv["pending_protocol_freeze_tiers"],
            "throughput_model_card_sec_per_1m_tokens": inv["throughput_model_card_sec_per_1m_tokens"],
            "primary_external_summary": inv["primary_external_summary"],
            "semceb_regression_summary": inv["semceb_regression_summary"],
            "grand_totals": inv["grand_totals"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.cmd == "freeze-protocol":
        from datetime import datetime, timezone
        from src.inventory_and_manifest import sha256_file

        run_dir = REPO_ROOT / cfg["paths"]["run_dir"]
        inv_path = run_dir / "inventory.json"
        man_path = run_dir / "sample_manifest/manifest.json"
        if not inv_path.exists() or not man_path.exists():
            raise SystemExit("Run build-inventory before freeze-protocol.")
        pending = [t for t, m in cfg["models"].items() if not m.get("protocol")]
        if pending:
            raise SystemExit(f"Cannot freeze protocol.json while tiers lack frozen protocol: {pending}")
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        proto_payload = {
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "profile": cfg.get("profile"),
            "config_path": cfg["_resolved_config_path"],
            "seed": int(cfg["seed"]),
            "semceb_reference_label": cfg["sources"]["semceb"]["reference_label"],
            "serving": cfg["serving"],
            "models": {
                t: {
                    "model_id": m["model_id"],
                    "model_dir": m["model_dir"],
                    "protocol": m["protocol"],
                    "protocol_hash": protocol_hash(m["protocol"]),
                    "tp": m["tp"],
                    "concurrency": m["concurrency"],
                }
                for t, m in cfg["models"].items()
            },
            "sample_manifest_sha256": sha256_file(man_path),
            "inventory_sha256": sha256_file(inv_path),
            "throughput_model_card_sec_per_1m_tokens": inv["throughput_model_card_sec_per_1m_tokens"],
            "grand_totals": inv["grand_totals"],
            "calibration": cfg["calibration"],
            "criteria": cfg["criteria"],
            "pool_selection": cfg["pool_selection"],
            "objectives": cfg["objectives"],
            "decision_rule": cfg["decision_rule"],
            "statistics": cfg["statistics"],
        }
        out_path = run_dir / "protocol.json"
        out_path.write_text(json.dumps(proto_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[FROZEN] {out_path}")
        print(json.dumps({"models": {t: m["protocol"] for t, m in proto_payload["models"].items()}, "grand_totals": proto_payload["grand_totals"]}, indent=2))


if __name__ == "__main__":
    main()
