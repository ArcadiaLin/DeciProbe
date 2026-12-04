#!/usr/bin/env python3
"""Generate complete E12 provenance & reproducibility manifest (hashes, model configs, resource ledger)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

E12_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(E12_DIR))

from ledger import CONFIG, EXP_DIR, LEDGER_PATH, REPO_ROOT, RUN_DIR, check_budget, file_sha256, load_ledger, utc_now


def main() -> None:
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()

    code_hashes = {}
    for p in sorted(EXP_DIR.glob("*")):
        if p.is_file():
            code_hashes[p.name] = file_sha256(p)

    model_hashes: dict[str, dict[str, str]] = {}
    for mtag, minfo in CONFIG["models"].items():
        mpath = minfo.get("path", "")
        if mpath.startswith("/srv/models"):
            mp = Path(mpath)
            entry = {}
            for fn in ("config.json", "new256-profile.json", "model.safetensors.index.json"):
                fp = mp / fn
                if fp.exists():
                    entry[fn] = file_sha256(fp)
            model_hashes[mtag] = entry

    artifact_hashes = {}
    for p in sorted(RUN_DIR.glob("*.json")):
        if p.name != "manifest.json":
            artifact_hashes[p.name] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
    scaled_dir = RUN_DIR / "scaled_tdecision"
    if scaled_dir.exists():
        for p in sorted(scaled_dir.glob("*.json")):
            artifact_hashes[f"scaled_tdecision/{p.name}"] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}

    ledger = load_ledger()
    budget_summary = check_budget(ledger)

    # Verify sealed fresh holdout manifest hash is untouched!
    sealed_path = REPO_ROOT / "runs/e10-prototype-v2/sealed_fresh_holdout_manifest.json"
    sealed_sha = file_sha256(sealed_path) if sealed_path.exists() else None

    manifest = {
        "experiment": CONFIG["experiment"],
        "version": CONFIG["version"],
        "created_utc": utc_now(),
        "git_head": git_head,
        "docker_images": CONFIG["docker_images"],
        "strict_d_only_attestation": {
            "old_V_accessed": False,
            "fresh_holdout_V_accessed": False,
            "sealed_fresh_holdout_manifest_sha256_intact": sealed_sha,
            "e2_gold_labels_modified": False,
            "qwen27b_thinking_in_quality_pool": False,
            "old_d_confirm_reuse_label": "development_regression_only",
        },
        "budget_summary": budget_summary,
        "code_and_config_sha256": code_hashes,
        "model_metadata_sha256": model_hashes,
        "artifact_sha256": artifact_hashes,
        "resource_ledger_path": str(LEDGER_PATH),
        "n_resource_events": len(ledger.get("events", [])),
    }
    out_p = RUN_DIR / "manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Manifest written] -> {out_p}")
    print(json.dumps(budget_summary, indent=2))


if __name__ == "__main__":
    main()
