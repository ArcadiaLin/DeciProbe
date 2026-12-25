"""Audit metadata only. No cloud data, prompts or keys in the report package."""

import importlib.metadata as packages
import json
import subprocess
import sys
from pathlib import Path

from frames import file_id, load_json
from spec import HERE, SOURCE, SURFACES, TASKS, WORK

from experiments.v3_unified.protocol import INVENTORY, PRICING, SEEDS, SNAPSHOT, TIERS

SOURCES = (
    "uv.lock",
    "system/hardware_cost.py",
    "system/v3/prefix_cost.py",
    "system/v3/unified/domain.py",
    "system/layer2/acquisition/common.py",
    "system/layer2/acquisition/custom.py",
    "experiments/e16-bucket-criteria/src/prompts.py",
    "experiments/v3_unified/data.py",
    "experiments/v3_unified/protocol.py",
    "experiments/v3_unified/audit_surfaces.py",
    "docs/designs/workload-instructions.yaml",
    "docs/designs/prompt_structure.md",
    "docs/designs/workload-matrix.csv",
    "runs/calibration/hardware-cost-surface-v2/manifest.json",
    "runs/calibration/hardware-cost-surface-v2/surface.json",
)
LOCKS = (
    "plan.json",
    "local-plan.json",
    "local.yaml",
    "index.json",
    "ledger.jsonl",
    "matched.json",
    "queues/manifest.json",
    "baseline.json",
    "choices/lock.json",
    "three_tier.json",
    "returns/lock.json",
)


def main():
    paths = [
        *(Path(p) for p in SOURCES),
        SOURCE / "snapshot/manifest.json",
        SOURCE / "acquisition.yaml",
        SURFACES / "manifest.json",
        SURFACES / "cal.csv",
        *[SURFACES / f"{s}-{t}.jsonl.gz" for s in ("cal", "test") for t in TASKS],
    ]
    record = {
        "scope": "CPU pilot on development data with live cloud cal anchors only",
        "version": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "prior_run_base": load_json(SURFACES / "manifest.json")["base"],
        "working_tree_includes_uncommitted_v3": True,
        "python": sys.version,
        "dependencies": {
            p: packages.version(p)
            for p in ("numpy", "pyarrow", "scipy", "pandas", "requests", "PyYAML", "ruff", "pytest")
        },
        "snapshot": SNAPSHOT,
        "tiers": TIERS,
        "execution_seeds": SEEDS,
        "local_checkpoints": load_json(SOURCE / "snapshot/manifest.json")["checkpoints"],
        "surface": PRICING,
        "portable": INVENTORY,
        "work": str(WORK),
        "input_files": {str(p): file_id(p) for p in paths},
        "pilot_files": {name: file_id(WORK / name) for name in LOCKS},
        "scripts_and_setup": {
            p.name: file_id(p)
            for p in sorted(HERE.iterdir())
            if p.suffix == ".py"
            or p.name in {"protocol.md", "estimands.md", "no9.md", "comparison-template.html"}
        },
        "tables": {p.name: file_id(p) for p in sorted((HERE / "data").iterdir()) if p.is_file()},
        "secondary": {
            p.name: file_id(p) for p in sorted((HERE / "secondary").iterdir()) if p.is_file()
        },
        "appendix": file_id(HERE / "appendix.md"),
    }
    (HERE / "provenance.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
