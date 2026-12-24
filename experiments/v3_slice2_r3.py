"""Verify the original Slice 1 lock without admitting future modules to its source set.

The old identity hashes every Python file in system/. Build a temporary source
tree from the original manifest, then run its unmodified verifier in a subprocess.
The large snapshot and offline labels are read in place. Never rewrite an old lock.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

R3 = Path("runs/v3-slice1-20261225-r3")
MANIFEST = "42dd6e52d4d34c10b2b682cd0c9cb8dfed043652df37db1232c45c3f9ccf1624"
SELECTION = "c5b796b97c196cd5cd4a4937c7dc0535a068acfb6273304a403317cf133ff921"
# Imported transitively by the original acquisition interface, outside the R3 file list.
RENDERERS = (
    "experiments/e17-operator-structure/src/structures.py",
    "experiments/e16-bucket-criteria/src/prompts.py",
)


def frozen_inputs(out: Path):
    manifest = (out / "manifest.json").read_bytes()
    lock = (out / "selection.json").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST or sha256(lock).hexdigest() != SELECTION:
        raise ValueError("expected original R3 manifest and calibration selection")
    inputs = json.loads(manifest)["inputs"]
    for name, checksum in inputs["sha256"].items():
        if sha256(Path(name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"changed R3 source or input: {name}")
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=R3)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    src = frozen_inputs(args.out)
    with TemporaryDirectory(prefix="deciprobe-r3-") as tmp:
        for name in (*src["sha256"], *RENDERERS):
            target = Path(tmp) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, target)
        wa = Path("runs/main4/workload-a-v1")
        for name in ("snapshot", "eval_labels"):
            (Path(tmp) / wa / name).symlink_to((wa / name).resolve(), target_is_directory=True)
        cmd = [sys.executable, "-E", "-B"]
        if args.check_only:
            cmd += [
                "-c",
                (
                    "from experiments.v3_slice1 import check_lock, identity, Path\n"
                    "import sys\ncheck_lock(Path(sys.argv[1]), identity())\n"
                    "print('R3 lock verified')"
                ),
                str(args.out.resolve()),
            ]
        else:
            cmd += [
                "-m",
                "experiments.v3_slice1",
                "verify",
                "--jobs",
                str(args.jobs),
                "--out",
                str(args.out.resolve()),
            ]
        subprocess.run(cmd, cwd=tmp, check=True)


if __name__ == "__main__":
    main()
