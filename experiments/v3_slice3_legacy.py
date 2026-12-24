"""Replay the Slice 2 lock against its original Python file set after extending V3."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

R2 = Path("runs/v3-slice2-20261225-r2")
MANIFEST = "eb9af3a62f09404a1de660c429784aeacbc7f0522b4e197f084357a85665dc77"
LOCK = "a3286631c88d28d6a2afa7330f35fcacc03c3629ba09e109e5fc82b6d0b8a74f"
RESULTS = "875bc5415384be538d797de9bda4dfa467ace24b053d0262c0a60c9f0f1154da"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=R2)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for name, checksum in (("manifest", MANIFEST), ("selection", LOCK), ("results", RESULTS)):
        if sha256((args.out / f"{name}.json").read_bytes()).hexdigest() != checksum:
            raise ValueError(f"unexpected R2 {name}")
    inputs = json.loads((args.out / "manifest.json").read_text())["inputs"]
    with TemporaryDirectory(prefix="deciprobe-r2-") as tmp:
        for name, expected in inputs["sha256"].items():
            if sha256(Path(name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"changed original input or source: {name}")
            dst = Path(tmp) / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, dst)
        wa = Path("runs/main4/workload-a-v1")
        for name in ("snapshot", "eval_labels"):
            (Path(tmp) / wa / name).symlink_to((wa / name).resolve(), target_is_directory=True)
        cmd = [sys.executable, "-E", "-B"]
        if args.check_only:
            cmd += [
                "-c",
                (
                    "from experiments.v3_slice2 import check_lock, identity, Path\n"
                    "import sys\ncheck_lock(Path(sys.argv[1]), identity())\n"
                    "print('Slice 2 R2 lock verified')"
                ),
                str(args.out.resolve()),
            ]
        else:
            cmd += [
                "-m",
                "experiments.v3_slice2",
                "verify",
                "--out",
                str(args.out.resolve()),
                "--jobs",
                str(args.jobs),
            ]
        subprocess.run(cmd, cwd=tmp, check=True)


if __name__ == "__main__":
    main()
