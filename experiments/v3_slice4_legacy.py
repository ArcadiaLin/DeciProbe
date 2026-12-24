"""Replay the Slice 3 lock against its original Python file set after extending V3."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

R1 = Path("runs/v3-slice3-20261225-r1")
MANIFEST = "09518c3fd546208889a9777c164752b5604fb9e97800795b2a409f3201562699"
LOCK = "084a33d8afba43e5caf2bfab2a8bcc348ab29900688c9e80ca1ee0a952d93f7d"
RESULTS = "6b9a4158a78cedff299c2835d318b0b74d6380cfac0992cc084d8843aa0b662e"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=R1)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for name, checksum in (("manifest", MANIFEST), ("selection", LOCK), ("results", RESULTS)):
        if sha256((args.out / f"{name}.json").read_bytes()).hexdigest() != checksum:
            raise ValueError(f"unexpected R1 {name}")
    inputs = json.loads((args.out / "manifest.json").read_text())["inputs"]
    with TemporaryDirectory(prefix="deciprobe-r1-") as tmp:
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
                    "from experiments.v3_slice3 import check_lock, identity, Path\n"
                    "import sys\ncheck_lock(Path(sys.argv[1]), identity())\n"
                    "print('Slice 3 R1 lock verified')"
                ),
                str(args.out.resolve()),
            ]
        else:
            cmd += [
                "-m",
                "experiments.v3_slice3",
                "verify",
                "--out",
                str(args.out.resolve()),
                "--jobs",
                str(args.jobs),
            ]
        subprocess.run(cmd, cwd=tmp, check=True)


if __name__ == "__main__":
    main()
