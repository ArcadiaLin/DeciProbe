"""Recompute diagnostic tables in a fresh directory. Run from the repository root."""

import argparse
import platform
from importlib.metadata import version
from pathlib import Path

import library
import models
import routing
import traces
from library import A, C, R, digest, read, sha

from experiments.v3_unified.common import save


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    library.main(out)
    routing.inspect(out)
    traces.inspect(out)
    models.inspect(out, out)
    signatures = {
        "source": {p.name: sha(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
        "tables": {p.name: sha(p) for p in sorted(out.glob("*.csv"))},
        "artifacts": {
            str(p): sha(p)
            for p in (
                A / "manifest.json",
                C / "manifest.json",
                C / "test.lock.json",
                R / "report.json",
                models.M / "cal.lock.json",
                models.M / "test.lock.json",
            )
        },
        "C": digest(read(C / "manifest.json")),
        "versions": {
            "python": platform.python_version(),
            **{k: version(k) for k in ("numpy", "scipy", "pyarrow")},
        },
    }
    save(out / "checksums.json", signatures)
    print(f"Complete at {out} with {len(signatures['tables'])} tables.")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out", type=Path, required=True)
    main(arg.parse_args().out)
