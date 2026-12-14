"""Main 3 runtime inputs, including the frozen hashes of individual snapshot files."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def fingerprint(cfg: dict[str, Any], *modules: str) -> dict[str, str]:
    files = [
        Path("experiments/main3") / f"{name}.py" for name in ("provenance", "priors", *modules)
    ]
    for directory in ("system", "eval"):
        files.extend(Path(directory).rglob("*.py"))
    source = hashlib.sha256()
    for path in sorted(files):
        source.update(path.as_posix().encode() + b"\0")
        source.update(hashlib.sha256(path.read_bytes()).digest())
    snapshot = Path(cfg["inputs"]["snapshot"]) / "manifest.json"
    return {
        "source_sha256": source.hexdigest(),
        "config_sha256": hashlib.sha256(
            Path("experiments/main3/development.yaml").read_bytes()
        ).hexdigest(),
        "settings_sha256": digest(cfg),
        "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
    }


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def git_commit() -> str | None:
    # Standalone exports must never inherit the commit of a parent checkout.
    if not Path(".git").exists():
        return None
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
