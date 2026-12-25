"""Recover a detached, offline research tree. Never overwrite a checkout or run a study."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "920b145f25f22a801b1fe35970fca79a9ddff789"
CODE = "03fe46d4e6d9f28097b610bda288218b7dd08d28"
NOTES = "3a9f7d9480765f32f398300cb23e5b027599c28c"


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def verify(path: Path, digest: str) -> None:
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path}")


def restore(destination: Path) -> None:
    for revision in (BASE, CODE, NOTES):
        git(ROOT, "cat-file", "-e", f"{revision}^{{commit}}")
    destination.mkdir(parents=True, exist_ok=False)
    git(
        ROOT,
        "clone",
        "-q",
        "--no-hardlinks",
        "--no-checkout",
        "--config",
        "core.autocrlf=false",
        "--",
        str(ROOT),
        str(destination),
    )
    git(destination, "checkout", "-q", "--detach", BASE)
    # The experiments included uncommitted modules. Their locks pin both the base
    # commit and the actual bytes. Preserve that distinction in the new copy.
    git(destination, "restore", f"--source={CODE}", "--worktree", "--", ".")
    revision = git(destination, "rev-parse", "HEAD")
    sources = json.loads((ROOT / "archive/sources.json").read_bytes())
    for study, record in sources.items():
        if revision != record["base"]:
            raise ValueError(f"{study} requires {record['base']}")
        for name, digest in record["code"].items():
            verify(destination / name, digest)
        print(f"{study} · {len(record['code'])} source hashes verified")

    git(destination, "restore", f"--source={NOTES}", "--worktree", "--", "archive/notes")
    notes = destination / "tmps"
    (destination / "archive/notes").rename(notes)
    (destination / "archive").rmdir()
    checks = git(destination, "show", f"{NOTES}:archive/notes.sha256").splitlines()
    expected = {}
    for line in checks:
        digest, name = line.split("  ", 1)
        verify(notes / name, digest)
        expected[name] = digest
    if set(expected) != {p.relative_to(notes).as_posix() for p in notes.rglob("*") if p.is_file()}:
        raise ValueError("Unexpected research files")
    print(f"Research archive · {len(checks)} files verified")
    print(f"Detached copy at {destination} with intentional local changes. No run data or secrets.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for the detached copy")
    args = parser.parse_args()
    try:
        restore(args.destination.absolute())
    except FileExistsError as exc:
        parser.error(f"Choose a new path. Already exists: {exc.filename}")
    except subprocess.CalledProcessError as exc:
        parser.error(f"Git failed. Use a full clone containing the archive commits. {exc}")


if __name__ == "__main__":
    main()
