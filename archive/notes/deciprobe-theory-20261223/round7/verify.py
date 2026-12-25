"""R7 checks. Standard-library synthetic proofs and local aggregates by default.

Use --main4 only from a trusted project with the pinned, immutable cal bundle.
The optional checks do not contact inference services.
"""

import argparse
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
THEORY = HERE.parent
SCRIPTS = ("complexity", "statistics", "baseline", "control", "guarantees")
MODULES = (
    "prices.verify",
    "closure.verify",
    "individual.verify",
    "grounding.explorer",
    "grounding.contrast",
)


def docs():
    missing = []
    checked = 0
    files = sorted(HERE.rglob("*.md"))
    for page in files:
        data = page.read_text(encoding="utf-8")
        if data.count("$$") % 2 or data.count("```") % 2:
            raise ValueError(f"unbalanced display or fence in {page}")
        columns = 0
        for lineno, line in enumerate(data.splitlines(), 1):
            if not line.startswith("|"):
                columns = 0
                continue
            width = len(re.findall(r"(?<!\\)\|", line))
            if columns and width != columns:
                raise ValueError(f"table column count changed in {page}:{lineno}")
            columns = width
        for link in re.findall(r"\]\(([^)\n]+)\)", data):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = link.split("#", 1)[0]
            path = (page.parent / target).resolve()
            if not path.is_relative_to(THEORY.parent) or not path.is_file():
                missing.append((str(page.relative_to(HERE)), target))
                continue
            checked += 1
    if missing:
        raise ValueError(f"unresolved local links {missing}")
    index = (HERE / "README.md").read_text()
    expected = set(range(143, 170))
    labels = re.findall(r"^\| T(\d+) [|]", index, re.MULTILINE)
    if len(labels) != len(expected) or set(map(int, labels)) != expected:
        raise ValueError("expected one index row for each of T143..T169")
    mechanisms = (HERE / "mechanisms.md").read_text(encoding="utf-8")
    entries = re.findall(r"^\| (\d{2})(?:　| \|)", mechanisms, re.MULTILINE)
    if list(map(int, entries)) != list(range(1, 16)) * 2:
        raise ValueError("expected two matching tables of mechanisms 01..15")
    print(
        f"local links {checked}, documents {len(files)}, theorem entries {len(labels)}, "
        f"mechanisms {len(entries) // 2}",
        flush=True,
    )


def launch(name, args, cwd, verbose, *, project=None, limit=240):
    paths = [str(THEORY)]
    if project is not None:
        paths.append(str(project))
    env = dict(
        os.environ,
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(paths),
    )
    child = subprocess.run(
        [sys.executable, "-B", *args],
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        timeout=limit,
    )
    if child.returncode or child.stderr:
        sys.stderr.buffer.write(child.stdout + child.stderr)
        raise RuntimeError(f"{name} failed or emitted diagnostics (exit {child.returncode})")
    output = child.stdout.decode("utf-8").replace("\r\n", "\n")
    if not output.strip():
        raise RuntimeError(f"{name} produced no audit output")
    print(
        f"{name:24} {len(output.splitlines()):3d} lines  {sha256(output.encode()).hexdigest()}",
        flush=True,
    )
    if verbose:
        print(output, end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main4",
        action="store_true",
        help="recompute bounded development tables using the local cal package",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=THEORY.parents[1],
        help="location of the matching DeciProbe main checkout",
    )
    parser.add_argument(
        "--node", action="store_true", help="verify optional HTML arithmetic in local Node.js"
    )
    parser.add_argument("--verbose", action="store_true")
    opt = parser.parse_args()
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    docs()
    for part in SCRIPTS:
        launch(part, ["verify.py"], HERE / part, opt.verbose)
    modules = MODULES + (("grounding.check_page",) if opt.node else ())
    for part in modules:
        launch(part, ["-m", "round7." + part], THEORY, opt.verbose)
    if opt.main4:
        root = opt.project_root.resolve()
        if not (root / "runs/main4/portable-a-v1/bundle/SHA256SUMS").is_file():
            raise FileNotFoundError("missing local Main4 bundle")
        for part in ("grounding.verify", "prices.curves"):
            launch(part, ["-m", "round7." + part], THEORY, opt.verbose, project=root, limit=600)
    print(
        "PASS",
        len(SCRIPTS) + len(modules) + 2 * opt.main4,
        "checks. Main4",
        ("verified" if opt.main4 else "not requested"),
    )


if __name__ == "__main__":
    main()
