"""Compare synthetic CPU runs with the committed output blocks. No project imports."""

import argparse
import difflib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sections(path, tag):
    return re.findall(
        rf"^```{tag}\n(.*?)^```$", path.read_text(encoding="utf-8"), re.DOTALL | re.MULTILINE
    )


def check(label, cwd, args, expected):
    result = subprocess.run(
        [sys.executable, "-B", "-E", *args],
        capture_output=True,
        check=False,
        cwd=cwd,
        text=True,
        encoding="utf-8",
    )
    if result.returncode or result.stderr:
        raise SystemExit(f"{label} failed\n{result.stdout}{result.stderr}")
    if result.stdout != expected:
        delta = difflib.unified_diff(
            expected.splitlines(True), result.stdout.splitlines(True), "documented", label
        )
        raise SystemExit("".join(delta))
    print(label, "OK", len(expected.splitlines()), "lines", flush=True)
    return 1


def legacy():
    base = HERE.parent
    n = 0
    for code, name in zip(
        sections(base / "round1-checks.md", "python"), ("t32", "joint", "transfer"), strict=True
    ):
        expected = (base / f"verification-{name}.log").read_text()
        if name != "transfer":
            expected = sys.version + "\n" + expected.split("\n", 1)[1]
        n += check(f"round1/{name}", base, ("-c", code), expected)
    second = base / "round2"
    for name in ("checks", "audit", "feedback-checks", "rank-checks"):
        path = second / f"{name}.md"
        for j, (code, expected) in enumerate(
            zip(sections(path, "python"), sections(path, "text"), strict=True)
        ):
            expected = expected.replace("3.13.5", sys.version.split()[0], 1)
            n += check(f"round2/{name}.{j + 1}", second, ("-c", code), expected)
    third = base / "round3"
    for k, name in enumerate(("multi", "identify", "resources", "accept", "blind", "moments")):
        doc = name if k < 3 else "checks"
        expected = sections(third / f"{doc}.md", "text")[-1 if k < 3 else k - 3]
        if name == "multi":
            expected = expected.replace("Python 3.13.5\n", f"Python {sys.version.split()[0]}\n", 1)
        n += check("round3/" + name, third, (f"{name}.py",), expected)
    return n


def current():
    n = 0
    for name in ("inheritance", "applicability", "optimizer"):
        doc = HERE / f"{name}.md"
        expected = "" if name == "inheritance" else sections(doc, "text")[0]
        n += check(name + " example", HERE, ("-c", sections(doc, "python")[0]), expected)
    output = sections(HERE / "optimizer.md", "text")[1]
    n += check("optimizer", HERE, ("optimizer.py",), "".join(output.splitlines(True)[:-2]))
    suites = (
        ("physical_check", "language", 0),
        ("dominance",),
        ("blocks",),
        ("robust",),
        ("search_check", "optimization", 0),
        ("decide_check", "optimization", 1),
        ("certification",),
        ("transfer",),
        ("pure",),
        ("vertical",),
        ("activation",),
        ("omissions",),
        ("cases", "pipeline", 0),
        ("mesh",),
        ("mesh_check", "mesh", 1),
        ("interior",),
        ("cross_check", "interior", 1),
        ("common",),
        ("pilot",),
        ("sample_game",),
        ("clean_risk",),
        ("portfolio",),
        ("mosaic_demo", "mosaic", 0),
        ("mosaic_check", "mosaic", 1),
        ("mosaic_multi_check", "mosaic-pure", 0),
        ("catalogue",),
        ("review",),
        ("review_check", "review", 1),
        ("pooled",),
        ("factor",),
        ("compile_check", "compiler", 0),
        ("hull",),
        ("optimizer_check", "optimizer", 1),
        ("moments_needed", "moments-needed", 0),
        ("moment_check", "moment-check", 0),
        ("decision_rank", "decision-rank", 0),
        ("rank_check", "rank-check", 0),
    )
    for name, *options in suites:
        doc, i = options or (name, 0)
        expected = sections(HERE / f"{doc}.md", "text")[i]
        args = (
            ("-c", "from interior import cross_check; cross_check()")
            if name == "cross_check"
            else (f"{name}.py",)
        )
        n += check(name, HERE, args, expected)
    notes = (HERE / "vertical.md").read_text(encoding="utf-8")
    for fn, expected in (
        ("cross_check", "T73 comparisons 30"),
        ("stress", "stress 1033 deployed optimal 1014"),
    ):
        if expected not in notes:
            raise SystemExit(f"vertical.{fn} expected output missing from vertical.md")
        args = ("-c", f"from vertical import {fn}; {fn}()")
        n += check("vertical." + fn, HERE, args, expected + "\n")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--all", action="store_true", help="include the standalone suites from rounds 1-3"
    )
    group.add_argument(
        "--legacy-only", action="store_true", help="only the standalone suites from rounds 1-3"
    )
    args = parser.parse_args()
    print("Python", sys.version.split()[0], flush=True)
    n = 0
    if args.all or args.legacy_only:
        n += legacy()
    if not args.legacy_only:
        n += current()
    print(n, "isolated CPU checks matched")


if __name__ == "__main__":
    main()
