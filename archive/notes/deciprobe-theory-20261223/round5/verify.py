"""Reproduce the round 5 CPU checks without models, real rows, or formal experiments."""

import argparse
import difflib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def transcript(doc, number=0, lines=None):
    src = (HERE / (doc + ".md")).read_text(encoding="utf-8")
    blocks = re.findall(r"^```text\n(.*?)^```$", src, re.DOTALL | re.MULTILINE)
    value = blocks[number]
    return value if lines is None else "".join(value.splitlines(keepends=True)[lines])


def run(label, args, expected):
    command = (sys.executable, "-B", "-E", *args)
    proc = subprocess.run(
        command, cwd=HERE, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if proc.returncode or proc.stderr:
        raise SystemExit(f"{label} failed\n{proc.stdout}{proc.stderr}")
    if proc.stdout != expected:
        shown = difflib.unified_diff(
            expected.splitlines(True), proc.stdout.splitlines(True), "documented", label
        )
        raise SystemExit("".join(shown))
    print(label, "OK", len(expected.splitlines()), "lines", flush=True)


def suites(project):
    check = "acceptance."
    opt = "05-optimizer/"
    accept = "acceptance/"
    yield check + "quota_gate", accept + "README"
    yield check + "plans_check", "02-plans/programs"
    yield check + "refusals", "02-plans/programs", 1
    yield "03-uncertainty/stats_check.py", "03-uncertainty/evidence"
    yield check + "select_check", opt + "prefixes", 0, slice(8)
    yield check + "gates_check", opt + "prefixes", 0, slice(8, None)
    yield "engine.scaling_check", opt + "scaling"
    yield "engine.scaling_bridge_check", opt + "scaling", 1
    yield "engine.exchange_check", opt + "exchange"
    yield "engine.uniform_check", opt + "uniform"
    yield check + "counted_check", accept + "counted"
    yield check + "price_check", opt + "reference"
    yield "engine.portable_check", "06-runtime/portable"
    yield "engine.issuance_check", opt + "issuance"
    yield "engine.projected_check", "06-runtime/projected"
    yield check + "workflow_check", opt + "workflow"
    yield check + "wire_check", "run"
    yield check + "integration_audit", accept + "integration-audit", 1
    yield "engine.ancillary_check", "04-applicability/ancillary"
    yield "engine.blindfold_check", opt + "blindfold"
    yield "engine.coverage_game_check", opt + "coverage-game"
    yield "engine.multi_quota_check", opt + "multi-quota"
    yield check + "direct_check", accept + "README", 1
    yield "engine.stages_check", opt + "stages"
    yield "engine.quoted_check", "04-applicability/quoted"
    yield check + "serial_check", opt + "assembly"
    yield "engine.wide_quota_check", opt + "wide-quota"
    yield check + "wide_check", accept + "README", 2
    yield check + "receipts_check", accept + "receipts"
    yield check + "count_game_check", opt + "count-game"
    yield check + "product_oracle", opt + "linked"
    yield check + "linked_check", opt + "linked", 1
    yield "engine.sample_bounds_check", "03-uncertainty/sample-bounds"
    yield "engine.tiling_check", opt + "tiling"
    yield check + "certified_check", opt + "certified"
    yield check + "trigger_check", "04-applicability/trigger"
    yield check + "coordinates_check", "03-uncertainty/coordinates"
    yield check + "dependency_check", accept + "handoff"
    yield check + "settlement_check", accept + "handoff", 1
    yield check + "handoff_check", accept + "handoff", 2
    yield check + "cohort_oracle", "03-uncertainty/cohorts"
    yield check + "cohorts_check", "03-uncertainty/cohorts", 1
    yield check + "stream_check", "06-runtime/static"
    yield check + "stream_scale", "06-runtime/static", 1
    yield check + "interruption_check", accept + "handoff", 3
    yield check + "advice_oracle", "04-applicability/advice"
    yield check + "advice_check", "04-applicability/advice", 1
    yield check + "menu_counterexamples", "04-applicability/menu-regret"
    yield check + "menu_session", "04-applicability/menu-regret", 1
    yield check + "menu_oracle", opt + "padding"
    yield check + "menu_check", opt + "padding", 1
    yield check + "mixed_tree", opt + "mixed-game"
    yield check + "mixed_check", opt + "mixed-game", 1
    yield check + "replan_limit", "06-runtime/replan-limit"
    yield check + "pinned_check", "01-contract/pinned"
    yield check + "inspection_check", opt + "inspection"
    yield check + "export_check", "03-uncertainty/export"
    yield check + "round_trip", "acceptance/handoff", 4
    if project:
        yield accept + "v2_parity.py", accept + "v2-parity"
        yield accept + "v2_policy.py", accept + "v2-policy"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="include the isolated checks from rounds 1 to 4"
    )
    parser.add_argument(
        "--project",
        action="store_true",
        help="also require PyArrow and test V2 on synthetic data in the parent checkout",
    )
    args = parser.parse_args()
    print("Python", sys.version.split()[0], flush=True)
    if args.project:
        if not (HERE.parents[2] / "system/v2").is_dir():
            raise SystemExit("--project needs the parent DeciProbe checkout")
        run("PyArrow available", ("-c", "import pyarrow.dataset, pyarrow.parquet"), "")
    n = 0
    for name, *location in suites(args.project):
        cmd = [name] if name.endswith(".py") else ["-m", name]
        if name == "acceptance.integration_audit":
            cmd.append("--strict")
        run(name, cmd, transcript(*location))
        n += 1
    print(n, "isolated round 5 CPU checks matched", flush=True)
    if args.all:
        ref = HERE.parent / "round4"
        subprocess.run([sys.executable, "-B", "-E", "verify.py", "--all"], cwd=ref, check=True)


if __name__ == "__main__":
    main()
