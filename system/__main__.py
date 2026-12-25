"""Run the synthetic examples from the project root with python -m system."""

import argparse
import json

from system.reference.model import NS
from system.reference.programs import quote
from system.reference.session import Session, verify

from .reference import examples


def demonstrate(family: str, label: str, session: Session, allowance: int | None = None) -> dict:
    start = session.snapshot()
    task = start.task
    if not task.full and task.query.limit != 0:
        session.advance()
    before = session.snapshot().history
    report = session.plan(allowance)
    session.commit(report)
    frozen = session.finish()
    verify(frozen)
    h = frozen.history

    def next_action(plan):
        order = quote(task, before, plan)
        return "stop" if order.stop else order.key

    options = []
    for option in report.options:
        values = {}
        for name, value, incumbent in zip(
            report.laws, option.values, report.options[0].values, strict=True
        ):
            delta = None
            if value is not None and incumbent is not None:
                change = value.score(task) - incumbent.score(task)
                delta = float(change / NS if task.full else change)
            values[name] = (
                None
                if value is None
                else {
                    "expected_gain": float(value.gain),
                    "expected_remaining_gpu_s": float(value.cost_ns / NS),
                    "objective_delta": delta,
                    "reference_gap": None
                    if value.reference_gap is None
                    else float(value.reference_gap),
                }
            )
        options.append(
            {
                "program": option.program.name,
                "request": option.order.key or "stop",
                "selected": option.program == report.selected,
                "nominal": option.program == report.nominal,
                "reserve_ns": option.order.reserve_ns,
                "estimates": values,
                "issues": option.issues,
                "protection": option.protection,
            }
        )
    return {
        "family": family,
        "case": label,
        "objective": "min_cost" if task.full else "max_gain",
        "coverage": task.coverage,
        "reference_only": task.reference_only,
        "limit": task.query.limit,
        "fp_loss": task.query.F,
        "risk": task.risk,
        "cap_ns": task.cap,
        "already_paid_ns": before.spent,
        "options": options,
        "omitted": report.omitted,
        "nominal": next_action(report.nominal),
        "protected": next_action(report.protected),
        "selected": next_action(report.selected),
        "program": report.selected.name,
        "reason": report.reason,
        "trace": [
            {
                "request": r.observation.key,
                "probabilities": r.observation.probabilities,
                "branch": r.branch,
                "reserved_ns": r.reserved_ns,
                "charged_ns": r.charged_ns,
            }
            for r in h.receipts
        ],
        "spent_ns": h.spent,
        "returned": frozen.returned,
        "stop": h.stop,
        "unfulfilled": h.unfulfilled,
        "trace_verified": True,
    }


def scenarios(args):
    if args.case == "choice":
        yield (
            args.case,
            "choice",
            examples.choice(loss=args.loss, limit=args.limit, reference_only=args.reference_only),
        )
    elif args.case == "feedback":
        yield (
            args.case,
            "feedback",
            examples.feedback(protect=args.protect, limit=args.limit, x=int(not args.miss)),
        )
    elif args.case == "coverage":
        yield (
            args.case,
            "coverage",
            examples.coverage(budget=args.budget, direct_only=args.direct, opened=args.open),
        )
    else:
        yield "choice", "balanced", examples.choice()
        yield "choice", "high FP loss", examples.choice(loss=5)
        yield "choice", "reference only", examples.choice(reference_only=True)
        yield "choice", "two slots", examples.choice(limit=2)
        yield "feedback", "first hit", examples.feedback()
        yield "feedback", "protected hit", examples.feedback(protect=True)
        yield "feedback", "first miss", examples.feedback(x=0)
        yield "feedback", "quota filled", examples.feedback(limit=1)
        yield "coverage", "cap 8", examples.coverage(budget=8)
        yield "coverage", "cap 10, closed", examples.coverage()
        yield "coverage", "cap 10, open", examples.coverage(opened=True)
        yield "coverage", "direct required", examples.coverage(direct_only=True)


def display(rows):
    print("DeciProbe | synthetic CPU replay | fixed GPU-second prices")
    print("Case              Nominal  Protected  Chosen   Spent  Reason")
    for row in rows:
        print(
            f"{row['case']:<18}{row['nominal']:<9}{row['protected']:<11}"
            f"{row['selected']:<9}{row['spent_ns'] / NS:>4g}  {row['reason']}"
        )
    if len(rows) > 1:
        print("\nRun choice, feedback or coverage individually to inspect estimates and receipts.")
        return
    row = rows[0]
    print(
        f"\n{row['objective']} | {row['risk']} | already paid {row['already_paid_ns'] / NS:g}"
        f" of {row['cap_ns'] / NS:g} GPU-s | {row['omitted']} alternatives omitted"
    )
    print("Estimates at the paid prefix (incumbent first)")
    for option in row["options"]:
        print(
            f"  {option['program']} -> {option['request']}  reserve {option['reserve_ns'] / NS:g}"
        )
        for law, v in option["estimates"].items():
            if v is not None:
                print(
                    f"    {law:<12} gain {v['expected_gain']:.3f}  "
                    f"remaining cost {v['expected_remaining_gpu_s']:.3f}"
                    + (
                        f"  vs current {v['objective_delta']:+.3f}"
                        if v["objective_delta"] is not None
                        else ""
                    )
                )
        if option["issues"]:
            print("    blocked by " + ", ".join(option["issues"]))
        if option["protection"]:
            print("    fails protection under " + ", ".join(option["protection"]))
    print("\nPaid requests")
    for r in row["trace"]:
        print(
            f"  {r['request']:<8} {r['branch']:<8} reserved {r['reserved_ns'] / NS:g}"
            f"  charged {r['charged_ns'] / NS:g}"
        )
    print(f"Frozen result {list(row['returned'])} | {row['stop']} | trace verified")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect a synthetic unified query or the finite reference examples."
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="emit the full decision records")
    output.add_argument("--html", action="store_true", help="emit a standalone interactive report")
    parser.add_argument("--allowance", type=int, help="maximum alternatives priced per decision")
    cases = parser.add_subparsers(dest="case")
    cases.add_parser("unified", help="run the optimizer with a synthetic two-candidate menu")
    choice = cases.add_parser("choice", help="scan a new item or verify the current one")
    choice.add_argument("--loss", type=float, default=1, help="false-positive loss")
    choice.add_argument("--limit", type=int, default=1)
    choice.add_argument("--reference-only", action="store_true")
    feedback = cases.add_parser("feedback", help="reuse a paid response to select the next scan")
    feedback.add_argument("--limit", type=int, default=2)
    feedback.add_argument("--protect", action="store_true", help="require no loss under both laws")
    feedback.add_argument("--miss", action="store_true", help="make the first paid result negative")
    coverage = cases.add_parser("coverage", help="compare direct coverage and an existence gate")
    coverage.add_argument("--budget", type=float, default=10, help="execution cap in GPU-seconds")
    coverage.add_argument("--direct", action="store_true", help="require an individual judgment")
    coverage.add_argument("--open", action="store_true", help="make the group response positive")
    args = parser.parse_args()
    if args.case == "unified":
        if args.html or args.allowance is not None:
            parser.error("--html and --allowance apply to the finite reference examples")
        from system.optimizer.example import example

        print(json.dumps(example(), indent=2, allow_nan=False))
        return
    try:
        rows = [demonstrate(*scenario, args.allowance) for scenario in scenarios(args)]
    except ValueError as exc:
        parser.error(str(exc))
    if args.html:
        from system.reference.report import render

        print(render(rows))
    elif args.json:
        print(json.dumps({"source": "synthetic-v1", "cases": rows}, indent=2, allow_nan=False))
    else:
        display(rows)


if __name__ == "__main__":
    main()
