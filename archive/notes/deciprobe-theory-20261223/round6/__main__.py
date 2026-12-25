"""Run as python -B -m round6 from the project root with the theory directory on PYTHONPATH."""

import argparse
import json
import sys

from .contracts.config import wire
from .examples import costly_case, presets, switch_case
from .host import query, verify_document
from .optimizer.portfolio import compare
from .statistics.surface import surface


def _record(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate JSON key {k!r}")
        result[k] = v
    return result


def _reject(value):
    raise ValueError(f"unsupported JSON scalar {value}")


def _read():
    doc = json.load(sys.stdin, object_pairs_hook=_record, parse_constant=_reject)
    if type(doc) is not dict:
        raise TypeError("expected a JSON object on standard input")
    return doc


def main():
    parser = argparse.ArgumentParser(
        prog="python -m round6",
        description="CPU physical query prototype, synthetic or tiny authorized cal projections",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser(
        "plan", help="read one query from stdin and reserve the first wave without dispatch"
    )
    run = actions.add_parser(
        "run", help="read one query from stdin, run one strategy and check its trace"
    )
    actions.add_parser(
        "check", help="check a round6 run --trace JSON document from stdin without re-execution"
    )
    demo = actions.add_parser("demo", help="inspect or run one synthetic example")
    demo.add_argument("name", choices=(*presets(), "information", "costly"))
    mode = demo.add_mutually_exclusive_group()
    mode.add_argument("--input", action="store_true", help="emit the JSON request for plan or run")
    mode.add_argument("--plan", action="store_true", help="do not dispatch")
    for command in (plan, run, demo):
        command.add_argument("--detail", action="store_true", help="retain menu and trace details")
    for command in (run, demo):
        command.add_argument(
            "--trace", action="store_true", help="attach independently checkable native execution"
        )
    s = actions.add_parser(
        "surface",
        help="one conditional break-even analysis using the frozen calibration and tariff only",
    )
    s.add_argument("--task", required=True)
    for k in ("width", "tokens"):
        s.add_argument("--" + k, type=int, required=True)
    s.add_argument("--price", required=True, type=float)
    for name, default in (("A", 2.0), ("F", 1.0), ("pi", None), ("mu", 0.0), ("frozen", None)):
        s.add_argument("--" + name, default=default, type=float)
    s.add_argument("--prevalence", type=float, nargs=2)
    s.add_argument("--low")
    actions.add_parser(
        "support", help="inspect 27 frozen calibration summaries without reading any response"
    )
    args = parser.parse_args()
    action = args.action
    if action == "support":
        from .statistics.support import inventory

        return inventory()
    if action == "surface":
        return surface(**{k: v for k, v in vars(args).items() if k != "action"})
    if action == "check":
        return verify_document(_read())
    execute = action == "run"
    if action == "demo":
        if args.name in ("information", "costly"):
            if args.input or args.trace or args.plan or args.detail:
                raise ValueError("these two examples show only complete model comparisons")
            x = (
                compare(*switch_case(), adapt=("p1t1", "p1t2"))
                if args.name == "information"
                else compare(*costly_case(), mode="worst")
            )
            return x.to_dict()
        doc = presets()[args.name]
        if args.input:
            return doc
        execute = not args.plan
    else:
        doc = _read()
    if args.detail:
        doc.setdefault("controls", {})["detail"] = True
    return query(doc, execute=execute, detail=args.detail, trace=getattr(args, "trace", False))


if __name__ == "__main__":
    try:
        print(json.dumps(wire(main()), allow_nan=False, ensure_ascii=False, indent=2))
    except (
        ValueError,
        TypeError,
        KeyError,
        PermissionError,
        FileNotFoundError,
        ZeroDivisionError,
    ) as exc:
        print(
            json.dumps({"error": type(exc).__name__, "reason": str(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        raise SystemExit(2) from None
