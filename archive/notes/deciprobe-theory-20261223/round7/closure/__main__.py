"""Compile a T167 synthetic contract. This command cannot contact a model."""

from argparse import ArgumentParser, ArgumentTypeError
from fractions import Fraction as Q
from json import dumps

from .case import compile_query


def rational(value):
    try:
        return Q(value)
    except (ValueError, ZeroDivisionError) as e:
        raise ArgumentTypeError("expected a rational number") from e


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(4, 5), required=True)
    parser.add_argument("--limit", type=int, choices=(1, 2), required=True)
    parser.add_argument(
        "--risk",
        choices=("equal", "worst"),
        required=True,
        help="equal prior or worst of both orientations",
    )
    parser.add_argument(
        "--reliability",
        type=rational,
        required=True,
        help="fixed symmetric accuracy between 1/2 and 1",
    )
    parser.add_argument(
        "--private-coins",
        action="store_true",
        required=True,
        help="allow independent randomization",
    )
    parser.add_argument(
        "--floor", type=rational, help="minimize expected cost subject to an expected hit floor"
    )
    args = parser.parse_args()
    try:
        result = compile_query(args.budget, args.limit, args.reliability, floor=args.floor)
    except ValueError as e:
        parser.error(str(e))
    report = {
        "scope": "T167 synthetic two-orientation Join only",
        "contract": vars(args),
        "objective": "max_hits_then_min_cost" if args.floor is None else "min_cost",
        "status": "INFEASIBLE_IN_T167" if result is None else "OPTIMAL_IN_T167",
    }
    if result is not None:
        report["expected_hits"] = result.value
        report["expected_fee"] = result.cost
        report["max_path_fee"] = max(rule.cap for _, rule in result.mix)
        report["program"] = [
            {
                "weight": p,
                "first": "S0(0,0)" if x.first else "stop",
                "miss": "S0(1,1)" if x.after_miss else "stop",
                "hit": {
                    "done": "stop",
                    "blind": "fair side then S0",
                    "pilot": "buy direction then S0",
                }[x.after_hit],
            }
            for p, x in result.mix
        ]
    print(dumps(report, default=str, indent=2))


if __name__ == "__main__":
    main()
