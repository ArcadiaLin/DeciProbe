"""Insert only task-level signed differences into the local comparison."""

import csv
import json
from collections import defaultdict

from frames import CELLS, check
from spec import HERE, TASKS

DEST = HERE / "gemini-local-effect.html"


def main():
    groups = defaultdict(list)
    with (HERE / "data" / "change.csv").open() as f:
        for row in csv.DictReader(f):
            if row["track"] not in ("matched", "catalog") or row["target"] not in (
                "G1H.256",
                "G1S.256",
                "G2H.256",
                "G2S.256",
            ):
                continue
            key = "/".join([row["track"], row["cell"], row["target"].split(".")[0]])
            net = float(row["delta"])
            fixed = float(row["fixed"])
            check(
                abs(net - fixed - float(row["reference"]) - float(row["replan"])) < 1e-7,
                "decomposition",
            )
            groups[key].append([row["task"], round(net, 9), round(fixed, 9), row["p0"], row["p1"]])
    check(len(groups) == 2 * 4 * len(CELLS), "missing comparison")
    for items in groups.values():
        check(len(items) == len(TASKS) and {r[0] for r in items} == set(TASKS), "bad chart")
    data = json.dumps(
        groups, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    check("<" not in data, "markup in table")
    template = (HERE / "comparison-template.html").read_text()
    marker = '{"PENDING":[]}'
    check(template.count(marker) == 1, "missing data token")
    DEST.write_text(template.replace(marker, data))
    print(DEST, len(groups), DEST.stat().st_size)


if __name__ == "__main__":
    main()
