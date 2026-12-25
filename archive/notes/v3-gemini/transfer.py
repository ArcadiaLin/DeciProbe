"""After freeze, locate changes in the actual returned items. No refitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scoring
from aggregate import data, dump
from frames import CELLS, FULL, check, frame
from freeze_outputs import outputs
from scoring import multiplier, nested
from signals import raw_table
from spec import TASKS


def paired(f, ys, sets, groups, cell, m, p, b, q):
    lhs = groups[cell, p]
    rhs = groups[cell, q]
    check(len(lhs) == len(rhs), "paired")
    fp = CELLS[cell][0]
    gains = (2 + fp) * ys - fp
    counts = []
    for j, k in zip(lhs, rhs, strict=True):
        a = sets[m][j]
        z = sets[b][k]
        check(f.rows[j]["seed"] == f.rows[k]["seed"], "different seed")
        plus = np.setdiff1d(z, a, assume_unique=True)
        minus = np.setdiff1d(a, z, assume_unique=True)
        up = int((gains[plus] > 0).sum())
        down = int((gains[minus] > 0).sum())
        plus_fp = len(plus) - up
        minus_fp = len(minus) - down
        good = 2 * up + fp * minus_fp
        harm = 2 * down + fp * plus_fp
        check(good - harm == gains[z].sum() - gains[a].sum(), "change")
        counts.append(
            [
                up,
                plus_fp,
                down,
                minus_fp,
                good,
                harm,
                int(len(plus) + len(minus) > 0),
                int(len(a) == len(z) == f.rows[j]["k"]),
                int(len(a) == len(z) == f.rows[j]["k"] and good + harm > 0),
            ]
        )
    values = np.array(counts).mean(axis=0)
    values[4:6] *= multiplier(f, cell)
    return dict(
        zip(
            (
                "add_tp",
                "add_fp",
                "drop_tp",
                "drop_fp",
                "gain",
                "harm",
                "any_change",
                "both_full",
                "full_changed",
            ),
            values,
            strict=True,
        )
    )


def contrasts():
    x = data("change")
    primary = x[
        (x.track == "matched") & x.target.isin(["G1H.256", "G2H.256", "G1S.256", "G2S.256"])
    ]
    rows = []
    for task in TASKS:
        f = frame(task, "test")
        y, _ = scoring.labels(f, raw_table(f))
        groups = nested(f)
        sets = outputs(f)
        for r in primary[primary.task == task].itertuples(index=False):
            cm, tm = r.baseline, r.target
            for path, p, q in [("route", r.p0, r.p1), ("fixed", r.p0, r.p0)] + [
                (p, p, p) for p in FULL
            ]:
                info = paired(f, y, sets, groups, r.cell, cm, p, tm, q)
                net = info["gain"] - info["harm"]
                if path in ("fixed", "route"):
                    delta = r.delta if path == "route" else r.fixed
                    check(
                        abs(delta - net) < 1e-8,
                        "item identity",
                        task,
                        r.cell,
                        cm,
                        tm,
                        path,
                        delta,
                        net,
                    )
                rows.append(
                    {
                        "source": r.source,
                        "task": task,
                        "cell": r.cell,
                        "target": tm,
                        "path": path,
                        "p0": p,
                        "p1": q,
                        **info,
                        "net": net,
                    }
                )
    return pd.DataFrame(rows)


def main():
    table = contrasts()
    dump(table, "transfer")
    tier = data("calibration")
    output = []
    for m, x in tier[tier["map"].isin(["G1H.256", "G2H.256", "G1S.256", "G2S.256"])].groupby("map"):
        base = "9" + m[2:]
        b = tier[tier["map"] == base]
        df = x.merge(b, on=["source", "task", "tier"], validate="one_to_one", suffixes=("", "_0"))
        df["brier_reduction"] = df.brier_0 - df.brier
        output.append(df)
    dump(pd.concat(output), "brier")
    print("Verified closure of", len(table), "return-set contrasts")


if __name__ == "__main__":
    main()
