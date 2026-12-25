"""Tabulations for fixed, declared contrasts. No winners are picked for deployment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from frames import check
from scoring import DATA
from signals import B64

KEYS = ["source", "task", "cell"]
CORE = ("9H.256", "9S.256", "G1H.256", "G1S.256", "G2H.256", "G2S.256")
PRESENT = ("cat", "rank", "raw", "9H.all", "9S.all", *CORE)


def data(name):
    return pd.read_csv(
        DATA / f"{name}.csv",
        keep_default_na=False,
        dtype={"tier": str, "base": str, "other": str, "teacher": str},
    )


def dump(df, name):
    check(len(df) > 0, "empty aggregate")
    df.to_csv(
        DATA / f"{name}.csv", index=False, lineterminator="\n", float_format="%.10g", mode="x"
    )


def describe(frame, metric):
    x = frame[metric]
    source = frame.groupby("source")[metric].mean()
    check(len(frame) == frame.task.nunique() == 11 and len(source) == 7, "changed domain", metric)
    loo = (source.sum() - source) / (len(source) - 1)
    win = int((x > 1e-8).sum())
    lose = int((x < -1e-8).sum())
    return {
        "mean": x.mean(),
        "median": x.median(),
        "win": win,
        "tie": len(x) - win - lose,
        "lose": lose,
        "source_mean": source.mean(),
        "source_win": int((source > 1e-8).sum()),
        "source_lose": int((source < -1e-8).sum()),
        "min_leave_one_source": loo.min(),
        "max_leave_one_source": loo.max(),
        "max": x.max(),
        "max_task": frame.loc[x.idxmax(), "task"],
        "min": x.min(),
        "min_task": frame.loc[x.idxmin(), "task"],
    }


def ordinary(change, route):
    records = []
    sample = route[route.value == "sample-" + route["map"]].set_index(["task", "cell", "map"]).u
    for (track, cell, target), rows in change.groupby(["track", "cell", "target"]):
        out = {
            "track": track,
            "cell": cell,
            "target": target,
            "baseline": rows.baseline.iloc[0],
            **describe(rows, "delta"),
        }
        for k in (
            "u0",
            "u1",
            "fixed",
            "replan",
            "reference",
            "reference_only",
            "mapping_only",
            "interaction",
            "delta_tp",
            "delta_fp",
            "delta_9",
            "delta_gpu_s",
            "g0",
            "g1",
            "base_gap",
            "target_gap",
            "representable",
            "selection",
        ):
            out[k] = rows[k].mean()
        out.update(switch=rows.switch.sum(), retier=rows.retier.sum())
        if track == "matched":
            baseline = np.array([sample[t, cell, out["baseline"]] for t in rows.task])
            out["sample_delta"] = float((rows.sample_u.to_numpy() - baseline).mean())
        records.append(out)
    return pd.DataFrame(records)


def control_summary(route):
    controls = route[
        (route["map"] == route.value)
        | (route["map"].isin(["cat", "rank", "raw"]) & (route.value == "9H.all"))
    ].copy()
    controls["gap_to_upper"] = controls.upper_pool - controls.u
    controls["threshold_after_route"] = controls.upper_pool - controls.best_route
    base = controls[controls["map"] == "cat"][KEYS + ["program", "u", "u_9", "gpu_s"]].rename(
        columns={"program": "p0", "u": "u0", "u_9": "u9_0", "gpu_s": "gpu0"}
    )
    merged = controls.merge(base, on=KEYS, validate="many_to_one")
    merged["delta"] = merged.u - merged.u0
    merged["delta_9"] = merged.u_9 - merged.u9_0
    merged["delta_cost"] = merged.gpu_s - merged.gpu0
    rows = []
    for (cell, name), x in merged.groupby(["cell", "map"]):
        m = {
            k: x[k].mean()
            for k in (
                "u",
                "u_9",
                "gpu_s",
                "best_route",
                "route_gap",
                "upper_pool",
                "gap_to_upper",
                "threshold_after_route",
                "delta_9",
                "delta_cost",
                "cal_margin",
            )
        }
        rows.append(
            {
                "cell": cell,
                "map": name,
                **m,
                **describe(x, "delta"),
                "switch": int((x.program != x.p0).sum()),
            }
        )
    return merged, pd.DataFrame(rows)


def three_summary(triple):
    rows = []
    details = []
    for (method, c), x in triple.groupby(["method", "cell"]):
        for m, t in x.groupby("map"):
            target = "9" + m[m.index(".") - 1] + ".256"
            base = x[x["map"] == target].set_index("task")
            t = t.copy()
            for name in ("u", "program", "tier", "gpu_s", "u_9"):
                t["base_" + name] = t.task.map(base[name])
            t["delta"] = t.u - t.base_u
            t["delta_cost"] = t.gpu_s - t.base_gpu_s
            t["delta_9"] = t.u_9 - t.base_u_9
            details.append(t)
            rows.append(
                {
                    "method": method,
                    "cell": c,
                    "map": m,
                    "baseline": target,
                    **describe(t, "delta"),
                    "delta_cost": t.delta_cost.mean(),
                    "delta_9": t.delta_9.mean(),
                    "switch": int((t.program != t.base_program).sum()),
                    "retier": int((t.tier != t.base_tier).sum()),
                }
            )
    return pd.concat(details, ignore_index=True), pd.DataFrame(rows)


def fixed_summary(fixed):
    scanned = fixed[fixed.program.str.startswith("all-")].copy()
    rows = []
    details = []
    for (cell, t), x in scanned.groupby(["cell", "tier"]):
        for name, a in x.groupby("map"):
            if not name.endswith(".256"):
                continue
            a = a.copy()
            h = "9" + name.split(".")[0][-1] + ".256"
            for label, m in (("base", h), ("native", "cat"), ("full", h[:2] + ".all")):
                b = x[x["map"] == m].set_index("task")
                for k in ("u", "tp", "fp", "u_9"):
                    a[label + "_" + k] = a.task.map(b[k])
                a[label + "_delta"] = a.u - a[label + "_u"]
            details.append(a)
            rows.append(
                {
                    "cell": cell,
                    "tier": t,
                    "map": name,
                    "base": h,
                    **describe(a, "base_delta"),
                    "full_delta": a.full_delta.mean(),
                    "native_delta": a.native_delta.mean(),
                    "delta_tp": (a.tp - a.base_tp).mean(),
                    "delta_fp": (a.fp - a.base_fp).mean(),
                }
            )
    return pd.concat(details, ignore_index=True), pd.DataFrame(rows)


def segments(change):
    rows = []
    x = change[(change.track == "matched") & change.target.str.startswith("G")].copy()
    x["block"] = x.target.str.split(".", regex=False).str[-1]
    x["sensor"] = x.target.str.split(".", regex=False).str[0]
    x = x[x.block.isin(B64)]
    for (name, c), r in x.groupby(["sensor", "cell"]):
        agg = r.groupby("block").delta.mean()
        check(len(agg) == 4 and len(r) == 44, "block count")
        flip = r.groupby("task").p1.nunique()
        signs = r.groupby("task").delta.agg(["min", "max"])
        rows.append(
            {
                "teacher": name,
                "cell": c,
                "delta_mean": r.delta.mean(),
                **{f"d_{b}": agg[b] for b in B64},
                "variable_route": int((flip > 1).sum()),
                "both_sign": int(((signs["min"] < -1e-8) & (signs["max"] > 1e-8)).sum()),
                "variable_base": int((r.groupby("task").p0.nunique() > 1).sum()),
            }
        )
    return pd.DataFrame(rows)


def main():
    change = data("change")
    route = data("routed")
    fixed = data("fixed")
    narrow = data("three_tier")
    for k in (
        "fixed replan reference",
        "mapping_only reference_only interaction",
        "representable selection",
    ):
        check(np.allclose(change[k.split()].sum(axis=1), change.delta, atol=1e-8), "identity", k)
    dump(ordinary(change, route), "comparison")
    for fn, d, tag in (
        (control_summary, route, "policies"),
        (three_summary, narrow, "narrow"),
        (fixed_summary, fixed, "student"),
    ):
        details, summary = fn(d)
        dump(details, tag)
        dump(summary, tag + "_summary")
    dump(segments(change), "stability")
    print(
        "checked",
        len(change),
        "contrasts",
        len(route),
        "choices",
        len(fixed),
        "fixed programs",
        len(narrow),
        "restricted",
    )


if __name__ == "__main__":
    main()
