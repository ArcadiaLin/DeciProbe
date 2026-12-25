"""Secondary reading of frozen tables. No request, retraining or change to the primary design."""

from __future__ import annotations

from math import sqrt

import numpy as np
import pandas as pd
from aggregate import data, describe
from frames import CELLS, check
from spec import HERE, TASKS

SIDE = HERE / "secondary"


def store(rows, name):
    pd.DataFrame(rows).to_csv(SIDE / f"{name}.csv", index=False, float_format="%.12g")


def value():
    a = data("routed").set_index(["task", "cell", "map", "value"])
    f = data("fixed").set_index(["task", "cell", "map", "program"])
    out = []
    for base in ("9H.256", "9S.256", "9S.all"):
        for target in ("9S.256", "G1H.256", "G1S.256", "G2H.256", "G2S.256"):
            if base == target:
                continue
            for t in TASKS:
                for cell in CELLS:
                    old = a.loc[t, cell, base, base]
                    new = a.loc[t, cell, target, target]
                    hold = f.loc[t, cell, target, old.program]
                    j10 = a.loc[t, cell, target, base]
                    j01 = a.loc[t, cell, base, target]
                    out.append(
                        {
                            "task": t,
                            "source": old.source,
                            "cell": cell,
                            "base": base,
                            "teacher": target,
                            "delta": new.u - old.u,
                            "fixed": hold.u - old.u,
                            "replan": j10.u - hold.u,
                            "value": new.u - j10.u,
                            "value_only": j01.u - old.u,
                            "change": int(old.program != new.program),
                            "fee_delta": new.gpu_s - old.gpu_s,
                        }
                    )
    df = pd.DataFrame(out)
    rows = []
    for (cell, base, target), x in df.groupby(["cell", "base", "teacher"]):
        check(np.allclose(x.fixed + x.replan + x.value, x.delta), "decomposition")
        rows.append(
            {
                "cell": cell,
                "base": base,
                "teacher": target,
                **describe(x, "delta"),
                **{k: x[k].mean() for k in ("fixed", "replan", "value", "value_only", "fee_delta")},
                "changed": x.change.sum(),
                "without_dblp": x[x.task != "dblp_scholar"].delta.mean(),
                "without_eurlex": x[x.task != "eurlex_100148"].delta.mean(),
                "without_both": x[~x.task.isin(["dblp_scholar", "eurlex_100148"])].delta.mean(),
            }
        )
    store(df, "paired")
    store(rows, "paired_mean")


def frontier():
    policies = data("policies")
    x = policies[policies["map"].str.endswith(".256")]
    p = x.pivot(index=["source", "task", "cell"], columns="map", values="u")
    local = p[[h for h in p if not h.startswith("G")]]
    cloud = p[[h for h in p if h.startswith("G")]]
    check((len(local), len(local.columns), len(cloud.columns)) == (33, 8, 4), "teacher menu")
    envelope = pd.DataFrame(
        {
            "local": local.max(axis=1),
            "cloud": cloud.max(axis=1),
            "local_name": local.idxmax(axis=1),
            "cloud_name": cloud.idxmax(axis=1),
            "headroom_local": local.max(axis=1) - local["9S.256"],
            "gain": (cloud.max(axis=1) - local.max(axis=1)).clip(lower=0),
            "gain_over_9": (cloud.max(axis=1) - local[["9H.256", "9S.256"]].max(axis=1)).clip(
                lower=0
            ),
        }
    )
    # The maxima are over complete preselected programs. Never mix seeds.
    report = envelope.reset_index()
    store(report, "menu")
    agg = []
    for c, x in report.groupby("cell"):
        agg.append(
            {
                "cell": c,
                **describe(x, "gain"),
                "local_room": x.headroom_local.mean(),
                "over_best_9": x.gain_over_9.mean(),
                "wo_dblp": x[x.task != "dblp_scholar"].gain.mean(),
            }
        )
    store(agg, "menu_mean")


def scale():
    p = data("pairs")
    size = data("inventory").set_index("task").cal
    rows = []
    for (source, target), x in p.groupby(["base", "other"]):
        n = x.n.to_numpy()
        N = x.task.map(size).to_numpy()
        k = (x.fix - x.harm).to_numpy()
        check((n == 256).all() and len(k) == 11 and (n <= N).all(), "sample")
        variance = (x.disagree.to_numpy() - k * k / n) / (n - 1)
        se = sqrt(((1 - n / N) * variance / n).sum()) / len(k)
        diff = (k / n).mean()
        rows.append(
            {
                "base": source,
                "other": target,
                "difference_pp": 100 * diff,
                "srs_design_se_pp": 100 * se,
                "absolute_ratio": abs(diff) / se,
                "fix": x.fix.sum(),
                "harm": x.harm.sum(),
                "error_corr": pd.to_numeric(x.error_corr, errors="coerce").mean(),
            }
        )
    store(rows, "teacher_precision")


def stress():
    x = data("fixed")
    full = x[x.program.str.startswith("all-")].pivot(
        index=["task", "cell", "tier"], columns="map", values="u"
    )
    contrasts = [
        ("9S.256", "9H.256"),
        ("G2H.256", "9H.256"),
        ("G2H.256", "9S.256"),
        ("G2S.256", "9S.256"),
    ]
    diff = pd.DataFrame({a + " minus " + b: full[a] - full[b] for a, b in contrasts})
    store(diff.groupby(["cell", "tier"]).mean().reset_index(), "per_tier")
    p = data("policies")
    high = p[
        (p.cell == "hp-30") & p["map"].isin(["cat", "9H.256", "9S.256", "G2H.256", "G2S.256"])
    ].copy()
    high["vs_empty"] = (2 * high.tp - 5 * high.fp) * 1000 / high.n
    check(np.allclose(high.u + 1000 * high.positives / high.n, high.vs_empty), "empty return check")
    store(high[["task", "map", "program", "tp", "fp", "gpu_s", "u", "vs_empty"]], "abstention")
    q = data("three_tier")
    store(
        q[q.method == "panel"].groupby(["cell", "map"])[["u", "u_9", "gpu_s"]].mean().reset_index(),
        "three_means",
    )


def bands():
    """Describe the preexisting signal at the two admission thresholds. Keep the original program."""
    from anchors import OUTPUT, paired
    from frames import frame, load_json
    from scipy.special import expit
    from select_cal import policies
    from signals import admit, raw_table

    results = []
    bundle = load_json(OUTPUT)["data"]
    for task in TASKS:
        f = frame(task, "cal")
        cal = policies(task)
        idx, g = paired(f, bundle)
        raw = raw_table(f)
        for sensor in ("G1", "G2"):
            for mode in ("H", "S"):
                m = mode + ".256"
                names = ("9" + m, sensor + m)
                for cell, (F, _) in CELLS.items():
                    p = cal["choices"][cell + "/" + names[0]][names[0]]
                    t = int(p[-1])
                    rset = [r for r in f.rows if r["cell"] == cell and r["program"] == p]
                    cuts = []
                    panels = []
                    for name in names:
                        h = cal["calibration"][name]
                        a, b = h["ab"][t]
                        cuts.append(float(expit((np.log(F / 2) - b) / a)) if a > 0 else None)
                        picks = []
                        for r in rset:
                            paid = f.paid(r)
                            v = admit(h, t, paid, raw[t, paid], F, r["k"])
                            picks.append(set(v))
                        panels.append(picks)
                    diff = set().union(*(x ^ y for x, y in zip(*panels, strict=True)))
                    mask = np.isin(idx, list(diff))
                    old = (raw[3, idx] >= 0.5)[mask]
                    ext = (g[int(sensor[-1]) - 1] >= 0.5)[mask]
                    results.append(
                        {
                            "task": task,
                            "cell": cell,
                            "target": names[1],
                            "p0": p,
                            "cut9": cuts[0],
                            "cutG": cuts[1],
                            "cal_count9": np.mean(list(map(len, panels[0]))),
                            "cal_countG": np.mean(list(map(len, panels[1]))),
                            "distinct_changed_cal": len(diff),
                            "anchor_hits": int(mask.sum()),
                            "positive_9_on_hits": int(old.sum()),
                            "positive_G_on_hits": int(ext.sum()),
                            "anchor_disagree": int((old != ext).sum()),
                        }
                    )
    store(results, "bands")


def main():
    SIDE.mkdir(exist_ok=True)
    value()
    frontier()
    scale()
    stress()
    bands()


if __name__ == "__main__":
    main()
