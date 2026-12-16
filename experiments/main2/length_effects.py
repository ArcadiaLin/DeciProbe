"""Offline length diagnostics. No fitted parameters are exported to the controller."""

import json
from hashlib import sha256
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from eval.loaders import frozen_s0, manifest
from experiments.main1.external_gold import DM_TIERS, EXT8_TASKS, PLOT_RC
from experiments.main1.length_cost import E16, JOIN, VERSION, digest, frozen, group_records, publish
from experiments.main2.eval_natural_routing import E17_DIR, _admit_u_bal, _eval_group_action, _platt
from experiments.main2.plot import BLUE, GREY, RED, TEAL, panels, save

OUT = Path("runs/main2/length-effects")
FIG = Path("docs/experiments/main2/external-gold/figures")
NAT = Path("runs/main2/natural-routing-eval")
SWEEP = Path("runs/main2/selectivity-sweep")
SEED = 20261213
BOOT = 1000
CELL = ["task", "tier", "k", "kind"]
BUCKET = ["task", "tier", "k", "bucket"]


def sensitivity(frame):
    """Hold the paired utility intervals fixed and vary only the rate convention."""
    df = frame.copy()
    for name, suffix in (("steady", ""), ("raw", "_raw")):
        costs = pd.DataFrame({"S0": 1.0}, index=df.index)
        for s in ("s1", "s2"):
            c = df[s + "_cr" + suffix]
            costs[s.upper()] = c.where((c < 1) & (df[s + "_ci_lo"] >= -0.01))
        df[name] = costs.idxmin(axis=1)
    if not df.steady.equals(df.winner):
        raise ValueError("changed Main 2 primary decisions")
    return df


def observations(snap, task):
    labels = {r["candidate_id"]: int(r["label"]) for r in manifest(E16, E17_DIR, task, "test")}
    pred = {}
    points = {t: {} for t in DM_TIERS}
    for row in snap.rows(task):
        if row["structure"] == "S0":
            points[row["tier"]][row["candidate_id"]] = row["prob_true"]
    for t in DM_TIERS:
        fit = frozen_s0(E16, E17_DIR, task, t)[3:]
        s0 = points[t]
        if s0.keys() != labels.keys():
            raise ValueError("bad S0 coverage")
        pred[t] = dict(
            zip(s0, _admit_u_bal(_platt(np.asarray(list(s0.values())), *fit)), strict=True)
        )
    for info, row, pts in group_records(snap, task):
        tier, kind = info["tier"], info["kind"]
        ids = row["member_item_ids"]
        follow = _eval_group_action(kind, row)
        skipped = set(range(len(ids))).difference(follow)
        positives = sum(labels[x] for x in ids)
        lost = sum(labels[ids[i]] for i in skipped if pred[tier][ids[i]])
        avoided = sum(1 - labels[ids[i]] for i in skipped if pred[tier][ids[i]])
        yield info | {
            "score": row["p_group_positive"] if kind == "S1" else 1 - row["choice_probs"][0],
            "nonempty": int(positives > 0),
            "positives": positives,
            "opened": int(bool(follow)),
            "false_close": int(not follow and positives > 0),
            "single": int(len(follow) == 1),
            "base_tp": sum(labels[x] for x in ids if pred[tier][x]),
            "lost": lost,
            "avoided": avoided,
            "delta": avoided - 2 * lost,
            "fallback_tok": sum(pts[i]["prompt_tokens"] for i in follow),
        }


def extremes(g, axis):
    """Keep all ties. Do not split a tied quartile across tails."""
    lo, hi = g[axis].quantile([0.25, 0.75])
    if hi > lo:
        yield "short", g[g[axis] <= lo]
        yield "long", g[g[axis] >= hi]


def interval(cluster, delta):
    """Paired percentile CI on a fixed vector of differences, in bounded chunks."""
    keys, idx = np.unique(cluster, return_inverse=True)
    n = len(keys)
    if n < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(SEED)
    sums = np.bincount(idx, weights=delta)
    counts = np.bincount(idx)
    means = []
    for start in range(0, BOOT, 100):
        sample = rng.integers(0, n, (min(100, BOOT - start), n))
        means.append(sums[sample].sum(axis=1) / counts[sample].sum(axis=1))
    return np.quantile(np.concatenate(means), [0.025, 0.975])


def strata(df):
    rows = []
    for key, g in df[df.m == df.k].groupby(CELL + ["bucket"]):
        for axis in ["shared", "member"] if key[0] in JOIN else ["member"]:
            for tail, x in extremes(g, axis):
                n = x.m.sum()
                lo, hi = interval(x.cluster, x.delta / x.m)
                rows.append(
                    dict(zip(CELL + ["bucket"], key, strict=True))
                    | {
                        "axis": axis,
                        "tail": tail,
                        "groups": len(x),
                        "clusters": x.cluster.nunique(),
                        "median": x[axis].median(),
                        "positives": x.positives.sum(),
                        "prevalence": x.positives.sum() / n,
                        "tok_ratio": x.tokens.sum() / x.s0_tokens.sum(),
                        "cr": (x.tokens.sum() + x.fallback_tok.sum()) / x.s0_tokens.sum(),
                        "open_rate": x.opened.mean(),
                        "nonempty": x.nonempty.sum(),
                        "false_close": x.false_close.sum() / x.nonempty.sum()
                        if x.nonempty.sum()
                        else np.nan,
                        "single_rate": x.single.mean() if key[-2] == "S2" else np.nan,
                        "tp0": x.base_tp.sum(),
                        "lost_tp": x.lost.sum(),
                        "avoided_fp": x.avoided.sum(),
                        "recall": (x.base_tp.sum() - x.lost.sum()) / x.positives.sum()
                        if x.positives.sum()
                        else np.nan,
                        "du": x.delta.sum() / n,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def fold_id(cluster):
    return int(sha256(str(cluster).encode()).hexdigest(), 16) % 5


def fit_predict(x, y, train, binary):
    # Unit L2 penalty except the intercept. Constant-response folds need no slope.
    a, b = x[train], y[train]
    if np.ptp(b) == 0:
        return np.full((~train).sum(), b[0])
    if binary:

        def fn(w):
            z = a @ w
            return (
                (np.logaddexp(0, z) - b * z).sum() + 0.5 * w[1:] @ w[1:],
                a.T @ (expit(z) - b) + np.r_[0, w[1:]],
            )

        fit = minimize(
            fn, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}
        )
        if not fit.success:
            raise ValueError(fit.message)
        return expit(x[~train] @ fit.x)
    penalty = np.eye(a.shape[1])
    penalty[0, 0] = 0
    return x[~train] @ np.linalg.solve(a.T @ a + penalty, a.T @ b)


def oof(g, axes, target):
    """Group nonemptiness after judgement vs expected delta before dispatch."""
    fold = g.cluster.map(fold_id).to_numpy()
    x = np.c_[np.ones(len(g)), pd.get_dummies(g.bucket, drop_first=True, dtype=float), g.m]
    binary = target == "nonempty"
    if binary:
        x = np.c_[x, logit(np.clip(g.score.to_numpy(), 1e-6, 1 - 1e-6))]
    y = (g.nonempty if binary else g.delta / g.m).to_numpy(dtype=float)
    length = np.log(g[axes].to_numpy(dtype=float))
    variants = {"base": [], "both" if len(axes) == 2 else "member": list(range(len(axes)))}
    if len(axes) == 2:
        variants.update(shared=[0], member=[1])
    loss = {name: np.zeros(len(g)) for name in variants}
    for i in np.unique(fold):
        train = fold != i
        sd = length[train].std(axis=0)
        z = (length - length[train].mean(axis=0)) / np.where(sd > 0, sd, 1)
        for name, j in variants.items():
            predicted = fit_predict(np.c_[x, z[:, j]], y, train, binary)
            loss[name][~train] = (predicted - y[~train]) ** 2
    return loss


def calibration(df):
    rows = []
    for key, g in df.groupby(CELL):
        axes = ["shared", "member"] if key[0] in JOIN else ["member"]
        for target in ("nonempty", "delta"):
            loss = oof(g, axes, target)
            base = loss.pop("base")
            for variant, err in loss.items():
                lo, hi = interval(g.cluster, err - base)
                rows.append(
                    dict(zip(CELL, key, strict=True))
                    | {
                        "target": target,
                        "added": variant,
                        "groups": len(g),
                        "clusters": g.cluster.nunique(),
                        "baseline": base.mean(),
                        "augmented": err.mean(),
                        "diff": (err - base).mean(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def plot(nat, sweep, cv):
    with mpl.rc_context(PLOT_RC):
        fig, l, r = panels("A   Natural buckets · 9B", "B   Controlled sweep · 9B")
        for ax, df, x in [(l, nat, "prevalence"), (r, sweep, "selectivity")]:
            for (kind, k), g in df[df.tier == "tdec_9b"].groupby(["winner", "k"]):
                ax.scatter(
                    100 * g[x],
                    100 * g.s1_tok_ratio,
                    s=45,
                    alpha=0.85,
                    marker="o" if k == 4 else "^",
                    c={"S0": GREY, "S1": TEAL, "S2": RED}[kind],
                    label=f"{kind}  k={k}",
                    edgecolors="white",
                    linewidths=0.6,
                )
            ax.set_xscale("symlog", linthresh=2, linscale=0.7)
            ticks = [0, 1, 2, 5, 10, 20, 50] + ([100] if ax is l else [])
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.set_xlabel("Candidate prevalence (%) · log above 2%")
            ax.set_ylabel("S1 prompt tokens / matched S0 tokens (%)")
            ax.set_ylim(5, 125)
            ax.legend(ncol=3, fontsize=9, loc="upper right")
        save(fig, FIG, "length-domain")
        fig, l, r = panels("A   Nonempty probability · Brier", "B   Utility change · MSE")
        for ax, target in [(l, "nonempty"), (r, "delta")]:
            d = cv[(cv.target == target) & (cv.added == "both")]
            for j, (task, s) in enumerate(d.groupby("task")):
                for i, ((kind, k), g) in enumerate(s.groupby(["kind", "k"])):
                    color = BLUE if kind == "S1" else TEAL
                    y = 8 - (4 * j + i)
                    ax.scatter(
                        1000 * g["diff"], y + np.linspace(-0.16, 0.16, len(g)), color=color, s=27
                    )
                    ax.plot(1000 * g["diff"].mean(), y, "|", ms=17, mew=2, c="black")
            ax.set_yticks(
                range(8, 0, -1),
                [
                    f"{t}   {s} / {k}"
                    for t in ["BioDEX", "ESCI"]
                    for s in ["S1", "S2"]
                    for k in [4, 8]
                ],
            )
            ax.axvline(0, color=GREY, lw=1, ls="--")
            ax.set_xlabel("Change in loss × 1,000     (lower is better)")
        save(fig, FIG, "length-calibration")


def main():
    snap = frozen()
    nat_file = NAT / "s22_full_ext8_per_bucket.csv"
    sweep_file = SWEEP / "sweep_optimal_regions.csv"
    ratios = SWEEP / "sweep_summary.csv"
    for path in [nat_file, sweep_file, ratios]:
        meta = json.loads(
            (
                path.parent / ("manifest.json" if path == nat_file else "eval_manifest.json")
            ).read_text()
        )
        if meta["digests"][str(path)] != digest(path) or (
            path == nat_file and meta["snapshot_version"] != VERSION
        ):
            raise ValueError(f"changed inputs: {path}")
    nat = sensitivity(pd.read_csv(nat_file))
    keys = ["task", "selectivity", "tier", "k"]
    sweep = pd.read_csv(sweep_file).merge(
        pd.read_csv(ratios)
        .query("structure=='S1'")[keys + ["tok_ratio"]]
        .rename(columns={"tok_ratio": "s1_tok_ratio"}),
        on=keys,
        validate="1:1",
    )
    if len(nat) != 224 or len(sweep) != 312:
        raise ValueError("missing cells")
    df = pd.DataFrame(row for task in EXT8_TASKS for row in observations(snap, task))
    # Singleton tails receive S0 unchanged and contribute exactly zero delta.
    for kind in ("s1", "s2"):
        sub = df[df.kind == kind.upper()].groupby(BUCKET)
        ref = nat.set_index(BUCKET).sort_index()
        np.testing.assert_allclose(sub.delta.sum() / ref.n_items, ref[kind + "_du"], atol=1e-10)
        np.testing.assert_allclose(sub.tokens.sum() / sub.s0_tokens.sum(), ref[kind + "_tok_ratio"])
    summary = strata(df)
    cv = calibration(df)
    plot(nat, sweep, cv)
    publish(
        OUT,
        {"rate_sensitivity": nat, "length_strata": summary, "length_cv": cv},
        [
            Path(__file__),
            Path(__file__).with_name("eval_natural_routing.py"),
            nat_file,
            sweep_file,
            ratios,
            *(E16 / "predictions" / tier / f"{t}.jsonl" for t in EXT8_TASKS for tier in DM_TIERS),
        ],
        [FIG / "length-domain.png", FIG / "length-calibration.png"],
        seed=SEED,
        n_boot=BOOT,
        folds=5,
        scope="post-hoc development only",
        epsilon=0.01,
    )


if __name__ == "__main__":
    main()
