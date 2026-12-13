"""Paired offline evaluation of frozen paths. No scheduler has access to this module."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from eval.metrics import OBJECTIVES
from eval.stats import Interval, bh_with_ci, paired_cluster_bootstrap, paired_dyadic_bootstrap

from .run import RELATIONS, paths

KEY = ["task", "bucket", "tier", "kind", "k"]
HISTORY = Path("runs/e17-operator-structure/metrics_test.csv")


def history():
    old = pd.read_csv(HISTORY)
    return {
        (r.task_id, r.bucket_id.split("::")[-1], r.tier, r.k): r
        for r in old.itertuples()
        if r.structure.startswith("S2") and r.objective == "U_bal"
    }


def admit(p, weights):
    r, f, n = weights
    scores = np.array(p, float)
    return (r + n) * scores - f * (1 - scores) >= -1e-15


def stats(y, predicted, weights):
    r, f, n = weights
    tp = int((predicted & (y == 1)).sum())
    fp = int((predicted & (y == 0)).sum())
    fn = int((~predicted & (y == 1)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "utility": r * tp - f * fp - n * fn}


def uncertainty(cfg, head, cell, y, change):
    # All counts are paired. Unknown labels cannot contribute a zero difference.
    ids = [x for x, v in zip(cell["ids"], y) if v >= 0]
    d = change[y >= 0]
    args = (d, np.zeros(len(d)))
    if head["pairs"]:
        left, right = zip(*(head["pairs"][x] for x in ids))
        return paired_dyadic_bootstrap(left, right, *args, **cfg["bootstrap"])
    if cell["k"] and head["task"] not in ("biodex_reaction", "esci_exact"):
        clusters = {
            cell["ids"][i]: j
            for j, (_, _, members) in enumerate(cell["specs"][len(y) :])
            for i in members
        }
    else:
        clusters = head["clusters"]
    return paired_cluster_bootstrap([clusters[x] for x in ids], *args, **cfg["bootstrap"])


def sweep(cfg, head, cell, forced, key, base, y, cost, legacy):
    """Post-freeze what-ifs using only forced calls + paid full same-tier control."""
    n = len(y)
    specs = cell["specs"]
    groups = [j for w in forced["waves"] for j in w["calls"] if j >= n]
    assert sorted(groups) == [j for j in range(n, len(specs)) if len(specs[j][2]) > 1]
    members = [specs[j][2] for j in groups]
    idx = np.concatenate(members)
    gid = np.repeat(np.arange(len(members)), list(map(len, members)))
    assert len(set(idx)) == len(idx)
    tail = np.ones(n, bool)
    tail[idx] = False
    s_cost = sum(specs[j][1] for j in groups)
    full = cost.sum()
    positives = np.bincount(gid, weights=y[idx])
    observations = forced["group_obs"]
    g = len(groups)
    grid = cfg["sensitivity"]
    if key["kind"] == "S1":
        t = next(
            (a, b)
            for kind, tier, bucket, a, b in head["calibration"]
            if kind == "S1"
            and bucket.startswith(str(key["k"]) + ":")
            and bucket.split("::")[-1] == key["bucket"]
        )
        scores = expit(t[0] * logit(np.clip([p[1] for p in observations], 1e-6, 1 - 1e-6)) + t[1])
        arms = [("S1", x, 0) for x in grid["s1"]]
    else:
        top = np.array([np.argmax(p) for p in observations])
        none = np.array([p[0] for p in observations])
        best = np.array([max(p) for p in observations])
        single = (top > 0) & (top <= np.array(list(map(len, members))))
        chosen = np.array([xs[j - 1] if valid else 0 for xs, j, valid in zip(members, top, single)])
        arms = [("verify", x, z) for x, z in product(grid["theta0"], grid["theta1"])]
        arms.append(("conservative", cfg["s2_thresholds"][0], 1))
        if legacy is not None:
            only, empty = [float(v.split("=")[1]) for v in legacy.selected_param.split("|")]
            arms.append(("E17", empty, only))
    result = []
    for mode, t0, t1 in arms:
        direct = np.zeros(n, bool)
        follow = tail.copy()
        one = np.zeros(g, bool)
        if mode == "S1":
            closed = scores < t0
        elif mode == "E17":
            closed = (top == 0) & ((t0 == 1.0) | ((1 - none) < t0))
            one = single & (best >= t1)
            direct[chosen[one]] = True
        else:
            closed = (top == 0) & (none > t0)
            if mode == "verify":
                one = single & (none + best >= t1)
                follow[chosen[one]] = True
        follow[idx[(~(closed | one))[gid]]] = True
        pred = (follow & base) | direct
        total = s_cost + cost[follow].sum()
        primary = (
            mode == "S1"
            and t0 == cfg["s1_threshold"]
            or mode == "verify"
            and [t0, t1] == cfg["s2_thresholds"]
        )
        if primary:
            assert np.isclose(total, forced["cost"], rtol=1e-10)
            assert np.array_equal(np.where(pred)[0], sorted(forced["returned"]))
        if mode == "E17":
            assert np.isclose(legacy.cost_ratio, total / full, rtol=1e-6)
            assert np.isclose(
                legacy.u_struct - legacy.u_s0, np.dot(pred.astype(int) - base, 3 * y - 1) / n
            )
        empty = positives == 0
        witness_missed = (positives[one] - y[chosen[one]]).sum() if one.any() else 0
        result.append(
            key
            | dict(
                gate=mode,
                t0=t0,
                t1=t1,
                primary=primary,
                cr=total / full,
                groups=g,
                empty=empty.sum(),
                empty_open=(empty & ~closed).sum(),
                nonempty_closed=(~empty & closed).sum(),
                false_close_items=positives[closed].sum(),
                one=one.sum(),
                witness_missed=witness_missed,
                witness_hit=y[chosen[one]].sum() if one.any() else 0,
                single_pos=((positives == 1) & one).sum(),
                single_hit=((positives[one] == 1) & (y[chosen[one]] == 1)).sum()
                if one.any()
                else 0,
                opened=(~closed).mean(),
                point_fraction=follow.mean(),
                residual_cost=cost[follow].sum() / full,
                break_even=1 - s_cost / full,
                changed=np.sum(pred != base),
                du=np.dot(pred.astype(int) - base, 3 * y - 1) / n,
                **stats(y, pred, OBJECTIVES["U_bal"]),
            )
        )
    assert sum(r["primary"] for r in result) == 1
    return result


def process(args):
    file, cfg = args
    old = history()
    rows = []
    curves = []
    with gzip.open(file) as stream:
        head = json.loads(next(stream))
        for raw in stream:
            c = json.loads(raw)
            task, tier = head["task"], head["tier"]
            kind = c["cell"]
            key = {"task": task, "bucket": c["bucket"], "tier": tier, "kind": kind, "k": c["k"]}
            y = np.array(
                [head["labels"][x] if head["labels"][x] is not None else -1 for x in c["ids"]]
            )
            n = len(y)
            known = (y >= 0).sum()
            costs = np.array([s[1] for s in c["specs"]])
            tokens = np.array([s[0] for s in c["specs"]])
            full = costs[:n].sum()
            for mode, size, seed, wave, edge in paths(cfg, kind):
                a = json.loads(next(stream))
                assert (a["mode"], a["size"], a["seed"], a["wave"], a["edge"]) == (
                    mode,
                    size,
                    seed,
                    wave,
                    edge,
                )
                returned = np.zeros(n, bool)
                returned[a["returned"]] = True
                adm = a["admission"]
                cl = a["closure"] or {}
                calls = [j for w in a["waves"] for j in w["calls"]]
                point = [j for j in calls if j < n]
                structure = [j for j in calls if j >= n]
                # Probe S0 fallback may use verification waves without an explicit "probe" tag.
                pilot = {i for w in a["waves"] if w["purpose"] == "probe" for i in w["calls"]}
                if c["k"]:
                    point_set = set(point)
                    pilot.update(
                        x for j in list(pilot) if j >= n for x in c["specs"][j][2] if x in point_set
                    )
                assert pilot <= set(calls)
                if c["k"] and mode == "forced":
                    legacy = old.get((task, c["bucket"], tier, c["k"]))
                    curves += sweep(
                        cfg,
                        head,
                        c,
                        a,
                        key,
                        admit(c["base"], OBJECTIVES["U_bal"]),
                        y,
                        costs[:n],
                        legacy,
                    )
                for goal in OBJECTIVES if mode == "forced" else [cfg["objective"]]:
                    weights = OBJECTIVES[goal]
                    base = admit(c["base"], weights)
                    pred = admit(a["prob"], weights) if mode == "forced" else returned
                    if goal == cfg["objective"]:
                        assert np.array_equal(pred, returned)
                    r, f, m = weights
                    diff = (pred.astype(int) - base) * np.where(y == 1, r + m, -f)
                    interval = uncertainty(cfg, head, c, y, diff)
                    bm = stats(y, base, weights)
                    metrics = stats(y, pred, weights)
                    assert np.isclose(
                        interval.difference, (metrics["utility"] - bm["utility"]) / known
                    )
                    cr = a["cost"] / full
                    passed = (
                        cr < 1 - 1e-10
                        and interval.low >= -cfg["epsilon_per_candidate"]
                        and n == known
                    )
                    rows.append(
                        key
                        | dict(
                            goal=goal,
                            mode=mode,
                            prop=c["prop"],
                            size=size,
                            seed=seed,
                            wave=wave,
                            edge=edge,
                            n=n,
                            known=known,
                            clusters=interval.clusters,
                            prevalence=(y == 1).sum() / known,
                            du=interval.difference,
                            lo=interval.low,
                            hi=interval.high,
                            p=interval.p,
                            changed=int((pred != base).sum()),
                            chains=a.get("chain_inferred"),
                            passed=passed,
                            cost=a["cost"],
                            baseline_cost=full,
                            budget=c["budget"],
                            cr=cr,
                            calls=len(calls),
                            n_point=len(point),
                            n_struct=len(structure),
                            point_cost=costs[point].sum(),
                            structure_cost=costs[structure].sum(),
                            tokens=tokens[structure].sum(),
                            s0_tokens=tokens[:n].sum(),
                            point_tokens=tokens[point].sum(),
                            admitted=adm["initially_admitted"],
                            reason=adm["reason"],
                            valid=adm["valid_cases"],
                            violations=adm["violations"],
                            pilot=costs[sorted(pilot)].sum(),
                            forecast_cr=adm["cost_ratio"],
                            halted=cl.get("halted", False),
                            rolled=cl.get("rolled_back", 0),
                            repair=cl.get("repair_cost", 0),
                            conflicts=len(cl.get("conflicts", [])),
                            **metrics,
                            **{"base_" + k: v for k, v in bm.items()},
                        )
                    )
    return rows, curves


def analyze(folder):
    cfg = json.loads((folder / "manifest.json").read_text())["plan"]
    files = sorted(folder.glob("*.jsonl.gz"))
    tasks = {t for kind in ("groups", "S4", *RELATIONS) for t in cfg[kind]}
    assert {p.name for p in files} == {f"{t}.{m}.jsonl.gz" for t in tasks for m in cfg["tiers"]}
    with ProcessPoolExecutor(12) as pool:
        results = list(pool.map(process, [(p, cfg) for p in files]))
    data = pd.DataFrame(r for rows, _ in results for r in rows)
    grid = pd.DataFrame(r for _, curves in results for r in curves)
    assert not data.duplicated(KEY + ["goal", "mode", "size", "seed", "edge", "wave"]).any()
    # BH concerns shifts vs zero, not noninferiority at the development tolerance.
    for _, s in data[data["mode"] == "forced"].groupby(["goal", "kind"]):
        data.loc[s.index, "bh_change"] = bh_with_ci(
            [Interval(r.du, r.lo, r.hi, r.p, r.clusters) for r in s.itertuples()]
        )
    forced = data.query("mode=='forced' and goal=='U_bal'").set_index(KEY)
    assert len(forced) == sum(len(v) for v in cfg["groups"].values()) * len(cfg["k"]) * 2 * len(
        cfg["tiers"]
    ) + sum(len(cfg[v]) for v in ("S4", *RELATIONS)) * len(cfg["tiers"])
    data = data.join(
        forced[["passed", "cr", "du"]].add_suffix("_forced"), on=KEY, validate="many_to_one"
    )
    # A truthful declaration routes to an exactly identical forced or denied path.
    # No declarations for unclassified slices. Keep them in all other comparisons.
    declared = data[
        (data.goal == "U_bal")
        & (
            ((data["mode"] == "forced") & data.prop.eq(True))
            | ((data["mode"] == "deny") & data.prop.eq(False))
        )
    ].copy()
    declared["mode"] = "declared"
    data = pd.concat([data, declared], ignore_index=True)
    data.to_csv(folder / "outcomes.csv", index=False)
    probe = data[data["mode"] == "probe"].copy()
    probe["pilot_ratio"] = probe.pilot / probe.baseline_cost
    probe["false_accept"] = probe.admitted & probe.prop.eq(False)
    probe["false_reject"] = ~probe.admitted & probe.prop.eq(True)
    probe["lost_savings"] = np.where(
        ~probe.admitted & probe.passed_forced, (1 - probe.cr_forced) * probe.baseline_cost, 0
    )
    probe["excess_cost"] = np.where(
        probe.admitted, (probe.cost - probe.baseline_cost).clip(lower=0), 0
    )
    probe["harm"] = np.where(probe.admitted, (probe.base_utility - probe.utility).clip(lower=0), 0)
    probe["affected"] = np.where(probe.admitted, probe.changed, 0)
    probe.groupby(["kind", "size", "prop"], dropna=False).agg(
        n=("task", "size"),
        admitted=("admitted", "sum"),
        false_accept=("false_accept", "sum"),
        false_reject=("false_reject", "sum"),
        passed=("passed", "sum"),
        valid=("valid", "mean"),
        pilot_ratio=("pilot_ratio", "mean"),
        cr=("cr", "mean"),
        du=("du", "mean"),
        affected=("affected", "sum"),
        harm=("harm", "sum"),
        excess_cost=("excess_cost", "sum"),
        lost_savings=("lost_savings", "sum"),
    ).to_csv(folder / "admissions.csv")
    grid.to_csv(folder / "thresholds.csv", index=False)
    print(data.groupby(["mode", "kind"]).size())
    print(forced.groupby("kind")[["cr", "passed", "du"]].agg(["mean", "sum"]))
    print("Historical cells", len(grid[grid.gate == "E17"]))
    (folder / "analysis.json").write_text(
        json.dumps(
            {str(p): sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), HISTORY, *files]},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
