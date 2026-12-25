"""Post-freeze scoring and representation diagnostics. No decisions are made here."""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from anchors import OUTPUT, paired
from frames import CELLS, PROGS, check, file_id, frame, load_json, table, write_json
from freeze_outputs import RESULT_LOCK, outputs
from no9 import NAMES, NO9, POOL
from scipy.stats import rankdata
from select_cal import policies
from signals import LOCAL, SENSORS, clipped, map_one, raw_table
from spec import HERE, TASKS

from experiments.v3_unified.data import ordered

DATA = HERE / "data"


def save(name, rows):
    rows = list(rows)
    check(len(rows) > 0, "empty table", name)
    with (DATA / name).open("x", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def labels(f, raw):
    # Imported only by offline analysis. Check both identities and provenance.
    check(RESULT_LOCK.exists(), "freeze before using gold")
    c = table("eval_gold", f.task, f.split, ["cid", "split_unit", "label", "reference_9b"])
    check(len(c) == f.n and not c["label"].null_count, "label coverage")
    c = ordered(c, "cid", f.cids)
    y = c["label"].to_numpy()
    check(
        np.isin(y, [0, 1]).all() and np.array_equal(c["reference_9b"].to_numpy(), raw[3] >= 0.5),
        "label/9B alignment",
    )
    return y.astype(np.int64), c["split_unit"].to_pylist()


def auc(y, p):
    n = int(y.sum())
    if n == 0 or n == len(y):
        return None
    return (float(rankdata(p)[y == 1].sum()) - n * (n + 1) / 2) / (n * (len(y) - n))


def phi(a, b):
    if not a.std() or not b.std():
        return None
    return float(np.corrcoef(a, b)[0, 1])


def signals(task, match):
    f = frame(task, "cal")
    idx, g = paired(f, match)
    raw = raw_table(f)
    y0, units = labels(f, raw)
    y = y0[idx]
    n = len(y)
    raw = np.vstack((raw[:, idx], g))
    detail = []
    pairs = []
    base = {
        "source": f.source,
        "task": task,
        "n": n,
        "groups": len({units[j] for j in idx}),
        "positive": int(y.sum()),
    }
    for i, t in enumerate(SENSORS):
        p = raw[i]
        hard = p >= 0.5
        tp = int(y[hard].sum())
        fp = int(hard.sum()) - tp
        e = hard != y
        detail.append(
            {
                **base,
                "teacher": t,
                "acc": float(1 - e.mean()),
                "positive_rate": float(hard.mean()),
                "brier": float(((p - y) ** 2).mean()),
                "auc": auc(y, p),
                "tp": tp,
                "fp": fp,
                "fn": int(y.sum()) - tp,
                "mean_score": float(p.mean()),
            }
        )
        for k, l in enumerate(LOCAL):
            if l == t:
                continue
            wrong = (raw[k] >= 0.5) != y
            pairs.append(
                {
                    **base,
                    "base": l,
                    "other": t,
                    "both_wrong": int((wrong & e).sum()),
                    "fix": int((wrong & ~e).sum()),
                    "harm": int((~wrong & e).sum()),
                    "disagree": int((wrong != e).sum()),
                    "error_corr": phi(wrong, e),
                    "delta_acc": float(wrong.mean() - e.mean()),
                    "reduce_fp": int(((y == 0) & wrong).sum() - ((y == 0) & e).sum()),
                    "reduce_fn": int(((y == 1) & wrong).sum() - ((y == 1) & e).sum()),
                }
            )
    return detail, pairs, set(units)


def nested(f):
    groups = defaultdict(list)
    for i, r in enumerate(f.rows):
        groups[r["cell"], r["program"]].append(i)
    for (cell, program), ids in groups.items():
        check(len(ids) == (5 if program in PROGS else 1), "incomplete seeds")
    return dict(groups)


def available(f, y, cell):
    r = next(r for r in f.rows if r["cell"] == cell)
    return min(int(y.sum()), r["k"] or f.n)


def multiplier(f, cell):
    return 1.0 if cell.startswith("limit") else 1000.0 / f.n


def utility(f, y, cell, gains):
    return float((gains - available(f, y, cell)) * multiplier(f, cell))


def bounds(f, raw, y, groups):
    """Exact within the common monotonic threshold family, shared across seeds."""
    result = {}
    for (cell, program), ids in groups.items():
        rows = [f.rows[i] for i in ids]
        tier = rows[0]["tier"]
        k = rows[0]["k"]
        penalty = rows[0]["fp"]
        unit_gain = (2 + penalty) * y - penalty
        maxima = {}
        for style in ("logit", "raw", "flat"):
            if style == "flat":
                score = np.zeros(f.n)
            elif style == "raw":
                score = raw[tier]
            else:
                score = clipped(raw[tier])
            top = []
            for r in rows:
                paid = f.paid(r)
                pos = np.lexsort((paid, -score[paid]))[:k]
                top.append(paid[pos])
            positions = np.concatenate(top)
            merged = positions[np.argsort(-score[positions], kind="stable")]
            ends = np.flatnonzero(np.r_[np.diff(score[merged]) != 0, True]) if len(merged) else []
            curve = np.cumsum(unit_gain[merged])
            best = max(0, int(curve[ends].max(initial=0)))
            maxima[style] = utility(f, y, cell, best / len(rows))
        result[cell, program] = max(maxima.values())
    return result


def fixed_values(f, policy, raw, ys, out):
    groups = nested(f)
    y, ref = ys
    oracle = bounds(f, raw, y, groups)
    fixed = {}
    briers = []
    for name, sets in out.items():
        head = policy["calibration"][name]
        for t in range(4):
            q, _ = map_one(head, t, raw[t])
            briers.append(
                {
                    "source": f.source,
                    "task": f.task,
                    "map": name,
                    "tier": LOCAL[t],
                    "brier": float(np.mean((q - y) ** 2)),
                    "mean": float(q.mean()),
                    "gold_mean": float(y.mean()),
                }
            )
        for (cell, program), ids in groups.items():
            r = f.rows[ids[0]]
            penalty = r["fp"]
            count = len(ids)
            taken = np.concatenate([sets[i] for i in ids])
            tp = int(y[taken].sum()) / count
            fp = len(taken) / count - tp
            gain = 2 * tp - penalty * fp
            u = utility(f, y, cell, gain)
            ref_gain = float((2 + penalty) * ref[taken].sum() - penalty * len(taken)) / count
            v = utility(f, ref, cell, ref_gain)
            fee = sum(f.rows[i]["cost_ns"] for i in ids) / count / 1e9
            dispatched = sum(f.rows[i]["count"] for i in ids) / count
            if head["kind"] == "fit":
                check(
                    u <= oracle[cell, program] + 1e-8,
                    "threshold upper",
                    f.task,
                    name,
                    cell,
                    program,
                )
            fixed[cell, name, program] = {
                "source": f.source,
                "task": f.task,
                "cell": cell,
                "map": name,
                "program": program,
                "tier": LOCAL[r["tier"]],
                "n": f.n,
                "k": r["k"],
                "seeds": count,
                "positives": int(y.sum()),
                "tp": tp,
                "fp": fp,
                "returned": len(taken) / count,
                "u": u,
                "u_9": v,
                "usd_test": 0,
                "gpu_s": fee,
                "scanned": dispatched,
                "upper": oracle[cell, program],
                "full_k": sum(len(sets[i]) == r["k"] for i in ids) if r["k"] else None,
            }
    return fixed, briers


def routed(f, policy, fixed):
    ans = {}
    for pid, by_ref in policy["choices"].items():
        cell, name = pid.split("/")
        best = max(fixed[cell, name, p]["u"] for p in PROGS)
        upper = max(fixed[cell, name, p]["upper"] for p in PROGS)
        for signal, p in by_ref.items():
            cal = policy["scores"][pid][signal]
            order = sorted(range(len(cal)), key=lambda i: -cal[i])
            margin = (
                (cal[order[0]] - cal[order[1]]) * multiplier(f, cell) * f.n / policy["n"]
                if cell != "limit-60"
                else cal[order[0]] - cal[order[1]]
            )
            actual = fixed[cell, name, p]
            ans[cell, name, signal] = {
                **actual,
                "value": signal,
                "best_route": best,
                "upper_pool": upper,
                "route_gap": best - actual["u"],
                "cal_margin": margin,
            }
    return ans


def compare(f, policy, fixed, route):
    """Paired exact decomposition. No per-task oracle choices enter the tested system."""
    rows = []
    for cell in CELLS:

        def extra(target, old, prior, track, cell=cell):
            a = route[cell, old, prior]
            c = route[cell, target, prior]
            r = route[cell, old, target]
            b = route[cell, target, target]
            same = fixed[cell, target, a["program"]]
            alt = route[cell, target, "sample-" + target]
            u0 = a["u"]
            u1 = b["u"]
            rows.append(
                {
                    "source": f.source,
                    "task": f.task,
                    "cell": cell,
                    "track": track,
                    "baseline": old,
                    "baseline_value": prior,
                    "target": target,
                    "p0": a["program"],
                    "p1": b["program"],
                    "u0": u0,
                    "u1": u1,
                    "delta": u1 - u0,
                    "fixed": same["u"] - u0,
                    "replan": c["u"] - same["u"],
                    "reference": u1 - c["u"],
                    "reference_only": r["u"] - u0,
                    "mapping_only": c["u"] - u0,
                    "interaction": u1 - c["u"] - r["u"] + u0,
                    "switch": int(a["program"] != b["program"]),
                    "retier": int(a["tier"] != b["tier"]),
                    "delta_tp": b["tp"] - a["tp"],
                    "delta_fp": b["fp"] - a["fp"],
                    "delta_9": b["u_9"] - a["u_9"],
                    "delta_gpu_s": b["gpu_s"] - a["gpu_s"],
                    "g0": a["gpu_s"],
                    "g1": b["gpu_s"],
                    "sample_u": alt["u"],
                    "base_gap": a["route_gap"],
                    "target_gap": b["route_gap"],
                    "representable": b["best_route"] - a["best_route"],
                    "selection": a["route_gap"] - b["route_gap"],
                }
            )

        for target in policy["calibration"]:
            if "." not in target or target.endswith(".all"):
                continue
            name, group = target.split(".")
            base = "9" + name[-1] + "." + group
            extra(target, base, base, "matched")
            if group == "256":
                extra(target, "cat", "9H.all", "catalog")
                full = "9" + name[-1] + ".all"
                extra(target, full, full, "all9")
    return rows


def main():
    result_lock = file_id(RESULT_LOCK)
    match = load_json(OUTPUT)
    store = defaultdict(list)
    for task in TASKS:
        f = frame(task, "test")
        policy = policies(task)
        out = outputs(f)
        check(set(out) == set(policy["calibration"]), "map coverage")
        raw = raw_table(f)
        y, units = labels(f, raw)
        obs, pairs, cal_units = signals(task, match["data"])
        overlap = len(cal_units & set(units))
        store["inventory"].append(
            {
                "task": task,
                "source": f.source,
                "test": f.n,
                "cal": policy["n"],
                "test_units": len(set(units)),
                "cal_units": len(cal_units),
                "overlap": overlap,
            }
        )
        store["teachers"] += obs
        store["pairs"] += pairs
        fixed, brier = fixed_values(f, policy, raw, (y, raw[3] >= 0.5), out)
        route = routed(f, policy, fixed)
        store["calibration"] += brier
        store["fixed"] += list(fixed.values())
        store["routed"] += list(route.values())
        store["change"] += compare(f, policy, fixed, route)
        check(load_json(RESULT_LOCK)["restricted"] == file_id(NO9), "restricted policies changed")
        restricted = load_json(NO9)["policies"][task]
        for name in NAMES:
            for cell in CELLS:
                for method in ("panel", "sample"):
                    choice = restricted[name]["selected"][cell][method]["choice"]
                    check(choice in POOL, "invalid restricted route")
                    store["three_tier"].append(
                        {
                            **fixed[cell, name, choice],
                            "method": method,
                            "anchor_9_s": restricted["anchor_ns"] / 1e9,
                            "best_route": max(fixed[cell, name, p]["u"] for p in POOL),
                        }
                    )
        print(task, "routing", len(route), "split overlap", overlap)
    check(result_lock == file_id(RESULT_LOCK), "test results changed")
    DATA.mkdir(exist_ok=False)
    for k, v in store.items():
        save(k + ".csv", v)
    save("fees.csv", match["cost"])
    write_json(
        DATA / "origin.json",
        {
            "policies": load_json(RESULT_LOCK)["choices"],
            "outputs": result_lock,
            "sha": {p.name: file_id(p) for p in DATA.glob("*.csv")},
            "receipts": match["ledger"],
            "start": match["start"],
            "end": match["end"],
            "failures": match["errors"],
            "peak": match["token_peak"],
            "reserved_or_charged": match["total_with_reserve"],
        },
    )


if __name__ == "__main__":
    main()
