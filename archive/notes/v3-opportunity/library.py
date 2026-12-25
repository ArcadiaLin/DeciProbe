"""Post-freeze value, displacement and tolerance audit. No policy calls or model calls."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from experiments.v3_unified.common import digest, read
from experiments.v3_unified.data import sha
from experiments.v3_unified.protocol import MAIN, POOLS, SEEDS

A = Path("runs/v3-unified-A-20261225-r1")
C = Path("runs/v3-unified-C-20261225-r2")
R = Path("runs/v3-unified-report-20261225-r2")
HOME = Path(__file__).resolve().parent
CASE = {c.name: c for c in MAIN}
N = len(SEEDS)


def reader(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def output(out, filename, rows):
    assert rows
    fields = dict.fromkeys(k for row in rows for k in row)
    with (out / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group(rows, *keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return grouped


def to_int(x):
    scaled = float(x) * N
    assert abs(scaled - round(scaled)) < 1e-6
    return round(scaled)


def check_identity():
    report = read(R / "report.json")
    for name, signature in report["files"].items():
        assert signature == sha(R / name)
    assert report["test_lock"] == read(C / "test.lock.json")["digest"]
    am, cm = (read(d / "manifest.json") for d in (A, C))
    for name in ("snapshot", "surface", "seeds", "tiers", "reference", "inventory", "tasks"):
        assert am[name] == cm[name]
    assert am["seeds"] == list(SEEDS) and len(am["tasks"]) == 27
    return {
        "A": str(A),
        "C": str(C),
        "report": str(R),
        "files": {
            str(d / p): sha(d / p)
            for d, names in [
                (A, ["manifest.json", "selection.json", "cal.csv", "test.csv", "pools.csv"]),
                (C, ["manifest.json", "cal.lock.json", "plan.lock.json", "test.lock.json"]),
                (R, ["report.json", *report["files"]]),
            ]
            for p in names
        },
        **{k: am[k] for k in ("base", "snapshot", "inventory", "surface", "seeds", "tiers")},
        "scope": "retrospective on viewed development splits, frozen programs only",
    }


def threshold(pred, actual, good):
    """2*eta+beta strict radius and minimal residual correction, pessimistic ties."""
    bad = set(actual) - set(good)
    if not good:
        return None, None
    if not bad:
        return None, 0.0
    radius = max(actual.values()) - max(actual[j] for j in bad)
    assert radius > 0
    repair = min(
        max((z := max(0, pred[j] - pred[i])) / (z + (actual[i] - actual[j])) for j in bad)
        for i in good
    )
    return radius, repair


def diagnostic(context, pred, values, gold, baseline, selected, base, scale):
    # Values are the integer sum over the same five seeds. Pred and values have
    # common units, up to an arbitrary common offset. Scale includes 1/N.
    assert set(pred) == set(values) == set(gold) and set(baseline) <= set(values)
    assert selected in pred and base in baseline
    value = max(values.values())
    best_b = max(values[j] for j in baseline)
    gain = value - best_b
    reg = value - values[selected]
    reg_b = best_b - values[base]
    net = values[selected] - values[base]
    assert net == gain - reg + reg_b
    score_max = max(pred.values())
    score_base = max(pred[j] for j in baseline)
    assert abs(score_max - pred[selected]) < 1e-6 and abs(score_base - pred[base]) < 1e-6
    errors = [pred[j] - v for j, v in values.items()]
    winner = min((j for j in values if values[j] == value), key=lambda j: (-pred[j], j))
    # Minimum one-sided inversion of any truly optimal program vs the selection.
    excess = pred[selected] - pred[winner] + reg
    span = max(errors) - min(errors)
    assert reg - 1e-5 <= excess <= span + 1e-5
    result = context | {
        "base_program": base,
        "selected_program": selected,
        "test_winner": winner,
        "programs": len(values),
        "baselines": len(baseline),
        "baseline_best": best_b * scale,
        "best": value * scale,
        "selected": values[selected] * scale,
        "base": values[base] * scale,
        "G": gain * scale,
        "G_hat": (score_max - score_base) * scale,
        "R": reg * scale,
        "R_base": reg_b * scale,
        "net": net * scale,
        "net_gold": (gold[selected] - gold[base]) * scale,
        "above_best_baseline": (values[selected] - best_b) * scale,
        "error_span": span * scale,
        "wrong_way_error": excess * scale,
        "versus_preselected_error": (pred[selected] - pred[base] - net) * scale,
        "changed": selected != base,
    }
    for name, good in [
        ("win", [j for j, v in values.items() if v > best_b]),
        ("half", [j for j, v in values.items() if 2 * (v - best_b) >= gain]),
        ("top", [j for j, v in values.items() if v == value]),
    ]:
        if not gain and name == "half":
            continue
        radius, repair = threshold(pred, values, good)
        result[name + "_eta"] = None if radius is None else radius * scale / 2
        result[name + "_repair"] = repair
        result[name + "_captured"] = selected in good
    return result


def pick_a(arms, minimize):
    ok = [r for r in arms if r["qualified"] == "True"]

    def key(r):
        axes = (to_int(r["mean_ns"]), -to_int(r["ref_u"]))
        return (axes if minimize else axes[::-1], len(r["tiers"]), r["program"])

    return min(ok, key=key)["program"] if ok else None


def a_menus(out):
    cal, test = (group(reader(A / f"{s}.csv"), "task", "cell") for s in ("cal", "test"))
    frozen = read(A / "selection.json")
    tab = {(r["task"], r["cell"], r["pool"]): r for r in reader(A / "pools.csv")}
    assert cal.keys() == test.keys() and len(test) == 324
    scores, quality = [], []
    for (task, cell), raw in sorted(test.items()):
        before = {r["program"]: r for r in cal[task, cell]}
        after = {r["program"]: r for r in raw}
        assert before.keys() == after.keys() and len(before) == 32
        case = cell.split("-")[0]
        limited, minimum = case == "limit", case == "epsilon"
        n = int(raw[0]["n"])
        n0 = int(next(iter(before.values()))["n"])
        multiple = 1 if limited else n / n0
        context = {
            "task": task,
            "source": raw[0]["source"],
            "cell": cell,
            "case": case,
            "n": n,
            "n_cal": n0,
            "k": raw[0]["limit"],
            "cap_s": int(raw[0]["cap_ns"]) / 1e9,
        }

        def menu(tiers, single=False, after=after):
            return [
                p
                for p in after
                if set(map(int, after[p]["tiers"])) <= set(tiers)
                and (not single or len(after[p]["tiers"]) == 1)
            ]

        def picked(rows, names, minimum=minimum):
            return pick_a([rows[p] for p in names], minimum)

        all_names = menu(POOLS["all"])
        singles = menu(POOLS["all"], True)
        for pool, tiers in POOLS.items():
            names = menu(tiers)
            record = tab[task, cell, pool]
            chosen = picked(before, names)
            best = picked(after, names)
            assert chosen == frozen[task + "/" + cell][pool] == (record["selected"] or None)
            assert best == (record["oracle"] or None)
            if minimum:
                baseline = menu(tiers, True)
                q = context | {"pool": pool, "epsilon": raw[0]["epsilon"]}
                for role, p in [
                    ("pick", chosen),
                    ("pick_base", picked(before, baseline)),
                    ("best", best),
                    ("best_base", picked(after, baseline)),
                ]:
                    q[role] = p
                    q[role + "_met"] = bool(p and after[p]["qualified"] == "True")
                    if p:
                        q[role + "_loss"] = after[p]["ref_loss"]
                        q[role + "_fee"] = (
                            float(after[p]["mean_ns"]) / 1e9 if after[p]["mean_ns"] else None
                        )
                        q[role + "_executed"] = int(after[p]["executed"])
                        q[role + "_predicted"] = (
                            float(before[p]["ref_loss"]) * multiple
                            if before[p]["ref_loss"]
                            else None
                        )
                quality.append(q)
        if minimum:
            continue
        assert all(r["qualified"] == "True" for r in [*after.values(), *before.values()])
        # Separate model choice between queries from use of two tiers in one query.
        pairs = [("tiers_vs_08", "all", singles, menu((0,), True))]
        for pool, tiers in POOLS.items():
            pairs.append(("stripe_vs_singles", pool, menu(tiers), menu(tiers, True)))
            if pool != "all":
                pairs.append(("all_vs_pool", pool, all_names, menu(tiers)))
        for comparison, pool, names, base in pairs:
            pred = {p: to_int(before[p]["ref_u"]) * multiple for p in names}
            ref = {p: to_int(after[p]["ref_u"]) for p in names}
            gold = {p: to_int(after[p]["gold_u"]) for p in names}
            scores.append(
                diagnostic(
                    context | {"pool": pool, "comparison": comparison},
                    pred,
                    ref,
                    gold,
                    base,
                    picked(before, names),
                    picked(before, base),
                    (1 if limited else 1000 / n) / N,
                )
            )
    output(out, "A_value.csv", scores)
    output(out, "A_quality.csv", quality)


def material(task, case, pool):
    path = Path(task) / (CASE[case].key + "__" + pool + ".json")
    locked = read(C / "plan" / path)["locked"]
    meta = read(C / "test" / path)
    assert meta["locked"] == digest(locked)
    source = locked["source"]
    estimates = (
        locked["prior_grid"]
        if source == "explicit_grid"
        else read(C / "cal" / source / path.name)["estimates"]
    )
    assert digest(estimates) == locked["estimates"]
    return locked, estimates, meta


def verify_selection(locked, est, case):
    costs = case in ("direct", "logical")
    menu = locked["menu"]
    decision = locked["decision"]
    blocked = decision["blocked"]

    def rank(p):
        u = fmean(est[p]["utilities"])
        fee = fmean(est[p]["fees"])
        return *((fee, -u) if costs else (-u, fee)), not menu[p][2], p

    names = set(menu) - set(blocked)
    assert names <= set(est)
    for p in names:
        assert (
            not locked["epsilon"]
            or fmean(est[p]["losses"]) * locked["n"] <= locked["epsilon"] + 1e-12
        )
    for p, reason in blocked.items():
        if reason == "predicted loss above tolerance":
            assert fmean(est[p]["losses"]) * locked["n"] > locked["epsilon"] + 1e-12
    for key, group in [("selected", names), ("baseline", [p for p in names if menu[p][2]])]:
        assert min(group, key=rank, default=None) == decision[key]
    for family, choice in decision["families"].items():
        assert min((p for p in names if menu[p][1] == family), key=rank) == choice
    return names


def c_menus(out):
    cal_n = {r["task"]: int(r["n"]) for r in reader(A / "cal.csv")}
    arms = group(reader(R / "arms.csv"), "task", "case", "pool")
    cases = reader(R / "cells.csv")
    audit, scores, quality, variants, families = [], [], [], [], []
    for row in cases:
        task, case, pool = (row[k] for k in ("task", "case", "pool"))
        locked, est, meta = material(task, case, pool)
        names = verify_selection(locked, est, case)
        details = {r["program"]: r for r in arms[task, case, pool]}
        assert sorted(details) == locked["test_set"] and set(details) <= names
        assert int(row["eligible"]) == len(names)
        assert int(row["tested"]) == len(details)
        assert row["selected"] == (locked["decision"]["selected"] or "")
        assert row["baseline"] == (locked["decision"]["baseline"] or "")
        context = {
            k: row[k]
            for k in (
                "task",
                "source",
                "case",
                "pool",
                "prior",
                "n",
                "k",
                "cap_s",
                "tune_cap_s",
                "generated",
                "eligible",
                "tested",
            )
        }
        context.update(epsilon=row["epsilon"])
        audit.append(
            context
            | {
                "status": row["status"],
                "trace_sha": meta["trace_sha"],
                "forecast_sha": locked["estimates"],
                "locked_sha": meta["locked"],
            }
        )
        n = int(row["n"])
        if case in ("logical", "direct", "joint"):
            valid = [p for p, r in details.items() if r["met"] == "True"]
            valid_b = [p for p in valid if details[p]["is_baseline"] == "True"]
            q = context | {"valid": len(valid), "valid_baselines": len(valid_b)}
            for label, p in [("pick", row["selected"]), ("base", row["baseline"])]:
                q[label] = p
                if p:
                    r = details[p]
                    q[label + "_met"] = r["met"]
                    q[label + "_loss"] = r["ref_loss"]
                    q[label + "_predicted"] = r["predicted_loss"]
                    q[label + "_slack"] = float(row["epsilon"]) - float(r["predicted_loss"])
                    q[label + "_error"] = float(r["ref_loss"]) - float(r["predicted_loss"])
                    q[label + "_fee"] = r["spent_s"]
                    q[label + "_predicted_fee"] = r["predicted_s"]

            def criterion(p, details=details, case=case, n=n):
                r = details[p]
                return -float(r["spent_s"]) if case != "joint" else float(r["ref_u"]) * 1000 / n

            if valid:
                q["value"] = max(map(criterion, valid))
                if valid_b:
                    q["best_baseline"] = max(map(criterion, valid_b))
                    q["G"] = q["value"] - q["best_baseline"]
            for p, r in details.items():
                variants.append(
                    context
                    | {
                        "program": p,
                        "baseline": r["is_baseline"],
                        "selected": r["selected"],
                        **{
                            k: r[k]
                            for k in (
                                "met",
                                "predicted_loss",
                                "ref_loss",
                                "predicted_s",
                                "spent_s",
                                "ref_u",
                            )
                        },
                    }
                )
            quality.append(q)
            continue
        assert all(r["met"] == "True" for r in details.values())
        assert row["selected"] and row["baseline"]
        limited = case == "limit"
        cold = case == "cold"
        factor = 1 if limited or cold else n / cal_n[row["prior"]]
        pred = {p: math.fsum(est[p]["utilities"]) * factor for p in details}
        values = {p: to_int(r["ref_u"]) for p, r in details.items()}
        gold = {p: to_int(r["gold_u"]) for p, r in details.items()}
        baseline = [p for p, r in details.items() if r["is_baseline"] == "True"]
        scale = (1 if limited else 1000 / n) / N
        scores.append(
            diagnostic(
                context, pred, values, gold, baseline, row["selected"], row["baseline"], scale
            )
        )
        for family in sorted({r["family"] for r in details.values()}):
            fam = [p for p, r in details.items() if r["family"] == family]
            best = max(values.values())
            within = max(values[p] for p in fam)
            without = max(values[p] for p in details if p not in fam)
            families.append(
                context
                | {
                    "family": family,
                    "count": len(fam),
                    "chosen": details[row["selected"]]["family"] == family,
                    "vs_best_baseline": (within - max(values[p] for p in baseline)) * scale,
                    "leave_out": (best - without) * scale,
                    "regret_within": (within - values[locked["decision"]["families"][family]])
                    * scale,
                }
            )
    assert len(audit) == 756
    output(out, "C_identification.csv", audit)
    output(out, "C_value.csv", scores)
    output(out, "C_quality.csv", quality)
    output(out, "C_quality_arms.csv", variants)
    output(out, "C_families.csv", families)


def main(out):
    identity = check_identity()
    a_menus(out)
    c_menus(out)
    (out / "manifest.json").write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    print(
        "Static calibration and test optima, plan forecasts, outer and family selections verified."
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=False)
    main(options.out)
