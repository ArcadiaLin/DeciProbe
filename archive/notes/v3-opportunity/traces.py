"""Inspect already sealed full-pool paths. Never read new DM responses."""

import argparse
from pathlib import Path

import numpy as np
from certificates import analyze
from common_law import certificate
from library import CASE, SEEDS, A, C, N, R, group, material, output, reader, sha, to_int
from resources import reach, tradeoff

from experiments.v3_unified.common import records
from experiments.v3_unified.metrics import returns
from experiments.v3_unified.public import menu_digest, public
from experiments.v3_unified.results import _evaluation


def pack(paths, y, gold, info):
    n = len(y)
    counts = np.zeros(n, dtype=np.int64)
    refs = np.zeros(n, dtype=bool)
    assert sorted(p["seed"] for p in paths) == list(SEEDS)
    fp = CASE[info["case"]].fp
    for p in paths:
        assert p["status"] == "frozen" and p["verified"] and p["spent"] <= p["cap"]
        assert p["n"] == n and returns(p["result"]) == p["returned"]
        idx = np.array(p["result"], dtype=int)
        assert len(idx) == len(set(idx)) and np.all((idx >= 0) & (idx < n))
        counts[idx] += 1
        for kind, tier, _, ids, *_ in p["waves"]:
            if kind == "S0" and tier == 3:
                refs[ids] = True
        for label, vec in (("ref", y), ("gold", gold)):
            tp = int(vec[idx].sum())
            slots = min(int(vec.sum()), p["limit"] or n)
            u = (2 + fp) * tp - fp * len(idx) - slots
            assert u == p[label]["u"] and slots - u == p[label]["loss"]
    for tag in ("ref", "gold"):
        assert sum(p[tag]["u"] for p in paths) == to_int(info[tag + "_u"])
    return counts, refs


def add(rows, strata, context, d, coeff, y, known, prices, scale):
    audit, witnesses = analyze(d, coeff, y, known, prices, scale)
    cap = context["cap_ns"]
    if "upper_ns" in audit:
        audit["lower_share"] = audit["lower_ns"] / cap
        audit["upper_share"] = audit["upper_ns"] / cap
        if context["tune_ns"]:
            audit["tune_excluded"] = audit["lower_ns"] > context["tune_ns"]
            audit["serial_tune_excluded"] = audit["lower_serial_ns"] > context["tune_ns"]
    rows.append(context | audit)
    for witness in witnesses:
        strata.append(
            {k: context[k] for k in ("task", "case", "cell", "contrast") if k in context} | witness
        )


def physical(data, labels, source):
    # Relax width and tier compatibility. A returned TP still needs S0.
    # An optional group can cover each of its members for a fractional share.
    menu = data.menu
    unit = np.minimum.reduce([v.min(1) for v in menu.costs.values()])
    logical = unit.copy()
    if menu.groups and menu.groups.members:
        share = np.minimum.reduce([v.min(1) for v in menu.groups.costs.values()])
        for cost, members in zip(share, menu.groups.members, strict=True):
            ids = list(members)
            logical[ids] = np.minimum(logical[ids], cost // len(ids))
    q = {
        "task": data.info["task"],
        "source": source,
        "n": menu.n,
        "direct_lb_ns": int(unit.sum()),
        "logical_lb_ns": int(logical.sum()),
        "ref_32_ns": int(data.basis[3]),
        "low_32_ns": int(data.basis[0]),
    }
    for name, y in labels.items():
        m = int(y.sum())
        q[name + "_m"] = m
        for r in (15, 30, 60):
            budget = data.basis[0] * r // 100
            count = int(np.sort(unit[y == 1]).cumsum().searchsorted(budget, side="right"))
            q[f"{name}_affordable_{r}"] = count
    return q, unit, logical


def inspect(out):
    selection = group([r for r in reader(R / "cells.csv") if r["pool"] == "all"], "task", "case")
    arms = group([r for r in reader(R / "arms.csv") if r["pool"] == "all"], "task", "case")
    controls = group(
        [
            r
            for r in reader(R / "controls.csv")
            if r["pool"] == "all" and not r["contrast"].startswith("selected__")
        ],
        "task",
        "case",
    )
    n_cal = {r["task"]: int(r["n"]) for r in reader(A / "cal.csv")}
    tariffs = group(reader(A / "test.csv"), "task")
    rows, strata, bounds, prices, envelopes = [], [], [], [], []
    for task in sorted(n_cal):
        data, layout = public(task, reductions=True)
        direct, _ = public(task, reductions=False)
        hashes = [menu_digest(data.menu, layout), menu_digest(direct.menu, None)]
        price = data.menu.costs[3]
        truth = {
            k: np.array([v[i] for i in range(data.menu.n)], dtype=np.int64)
            for k, v in _evaluation(task).items()
        }
        y, gold = truth["ref"], truth["gold"]
        assert np.isin(y, (0, 1)).all() and np.isin(gold, (0, 1)).all()
        n = len(y)
        stat, unit, logic = physical(data, truth, selection[task, "bal"][0]["source"])
        prices.append(
            tradeoff(
                data.menu,
                unit,
                logic,
                stat["source"],
                task,
                data.basis[3],
                data.basis[0],
                tariffs[task,],
            )
        )
        bounds.append(stat)
        for case in CASE:
            (primary,) = selection[task, case]
            locked, _, meta = material(task, case, "all")
            assert locked["public"] == hashes[int(case == "cold")]
            path = C / "test" / task / (CASE[case].key + "__all.jsonl.gz")
            assert sha(path) == meta["trace_sha"]
            if not primary["selected"]:
                assert not locked["test_set"] and not meta["rows"]
                continue
            stored = list(records(path))
            for p, want in zip(stored, meta["rows"], strict=True):
                assert all(p[key] == val for key, val in want.items())
            by = group(stored, "program")
            info = {r["program"]: r for r in arms[task, case]}
            assert sorted(info) == locked["test_set"]
            packed = {p: pack(by[p,], y, gold, info[p]) for p in info}
            shared = {
                "task": task,
                "source": primary["source"],
                "case": case,
                "n": n,
                "cap_ns": locked["cap"],
                "tune_ns": locked["tune_limit"],
            }
            if case in ("logical", "direct", "joint"):
                # Double and center between consecutive integer losses. Both
                # directions then have a strictly positive distance to zero.
                for contrast, field in (
                    ("quality_chosen", "selected"),
                    ("quality_baseline", "baseline"),
                ):
                    p = primary[field]
                    if not p:
                        continue
                    cnt, known = packed[p]
                    fp = CASE[case].fp
                    loss = to_int(info[p]["ref_loss"])
                    budget = N * n * CASE[case].epsilon_pct // 100
                    assert loss == int((2 * (N - cnt) * y + fp * cnt * (1 - y)).sum())
                    d = 2 * (budget - loss) + 1
                    assert (d > 0) == (info[p]["met"] == "True")
                    coeff = 2 * (fp * cnt - 2 * (N - cnt))
                    context = shared | {
                        "contrast": contrast,
                        "first": p,
                        "second": "epsilon",
                        "epsilon": locked["epsilon"],
                        "loss": loss / N,
                        "pred_margin": locked["epsilon"] - float(info[p]["predicted_loss"]),
                    }
                    add(rows, strata, context, d, coeff, y, known, price, 2 * N)
                continue
            candidates = sorted(packed)
            result = certificate(
                [packed[p][0] for p in candidates],
                np.logical_or.reduce([packed[p][1] for p in candidates]),
                y,
                [info[p]["is_baseline"] == "True" for p in candidates],
                candidates.index(primary["selected"]),
            )
            envelopes.append(shared | result)
            names = [primary | {"contrast": "selected__baseline"}, *controls[task, case]]
            for pair in names:
                p, q = pair["selected"], pair["baseline"]
                a, paid_a = packed[p]
                b, paid_b = packed[q]
                diff = a - b
                paid = paid_a | paid_b
                assert CASE[case].fp == 1
                d = int(diff @ (3 * y - 1))
                g = int(diff @ (3 * gold - 1))
                assert d == to_int(pair["delta_ref_u"]) and g == to_int(pair["delta_gold_u"])

                def forecast(program, case=case, info=info, n=n, primary=primary):
                    if case == "cold":
                        return float(info[program]["predicted_empty_increment"])
                    return float(info[program]["predicted_source_utility"]) * (
                        1 if case == "limit" else n / n_cal[primary["prior"]]
                    )

                context = shared | {
                    "contrast": pair["contrast"],
                    "first": p,
                    "second": q,
                    "pred_margin": forecast(p) - forecast(q),
                    "gold_diff": g / N,
                    "paid_first": int(paid_a.sum()),
                    "paid_second": int(paid_b.sum()),
                    "fee_diff_s": float(info[p]["spent_s"]) - float(info[q]["spent_s"]),
                }
                add(rows, strata, context, d, 3 * diff, y, paid, price, N)
        print(task, len(rows), len(strata), flush=True)
    output(out, "C_tests.csv", rows)
    output(out, "C_witnesses.csv", strata)
    output(out, "physical.csv", bounds)
    reach(out, bounds, arms, prices)
    output(out, "C_common.csv", envelopes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args()
    opts.out.mkdir(exist_ok=False, parents=True)
    inspect(opts.out)
