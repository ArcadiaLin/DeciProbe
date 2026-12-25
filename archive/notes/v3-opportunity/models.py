"""Paired-output sensitivity for A and the existing stop/strata supplement M."""

import argparse
from pathlib import Path

import numpy as np
from library import SEEDS, A, N, digest, group, output, read, reader, sha, to_int
from traces import add

from experiments.v3_unified.audit_surfaces import data, price_lookup, verify_artifacts
from experiments.v3_unified.common import records
from experiments.v3_unified.metrics import returns

M = Path("runs/v3-unified-model-choice-20261225-r1")


def recover(paths, posterior, orders, n, fp):
    # Recover only the outputs needed for the paired tests from the saved
    # queue lengths. No optimization, new cost estimate or candidate replay.
    counts = np.zeros(n, dtype=np.int64)
    paid = np.zeros(n, dtype=bool)
    assert sorted(r["seed"] for r in paths) == list(SEEDS)
    by_seed = {}
    for r in paths:
        ids = orders[r["seed"], r["program"].split("-")[0]][: r["count"]]
        p = np.empty(len(ids))
        k = len(r["tiers"])
        for i, (tier, widths, _) in enumerate(r["parts"]):
            lane = ids[i::k]
            assert tier == r["tiers"][i] and sum(widths) == len(lane)
            p[i::k] = posterior[tier, lane]
            if tier == 3:
                paid[lane] = True
        u = 2 * p - fp * (1 - p)
        eligible = np.flatnonzero(u >= 0)
        ranked = np.lexsort((ids[eligible], -u[eligible]))
        result = ids[eligible[ranked[: r["limit"]]]]
        assert returns(result) == r["returned"]
        counts[result] += 1
        by_seed[r["seed"]] = (ids, result, r["limit"])
    return counts, paid, by_seed


def saved(paths, n):
    count = np.zeros(n, dtype=np.int64)
    paid = np.zeros(n, dtype=bool)
    assert sorted(r["seed"] for r in paths) == list(SEEDS)
    by_seed = {}
    for r in paths:
        assert returns(r["result"]) == r["returned"] and r["status"] == "frozen"
        count[r["result"]] += 1
        dispatched = np.asarray([i for part in r["parts"] for i in part[3]], dtype=int)
        by_seed[r["seed"]] = (dispatched, np.asarray(r["result"], dtype=int), r["limit"])
        for tier, _, _, ids in r["parts"]:
            if tier == 3:
                paid[ids] = True
    return count, paid, by_seed


def pair(rows, witnesses, context, x1, x2, y, z, prices, fp, expected):
    a, pa, first = x1
    b, pb, second = x2
    diff = a - b
    coeff = (2 + fp) * diff
    d = int(coeff @ y - fp * diff.sum())
    g = int(coeff @ z - fp * diff.sum())
    assert d == expected[0] and g == expected[1]
    totals = np.zeros(5, dtype=np.int64)
    gains = (2 + fp) * y - fp
    on_a = np.zeros(len(y), dtype=bool)
    on_b = np.zeros(len(y), dtype=bool)
    for s in SEEDS:
        ia, ra, k = first[s]
        ib, rb, lmt = second[s]
        assert k == lmt
        on_a[ia] = True
        on_b[ib] = True
        assert on_a.sum() == len(ia) and on_b.sum() == len(ib)
        assert on_a[ra].all() and on_b[rb].all()
        common = int(gains[ra[on_b[ra]]].sum() - gains[rb[on_a[rb]]].sum())
        new = int(gains[ra[~on_b[ra]]].sum())
        removed = -int(gains[rb[~on_a[rb]]].sum())
        potential = 2 * (min(k or len(y), int(y[ia].sum())) - min(k or len(y), int(y[ib].sum())))
        totals += [common, new, removed, potential, len(ia) - len(ib)]
        on_a[ia] = False
        on_b[ib] = False
    assert totals[:3].sum() == d
    context.update(
        common=totals[0] / N,
        new=totals[1] / N,
        removed=totals[2] / N,
        supply=totals[3] / N,
        correction=(d - totals[3]) / N,
        volume=totals[4] / N,
        gold_diff=g / N,
        paid_first=int(pa.sum()),
        paid_second=int(pb.sum()),
    )
    add(rows, witnesses, context, d, coeff, y, pa | pb, prices, N)


def inspect(static, out):
    index = group([r for r in reader(static / "A_value.csv") if r["pool"] == "all"], "task", "cell")
    inventory, _, _ = verify_artifacts(A)
    test = group(reader(A / "test.csv"), "task", "cell")
    cal = group(reader(A / "cal.csv"), "task", "cell")
    lm = read(M / "test.lock.json")
    for lock in (lm, read(M / "cal.lock.json")):
        for path, signature in lock["outputs"].items():
            assert sha(M / path) == signature
    assert lm["cal"] == digest(read(M / "cal.lock.json"))
    choices = read(M / "selection.json")
    rows, witnesses = [], []
    for info in sorted(inventory, key=lambda r: r["task"]):
        if info["split"] != "test":
            continue
        task = info["task"]
        n = int(info["candidates"])
        tokens, p, labels, orders = data(info)
        y, z = (labels[key].astype(np.int64) for key in ("ref", "gold"))
        price = price_lookup()[3][:, tokens[3]].T
        paths = group(records(A / f"test-{task}.jsonl.gz"), "cell", "program")
        alt = group(records(M / f"locked-{task}.jsonl.gz"), "cell", "side")
        for cell, choice in sorted(choices[task].items()):
            case = cell.split("-")[0]
            if case == "epsilon":
                continue
            fp = 5 if case == "hp" else 1
            vals = {r["program"]: r for r in test[task, cell]}
            before = {r["program"]: r for r in cal[task, cell]}
            context = {
                "task": task,
                "source": info["source"],
                "case": case,
                "cell": cell,
                "n": n,
                "cap_ns": next(iter(vals.values()))["cap_ns"],
                "tune_ns": 0,
            }
            context["cap_ns"] = int(context["cap_ns"])
            multiple = 1 if case == "limit" else n / int(next(iter(before.values()))["n"])
            cache = {}

            def retrieve(name, cache=cache, paths=paths, cell=cell, p=p, orders=orders, n=n, fp=fp):
                if name not in cache:
                    cache[name] = recover(paths[cell, name], p, orders, n, fp)
                return cache[name]

            for r in index[task, cell]:
                single = r["comparison"] == "tiers_vs_08"
                names = [
                    v
                    for v in vals
                    if vals[v]["tiers"] == "0" or (not single and len(vals[v]["tiers"]) == 1)
                ]
                # Any tied test champion suffices for the frontier comparison.
                # Use calibration score, then program ID to pick a representative.
                champ = min(
                    names, key=lambda v: (-to_int(vals[v]["ref_u"]), -to_int(before[v]["ref_u"]), v)
                )
                pairs = [("selected", r["selected_program"], r["base_program"])]
                if float(r["G"]) > 0:
                    pairs.append(("frontier", r["test_winner"], champ))
                for rule, first, second in pairs:
                    expected = tuple(
                        to_int(vals[first][k]) - to_int(vals[second][k])
                        for k in ("ref_u", "gold_u")
                    )
                    if rule == "frontier":
                        assert expected[0] > 0
                    meta = context | {
                        "contrast": r["comparison"] + "/" + rule,
                        "first": first,
                        "second": second,
                        "pred_margin": multiple
                        * (float(before[first]["ref_u"]) - float(before[second]["ref_u"])),
                    }
                    pair(
                        rows,
                        witnesses,
                        meta,
                        retrieve(first),
                        retrieve(second),
                        y,
                        z,
                        price,
                        fp,
                        expected,
                    )
            base, chosen = choice["base"], choice["selected"]
            if base == chosen:
                base_paths = chosen_paths = alt[cell, "both"]
            else:
                base_paths = alt[cell, "base"]
                chosen_paths = alt[cell, "selected"]

            def label(r):
                return f"{r['order']}/{r['rule']}/{r['grades']}/{r['cut']}"

            meta = context | {
                "contrast": "M/selected",
                "first": label(chosen),
                "second": label(base),
                "pred_margin": multiple * (chosen["utility"] - base["utility"]) / N,
            }
            expected = tuple(
                sum(int(r[k]) for r in chosen_paths) - sum(int(r[k]) for r in base_paths)
                for k in ("ref_u", "gold_u")
            )
            pair(
                rows,
                witnesses,
                meta,
                saved(chosen_paths, n),
                saved(base_paths, n),
                y,
                z,
                price,
                fp,
                expected,
            )
        print(task, len(rows), len(witnesses), flush=True)
    output(out, "model_tests.csv", rows)
    output(out, "model_witnesses.csv", witnesses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--static", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args()
    opts.out.mkdir(exist_ok=False, parents=True)
    inspect(opts.static, opts.out)
