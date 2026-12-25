"""Read-only verification for the Slice 2 report. No dispatch or selection.

From the repository root after verify:
    PYTHONPATH=. uv run --locked python tmps/v3-slice2-recompute.py --out runs/v3-slice2-20261225-r1
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from math import fsum
from pathlib import Path

from experiments import v3_slice1 as s1
from experiments import v3_slice2 as replay
from system.layer2.acquisition.common import digest, file_hash
from system.v2.utility import platt
from system.v3.batching import ordered_batches


def load(path):
    return json.loads(path.read_text())


def averages(counters):
    return {
        k: fsum(c.get(k, 0) for c in counters) / len(counters)
        for k in sorted(set().union(*(c.keys() for c in counters)))
    }


def metrics(row):
    result = {
        "gpu": row["exec_cost"],
        "loss": row["loss"],
        "ref": row["utility"],
        "fp": row["reference"]["fp"],
        "tp": row["reference"]["tp"],
        "cpu": row["cpu"],
        "wall": row["wall"],
        "direct": row["direct"],
        "missed_closed": row.get("closed_fn", 0),
        "group": row.get("groups", 0),
        "closed": row.get("closed", 0),
        "truncation": row.get("truncation_loss", 0),
        "repair": row.get("repaired", 0),
    }
    if row["gold"]:
        result.update(
            gold=row["gold"]["utility"], gold_tp=row["gold"]["tp"], gold_fp=row["gold"]["fp"]
        )
    if row.get("forecast") is not None:
        result["forecast"] = row["forecast"]
    if row.get("policy"):
        result.update({k: row["policy"][k] for k in ("dropped", "triggered") if k in row["policy"]})
        if "funding" in row["policy"]:
            result.update({f"fund_{k}": v for k, v in row["policy"]["funding"].items()})
    for section in ["kinds", "purposes", "tiers", "review_source"]:
        for key, value in row.get(section, {}).items():
            result[f"{section}_{key}"] = value
    return result


def summary(out, split, checks):
    cells = {}
    for code, check in checks.items():
        path = out / split / code
        records = load(path / "records.json")
        diagnostic = load(path / "planning.json")
        assert digest(records) == check["records"]
        assert digest(diagnostic) == check["plans"]
        names = diagnostic["route"]["names"]
        assert [(r["program"], r["seed"]) for r in records] == s1.product_paths(names)
        by = defaultdict(list)
        for r in records:
            assert r["audit_ok"] and r["exec_cost"] <= r["cap"]
            assert r["seed"] in s1.SEEDS and r["split"] == split
            assert r["trace"] == file_hash(s1.trace_path(path, r["program"], r["seed"]))
            assert abs(r["utility"] + r["loss"] - r["reference"]["M"]) < 1e-8
            by[r["program"]].append(metrics(r))
        cells[code] = {
            "n": diagnostic["n"],
            "cap": diagnostic["cap"],
            "traces": len(records),
            "warnings": sum(bool(r["warnings"]) for r in records),
            "timing": load(path / "timing.json"),
            "scores": {name: averages(group) for name, group in by.items()},
        }
    return cells


def components(doc):
    """Attribute every call to its original primary region and its actual width."""
    route, fees = {}, Counter()
    primary, calls = {}, Counter()
    for wave in doc["waves"]:
        tags = wave["policy"].get("bands", []) if wave.get("policy") else []
        for i, (r, o) in enumerate(
            zip(wave.get("requests", ()), wave.get("results", ()), strict=True)
        ):
            c = r["members"][0]
            if r["purpose"] in ("scan", "group"):
                for m in r["members"]:
                    assert m not in route
                    route[m] = r["kind"]
                    primary[m] = r["tier"], (tags[i] if tags else "")
            fees[route[c], r["purpose"], c] += o["charge"]
            calls[r["purpose"], r["tier"]] += 1
    assert abs(fsum(fees.values()) - doc["ledger"]["exec"]["settled"]) < 1e-7
    return route, primary, fees, calls


def signature(doc):
    return digest(
        [
            [
                (r["key"], r["purpose"], o["charge"])
                for r, o in zip(w["requests"], w["results"], strict=True)
            ]
            for w in doc["waves"]
            if w.get("requests")
        ]
        + [doc["v3"]["returned"]]
    )


def compare(out, code, name, simple, old, y, floor, prob, bandmap, price_queue):
    totals, costs = [], []
    per_seed = []
    for seed in s1.SEEDS:

        def trace(k, n, seed=seed):
            return s1.trace_read(s1.trace_path(out / "test" / k, n, seed))

        g, d, z = trace(code, name), trace(code, simple), trace(code, old)
        if code == "A":
            assert signature(d) == signature(trace("B", simple))
            assert signature(d) == signature(trace("A_mid", simple))
            assert not g["v3"]["diagnostics"]["dropped"]
        route, primary, fees, calls = components(g)
        direct, _, direct_fee, d_calls = components(d)
        old_route, _, old_fee, _ = components(z)
        assert all(k == "S0" for k in (*direct.values(), *old_route.values()))
        selected = [set(doc["v3"]["returned"]) for doc in (g, d, z)]
        inside = {c for c, x in route.items() if x != "S0"}
        if code == "A":
            assert set(route) == set(direct) == set(y)
        regions = defaultdict(Counter)
        raw_triggers = defaultdict(set)
        for (kind, purpose, c), price in fees.items():
            regions[kind][purpose] += price
            regions[kind]["paid"] += price
        for mode, mapping in [("direct", direct_fee), ("old", old_fee)]:
            for (_, purpose, c), price in mapping.items():
                regions[route.get(c, "S0")][mode] += price
        for c in y:
            r = regions[route.get(c, "S0")]
            gain = 2 if y[c] else -1
            r["delta_vs_direct"] += gain * ((c in selected[0]) - (c in selected[1]))
            r["delta_vs_old"] += gain * ((c in selected[0]) - (c in selected[2]))
            if c not in route:
                continue
            r["members"] += 1
            tier, band = primary[c]
            r["count_" + tier] += 1
            p = prob(tier, c)
            r["low_floor"] += floor(tier, c)
            if band:
                lo, hi = bandmap[tier, band]
                if lo <= p < hi:
                    raw_triggers[route[c]].add(c)
                    p = y[c]
                    r["ref_floor"] += floor(s1.REF, c)
                    r["direct_triggers"] += 1
            keep = 2 * p - (1 - p) >= 0
            r["delta_same_tier_band"] += gain * ((c in selected[0]) - keep)
            if keep and c not in selected[0]:
                r["tp_lost" if y[c] else "fp_removed"] += 1
            assert c not in selected[0] or keep
        assert len(inside) == regions["S1"]["members"] + regions["S2"]["members"]
        if code == "A":
            # Construct an attainable substitution for the S2 blocks only.
            # Keep every other wave and the exact original reference queue.
            # The S2 members of a tier form a separate fixed S0 queue.
            actual = {c for kind, t, c in fees if kind == "S2" and t == "upgrade"}
            assert raw_triggers["S2"] == actual
            alt = defaultdict(list)
            for c, (t, _) in primary.items():
                if route[c] == "S2":
                    alt[t].append(c)
            item = regions["S2"]
            assert not item["tp_lost"] and not item["fp_removed"]
            item["direct_dp"] = fsum(price_queue(t, ids) for t, ids in alt.items())
            item["dp_premium"] = item["group"] + item["verify"] - item["direct_dp"]
            assert item["dp_premium"] > 0
        for r in regions.values():
            r["saved_vs_floor"] = r["low_floor"] + r["ref_floor"] - r["paid"]
            r["premium_vs_direct"] = r["paid"] - r["direct"]
            r["premium_vs_old"] = r["paid"] - r["old"]
        assert (
            abs(
                fsum(r["premium_vs_direct"] for r in regions.values())
                - (g["ledger"]["exec"]["settled"] - d["ledger"]["exec"]["settled"])
            )
            < 1e-6
        )
        by_region = {k + "." + s: v for k, r in regions.items() for s, v in r.items()}
        totals.append(by_region)
        costs.append(
            {
                k + "." + s: v
                for k, m in (("group", fees), ("direct", direct_fee), ("old", old_fee))
                for s, v in (
                    (sub, fsum(x for (_, t, _), x in m.items() if t == sub))
                    for sub in ("scan", "group", "verify", "upgrade")
                )
            }
        )
        per_seed.append(
            {
                a + "." + b + "." + c: v
                for a, m in (("group", calls), ("direct", d_calls))
                for (b, c), v in m.items()
            }
        )
    return averages(totals) | averages(costs) | averages(per_seed)


def diagnostics(out):
    surface = s1.HardwareCostSurface.load(s1.pilot.SURFACE)
    data = s1.pilot.task_data(s1.A.task, "test", surface)
    cat = s1.pilot.catalog_for(data.task)
    prices = s1.Prices(surface.call_cost)
    direct = {(a.tier, a.members[0]): a for a in data.bundle.actions if a.kind == "S0"}
    keys = {a.key for a in direct.values()}
    raw = {}
    for o in data.bundle.observations:
        if o.key in keys:
            assert not o.invalid and not o.overflow and not o.error and len(o.probabilities) >= 2
            raw[o.key] = o.probabilities[1]
    assert raw.keys() == keys
    y = {c: int(raw[a.key] >= 0.5) for (t, c), a in direct.items() if t == s1.REF}

    @lru_cache(None)
    def floor(t, c):
        return min(prices(direct[t, c], w) for w in range(1, 65))

    def prob(t, c):
        return y[c] if t == s1.REF else platt(raw[direct[t, c].key], *cat.platt_ab(t))

    def price_queue(t, ids):
        queue = [direct[t, c] for c in ids]
        bound = fsum(prices.upper(a) for a in queue) + 1
        quote = ordered_batches(queue, prices, bound)
        assert quote.count == len(queue)
        return quote.cost

    result = {}
    for code in ("A", "C"):
        diag = load(out / "test" / code / "planning.json")
        bands = {
            (t, b["name"]): (b["low"], b["high"])
            for t, items in diag["tables"]["None"]["bands"].items()
            for b in items
        }
        for name in diag["route"]["names"]:
            if not name.startswith("mix_group"):
                continue
            simple = "mix_direct/residual" if code == "A" else "mix_direct"
            old = (
                "B_opt_batch/loss_band_tdec_2b_lexical" if code == "A" else "B_opt_batch/lexical_2b"
            )
            result[code + "_" + name] = compare(
                out, code, name, simple, old, y, floor, prob, bands, price_queue
            )
    return result


def compare_original(original, out):
    """The initial baseline field used registration order for the backup.

    Reconcile every common score and the complete selection across that fix.
    Timings, and therefore the checksum of a trace containing them, can change.
    """
    before, after = (load(path / "selection.json") for path in (original, out))
    assert before["choices"] == after["choices"] and before["caps"] == after["caps"]
    a, b = (load(path / "manifest.json")["inputs"] for path in (original, out))
    source = "experiments/v3_slice2.py"
    assert file_hash(original / "frozen" / source) == a["sha256"][source]
    assert {k for k in a["sha256"] if a["sha256"][k] != b["sha256"][k]} == {source}
    assert a.keys() == b.keys() and all(a[k] == b[k] for k in a if k != "sha256")

    def clean(records):
        return {
            (r["program"], r["seed"]): {
                k: v for k, v in r.items() if k not in ("trace", "cpu", "wall")
            }
            for r in records
        }

    for phase in ("cal", "test"):
        for key, choice in before["choices"].items():
            first, final = (path / phase / key for path in (original, out))
            x, y = (clean(load(path / "records.json")) for path in (first, final))
            assert y.keys() <= x.keys() and all(x[k] == v for k, v in y.items())
            if phase == "cal":
                assert x == y
                assert load(first / "planning.json") == load(final / "planning.json")
            else:
                route = load(final / "planning.json")["route"]
                assert route["baseline"] == choice["baseline"]
                assert route["selected"] == choice["selected"]
                assert route["names"] == choice["requested"]
                for n, _ in x.keys() - y.keys():
                    assert n == choice["backups"][0] and n not in choice["requested"]


def compare_slice_one(r3, out):
    """Every common test baseline must match at the physical request level."""
    count = 0
    for key in s1.CASES:
        a, b = (p / "test" / key for p in (r3, out))
        first, later = (
            {(r["program"], r["seed"]) for r in load(p / "records.json")} for p in (a, b)
        )
        for name, seed in sorted(first & later):
            before, after = (s1.trace_read(s1.trace_path(p, name, seed)) for p in (a, b))
            assert signature(before) == signature(after)
            count += 1
    assert count == 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--r3", type=Path)
    args = parser.parse_args()
    out = args.out
    cal = replay.check_lock(out, replay.identity())
    test = load(out / "results.json")
    assert test["inputs"] == cal["inputs"]
    if args.initial:
        compare_original(args.initial, out)
    if args.r3:
        compare_slice_one(args.r3, out)
    report = {
        "cal": summary(out, "cal", cal["checks"]),
        "test": summary(out, "test", test["checks"]),
        "attribution": diagnostics(out),
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
