"""Check locked Slice 3 paths without importing the planners, V2, or eval.

PYTHONPATH=. uv run --locked python tmps/v3-slice3-recompute.py --jobs 12
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import random
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from math import exp, fsum, isclose, log
from pathlib import Path
from statistics import mean

import pyarrow as pa
import pyarrow.parquet as pq

from system.hardware_cost import HardwareCostSurface

ROOT = Path("runs/v3-slice3-20261225-r1")
WA = Path("runs/main4/workload-a-v1")
CAT = Path("runs/main4/portable-a-v1/bundle/metadata/catalog")
HW = Path("runs/calibration/hardware-cost-surface-v2")
LO, REF = "tdec_0p8b", "tdec_9b"
SEEDS = list(range(20261211, 20261216))
PINS = {
    "manifest": "09518c3fd546208889a9777c164752b5604fb9e97800795b2a409f3201562699",
    "selection": "084a33d8afba43e5caf2bfab2a8bcc348ab29900688c9e80ca1ee0a952d93f7d",
    "results": "6b9a4158a78cedff299c2835d318b0b74d6380cfac0992cc084d8843aa0b662e",
}


def load(path):
    return json.loads(path.read_bytes())


def digest(item):
    data = json.dumps(
        item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(data.encode()).hexdigest()


def sha(file):
    with file.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
        return h.hexdigest()


def table(task, split, kind, field):
    rows = pq.read_table(
        WA / kind / f"{task}.parquet",
        columns=["candidate_id", field],
        filters=[("split", "=", split)],
    ).to_pylist()
    out = {r["candidate_id"]: r[field] for r in rows}
    assert len(rows) == len(out)
    return out


def read_inputs(task, split, checks):
    global _task, _gold, _ref, _surface, _points, _platt, _entities, _groups
    global _bm25, _incident, _folds
    _task = task
    _platt = load(CAT / f"{task}.json")["platt"]
    _surface = HardwareCostSurface.load(HW)
    rows = WA / "snapshot" / f"{task}.jsonl"
    assert sha(rows) == checks["receipts"][task]
    _ref, _points, _groups = {}, {}, set()
    with rows.open() as handle:
        for line in handle:
            a = json.loads(line)
            if a["split"] != split:
                continue
            t = a["tier"]
            if a["structure"] == "S0":
                c = a["candidate_id"]
                assert (c, t) not in _points and a["fingerprint"] and 0 < a["prompt_tokens"] < 32768
                _points[c, t] = a["prob_true"], a["prompt_tokens"]
                if t == REF:
                    _ref[c] = int(a["prob_true"] >= 0.5)
            elif a["structure"] in ("S1", "S2") and t == LO:
                _groups.add((a["structure"], tuple(a["member_item_ids"])))
    _gold = {} if split == "cal" else table(task, split, "eval_labels", "label")
    if split == "test":
        assert _gold.keys() == _ref.keys() and set(_gold.values()) == {0, 1}
    _entities = table(task, split, "features", "source_candidate_key")
    assert _entities.keys() == _ref.keys()
    _bm25 = table(task, split, "features", "bm25")
    _incident = {
        c: tuple(sorted(pair.split("::"))) if task == "movie_opposite" else (pair.split("::")[0],)
        for c, pair in _entities.items()
    }
    units = {
        c: ends[0].rsplit(":", 1)[0] if task == "movie_opposite" else ends[0]
        for c, ends in _incident.items()
    }
    rank = sorted(set(units.values()), key=lambda x: sha256(x.encode()).hexdigest())
    idx = {u: i % 5 if split == "cal" else 0 for i, u in enumerate(rank)}
    _folds = {c: idx[u] for c, u in units.items()}
    price.cache_clear()


@lru_cache(maxsize=200_000)
def price(t, tokens, w):
    return _surface.call_cost(t, "S0", tokens, w)


def posterior(t, q, coefficients=None):
    if t == REF:
        return int(q >= 0.5)
    a, b = (_platt if coefficients is None else coefficients)[t]
    x = min(1 - 1e-6, max(1e-6, q))
    u = a * log(x / (1 - x)) + b
    if u < 0:
        return exp(u) / (1 + exp(u))
    return 1 / (1 + exp(-u))


def same(a, b):
    assert isclose(a, b, rel_tol=1e-12, abs_tol=1e-8), (a, b)


def point_value(ids, labels, f):
    tp = sum(labels[c] for c in ids)
    return (2 + f) * tp - f * len(ids)


def integral(k, fixed, offers):
    """Integrate min(K, count above threshold), using ordinary PGF convolution."""
    if k is None:
        return fsum(fixed) + fsum(p * g for p, g in offers)
    previous = total = 0
    for threshold in sorted({v for v in fixed if v > 0} | {g for _, g in offers if g > 0}):
        certain = sum(g >= threshold for g in fixed)
        pmf = [1.0]
        if certain < k:
            for p, g in offers:
                if g >= threshold:
                    nxt = [0.0] * (len(pmf) + 1)
                    for j, mass in enumerate(pmf):
                        nxt[j] += (1 - p) * mass
                        nxt[j + 1] += p * mass
                    pmf = nxt
        total += (threshold - previous) * fsum(min(k, certain + j) * m for j, m in enumerate(pmf))
        previous = threshold
    return total


def quotes(doc, k, f, name, tables):
    """Rebuild received entity signals from scratch in a per-endpoint dictionary."""
    effects = defaultdict(dict)
    low, gains = {}, {}
    total = summed = 0.0
    count = 0
    for w in doc["waves"]:
        qs = w.get("requests", ())
        if not qs:
            continue
        count += 1
        old = sorted((g for g in gains.values() if g >= 0), reverse=True)[:k]
        mu = old[-1] if k and len(old) == k else 0
        same(w["policy"]["mu"], mu)
        touches = {q["members"][0] for q in qs}
        kept = [g for c, g in gains.items() if c not in touches and g >= 0]
        offers = []
        uncut = 0
        cells = {}
        for req in qs:
            (c,) = req["members"]
            t = req["tier"]
            tbl = tables[_folds[c]]
            table_data = tbl["estimate"]
            x = _bm25[c]
            bucket = 0 if x <= 0 else 1 + sum(x > cut for cut in table_data["cuts"])
            cell = table_data["strata"].get(str(bucket), table_data["root"])
            cells[c] = cell, tbl
            if c in gains:
                assert t == REF and c in low
                trial, increment = low[c], 2
                others = sorted((g for j, g in gains.items() if c != j and g >= 0), reverse=True)
                m = others[k - 1] if k and len(others) >= k else 0
                uncut += trial * (2 - m) - max(0, gains[c] - m)
            else:
                prior = cell["prior"]
                if name.startswith("Route/online"):
                    for u in _incident[c]:
                        terms = effects[u].values()
                        prior += fsum(z for z, _ in terms) / (1 + fsum(v for _, v in terms))
                    prior = max(0, min(1, prior))
                response = cell["response"][t]
                trial = (1 - prior) * response["rate0"] + prior * response["rate1"]
                umean = (1 - prior) * response["gain0"] + prior * response["gain1"]
                increment = min(2, umean / trial) if trial else 0
                uncut += trial * max(increment - mu, 0)
            offers.append((trial, increment))
        delta = integral(k, kept, offers) - fsum(old)
        same(w["policy"]["delta"], delta)
        same(w["policy"]["summed"], uncut)
        total += delta
        summed += uncut
        for req, receipt in zip(qs, w["results"], strict=True):
            (c,) = req["members"]
            t = req["tier"]
            cell, tbl = cells[c]
            score = posterior(t, receipt["q"])
            gains[c] = 2 * score - f * (1 - score)
            if t != REF:
                low[c] = score
            else:
                low.pop(c, None)
            noise = tbl["estimate"]["noise"][t]
            weight = noise["weight"]
            z = 0
            if weight:
                signal = posterior(t, receipt["q"], tbl["platt"])
                z = weight * (signal - cell["center"][t]) / noise["slope"]
            for entity in _incident[c]:
                effects[entity][c] = (z, weight)
    return count, total, summed


def reference_tail(doc, seed, spent):
    """Reprice the *declared* unexecuted 9B lexical suffix without reading its results."""
    ids = sorted(_bm25)
    random.Random(seed).shuffle(ids)
    ids.sort(key=lambda c: -_bm25[c])
    (stage,) = doc["v3"]["stages"]
    costs = []
    i = 0
    for width in stage["widths"]:
        costs.append(fsum(price(REF, _points[c, REF][1], width) for c in ids[i : i + width]))
        i += width
    executed = [w for w in doc["waves"] if w.get("requests")]
    taken = [q["members"][0] for w in executed for q in w["requests"]]
    assert taken == ids[: len(taken)] and i == stage["count"]
    assert [len(w["requests"]) for w in executed] == stage["widths"][: len(executed)]
    same(fsum(costs), stage["cost"])
    same(fsum(costs[: len(executed)]), spent)
    return {
        "scheduled": i,
        "taken": len(taken),
        "charged": spent,
        "avoided": fsum(costs[len(executed) :]),
    }


def run_one(job):
    folder, k, f, r, case, tables = job
    name, seed = r["program"], r["seed"]
    path = folder / f"{name.replace('/', '--')}-{seed}.trace"
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == r["trace"]
    d = json.loads(
        pa.decompress(
            raw[8:], decompressed_size=int.from_bytes(raw[:8], "big"), codec="zstd", asbytes=True
        )
    )
    conf = d["config"]["contract"]
    assert (conf["limit"], conf["l_fp"], conf["r_tp"], conf["l_fn"]) == (k, f, 1, 1)
    assert conf["reference"] == {
        "tier": REF,
        "threshold": 0.5,
        "tie_rule": "ge",
        "protocol": "D2_famB_g5",
    }
    assert not (d["overruns"] or d["unverified"] or d["unfulfilled"])
    paid, gids, calls, first = {}, set(), [], None
    charges, per_tier, events = [], Counter(), Counter()
    members = 0
    screen = Counter()
    # Independently compute the most that a hypothetical perfectly faithful
    # gate could remove from the fixed paid order. Never execute these groups.
    screen_groups = r["split"] == "test" and name == "Route/online" and case in ("B", "G")
    dynamic = set()
    parts = {c: Counter() for c in ("ref", "gold")}
    for iw, w in enumerate(d["waves"], 1):
        qs = w.get("requests", [])
        if not qs:
            continue
        widths = Counter(x["tier"] for x in qs)
        assert len(qs) <= 64 and w["wave"] == iw
        calls.append([a["key"] for a in qs])
        before = set(gids)
        fees = {}
        touched = set()
        kind = None
        for q, a in zip(qs, w["results"], strict=True):
            t = q["tier"]
            (c,) = q["members"]
            assert q["kind"] == "S0" and c not in touched and q["account"] == "exec"
            assert q["key"] == a["key"] and a["valid"] and not q["extra"]
            touched.add(c)
            kind = "seat" if c in before else "bench" if c in paid else "scan"
            if name.startswith(("Route/", "Ref/")):
                assert kind == w["policy"]["source"]
            if c in paid:
                assert q["purpose"] == "upgrade" and t == REF and paid[c][0] != REF
            else:
                assert q["purpose"] == "scan"
                members += 1
            events[kind] += 1
            per_tier[t] += 1
            prob, tokens = _points[c, t]
            assert a["q"] == prob
            fee = price(t, tokens, widths[t])
            same(a["charge"], fee)
            fees[c] = fee
            p = posterior(t, prob)
            paid[c] = (t, 2 * p - f * (1 - p))
        amt = fsum(fees.values())
        same(w["ledger_reserved"]["exec"]["new"], amt)
        same(w["ledger_reserved"]["exec"]["settled"], fsum(charges))
        charges.append(amt)
        same(w["ledger"]["exec"]["settled"], fsum(charges))
        assert fsum(charges) <= r["cap"] + 1e-8
        result = [
            c
            for c, g in sorted(
                ((c, g) for c, (_, g) in paid.items() if g >= 0),
                key=lambda item: (-item[1], item[0]),
            )[:k]
        ]
        gids = set(result)
        assert w["returned_added"] == sorted(gids - before)
        assert w["returned_removed"] == sorted(before - gids)
        if first is None and k and len(gids) == k:
            first = gids.copy()
            assert digest(sorted(first)) == r["first_set"] and digest(calls) == r["first_requests"]
            same(fsum(charges), r["first_bill"])
        elif first is not None and name.startswith("Route/"):
            for lab, y in (("ref", _ref), ("gold", _gold)):
                if y:
                    parts[lab][kind] += point_value(gids, y, f) - point_value(before, y, f)
        if screen_groups:
            assert set(widths) == {LO} and kind == "scan"
            cut, grouped, required = [], set(), set()
            pools = defaultdict(list)
            for q in qs:
                (c,) = q["members"]
                pools[_entities[c].split("::", 1)[0]].append(c)
            for ids in pools.values():
                for i in range(0, len(ids), 8):
                    block = tuple(ids[i : i + 8])
                    if iw > 1 and len(block) > 1:
                        dynamic.add(block)
                        cut.append(block)
                        grouped.update(block)
                        screen["groups"] += 1
                        screen["in_groups"] += len(block)
                        m = len(gids.intersection(block))
                        screen[f"hits_{min(2, m)}"] += 1
                        for c in block:
                            if m == 0:
                                screen["skip_s1"] += 1
                                screen["gross_s1"] += fees[c]
                            if m == 0 or (m == 1 and c not in gids):
                                screen["skip_s2"] += 1
                                screen["gross_s2"] += fees[c]
                            else:
                                required.add(c)
            # Keep the same paid scan list and terminal positive members.
            # S1 needs every member for >=1 positive. S2 may buy just one
            # witness for singletons. Both gates cost at least one token.
            singles = touched - grouped
            width = len(cut) + len(singles)
            per_item = {
                c: min(price(LO, _points[c, LO][1], j) for j in range(1, 65)) for c in touched
            }
            for gate in ("S1", "S2"):
                needed = (
                    required
                    if gate == "S2"
                    else {c for b in cut if gids.intersection(b) for c in b}
                )
                minimum = min(_surface.call_cost(LO, gate, 1, j) for j in range(1, 65))
                screen["all_" + gate] += (
                    amt - fsum(per_item[c] for c in singles | needed) - len(cut) * minimum
                )
                screen["subset_" + gate] += (
                    amt
                    - fsum(per_item.values())
                    + fsum(
                        max(0, fsum(per_item[c] for c in b if c not in needed) - minimum)
                        for b in cut
                    )
                )
                if cut:
                    # First dispatch every gate + the untouched singletons at
                    # this wave boundary. No mixing with a later wave.
                    first_fee = len(cut) * _surface.call_cost(LO, gate, 1, width)
                    first_fee += fsum(price(LO, _points[c, LO][1], width) for c in singles)
                    floor = fsum(
                        min(price(LO, _points[c, LO][1], j) for j in range(1, len(grouped) + 1))
                        for c in needed
                    )
                    screen["two_stage_" + gate] += amt - first_fee - floor
    assert digest(calls) == r["requests"] and per_tier == r["tiers"] and events == r["events"]
    assert len(paid) == members == r["direct"] and result == d["v3"]["returned"] == d["returned"]
    assert digest(result) == r["returned"] and (k is None or len(result) <= k)
    same(fsum(charges), r["exec_cost"])
    if r["stop"] == "reference_saturated":
        assert len(result) == k and all(paid[c] == (REF, 2) for c in result)
    for nm, y in (("reference", _ref), ("gold", _gold)):
        if not y:
            assert r[nm] is None
            continue
        offset = sum(y.values())
        if k is not None:
            offset = min(k, offset)
        assert point_value(gids, y, f) - offset == r[nm]["utility"]
        assert sum(y[c] for c in gids) == r[nm]["tp"]
        if first is not None:
            assert point_value(first, y, f) - offset == r["first_" + nm]
            if name.startswith("Route/"):
                assert (
                    sum(parts[nm[:3] if nm == "reference" else nm].values())
                    == r[nm]["utility"] - r["first_" + nm]
                )
        if nm == "gold" and _task == "movie_opposite":
            assert sum(y.values()) == 4092
            same(2 * sum(y[c] for c in gids) / (len(gids) + offset), r["official_f1"])
    if screen_groups:
        assert len(dynamic) == screen["groups"]
        for gate in ("S1", "S2"):
            screen["any_ordered_match_" + gate] = sum((gate, g) in _groups for g in dynamic)
    count = 0
    tail = {}
    if name.startswith(("Route/", "Ref/")):
        count, delta, uncut = quotes(d, k, f, name, tables)
        same(delta, r["joint"])
        same(uncut, r["summed"])
    if k and r["split"] == "test" and name == "B_opt_batch/lexical_9b":
        assert r["saturated"]
        tail = reference_tail(d, seed, r["exec_cost"])
    return name, parts, screen, dynamic, count, tail


def averages(values):
    return {
        k: round(mean(v.get(k, 0) for v in values), 7)
        for k in sorted(set().union(*(v.keys() for v in values)))
    }


def report(letter, rows, summary, test):
    roles = summary["choices"][letter]
    assert roles["baseline"] == test["choices"][letter]["baseline"]
    assert roles["selected"] == test["choices"][letter]["selected"]
    by_name = defaultdict(list)
    for r in rows:
        by_name[r["program"]].append(r)
    export = []
    for n, paths in by_name.items():

        def avg(field, paths=paths):
            return mean(row[field] for row in paths)

        metric = {
            "gpu": avg("exec_cost"),
            "cpu": avg("cpu"),
            "wall": avg("wall"),
            "ref": mean(r["reference"]["utility"] for r in paths),
            "gold": mean(r["gold"]["utility"] for r in paths),
            "f1": avg("official_f1") if _task == "movie_opposite" else None,
            "waves": avg("waves"),
            "summed": avg("summed") if n.startswith(("Route/", "Ref/")) else None,
            "joint": avg("joint") if n.startswith(("Route/", "Ref/")) else None,
            "confirmed": avg("confirmed"),
            "paths": len({r["requests"] for r in paths}),
            "sets": len({r["returned"] for r in paths}),
            "revised": avg("revised"),
            "events": averages([r["events"] for r in paths]),
            "tiers": averages([r["tiers"] for r in paths]),
            "stop": dict(Counter(r["stop"] for r in paths)),
            "ref_tp": mean(r["reference"]["tp"] for r in paths),
            "ref_fp": mean(r["reference"]["fp"] for r in paths),
            "gold_tp": mean(r["gold"]["tp"] for r in paths),
            "gold_fp": mean(r["gold"]["fp"] for r in paths),
            "post_added": avg("after_added"),
            "post_removed": avg("after_removed"),
        }
        filled = [r for r in paths if r["first_wave"] is not None]
        if filled:
            metric.update(
                new=avg("different_final", filled),
                first_cost=avg("first_bill", filled),
                first_ref=avg("first_reference", filled),
                first_gold=avg("first_gold", filled),
            )
        print(letter, n, json.dumps(metric, ensure_ascii=False))
        export.append(
            {
                "case": letter,
                "task": _task,
                "program": n,
                "selected": int(n == roles["selected"]),
                "baseline": int(n == roles["baseline"]),
                "seeds": len(paths),
                "filled_seeds": len(filled),
                "cal_ref": roles["scores"][n]["utility_sum"] / len(SEEDS),
                "cal_gpu": roles["scores"][n]["cost_sum"] / len(SEEDS),
                "cap": paths[0]["cap"],
                "unused": avg("unused"),
                **{
                    field: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                    for field, value in metric.items()
                },
            }
        )
    return export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--csv", type=Path, help="write a new CSV only after all checks pass")
    opts = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    root = opts.out
    for name, h in PINS.items():
        assert sha(root / f"{name}.json") == h
    inputs = load(root / "manifest.json")["inputs"]
    assert inputs["seeds"] == SEEDS
    assert all(sha(Path(f)) == h for f, h in inputs["sha256"].items())
    cal, test = load(root / "selection.json"), load(root / "results.json")
    assert not cal["external_labels_sha256"] and cal["inputs"] == test["inputs"] == digest(inputs)
    count = waves = warnings = 0
    checked = 0
    export = []
    for split, summary in (("cal", cal), ("test", test)):
        for task in dict.fromkeys(case["task"] for case in inputs["cases"].values()):
            read_inputs(task, split, inputs)
            if split == "test":
                assert (
                    sha(WA / "eval_labels" / f"{task}.parquet")
                    == test["external_labels_sha256"][task]
                )
            with mp.get_context("fork").Pool(opts.jobs) as workers:
                for letter, case in inputs["cases"].items():
                    if case["task"] != task:
                        continue
                    folder = root / split / letter
                    checks = summary["checks"][letter]
                    records = load(folder / "records.json")
                    plan = load(folder / "planning.json")
                    assert digest(records) == checks["records"] and digest(plan) == checks["plans"]
                    k = case["k"]
                    choices = cal["choices"][letter]
                    names = inputs["arms"][letter] if split == "cal" else choices["requested"]
                    assert plan["names"] == names
                    assert [(r["program"], r["seed"]) for r in records] == [
                        (n, s) for n in names for s in SEEDS
                    ]
                    cap = case["multiplier"] * fsum(price(LO, _points[c, LO][1], 32) for c in _ref)
                    same(cap, plan["cap"])
                    for r in records:
                        assert r["audit_ok"] and r["split"] == split and r["task"] == task
                        same(cap, r["cap"])
                        count += 1
                        waves += r["waves"]
                        warnings += len(r["warnings"])
                    if split == "cal":
                        scores = {
                            n: (
                                -fsum(
                                    r["reference"]["utility"] for r in records if r["program"] == n
                                ),
                                fsum(r["exec_cost"] for r in records if r["program"] == n),
                            )
                            for n in names
                        }
                        bases = [n for n in names if not n.startswith("Route/")]
                        assert min(names, key=scores.get) == choices["selected"]
                        assert min(bases, key=scores.get) == choices["baseline"]
                        for family in (
                            "B",
                            "B64",
                            "B_opt_batch",
                            "OrigB",
                            "OrigB64",
                            "Fill",
                            "Ref",
                        ):
                            which = [n for n in names if n.startswith(family + "/")]
                            if which:
                                assert min(which, key=scores.get) == choices["families"][family]
                    else:
                        export.extend(report(letter, records, cal, test))
                    jobs = [(folder, k, case["fp"], r, letter, plan["tables"]) for r in records]
                    results = workers.map(run_one, jobs, chunksize=1)
                    checked += sum(v[4] for v in results)
                    if split == "test":
                        if k:
                            print("TAIL", letter, averages([v[5] for v in results if v[5]]))
                        for n in ("Route/frozen", "Route/online"):
                            selected = [v for v in results if v[0] == n]
                            if k:
                                print(
                                    "POST",
                                    letter,
                                    n,
                                    *(
                                        averages([x[1][l] for x in selected])
                                        for l in ("ref", "gold")
                                    ),
                                )
                            if selected[0][2]:
                                print("SCREEN", letter, n, averages([x[2] for x in selected]))
                                union = set().union(*(x[3] for x in selected))
                                print(
                                    "MISSING",
                                    letter,
                                    len(union),
                                    {
                                        gate: sum((gate, g) not in _groups for g in union)
                                        for gate in ("S1", "S2")
                                    },
                                )
                    print("PASS", split, letter, len(records), flush=True)
    assert count == 2730 and warnings == 0
    if opts.csv:
        assert len(export) == 114
        fields = list(dict.fromkeys(k for row in export for k in row))
        with opts.csv.open("x", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(export)
    print(
        "PASS",
        count,
        "complete paths",
        waves,
        "paid waves",
        checked,
        "independent quotes",
        warnings,
        "warnings",
    )


if __name__ == "__main__":
    main()
