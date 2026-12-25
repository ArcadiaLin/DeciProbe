"""Independent Slice 4 transfer and accounting audit. No V2, V3 or eval imports.

PYTHONPATH=. uv run --locked python tmps/v3-slice4-recompute.py --jobs 4
--write creates the derived checks, CPU-only 9B controls and CSVs exactly once.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import multiprocessing as mp
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import zip_longest
from math import exp, fsum, inf, isclose, log, nextafter
from pathlib import Path
from random import Random
from statistics import mean

import pyarrow as pa
import pyarrow.parquet as pq

from system.hardware_cost import HardwareCostSurface

WA = Path("runs/main4/workload-a-v1")
OUT = Path("runs/v3-slice4-20261225-r2")
CONTROLS = Path("runs/v3-slice4-extensions-20261225-r2/controls.json")
HW = Path("runs/calibration/hardware-cost-surface-v2")
PINS = {
    "manifest": "4a888f6c9092a33b51f7942ba18c1175008458fb97fe8c165dc3162f3f128fad",
    "selection": "84cceda0c89ab7780a6d16f6031bb506f7c6fec180b584f9d0dc752c0754968b",
    "results": "13533caa3f37d1e3233389e0b3239ffec17f9f896fb242f1d9dc58e1b0f96b2c",
}
LO, REF = "tdec_0p8b", "tdec_9b"
NAMES = ("random", "short", "frozen", "reuse", "anchors", "protected")
SEEDS = tuple(range(20261211, 20261216))
SCALE = 1 << 96


def sha(p):
    h = sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def trace(path):
    blob = path.read_bytes()
    return json.loads(
        pa.decompress(
            blob[8:], decompressed_size=int.from_bytes(blob[:8], "big"), codec="zstd", asbytes=True
        )
    )


def near(a, b):
    assert isclose(float(a), float(b), rel_tol=2e-8, abs_tol=2e-8), (a, b)


def direct(task, split):
    rows = pq.read_table(
        WA / "features" / f"{task}.parquet",
        columns=["candidate_id", "bm25", "source_candidate_key"],
        filters=[("split", "=", split)],
    ).to_pylist()
    lex = {r["candidate_id"]: r["bm25"] for r in rows}
    units = {r["source_candidate_key"].split("::")[0] for r in rows}
    rank = sorted(lex, key=lambda c: (lex[c], sha256(c.encode()).digest(), c))
    side = {c: int(i >= len(lex) // 2) for i, c in enumerate(rank)}
    acts, vals = {}, {}
    with (WA / "snapshot" / f"{task}.jsonl").open() as inp:
        for line in inp:
            a = json.loads(line)
            if a["split"] != split or a["structure"] != "S0" or a["tier"] not in (LO, REF):
                continue
            i = a["tier"], a["candidate_id"]
            assert i not in acts and a["rendered_input_hash"]
            acts[i] = (a["fingerprint"], a["prompt_tokens"])
            vals[i] = a["prob_true"]
    assert len(acts) == 2 * len(rank) and set(lex) == {c for _, c in acts}
    return side, units, acts, vals


def logit(x):
    x = min(1 - 1e-6, max(1e-6, x))
    return log(x / (1 - x))


def logistic(z):
    return 1 / (1 + exp(-z))


def predict(x, ab):
    return logistic(ab[0] * logit(x) + ab[1])


def stationarity(rows, model, prior, ridge):
    # Independent first-order conditions. Both objectives are strictly convex.
    da = ridge * (model[0] - prior)
    db = ridge * model[1]
    for x, y in rows:
        gap = logistic(model[0] * x + model[1]) - y
        da += x * gap
        db += gap
    assert abs(da) < 1e-5 and abs(db) < 1e-5, (da, db)


def verify_source(src, transfer):
    side, units, _, v = direct(src, "cal")
    ab = transfer["platt_ab"]
    stationarity(((logit(v[LO, c]), int(v[REF, c] >= 0.5)) for c in side), ab, 0, 0.001)
    for j in (0, 1):
        ids = [c for c in side if side[c] == j]
        near(mean(int(v[LO, c] >= 1 / 3) for c in ids), transfer["signal"][j])
        near(
            mean((3 * int(v[REF, c] >= 0.5) - 1) * (predict(v[LO, c], ab) >= 1 / 3) for c in ids),
            transfer["gain"][j],
        )
    return units


@lru_cache(maxsize=12000)
def charges(t, n):
    prices = []
    for w in range(1, 65):
        x, y = surface.call_cost(t, "S0", n, w).as_integer_ratio()
        assert x > 0 and SCALE % y == 0
        prices.append(x * (SCALE // y))
    return prices


def schedule(ids, t, room):
    """Independent prefix-cost shortest path via cumulative columns."""
    cap = float(room)
    if cap > room:
        cap = nextafter(cap, -inf)
    cap = int(cap * SCALE)
    cols = [[0] * 64]
    prev = [None]
    best = [0]
    lower = n = 0
    for j, c in enumerate(ids, 1):
        row = charges(t, actions[t, c][1])
        lower += min(row)
        if lower > cap:
            break
        cols.append([x + y for x, y in zip(cols[-1], row, strict=True)])
        bill, w = min(
            (best[j - d] + cols[j][d - 1] - cols[j - d][d - 1], -d)
            for d in range(1, min(j, 64) + 1)
        )
        prev.append(j + w)
        best.append(bill)
        if bill <= cap:
            n = j
        if j > 64:
            cols[j - 64] = None
    cuts = []
    j = n
    while j:
        cuts.append(ids[prev[j] : j])
        j = prev[j]
    return cuts[::-1], F(best[n], SCALE)


def check_waves(doc, name, ids, t, room):
    observed = [w for w in doc["waves"] if w["purpose"] == name]
    cuts, bill = schedule(ids, t, room)
    paid = []
    for w, planned in zip(observed, cuts, strict=True):
        assert w["keys"] == [actions[t, c][0] for c in planned]
        assert w["values"] == [values[t, c] for c in planned]
        assert w["tier"] == t and w["account"] == ("tune" if name == "anchors" else "exec")
        price = sum(charges(t, actions[t, c][1])[len(planned) - 1] for c in planned)
        assert F(price, SCALE) == F(w["charge"])
        paid.extend(planned)
    return paid, bill, cuts


def interval(xs, N, w, delta, remaining=False):
    if not xs:
        return 0, 1
    if len(xs) == N:
        assert not remaining
        return (mean(xs),) * 2
    b = log(2 / delta)
    total = center = weight = 0
    for i, x in enumerate(xs):
        m = round(F(16 * (total + 1), i + 2)) / 16
        b += (w * (x - m)) ** 2
        center += w * (x + total / (N - i))
        weight += w * N / (N - i)
        total += x
    a, z = (center - b) / weight, (center + b) / weight
    if remaining:
        a, z = ((N * y - total) / (N - len(xs)) for y in (a, z))
    return max(a, 0), min(z, 1)


def gate(side, cuts, transfer, stats):
    samples = [[], []]
    N = [len(side) // 2, len(side) - len(side) // 2]
    alarm = None
    for w, batch in enumerate(cuts, 1):
        for c in batch:
            samples[side[c]].append(int(values[LO, c] >= 1 / 3))
        if alarm is None:
            for j in (0, 1):
                lo, hi = interval(samples[j], N[j], 0.25, 0.025)
                if not lo <= transfer["signal"][j] <= hi:
                    alarm = w
    assert alarm == stats["first_alarm"]
    for j, ch in enumerate(stats["channels"]):
        assert (ch["count"], ch["positive"]) == (len(samples[j]), sum(samples[j]))
        a, b = interval(samples[j], N[j], 0.25, 0.025)
        near(ch["interval"][0], a)
        near(ch["interval"][1], b)
    if alarm is None:
        assert stats["status"] == "source"
        return 1, transfer["platt_ab"]
    difference = mean(samples[1]) - mean(samples[0])
    if abs(difference) < 0.05:
        assert stats["status"] == "fallback"
        return None, (1.0, 0.0)
    side = int(difference > 0)
    low, high = [interval(samples[j], N[j], 0.25, 0.025) for j in (1 - side, side)]
    assert stats["status"] == ("separated_proxy" if low[1] < high[0] else "estimated_proxy")
    return side, (1.0, 0.0)


def band(x):
    z = logit(x) - logit(1 / 3)
    return int(z >= -1.2) + int(z >= 0) + int(z >= 1.2)


def weave(groups):
    return [i for row in zip_longest(*groups) for i in row if i is not None]


def check(doc, side, transfer, seed, cap):
    name = doc["program"]
    buckets = [sorted(c for c in side if side[c] == j) for j in (0, 1)]
    for j, bucket in enumerate(buckets):
        Random(f"{seed}/lex/{j}").shuffle(bucket)
    order = weave(buckets)
    stats = doc["stats"]
    costs = {k: F(v) for k, v in doc["cost"].items()}
    assert sum(costs.values()) <= cap and not doc["failed"]
    assert len({k for w in doc["waves"] for k in w["keys"]}) == sum(
        len(w["keys"]) for w in doc["waves"]
    )
    tune = F(float(cap) * 0.05) if name == "anchors" else F()
    assert costs["tune"] <= tune and F(doc["refund"]) == tune - costs["tune"]
    if name in ("random", "short"):
        if name == "short":
            order.sort(key=lambda c: actions[LO, c][1])
        points, charge, _ = check_waves(doc, name, order, LO, cap)
        assert charge == costs["exec"]
        assert set(doc["returned"]) == {c for c in points if values[LO, c] >= 1 / 3}
        return set(points), set(), set()
    prefix, b0, cuts = check_waves(doc, "production", order, LO, cap / 3)
    groups = [[], [], [], []]
    ab = transfer["platt_ab"]
    for c in prefix:
        groups[band(predict(values[LO, c], ab))].append(c)
    for j, g in enumerate(groups):
        Random(f"{seed}/verification/{j}").shuffle(g)
    fixes, b1, _ = check_waves(doc, "verification", weave(groups[1:3]), REF, cap * F(2, 25))
    done = set(fixes)
    offers = weave([[c for c in groups[j] if c not in done] for j in (0, 3, 1, 2)])
    anchors, extra, _ = check_waves(doc, "anchors", offers, REF, tune)
    assert extra == costs["tune"]
    assert (len(prefix), len(fixes), len(anchors)) == (
        stats["prefix"],
        stats["verification"],
        stats["anchors"],
    )
    high = fixes + anchors
    direction = 1
    assert transfer["gain"][1] > transfer["gain"][0]
    if name in ("reuse", "anchors"):
        direction, ab = gate(side, cuts, transfer, stats)
        z = [predict(values[LO, c], ab) for c in high]
        support = {band(a) for a in z}
        if stats["fit"]:
            assert sorted(support) == stats["support"] and len(z) >= 4
            assert support & {0, 1} and support & {2, 3}
            stationarity(
                [(logit(q), int(values[REF, c] >= 0.5)) for q, c in zip(z, high, strict=True)],
                stats["fit"],
                1,
                1,
            )
        else:
            assert not stats["support"]
            assert len(z) < 4 or not support & {0, 1} or not support & {2, 3}
    elif name == "protected":
        proof = stats["protection"]
        assert F(proof["delta_span"]) == F(len(prefix), 10)
        assert not proof["changed"]
        for row in proof["bands"]:
            j = row["band"]
            seen = [int(values[REF, c] >= 0.5) for c in groups[j] if c in done]
            a, b = interval(seen, len(groups[j]), 0.5, 0.0125, True)
            near(a, row["interval"][0])
            near(b, row["interval"][1])
            loss = (3 * b - 1 if j >= 2 else 1 - 3 * a) * (len(groups[j]) - len(seen))
            near(loss, F(row["loss_upper"]))
            assert loss > 0
    assert stats["preferred"] == direction
    if direction is not None:
        order = buckets[direction] + buckets[1 - direction]
    paid = set(prefix)
    exec_cap = F(float(cap) * 0.95) + tune - extra if name == "anchors" else cap
    tail, b2, _ = check_waves(
        doc, "tail", [c for c in order if c not in paid], LO, min(exec_cap, cap - extra) - b0 - b1
    )
    assert b0 + b1 + b2 == costs["exec"]
    paid.update(tail)
    verified = set(high)
    returned = set()
    for c in paid:
        if c in verified:
            include = values[REF, c] >= 0.5
        else:
            p = predict(values[LO, c], ab)
            if stats["fit"] and band(p) in stats["support"]:
                p = predict(p, stats["fit"])
            include = p >= 1 / 3
        if include:
            returned.add(c)
    assert returned == set(doc["returned"]) and len(returned) == len(doc["returned"])
    return paid, verified, set(anchors)


def telescope(stages, truth):
    """Ordered accounting identity on frozen paths. No new dispatch or model selection."""
    out = {}
    for label, y in zip(("ref", "gold"), truth, strict=True):
        x = [sum(3 * y[c] - 1 for c in ids) for ids in stages]
        out[label] = [x[i + 1] - x[i] for i in range(3)]
    return out


def reuse_delta(sets, paid, verified, source_ab, alarm, truth):
    def accepted(ab):
        return {c for c in verified if truth[0][c]} | {
            c for c in paid - verified if predict(values[LO, c], ab) >= 1 / 3
        }

    frozen = accepted(source_ab)
    raw = frozen if alarm is None else accepted((1, 0))
    return telescope((sets["frozen"], frozen, raw, sets["reuse"]), truth)


def anchor_delta(sets, verified, review, truth):
    reuse = sets["reuse"]
    keep = reuse & review
    replaced = (keep - verified) | {c for c in verified if truth[0][c]}
    anchors = sets["anchors"]
    return telescope((reuse, keep, replaced, anchors), truth)


def controls(side, cap, seed):
    """Post-lock diagnostics only, fixed before revealing any per-request value."""
    groups = [sorted(c for c in side if side[c] == i) for i in (0, 1)]
    for j, g in enumerate(groups):
        Random(f"{seed}/lex/{j}").shuffle(g)
    order = weave(groups)
    paths = {}
    for name, ids in (
        ("9B_random", order),
        ("9B_short", sorted(order, key=lambda c: actions[REF, c][1])),
    ):
        blocks, fee = schedule(ids, REF, cap)
        paths[name] = {"waves": blocks, "cost": str(fee)}
    return paths


def metrics(returned, truth):
    return {
        label: sum(3 * y[c] - 1 for c in returned) - sum(y.values())
        for label, y in zip(("ref", "gold"), truth, strict=True)
    }


def run_task(key):
    global actions, values, surface
    versions = load(OUT / "manifest.json")["inputs"]
    source, target = versions["cases"][key]
    transfer = load(OUT / "selection.json")["source_cal"][source]
    records = load(OUT / "results.json")[key]
    for task in (source, target):
        assert sha(WA / "snapshot" / f"{task}.jsonl") == versions["receipts"][task]
    units = verify_source(source, transfer)
    surface = HardwareCostSurface.load(HW)
    side, test, actions, values = direct(target, "test")
    assert not units & test and surface.version == versions["surface"]
    cap = F(0.30 * fsum(surface.call_cost(LO, "S0", actions[LO, c][1], 32) for c in side))
    assert cap == records["cap"]
    # Every 9B schedule depends exclusively on public actions, prices and ordering.
    added = {s: controls(side, cap, s) for s in SEEDS}
    gold_file = WA / "eval_labels" / f"{target}.parquet"
    assert sha(gold_file) == records["gold_sha256"]
    gold_rows = pq.read_table(
        gold_file, columns=["candidate_id", "label"], filters=[("split", "=", "test")]
    ).to_pylist()
    gold = {r["candidate_id"]: r["label"] for r in gold_rows}
    ref = {c: int(values[REF, c] >= 0.5) for c in side}
    assert len(gold) == len(gold_rows) == len(side) and ref.keys() == gold.keys()
    truth = ref, gold
    paths, anchor_checks, reuse_checks = {}, {}, {}
    nwaves = ncalls = 0
    for seed in SEEDS:
        sets, meta, rows = {}, {}, {}
        waves = {}
        for name in NAMES:
            path = OUT / key / f"{name}-{seed}.zst"
            (row,) = [r for r in records["records"] if r["seed"] == seed and r["name"] == name]
            assert sha(path) == row["trace"]
            d = trace(path)
            assert (d["program"], d["target"], d["seed"], d["cap"]) == (name, target, seed, cap)
            meta[name] = check(d, side, transfer, seed, cap)
            if name == "reuse":
                alarm = d["stats"]["first_alarm"]
            sets[name] = set(d["returned"])
            waves[name] = d["waves"]
            assert (
                d["stats"] == row["stats"]
                and d["cost"] == row["cost"]
                and d["refund"] == row["refund"]
            )
            assert row["waves"] == len(d["waves"]) and row["calls"] == sum(
                len(w["keys"]) for w in d["waves"]
            )
            nwaves += row["waves"]
            ncalls += row["calls"]
            util = metrics(sets[name], truth)
            for lab, y in zip(("ref", "gold"), truth, strict=True):
                tp = sum(y[c] for c in sets[name])
                assert row[lab]["utility"] == util[lab] and row[lab]["tp"] == tp
                assert row[lab]["fp"] == len(sets[name]) - tp and row[lab]["M"] == sum(y.values())
            rows[name] = util | {
                "gpu_s": str(sum(map(F, d["cost"].values()))),
                "tune": d["cost"]["tune"],
                "calls": row["calls"],
            }
        assert waves["frozen"] == waves["protected"]
        for name in ("reuse", "anchors"):
            assert [w for w in waves[name] if w["purpose"] in ("production", "verification")] == [
                w for w in waves["frozen"] if w["purpose"] in ("production", "verification")
            ]
        assert meta["anchors"][0] <= meta["reuse"][0]
        assert meta["frozen"][1] == meta["reuse"][1]
        assert meta["anchors"][1] - meta["anchors"][2] == meta["reuse"][1]
        reuse_checks[str(seed)] = reuse_delta(
            sets, *meta["reuse"][:2], transfer["platt_ab"], alarm, truth
        )
        anchor_checks[str(seed)] = anchor_delta(sets, meta["anchors"][2], meta["anchors"][0], truth)
        for label in ("ref", "gold"):
            assert (
                sum(reuse_checks[str(seed)][label]) == rows["reuse"][label] - rows["frozen"][label]
            )
            assert (
                sum(anchor_checks[str(seed)][label])
                == rows["anchors"][label] - rows["reuse"][label]
            )
        for name, program in added[seed].items():
            queried = [c for wave in program["waves"] for c in wave]
            returned = {c for c in queried if ref[c]}
            assert len(queried) == len(set(queried)) and F(program["cost"]) <= cap
            rows[name] = metrics(returned, truth) | {
                "gpu_s": program["cost"],
                "tune": "0",
                "calls": len(queried),
            }
        rows["empty"] = metrics(set(), truth) | {"gpu_s": "0", "tune": "0", "calls": 0}
        paths[str(seed)] = rows
    return key, {
        "waves": nwaves,
        "calls": ncalls,
        "summary": paths,
        "anchor_deltas": anchor_checks,
        "reuse_deltas": reuse_checks,
        "reference_controls": {str(k): v for k, v in added.items()},
    }


def outputs(data):
    # Preserve the original supplementary reference-control file byte-for-byte.
    controls_data = {
        k: {n: v for n, v in t.items() if n != "reuse_deltas"} for k, t in data.items()
    }
    yield (
        CONTROLS,
        json.dumps(controls_data, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
    )
    for name, header in (
        ("results", ("cell", "program", "ref", "gold", "gpu_s", "tune", "calls")),
        ("anchors", ("cell", "truth", "lost_tail", "replacement", "calibration", "net")),
        ("reuse", ("cell", "truth", "paid_menu", "reset", "map", "net")),
    ):
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(header)
        for k, task in data.items():
            if name == "results":
                for n in (*NAMES, "empty", "9B_random", "9B_short"):
                    rows = [v[n] for v in task["summary"].values()]
                    writer.writerow(
                        [k, n, *[round(mean(float(F(r[f])) for r in rows), 9) for f in header[2:]]]
                    )
            else:
                for label in ("ref", "gold"):
                    which = "anchor_deltas" if name == "anchors" else "reuse_deltas"
                    rows = [v[label] for v in task[which].values()]
                    writer.writerow(
                        [k, label, *map(mean, zip(*rows, strict=True)), mean(sum(x) for x in rows)]
                    )
        yield Path(f"tmps/v3-slice4-{name}.csv"), buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise ValueError("enable assertions and use positive CPU worker count")
    for name, pin in PINS.items():
        assert sha(OUT / f"{name}.json") == pin
    manifest = load(OUT / "manifest.json")["inputs"]
    for name, value in manifest["sha256"].items():
        assert sha(Path(name)) == value, name
    assert tuple(manifest["programs"]) == NAMES and tuple(manifest["seeds"]) == SEEDS
    with mp.get_context("fork").Pool(min(4, args.jobs)) as pool:
        data = dict(pool.map(run_task, "ABCD"))
    for path, content in outputs(data):
        if args.write and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as f:
                f.write(content)
        else:
            assert path.read_text() == content, path
    print(
        "PASS 120 paths",
        sum(t["waves"] for t in data.values()),
        "waves",
        sum(t["calls"] for t in data.values()),
        "paid calls, 40 reference controls, 0 warnings",
    )


if __name__ == "__main__":
    main()
