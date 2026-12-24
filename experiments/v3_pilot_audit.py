"""Read-only checks of ordered capacity and group contributions after both pilots.

The capacity proof uses only public ranks, lengths and unit prices. The separate
set decomposition is an offline diagnostic on two complete frozen outputs.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from math import ceil, fsum, isclose
from pathlib import Path

import pyarrow.parquet as pq

from experiments import v3_pilot as pilot
from experiments.main4.traces import trace_read
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import file_hash

TABLES = Path("runs/main4/portable-a-v1/bundle/tables")
SCALE = 2**96


def units(x: float) -> int:
    """Exact conversion of the binary64 quotes on this positive range."""
    p, q = x.as_integer_ratio()
    if SCALE % q:
        raise ValueError("insufficient price precision")
    return p * (SCALE // q)


def ordered_capacity(rows, cap: int, tolerance: int = 0):
    """Return longest affordable prefix, its widths and all costs through the lower-bound cut.

    Row i lists item i's prices at actual widths 1..W. Nonmonotone batch
    totals are allowed. Decline to decide near a floating-ledger boundary.
    """
    if cap < 0 or tolerance < 0:
        raise ValueError("negative cap or tolerance")
    rows = iter(rows)
    accepted, lower = [], 0
    for row in rows:
        if not row or min(row) <= 0 or (accepted and len(row) != len(accepted[0])):
            raise ValueError("need positive uniform-width rows")
        lower += min(row)
        if lower > cap + tolerance:
            break
        accepted.append(row)

    cost, last = [0], [0]
    window = [0] * (len(accepted[0]) if accepted else 0)
    for j, row in enumerate(accepted, 1):
        candidates = []
        for w, price in enumerate(row, 1):
            window[w - 1] += price
            if w > j:
                continue
            if j > w:
                window[w - 1] -= accepted[j - w - 1][w - 1]
            candidates.append((cost[j - w] + window[w - 1], -w))
        bill, minus_width = min(candidates)
        cost.append(bill)
        last.append(-minus_width)
    n = max(i for i, c in enumerate(cost) if c <= cap + tolerance)
    if n and cost[n] > cap - tolerance:
        raise ValueError("prefix length sensitive to rounding")
    cursor, cuts = n, []
    while cursor:
        w = last[cursor]
        cuts.append(w)
        cursor -= w
    return n, tuple(reversed(cuts)), cost


def group_contribution(grouped, direct, target):
    """Compare both policies on identical subsets, without splicing their actions."""
    members, closed = set(), set()
    for wave in grouped["waves"]:
        for r, x in zip(wave.get("requests", []), wave.get("results", []), strict=True):
            if r["kind"] in ("S1", "S2"):
                members.update(r["members"])
                closed.update(c for i, c in enumerate(r["members"]) if i not in x["gate"]["verify"])
    a, b = set(grouped["returned"]), set(direct["returned"])
    if a & closed:
        raise ValueError("unconfirmed return")

    def gain(cids):
        return sum(3 * target[c] - 1 for c in cids)

    return {
        "inside": gain(a & members) - gain(b & members),
        "outside": gain(a - members) - gain(b - members),
        "closed_positives": sum(target[c] for c in closed),
    }


def width_comparison(doc, tokens, surface):
    """Recover the 32 vs 64 trade-off for the leading item in each dispatched B wave."""
    if doc["config"]["contract"]["limit"] is not None:
        raise ValueError("finite quotas also affect the batch score")
    discounts = defaultdict(list)
    targets = Counter()
    for wave in doc["waves"]:
        if not wave.get("requests"):
            continue
        batch = wave["policy"]["batch"]
        first = wave["requests"][0]
        if first["kind"] != "S0" or batch["available"] < 64:
            raise ValueError("both target widths must be available for a direct scan")
        tier = first["tier"]
        length = tokens[first["members"][0], tier]
        cost32 = surface.call_cost(tier, "S0", length, 32)
        cost64 = surface.call_cost(tier, "S0", length, 64)
        beta = batch["beta"]
        threshold = (1 + 31 * beta) / (1 + 63 * beta)
        ratio = cost64 / cost32
        scores = batch["scores"]
        if not isclose(scores["32"] / scores["64"], ratio / threshold, rel_tol=1e-10):
            raise ValueError("batch scores do not match pricing and penalty")
        discounts[beta].append(1 - ratio)
        targets[batch["w"]] += 1
    return {
        "targets": dict(targets),
        "by_beta": {
            str(b): {
                "count": len(values),
                "minimum_discount": min(values),
                "maximum_discount": max(values),
                "required_discount": 32 * b / (1 + 63 * b),
            }
            for b, values in sorted(discounts.items())
        },
    }


def task_report(task, primary, width, surface, rows, control):
    def table(name, columns):
        return pq.read_table(
            TABLES / f"{name}.parquet",
            columns=columns,
            filters=[("task", "=", task), ("split", "=", "test")],
        ).to_pylist()

    cands = table(
        "candidates", ["cid", "candidate_id", *(f"bm25_rank_{s}" for s in pilot.grid.SEEDS)]
    )
    ids = {r["cid"]: r["candidate_id"] for r in cands}
    tokens = {
        (ids[r["cid"]], r["tier"]): r["prompt_tokens"]
        for r in table("s0", ["cid", "tier", "prompt_tokens"])
    }

    @lru_cache(maxsize=32768)
    def fees(tier, length):
        return tuple(units(surface.call_cost(tier, "S0", length, w)) for w in range(1, 65))

    def frozen(root, name, seed, sha):
        path = pilot.trace_name(root, "test", task, name, seed)
        if file_hash(path) != sha:
            raise ValueError("changed trace")
        return trace_read(path)

    report = []
    for seed in pilot.grid.SEEDS:
        row = control[task, seed]
        doc = frozen(width, "fixed64", seed, row["trace"])
        actions = [a for w in doc["waves"] for a in w.get("requests", [])]
        tier = actions[0]["tier"]
        order = [c["candidate_id"] for c in sorted(cands, key=lambda x: x[f"bm25_rank_{seed}"])]
        if [(a["kind"], a["tier"], a["members"]) for a in actions] != [
            ("S0", tier, [c]) for c in order[: len(actions)]
        ]:
            raise ValueError("need the declared single-tier lexical prefix")
        cap = doc["config"]["contract"]["budgets"]["exec"]
        if doc["provenance"]["cost_model"] != pilot.PRICING:
            raise ValueError("mismatched trace pricing")
        n, cuts, costs = ordered_capacity(
            (fees(tier, tokens[c, tier]) for c in order), units(cap), ceil(pilot.TOL * SCALE)
        )
        if (
            n < len(actions)
            or n >= len(order)
            or costs[len(actions)] / SCALE > row["exec_cost"] + pilot.TOL
        ):
            raise ValueError("unexpected prefix bound or reachable cascade phase")
        b = rows[task, row["queue"], seed]
        adaptive = frozen(primary, b["program"], seed, b["trace_sha256"])
        report.append(
            {
                "seed": seed,
                "calls": len(actions),
                "max_calls": n,
                "widths": dict(Counter(cuts)),
                "minimum_cost": costs[n] / SCALE,
                "adaptive": width_comparison(adaptive, tokens, surface),
            }
        )

    # No labels until the price-only calculation has finished for all seeds.
    gold = table("eval_gold", ["cid", "reference_9b", "label"])
    targets = {
        source: {ids[r["cid"]]: r[k] for r in gold}
        for source, k in (("reference", "reference_9b"), ("gold", "label"))
    }
    for entry in report:
        seed = entry["seed"]
        d, g = (rows[task, name, seed] for name in pilot.PROGRAMS)
        direct, grouped = (frozen(primary, r["program"], seed, r["trace_sha256"]) for r in (d, g))
        entry["group_bill"] = fsum(g["cost_by_purpose"].get(k, 0) for k in ("group", "verify"))
        entry["direct_w32"] = fsum(
            surface.call_cost(a["tier"], "S0", tokens[c, a["tier"]], 32)
            for wave in grouped["waves"]
            for a in wave.get("requests", [])
            if a["kind"] in ("S1", "S2")
            for c in a["members"]
        )
        for source, target in targets.items():
            part = group_contribution(grouped, direct, target)
            if part["inside"] + part["outside"] != g[source]["utility"] - d[source]["utility"]:
                raise ValueError("inconsistent group contribution")
            entry[source] = part
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--width", required=True, type=Path)
    args = parser.parse_args()
    binding = pilot.load(args.width / "manifest.json")["binding"]
    if binding["original"] != file_hash(args.primary / "test.json") or binding[
        "selection"
    ] != file_hash(args.primary / "selection.json"):
        raise ValueError("incompatible primary records")
    bundle = TABLES.parent
    sums = {
        name: checksum
        for checksum, name in (
            line.split(maxsplit=1) for line in (bundle / "SHA256SUMS").read_text().splitlines()
        )
    }
    for name in (
        "metadata/versions.json",
        "tables/candidates.parquet",
        "tables/s0.parquet",
        "tables/eval_gold.parquet",
    ):
        if file_hash(bundle / name) != sums[name]:
            raise ValueError(f"changed portable input {name}")
    if pilot.load(bundle / "metadata/versions.json")["snapshot"] != pilot.SNAPSHOT:
        raise ValueError("wrong portable snapshot")
    surface = HardwareCostSurface.load(pilot.SURFACE)
    if surface.version != pilot.PRICING:
        raise ValueError("changed pricing")
    rows = {(r["task"], r["program"], r["seed"]): r for r in pilot.load(args.primary / "test.json")}
    control = {(r["task"], r["seed"]): r for r in pilot.load(args.width / "test.json")}
    output = {
        task: task_report(task, args.primary, args.width, surface, rows, control)
        for task in pilot.TASKS
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
