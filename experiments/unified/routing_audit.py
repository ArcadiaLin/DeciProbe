"""Post-freeze cold-start control flow. Read public prices and existing bills only."""

from __future__ import annotations

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np

from .common import read, records, save
from .competition import bundle, check_finished
from .data import sha, verify_inputs
from .protocol import COMPARE, MAIN, NAMES, POOLS, SEEDS
from .public import menu_digest, public
from .results import verify, write_csv


def cheapest_fresh(costs, fresh):
    """Exact minimum price of one nonempty new S0 batch over all tiers and widths."""
    count = int(np.count_nonzero(fresh))
    if not count:
        return None
    best = None
    for table in costs.values():
        # At fixed width, use the w cheapest distinct fresh calls, then minimize
        # over widths. Even a single cheap item need not be the cheapest batch.
        rows = table[fresh]
        for j in range(min(count, rows.shape[1])):
            column = rows[:, j]
            if best is not None and (j + 1) * int(column.min()) >= best:
                continue
            value = int(np.partition(column, j)[: j + 1].sum())
            if best is None or value < best:
                best = value
    if best is None or best <= 0:
        raise ValueError("missing or invalid tariff")
    return best


def route(doc, costs):
    if doc["limit"] is not None or doc["epsilon"] is not None:
        raise ValueError("only cold unlimited best effort")
    fresh = np.ones(doc["n"], dtype=bool)
    events = doc["events"]
    guidance = {}
    suggestions = []
    for e in events:
        if e["kind"] == "support_lost":
            guidance[e["after"]] = None
        elif e["kind"] == "information":
            guidance[e["after"]] = e["direction"] or "random"
            if e["direction"]:
                suggestions.append(e["direction"])
    directions, scans = [], []
    order = None
    for i, (k, t, purpose, ids, *_) in enumerate(doc["waves"]):
        order = guidance.get(i, order)
        if k != "S0" or t not in costs:
            raise ValueError("unexpected cold program")
        if purpose in ("scan", "probe"):
            if not fresh[ids].all():
                raise ValueError("fresh item already paid")
            fresh[ids] = False
            scans.append(NAMES[t])
            if order is not None:
                directions.append(order)
        elif purpose not in ("upgrade", "anchor") or fresh[ids].any():
            raise ValueError("unmatched review")
    if int((~fresh).sum()) != doc["judged"] or doc["closed"]:
        raise ValueError("incorrect final coverage")
    price = cheapest_fresh(costs, fresh)
    balance = doc["cap"] - doc["spent"]

    def distinct(seq):
        return [x for x, _ in groupby(seq)]

    tiers = distinct(scans)
    ranks = distinct(directions)
    return {
        "seed": doc["seed"],
        "program": doc["program"],
        "fresh_waves": len(scans),
        "tier_sequence": ">".join(tiers),
        "switch": len(tiers) > 1,
        "suggestion_changed": len(distinct(suggestions)) > 1,
        "scan_order_sequence": ">".join(ranks),
        "scan_order_changed": len(ranks) > 1,
        "both_lexical_orders": {"reverse", "lexical"} <= set(ranks),
        "anchors": sum(len(w[3]) for w in doc["waves"] if w[2] == "anchor"),
        "tune_ns": doc["tune"],
        "remaining_ns": balance,
        "cap_ns": doc["cap"],
        "fresh_left": int(fresh.sum()),
        "cheapest_ns": price,
        "affordable_at_stop": price is not None and price <= balance,
        "stop": doc["stop"],
        "stop_suggested": any(e.get("stop_suggested") for e in events),
    }


def audit(root, out):
    version = verify_inputs()
    identity, lock = verify(root)
    query = next(c for c in MAIN if c.environment == "cold")
    rows = []
    for task in version["tasks"]:
        d, layout = public(task, reductions=False)
        public_id = menu_digest(d.menu, layout)
        for pool in COMPARE:
            part = Path(task) / (query.key + "__" + pool)
            plan = read((root / "plan" / part).with_suffix(".json"))["locked"]
            if plan["public"] != public_id:
                raise ValueError("different public prices or menu")
            path = root / "test" / part
            check_finished(path, identity)
            prices = {t: d.menu.costs[t] for t in POOLS[pool]}
            seen = []
            for doc in records(bundle(path)):
                if doc["program"] != plan["decision"]["selected"]:
                    continue
                if doc["cap"] != plan["cap"] or not doc["verified"] or doc["status"] != "frozen":
                    raise ValueError("unverified query")
                rows.append({"task": task, "pool": pool, **route(doc, prices)})
                seen.append(doc["seed"])
            if sorted(seen) != list(SEEDS):
                raise ValueError("missing selected seed")
    out.mkdir(exist_ok=False, parents=True)
    write_csv(out / "routing.csv", rows)
    save(
        out / "checks.json",
        {
            "test_lock": lock,
            "script": sha(Path(__file__)),
            "routing": sha(out / "routing.csv"),
            "paths": len(rows),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.run, args.out)
