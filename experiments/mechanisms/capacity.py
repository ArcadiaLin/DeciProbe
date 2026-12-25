"""Ordered capacity and paid group contributions for the batch-width pilot."""

from collections import Counter, defaultdict
from math import isclose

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
