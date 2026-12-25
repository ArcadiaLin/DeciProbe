"""Offline companion to the independent transfer audit. Stdlib only.

Read raw v2 knots, Movie graphs, frozen entity prompt lengths and ordered
traces. No call to V3, eval, a tokenizer or an external backend.
"""

import json
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from hashlib import file_digest, sha256
from itertools import accumulate, combinations, pairwise, product
from math import ceil, exp, log, prod
from pathlib import Path

ROOT = Path("runs/v3-slice4-extensions-20261225-r2")
WA = Path("runs/main4/workload-a-v1")
SURFACE = Path("runs/calibration/hardware-cost-surface-v2")
TIERS = ("tdec_0p8b", "tdec_9b")
S = 1 << 96


def checksum(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@cache
def cost(n, w, tier=TIERS[0], choice=False):
    """Directly interpolate the knots used in the two small fixtures."""
    t = grid[tier]
    sizes, widths = t["lengths"], t["waves"]
    assert 0 < n < sizes[-1] and widths[0] <= w <= widths[-1]

    def by_length(i):
        row = t["per_call_sec"][i]
        if n <= sizes[0]:
            slope = (row[1] - row[0]) / (sizes[1] - sizes[0])
            return max(1e-9, min(row[0], max(0, row[0] - sizes[0] * slope) + slope * n))
        j = next(j for j, x in enumerate(sizes) if n < x)
        a = (n - sizes[j - 1]) / (sizes[j] - sizes[j - 1])
        return (1 - a) * row[j - 1] + a * row[j]

    if w in widths:
        fee = by_length(widths.index(w))
    else:
        j = next(j for j, size in enumerate(widths) if size > w)
        lo, hi = map(log, (widths[j - 1], widths[j]))
        x = (log(w) - lo) / (hi - lo)
        fee = (1 - x) * by_length(j - 1) + x * by_length(j)
    value = F(fee * (t["choice_multiplier"] if choice else 1))
    assert value > 0 and S % value.denominator == 0
    return int(value * S)


def shortest(lengths):
    # DP over all legal suffixes, one prefix-sum column per width.
    columns = [[0] * 65]
    dp = [0]
    for j, length in enumerate(lengths, 1):
        columns.append([0] + [columns[-1][w] + cost(length, w) for w in range(1, 65)])
        dp.append(
            min(dp[j - w] + columns[j][w] - columns[j - w][w] for w in range(1, min(j, 64) + 1))
        )
    return dp[-1]


def graphs():
    result = defaultdict(dict)
    names = defaultdict(dict)
    with (WA / "inputs/movie_opposite.jsonl").open() as f:
        for row in map(json.loads, f):
            split, pair = row["split"], row["id"]
            film, i, j = pair.rsplit(":", 2)
            left, right = f"{film}:{i}", f"{film}:{j}"
            assert left == row["shared_id"] and int(i) < int(j)
            assert pair not in result[split]
            result[split][pair] = (left, right)
            for key, member in (("a", left), ("b", right)):
                text = row["inputs"][key]["review_text"]
                assert text and names[split].setdefault(member, text) == text
    assert not set(names["test"].values()) & set(names["cal"].values())
    for split, graph in result.items():
        films = defaultdict(set)
        for entity in names[split]:
            films[entity.rsplit(":", 1)[0]].add(entity)
        expected = {frozenset(p) for s in films.values() for p in combinations(s, 2)}
        assert {frozenset(p) for p in graph.values()} == expected
        assert len(expected) == len(graph)
    return result, names


def check_frontier(direct, paid, full, cert):
    # For this graph W64 achieves every row minimum. Use sorted lists for the
    # tails and forward propagation on lengths for the premium lower bound.
    n = len(direct)
    floors = {c: cost(x, 64) for c, (_, x) in direct.items()}
    assert n % 64 == 0 and sum(floors.values()) == full
    worst = list(accumulate(sorted(floors.values(), reverse=True), initial=paid))
    best = list(accumulate(sorted(floors.values()), initial=paid))
    overhead, tail = [0], [0]
    for w in range(1, 65):
        extra = sorted(cost(x, w) - floors[c] for c, (_, x) in direct.items())
        assert min(extra) >= 0
        overhead.append(sum(extra[:w]))
        tail.append(sum(extra[-w:]))
    upper = [x + tail[j % 64] for j, x in enumerate(worst)]
    k = next(j for j, x in enumerate(upper) if x >= full)
    assert k - 1 == cert["guaranteed_through"] and k == cert["counterexample_count"]
    assert F(max(upper[:k]), S) == F(cert["guaranteed_hold"]) < F(full, S)
    # The high-price subset alone already exceeds the direct bill, even if all
    # residual groups could magically be packed at per-item minimum prices.
    assert worst[k] > full
    ids = sorted(sorted(direct), key=floors.get, reverse=True)[:k]
    keys = [direct[c][0] for c in ids]
    assert (
        sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
        == cert["counterexample_keys"]
    )
    shortest = [0] + [float("inf")] * n
    for i in range(n):
        for j in range(i + 1, min(i + 64, n) + 1):
            shortest[j] = min(shortest[j], shortest[i] + overhead[j - i])
    assert F(worst[k] + shortest[k], S) == F(cert["counterexample_lower"])
    lower = [x + h for x, h in zip(best, shortest, strict=True)]
    end = 1 + max(j for j, x in enumerate(lower) if x < full)
    assert end == cert["no_saving_from"]
    assert F(min(lower[end:]), S) == F(cert["no_saving_suffix_lower"]) >= F(full, S)
    print("Movie strict saving through", k - 1, "counterexample", k, "all lose from", end)


def movie():
    f = Path("runs/v3-slice4-extensions-20261225-r3/movie.json")
    assert checksum(f) == "12b7fe60f672b9daf180b6d1527d2b0fca742b3a5f9f4277e543e71e6c9f1e98"
    m = read(f)
    assert all(checksum(Path(p)) == digest for p, digest in m["code"].items())
    assert m["surface"] == surface_id
    assert m["input"] == checksum(WA / "inputs/movie_opposite.jsonl")
    graph, names = graphs()
    snap = read(WA / "snapshot/manifest.json")
    path = WA / "snapshot/movie_opposite.jsonl"
    assert snap["files"]["movie_opposite"] == checksum(path) and snap["version"] == m["snapshot"]
    direct = defaultdict(dict)
    with path.open() as fp:
        for row in map(json.loads, fp):
            assert row["structure"] != "S4"
            if row["structure"] == "S0":
                t, s, c = row["tier"], row["split"], row["candidate_id"]
                assert c not in direct[s, t] and not any(
                    row.get(k) for k in ("overflow", "invalid", "error")
                )
                assert row["rendered_input_hash"] and 0 <= row["prob_true"] <= 1
                direct[s, t][c] = (row["fingerprint"], row["prompt_tokens"])
    for s in ("cal", "test"):
        u = m["inventory"][s]
        order = u["ordered"]
        assert sorted(names[s]) == [i for i, k, n in order]
        assert len({k for i, k, n in order}) == len(names[s]) == u["missing"]
        assert len(graph[s]) == u["pairs"]
        for t in snap["checkpoints"]:
            assert direct[s, t].keys() == graph[s].keys()
        paid = 0
        for start in range(0, len(order), 32):
            block = order[start : start + 32]
            paid += sum(cost(n, len(block)) for i, k, n in block)
        assert F(paid, S) == F(u["gpu_s"])
        print(
            "Movie",
            s,
            len(order),
            len(graph[s]),
            "S4 below 96 tokens",
            sum(n < 96 for i, k, n in order),
            "GPU-s",
            paid / S,
        )
    low = direct["test", TIERS[0]]
    edges = sorted(low)
    lengths = [low[c][1] for c in edges]
    full = shortest(lengths)
    assert F(full, S) == F(m["baseline"])
    check_frontier(low, paid, full, m["count_certificate"])
    W = 32
    premium = max(
        sum(sorted((max(0, cost(n, t) - cost(n, W)) for n in lengths), reverse=True)[:t])
        for t in range(1, W)
    )
    totals = [paid + premium]
    for b in sorted([cost(n, W) for n in lengths], reverse=True):
        totals.append(totals[-1] + b)
    cross = m["crossing"]
    n = sum(x < full for x in totals) - 1
    assert n == cross["limit"] and n > W
    assert [F(x, S) for x in totals[n : n + 2]] == [F(cross["hold"]), F(cross["next_hold"])]
    # The synthetic uncertainty trigger is exactly incidence to an ambiguous vertex.
    bits = {e: sha256(("controlled/v1/" + e).encode()).digest() for e in names["test"]}
    ambiguous = {e for e, b in bits.items() if not b[1] % 8}
    assert len(ambiguous) == 15
    identity = {k: n for e, k, n in order}
    shape = identity | dict(low.values())
    assert len(shape) == len(low) + len(identity)
    for scenario, run in m["paths"].items():
        controlled = scenario == "controlled"
        repair = [c for c in edges if not controlled or ambiguous.intersection(graph["test"][c])]
        chosen = repair[: run["limit"]]
        assert (run["composed"], run["residual"], run["unresolved"]) == (
            len(edges) - len(repair),
            len(chosen),
            len(repair) - len(chosen),
        )
        assert F(totals[run["limit"]], S) == F(run["hold"]) <= F(run["cap"])
        expected = list(identity) + [low[c][0] for c in chosen]
        assert [k for block, _ in run["waves"] for k in block] == expected
        spent = 0
        for block, fee in run["waves"]:
            assert 1 <= len(block) <= 64 and len({k in identity for k in block}) == 1
            bill = sum(cost(shape[k], len(block)) for k in block)
            assert F(bill, S) == F(fee)
            spent += bill
        assert spent == paid + shortest([low[c][1] for c in chosen])
        assert F(spent, S) == F(run["gpu_s"]) <= F(run["hold"])
        assert F(spent - paid, S) == F(run["residual_gpu_s"])
        verify_return(run, graph["test"], bits, set(chosen), set(repair), m["calibration"])
        print(
            "Movie",
            scenario,
            len(run["waves"]),
            "waves, repaired",
            len(chosen),
            "unresolved",
            run["unresolved"],
            "GPU-s",
            spent / S,
        )


def verify_return(run, graph, bits, chosen, repair, calibration):
    def fit(x, coeff):
        a, b = coeff
        return 1 / (1 + exp(-a * log(x / (1 - x)) - b))

    yes = []
    for c, (u, v) in graph.items():
        opposite = bool((bits[u][0] ^ bits[v][0]) & 1)
        if c in chosen:
            direct = 0.97 if opposite else 0.03
        elif c in repair:
            continue
        else:
            # Both vertices are supported. Their two poles have masses .95/.03.
            feature = 0.95**2 + 0.03**2 if opposite else 2 * 0.95 * 0.03
            direct = fit(feature, calibration["pair_ab"])
        prob = fit(direct, calibration["direct_ab"])
        if c not in repair:
            assert abs(prob - 1 / 3) > 0.1
        assert (prob >= 1 / 3) == opposite
        if prob >= 1 / 3:
            yes.append((-prob, c))
    ordered = [c for _, c in sorted(yes)]
    assert len(ordered) == run["returned"]
    assert sha256(json.dumps(ordered, separators=(",", ":")).encode()).hexdigest() == run["frozen"]


def cloud():
    f = ROOT / "cloud.json"
    assert checksum(f) == "3238e7d9038c32a3b7da36dae28c8cd9ef79bed76f425af200f3e73307a0bae9"
    m = read(f)
    assert m["pricing"] == surface_id
    for p, digest in (
        m["dependencies"]
        | {
            "experiments/v3_slice4_cloud.py": m["source"],
            "system/v3/heterogeneous.py": m["adapter"],
            "system/v3/confirmation_bounds.py": m["bounds"],
        }
    ).items():
        assert checksum(Path(p)) == digest
    price = F(m["price_per_million"]) / 1_000_000
    assert price == F(1, 10**7)
    assert m["single_tokens"] == 4480 and m["mq_tokens"] == 1408 and m["s2_tokens"] == 1472
    assert len(set(m["fingerprints"])) == 32
    for t in TIERS:
        point = F(32 * cost(1120, 32, t), S)
        group = F(32 * cost(1472, 32, t, True), S)
        for name, fee in {
            "S0": 4 * point,
            "closed": group,
            "witness": group + point,
            "expanded": group + 4 * point,
        }.items():
            quoted = m["local"][t][name]
            assert F(quoted["gpu_s"]) == fee
            assert F(quoted["tie_usd_per_gpu_hour"]) * fee == 3600 * 32 * price * 1408
    curve = []
    for n, r in enumerate(m["curve"]):
        full, tail = divmod(128 - 4 * n, 32)
        gpu = F(
            32 * full * cost(1120, 32, TIERS[1])
            + (tail * cost(1120, tail, TIERS[1]) if tail else 0),
            S,
        )
        usd = price * n * 1408
        assert n == r["orders"] and gpu == F(r["gpu_s"]) and usd == F(r["usd"])
        assert usd + gpu / 2400 == F(r["at_1.50"]) and r["nondominated"]
        curve.append((gpu, usd))
    assert len(curve) == 33 and all(g > h and d < e for (g, d), (h, e) in pairwise(curve))
    possible = [i for i, (g, d) in enumerate(curve) if g <= curve[16][0] and d <= curve[16][1]]
    assert possible == m["feasible_at_middle"] == [16]
    p = (F(4, 5), F(3, 5), F(1, 2), F(2, 5), F(1, 4))
    tiers = ((2, 3), (2, 2), (1, 3), (2, 1), (1, 1))
    prices = ((0, 0), (F(1, 4), F(1, 4)), (F(3, 10), F(1, 5)), (F(1, 2), F(1, 2)))
    for bins in (None, 16, 128):
        row = m["independent_example"][str(bins)]
        curves = []
        for a, b in prices:
            net = [max(F(), v - a * g, v - b * d) for v, (g, d) in zip(p, tiers, strict=True)]
            if bins:
                net = [F(ceil(bins * v), bins) for v in net]
            curves.append([2 * (a + b) + max(map(sum, combinations(net, j))) for j in range(6)])
        R = list(map(min, zip(*curves, strict=True)))
        assert R == list(map(F, row["prefix"]))
        slopes = [b - a for a, b in pairwise(R)]
        expected = sum(
            min(2, sum(bits)) * prod(x if b else 1 - x for x, b in zip(slopes, bits, strict=True))
            for bits in product((0, 1), repeat=5)
        )
        assert expected == F(row["upper"])
    print("Gemini offline: 33 paths, 8 ties, 3 independent menus checked by outcome enumeration")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    meta = read(SURFACE / "manifest.json")
    surface_id = meta["version"]
    assert checksum(SURFACE / "surface.json") == meta["artifacts"]["surface.json"]
    grid = read(SURFACE / "surface.json")["tiers"]
    movie()
    cloud()
    print("PASS offline fixture audit")
