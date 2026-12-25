"""Independent verifier. No planner, scoring, admission, fitter or host-adapter imports."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit, logit
from spec import HERE, SEED, TASKS, WORK

BASE = Path("runs/main4/portable-a-v1/bundle/tables")
TIERS = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
FEE = {"bal-30": 1, "hp-30": 5, "limit-60": 1}
TOTALS = Counter()


def require(ok, *why):
    if not ok:
        raise RuntimeError(*why)


def read(path):
    return json.loads(path.read_bytes())


def table(t, s, n):
    return pq.read_table(
        BASE / (n + ".parquet"), filters=[("task", "=", t), ("split", "=", s)], use_threads=False
    )


def matrix(t, s):
    c = table(t, s, "candidates").sort_by("candidate_id")
    ids = c["cid"].to_numpy()
    inv = ids.argsort().argsort()

    def align(x):
        row = x.take(x["cid"].to_numpy().argsort()[inv])
        require(np.array_equal(row["cid"].to_numpy(), ids), "join")
        return row

    raw = table(t, s, "s0")
    X = np.column_stack(
        [
            align(raw.filter(raw["tier"].to_numpy() == tier))["prob_true"].to_numpy()
            for tier in TIERS
        ]
    ).astype(float)
    y = align(table(t, s, "eval_gold"))["label"].to_numpy().astype(int)
    return c, X, y


def logits(x):
    return logit(x.clip(1e-6, 1 - 1e-6))


def grad(X, y, w, positive):
    d = X.shape[1]
    coef = np.asarray(w)
    residual = expit(X @ coef[:-1] + coef[-1]) - y
    g = np.r_[X.T @ residual + (coef[:-1] - 1 / d), residual.sum() + 0.1 * coef[-1]]
    if positive:
        require(coef[0] >= 0, "orientation")
        if coef[0] == 0:
            g[0] = min(g[0], 0.0)
    require(max(abs(g)) <= 1e-6 * len(y), "first order", g)
    TOTALS["fits"] += 1


def goal(name, raw, idx, p):
    key, grp = name.split(".")
    if grp == "all":
        pos = np.arange(len(raw))
    elif grp.startswith("b"):
        j = 64 * (int(grp[-1]) - 1)
        pos = idx[j : j + 64]
    else:
        pos = idx[: int(grp)]
    if key.startswith("G"):
        labels = p[pos, int(key[1]) - 1]
    else:
        labels = raw[pos, ("08", "2", "4", "9").index(key[:-1])]
    require(np.isfinite(labels).all(), "sample")
    return pos, (labels >= 0.5).astype(float) if key.endswith("H") else labels


def build_takes(t, s, doc, c, X):
    rows = read(WORK / "queues" / (s + "-" + t + ".json"))["rows"]
    order = {}
    cap = 10 if t == "movie_opposite" else 100
    for row in rows:
        k = row["queue"]
        require(row["k"] == (cap if row["cell"] == "limit-60" else None), "K")
        if k not in order:
            if k == "all-0":
                order[k] = np.arange(len(c))
            else:
                kind, seed = k.split("-")
                column = ("bm25" if kind == "lexical" else "random") + "_rank_" + seed
                order[k] = c[column].to_numpy().argsort()
        ix = order[k][: row["count"]]
        require(sha256(ix.astype("<i4").tobytes()).hexdigest() == row["paid"], "reading")

    def take(head):
        selected = []
        for r in rows:
            idx = order[r["queue"]][: r["count"]]
            j = r["tier"]
            p = X[idx, j]
            mode = head["kind"]
            penalty = FEE[r["cell"]]
            if mode == "raw":
                q = rank = p
            elif mode in ("rank", "cat") and j == 3:
                q = (p >= 0.5).astype(float)
                rank = q if mode == "cat" else p
            else:
                a, b = head["ab"][j]
                rank = logits(p) * a + b
                q = expit(rank)
                if mode != "fit":
                    rank = 2 * q - penalty * (1 - q)
            keep = q >= penalty / (2 + penalty)
            # Stable key order first; distinct construction from the production lexsort.
            loc = np.flatnonzero(keep)
            loc = loc[idx[loc].argsort()]
            seq = loc[(-rank[loc]).argsort(kind="stable")]
            selected.append(idx[seq[: r["k"]]])
        return selected

    return rows, take


def cal(t, doc, anchor, narrow):
    c, X, _ = matrix(t, "cal")
    keys = c["candidate_id"].to_pylist()
    idx = np.array(
        sorted(range(len(c)), key=lambda i: sha256(f"{SEED}|{t}|{keys[i]}".encode()).digest())[:256]
    )
    require([keys[i] for i in idx] == [q["key"] for q in anchor], "sample keys")
    Z = logits(X)
    p = np.full((len(c), 2), np.nan)
    p[idx] = [r["p"] for r in anchor]
    rows, take = build_takes(t, "cal", doc, c, X)
    estimands = {}
    estimates = {}
    for name, head in doc["calibration"].items():
        if head["kind"] != "fit":
            continue
        pos, y = goal(name, X, idx, p)
        for j in range(4):
            grad(Z[pos, j : j + 1], y, head["ab"][j], True)
        if name in doc["estimator"]:
            w = np.array(doc["estimator"][name]["w"])
            grad(Z[pos], y, w, False)
            estimands[name] = expit(Z @ w[:-1] + w[-1])
            estimates["sample-" + name] = (pos, y)
        else:
            estimands[name] = y
        if name in narrow:
            w3 = np.array(narrow[name]["w"])
            grad(Z[pos, :3], y, w3, False)
            estimands["three-" + name] = expit(Z[:, :3] @ w3[:-1] + w3[-1])
    programs = doc["programs"]
    stage = {}
    for cell, F in FEE.items():
        weights = {k: (v * (2 + F) - F) for k, v in estimands.items()}
        for k, (pos, y) in estimates.items():
            a = np.zeros(len(c))
            a[pos] = ((2 + F) * y - F) * len(c) / len(pos)
            weights[k] = a
        stage[cell] = weights
    for name, head in doc["calibration"].items():
        sets = take(head)
        returns = defaultdict(list)
        fees = Counter()
        for r, ids in zip(rows, sets, strict=True):
            if r["seed"]:
                k = r["cell"], r["program"]
                returns[k].append(ids)
                fees[k] += r["cost_ns"]
        for cell in FEE:
            pid = cell + "/" + name
            weights = stage[cell]
            names = list(doc["choices"][pid])
            if name in narrow:
                names.append("three-" + name)
            local = {p: np.concatenate(returns[cell, p]) for p in programs}
            # Accumulate estimated objective directly over the five frozen return lists.
            for key in names:
                vals = {p: float(weights[key][ix].sum() / 5) for p, ix in local.items()}
                if key.startswith("three-"):
                    main = narrow[name]["selected"][cell]["panel"]
                    eligible = list(main["scores"])
                    expected = main["scores"]
                    chosen = main["choice"]
                else:
                    eligible = programs
                    expected = dict(zip(programs, doc["scores"][pid][key], strict=True))
                    chosen = doc["choices"][pid][key]
                require(
                    max(abs(vals[q] - expected[q]) for q in eligible) < 1e-7,
                    "cal value",
                    t,
                    pid,
                    key,
                )
                require(
                    chosen == min(eligible, key=lambda q: (-expected[q], fees[cell, q], q)),
                    "ranking",
                    pid,
                    key,
                )
                TOTALS["cal_choices"] += 1
                if name in narrow and key == "sample-" + name:
                    main = narrow[name]["selected"][cell]["sample"]
                    require(
                        main["choice"]
                        == min(main["scores"], key=lambda q: (-expected[q], fees[cell, q], q)),
                        "narrow sampler",
                    )
                    TOTALS["cal_choices"] += 1


def test(t, doc, expected):
    c, X, y = matrix(t, "test")
    rows, take = build_takes(t, "test", doc, c, X)
    with np.load(WORK / "returns" / (t + ".npz"), allow_pickle=False) as packet:
        ids = packet["ids"]
        limits = packet["offsets"]
        names = packet["names"].tolist()
    cursor = 0
    for m in names:
        totals = defaultdict(Counter)
        for r, ret in zip(rows, take(doc["calibration"][m]), strict=True):
            actual = ids[limits[cursor] : limits[cursor + 1]]
            require(np.array_equal(actual, ret), "result", t, r["program"], r["cell"], m)
            cursor += 1
            s = totals[r["cell"], r["program"]]
            s["n"] += 1
            s["tp"] += int(y[ret].sum())
            s["fp"] += int((1 - y[ret]).sum())
            s["fee"] += r["cost_ns"]
            s["tp9"] += int((X[ret, 3] >= 0.5).sum())
        for (cell, program), s in totals.items():
            want = expected.pop((t, cell, m, program))
            k = 10 if t == "movie_opposite" else 100
            if cell != "limit-60":
                k = len(y)
            scale = 1 if cell == "limit-60" else 1000 / len(y)
            for key, base, tp in (("u", y, "tp"), ("u_9", X[:, 3] >= 0.5, "tp9")):
                fp = s["tp"] + s["fp"] - s[tp]
                miss = min(k, int(base.sum())) * s["n"] - s[tp]
                u = (s[tp] - FEE[cell] * fp - miss) * scale / s["n"]
                require(abs(float(want[key]) - u) < 1e-8, "utility", key)
            require(abs(float(want["gpu_s"]) * s["n"] - s["fee"] / 1e9) < 1e-8, "price")
            TOTALS["utilities"] += 2
    require(cursor == len(limits) - 1, "all results")
    TOTALS["return_sets"] += cursor


def main():
    data = read(WORK / "matched.json")
    three = read(WORK / "three_tier.json")["policies"]
    with (HERE / "data" / "fixed.csv").open() as f:
        expected = {(r["task"], r["cell"], r["map"], r["program"]): r for r in csv.DictReader(f)}
    for t in TASKS:
        doc = read(WORK / "choices" / (t + ".json"))
        cal(t, doc, data["data"][t], three[t])
        test(t, doc, expected)
        print(t, "verified")
    require(not expected, "extra rows")
    print(dict(TOTALS))


if __name__ == "__main__":
    main()
