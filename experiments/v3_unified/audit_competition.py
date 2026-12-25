"""Independent C audit. Run from the repository root, targeting a sealed phase.

    python -m experiments.v3_unified.audit_competition --self-test
    python -m experiments.v3_unified.audit_competition --phase test --run RUN --out FRESH.json

No optimizer, selector, scorer or replay calls. The independent A auditor supplies
the reference score formula, S0 tariff and forward shortest paths. Only a full
test audit opens test labels, after all upstream cells and locks are checked.
Physical verification of individual calls belongs to check_path. This audit
checks the recorded ledger, frozen identities, selection and evaluation.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations, product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .audit_surfaces import (
    BUNDLE,
    INVENTORY,
    LIMITS,
    NS,
    POOLS,
    REFERENCE,
    SEEDS,
    SNAPSHOT,
    SURFACE,
    SURFACE_SHA,
    TARIFF,
    TIERS,
    check,
    csv_rows,
    digest,
    metrics,
    paths,
    price_lookup,
    sha,
)

PHASES = ("cal", "plan", "test")
MASKS = {k: list(map(int, v)) for k, v in POOLS.items() if len(v) != 3}
CASES = ("logical-150", "direct-150", "bal-30", "joint-30", "limit-30", "transfer-30", "cold-30")
FULL = CASES[:2]
SHIFT = CASES[-2:]
MOVIES = ("movie_same", "movie_opposite")
N_SEEDS = len(SEEDS)


def unique(pairs):
    doc = dict(pairs)
    check(len(doc) == len(pairs), "duplicate JSON key")
    return doc


def read(path, expected=None):
    b = path.read_bytes()
    if expected is not None:
        check(sha256(b).hexdigest() == expected, "changed metadata", path)
    return json.loads(b, object_pairs_hook=unique)


def clauses(case):
    name, pct = case.split("-")
    return {
        "name": name,
        "percent": int(pct),
        "fp": 5 if name == "joint" else 1,
        "limited": name == "limit",
        "coverage": name + "_full" if case in FULL else "best_effort",
        "epsilon_pct": 2 if case in FULL else 20 if name == "joint" else None,
        "environment": name if case in SHIFT else "cal",
    }


def transfer(inventory):
    buckets = defaultdict(list)
    for r in inventory:
        if r["split"] == "cal":
            buckets[r["op"], r["source"]].append(r["task"])
    rotation = {}
    for (op, _), tasks in buckets.items():
        if len(tasks) > 1:
            ring = sorted(tasks)
        else:
            ring = sorted(t[0] for (o, _), t in buckets.items() if o == op and len(t) == 1)
            if len(ring) == 1:
                ring = sorted(k for (o, _), t in buckets.items() if o == op for k in t)
        for task in tasks:
            source = ring[(ring.index(task) + 1) % len(ring)]
            check(source != task, "target used for transfer", task)
            rotation[task] = source
    return rotation


def manifest(root):
    doc = read(root / "manifest.json")
    ver = read(BUNDLE / "metadata/versions.json")
    registry = csv_rows(BUNDLE / "tables/tasks.csv")
    tasks = ver["tasks"]
    check(len(tasks) == len(set(tasks)) == 27 and len(registry) == 54, "incomplete task list")
    check(
        {(r["task"], r["split"]) for r in registry} == set(product(tasks, ("cal", "test"))),
        "splits",
    )
    check(len({r["source"] for r in registry}) == 12, "sources")
    check(len({(r["task"], r["op"], r["source"]) for r in registry}) == 27, "task identity")
    check(
        doc["schema"] == "deciprobe-unified-v1" and doc["step"] == "C" and doc["tasks"] == tasks,
        "step",
    )
    check(
        doc["reference"] == ver["reference"] == REFERENCE and doc["tiers"] == ver["tiers"] == TIERS,
        "DM",
    )
    check(
        doc["snapshot"] == ver["snapshot"] == SNAPSHOT
        and doc["inventory"] == sha(BUNDLE / "SHA256SUMS") == INVENTORY,
        "snapshot",
    )
    check(doc["seeds"] == ver["execution_seeds"] == SEEDS and doc["pools"] == MASKS, "seeds/pools")
    check(
        doc["surface"] == read(SURFACE / "manifest.json")["version"] == TARIFF
        and sha(SURFACE / "surface.json") == SURFACE_SHA,
        "surface",
    )
    check(
        doc["contracts"] == [clauses(case) for case in CASES]
        and doc["transfer"] == transfer(registry),
        "contracts or drift map",
    )
    here = Path("experiments/v3_unified")
    sources = [
        here / x
        for x in (
            "PROTOCOL.md",
            "C.md",
            "protocol.py",
            "data.py",
            "settings.py",
            "competition.py",
            "check_path.py",
            "common.py",
            "metrics.py",
            "public.py",
        )
    ]
    sources.extend(
        [
            *Path("system/v3").rglob("*.py"),
            *Path("system/v2").rglob("*.py"),
            Path("system/hardware_cost.py"),
            Path("system/contracts.py"),
            Path("uv.lock"),
        ]
    )
    check(doc["code"] == {str(p): sha(p) for p in sources}, "changed or missing frozen source")
    return doc, registry


def cells(phase):
    return product(CASES[:-1] if phase == "cal" else CASES, MASKS)


def key(phase, task, case, pool):
    return f"{phase}/{task}/{case}__{pool}.json"


def seal(root, phase, tasks, identity):
    files = {key(phase, t, *pair) for t in tasks for pair in cells(phase)}
    found = {str(p.relative_to(root)) for p in (root / phase).rglob("*.json")}
    traces = {str(p.relative_to(root)) for p in (root / phase).rglob("*.jsonl.gz")}
    expected = {k[:-5] + ".jsonl.gz" for k in files} if phase != "plan" else set()
    check(
        found == files and traces == expected,
        "extra/missing cells",
        phase,
        found ^ files,
        traces ^ expected,
    )
    parts = {k: sha(root / k) for k in sorted(files)}
    lock = {"digest": digest([identity, phase, parts]), "cells": len(files)}
    check(lock == read(root / f"{phase}.lock.json"), "stage seal", phase)
    return lock, parts


def query(info, case, basis):
    n = int(info["candidates"])
    c = clauses(case)
    cap = basis[3 if case in FULL else 0] * c["percent"] // 100
    tune = cap // 20 if case in SHIFT else 0
    eps = None if c["epsilon_pct"] is None else n * c["epsilon_pct"] / 100
    limit = LIMITS.get(info["task"], 100) if c["limited"] else None
    budget = {
        "part": 0.0,
        "exec": cap / NS,
        "tune": tune / NS,
        "audit": 0.0,
        "units": [[k, "gpu_s"] for k in ("part", "exec", "tune", "audit")],
        "pools": [{"name": "local", "accounts": ["exec", "tune"], "cap": cap / NS}]
        if case in SHIFT
        else [],
        "release_unused_tune": False,
    }
    q = {
        "op": info["op"],
        "limit": limit,
        "r_tp": 1.0,
        "l_fp": c["fp"],
        "l_fn": 1.0,
        "budgets": budget,
        "utility_floor": None,
        "epsilon_ref": eps,
        "reference": REFERENCE,
        "allow_prior_admission": False,
        "join_left": "",
        "join_right": "",
        "self_join": info["task"] in MOVIES,
    }
    contract = {
        "query": q,
        "coverage": c["coverage"],
        "evidence": "any_direct",
        "objective": "min_cost_under_quality" if case in FULL else "max_utility_under_budget",
        "risk": "expected",
        "cardinality": None,
    }
    return {
        "n": n,
        "cap": cap,
        "tune_limit": tune,
        "epsilon": eps,
        "limit": limit,
        "contract": digest(contract),
    }


def column(info, table, columns, **filters):
    where = {"task": info["task"], "split": info["split"], **filters}
    return pq.read_table(
        BUNDLE / "tables" / f"{table}.parquet",
        filters=[(k, "=", v) for k, v in where.items()],
        columns=columns,
        use_threads=False,
    )


def align(rows, field, ids, *, subset=False):
    observed = rows[field].to_pylist()
    index = dict(zip(observed, range(len(rows)), strict=True))
    check(
        len(index) == len(rows) and (subset or len(ids) == len(index)) and set(ids) <= index.keys(),
        "unaligned receipt",
        field,
    )
    return rows.take(np.fromiter((index[x] for x in ids), dtype=np.int64))


def answers(info, ids):
    raw = align(column(info, "s0", ["cid", "prob_true", "raw_ge_05"], tier=TIERS[3]), "cid", ids)
    p = raw["prob_true"].to_numpy()
    ref = p >= 0.5
    check(
        np.all((p >= 0) & (p <= 1)) and np.array_equal(ref, raw["raw_ge_05"].to_numpy()),
        "reference",
    )
    if info["split"] == "cal":
        return {"ref": ref}
    g = align(column(info, "eval_gold", ["cid", "label", "reference_9b"]), "cid", ids)
    gold = g["label"].to_numpy()
    check(
        np.array_equal(g["reference_9b"].to_numpy(), ref) and np.isin(gold, [0, 1]).all(),
        "missing or incompatible labels",
    )
    return {"ref": ref, "gold": gold}


@cache
def choice_prices(tier):
    """Apply the S2 multiplier before per-call rounding, directly from v2."""
    surface = read(SURFACE / "surface.json")
    t = surface["tiers"][TIERS[tier]]
    factor = t.get("choice_multiplier", 1.0)
    if factor == 1:
        return price_lookup()[tier]
    x = np.arange(surface["context_limit"])
    knots = np.array(t["lengths"])
    values = np.array(t["per_call_sec"])
    high = np.searchsorted(knots, x, side="right").clip(1, len(knots) - 1)
    alpha = (x - knots[high - 1]) / (knots[high] - knots[high - 1])
    rates = values[:, high - 1] * (1 - alpha) + values[:, high] * alpha
    low = x <= knots[0]
    slope = (values[:, 1] - values[:, 0]) / (knots[1] - knots[0])
    rates[:, low] = np.clip(
        np.maximum(0, values[:, 0] - slope * knots[0])[:, None] + np.outer(slope, x[low]),
        1e-9,
        values[:, :1],
    )
    tail = x >= knots[-1]
    slope = np.maximum(0, (values[:, -1] - values[:, -2]) / (knots[-1] - knots[-2]))
    rates[:, tail] = values[:, -1:] + np.outer(slope, x[tail] - knots[-1])
    grid = list(map(math.log, t["waves"]))
    result = np.zeros((64, len(x)), np.int64)
    for i in range(64):
        z = math.log(i + 1)
        j = min(len(grid) - 1, max(1, int(np.searchsorted(grid, z))))
        blend = (z - grid[j - 1]) / (grid[j] - grid[j - 1])
        result[i] = np.ceil(((1 - blend) * rates[j - 1] + blend * rates[j]) * factor * NS)
    return result


def tariff(t, tokens, choice=False):
    prices = choice_prices(t) if choice else price_lookup()[t]
    check(np.all((tokens > 0) & (tokens < prices.shape[1])), "unpriced prompt")
    return np.ascontiguousarray(prices[:, tokens].T)


def public(info, phase):
    """Project only keys and prices at lock time. Preserve native group order."""
    cols = ["candidate_id", "cid"]
    if phase == "plan":
        cols += ["bm25", "source_candidate_key", "shared_group"]
        cols.extend(f"{o}_rank_{s}" for o, s in product(("bm25", "random"), SEEDS))
    c = column(info, "candidates", cols).sort_by("candidate_id")
    keys = tuple(c["candidate_id"].to_pylist())
    ids = tuple(c["cid"].to_pylist())
    n = int(info["candidates"])
    check(len(c) == len(set(keys)) == len(set(ids)) == n, "candidate identity")
    if phase == "test":
        return ids, None
    table = column(info, "s0", ["cid", "tier", "prompt_tokens"])
    check(len(table) == int(info["s0_calls"]) == 4 * n, "missing direct prices")
    tok = np.stack(
        [
            align(table.filter(table["tier"].to_numpy() == name), "cid", ids)[
                "prompt_tokens"
            ].to_numpy()
            for name in TIERS
        ]
    )
    cost = [tariff(t, tok[t]) for t in range(4)]
    out = {"basis": [int(a[:, 31].sum()) for a in cost]}
    if phase == "cal":
        return ids, out
    h = sha256()

    def add(x):
        data = repr(x).encode()
        h.update(len(data).to_bytes(8, "little") + data)

    def array(x):
        add((x.shape, x.dtype.str))
        h.update(np.ascontiguousarray(x))

    entities = ()
    if info["op"] == "join":
        if info["task"] in MOVIES:
            entities = tuple(
                tuple(sorted(k.split("::"))) for k in c["source_candidate_key"].to_pylist()
            )
            check(all(len(set(pair)) == len(pair) == 2 for pair in entities), "movie endpoints")
        else:
            check(not c["shared_group"].null_count, "missing entity")
            entities = tuple((str(k),) for k in c["shared_group"].to_pylist())
    add((keys, entities, tuple(TIERS)))
    x = c["bm25"].to_numpy()
    check(np.isfinite(x).all(), "BM25")
    array(x)
    orders = {}
    for s in SEEDS:
        rank = c[f"random_rank_{s}"].to_numpy()
        order = rank.argsort()
        lexical = order[np.argsort(-x[order], kind="stable")]
        reverse = order[np.argsort(x[order], kind="stable")]
        check(
            np.array_equal(rank[order], np.arange(n))
            and np.array_equal(c[f"bm25_rank_{s}"].to_numpy()[lexical], np.arange(n)),
            "seeded order",
        )
        orders[s] = {"random": order, "lexical": lexical, "reverse": reverse}
        add(s)
        array(rank)
    for t, a in enumerate(cost):
        add(t)
        array(a)
    out.update(cost=cost, tokens=tok, orders=orders, half=x > np.median(x), cold=h.hexdigest())
    g = column(
        info,
        "groups",
        ["gid", "members", "size", "requested_k"],
        scheme="single",
        has_observation=True,
        requires_bge=False,
    )
    gids = tuple(g["gid"].to_pylist())
    index = dict(zip(ids, range(n), strict=True))
    groups = tuple(tuple(index[i] for i in row) for row in g["members"].to_pylist())
    check(len(set(gids)) == len(g) and set(g["requested_k"].to_pylist()) <= {4, 8}, "group layout")
    check(
        all(
            len(set(r)) == len(r) == m and 2 <= m <= 8
            for r, m in zip(groups, g["size"].to_pylist(), strict=True)
        ),
        "members",
    )
    add((gids, groups))
    array(g["requested_k"].to_numpy())
    for t, name in enumerate(TIERS):
        r = align(
            column(info, "reductions", ["gid", "s1_tokens", "s2_tokens"], tier=name),
            "gid",
            gids,
            subset=True,
        )
        for kind in ("S1", "S2"):
            add((t, kind))
            array(tariff(t, r[kind.lower() + "_tokens"].to_numpy(), kind == "S2"))
    out.update(ordinary=h.hexdigest(), group_count=len(g))
    return ids, out


def registry(case, pool, op, source_names):
    """Rebuild structural programs. Optional fitted bands/effects need source support."""
    tiers = MASKS[pool]
    menu = {}
    cold = case == "cold-30"
    full = case in FULL

    def add(name, kind, indices):
        menu[name] = [
            kind,
            name.split("/")[0],
            kind in {"stop", "probe", "conditional", "queue"},
            list(indices),
        ]

    for t in tiers:
        tag = TIERS[t][5:]
        for family in ("B", "B64", "B_opt_batch"):
            for label in ("fixed", "lexical"):
                add(f"{family}/{label}_{tag}", "queue", [t])
        if not full:
            add(f"ProbeFreeze/{t}", "probe", [t])
    for a, b in permutations(tiers, 2):
        for order in ("lexical", "random"):
            add(f"Stripe/{order}/{a}{b}", "stripe", [a, b])
    if not full:
        add("Stop", "stop", [])
        add("Adaptive/reuse", "adaptive", tiers)
        if case in SHIFT and 3 in tiers:
            add("Adaptive/value", "adaptive", tiers)
    if cold:
        return menu
    if 3 in tiers:
        families = ["B", "B64", "B_opt_batch"]
        if case == "limit-30":
            families += ["FillB", "FillB64"]
        for t in set(tiers) & {0, 1}:
            for family in families:
                variants = ["band_cascade"]
                if t == 0 and family != "B_opt_batch":
                    variants.append("interleaved")
                for variant in variants:
                    for order in ("_lex", "") if t == 0 else ("_lex",):
                        add(f"{family}/{variant}_{TIERS[t][5:]}_9b{order}_t95", "queue", [t, 3])
    for a, b in combinations(tiers, 2):
        add(f"Capped/{a}>{b}/risk0.5", "conditional", [a, b])
        if not full:
            add(f"Capped/{a}>{b}/risk0.75", "conditional", [a, b])
        elif b == 3 and f"Capped/{a}>3/fitted" in source_names:
            add(f"Capped/{a}>3/fitted", "conditional", [a, b])
    grouped = case != "direct-150" and "Mixed/group/1" in source_names
    for variant in ("direct", "group") if grouped else ("direct",):
        add(f"Mixed/{variant}/1", "mix", tiers)
        if full:
            add(f"Mixed/{variant}/0.5", "mix", tiers)
    if not full:
        add("Adaptive/slots", "adaptive", tiers)
        if grouped:
            add("Adaptive/hybrid", "adaptive", tiers)
        if op == "join" and "Adaptive/entity" in source_names:
            add("Adaptive/entity", "adaptive", tiers)
    return menu


def mean(xs):
    return math.fsum(xs) / len(xs) if len(xs) else None


def evaluate(row, q, case, labels, tiers):
    spent = tune = 0
    count = Counter()
    for k, t, purpose, ids, fee, hold in row["waves"]:
        check(
            t in tiers and k in {"S0", "S1", "S2"} and 0 < len(ids) <= 64,
            "wrong primitive, tier or width",
        )
        check(type(fee) is int and type(hold) is int and fee > 0 and hold >= 0, "charge")
        spent += fee
        check(spent + hold <= q["cap"], "unfunded continuation")
        if purpose == "anchor":
            check(
                t == 3 and k == "S0" and len(ids) == 1 and row["program"] == "Adaptive/value",
                "anchor",
            )
            tune += fee
        count[k, t, purpose] += len(ids)
    check([list(k) + [v] for k, v in sorted(count.items())] == row["counts"], "dispatch totals")
    check(
        spent == row["spent"]
        and tune == row["tune"] <= q["tune_limit"]
        and count["S0", 3, "anchor"] <= 4,
        "shared pool",
    )
    check(
        row["verified"] is True and bool(row["stop"]) and min(row["cpu"], row["wall"]) >= 0,
        "unfinished",
    )
    n = q["n"]
    judged, closed = row["judged"], row["closed"]
    check(
        type(judged) is int
        and type(closed) is int
        and min(judged, closed) >= 0
        and judged + closed <= n,
        "counts",
    )
    if case in FULL:
        check(judged + closed == n and (case == FULL[0] or not closed), "coverage")
    if case in ("direct-150", "cold-30"):
        check(not closed and all(k == "S0" for k, _, _ in count), "unauthorized closure")
    ids = row["result"]
    check(
        len(ids) == len(set(ids)) <= judged and all(type(x) is int and 0 <= x < n for x in ids),
        "output identities",
    )
    check(q["limit"] is None or len(ids) <= q["limit"], "shared quota")
    check(
        sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest() == row["returned"],
        "ordered return hash",
    )
    for label in ("ref", "gold"):
        expected = None
        if label in labels:
            expected = metrics(
                labels[label], np.array(ids, np.int64), q["limit"], clauses(case)["fp"]
            )
        check(row[label] == expected, "label score", label, row[label], expected)


def trace(path, meta, case, q, labels, menu, plan):
    split = "test" if plan is not None else "cal"
    names = plan["test_set"] if plan is not None else sorted(menu)
    check(
        len(names) * N_SEEDS == len(meta["rows"]) and names == sorted(set(names)),
        "trajectory count",
    )
    check(sha(path) == meta["trace_sha"], "changed trace", path)
    groups = defaultdict(list)
    with gzip.open(path, "rb") as stream:
        for brief, (name, seed), line in zip(
            meta["rows"], product(names, SEEDS), stream, strict=True
        ):
            row = json.loads(line, object_pairs_hook=unique)
            check(
                {k: v for k, v in row.items() if k not in ("waves", "events", "result")} == brief,
                "trace summary",
            )
            _, family, base, tiers = menu[name]
            common = {
                "program": name,
                "family": family,
                "baseline": base,
                "seed": seed,
                "split": split,
                "n": q["n"],
                "cap": q["cap"],
                "epsilon": q["epsilon"],
                "limit": q["limit"],
            }
            check(common.items() <= row.items(), "path identity", path, name, seed)
            reserve = row["reserve"]
            check(
                type(reserve) is int and (reserve > 0 if case in FULL else reserve == 0), "reserve"
            )
            if split == "test" and case in FULL:
                check(reserve == plan["holds"][name][SEEDS.index(seed)], "changed reserve")
            if reserve > q["cap"]:
                check(
                    split == "cal"
                    and row
                    == common | {"reserve": reserve, "status": "insufficient_completion_reserve"},
                    "invalid skipped run",
                )
            else:
                forecast = None if split == "cal" else plan["decision"]["forecasts"].get(name)
                check(
                    row["status"] == "frozen" and row["forecast"] == forecast,
                    "forecast or incomplete",
                )
                evaluate(row, q, case, labels, tiers)
            groups[name].append(brief)
    return dict(groups)


def estimates(groups):
    result = {}
    for name, rows in groups.items():
        check(
            [r["seed"] for r in rows] == SEEDS
            and all(r["split"] == "cal" and r.get("gold") is None for r in rows),
            "seeded calibration",
        )
        if all(r["status"] == "frozen" for r in rows):
            result[name] = {
                "utilities": [float(r["ref"]["u"]) for r in rows],
                "fees": [r["spent"] / r["n"] for r in rows],
                "losses": [r["ref"]["loss"] / r["n"] for r in rows],
                "source": "cal",
            }
    return result


def role(name):
    policy = name.split("/")[1]
    if policy.startswith("interleaved"):
        return "interleaved"
    if policy.startswith("band_cascade"):
        return "cascade"
    return "lexical" if policy.startswith("lexical") else "random"


def decision(q, case, menu, stats, holds, infeasible):
    """Apply primary/secondary/retention/name order once to entire programs."""
    blocked = {}
    forecasts = {}
    ranks = {}
    for k, (_, _, base, _) in menu.items():
        if k not in stats:
            blocked[k] = "missing policy estimate"
            continue
        if k in holds and max(holds[k]) > q["cap"]:
            blocked[k] = "insufficient completion reserve"
            continue
        e = stats[k]
        eps = q["epsilon"]
        if eps is not None:
            loss = mean(e["losses"]) * q["n"]
            forecasts[k] = loss
            if loss - eps > 1e-12:
                blocked[k] = "predicted loss above tolerance"
                continue
            forecasts[k] = min(eps, loss)
        fee = mean(e["fees"])
        neg = -mean(e["utilities"])
        ranks[k] = ((fee, neg) if case in FULL else (neg, fee)) + (not base, k)
    order = sorted(ranks, key=ranks.get)
    selected = order[0] if order else None
    baseline = next((k for k in order if menu[k][2]), None)
    families = {}
    comparators = {}
    for k in order:
        if menu[k][0] == "queue":
            comparators.setdefault(role(k), k)
        families.setdefault(menu[k][1], k)
    status = "selected" if selected else "infeasible_direct_cost" if infeasible else "unresolved"
    d = {
        "selected": selected,
        "baseline": baseline,
        "blocked": blocked,
        "forecasts": forecasts,
        "families": families,
        "status": status,
    }
    keep = {baseline, selected, *comparators.values(), *families.values()} - {None}
    keep.update(
        k for k in ranks if menu[k][0] == "adaptive" or k in ("Mixed/group/1", "Mixed/direct/1")
    )
    return {"decision": d, "comparators": comparators, "test_set": sorted(keep)}


def fixed(prices, order, cap):
    """A W64 prefix with a single repriced tail, enumerating all tail sizes."""
    n = len(order)
    width = n // 64 * 64
    bills = prices[order[:width], 63].reshape(-1, 64).sum(axis=1).cumsum()
    blocks = int(np.count_nonzero(bills <= cap))
    start = 64 * blocks
    base = int(bills[blocks - 1]) if blocks else 0
    tail = order[start : start + 63]
    cost = np.r_[0, prices[tail, : len(tail)].cumsum(axis=0).diagonal()]
    width = int(np.flatnonzero(cost <= cap - base)[-1])
    return start + width, base + int(cost[width])


def grid():
    """Joint mass of (score region, reference bit) for each of the six worlds.

    For the nonreference tier, bins 0..4 reject, 5..7 and 8..15 admit.
    Each of those regions consists of equiprobable bins given the world and bit.
    The reference tier has exactly one supported positive and one negative bin.
    """
    prior = np.array(list(product((0.05, 0.5, 0.95), (0.6, 0.9))))
    p, a = prior.T
    neg, pos = 1 - p, p
    lower = np.column_stack((neg * a, pos * (1 - a)))
    upper = np.column_stack((neg * (1 - a), pos * a))
    low = np.stack((lower * 5 / 8, lower * 3 / 8, upper), axis=1)
    high = np.zeros_like(low)
    high[:, 0, 0], high[:, 2, 1] = neg, pos
    result = {}
    for t in range(4):
        mass = high if t == 3 else low
        gain = 2 * mass[:, 1:, 1].sum(axis=1) - mass[:, 1:, 0].sum(axis=1)
        result[t] = (mass / len(p), gain)
    return result


def initial_moments():
    """Reconstruct the binary64 bids from the six symmetric cold worlds.

    Both lexical halves have identical initial laws. The reference predictor
    uses the label marginal of the first enabled tier, always nonreference in C.
    Accumulate normalized bins in score order before averaging across worlds.
    Closing the formulas algebraically would move ties by a few ulps.
    """
    low, ref = [], []
    for p, accuracy in product((0.05, 0.5, 0.95), (0.6, 0.9)):
        rows = [
            (
                (1 - p) * (1 - accuracy if b >= 8 else accuracy) / 8,
                p * (accuracy if b >= 8 else 1 - accuracy) / 8,
            )
            for b in range(16)
        ]
        neg, pos = np.zeros(2)
        for x, y in rows:
            neg += x
            pos += y
        total = neg + pos
        accepted = np.zeros(2)
        for mass in rows[5:]:
            accepted += np.array(mass) / total
        low.append(2 * accepted[1] - accepted[0])
        ref.append(2 * (pos / total))
    return [np.array(low)] * 3 + [np.array(ref)]


def direction(cost, tiers, orders, cap, half, moments):
    """Value already affordable W64 queues. Keep the first exact menu tie."""
    preferred = "random"
    best = Fraction()
    weights = np.full(6, 1 / 6)
    for t in sorted(tiers):
        gains = moments[t]
        for orient in ("random", "lexical", "reverse"):
            ids = orders[orient]
            sizes = [fixed(cost[t], ids, cap)[0]]
            if orient != "random":
                change = np.flatnonzero(half[ids] != half[ids[0]])
                if len(change):
                    first = fixed(cost[t], ids[: change[0]], cap)[0]
                    if first != sizes[0]:
                        sizes.append(first)
            for size in sizes:
                tail = np.count_nonzero(half[ids[:size]])
                quotes = (size - tail) * gains + tail * (weights @ gains)
                # Equal world weights cancel in the comparison. The selector
                # compares the exact binary64 inputs as rationals.
                value = sum(Fraction.from_float(float(x)) for x in quotes)
                if value > best:
                    preferred, best = orient, value
    return preferred


def first_bid(public_menu, tiers, orders, cap):
    """Cold direct first wave, ranked independently of all later signals."""
    costs = public_menu["cost"]
    moments = initial_moments()
    orient = direction(costs, tiers, orders, cap, public_menu["half"], moments)
    ids = orders[orient]
    winner = priority = None
    for t in sorted(tiers):
        gain = float((moments[t] * (1 / 6)).sum())
        density = gain / costs[t][:, 63]
        # Full stable sort instead of selecting the first 64 by partition.
        queue = ids[np.argsort(-density[ids], kind="stable")[:64]]
        best = -math.inf
        proposal = None
        cumulative = 0.0
        for width, cid in enumerate(queue, 1):
            cumulative += float(density[cid] * costs[t][cid, 63])
            price = sum(map(int, costs[t][queue[:width], width - 1]))
            if price <= cap and cumulative / price > best:
                best = cumulative / price
                proposal = queue[:width], price
        if proposal is not None:
            wave, fee = proposal
            gross = float(np.full(len(wave), gain).sum())
            rank = gross / fee, gross, -fee
            if priority is None or rank > priority:
                priority, winner = rank, (t, wave, fee)
    return winner


def lookahead(public_menu, tiers, orders, q, worlds):
    """Price a representative score of the actual initial bid, then its suffix."""
    bid = first_bid(public_menu, tiers, orders, q["cap"])
    if bid is None:
        return 0.0, 0.0
    t, wave, bill = bid
    cost, half = public_menu["cost"], public_menu["half"]
    first = wave[0]
    rest = np.ones(len(half), bool)
    rest[wave] = False
    joint, gain = worlds[t]
    prob = joint.sum(axis=2)
    room = q["cap"] - bill

    def suffix(limit):
        values = [np.zeros(6)]
        for candidates in orders.values():
            queue = candidates[rest[candidates]]
            for u in tiers:
                count, _ = fixed(cost[u], queue, limit)
                matches = np.count_nonzero(half[queue[:count]] == half[first])
                g = worlds[u][1]
                values.append(g * matches + g.mean() * (count - matches))
        return np.stack(values)

    ordinary = (suffix(room) @ prob).max(axis=0)
    direct = len(wave) * float(gain.mean())
    reuse = direct + float(ordinary.sum())
    if t == 3 or 3 not in tiers:
        return reuse, reuse
    price = int(cost[3][first, 0])
    if price > min(q["tune_limit"], room):
        return reuse, reuse
    tail = suffix(room - price)
    paid = (tail @ joint[:, :, 0]).max(axis=0) + (tail @ joint[:, :, 1]).max(axis=0)
    # Test the value of the diagnostic alone per original bin.
    usable = paid - (tail @ prob).max(axis=0) > 1e-10 * np.array([5, 3, 8])
    repair = np.r_[2 * joint[:, 0, 1].sum(), joint[:, 1:, 0].sum(axis=0)]
    with_anchor = np.maximum(ordinary, np.where(usable, paid + repair, ordinary))
    return reuse, direct + float(with_anchor.sum())


def static_tables(public_menu):
    """Independent forward-DP tables shared by cold forecasts and full reserves."""
    tokens = public_menu["tokens"]
    costs = public_menu["cost"]
    result = {}
    for s, orders in public_menu["orders"].items():
        for order in ("lexical", "random"):
            ids = orders[order]
            direct, even, odd = (paths(tokens[:, part])[0] for part in (ids, ids[::2], ids[1::2]))
            full = np.array([fixed(m, ids, 2**63 - 1)[1] for m in costs])
            result[s, order] = (direct, even, odd, full)
    return result


def projected(public_menu, q, static):
    """Cold estimates from public prices and an explicit grid. No calibration data."""
    worlds = grid()
    result = {}
    for s, orders in public_menu["orders"].items():
        shared = {}
        for order in ("lexical", "random"):
            direct, even, odd, _ = static[s, order]
            for a in range(4):
                count, fee = fixed(public_menu["cost"][a], orders[order], q["cap"])
                avg = float(worlds[a][1].mean())
                tag = TIERS[a][5:]
                label = "fixed" if order == "random" else "lexical"
                for family in ("B", "B64"):
                    shared[f"{family}/{label}_{tag}"] = (count * avg, fee)
                if order == "random":
                    shared[f"ProbeFreeze/{a}"] = (count * avg, fee)
                count = int(np.flatnonzero(direct[:, a] <= q["cap"])[-1])
                shared[f"B_opt_batch/{label}_{tag}"] = (count * avg, int(direct[count, a]))
                cuts = np.arange(len(direct))
                for b in set(range(4)) - {a}:
                    prices = even[(cuts + 1) // 2, a] + odd[cuts // 2, b]
                    count = int(np.flatnonzero(prices <= q["cap"])[-1])
                    gain = ((count + 1) // 2) * avg + (count // 2) * float(worlds[b][1].mean())
                    shared[f"Stripe/{order}/{a}{b}"] = (gain, int(prices[count]))
        for pool, tiers in MASKS.items():
            reuse, value = lookahead(public_menu, tiers, orders, q, worlds)
            result[s, pool] = shared | {
                "Stop": (0.0, 0),
                "Adaptive/reuse": (reuse, q["cap"]),
                "Adaptive/value": (value, q["cap"]),
            }
    return result


def check_cold(plan, projections, pool):
    grid = plan["prior_grid"]
    check(grid.keys() == plan["menu"].keys(), "incomplete prior-only table")
    for name, stats in grid.items():
        check(
            set(stats) == {"source", "losses", "fees", "utilities"}
            and stats["source"] == "prior_increment_only"
            and stats["losses"] == [0.0] * N_SEEDS,
            "contaminated grid",
        )
        for seed, gain, rate in zip(SEEDS, stats["utilities"], stats["fees"], strict=True):
            expected, fee = projections[seed, pool][name]
            check(
                math.isclose(gain, expected, abs_tol=1e-10, rel_tol=1e-12)
                and fee / plan["n"] == rate,
                "prior estimate",
                name,
                seed,
                gain,
                expected,
                rate,
                fee,
            )


def reserve(plan, public_menu, static, stats, case):
    holds, menu = plan["holds"], plan["menu"]
    check(set(holds) == (menu.keys() & stats.keys() if case in FULL else set()), "reserve coverage")
    worst = [int(a.max(axis=1).sum()) for a in public_menu["cost"]]
    for name, charges in holds.items():
        kind, family, _, tiers = menu[name]
        for s, fee in zip(SEEDS, charges, strict=True):
            check(type(fee) is int and fee > 0, "invalid full hold")
            if kind == "mix":
                continue
            if kind == "stripe":
                order = name.split("/")[1]
            else:
                order = "lexical" if "lex" in name or kind == "conditional" else "random"
            direct, even, odd, fixed64 = static[s, order]
            t = tiers[0]
            if kind == "stripe":
                expected = int(even[-1, t]) + int(odd[-1, tiers[1]])
            elif kind == "conditional" or family == "B_opt_batch":
                expected = int(direct[-1, t])
            elif "interleaved" in name:
                expected = worst[t] + worst[3]
            elif family == "B64":
                expected = int(fixed64[t])
            else:
                # Native adaptive B may use either reachable uncertainty flag.
                check(
                    family == "B" and int(direct[-1, t]) <= fee <= worst[t],
                    "B reserve envelope",
                    name,
                )
                continue
            check(fee == expected, "completion hold", name, s, fee, expected)


def verify_plan(plan, info, case, pool, source, q, public_menu, static, projections, cal):
    cold = case == "cold-30"
    check(q.items() <= plan.items() and plan["source"] == source, "bound query")
    check(
        plan["public"] == public_menu["cold" if cold else "ordinary"],
        "public projection",
        info["task"],
    )
    check((plan["prior_grid"] is not None) == cold and cold == (cal is None), "source isolation")
    if cold:
        check_cold(plan, projections, pool)
        stats = plan["prior_grid"]
        names = set()
    else:
        stats = cal["estimates"]
        names = {row["program"] for row in cal["rows"]}
        if not public_menu["group_count"]:
            names.discard("Mixed/group/1")
    check(digest(stats) == plan["estimates"], "changed estimates")
    menu = registry(case, pool, info["op"], names)
    check(menu == plan["menu"], "unauthorized menu", set(menu) ^ set(plan["menu"]))
    limits = plan["limits"]
    check(
        "S4" in limits and ("anchors" in limits) == ("Adaptive/value" not in menu), "authorization"
    )
    check(("reductions" in limits) == ("Mixed/group/1" not in menu), "group authorization")
    if cold:
        check("feedback" in limits, "cold effects")
    reserve(plan, public_menu, static, stats, case)
    infeasible = False
    if case == "direct-150":
        lower = np.minimum.reduce([public_menu["cost"][t].min(axis=1) for t in MASKS[pool]])
        infeasible = sum(map(int, lower)) > q["cap"]
    expected = decision(q, case, menu, stats, plan["holds"], infeasible)
    for k, v in expected.items():
        check(v == plan[k], "preselection", k, v, plan[k])
    return plan["decision"]["status"]


def sign(value):
    return "win" if value > 0 else "loss" if value < 0 else "tie"


def side(rows, case, n):
    pct = clauses(case)["epsilon_pct"]
    loss = [int(r["ref"]["loss"]) for r in rows]
    passed = None if pct is None else [100 * x <= pct * n for x in loss]
    forecast = rows[0]["forecast"]
    return {
        "program": rows[0]["program"],
        "forecast": forecast,
        "loss": loss,
        "passed": passed,
        "mean_loss": mean(loss),
        "prediction_error": None if forecast is None else mean(loss) - forecast,
        "qualifies": pct is None or sum(loss) * 100 <= pct * n * N_SEEDS,
        "mean_ref_u": mean([r["ref"]["u"] for r in rows]),
        "mean_gold_u": mean([r["gold"]["u"] for r in rows]),
        "mean_spent_ns": mean([r["spent"] for r in rows]),
        "mean_tune_ns": mean([r["tune"] for r in rows]),
    }


def pair(info, case, pool, plan, groups):
    d = plan["decision"]
    n = plan["n"]
    arms = {k: side(groups[d[k]], case, n) if d[k] else None for k in ("baseline", "selected")}
    b, a = arms["baseline"], arms["selected"]
    out = {
        "task": info["task"],
        "source": info["source"],
        "case": case,
        "pool": pool,
        "n": n,
        "cap": plan["cap"],
        "epsilon": plan["epsilon"],
        "statistical_source": plan["source"],
        "selection": d["status"],
        "baseline_retained": bool(a and d["baseline"] == d["selected"]),
        **arms,
    }
    if a is None or b is None:
        out["outcome"] = "no_selection" if a is None else "no_baseline"
        return out
    first, second = groups[d["selected"]], groups[d["baseline"]]
    paired = list(zip(first, second, strict=True))
    check(
        all(x["seed"] == y["seed"] == s for s, (x, y) in zip(SEEDS, paired, strict=True)),
        "seed pairing",
    )
    deltas = {
        f"{metric}_ns": [x[metric] - y[metric] for x, y in paired] for metric in ("spent", "tune")
    }
    for k in ("ref", "gold"):
        deltas[k + "_u"] = [int(x[k]["u"] - y[k]["u"]) for x, y in paired]
        check(
            all(x[k]["slots"] == y[k]["slots"] == first[0][k]["slots"] for x, y in paired),
            "paired domain",
        )
    avg = {k: mean(v) for k, v in deltas.items()}
    avg["saving_ratio"] = -avg["spent_ns"] / b["mean_spent_ns"] if b["mean_spent_ns"] else None
    for k in ("ref", "gold"):
        slots = first[0][k]["slots"]
        avg[k + "_norm"] = avg[k + "_u"] / slots if slots else None
        avg[k + "_u_per_row"] = avg[k + "_u"] / n
    out.update(delta=deltas, means=avg, proxy_reversal=avg["ref_u"] * avg["gold_u"] < 0)
    if a["qualifies"] and b["qualifies"]:
        out["outcome"] = sign(-sum(deltas["spent_ns"]) if case in FULL else sum(deltas["ref_u"]))
    elif a["qualifies"]:
        out["outcome"] = "selected_only_passed"
    elif b["qualifies"]:
        out["outcome"] = "baseline_only_passed"
    else:
        out["outcome"] = "both_failed"
    return out


def macro(pairs):
    result = []
    for case, pool in cells("test"):
        rows = [r for r in pairs if r["case"] == case and r["pool"] == pool]
        check(len(rows) == len({r["task"] for r in rows}) == 27, "missing or duplicate paired cell")
        for drop in (False, True):
            sample = [r for r in rows if not drop or r["task"] != "biodex_reaction"]
            check(len(sample) == 27 - int(drop), "BioDEX sensitivity")
            tab = {
                "case": case,
                "pool": pool,
                "omit_biodex": drop,
                "tasks": len(sample),
                "sources": len({r["source"] for r in sample}),
                "retained": sum(r["baseline_retained"] for r in sample),
                "outcomes": dict(Counter(r["outcome"] for r in sample)),
            }
            for side_name in ("selected", "baseline"):
                arms = [r[side_name] for r in sample if r[side_name]]
                tab[side_name] = {
                    "witnesses": len(arms),
                    "qualified": sum(x["qualifies"] for x in arms),
                    "violating_paths": sum((x["passed"] or []).count(False) for x in arms),
                }
            for label, subset in (
                ("both_executed", [r for r in sample if "delta" in r]),
                ("both_passed", [r for r in sample if r["outcome"] in ("win", "tie", "loss")]),
            ):
                d = {
                    "tasks": len(subset),
                    "proxy_reversals": sum(r["proxy_reversal"] for r in subset),
                }
                for metric in (
                    "ref_u",
                    "gold_u",
                    "ref_norm",
                    "gold_norm",
                    "ref_u_per_row",
                    "gold_u_per_row",
                    "spent_ns",
                    "saving_ratio",
                    "tune_ns",
                ):
                    src = defaultdict(list)
                    for r in subset:
                        if (value := r["means"][metric]) is not None:
                            src[r["source"]].append(value)
                    all_values = [x for g in src.values() for x in g]
                    directions = Counter(
                        sign(-x if metric in ("spent_ns", "tune_ns") else x) for x in all_values
                    )
                    d[metric] = {
                        "task_mean": mean(all_values),
                        "source_mean": mean([mean(g) for g in src.values()]),
                        "tasks": len(all_values),
                        "sources": len(src),
                        "directions": dict(directions),
                    }
                tab[label] = d
            result.append(tab)
    return result


def batch(job):
    root, phase, info, other, identity, parts = job
    task = info["task"]
    ids, panel = public(info, phase)
    labels = None if phase == "plan" else answers(info, ids)
    if phase == "cal":
        catalog = read(BUNDLE / "metadata/catalog" / (task + ".json"))
        check(
            catalog["sources"] == [f"{SNAPSHOT[:12]}:{task}:cal"]
            and catalog["task"] == task
            and catalog["reference"] == REFERENCE
            and catalog["tiers"] == TIERS,
            "catalog source",
        )
    if phase == "plan":
        static = static_tables(panel)
        projections = projected(panel, query(info, "cold-30", panel["basis"]), static)
    tally = Counter()
    paired = []
    for case, pool in cells(phase):
        path = key(phase, task, case, pool)
        meta = read(root / path, parts[path])
        source = (
            other
            if case == "transfer-30" and phase != "cal"
            else "explicit_grid"
            if case == "cold-30"
            else task
        )
        check(
            (task, case, pool, identity, source)
            == tuple(meta[k] for k in ("task", "cell", "pool", "identity", "source")),
            "metadata identity",
            path,
        )
        check(meta["planning_cpu"] >= 0, "plan time")
        tally["cells"] += 1
        if phase == "plan":
            cal = None
            if case != "cold-30":
                calpath = key("cal", source, case, pool)
                cal = read(root / calpath, parts[calpath])
            q = query(info, case, panel["basis"])
            state = verify_plan(
                meta["locked"], info, case, pool, source, q, panel, static, projections, cal
            )
            tally[state] += 1
            tally["test_programs"] += len(meta["locked"]["test_set"])
            continue
        plan = None
        if phase == "cal":
            q = query(info, case, panel["basis"])
            menu = registry(case, pool, info["op"], {r["program"] for r in meta["rows"]})
        else:
            locked = key("plan", task, case, pool)
            q = plan = read(root / locked, parts[locked])["locked"]
            check(meta["locked"] == digest(plan), "changed test program", path)
            menu = plan["menu"]
        check(meta["total_cpu"] >= meta["planning_cpu"], "CPU envelope")
        groups = trace((root / path).with_suffix(".jsonl.gz"), meta, case, q, labels, menu, plan)
        tally["programs"] += len(groups)
        tally.update(r["status"] for r in meta["rows"])
        if phase == "cal":
            check(
                digest(estimates(groups)) == digest(meta["estimates"]),
                "calibration estimate mismatch",
                path,
            )
            tally["estimated"] += len(meta["estimates"])
        else:
            paired.append(pair(info, case, pool, plan, groups))
    return tally, paired


def audit(root, final_phase, workers):
    doc, inventory = manifest(root)
    identity = digest(doc)
    report = {
        "manifest": identity,
        "run": str(root),
        "seeds": SEEDS,
        "stages": {},
        "auditor": {
            p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("audit_surfaces.py"))
        },
        "scope": [
            "Development CPU replay artifacts. No query was replayed by the auditor.",
            "Trace aggregates and returns only. Individual reads and ranking are checked by the frozen host.",
            "Native adaptive B holds bounded. Mixed holds from the lock. Learned effects and fitted bands inherited from source registration.",
            "Cold estimates independently checked to 1e-10 absolute or 1e-12 relative. Selection uses the exact serialized estimates.",
            "Delta is selected minus baseline in seed order. A lower cost wins under full coverage. A higher reference utility wins otherwise. Primary wins require two passing forecasts and outcomes.",
            "Norm divides by the available reference or gold slots. A zero denominator is excluded only for that normalized statistic.",
        ],
    }
    parts = {}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as executor:
        for phase in PHASES:
            lock, verified = seal(root, phase, doc["tasks"], identity)
            parts.update(verified)
            if phase == "test":
                for line in (BUNDLE / "SHA256SUMS").read_text().splitlines():
                    expected, name = line.split("  ", 1)
                    if name.startswith(("tables/", "metadata/")):
                        check(sha(BUNDLE / name) == expected, "input artifact", name)
            jobs = [
                (root, phase, r, doc["transfer"][r["task"]], identity, parts)
                for r in inventory
                if r["split"] == ("cal" if phase == "cal" else "test")
            ]
            jobs.sort(key=lambda j: -int(j[2]["candidates"]))
            counts = Counter()
            paired = []
            for totals, rows in executor.map(batch, jobs):
                counts.update(totals)
                paired.extend(rows)
            check(counts["cells"] == lock["cells"], "incomplete stage")
            if phase == "test":
                check(
                    counts["programs"] == report["stages"]["plan"]["counts"]["test_programs"],
                    "plan coverage",
                )
                report["macro"] = macro(paired)
                report["pairs"] = sorted(paired, key=lambda r: (r["case"], r["pool"], r["task"]))
            report["stages"][phase] = {"lock": lock, "counts": dict(counts)}
            identity = lock["digest"]
            print(phase, identity, dict(counts), flush=True)
            if phase == final_phase:
                break
    check(
        manifest(root) == (doc, inventory) and all(sha(root / p) == v for p, v in parts.items()),
        "artifacts changed while checking",
    )
    return report


def self_test():
    """Synthetic records only. No Parquet, local snapshots or experiment artifacts."""

    def reject(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError("accepted an invalid synthetic record")

    reject(unique, [("x", 1), ("x", 2)])
    fake = [
        {"op": "filter", "task": t, "source": s, "split": "cal"}
        for t, s in zip("abcd", "XXYZ", strict=True)
    ]
    check(transfer(fake) == dict(zip("abcd", "badc", strict=True)), "rotation")
    info = {"op": "filter", "task": "toy", "source": "s", "candidates": "3"}
    q = query(info, "bal-30", [100] * 4)
    names = ["B/fixed_0p8b", "Stripe/random/01"]
    menu = {k: registry("bal-30", "all", "filter", set())[k] for k in names}
    row = {
        "result": [0, 1],
        "returned": sha256(np.array([0, 1], "<i4").tobytes()).hexdigest(),
        "judged": 2,
        "closed": 0,
        "spent": 20,
        "tune": 0,
        "waves": [["S0", 0, "scan", [0, 1], 20, 0]],
        "counts": [["S0", 0, "scan", 2]],
        "verified": True,
        "stop": "done",
        "cpu": 0,
        "wall": 0,
        "program": names[0],
        "split": "cal",
        "n": 3,
        "status": "frozen",
        "forecast": None,
        "gold": None,
        "ref": {
            "tp": 1,
            "fp": 1,
            "u": 0.0,
            "loss": 1.0,
            "m": 1,
            "slots": 1,
            "norm": 0,
            "precision": 0.5,
            "recall": 1,
            "f1": 2 / 3,
        },
    }
    labels = {"ref": np.array([1, 0, 0])}
    evaluate(row, q, "bal-30", labels, [0])
    for invalid in (
        {"result": [0, 0]},
        {"spent": 19},
        {"tune": 1},
        {"ref": row["ref"] | {"u": 1}},
        {"gold": row["ref"]},
    ):
        reject(evaluate, row | invalid, q, "bal-30", labels, [0])
    reject(evaluate, row, q | {"cap": 19}, "bal-30", labels, [0])
    reject(evaluate, row, q | {"limit": 1}, "bal-30", labels, [0])
    groups = {k: [row | {"program": k, "seed": s} for s in SEEDS] for k in names}
    stats = estimates(groups)
    reject(estimates, {names[0]: groups[names[0]][:-1]})
    check(
        decision(q, "bal-30", menu, stats, {}, False)["decision"]["selected"] == names[0],
        "baseline tie",
    )
    stats[names[1]]["utilities"][0] += 1
    d = decision(q, "bal-30", menu, stats, {}, False)["decision"]
    check((d["selected"], d["baseline"]) == (names[1], names[0]), "utility")
    blocked = decision(q | {"epsilon": 1.0}, "logical-150", menu, stats, {names[1]: [31]}, False)[
        "decision"
    ]
    check(
        blocked["selected"] == names[0] and set(blocked["blocked"]) == {names[1]},
        "reserve boundary",
    )
    fail = decision(q | {"epsilon": 0.99}, "direct-150", menu, stats, {}, True)["decision"]
    check(fail["status"] == "infeasible_direct_cost" and fail["selected"] is None, "floor")
    for k, rows in groups.items():
        for i, r in enumerate(rows):
            r["gold"] = r["ref"] | {"u": -int(k == names[1])}
            r["ref"] = r["ref"] | {"u": int(k == names[1]) * (i - 1)}
    both = pair(info, "bal-30", "all", q | {"source": "toy", "decision": d}, groups)
    check(
        both["outcome"] == "win"
        and both["proxy_reversal"]
        and both["delta"]["ref_u"] == [-1, 0, 1, 2, 3],
        "paired means",
    )
    check(
        pair(info, "direct-150", "all", q | {"source": "toy", "decision": d}, groups)["outcome"]
        == "both_failed",
        "quality",
    )
    charges = np.ones((3, 64), np.int64)
    charges[:, 1] = 10
    check(fixed(charges, np.arange(3), 3) == (3, 3), "nonmonotone prefix")
    worlds = grid()
    check(
        math.isclose(worlds[0][1].mean(), 0.578125) and math.isclose(worlds[3][1].mean(), 1), "grid"
    )
    public_menu = {"cost": [charges] * 4, "half": np.zeros(3, bool)}
    orders = {
        "random": np.array([2, 0, 1]),
        "lexical": np.arange(3),
        "reverse": np.array([2, 1, 0]),
    }
    forecast = lookahead(public_menu, [0, 3], orders, q, worlds)
    check(forecast == (3, 3), "cold value")
    t, ids, fee = first_bid(public_menu, [0, 2], orders, 1)
    check((t, ids.tolist(), fee) == (0, [2], 1), "tier and direction tie")
    charges[:] = 10
    charges[:, 2] = 1
    t, ids, fee = first_bid(public_menu, [0, 3], orders, 3)
    check((t, ids.tolist(), fee) == (3, [2, 0, 1], 3), "wider funded wave")
    charges[:] = 10
    charges[0, 63] = 1
    charges[2, 0] = 1
    check(fixed(charges, orders["random"], 1) == (1, 1), "hypothetical affordable queue")
    check(
        lookahead(public_menu, [0, 3], orders, q | {"cap": 1}, worlds) == (0, 0),
        "unfunded first bid",
    )
    print("Synthetic checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.phase or not args.run or not args.out or args.jobs < 1:
        parser.error("supply --phase, --run, a fresh --out path, and positive --jobs")
    if args.out.exists() or args.out.resolve().is_relative_to(args.run.resolve()):
        parser.error("use a fresh output file outside the sealed run")
    report = audit(args.run, args.phase, args.jobs)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
